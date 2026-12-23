"""Host-side launch loop for USPEX relaxation steps.

Design: docs/structure_search.md, section 4; issue #66.

USPEX runs inside its Singularity image and cannot call ``srun``. For each
relaxation step it runs ``bmd_bridge.sh``, which drops a request file into a
spool directory and waits. This module runs on the host, in the same SLURM
allocation, and runs VASP for each request:

* watch ``<spool>/requests`` for new requests
* run each one in its CalcFold, at most ``max_parallel`` at a time and never
  two in the same CalcFold at once, in one of two launch modes (see
  ``LauncherSettings``): ``srun_steps`` (``srun --exact --mpi=pmi2 -n {ranks}
  --mem={mem} vasp_std``, SLURM places the cores) or ``mpirun_pinned``
  (``mpirun -n {ranks} vasp_std`` with a fixed core range per slot)
* before each run, append the exact command, the variables the launcher set
  and the slot index to ``<CalcFold>/bmd_launch.jsonl``, so core placement can
  be checked afterwards against the ``I_MPI_DEBUG=4`` report in the step log
* when the step's process (``srun``) is seen to have exited, journal
  ``srun_returned`` at once, before anything else is done for the step: the
  return code, the wall-clock and monotonic times of that observation and the
  monotonic seconds since the process was started (``started_step`` records
  ``popen_time`` and ``popen_monotonic``, taken just before it was started).
  Both events name the launcher instance, so monotonic times are compared only
  within one launcher process. This is when the launcher
  *observed* the exit, at most one poll interval after it; it is not the
  moment SLURM released the step's CPUs. The same values go into the step's
  evidence record (``launch.popen``, ``launch.returned``). A step whose
  process never exited (abandoned at shutdown) has no such event
* after VASP exits, check the step's validity
  (``backend.structure_search.step_validity``): a step that exited 0 but
  failed the lab's convergence criteria, or whose evidence is missing or
  malformed, is reported with status 118 or 119 instead of 0. For every step
  that does not count, the files USPEX reads (OUTCAR, OSZICAR, CONTCAR,
  vasprun.xml) are archived unchanged under
  ``<search>/bmd_step_validity/<id>/`` and renamed in the CalcFold, so
  USPEX cannot read an energy from them. Every step's verdict is appended to
  ``<CalcFold>/bmd_step_validity.jsonl``
* commit the step's scientific evidence (the verdict as the checker returned
  it, the input POSCAR and output CONTCAR with their SHA-256, the step log's
  hash) to the append-only archive ``<search>/bmd_evidence/``
  (``evidence_archive``), outside the CalcFolds USPEX removes, before the
  done file: USPEX cannot read the result or remove the CalcFold until then.
  A failure to archive is journaled and never changes the step's status
* write ``<spool>/done/<id>.done`` with the exit status, which releases the
  waiting bridge script
* stop a step when its bridge gives up (``<spool>/cancel/<id>``)
* on stop (SIGTERM, end of job, or the USPEX master exiting): terminate the
  running steps, record them as stopped, and write ``<spool>/stopped`` so
  waiting bridge scripts exit at once

Every file the launcher writes is written to ``<spool>/tmp`` first and then
renamed into place, so a reader never sees a half-written file, also when
the launcher is killed. VASP's own files in a CalcFold that was stopped mid-step
are whatever VASP left; USPEX treats such a step as failed when it resumes.

The file protocol is described in ``bmd_bridge.sh``; names and exit codes
are in ``protocol.py``.

Intel MPI: the step environment always has ``I_MPI_DEBUG=4`` (so the pinning
report is in each step's log) and never ``I_MPI_PIN_DOMAIN``: in the lab's
benchmarks that variable silently overrode the processor list and placed
concurrent jobs on the same cores. If the caller's environment contains it,
it is removed and the removal is recorded in the journal.

Use from Python with ``Launcher`` (just the loop) or ``run_search`` (start
the USPEX master and run the loop until it exits). For manual pilots there is
a command line: ``python -m backend.structure_search.bridge.launcher --help``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from backend.structure_search import step_validity
from backend.structure_search.bridge import evidence_archive, protocol
from backend.structure_search.bridge.protocol import StepRequest


SRUN_STEPS = "srun_steps"
MPIRUN_PINNED = "mpirun_pinned"
LAUNCH_MODES = (SRUN_STEPS, MPIRUN_PINNED)

SRUN_COMMAND_TEMPLATE = "srun --exact --mpi=pmi2 -n {ranks} --mem={mem} vasp_std"
MPIRUN_COMMAND_TEMPLATE = "mpirun -n {ranks} vasp_std"
DEFAULT_COMMAND_TEMPLATE = SRUN_COMMAND_TEMPLATE
DEFAULT_COMMAND_TEMPLATES = {
    SRUN_STEPS: SRUN_COMMAND_TEMPLATE,
    MPIRUN_PINNED: MPIRUN_COMMAND_TEMPLATE,
}
"""Default step command per launch mode. ``{ranks}``, ``{mem}`` and ``{step}`` are filled in.

If ``mem`` is ``None`` every argument that contains ``{mem}`` is left out,
so write the memory option as one argument (``--mem={mem}``), not two.
"""

# leeburton-pool compute nodes, from the lab's VASP notes (August 2026):
# 2 sockets x 96 cores, no hyperthreading. compute-0-332/333 have a different
# NUMA layout (docs/structure_search.md §5.5) and need their own values.
DEFAULT_SOCKETS = 2
DEFAULT_CORES_PER_SOCKET = 96
DEFAULT_MEMORY_MARGIN_FRACTION = 0.10

# BMD's automatic treatments (incar_policy.treatments_record): a non-collinear
# step runs the non-collinear build, as BMD's own SOC stages do
# (backend.workflows VASP_STANDARD_EXECUTABLE / VASP_NCL_EXECUTABLE), and a
# spin-polarised or non-collinear step gets BMD's start moments, one per
# element, written as MAGMOM for the candidate's atoms.
STD_EXECUTABLE = "vasp_std"
NONCOLLINEAR_EXECUTABLE = "vasp_ncl"
CANDIDATE_INCAR_REFUSED = 126
"""Exit status reported for a step whose INCAR could not be completed for its candidate (VASP not started)."""
NONCOLLINEAR_INCAR_REFUSED = CANDIDATE_INCAR_REFUSED

MPI_ENVIRONMENT_OVERRIDES = {"I_MPI_DEBUG": "4"}
FORBIDDEN_STEP_ENVIRONMENT = ("I_MPI_PIN_DOMAIN",)
EXIT_COMMAND_NOT_STARTED = 127
LAUNCH_RECORD_FILE = "bmd_launch.jsonl"
CRITICAL_MARKER = "BMD-LAUNCHER-CRITICAL"
"""Prefix of a line on the launcher's stderr (the job's SLURM output) when the journal itself cannot be written."""

_MEMORY_PATTERN = re.compile(r"^[1-9][0-9]*[KMGT]?$")


def build_step_argv(template: str, *, ranks: int, mem: str | None, step: int) -> list[str]:
    """Return the command for one step from ``template``.

    The template is split like a shell command line (no shell runs it).
    Placeholders: ``{ranks}``, ``{mem}``, ``{step}``. With ``mem=None``,
    arguments containing ``{mem}`` are dropped.
    """

    try:
        tokens = shlex.split(template)
    except ValueError as exc:
        raise ValueError(f"command template cannot be parsed: {exc}") from exc
    argv: list[str] = []
    for token in tokens:
        if mem is None and "{mem}" in token:
            continue
        try:
            argv.append(token.format(ranks=ranks, mem=mem, step=step))
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                f"command template argument {token!r} is invalid; "
                "allowed placeholders are {ranks}, {mem} and {step}"
            ) from exc
    if not argv:
        raise ValueError("command template is empty")
    if mem is None and "--mem" in argv:
        raise ValueError("write the memory option as one argument, '--mem={mem}'")
    return argv


def build_step_environment(base: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """Return the environment for VASP steps and the variables that were removed.

    ``base`` is used as given (nothing is inherited from this process), then
    ``I_MPI_DEBUG=4`` is set and ``I_MPI_PIN_DOMAIN`` is removed.
    """

    environment = {str(key): str(value) for key, value in base.items()}
    removed = [name for name in FORBIDDEN_STEP_ENVIRONMENT if environment.pop(name, None) is not None]
    environment.update(MPI_ENVIRONMENT_OVERRIDES)
    return environment, removed


def slurm_job_environment(source: Mapping[str, str]) -> dict[str, str]:
    """Return the ``SLURM_*`` variables of ``source`` (normally the batch job's environment).

    ``srun`` finds the allocation it runs in through these variables
    (``SLURM_JOB_ID`` and others). The step environment is otherwise built
    explicitly, so it must include them, or ``srun`` would ask for a new
    allocation instead of starting a step in the current one. Passing all of
    them matches what a plain ``srun`` in the batch script sees, which is how
    the Phase 0 step test (reference/uspex_pilot/steptest.sbatch) runs.
    """

    return {key: value for key, value in source.items() if key.startswith("SLURM_")}


class NodeMemoryUnavailable(ValueError):
    """The memory allocated to this job on its node could not be established reliably."""


@dataclass(frozen=True)
class NodeMemory:
    """Memory SLURM allocated to the job on this node, in MB, and where that figure came from."""

    mb: int
    source: str
    detail: str


_POSITIVE_INTEGER = re.compile(r"^[1-9][0-9]*$")
_SLURM_MEMORY = re.compile(r"^([0-9]+(?:\.[0-9]+)?)([KMGTP]?)$")
_SLURM_MEMORY_FACTOR_MB = {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 ** 2, "P": 1024 ** 3}


def _slurm_memory_mb(value: str) -> int | None:
    """MB of a SLURM memory value such as ``512000``, ``500G`` or ``1.5T`` (bare numbers are MB)."""

    match = _SLURM_MEMORY.match(str(value).strip())
    if not match:
        return None
    return int(float(match.group(1)) * _SLURM_MEMORY_FACTOR_MB[match.group(2)])


def node_memory_from_environment(environment: Mapping[str, str]) -> NodeMemory | None:
    """Node memory from the job's SLURM variables, or None if they give no amount.

    ``SLURM_MEM_PER_NODE`` is used when it is a positive number of MB. Under
    ``--mem=0`` ("all the node's memory") it may be ``0`` or absent: that is
    not an amount, so the caller must look elsewhere (``allocated_node_memory``).
    ``SLURM_MEM_PER_CPU`` times ``SLURM_CPUS_ON_NODE`` covers jobs that request
    memory per CPU. Any other value is refused rather than guessed.
    """

    per_node = environment.get("SLURM_MEM_PER_NODE")
    if per_node is not None and per_node != "0":
        if not _POSITIVE_INTEGER.match(per_node):
            raise NodeMemoryUnavailable(f"SLURM_MEM_PER_NODE={per_node!r} is not a number of MB.")
        return NodeMemory(int(per_node), "SLURM_MEM_PER_NODE", f"SLURM_MEM_PER_NODE={per_node}")
    per_cpu, cpus = environment.get("SLURM_MEM_PER_CPU"), environment.get("SLURM_CPUS_ON_NODE")
    if per_cpu is not None and per_cpu != "0":
        if not _POSITIVE_INTEGER.match(per_cpu) or not _POSITIVE_INTEGER.match(str(cpus or "")):
            raise NodeMemoryUnavailable(
                f"SLURM_MEM_PER_CPU={per_cpu!r} with SLURM_CPUS_ON_NODE={cpus!r} does not give an amount."
            )
        return NodeMemory(int(per_cpu) * int(cpus), "SLURM_MEM_PER_CPU",
                          f"SLURM_MEM_PER_CPU={per_cpu} x SLURM_CPUS_ON_NODE={cpus}")
    return None


def _scontrol_show_job(job_id: str, environment: Mapping[str, str]) -> str | None:
    import shutil

    scontrol = shutil.which("scontrol", path=environment.get("PATH"))
    if scontrol is None:
        return None
    try:
        completed = subprocess.run([scontrol, "-o", "show", "job", job_id], capture_output=True, text=True,
                                   timeout=60, check=False, env=dict(environment))
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def node_memory_from_job_record(text: str, job_id: str) -> NodeMemory | None:
    """The memory SLURM allocated to this job, from ``scontrol -o show job``: AllocTRES ``mem=``.

    Only an allocation counts, never a request. ``AllocTRES`` lists what
    SLURM actually allocated to a running job; under ``--mem=0`` it carries
    the node's memory when SLURM tracks memory. ``MinMemoryNode`` is the
    job's *request*: under ``--mem=0`` it is the literal ``0`` ("all memory",
    not an amount), and it is never used as the amount. It is only a
    cross-check: a positive ``MinMemoryNode`` that differs from the
    allocation makes the record ambiguous. Returns None (the caller fails
    closed) unless the record is exactly one line for this job, ``RUNNING``,
    on exactly one node, with one positive ``mem=`` allocation consistent
    with any positive request.
    """

    lines = [line for line in (text or "").splitlines() if f"JobId={job_id} " in f"{line} "]
    if len(lines) != 1:
        return None
    items = [item.split("=", 1) for item in lines[0].split() if "=" in item]
    names = [name for name, _ in items]
    if any(names.count(name) > 1 for name in ("JobState", "NumNodes", "AllocTRES", "MinMemoryNode")):
        return None
    fields = dict(items)
    if fields.get("JobState") != "RUNNING" or fields.get("NumNodes") != "1":
        return None
    tres_items = [item.split("=", 1) for item in fields.get("AllocTRES", "").split(",") if "=" in item]
    memory_values = [value for name, value in tres_items if name == "mem"]
    if len(memory_values) != 1:
        return None
    allocated = _slurm_memory_mb(memory_values[0])
    if allocated is None or allocated < 1:
        return None
    requested = fields.get("MinMemoryNode")
    if requested is not None:
        requested_mb = _slurm_memory_mb(requested)
        if requested_mb is None or (requested_mb >= 1 and requested_mb != allocated):
            return None  # an unreadable request, or a positive request the allocation contradicts
    return NodeMemory(
        allocated,
        "scontrol AllocTRES mem",
        f"scontrol show job {job_id}: AllocTRES mem={memory_values[0]}"
        + (f", MinMemoryNode={requested}" if requested is not None else ""),
    )


def allocated_node_memory(environment: Mapping[str, str], *, show_job=_scontrol_show_job) -> NodeMemory:
    """The memory SLURM allocated to this job on its node. Raises :class:`NodeMemoryUnavailable`.

    Authoritative SLURM information only, never a configured or measured node
    size: the job's ``SLURM_MEM_PER_NODE`` (or per-CPU) variables when they
    give an amount, otherwise, as under an exclusive ``--mem=0`` allocation,
    the memory allocated to the running job in its own record from
    ``scontrol show job`` (AllocTRES; a request such as ``MinMemoryNode`` is
    never taken as an allocation).
    """

    from_environment = node_memory_from_environment(environment)
    if from_environment is not None:
        return from_environment
    job_id = str(environment.get("SLURM_JOB_ID") or "")
    if not _POSITIVE_INTEGER.match(job_id):
        raise NodeMemoryUnavailable(
            "SLURM_MEM_PER_NODE gives no amount and there is no SLURM_JOB_ID to ask SLURM for the allocation."
        )
    record = show_job(job_id, environment)
    if record is None:
        raise NodeMemoryUnavailable(
            f"SLURM_MEM_PER_NODE gives no amount and 'scontrol show job {job_id}' did not answer."
        )
    memory = node_memory_from_job_record(record, job_id)
    if memory is None:
        raise NodeMemoryUnavailable(
            f"SLURM reports no unambiguous memory allocation for running job {job_id} "
            "(AllocTRES mem=); per-step --mem cannot be set reliably."
        )
    return memory


def default_step_memory_mb(node_memory_mb: int, max_parallel: int, margin_fraction: float) -> int:
    """Memory per ``srun`` step: node memory less a margin, shared by the parallel steps."""

    if node_memory_mb < 1 or max_parallel < 1 or not 0 <= margin_fraction < 1:
        raise ValueError("need node_memory_mb >= 1, max_parallel >= 1 and 0 <= margin_fraction < 1")
    per_step = int(node_memory_mb * (1 - margin_fraction)) // max_parallel
    if per_step < 1:
        raise ValueError("node memory is too small for this many parallel steps")
    return per_step


def pinned_slot_first_cores(
    *, slots: int, ranks: int, sockets: int, cores_per_socket: int
) -> tuple[int, ...]:
    """Return the first core of each slot's contiguous core range, balanced across sockets.

    Slots go round-robin over the sockets, packed from the start of each
    socket. For 4 slots x 48 ranks on 2 x 96 cores: slot 0 -> 0-47, slot 1 ->
    96-143, slot 2 -> 48-95, slot 3 -> 144-191. A slot larger than a socket
    must be a whole number of sockets and gets whole sockets. Raises
    ``ValueError`` if the slots do not fit on the node.

    The numbers are OS CPU numbers, assuming socket ``s`` holds CPUs
    ``s * cores_per_socket`` to ``(s + 1) * cores_per_socket - 1``. That is
    not yet checked on POWER: compare with ``lscpu`` and the ``I_MPI_DEBUG=4``
    pinning report in the bridge pilot.
    """

    if min(slots, ranks, sockets, cores_per_socket) < 1:
        raise ValueError("slots, ranks, sockets and cores_per_socket must all be at least 1")
    if ranks <= cores_per_socket:
        per_socket = -(-slots // sockets)
        if per_socket * ranks > cores_per_socket:
            raise ValueError(
                f"{slots} slots x {ranks} ranks do not fit: {per_socket} slots per socket "
                f"need {per_socket * ranks} of {cores_per_socket} cores"
            )
        return tuple(
            (slot % sockets) * cores_per_socket + (slot // sockets) * ranks for slot in range(slots)
        )
    if ranks % cores_per_socket:
        raise ValueError(
            f"{ranks} ranks is more than one socket ({cores_per_socket} cores) "
            "but not a whole number of sockets"
        )
    sockets_per_slot = ranks // cores_per_socket
    if slots * sockets_per_slot > sockets:
        raise ValueError(f"{slots} slots x {ranks} ranks need more than {sockets} sockets")
    return tuple(slot * sockets_per_slot * cores_per_socket for slot in range(slots))


def cpu_range(first: int, count: int) -> str:
    """Intel MPI processor list for ``count`` cores from ``first`` (``"0-47"`` or ``"5"``)."""

    return str(first) if count == 1 else f"{first}-{first + count - 1}"


@dataclass(frozen=True)
class LauncherSettings:
    """Configuration of the launch loop.

    ``launch_mode`` chooses how a step starts VASP. It is a single value so
    the default can change with further cluster tests (#59):

    ``"srun_steps"``
        ``srun --exact --mpi=pmi2 -n {ranks} --mem={mem} vasp_std``; SLURM
        places the cores. ``--mem`` is required: in the step test on POWER
        (#59, 2 Nov 2026) concurrent ``srun --exact`` steps without a
        per-step ``--mem`` ran one after another, and with one they ran
        together on separate cores. If ``mem`` is not given it defaults to
        the node memory less ``memory_margin_fraction``, divided by
        ``max_parallel``. Node memory is ``node_memory_mb`` or, if that is
        not given, what the job's SLURM variables report
        (``node_memory_from_environment``). Under ``--mem=0`` those may give
        no amount; a job then passes ``node_memory_mb`` from
        ``allocated_node_memory``, which asks SLURM for the allocation.
        Confirmed on POWER (#59, 4 Nov 2026): ``srun --exact --mpi=pmi2 -n 4
        --mem=8G vasp_std`` inside a shared allocation started 4 VASP ranks
        on separate cores with the same energy as ``mpirun``. That run had
        ``I_MPI_PMI_LIBRARY=/usr/lib64/libpmi2.so`` in its environment; pass
        it in ``environment`` (it is a cluster setting, so it is not set
        here). Placement of 48-rank steps on a full node is not yet tested.

    ``"mpirun_pinned"``
        ``mpirun -n {ranks} vasp_std``, the launch path of the lab's VASP
        benchmarks. Each of the ``max_parallel`` slots gets a fixed core
        range (``pinned_slot_first_cores``) passed as
        ``I_MPI_PIN_PROCESSOR_LIST``, with ``I_MPI_HYDRA_BOOTSTRAP=fork`` so
        Intel MPI starts its ranks directly rather than through SLURM on a
        single node. ``mpirun -n 4 vasp_std`` ran correctly inside a shared
        allocation on POWER (#59), but the pinned core lists and
        ``I_MPI_HYDRA_BOOTSTRAP=fork`` are not yet tested. Steps given fewer ranks
        by ``ranks_per_step`` use the first cores of their slot; more ranks
        than ``ranks`` are rejected.

    ``noncollinear_steps`` and ``start_moments`` come from the plan's
    ``bmd_treatments`` (both empty for a search BMD applies no treatment
    to). Non-collinear steps run ``vasp_ncl`` in place of the template's
    ``vasp_std``. For a step in ``start_moments`` (``{step: [[element,
    moment], ...]}`` in the plan's element order) the launcher appends
    ``MAGMOM`` to the candidate's INCAR before VASP starts, each element's
    moment for each of its atoms in the candidate POSCAR
    (:func:`complete_candidate_incar`).

    ``dispersion`` is the plan's ``per_candidate_dispersion`` rule (INCAR
    policy v5) or None. Before a candidate's step ``dispersion["step"]`` the
    launcher runs ``dispersion_check_command`` (default: the job's own Python
    with ``-m backend.structure_search.bridge.dispersion_check``) on the
    candidate's POSCAR and appends the method's INCAR effect (``IVDW = 12``)
    when the candidate's connectivity triggers DFT-D3 as in an ordinary
    Relaxed Structure (:func:`complete_candidate_dispersion`).

    ``step_validity`` (default on) applies the post-step validity check of
    ``backend.structure_search.step_validity``. Turn it off only for
    transport-only pilots; a search whose fitness values must be trusted
    never runs without it.

    ``environment`` is the complete environment of the VASP steps (modules
    already loaded); nothing is inherited from the launcher's own process.
    For ``srun_steps`` it must contain the job's ``SLURM_*`` variables; see
    ``slurm_job_environment``.
    """

    spool_dir: Path
    search_dir: Path
    max_parallel: int
    ranks: int
    environment: Mapping[str, str]
    launch_mode: str = SRUN_STEPS
    mem: str | None = None
    node_memory_mb: int | None = None
    memory_margin_fraction: float = DEFAULT_MEMORY_MARGIN_FRACTION
    sockets: int = DEFAULT_SOCKETS
    cores_per_socket: int = DEFAULT_CORES_PER_SOCKET
    ranks_per_step: Mapping[int, int] = field(default_factory=dict)
    command_template: str | None = None
    poll_seconds: float = 1.0
    heartbeat_interval_seconds: float = 10.0
    kill_grace_seconds: float = 10.0
    step_validity: bool = True
    noncollinear_steps: frozenset[int] = frozenset()
    start_moments: Mapping[int, Sequence] = field(default_factory=dict)
    dispersion: Mapping | None = None
    dispersion_check_command: Sequence[str] | None = None
    dispersion_check_timeout_seconds: float = 600.0
    step_mem: str | None = field(init=False)
    slot_first_cores: tuple[int, ...] | None = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "spool_dir", Path(self.spool_dir))
        object.__setattr__(self, "search_dir", Path(self.search_dir))
        object.__setattr__(self, "ranks_per_step", dict(self.ranks_per_step))
        object.__setattr__(self, "environment", dict(self.environment))
        for name in ("spool_dir", "search_dir"):
            if not getattr(self, name).is_absolute():
                raise ValueError(f"{name} must be an absolute path")
        if self.launch_mode not in LAUNCH_MODES:
            raise ValueError(f"launch_mode must be one of {LAUNCH_MODES}, got {self.launch_mode!r}")
        if self.max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
        if self.ranks < 1:
            raise ValueError("ranks must be at least 1")
        for step, ranks in self.ranks_per_step.items():
            if not isinstance(step, int) or step < 1 or not isinstance(ranks, int) or ranks < 1:
                raise ValueError("ranks_per_step maps step numbers (from 1) to rank counts (from 1)")
        object.__setattr__(self, "noncollinear_steps", frozenset(self.noncollinear_steps))
        if any(not isinstance(step, int) or isinstance(step, bool) or step < 1 for step in self.noncollinear_steps):
            raise ValueError("noncollinear_steps are step numbers (from 1)")
        moments = {}
        for step, pairs in dict(self.start_moments).items():
            if not isinstance(step, int) or isinstance(step, bool) or step < 1:
                raise ValueError("start_moments maps step numbers (from 1) to [element, moment] pairs")
            pairs = tuple((str(element), _moment(value, step in self.noncollinear_steps)) for element, value in pairs)
            if not pairs or len({element for element, _ in pairs}) != len(pairs):
                raise ValueError(f"start_moments for step {step} must name each element once")
            moments[step] = pairs
        missing = sorted(self.noncollinear_steps - set(moments))
        if missing:
            raise ValueError(f"non-collinear step(s) {missing} need start_moments")
        object.__setattr__(self, "start_moments", moments)
        if self.mem is not None and not _MEMORY_PATTERN.match(self.mem):
            raise ValueError(f"mem must look like '200G' or '4000M' (not zero), got {self.mem!r}")
        for seconds in ("poll_seconds", "heartbeat_interval_seconds", "kill_grace_seconds"):
            value = getattr(self, seconds)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f"{seconds} must be a positive number")
        if self.command_template is None:
            object.__setattr__(self, "command_template", DEFAULT_COMMAND_TEMPLATES[self.launch_mode])

        step_mem = self.mem
        slot_first_cores = None
        if self.launch_mode == SRUN_STEPS:
            if "{mem}" not in self.command_template:
                raise ValueError(
                    "srun_steps needs '--mem={mem}' in the command template: without a per-step "
                    "--mem, concurrent srun steps run one after another (#59)"
                )
            if step_mem is None:
                step_mem = f"{self._default_step_memory_mb()}M"
        else:
            if any(ranks > self.ranks for ranks in self.ranks_per_step.values()):
                raise ValueError("mpirun_pinned: ranks_per_step may not exceed ranks (the slot size)")
            slot_first_cores = pinned_slot_first_cores(
                slots=self.max_parallel,
                ranks=self.ranks,
                sockets=self.sockets,
                cores_per_socket=self.cores_per_socket,
            )
        object.__setattr__(self, "step_mem", step_mem)
        object.__setattr__(self, "slot_first_cores", slot_first_cores)
        argv = build_step_argv(self.command_template, ranks=self.ranks, mem=self.step_mem, step=1)
        if self.noncollinear_steps and argv.count(STD_EXECUTABLE) != 1:
            raise ValueError(
                f"noncollinear_steps need exactly one '{STD_EXECUTABLE}' argument in the command "
                f"template to replace with '{NONCOLLINEAR_EXECUTABLE}'"
            )

    def _default_step_memory_mb(self) -> int:
        node_memory_mb = self.node_memory_mb
        if node_memory_mb is None:
            reported = node_memory_from_environment(self.environment)
            if reported is None:
                raise NodeMemoryUnavailable(
                    "srun_steps needs a per-step --mem: pass mem, or node_memory_mb (for a job, from "
                    "allocated_node_memory), or an environment whose SLURM_MEM_PER_NODE gives an amount "
                    "(concurrent steps without --mem run one after another, #59)"
                )
            node_memory_mb = reported.mb
        return default_step_memory_mb(node_memory_mb, self.max_parallel, self.memory_margin_fraction)

    def ranks_for_step(self, step: int) -> int:
        return self.ranks_per_step.get(step, self.ranks)

    def argv_for_step(self, step: int) -> list[str]:
        argv = build_step_argv(
            self.command_template,
            ranks=self.ranks_for_step(step),
            mem=self.step_mem,
            step=step,
        )
        if step in self.noncollinear_steps:
            argv = [NONCOLLINEAR_EXECUTABLE if token == STD_EXECUTABLE else token for token in argv]
        return argv

    def environment_for_slot(self, step: int, slot: int) -> dict[str, str]:
        """Variables set for this step on top of the step environment."""

        if self.launch_mode != MPIRUN_PINNED:
            return {}
        assert self.slot_first_cores is not None
        return {
            "I_MPI_PIN_PROCESSOR_LIST": cpu_range(self.slot_first_cores[slot], self.ranks_for_step(step)),
            "I_MPI_HYDRA_BOOTSTRAP": "fork",
        }


class CandidateIncarError(ValueError):
    """A step's INCAR cannot be completed for its candidate."""


NoncollinearIncarError = CandidateIncarError


def _moment(value, noncollinear: bool):
    if noncollinear:
        try:
            vector = tuple(float(x) for x in value)
        except TypeError:
            raise ValueError(f"a non-collinear start moment has three components, not {value!r}") from None
        if len(vector) != 3 or not all(math.isfinite(x) for x in vector):
            raise ValueError(f"a non-collinear start moment has three components, not {value!r}")
        return vector
    moment = float(value)
    if not math.isfinite(moment):
        raise ValueError(f"start moment {value!r} is not a number")
    return moment


def _poscar_species_and_counts(text: str) -> tuple[list[str] | None, list[int]]:
    lines = text.splitlines()
    for index in (5, 6):
        tokens = lines[index].split() if len(lines) > index else []
        if tokens and all(token.isdigit() for token in tokens):
            counts = [int(token) for token in tokens]
            species = lines[5].split() if index == 6 else None
            if sum(counts) > 0 and (species is None or len(species) == len(counts)):
                return species, counts
            break
    raise CandidateIncarError("POSCAR has no readable atom counts")


def poscar_atom_count(text: str) -> int:
    """Number of atoms in a POSCAR (VASP 5 with a species line, or VASP 4 without)."""

    return sum(_poscar_species_and_counts(text)[1])


def _number(value: float) -> str:
    return f"{value:.12g}"


def magmom_line(pairs, species: Sequence[str] | None, counts: Sequence[int]) -> str:
    """``MAGMOM = ...`` for a candidate: each element's moment for each of its atoms.

    ``pairs`` are ``(element, moment)`` in the plan's element order, which is
    USPEX's ``atomType`` order and so the order of the candidate POSCAR's
    species; a POSCAR species line, when present, must name exactly those
    elements in that order. Runs of equal values are written ``n*value``, as
    pymatgen writes BMD's own INCARs.
    """

    elements = [element for element, _ in pairs]
    if species is not None and list(species) != elements:
        raise CandidateIncarError(f"POSCAR species {list(species)} are not the plan's elements {elements}")
    if len(counts) != len(elements):
        raise CandidateIncarError(f"POSCAR has {len(counts)} species counts for the plan's {len(elements)} elements")
    values: list[float] = []
    for (_, moment), count in zip(pairs, counts):
        values.extend([float(x) for x in moment] * count if isinstance(moment, (tuple, list)) else [float(moment)] * count)
    words, index = [], 0
    while index < len(values):
        run = index
        while run < len(values) and values[run] == values[index]:
            run += 1
        words.append(_number(values[index]) if run - index == 1 else f"{run - index}*{_number(values[index])}")
        index = run
    return "MAGMOM = " + " ".join(words)


def _incar_keys(text: str) -> set[str]:
    keys = set()
    for line in text.splitlines():
        for statement in line.split("#", 1)[0].split("!", 1)[0].split(";"):
            key, separator, _value = statement.partition("=")
            if separator:
                keys.add(key.strip().upper())
    return keys


def complete_candidate_incar(calcfold: Path, pairs, *, noncollinear: bool) -> str:
    """Append BMD's start moments for this candidate to the step's INCAR; return the line added.

    BMD's generator writes ``MAGMOM`` with one value (three when
    non-collinear) per atom; the count depends on the candidate, so it
    cannot be in the shared ``Specific/INCAR_N``. Refuses
    (``CandidateIncarError``) an INCAR that does not carry the treatment it
    is completed for (``LSORBIT``/``LNONCOLLINEAR`` for a non-collinear step,
    ``ISPIN`` for a spin-polarised one) or already sets MAGMOM, and a POSCAR
    whose species do not match the plan, so a step never runs with other
    start moments.
    """

    incar_path, poscar_path = Path(calcfold) / "INCAR", Path(calcfold) / "POSCAR"
    try:
        incar = incar_path.read_text(encoding="utf-8")
        species, counts = _poscar_species_and_counts(poscar_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CandidateIncarError(f"cannot read the step's inputs: {exc}") from None
    keys = _incar_keys(incar)
    if noncollinear and not {"LSORBIT", "LNONCOLLINEAR"} <= keys:
        raise CandidateIncarError("INCAR of a non-collinear step does not set LSORBIT and LNONCOLLINEAR")
    if not noncollinear and "ISPIN" not in keys:
        raise CandidateIncarError("INCAR of a spin-polarised step does not set ISPIN")
    if "MAGMOM" in keys:
        raise CandidateIncarError("INCAR of the step already sets MAGMOM")
    line = magmom_line(pairs, species, counts)
    try:
        with open(incar_path, "a", encoding="utf-8") as handle:
            if incar and not incar.endswith("\n"):
                handle.write("\n")
            handle.write(line + "\n")
    except OSError as exc:
        raise CandidateIncarError(f"cannot write INCAR: {exc}") from None
    return line


DISPERSION_CHECK_MODULE = "backend.structure_search.bridge.dispersion_check"
DISPERSION_DECISION_SCHEMA_VERSION = 1


def _package_root() -> Path:
    return Path(__file__).resolve().parents[3]


def complete_candidate_dispersion(calcfold: Path, rule: Mapping, *, command: Sequence[str] | None = None,
                                  timeout: float = 600.0) -> dict:
    """Decide DFT-D3 for this candidate's step and append the INCAR effect if it applies.

    ``rule`` is the plan's ``per_candidate_dispersion`` record. The candidate's
    POSCAR (the structure this step starts from) is observed by
    ``dispersion_check`` in a child process; its trigger must be the one the
    rule names for the observed dimensionality. Returns the
    ``dispersion_decision`` recorded with the launch and the step's evidence.
    Refuses (:class:`CandidateIncarError`) when the INCAR already sets
    ``IVDW``, when the observation fails or cannot be read, or when the
    check's trigger disagrees with the plan's rule.
    """

    incar_path, poscar_path = Path(calcfold) / "INCAR", Path(calcfold) / "POSCAR"
    try:
        incar = incar_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CandidateIncarError(f"cannot read the step's INCAR: {exc}") from None
    if "IVDW" in _incar_keys(incar):
        raise CandidateIncarError("INCAR of the step already sets IVDW; DFT-D3 is decided per candidate only")
    argv = list(command) if command else [sys.executable, "-m", DISPERSION_CHECK_MODULE]
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    environment["PYTHONPATH"] = str(_package_root())
    try:
        completed = subprocess.run([*argv, str(poscar_path)], capture_output=True, text=True, timeout=timeout,
                                   env=environment, cwd=str(calcfold), stdin=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CandidateIncarError(f"the dimensionality check could not run: {type(exc).__name__}: {exc}") from None
    try:
        observation = json.loads(completed.stdout.strip().splitlines()[-1]) if completed.returncode == 0 else None
    except (ValueError, IndexError):
        observation = None
    if not isinstance(observation, dict):
        raise CandidateIncarError(f"the dimensionality check failed (exit {completed.returncode}): "
                                  f"{completed.stderr.strip()[-400:]}")
    if observation.get("status") != "observed":
        raise CandidateIncarError(f"the candidate's dimensionality could not be observed ({observation.get('status')}); "
                                  "DFT-D3 cannot be decided, so the step is not run")
    triggers = {str(key): value for key, value in dict(rule.get("trigger_by_dimensionality") or {}).items()}
    expected = triggers.get(str(observation.get("dimensionality")))
    if observation.get("trigger") != expected:
        raise CandidateIncarError(f"the dimensionality check's trigger {observation.get('trigger')!r} is not the "
                                  f"plan's {expected!r} for dimensionality {observation.get('dimensionality')}")
    effect = {str(key): value for key, value in dict(rule.get("incar_effect") or {}).items()} if expected else {}
    if expected:
        if set(effect) != {"IVDW"}:
            raise CandidateIncarError(f"the plan's dispersion INCAR effect {effect} is not a single IVDW tag")
        line = f"IVDW = {int(effect['IVDW'])}"
        try:
            with open(incar_path, "a", encoding="utf-8") as handle:
                if incar and not incar.endswith("\n"):
                    handle.write("\n")
                handle.write(line + "\n")
        except OSError as exc:
            raise CandidateIncarError(f"cannot write INCAR: {exc}") from None
    return {
        "schema_version": DISPERSION_DECISION_SCHEMA_VERSION,
        "observation": {key: observation.get(key) for key in ("status", "dimensionality", "method_id", "pymatgen_version")},
        "trigger": expected or "none",
        "applied": bool(expected),
        "method": rule.get("method") if expected else None,
        "incar_effect": effect,
    }


@dataclass
class _RunningStep:
    request: StepRequest
    calcfold: Path
    argv: list[str]
    slot: int
    process: subprocess.Popen
    log: IO[bytes]
    started_wall: float
    popen_wall: float | None = None
    popen_monotonic: float | None = None
    returned: dict | None = None
    input_structure: dict = field(default_factory=dict)
    input_bytes: bytes | None = None
    input_incar: dict | None = None
    incar_bytes: bytes | None = None
    incar_appended: str | None = None
    dispersion_decision: dict | None = None
    stop_status: int | None = None
    stop_reason: str = ""
    kill_at: float | None = None
    killed: bool = False


class Launcher:
    """Run bridge requests as host commands. See the module docstring."""

    def __init__(self, settings: LauncherSettings):
        self.settings = settings
        self.spool = settings.spool_dir
        self._search_root = settings.search_dir.resolve()
        self._step_environment, self._removed_environment = build_step_environment(
            settings.environment
        )
        self._running: dict[str, _RunningStep] = {}
        self._claimed_ids: set[str] = set()
        self._last_heartbeat = -math.inf
        self._prepared = False
        self._stopped = False
        # Identifies this launcher process in its timing events: monotonic times are compared only
        # between steps of the same instance (one process, one clock).
        self.instance = uuid.uuid4().hex

    # -- lifecycle -----------------------------------------------------------

    def prepare(self) -> None:
        """Create the spool and clear what an earlier launcher left behind.

        Call before the USPEX master starts. Requests that an earlier launcher
        claimed but never finished are answered with status 121 (launcher
        lost): their result is unknown, and running them again could put two
        VASP runs in one CalcFold if the old step is somehow still alive.
        """

        if self._prepared:
            return
        for sub in protocol.SPOOL_SUBDIRS:
            (self.spool / sub).mkdir(parents=True, exist_ok=True)
        (self.spool / protocol.STOPPED_FILE).unlink(missing_ok=True)
        self._remove_launcher_temporaries()
        self.journal(
            "started",
            pid=os.getpid(),
            max_parallel=self.settings.max_parallel,
            command_template=self.settings.command_template,
            ranks=self.settings.ranks,
            ranks_per_step={str(k): v for k, v in sorted(self.settings.ranks_per_step.items())},
            **({"noncollinear_steps": sorted(self.settings.noncollinear_steps)}
               if self.settings.noncollinear_steps else {}),
            **({"start_moments": {str(k): [[e, list(m) if isinstance(m, tuple) else m] for e, m in v]
                                  for k, v in sorted(self.settings.start_moments.items())}}
               if self.settings.start_moments else {}),
            launch_mode=self.settings.launch_mode,
            mem=self.settings.step_mem,
            step_validity=self.settings.step_validity,
            slot_cores=(
                None
                if self.settings.slot_first_cores is None
                else [cpu_range(first, self.settings.ranks) for first in self.settings.slot_first_cores]
            ),
        )
        if self._removed_environment:
            self.journal("environment_removed", names=self._removed_environment)
        try:
            recovered = evidence_archive.recover(evidence_archive.archive_root(self.settings.search_dir))
        except OSError as exc:
            self.journal("evidence_recovery_failed", error=f"{type(exc).__name__}: {exc}")
        else:
            if any(recovered.values()):
                self.journal("evidence_recovered", **recovered)

        for path in sorted((self.spool / protocol.CLAIMED_DIR).iterdir()):
            request_id = protocol.request_id_from_filename(path.name)
            if request_id is None:
                continue
            if not self._done_path(request_id).exists():
                self._write_done(
                    request_id,
                    protocol.EXIT_LAUNCHER_LOST,
                    reason="claimed by an earlier launcher that did not finish it",
                )
                self.journal("recovered", id=request_id, status=protocol.EXIT_LAUNCHER_LOST)
            path.unlink(missing_ok=True)

        self._beat(force=True)
        self._prepared = True

    def run(
        self,
        stop_event: threading.Event | None = None,
        stop_when: Callable[[], bool] | None = None,
    ) -> None:
        """Run the loop until ``stop_event`` is set or ``stop_when()`` is true."""

        event = stop_event or threading.Event()
        self.prepare()
        try:
            while not event.is_set():
                self.poll_once()
                if stop_when is not None and stop_when():
                    break
                event.wait(self.settings.poll_seconds)
        finally:
            self.shutdown()

    def poll_once(self) -> None:
        """One pass of the loop: heartbeat, cancellations, finished steps, new steps."""

        self._beat()
        self._handle_cancellations()
        self._reap()
        self._start_requests()

    def shutdown(self) -> None:
        """Stop all running steps, record them as stopped and mark the spool stopped.

        Waiting bridge scripts see ``<spool>/stopped`` and withdraw their
        requests. Running steps get SIGTERM, then SIGKILL after
        ``kill_grace_seconds``, and are recorded with status 123.
        """

        if self._stopped:
            return
        self._stopped = True
        if not self._prepared:
            return
        protocol.write_atomically(
            self.spool, self.spool / protocol.STOPPED_FILE, f"{int(time.time())}\n"
        )
        for running in list(self._running.values()):
            self._terminate(running, protocol.EXIT_STOPPED, "launcher stopped")
        # SIGKILL follows after kill_grace_seconds; a process that survives
        # even that (for example, stuck in a file-system call) is recorded as
        # stopped and left to SLURM, which ends every process of the job.
        give_up_at = time.monotonic() + 2 * self.settings.kill_grace_seconds + 1.0
        while self._running:
            self._reap()
            if not self._running:
                break
            if time.monotonic() >= give_up_at:
                for request_id, running in list(self._running.items()):
                    self._finish(request_id, running, returncode=None)
                    self.journal("abandoned", id=request_id, pid=running.process.pid)
                break
            time.sleep(min(0.1, self.settings.poll_seconds))
        self._remove_launcher_temporaries()
        self.journal("stopped")

    @property
    def running_ids(self) -> tuple[str, ...]:
        return tuple(self._running)

    # -- loop parts ------------------------------------------------------------

    def _beat(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last_heartbeat >= self.settings.heartbeat_interval_seconds:
            protocol.write_atomically(
                self.spool, self.spool / protocol.HEARTBEAT_FILE, f"{int(time.time())}\n"
            )
            self._last_heartbeat = now

    def _handle_cancellations(self) -> None:
        for path in sorted((self.spool / protocol.CANCEL_DIR).iterdir()):
            request_id = path.name
            status = protocol.EXIT_TIMEOUT
            try:
                text = path.read_text(encoding="utf-8")
                for line in text.splitlines():
                    key, _, value = line.partition("=")
                    if key == "status" and value.isdigit() and int(value) <= 255:
                        status = int(value)
            except OSError:
                pass
            running = self._running.get(request_id)
            if running is not None:
                self._terminate(running, status, "the bridge gave up waiting")
                self.journal("cancel", id=request_id, status=status)
            path.unlink(missing_ok=True)

    def _reap(self) -> None:
        now = time.monotonic()
        for request_id, running in list(self._running.items()):
            returncode = running.process.poll()
            if returncode is None:
                if running.kill_at is not None and now >= running.kill_at and not running.killed:
                    _signal_group(running.process, signal.SIGKILL)
                    running.killed = True
                continue
            self._record_return(request_id, running, returncode)
            self._finish(request_id, running, returncode=returncode)

    def _record_return(self, request_id: str, running: _RunningStep, returncode: int) -> None:
        """Journal ``srun_returned`` for a step whose process has just been seen to exit.

        Called the moment ``poll()`` reports the exit, before the validity check, the evidence record
        and the done file. Records what the launcher observed, on its own clock: the wall-clock time of
        the observation and the monotonic seconds since the process was started. Whether the launcher
        had asked the step to stop (SIGTERM) or killed it (SIGKILL) is recorded, because then the step's
        tasks need not have ended when ``srun`` did. Never raises and never changes the step's status.
        """

        observed_monotonic = time.monotonic()
        observed_wall = time.time()
        running.returned = {
            "observed_at": round(observed_wall, 6),
            "observed_monotonic": round(observed_monotonic, 6),
            "monotonic_seconds": (None if running.popen_monotonic is None
                                  else round(observed_monotonic - running.popen_monotonic, 6)),
            "launcher_instance": self.instance,
            "returncode": returncode,
            "stop_requested": running.stop_status is not None,
            "killed": running.killed,
        }
        self._journal_or_report("srun_returned", id=request_id, step=running.request.step, slot=running.slot,
                                **running.returned)

    def _finish(self, request_id: str, running: _RunningStep, *, returncode: int | None) -> None:
        """Write the done file for a step and forget it. ``returncode`` is None if it never exited."""

        if running.stop_status is not None:
            status = running.stop_status
        elif returncode is not None:
            status = _exit_status(returncode)
        else:
            status = protocol.EXIT_STOPPED
        running.log.close()
        reason = running.stop_reason
        validity = None
        validity_line = None
        if self.settings.step_validity:
            validity, validity_line = self._check_validity(request_id, running, returncode)
            if validity["classification"] != step_validity.VALID:
                if status == 0:
                    status = _VALIDITY_EXIT_STATUS[validity["classification"]]
                if not reason:
                    reason = "; ".join(validity["reasons"])
        finished_wall = time.time()
        evidence = self._archive_evidence(request_id, running, returncode=returncode, status=status,
                                          reason=reason, validity=validity, validity_line=validity_line,
                                          finished=finished_wall)
        self._write_done(
            request_id,
            status,
            request=running.request,
            argv=running.argv,
            started=running.started_wall,
            returncode=returncode,
            reason=reason,
            validity=None if validity is None else validity["classification"],
            evidence=evidence,
        )
        (self.spool / protocol.CLAIMED_DIR / f"{request_id}{protocol.REQUEST_SUFFIX}").unlink(
            missing_ok=True
        )
        del self._running[request_id]
        self.journal(
            "finished",
            id=request_id,
            slot=running.slot,
            step=running.request.step,
            calcfold=str(running.calcfold),
            status=status,
            returncode=returncode,
            seconds=round(time.time() - running.started_wall, 3),
            reason=reason,
            validity=None if validity is None else validity["classification"],
        )

    def _check_validity(
        self, request_id: str, running: _RunningStep, returncode: int | None
    ) -> tuple[dict, str | None]:
        """Classify a finished step, withhold its output if it does not count, record it.

        Returns the verdict and the exact line appended to the CalcFold's record (None if
        that append failed). Never raises: a failure of the check itself makes the step invalid.
        """

        try:
            result = step_validity.evaluate_step(
                running.request.step,
                running.calcfold,
                returncode=returncode,
                stopped=running.stop_status is not None,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed
            result = {
                "step": running.request.step,
                "classification": step_validity.INVALID_EVIDENCE,
                "reasons": [f"validity check failed: {type(exc).__name__}: {exc}"],
                "returncode": returncode,
            }
        result = {"id": request_id, "calcfold": str(running.calcfold), **result}
        if result["classification"] != step_validity.VALID and returncode is not None:
            # A process that never exited (abandoned at shutdown) may still be
            # writing; its files are left alone.
            archive = self.settings.search_dir / step_validity.ARCHIVE_DIR / request_id
            try:
                result["archived_to"] = str(archive)
                result["files"] = step_validity.withhold_outputs(running.calcfold, archive, request_id)
                step_validity.write_json_atomically(archive / "validity.json", result)
            except OSError as exc:
                result["withhold_error"] = f"{type(exc).__name__}: {exc}"
        line: str | None = json.dumps(result, sort_keys=True, default=str)
        try:
            _append_line(running.calcfold / step_validity.CALCFOLD_RECORD_FILE, line)
        except OSError as exc:
            line = None
            self.journal("validity_record_failed", id=request_id, error=str(exc))
        self.journal(
            "validity",
            id=request_id,
            step=running.request.step,
            classification=result["classification"],
            reasons=result.get("reasons", []),
        )
        return result, line

    def _archive_evidence(
        self,
        request_id: str,
        running: _RunningStep,
        *,
        returncode: int | None,
        status: int,
        reason: str,
        validity: dict | None,
        validity_line: str | None,
        finished: float,
    ) -> str | None:
        """Commit the step's evidence record; return its SHA-256, or None if it could not be committed.

        Runs before the done file is written. Never raises and never changes the step's status:
        a missing record is reported (journal ``evidence_write_failed``) and shows up as missing
        evidence in the post-run analysis.
        """

        try:
            if returncode is None:
                # A process that never exited may still be writing: its output is not read.
                output, output_bytes = {"file": evidence_archive.OUTPUT_STRUCTURE, "present": False,
                                         "reason": "not read: the step's process never exited"}, None
            else:
                source = running.calcfold / evidence_archive.OUTPUT_STRUCTURE
                for entry in (validity or {}).get("files") or []:
                    if entry.get("name") == evidence_archive.OUTPUT_STRUCTURE and entry.get("withheld_as"):
                        source = running.calcfold / entry["withheld_as"]
                output, output_bytes = evidence_archive.read_structure(
                    source, name=evidence_archive.OUTPUT_STRUCTURE)
                output["withheld"] = source.name != evidence_archive.OUTPUT_STRUCTURE
            log_path = self.spool / protocol.LOGS_DIR / f"{request_id}.log"
            try:
                step_log = {"file": log_path.name, "bytes": log_path.stat().st_size,
                            "sha256": evidence_archive.sha256_file(log_path)}
            except OSError as exc:
                step_log = {"file": log_path.name, "present": False, "reason": type(exc).__name__}
            record = evidence_archive.build_record(
                request_id=request_id, step=running.request.step, calcfold=running.calcfold,
                created=running.request.created, slot=running.slot, argv=running.argv,
                started=running.started_wall, finished=finished, returncode=returncode, status=status,
                popen=running.popen_wall, popen_monotonic=running.popen_monotonic, returned=running.returned,
                reason=reason, validity=validity, validity_record_line=validity_line, step_log=step_log,
                input_structure=running.input_structure, output_structure=output,
                input_incar=running.input_incar, incar_appended=running.incar_appended,
                dispersion_decision=running.dispersion_decision,
            )
            files = {}
            if running.input_bytes is not None:
                files[evidence_archive.INPUT_STRUCTURE] = running.input_bytes
            if running.incar_bytes is not None:
                files[evidence_archive.INPUT_INCAR] = running.incar_bytes
            if output_bytes is not None:
                files[evidence_archive.OUTPUT_STRUCTURE] = output_bytes
            result = evidence_archive.commit(
                evidence_archive.archive_root(self.settings.search_dir), record, files)
        except Exception as exc:  # noqa: BLE001 - archiving must never change what USPEX is told
            self._journal_or_report("evidence_write_failed", id=request_id, error=f"{type(exc).__name__}: {exc}")
            return None
        self._journal_or_report("evidence", id=request_id, step=running.request.step, outcome=result["outcome"],
                                record_sha256=result["record_sha256"],
                                input_sha256=running.input_structure.get("sha256"),
                                output_sha256=output.get("sha256"))
        return result["record_sha256"]

    def _journal_or_report(self, event: str, **fields) -> None:
        """Journal an evidence event; if the journal cannot be written, say so on stderr and carry on.

        The step's status and done file never depend on this: the evidence path must not stop the
        answer USPEX is waiting for. A line starting with :data:`CRITICAL_MARKER` lands in the job's
        SLURM output, which the post-run collector copies and the analysis reads.
        """

        try:
            self.journal(event, **fields)
        except Exception as exc:  # noqa: BLE001
            try:
                print(f"{CRITICAL_MARKER}: could not journal {event} {json.dumps(fields, sort_keys=True, default=str)}"
                      f": {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            except Exception:  # noqa: BLE001 - nothing further can be done without stopping the step
                pass

    def _start_requests(self) -> None:
        requests_dir = self.spool / protocol.REQUESTS_DIR
        pending: list[tuple[int, str, Path, StepRequest]] = []
        for path in requests_dir.iterdir():
            request_id = protocol.request_id_from_filename(path.name)
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                continue  # withdrawn by its bridge while we looked
            except OSError as exc:
                self._reject(path, request_id, f"unreadable request: {exc}")
                continue
            if request_id is None:
                self._reject(path, None, "file name is not '<id>.req'")
                continue
            try:
                request = protocol.parse_request(text, expected_id=request_id)
            except protocol.RequestError as exc:
                self._reject(path, request_id, f"malformed request: {exc}")
                continue
            if request_id in self._claimed_ids or self._done_path(request_id).exists():
                self._reject(path, None, "duplicate request id")
                continue
            calcfold = request.calcfold.resolve()
            if not calcfold.is_relative_to(self._search_root) or not calcfold.is_dir():
                self._reject(
                    path,
                    request_id,
                    f"CalcFold {request.calcfold} is not a directory inside {self._search_root}",
                )
                continue
            pending.append((request.created, request_id, path, request))

        busy = {running.calcfold for running in self._running.values()}
        for _created, request_id, path, request in sorted(pending, key=lambda item: item[:2]):
            if len(self._running) >= self.settings.max_parallel:
                break
            calcfold = request.calcfold.resolve()
            if calcfold in busy:
                continue  # never two steps in one CalcFold; try again next pass
            claimed = self.spool / protocol.CLAIMED_DIR / path.name
            try:
                os.rename(path, claimed)
            except FileNotFoundError:
                continue  # withdrawn by its bridge
            self._claimed_ids.add(request_id)
            if self._start(request, calcfold):
                busy.add(calcfold)

    def _free_slot(self) -> int:
        used = {running.slot for running in self._running.values()}
        return min(slot for slot in range(self.settings.max_parallel) if slot not in used)

    def _start(self, request: StepRequest, calcfold: Path) -> bool:
        slot = self._free_slot()
        argv = self.settings.argv_for_step(request.step)
        slot_environment = self.settings.environment_for_slot(request.step, slot)
        environment = {**self._step_environment, **slot_environment}
        log_path = self.spool / protocol.LOGS_DIR / f"{request.request_id}.log"
        started = time.time()
        incar_appended = None
        dispersion_decision = None
        dispersion = self.settings.dispersion
        try:
            if dispersion and request.step == int(dispersion["step"]):
                dispersion_decision = complete_candidate_dispersion(
                    calcfold, dispersion, command=self.settings.dispersion_check_command,
                    timeout=self.settings.dispersion_check_timeout_seconds,
                )
                if dispersion_decision["applied"]:
                    incar_appended = f"IVDW = {int(dispersion_decision['incar_effect']['IVDW'])}"
            if request.step in self.settings.start_moments:
                magmom = complete_candidate_incar(
                    calcfold, self.settings.start_moments[request.step],
                    noncollinear=request.step in self.settings.noncollinear_steps,
                )
                incar_appended = magmom if incar_appended is None else f"{incar_appended}\n{magmom}"
        except CandidateIncarError as exc:
            self._write_done(
                request.request_id,
                CANDIDATE_INCAR_REFUSED,
                request=request,
                argv=argv,
                started=started,
                reason=f"step not started, its INCAR cannot be completed for this candidate: {exc}",
            )
            (self.spool / protocol.CLAIMED_DIR / f"{request.request_id}{protocol.REQUEST_SUFFIX}").unlink(
                missing_ok=True
            )
            self.journal("candidate_incar_refused", id=request.request_id, error=str(exc))
            return False
        launch_record = {
            "time": round(started, 3),
            "id": request.request_id,
            "step": request.step,
            "slot": slot,
            "launch_mode": self.settings.launch_mode,
            "argv": argv,
            "cwd": str(calcfold),
            "environment_set": {**MPI_ENVIRONMENT_OVERRIDES, **slot_environment},
            "environment_removed": self._removed_environment,
            "output_log": str(log_path),
            **({"incar_appended": incar_appended} if incar_appended else {}),
            **({"dispersion_decision": dispersion_decision} if dispersion_decision else {}),
        }
        try:
            _append_line(calcfold / LAUNCH_RECORD_FILE, json.dumps(launch_record, sort_keys=True))
        except OSError as exc:
            self.journal("launch_record_failed", id=request.request_id, error=str(exc))
        # The input structure, as it is before VASP starts (VASP does not rewrite POSCAR).
        input_structure, input_bytes = evidence_archive.read_structure(
            calcfold / evidence_archive.INPUT_STRUCTURE, name=evidence_archive.INPUT_STRUCTURE)
        # The INCAR VASP runs, with any per-candidate MAGMOM already appended.
        input_incar, incar_bytes = evidence_archive.read_structure(
            calcfold / evidence_archive.INPUT_INCAR, name=evidence_archive.INPUT_INCAR)
        log = open(log_path, "ab")
        popen_monotonic = time.monotonic()
        popen_wall = time.time()
        try:
            process = subprocess.Popen(
                argv,
                cwd=calcfold,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            log.close()
            self._write_done(
                request.request_id,
                EXIT_COMMAND_NOT_STARTED,
                request=request,
                argv=argv,
                started=started,
                reason=f"command could not be started: {exc}",
            )
            (self.spool / protocol.CLAIMED_DIR / f"{request.request_id}{protocol.REQUEST_SUFFIX}").unlink(
                missing_ok=True
            )
            self.journal("start_failed", id=request.request_id, error=str(exc))
            return False
        self._running[request.request_id] = _RunningStep(
            request=request,
            calcfold=calcfold,
            argv=argv,
            slot=slot,
            process=process,
            log=log,
            started_wall=started,
            popen_wall=popen_wall,
            popen_monotonic=popen_monotonic,
            input_structure=input_structure,
            input_bytes=input_bytes,
            input_incar=input_incar,
            incar_bytes=incar_bytes,
            incar_appended=incar_appended,
            dispersion_decision=dispersion_decision,
        )
        self.journal(
            "started_step",
            id=request.request_id,
            step=request.step,
            slot=slot,
            calcfold=str(calcfold),
            argv=argv,
            environment_set=launch_record["environment_set"],
            pid=process.pid,
            popen_time=round(popen_wall, 6),
            popen_monotonic=round(popen_monotonic, 6),
            launcher_instance=self.instance,
        )
        return True

    # -- helpers ---------------------------------------------------------------

    def _terminate(self, running: _RunningStep, status: int, reason: str) -> None:
        if running.stop_status is None:
            running.stop_status = status
            running.stop_reason = reason
        if running.kill_at is None:
            _signal_group(running.process, signal.SIGTERM)
            running.kill_at = time.monotonic() + self.settings.kill_grace_seconds

    def _reject(self, path: Path, request_id: str | None, reason: str) -> None:
        target = self.spool / protocol.REJECTED_DIR / f"{path.name}.{time.time_ns()}"
        try:
            os.rename(path, target)
        except FileNotFoundError:
            return
        if request_id is not None and not self._done_path(request_id).exists():
            self._write_done(request_id, protocol.EXIT_REJECTED, reason=reason)
        self.journal("rejected", file=path.name, reason=reason)

    def _done_path(self, request_id: str) -> Path:
        return self.spool / protocol.DONE_DIR / f"{request_id}{protocol.DONE_SUFFIX}"

    def _write_done(
        self,
        request_id: str,
        status: int,
        *,
        request: StepRequest | None = None,
        argv: Sequence[str] | None = None,
        started: float | None = None,
        returncode: int | None = None,
        reason: str = "",
        validity: str | None = None,
        evidence: str | None = None,
    ) -> None:
        lines = [f"status={status}", f"id={request_id}"]
        if request is not None:
            lines += [f"step={request.step}", f"calcfold={request.calcfold}"]
        if argv is not None:
            lines.append(f"command={shlex.join(argv)}")
        if returncode is not None:
            lines.append(f"returncode={returncode}")
        if started is not None:
            lines += [f"started={started:.3f}", f"finished={time.time():.3f}"]
        if validity is not None:
            lines.append(f"validity={validity}")
        if evidence is not None:
            lines.append(f"evidence={evidence}")
        if reason:
            lines.append("reason=" + reason.replace("\n", " "))
        protocol.write_atomically(self.spool, self._done_path(request_id), "\n".join(lines) + "\n")

    def journal(self, event: str, **fields) -> None:
        """Append one event to ``<spool>/launcher.jsonl`` (one JSON object per line)."""

        record = {"time": round(time.time(), 3), "event": event, **fields}
        _append_line(self.spool / protocol.JOURNAL_FILE, json.dumps(record, sort_keys=True))

    def _remove_launcher_temporaries(self) -> None:
        for path in (self.spool / protocol.TMP_DIR).glob(".launcher-*"):
            path.unlink(missing_ok=True)


def _append_line(path: Path, line: str) -> None:
    """Append one line with a single ``write`` in append mode, so lines never interleave."""

    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(descriptor, (line + "\n").encode("utf-8"))
    finally:
        os.close(descriptor)


_VALIDITY_EXIT_STATUS = {
    step_validity.INVALID_CONVERGENCE: protocol.EXIT_INVALID_CONVERGENCE,
    step_validity.INVALID_EVIDENCE: protocol.EXIT_INVALID_EVIDENCE,
    # A failed execution keeps VASP's own non-zero status; this is only used
    # if a stopped step somehow reports 0.
    step_validity.EXECUTION_FAILED: protocol.EXIT_STOPPED,
}


def _exit_status(returncode: int) -> int:
    """Map a ``Popen`` return code to a shell-style exit status (signal n -> 128 + n)."""

    if returncode < 0:
        return min(128 - returncode, 255)
    return min(returncode, 255)


def _signal_group(process: subprocess.Popen, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


# -- master and launcher together ----------------------------------------------


def install_stop_signal_handlers(event: threading.Event) -> dict[int, object]:
    """Set ``event`` on SIGTERM and SIGINT. Returns the previous handlers.

    Must be called from the main thread. SLURM sends SIGTERM to the job's
    processes when the job ends or is cancelled.
    """

    previous = {}
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.signal(signum, lambda *_: event.set())
    return previous


def run_search(
    master_argv: Sequence[str],
    master_env: Mapping[str, str],
    master_cwd: Path,
    settings: LauncherSettings,
    *,
    master_log: Path,
    stop_event: threading.Event | None = None,
) -> int:
    """Start the USPEX master and run the launch loop until the master exits.

    The spool is prepared before the master starts. If ``stop_event`` is set
    first (for example by ``install_stop_signal_handlers`` on SIGTERM), the
    master is stopped first (SIGTERM, then SIGKILL after the grace period) so
    it does not record the stopped steps as finished relaxations, then the
    launcher. Returns the master's exit status, or 123 if it was stopped.

    ``master_argv``/``master_env``/``master_cwd`` normally come from
    ``backend.structure_search.bridge.master.build_master_command``.
    """

    event = stop_event or threading.Event()
    launcher = Launcher(settings)
    launcher.prepare()
    with open(master_log, "ab") as log:
        master = subprocess.Popen(
            list(master_argv),
            cwd=master_cwd,
            env=dict(master_env),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    launcher.journal("master_started", pid=master.pid, argv=list(master_argv))
    stopped = False
    try:
        while master.poll() is None:
            if event.is_set():
                stopped = True
                break
            launcher.poll_once()
            event.wait(settings.poll_seconds)
    finally:
        if master.poll() is None:
            stopped = True
            _signal_group(master, signal.SIGTERM)
            try:
                master.wait(timeout=settings.kill_grace_seconds)
            except subprocess.TimeoutExpired:
                _signal_group(master, signal.SIGKILL)
                master.wait()
        launcher.journal("master_finished", returncode=master.returncode, stopped=stopped)
        launcher.shutdown()
    return protocol.EXIT_STOPPED if stopped else _exit_status(master.returncode)


# -- command line (manual pilots) ----------------------------------------------


def _parse_ranks_per_step(values: Sequence[str]) -> dict[int, int]:
    result = {}
    for value in values:
        step, separator, ranks = value.partition("=")
        if not separator or not step.isdigit() or not ranks.isdigit():
            raise argparse.ArgumentTypeError(f"expected STEP=RANKS, got {value!r}")
        result[int(step)] = int(ranks)
    return result


def treatment_launch_settings(treatments: Mapping | None) -> dict:
    """``noncollinear_steps`` and ``start_moments`` from a plan's ``bmd_treatments`` record (or None)."""

    steps = (treatments or {}).get("steps") or []
    return {
        "noncollinear_steps": frozenset(int(row["step"]) for row in steps if row.get("noncollinear")),
        "start_moments": {
            int(row["step"]): [[element, moment] for element, moment in row["start_moments"].items()]
            for row in steps if row.get("start_moments")
        },
    }


def dispersion_launch_settings(screening_and_ranking: Mapping | None) -> dict:
    """``dispersion`` from a plan's ``screening_and_ranking`` record (INCAR policy v5), or None for older plans."""

    rule = (screening_and_ranking or {}).get("per_candidate_dispersion")
    return {"dispersion": dict(rule) if rule else None}


def _treatment_settings_from_plan(path: Path | None, noncollinear_steps: Sequence[int]) -> dict:
    if path is None:
        return {"noncollinear_steps": frozenset(noncollinear_steps)}
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    record = record.get("record", record)
    screening = record["screening_and_ranking"]
    return {**treatment_launch_settings(screening.get("bmd_treatments")), **dispersion_launch_settings(screening)}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the launch loop alone until SIGTERM or SIGINT.

    For manual pilots on POWER (#59). The VASP steps get this process's
    environment (load the modules first); the application passes an explicit
    environment through ``LauncherSettings`` instead.
    """

    parser = argparse.ArgumentParser(
        prog="python -m backend.structure_search.bridge.launcher",
        description="Run USPEX bridge requests as host job steps.",
    )
    parser.add_argument("--spool", required=True, type=Path)
    parser.add_argument("--search-dir", required=True, type=Path)
    parser.add_argument("--max-parallel", required=True, type=int)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("--launch-mode", choices=LAUNCH_MODES, default=SRUN_STEPS)
    parser.add_argument("--mem", help="memory per srun step, for example 200G (default: from node memory)")
    parser.add_argument("--node-memory-mb", type=int, help="default: SLURM_MEM_PER_NODE")
    parser.add_argument(
        "--memory-margin-fraction", type=float, default=DEFAULT_MEMORY_MARGIN_FRACTION
    )
    parser.add_argument("--sockets", type=int, default=DEFAULT_SOCKETS)
    parser.add_argument("--cores-per-socket", type=int, default=DEFAULT_CORES_PER_SOCKET)
    parser.add_argument("--ranks-per-step", nargs="*", default=[], metavar="STEP=RANKS")
    parser.add_argument("--command-template", help="default: depends on --launch-mode")
    parser.add_argument("--noncollinear-step", type=int, action="append", default=[], metavar="STEP",
                        help="a step carrying BMD's SOC treatment (vasp_ncl); repeatable")
    parser.add_argument("--treatments-from-plan", type=Path, metavar="PLAN_JSON",
                        help="take non-collinear steps and start moments from a search plan's bmd_treatments")
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--heartbeat-interval-seconds", type=float, default=10.0)
    parser.add_argument("--kill-grace-seconds", type=float, default=10.0)
    parser.add_argument(
        "--no-step-validity",
        action="store_true",
        help="skip the post-step validity check (transport-only pilots; never for real searches)",
    )
    args = parser.parse_args(argv)

    settings = LauncherSettings(
        spool_dir=args.spool.absolute(),
        search_dir=args.search_dir.absolute(),
        max_parallel=args.max_parallel,
        ranks=args.ranks,
        environment=dict(os.environ),
        launch_mode=args.launch_mode,
        mem=args.mem,
        node_memory_mb=args.node_memory_mb,
        memory_margin_fraction=args.memory_margin_fraction,
        sockets=args.sockets,
        cores_per_socket=args.cores_per_socket,
        ranks_per_step=_parse_ranks_per_step(args.ranks_per_step),
        command_template=args.command_template,
        poll_seconds=args.poll_seconds,
        heartbeat_interval_seconds=args.heartbeat_interval_seconds,
        kill_grace_seconds=args.kill_grace_seconds,
        step_validity=not args.no_step_validity,
        **_treatment_settings_from_plan(args.treatments_from_plan, args.noncollinear_step),
    )
    event = threading.Event()
    install_stop_signal_handlers(event)
    Launcher(settings).run(event)
    return 0


__all__ = [
    "DEFAULT_COMMAND_TEMPLATE",
    "DEFAULT_COMMAND_TEMPLATES",
    "DEFAULT_CORES_PER_SOCKET",
    "DEFAULT_MEMORY_MARGIN_FRACTION",
    "DEFAULT_SOCKETS",
    "LAUNCH_MODES",
    "LAUNCH_RECORD_FILE",
    "MPIRUN_COMMAND_TEMPLATE",
    "MPIRUN_PINNED",
    "SRUN_COMMAND_TEMPLATE",
    "SRUN_STEPS",
    "cpu_range",
    "NodeMemory",
    "NodeMemoryUnavailable",
    "allocated_node_memory",
    "default_step_memory_mb",
    "node_memory_from_environment",
    "node_memory_from_job_record",
    "pinned_slot_first_cores",
    "EXIT_COMMAND_NOT_STARTED",
    "FORBIDDEN_STEP_ENVIRONMENT",
    "Launcher",
    "LauncherSettings",
    "MPI_ENVIRONMENT_OVERRIDES",
    "NONCOLLINEAR_EXECUTABLE",
    "CANDIDATE_INCAR_REFUSED",
    "CandidateIncarError",
    "build_step_argv",
    "complete_candidate_incar",
    "magmom_line",
    "poscar_atom_count",
    "treatment_launch_settings",
    "build_step_environment",
    "install_stop_signal_handlers",
    "main",
    "run_search",
    "slurm_job_environment",
]


if __name__ == "__main__":
    raise SystemExit(main())
