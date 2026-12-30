from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.calculations.registry import CalculationValidationError
from backend.calculations.resource_policy import (
    AUTOMATIC_NCORE_STAGE_TYPES,
    stage_allows_automatic_ncore,
)
from backend.config import (
    DEFAULT_ACCOUNT,
    DEFAULT_PARTITION,
    DEFAULT_QOS,
    DEFAULT_RESOURCES,
    STRUCTURE_SEARCH_CORES_PER_SOCKET,
    STRUCTURE_SEARCH_EXCLUDED_NODES,
    STRUCTURE_SEARCH_EXCLUSIVE_NODE,
    STRUCTURE_SEARCH_JOB_MEMORY,
    STRUCTURE_SEARCH_NODE_SOCKETS,
    STRUCTURE_SEARCH_PARALLEL_RELAXATIONS,
    STRUCTURE_SEARCH_RANKS_PER_RELAXATION,
)


ALLOWED_CPU_COUNTS = (24, 48, 72, 96, 120, 144, 168, 192)
ALLOWED_MEMORY_GB = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 512)
ALLOWED_QUEUES = (DEFAULT_PARTITION,)
# Automatic NCORE for eligible stages (backend.calculations.resource_policy).
# Reduced from 8 to 4 as a reliability correction: a 16-atom Si HSE06 static
# (VASP 6.4.1, 24 ranks, ENCUT 620, PRECFOCK Accurate) aborted at
# initialisation with NCORE = 8 (SET_INDPW_FULL), but initialised and ran with
# NCORE = 4 (fastest, lowest memory of the working settings) and with NCORE
# unset (about 2.3x the memory). NCORE = 4 divides every ALLOWED_CPU_COUNTS
# value. This is one data point, not a performance optimum for every system.
DEFAULT_NCORE = 4
# SLURM walltime as H:MM:SS (hours may exceed 24). The upper limit is the
# 100-day maximum of the owner100d QOS that BMD Compute submits under; SLURM
# would reject longer requests at submission.
WALLTIME_PATTERN = re.compile(r"^([0-9]{1,4}):([0-5][0-9]):([0-5][0-9])$")
MAX_WALLTIME_SECONDS = 100 * 24 * 3600


@dataclass(frozen=True)
class ExecutionResources:
    nodes: int = DEFAULT_RESOURCES["nodes"]
    cpus: int = DEFAULT_RESOURCES["ntasks"]
    memory_gb: int = DEFAULT_RESOURCES["mem_gb"]
    walltime: str = DEFAULT_RESOURCES["walltime"]
    queue: str = DEFAULT_PARTITION
    account: str = DEFAULT_ACCOUNT

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", _positive_int(self.nodes, "nodes"))
        object.__setattr__(self, "cpus", _allowed_cpu_count(self.cpus))
        object.__setattr__(self, "memory_gb", _allowed_memory_gb(self.memory_gb))
        object.__setattr__(self, "walltime", validate_walltime(self.walltime))
        object.__setattr__(self, "queue", validate_queue(self.queue))
        object.__setattr__(self, "account", _nonempty_text(self.account, "account"))

    @property
    def ntasks(self) -> int:
        return self.cpus

    @property
    def mem_gb(self) -> int:
        return self.memory_gb

    @property
    def partition(self) -> str:
        return self.queue

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes,
            "ntasks": self.ntasks,
            "mem_gb": self.mem_gb,
            "walltime": self.walltime,
            "partition": self.partition,
            "account": self.account,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "ExecutionResources":
        values = dict(data or {})
        return cls(
            nodes=values.get("nodes", DEFAULT_RESOURCES["nodes"]),
            cpus=values.get("cpus", values.get("ntasks", DEFAULT_RESOURCES["ntasks"])),
            memory_gb=values.get(
                "memory_gb",
                values.get("mem_gb", DEFAULT_RESOURCES["mem_gb"]),
            ),
            walltime=values.get("walltime", DEFAULT_RESOURCES["walltime"]),
            queue=values.get("queue", values.get("partition", DEFAULT_PARTITION)),
            account=values.get("account", DEFAULT_ACCOUNT),
        )


# SLURM hostlist expression for --exclude, e.g. "compute-0-[332-333],compute-0-7".
# Restricted to characters that are safe on an #SBATCH line.
_HOSTLIST_PATTERN = re.compile(r"^[A-Za-z0-9._\-]+(\[[0-9,\-]+\])?(,[A-Za-z0-9._\-]+(\[[0-9,\-]+\])?)*$")
STRUCTURE_SEARCH_RESOURCE_PRESET = "structure_search_exclusive_node"
STRUCTURE_SEARCH_SHARED_RESOURCE_PRESET = "structure_search_shared_node"
_SLURM_MEMORY_PATTERN = re.compile(r"^[1-9][0-9]*[KMGT]?$")
# One host-list item: a name, optionally ending in a bracketed list of numbers
# and ranges (compute-0-[332-333,7]).
_HOSTLIST_ITEM = re.compile(r"^([A-Za-z0-9._\-]+)(?:\[([0-9,\-]+)\])?$")
# Per-search additional exclusions are for a few misbehaving nodes, not for
# steering a search onto particular nodes.
MAX_ADDITIONAL_EXCLUDED_NODES = 64


def _split_hostlist(text: str) -> list[str]:
    items, depth, current = [], 0, ""
    for character in text:
        if character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
        if character == "," and depth == 0:
            items.append(current)
            current = ""
        else:
            current += character
    items.append(current)
    return items


def expand_hostlist(text: str, *, limit: int = 4096) -> list[str]:
    """The host names of a SLURM host list (``compute-0-[332-333],compute-0-7``), in order.

    Supports the forms ``_HOSTLIST_PATTERN`` accepts: names, optionally ending in
    one bracketed list of numbers and ascending ranges; zero padding is kept
    (``n[01-03]`` gives ``n01 n02 n03``). Raises ``ValueError`` for anything else
    or for more than ``limit`` names.
    """

    text = str(text or "").strip()
    if not text:
        return []
    if not _HOSTLIST_PATTERN.fullmatch(text):
        raise ValueError(f"{text!r} is not a SLURM host list")
    names: list[str] = []
    for item in _split_hostlist(text):
        match = _HOSTLIST_ITEM.fullmatch(item)
        if not match:
            raise ValueError(f"{item!r} is not a SLURM host-list item")
        prefix, ranges = match.groups()
        if ranges is None:
            names.append(prefix)
            continue
        for part in ranges.split(","):
            low, separator, high = part.partition("-")
            if not low.isdigit() or (separator and not high.isdigit()):
                raise ValueError(f"{part!r} is not a number or range in {item!r}")
            width = len(low) if low.startswith("0") and len(low) > 1 else 0
            first, last = int(low), int(high) if separator else int(low)
            if last < first:
                raise ValueError(f"The range {part!r} in {item!r} is descending")
            if last - first + 1 + len(names) > limit:
                raise ValueError(f"The host list names more than {limit} nodes")
            names += [f"{prefix}{number:0{width}d}" for number in range(first, last + 1)]
        if len(names) > limit:
            raise ValueError(f"The host list names more than {limit} nodes")
    return names


def _natural_key(name: str):
    return [int(part) if part.isdigit() else part for part in re.split(r"([0-9]+)", name)]


def merge_excluded_nodes(default: str, additional) -> tuple[str, str]:
    """``(effective, additional_canonical)`` for a deployment default plus per-search additions.

    ``additional`` is a SLURM host list (or empty/None). It is validated,
    expanded and written canonically as its distinct host names in natural
    order (``compute-0-270``). The effective exclusion is the deployment
    default **unchanged**, followed by the additional names it does not already
    cover; a per-search exclusion can therefore never remove a default node.
    With no additional names the effective exclusion is exactly ``default``.
    """

    default = str(default or "").strip()
    if additional is None or (isinstance(additional, str) and not additional.strip()):
        return default, ""
    if not isinstance(additional, str):
        raise CalculationValidationError(
            "Additional excluded nodes must be given as a SLURM host list (text).",
            suggestion="For example compute-0-270 or compute-0-[270,271].",
        )
    try:
        covered = set(expand_hostlist(default))
    except ValueError as exc:
        raise CalculationValidationError(
            f"The deployment's excluded nodes {default!r} cannot be combined with a per-search exclusion ({exc}).",
            suggestion="Check BMD_SEARCH_EXCLUDED_NODES on this deployment.",
        ) from exc
    try:
        requested = expand_hostlist(additional, limit=MAX_ADDITIONAL_EXCLUDED_NODES)
    except ValueError as exc:
        raise CalculationValidationError(
            f"Additional excluded nodes {additional.strip()!r} are not a usable SLURM host list ({exc}).",
            suggestion=(
                "Use a form such as compute-0-270 or compute-0-[270,271], with at most "
                f"{MAX_ADDITIONAL_EXCLUDED_NODES} nodes."
            ),
        ) from exc
    canonical = sorted(set(requested), key=_natural_key)
    new = [name for name in canonical if name not in covered]
    effective = ",".join(([default] if default else []) + new)
    return effective, ",".join(canonical)


@dataclass(frozen=True)
class StructureSearchResources:
    """SLURM request for one USPEX structure search on one node, whole or shared.

    Used **only** for structure searches (docs/structure_search.md §4). Ordinary
    workflows keep using ``ExecutionResources`` and the automatic estimator,
    and this class is deliberately not accepted where ``ExecutionResources`` is.

    The default request is ``-N 1 --exclusive --mem=0`` under the ``owner100d`` QOS:

    * ``--exclusive``: the whole node, no other job on it.
    * ``--mem=0``: all of the node's memory. The partition's default is 1 GB
      per job, far too little.
    * ``ntasks``: relaxations in parallel x ranks per relaxation (4 x 48 = 192
      by default), so that the job's ``srun`` steps can start that many ranks.

    With ``exclusive=False`` (a shared node) there is no ``--exclusive`` line
    and ``memory`` must be a positive amount (``32G``): ``--mem=0`` on a shared
    node would ask for all of its memory. SLURM then allocates ``ntasks`` cores
    and that memory, and confines the job to them (POWER: ``CR_CORE_MEMORY``,
    ``ConstrainCores``, ``ConstrainRAMSpace``). The launch mode must then be
    ``srun_steps``; that is checked where the launch mode is known
    (``backend.structure_search.search_plan`` and the job).
    * ``exclude``: the effective ``--exclude``. By default the deployment's
      nodes whose core layout differs from the configured sockets x cores per
      socket (compute-0-332/333). A search plan may add nodes
      (:func:`structure_search_resources`, ``additional_exclude``); then
      ``exclude_deployment_default`` and ``exclude_additional`` record the two
      parts, and :meth:`to_dict` reports them. Without additions the request
      and its record are exactly as before.

    The walltime must be given explicitly (H:MM:SS, at most 100 days, the
    owner100d limit). There is no automatic estimate: the estimator is
    calibrated on single PBE stages, and a search's length depends on how many
    generations it runs before it stops.
    """

    walltime: str
    ntasks: int = STRUCTURE_SEARCH_PARALLEL_RELAXATIONS * STRUCTURE_SEARCH_RANKS_PER_RELAXATION
    exclude: str = STRUCTURE_SEARCH_EXCLUDED_NODES
    exclusive: bool = STRUCTURE_SEARCH_EXCLUSIVE_NODE
    memory: str = STRUCTURE_SEARCH_JOB_MEMORY
    queue: str = DEFAULT_PARTITION
    exclude_deployment_default: str | None = None
    exclude_additional: str = ""
    node_cores: int = field(
        default=STRUCTURE_SEARCH_NODE_SOCKETS * STRUCTURE_SEARCH_CORES_PER_SOCKET,
        repr=False,
    )

    nodes = 1
    account = DEFAULT_ACCOUNT
    qos = DEFAULT_QOS

    def __post_init__(self) -> None:
        if self.walltime is None or str(self.walltime).strip().lower() in {"", "auto", "automatic"}:
            raise CalculationValidationError(
                "A structure search needs an explicit walltime.",
                suggestion=(
                    "Enter the walltime as H:MM:SS, at most 2400:00:00 (100 days). "
                    "Structure searches have no automatic walltime estimate."
                ),
            )
        object.__setattr__(self, "walltime", validate_walltime(self.walltime))
        node_cores = _positive_int(self.node_cores, "node cores")
        ntasks = _positive_int(self.ntasks, "tasks")
        if ntasks > node_cores:
            raise CalculationValidationError(
                f"A structure search asks for {ntasks} tasks, but a node has {node_cores} cores.",
                suggestion="Lower the relaxations in parallel or the ranks per relaxation.",
            )
        object.__setattr__(self, "node_cores", node_cores)
        object.__setattr__(self, "ntasks", ntasks)
        exclude = str(self.exclude or "").strip()
        if exclude and not _HOSTLIST_PATTERN.fullmatch(exclude):
            raise CalculationValidationError(
                f"Excluded nodes {exclude!r} is not a SLURM host list.",
                suggestion="Use a form such as compute-0-[332-333],compute-0-7, or leave it empty.",
            )
        object.__setattr__(self, "exclude", exclude)
        additional = str(self.exclude_additional or "").strip()
        if additional:
            default = str(self.exclude_deployment_default or "").strip()
            effective, canonical = merge_excluded_nodes(default, additional)
            if canonical != additional or effective != exclude:
                raise CalculationValidationError(
                    "A structure search's effective excluded nodes must be the deployment default "
                    "followed by its additional nodes.",
                )
            object.__setattr__(self, "exclude_deployment_default", default)
        elif self.exclude_deployment_default is not None:
            raise CalculationValidationError(
                "A deployment-default exclusion is recorded separately only with additional excluded nodes."
            )
        object.__setattr__(self, "exclude_additional", additional)
        object.__setattr__(self, "queue", validate_queue(self.queue))
        if not isinstance(self.exclusive, bool):
            raise CalculationValidationError("A structure search's node exclusivity must be true or false.")
        memory = str(self.memory or "").strip().upper()
        if memory == "0":
            if not self.exclusive:
                raise CalculationValidationError(
                    "A structure search on a shared node needs an explicit memory amount, not --mem=0.",
                    suggestion="Set the job memory to a positive amount such as 32G, or use an exclusive node.",
                )
        elif not _SLURM_MEMORY_PATTERN.fullmatch(memory):
            raise CalculationValidationError(
                f"Job memory {self.memory!r} is not a SLURM memory amount.",
                suggestion="Use a positive amount such as 32G or 32768M (or 0 for a whole exclusive node).",
            )
        object.__setattr__(self, "memory", memory)

    @property
    def preset(self) -> str:
        return STRUCTURE_SEARCH_RESOURCE_PRESET if self.exclusive else STRUCTURE_SEARCH_SHARED_RESOURCE_PRESET

    def to_dict(self) -> dict:
        return {
            "preset": self.preset,
            "nodes": self.nodes,
            "ntasks": self.ntasks,
            "exclusive": self.exclusive,
            "mem": self.memory,
            "walltime": self.walltime,
            "partition": self.queue,
            "account": self.account,
            "qos": self.qos,
            "exclude": self.exclude,
            # Only with per-search additions, so that requests without them keep
            # their record (and every plan digest and acknowledgement) unchanged.
            **(
                {
                    "exclude_deployment_default": self.exclude_deployment_default,
                    "exclude_additional": self.exclude_additional,
                }
                if self.exclude_additional else {}
            ),
        }

    def sbatch_directives(self) -> list[str]:
        """The ``#SBATCH`` lines for this request, in a fixed order."""

        lines = [
            f"#SBATCH -p {self.queue}",
            f"#SBATCH --account={self.account}",
            f"#SBATCH --qos={self.qos}",
            f"#SBATCH --time={self.walltime}",
            f"#SBATCH --nodes={self.nodes}",
            f"#SBATCH --ntasks={self.ntasks}",
            *(["#SBATCH --exclusive"] if self.exclusive else []),
            f"#SBATCH --mem={self.memory}",
        ]
        if self.exclude:
            lines.append(f"#SBATCH --exclude={self.exclude}")
        return lines


def structure_search_resources(
    walltime, *, ntasks: int | None = None, additional_exclude=None
) -> StructureSearchResources:
    """The node request for a structure search with ``walltime`` (configured exclusivity and memory).

    ``ntasks`` is the search's relaxations in parallel x ranks per relaxation; the configured
    product when not given. ``additional_exclude`` is an optional per-search SLURM host list
    added to the deployment's ``STRUCTURE_SEARCH_EXCLUDED_NODES`` (never replacing it); see
    :func:`merge_excluded_nodes`. The deployment setting itself is not changed.
    """

    from backend import config  # read when planning, like SearchRuntimeSettings.from_config

    if ntasks is None:
        ntasks = config.STRUCTURE_SEARCH_PARALLEL_RELAXATIONS * config.STRUCTURE_SEARCH_RANKS_PER_RELAXATION
    default = config.STRUCTURE_SEARCH_EXCLUDED_NODES
    effective, additional = merge_excluded_nodes(default, additional_exclude)
    return StructureSearchResources(
        walltime=walltime,
        ntasks=ntasks,
        exclude=effective,
        exclusive=config.STRUCTURE_SEARCH_EXCLUSIVE_NODE,
        memory=config.STRUCTURE_SEARCH_JOB_MEMORY,
        exclude_deployment_default=default if additional else None,
        exclude_additional=additional,
    )


def default_execution_resources() -> ExecutionResources:
    return ExecutionResources()


def normalize_execution_resources(resources=None) -> ExecutionResources:
    if isinstance(resources, ExecutionResources):
        return resources

    if isinstance(resources, dict):
        return ExecutionResources.from_dict(resources)

    if resources is None:
        return default_execution_resources()

    raise CalculationValidationError(
        "Execution resources could not be interpreted.",
        suggestion="Update the calculation using valid CPU, memory, walltime, and queue values.",
    )


def ncore_for_execution_resources(resources=None) -> int:
    normalize_execution_resources(resources)
    return DEFAULT_NCORE


def walltime_seconds(value) -> int:
    match = WALLTIME_PATTERN.fullmatch(str(value or "").strip())
    if match is None:
        raise ValueError("walltime must be H:MM:SS")
    hours, minutes, seconds = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def format_walltime(seconds: int) -> str:
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def validate_walltime(value) -> str:
    text = _nonempty_text(value, "walltime")
    try:
        total = walltime_seconds(text)
    except ValueError as exc:
        raise CalculationValidationError(
            "Walltime must be written as hours:minutes:seconds, for example 12:00:00.",
            suggestion="Enter the walltime as H:MM:SS (hours may exceed 24), or leave it on Automatic.",
        ) from exc
    # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
    if total <= 0 or total > MAX_WALLTIME_SECONDS:
        raise CalculationValidationError(
            "Walltime must be greater than zero and at most 2400:00:00 (100 days).",
            suggestion="100 days is the limit of the owner100d QOS. Enter a shorter walltime, or leave it on Automatic.",
        )
    return text


def validate_queue(value) -> str:
    queue = _nonempty_text(value, "queue")
    if queue not in ALLOWED_QUEUES:
        allowed = ", ".join(ALLOWED_QUEUES)
        raise CalculationValidationError(
            f"Queue must be one of: {allowed}.",
            suggestion="Choose one of the listed queues and update the calculation again.",
        )

    return queue



def _positive_int(value, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise CalculationValidationError(
            f"{label.capitalize()} must be a positive integer.",
            suggestion="Enter a whole-number resource value and update the calculation again.",
        ) from exc

    if number < 1:
        raise CalculationValidationError(
            f"{label.capitalize()} must be a positive integer.",
            suggestion="Enter a whole-number resource value greater than zero.",
        )

    return number


def _allowed_cpu_count(value) -> int:
    cpus = _positive_int(value, "CPUs")
    if cpus not in ALLOWED_CPU_COUNTS:
        allowed = ", ".join(str(count) for count in ALLOWED_CPU_COUNTS)
        raise CalculationValidationError(
            f"CPUs must be one of: {allowed}.",
            suggestion="Choose one of the listed CPU counts and update the calculation again.",
        )

    return cpus


def _allowed_memory_gb(value) -> int:
    memory_gb = _positive_int(value, "memory")
    # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
    if memory_gb not in ALLOWED_MEMORY_GB:
        allowed = ", ".join(str(amount) for amount in ALLOWED_MEMORY_GB)
        raise CalculationValidationError(
            f"Memory must be one of: {allowed} GB.",
            suggestion="Choose one of the listed memory amounts and update the calculation again.",
        )

    return memory_gb


def _nonempty_text(value, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise CalculationValidationError(
            f"{label.capitalize()} must not be empty.",
            suggestion="Enter the execution setting and update the calculation again.",
        )

    return text


__all__ = [
    "ALLOWED_CPU_COUNTS",
    "ALLOWED_MEMORY_GB",
    "ALLOWED_QUEUES",
    "AUTOMATIC_NCORE_STAGE_TYPES",
    "DEFAULT_NCORE",
    "MAX_WALLTIME_SECONDS",
    "WALLTIME_PATTERN",
    "ExecutionResources",
    "STRUCTURE_SEARCH_RESOURCE_PRESET",
    "STRUCTURE_SEARCH_SHARED_RESOURCE_PRESET",
    "StructureSearchResources",
    "default_execution_resources",
    "ncore_for_execution_resources",
    "normalize_execution_resources",
    "stage_allows_automatic_ncore",
    "structure_search_resources",
    "expand_hostlist",
    "merge_excluded_nodes",
    "MAX_ADDITIONAL_EXCLUDED_NODES",
    "format_walltime",
    "validate_queue",
    "validate_walltime",
    "walltime_seconds",
]
