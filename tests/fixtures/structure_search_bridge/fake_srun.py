"""Fake ``srun ... vasp_std|vasp_ncl`` and ``mpirun ... vasp_std|vasp_ncl`` for the launch-bridge tests.

Installed as ``srun`` and as ``mpirun`` on the PATH of the VASP step
environment; it checks the command line for whichever name it was called by. It checks the
command line the launcher built, records what it saw, and writes the two
files USPEX reads after a VASP relaxation (OSZICAR, CONTCAR: POSCAR with a
marker) and the evidence the launcher's validity check reads (vasprun.xml,
OUTCAR), all from ``fake_vasp_outputs.py`` in FAKE_SRUN_FIXTURES.

Environment:
    FAKE_SRUN_RECORDS  directory; one JSON file per call, rewritten at exit
    FAKE_SRUN_CONTROL  JSON file: {"sleep": seconds,
                                   "fail": {"CalcFold2:2": exit_code},
                                   "hang": ["CalcFold1:1"],
                                   "ignore_term": ["CalcFold3:1"],
                                   "variant": {"CalcFold1:4": "nsw"},
                                   "gap": {"CalcFold1:3": 1.0, "*": 0.0},
                                   "messages": {"CalcFold1:5": [["DENTET"], []]}}
    FAKE_SRUN_FIXTURES directory holding fake_vasp_outputs.py
"gap" (eV; "*" for every key) makes the outputs carry that band gap and
record the INCAR's KSPACING in vasprun.xml (fake_vasp_outputs ``gap``).
"messages" lists, for the 1st, 2nd, ... run of a key, the lines printed to
stdout (VASP's messages that Custodian's VaspErrorHandler reads).
"variant" picks the output written for a step that exits 0 (see
fake_vasp_outputs.py; default "valid"). An INCAR line "NELM = 3" (the
validity probe's injection) gives the "nelm" variant.
"hang" sleeps until SIGTERM; "ignore_term" ignores SIGTERM and needs SIGKILL.
The step number comes from the "STEP = n" line the fake USPEX writes in INCAR.
"""

import json
import os
import signal
import sys
import time
from pathlib import Path


def main():
    cwd = Path.cwd()
    argv = sys.argv[1:]
    control = json.loads(Path(os.environ["FAKE_SRUN_CONTROL"]).read_text())
    step = 0
    for line in (cwd / "INCAR").read_text().splitlines():
        if line.startswith("STEP ="):
            step = int(line.split("=")[1])
    key = f"{cwd.name}:{step}"
    record_path = Path(os.environ["FAKE_SRUN_RECORDS"]) / f"{os.getpid()}-{time.time_ns()}.json"
    tool = Path(sys.argv[0]).name
    record = {
        "tool": tool,
        "argv": argv,
        "cwd": str(cwd),
        "key": key,
        "pid": os.getpid(),
        "start": time.time(),
        "end": None,
        "terminated": False,
        "I_MPI_DEBUG": os.environ.get("I_MPI_DEBUG"),
        "I_MPI_PIN_DOMAIN": os.environ.get("I_MPI_PIN_DOMAIN"),
        "I_MPI_PIN_PROCESSOR_LIST": os.environ.get("I_MPI_PIN_PROCESSOR_LIST"),
        "I_MPI_HYDRA_BOOTSTRAP": os.environ.get("I_MPI_HYDRA_BOOTSTRAP"),
        "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME"),
        "incar": (cwd / "INCAR").read_text(),
    }

    def save():
        tmp = record_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        os.replace(tmp, record_path)

    def on_term(signum, frame):
        record["end"] = time.time()
        record["terminated"] = True
        save()
        os._exit(143)

    signal.signal(signal.SIGTERM, on_term)
    save()

    assert argv[-1] in ("vasp_std", "vasp_ncl"), argv
    if tool == "srun":
        assert argv[:2] == ["--exact", "--mpi=pmi2"], argv
    else:
        assert argv[0] == "-n", argv

    if key in control.get("ignore_term", []):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        while True:
            time.sleep(1)
    if key in control.get("hang", []):
        while True:
            time.sleep(1)
    time.sleep(control.get("sleep", 0.2))
    counter = Path(os.environ["FAKE_SRUN_RECORDS"]) / f"runs-{key.replace(':', '_')}"
    run = int(counter.read_text()) + 1 if counter.exists() else 1
    counter.write_text(str(run))
    record["run"] = run
    messages = control.get("messages", {}).get(key, [])
    for line in (messages[run - 1] if run <= len(messages) else []):
        print(line, flush=True)

    code = int(control.get("fail", {}).get(key, 0))
    if code == 0:
        sys.path.insert(0, os.environ["FAKE_SRUN_FIXTURES"])
        from fake_vasp_outputs import write_outputs

        energy = -10.0 * step - len(cwd.name)
        variant = control.get("variant", {}).get(key, "valid")
        incar = (cwd / "INCAR").read_text()
        if any(line.replace(" ", "") == "NELM=3" for line in incar.splitlines()):
            variant = "nelm"  # like VASP, the SCF loop stops at the injected NELM
        gaps = control.get("gap", {})
        gap = gaps.get(key, gaps.get("*"))
        kspacing = None
        for line in incar.splitlines():
            name, _, value = line.partition("=")
            if name.strip().upper() == "KSPACING":
                kspacing = float(value.split("#")[0].split("!")[0])
        write_outputs(cwd, step, energy, variant, label=f"relaxed-step-{step}", gap=gap, kspacing=kspacing)
    record["end"] = time.time()
    record["exit"] = code
    save()
    sys.exit(code)


main()
