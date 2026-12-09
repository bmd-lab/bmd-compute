"""Fake USPEX master for the launch-bridge tests.

Behaves like USPEX 25 with whichCluster = 0 as far as the bridge can tell:
it creates CalcFold<i> directories, and for each structure runs the
relaxation steps in order, calling ``sh bmd_bridge.sh <step>`` in the
CalcFold (the commandExecutable) and waiting for it. Up to --parallel
structures are relaxed at once (numParallelCalcs). After each step it reads
OSZICAR and CONTCAR, and copies CONTCAR to POSCAR for the next step, as
USPEX does. A step with a non-zero exit status ends that structure's chain.
With --remove-calcfolds it removes each CalcFold as soon as its chain has
ended (its last bridge call returned): earlier than USPEX's own clean-up of a
generation's CalcFolds, so the earliest removal USPEX could make.

Writes <search dir>/fake_uspex_results.json:
    {"CalcFold1": {"exit_codes": [0, 0], "energies": [...], "final_poscar": "..."}}
"""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


POSCAR = """{name}
1.0
3.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 3.0
Si
1
Direct
0.0 0.0 0.0
"""


def relax(folder: Path, bridge: str, steps: int, remove: bool = False, specific: Path | None = None) -> dict:
    result = {"exit_codes": [], "energies": [], "final_poscar": None}
    for step in range(1, steps + 1):
        # As USPEX copies Specific/INCAR_<step> unchanged (with the fake's STEP line).
        shared = specific / f"INCAR_{step}" if specific else None
        extra = shared.read_text() if shared and shared.exists() else ""
        (folder / "INCAR").write_text(f"STEP = {step}\n{extra}")
        for name in ("OSZICAR", "CONTCAR"):
            (folder / name).unlink(missing_ok=True)
        completed = subprocess.run(["sh", bridge, str(step)], cwd=folder)
        result["exit_codes"].append(completed.returncode)
        if completed.returncode != 0:
            break
        last = (folder / "OSZICAR").read_text().splitlines()[-1]
        result["energies"].append(float(last.split("E0=")[1].split()[0]))
        (folder / "POSCAR").write_text((folder / "CONTCAR").read_text())
    result["final_poscar"] = (folder / "POSCAR").read_text().splitlines()[0]
    if remove:
        shutil.rmtree(folder)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", required=True, type=Path)
    parser.add_argument("--bridge", required=True)
    parser.add_argument("--structures", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--parallel", type=int, required=True)
    parser.add_argument("--remove-calcfolds", action="store_true")
    parser.add_argument("--specific", type=Path, help="directory of INCAR_<step> files to copy")
    args = parser.parse_args()

    folders = []
    for index in range(1, args.structures + 1):
        folder = args.search_dir / f"CalcFold{index}"
        folder.mkdir(exist_ok=True)
        (folder / "POSCAR").write_text(POSCAR.format(name=folder.name))
        folders.append(folder)

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        results = dict(
            zip(
                (folder.name for folder in folders),
                pool.map(lambda folder: relax(folder, args.bridge, args.steps, args.remove_calcfolds, args.specific),
                         folders),
            )
        )

    out = args.search_dir / "fake_uspex_results.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=1, sort_keys=True))
    os.replace(tmp, out)


main()
