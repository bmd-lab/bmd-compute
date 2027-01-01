"""Standalone POWER worker. Run alongside settings.json and input.vasp with ICET 4.0."""

import csv
import json
import logging
import math
import re
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase.build import make_supercell, sort
from ase.data import chemical_symbols
from ase.io import read, write
from ase.neighborlist import neighbor_list
from icet import ClusterSpace
from icet.input_output.logging_tools import logger, set_log_config
from icet.tools.structure_generation import (
    _get_sqs_cluster_vector,
    generate_sqs_from_supercells,
)
from mchammer.calculators.target_vector_calculator import compare_cluster_vectors


def prepare(base, spec):
    """Give each independent sublattice a disjoint occupation alphabet.

    ICET groups identical allowed-symbol sets and keys random probabilities
    by symbol. Relabel repeated symbols in atomic-number order for ICET only.
    """
    base.pbc = True
    groups = spec["groups"]
    owner = np.full(len(base), -1)
    used = set()
    decode = {}
    targets = {}
    allowed = [None] * len(base)
    reserved = set().union(*(g["counts"] for g in groups))
    spare = iter(s for s in chemical_symbols[1:] if s not in reserved)
    for i, g in enumerate(groups):
        names = sorted(
            (s for s, n in g["counts"].items() if n), key=chemical_symbols.index
        )
        codes = names
        if used.intersection(names):
            codes = [next(spare, None) for s in names]
            if None in codes:
                raise ValueError("Too many independent occupation labels for ICET.")
        used.update(codes)
        decode.update(zip(codes, names))
        targets[tuple(sorted(codes))] = {
            c: g["counts"][s] / sum(g["counts"].values()) for c, s in zip(codes, names)
        }
        for j in g["sites"]:
            owner[j] = i
            allowed[j] = codes
    if min(owner) < 0:
        raise ValueError("Missing site assignment.")
    encoded = base.copy()
    encoded.set_chemical_symbols([a[0] for a in allowed])
    encoded.new_array("owner", owner)
    cs = ClusterSpace(encoded, spec["cutoffs"], chemical_symbols=allowed)
    cell = make_supercell(encoded, np.array(spec["matrix"]), wrap=False)
    # ASE make_supercell drops constraints. Cell-major ordering matches repeat.
    from ase.constraints import FixScaled

    cell.set_constraint(
        [
            FixScaled(j, mask=np.logical_not(spec["free"][j % len(base)]))
            for j in range(len(cell))
            if not all(spec["free"][j % len(base)])
        ]
    )
    concentrations = {}
    for sl in cs.get_sublattices(cell):
        if len(sl.chemical_symbols) > 1:
            concentrations[sl.symbol] = targets[tuple(sorted(sl.chemical_symbols))]
    return cs, cell, concentrations, decode


def correlations(cs, atoms, concentrations):
    target = _get_sqs_cluster_vector(cs, concentrations)
    actual = cs.get_cluster_vector(atoms)
    score = float(compare_cluster_vectors(actual, target, cs.as_list))
    rows = []
    for i, orbit in enumerate(cs.as_list):
        if orbit["order"] not in (2, 3):
            continue
        rows.append(
            {
                "order": int(orbit["order"]),
                "component": i,
                "orbit": int(orbit["orbit_index"]),
                "basis": " ".join(map(str, orbit["multicomponent_vector"])),
                "sublattices": " ".join(orbit["sublattices"]),
                "radius": float(orbit["radius"]),
                "target": float(target[i]),
                "actual": float(actual[i]),
                "error": float(abs(actual[i] - target[i])),
            }
        )
    metrics = {
        "Objective": score,
        "Maximum absolute error": max((r["error"] for r in rows), default=0.0),
    }
    for k, label in [(2, "Pair"), (3, "Triplet")]:
        errors = [r["error"] for r in rows if r["order"] == k]
        if errors:
            metrics[label + " RMSE"] = math.sqrt(
                sum(x * x for x in errors) / len(errors)
            )
    radius = 0.0
    for r in rows:
        if r["order"] != 2:
            continue
        if r["error"] >= 1e-5:
            break
        radius = r["radius"]
    metrics["ICET optimal pair radius (Å)"] = radius
    # ICET's reward can stop midway through a multicomponent shell.
    # Only count a whole shell when *all* its components match.
    shells = defaultdict(list)
    for r in rows:
        if r["order"] == 2:
            shells[round(2 * r["radius"], 8)].append(r["error"])
    matched = 0.0
    for distance in sorted(shells):
        if max(shells[distance]) >= 1e-5:
            break
        matched = distance
    metrics["Fully matched pair distance (Å)"] = matched
    return rows, metrics


def short_range_order(atoms, spec):
    # Directed pairs conditioned on the central species and destination
    # sublattice. Keep vacancies as sites until after the analysis.
    owners = atoms.arrays["owner"]
    names = atoms.get_chemical_symbols()
    pairs = defaultdict(Counter)
    ii, jj, dd = neighbor_list("ijd", atoms, spec["cutoffs"][0] + 1e-8)
    for i, j, d in zip(ii, jj, dd):
        pairs[round(float(d), 4), int(owners[i]), int(owners[j]), names[i]][
            names[j]
        ] += 1
    rows = []
    for (d, a, b, s), counts in sorted(pairs.items()):
        group = spec["groups"][b]["counts"]
        for t, n in group.items():
            if n:
                rows.append(
                    {
                        "distance": d,
                        "source": a + 1,
                        "destination": b + 1,
                        "center": s,
                        "neighbor": t,
                        "pairs": counts[t],
                        "total": sum(counts.values()),
                        "alpha": 1
                        - counts[t] / sum(counts.values()) / (n / sum(group.values())),
                    }
                )
    return rows


def table(name, rows, keys):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else keys)
        w.writeheader()
        w.writerows(rows)


class Progress(logging.Handler):
    """Sample ICET's INFO log without altering its random stream or scoring."""

    def __init__(self):
        super().__init__()
        self.points = []

    def emit(self, record):
        m = re.search(r"MC step (\d+)/.*best score: ([-.\deE+]+)", record.getMessage())
        if m:
            self.points.append({"step": int(m[1]), "best": float(m[2])})


def run():
    started = time.monotonic()
    spec = json.loads(Path("settings.json").read_text())
    if version("icet") != spec["versions"]["icet"]:
        raise ValueError("ICET version differs from the reviewed version.")
    base = read("input.vasp", format="vasp")
    cs, cell, concentrations, decode = prepare(base, spec)
    print(cs, flush=True)
    print("Target counts", [g["counts"] for g in spec["groups"]], flush=True)
    progress = Progress()
    set_log_config(level="INFO")
    logger.addHandler(progress)
    try:
        sqs = generate_sqs_from_supercells(
            cluster_space=cs,
            supercells=[cell],
            target_concentrations=concentrations,
            n_steps=spec["steps"],
            random_seed=spec["seed"],
        )
    finally:
        logger.removeHandler(progress)
    rows, metrics = correlations(cs, sqs, concentrations)
    progress.points.append({"step": spec["steps"], "best": metrics["Objective"]})
    cell.set_chemical_symbols([decode[x] for x in sqs.get_chemical_symbols()])
    names = np.array(cell.get_chemical_symbols())
    actual = []
    for i, g in enumerate(spec["groups"]):
        counts = Counter(names[cell.arrays["owner"] == i].tolist())
        if counts != Counter(g["counts"]):
            raise RuntimeError("Output composition mismatch on group " + str(i + 1))
        actual.append(dict(counts))
    sro = short_range_order(cell, spec)
    atoms = sort(cell[names != "X"])
    stem = spec["stem"]
    write(stem + ".vasp", atoms, format="vasp", direct=True, vasp5=True)
    write(stem + ".cif", atoms, format="cif")
    table("convergence", progress.points, ["step", "best"])
    table(
        "correlations",
        rows,
        ["order", "component", "orbit", "radius", "target", "actual", "error"],
    )
    table(
        "sro", sro, ["distance", "source", "destination", "center", "neighbor", "alpha"]
    )
    result = {
        "seconds": time.monotonic() - started,
        "counts": actual,
        "metrics": metrics,
        "versions": {k: version(k) for k in ("ase", "icet", "numpy")},
        "labels": decode,
        "correlations": rows,
        "sro": sro,
        "convergence": progress.points,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False))
    print("Verified counts", actual, "Saved", stem, flush=True)


if __name__ == "__main__":
    run()
