"""Parent acquisition, integer stoichiometry and supercell geometry."""

import itertools
import math
import os
import re
from collections import Counter
from importlib.metadata import version
from io import StringIO
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from pymatgen.core import Element
from pymatgen.io.vasp import Poscar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from backend.calculations.resources import validate_queue, validate_walltime
from backend.config import DEFAULT_ACCOUNT
from backend.parser import parse_structure


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Parent(Inputs):
    system: Literal["bulk", "slab"]
    source: Literal["poscar", "cif", "mp", "slurm", "fcc", "bcc", "hcp"]
    value: str = Field(max_length=2000000)
    primitive: bool = False
    a: float = Field(default=3.6, gt=0, le=100)
    c: float | None = Field(default=None, gt=0, le=100)


class Group(Inputs):
    sites: list[int] = Field(min_length=1, max_length=2048)
    fractions: dict[str, float] = Field(min_length=1, max_length=16)


class Options(Inputs):
    groups: list[Group] = Field(min_length=1, max_length=128)
    axis: int = Field(default=2, ge=0, le=2)
    mode: Literal["repeat", "matrix", "auto"] = "repeat"
    matrix: list[
        Annotated[
            list[Annotated[int, Field(ge=-2048, le=2048)]],
            Field(min_length=3, max_length=3),
        ]
    ] = Field(min_length=3, max_length=3)
    size: Literal["exact", "max", "range"] = "max"
    low: int = Field(default=1, ge=1, le=2048)
    high: int = Field(default=128, ge=1, le=2048)
    compact: bool = True
    tilted: bool = True
    preserve: bool = False
    aspect: float = Field(default=0, ge=0)
    distance: float = Field(default=0, ge=0)
    tolerance: float = Field(default=0, ge=0, le=100)
    pair: float = Field(default=6, gt=0, le=30)
    triplet: float = Field(default=4, gt=0, le=30)
    steps: int = Field(default=200000, ge=1, le=10000000)
    seed: int = Field(default=0, ge=0, le=2147483647)
    cpus: Literal[1] = 1
    memory: Literal[4, 8, 16] = 4
    queue: str
    walltime: str = "01:00:00"


def relaxed(job):
    from backend.remote_runtime import (
        connected_remote_runner,
        default_connection_profile,
    )
    from backend.results import extract_remote_vasp_result, result_file_paths
    from phase_diagram.source_run import LockedError, load_source_run

    try:
        source = load_source_run(job, max_elements=None)
    except LockedError as exc:
        raise ValueError(
            f"Job {job} must be a successfully completed BMD standard relaxation with a readable CONTCAR."
        ) from exc
    with connected_remote_runner(profile=default_connection_profile()) as runner:
        # load_source_run resolves the accepted relaxation directory, even
        # when the overall workflow ends in a static or electronic stage.
        data = extract_remote_vasp_result(
            runner,
            result_file_paths(source.contcar_path.rsplit("/", 1)[0]),
            {"workflow_spec": {"stages": [{"stage_type": "relax"}]}},
        )
    if not (data.get("converged_ionic") and data.get("converged_electronic")):
        raise ValueError(
            "The source relaxation has no verified ionic and electronic convergence."
        )
    return source.structure


def acquire(p):
    value = p.value.strip()
    if p.source == "mp":
        from mp_api.client import MPRester

        from phase_diagram.mp_source import KEY_ENV, configuration_problem

        if not re.fullmatch(r"mp-[0-9]+", value):
            raise ValueError("Use an MP ID such as mp-149.")
        if configuration_problem():
            raise ValueError(
                "Materials Project requires the mp-api client and a server-side MP_API_KEY."
            )
        with MPRester(os.environ[KEY_ENV], mute_progress_bars=True) as mp:
            s = mp.get_structure_by_material_id(value)
    elif p.source == "slurm":
        if not re.fullmatch("[0-9]+", value):
            raise ValueError("Enter a numeric SLURM job ID.")
        s = relaxed(value)
    elif p.source in ("poscar", "cif"):
        s = parse_structure(value, p.source)
    else:
        if p.system == "slab":
            raise ValueError("Use a slab with vacuum, not a bulk prototype.")
        from ase.build import bulk
        from pymatgen.io.ase import AseAtomsAdaptor

        if not Element.is_valid_symbol(value):
            raise ValueError("Choose a valid element.")
        s = AseAtomsAdaptor.get_structure(
            bulk(value, p.source, a=p.a, c=p.c, cubic=p.source != "hcp")
        )
    if not s or not s.is_ordered or len(s) > 2048:
        raise ValueError(
            "Choose an ordered parent with 1–2048 sites. Define fractional occupations in the next step."
        )
    if p.primitive:
        if p.system == "slab" or "selective_dynamics" in s.site_properties:
            raise ValueError("Primitive reduction requires unconstrained bulk.")
        s = s.get_primitive_structure()
    if (
        s.volume < 1
        or s.volume / len(s) < 1
        or np.min(s.lattice.abc) < 0.5
        or not np.isfinite(s.cart_coords).all()
    ):
        raise ValueError("Check parent cell volume, coordinates and lengths.")
    symmetry = SpacegroupAnalyzer(s, symprec=0.01).get_symmetrized_structure()
    indices = [None] * len(s)
    for i, sites in enumerate(symmetry.equivalent_indices):
        for j in sites:
            indices[j] = i + 1
    heights = 1 / np.linalg.norm(np.linalg.inv(s.lattice.matrix), axis=0)
    f = np.sort(s.frac_coords % 1, axis=0)
    gaps = np.diff(np.vstack([f, f[0] + 1]), axis=0).max(axis=0) * heights
    return {
        "system": p.system,
        "source": p.source,
        "reference": value if p.source not in ("poscar", "cif") else "upload",
        "primitive": p.primitive,
        "poscar": Poscar(s).get_str(),
        "cif": s.to(fmt="cif"),
        "formula": s.composition.formula,
        "lattice": list(s.lattice.parameters),
        "volume": s.volume,
        "gaps": gaps.tolist(),
        "axis": int(gaps.argmax()),
        "sites": [
            {
                "element": site.specie.symbol,
                "orbit": indices[i],
                "xyz": site.frac_coords.tolist(),
            }
            for i, site in enumerate(s)
        ],
        "free": np.asarray(
            s.site_properties.get("selective_dynamics", [[True] * 3] * len(s)),
            dtype=bool,
        ).tolist(),
    }


def distributions(parent, opt):
    taken = set()
    groups = []
    for group in opt.groups:
        sites = group.sites
        if (
            len(set(sites)) != len(sites)
            or taken.intersection(sites)
            or min(sites) < 0
            or max(sites) >= len(parent["sites"])
        ):
            raise ValueError("Each site can belong to just one group.")
        taken.update(sites)
        fractions = group.fractions
        if (
            any(
                (s != "X" and not Element.is_valid_symbol(s)) or x < 0
                for s, x in fractions.items()
            )
            or abs(sum(fractions.values()) - 1) > 1e-9
        ):
            raise ValueError(
                "Use valid elements and nonnegative fractions summing to one."
            )
        groups.append(group.model_dump())
    fixed = {}
    for j, site in enumerate(parent["sites"]):
        if j not in taken:
            fixed.setdefault(site["element"], []).append(j)
    if len(groups) + len(fixed) > 26:
        raise ValueError(
            "ICET supports up to 26 separately labelled groups including fixed species."
        )
    return groups + [
        {"sites": sites, "fractions": {s: 1.0}} for s, sites in fixed.items()
    ]


def allocate(groups, multiple):
    result = []
    worst = 0.0
    for group in groups:
        n = len(group["sites"]) * multiple
        raw = {s: x * n for s, x in group["fractions"].items()}
        counts = {s: int(x) for s, x in raw.items()}
        for s in sorted(raw, key=lambda s: counts[s] - raw[s])[
            : n - sum(counts.values())
        ]:
            counts[s] += 1
        worst = max(worst, max(abs(raw[s] - counts[s]) * 100 / n for s in raw))
        result.append({**group, "counts": counts})
    return result, worst


def matrices(n, axes, opt):
    """Factorizations and reduced sheared candidates in the periodic plane/volume."""
    from ase.geometry import minkowski_reduce

    for a in range(1, n + 1):
        if n % a:
            continue
        for b in range(1, n // a + 1) if len(axes) == 3 else [n // a]:
            if n % (a * b):
                continue
            dims = [a, b] if len(axes) == 2 else [a, b, n // (a * b)]
            if opt.preserve and len(set(dims)) > 1:
                continue
            m = np.eye(3, dtype=int)
            m[axes, axes] = dims
            yield m
    if opt.tilted and not opt.preserve and n > 1:
        for step in sorted({1, round(n ** (1 / len(axes))), round(math.sqrt(n))}):
            m = np.eye(3, dtype=int)
            m[axes[-1], axes[-1]] = n
            for i, j in itertools.pairwise(axes):
                m[i, j] = step
            _, op = minkowski_reduce(m.astype(float), pbc=[k in axes for k in range(3)])
            reduced = op @ m
            if np.linalg.det(reduced) < 0:
                reduced[axes[0]] *= -1
            yield reduced


def choose(parent, opt, groups):
    from ase.geometry import minkowski_reduce

    slab = parent["system"] == "slab"
    axes = [i for i in range(3) if not slab or i != opt.axis]
    if slab and parent["gaps"][opt.axis] <= max(opt.pair, opt.triplet) + 1e-6:
        raise ValueError(
            "The selected vacuum gap must exceed both cutoffs. Check the direction or increase vacuum."
        )
    lattice = Poscar.from_str(parent["poscar"]).structure.lattice.matrix
    if opt.mode != "auto":
        m = np.asarray(opt.matrix, dtype=int)
        if m.shape != (3, 3) or np.max(abs(m)) > 2048 or np.linalg.det(m) < 0.5:
            raise ValueError("Use a 3×3 integer matrix with positive determinant.")
        if opt.mode == "repeat" and (
            np.any(np.diag(m) <= 0) or np.any(m != np.diag(np.diag(m)))
        ):
            raise ValueError("Repetitions must be positive integers.")
        if slab and (
            not np.array_equal(m[opt.axis], np.eye(3)[opt.axis])
            or not np.array_equal(m[:, opt.axis], np.eye(3)[opt.axis])
        ):
            raise ValueError(
                "Keep the vacuum vector unchanged and in-plane vectors in the surface plane."
            )
        sizes = [round(np.linalg.det(m))]
    else:
        sizes = range(2048 // len(parent["sites"]), 0, -1)
    best = None
    for n in sizes:
        if n * len(parent["sites"]) > 2048:
            raise ValueError("Maximum 2048 lattice sites.")
        assigned, error = allocate(groups, n)
        atoms = sum(x for g in assigned for s, x in g["counts"].items() if s != "X")
        if opt.mode == "auto" and not (
            {"max": 1, "range": opt.low, "exact": opt.high}[opt.size]
            <= atoms
            <= opt.high
        ):
            continue
        if error > opt.tolerance + 1e-9:
            if opt.mode == "auto":
                continue
            alternatives = [
                k
                for k in range(1, 2048 // len(parent["sites"]) + 1)
                if allocate(groups, k)[1] <= 1e-9
            ][:4]
            raise ValueError(
                f"Nearest counts {[g['counts'] for g in assigned]} need {error:.6g} percentage points tolerance. Exact parent multiples: {alternatives or 'none within limit'}."
            )
        if not any(sum(x > 0 for x in g["counts"].values()) > 1 for g in assigned):
            continue
        for matrix in matrices(n, axes, opt) if opt.mode == "auto" else [m]:
            cell = matrix @ lattice
            lengths = np.linalg.norm(cell[axes], axis=1)
            aspect = max(lengths) / min(lengths)
            if opt.aspect and aspect > opt.aspect + 1e-9:
                continue
            reduced, _ = minkowski_reduce(cell, pbc=[i in axes for i in range(3)])
            shortest = min(np.linalg.norm(reduced[axes], axis=1))
            if shortest < opt.distance:
                continue
            rank = (
                round(error, 9),
                -atoms,
                aspect + max(lengths) / shortest if opt.compact else 0,
            )
            if best is None or rank < best[0]:
                best = (rank, matrix, assigned, error, atoms, shortest)
        if best and best[0][0] == 0:
            break
    if not best:
        raise ValueError(
            "No compatible disordered cell. Check sizes, geometry and tolerance. At least two occupations must remain in one group."
        )
    return best[1:]


def plan(parent, opt, check=True):
    from ase.build import make_supercell
    from ase.io import read
    from pymatgen.io.ase import AseAtomsAdaptor

    # The ICET optimizer is serial. VASP's rank-count policy is inapplicable.
    resources = {
        "nodes": 1,
        "ntasks": 1,
        "mem_gb": opt.memory,
        "walltime": validate_walltime(opt.walltime),
        "partition": validate_queue(opt.queue),
        "account": DEFAULT_ACCOUNT,
    }
    matrix, groups, error, n, shortest = choose(parent, opt, distributions(parent, opt))
    base = read(StringIO(parent["poscar"]), format="vasp")
    # ASE enumerates the integer bounding box, which can be enormous for
    # nearly parallel vectors even when the determinant is small.
    if math.prod(int(x) + 1 for x in np.abs(matrix).sum(axis=0)) > 500000:
        raise ValueError("The transformation is too skewed. Choose a reduced basis.")
    cell = make_supercell(base, matrix)
    structure = AseAtomsAdaptor.get_structure(cell)
    names = dict.fromkeys(
        s for g in groups for s, x in g["counts"].items() if x and s != "X"
    )
    spec = {
        "system": parent["system"],
        "source": parent["source"],
        "reference": parent["reference"],
        "primitive": parent["primitive"],
        "axis": opt.axis if parent["system"] == "slab" else None,
        "free": parent["free"],
        "matrix": matrix.tolist(),
        "groups": groups,
        "selection": opt.model_dump(exclude={"groups"}),
        "minimum_exact_multiple": next(
            (
                k
                for k in range(1, 2048 // len(base) + 1)
                if allocate(groups, k)[1] <= 1e-9
            ),
            None,
        ),
        "sites": len(cell),
        "atoms": n,
        "adjusted": bool(error > 1e-9),
        "max_error": error,
        "steps": opt.steps,
        "seed": opt.seed,
        "cutoffs": [opt.pair, opt.triplet],
        "resources": resources,
        "versions": {k: version(k) for k in ("icet", "ase", "numpy")},
        "stem": f"sqs_{''.join(names)}_{n}",
        "lattice": list(structure.lattice.parameters),
        "volume": structure.volume,
        "shortest": float(shortest),
        "warnings": [],
    }
    if check:
        # Bound primitive neighbour fan-out before constructing expensive
        # triplet orbits in the web process.
        from ase.neighborlist import neighbor_list

        from .worker import prepare

        density = len(base) / base.get_volume()
        if density * 4 * math.pi / 3 * max(opt.pair, opt.triplet) ** 3 > 5000:
            raise ValueError(
                "Cutoffs too large for the parent density. Reduce the cutoffs."
            )
        neighbors = np.bincount(
            neighbor_list("i", base, opt.triplet), minlength=len(base)
        )
        if max(neighbors) > 200 or sum(int(x) ** 2 for x in neighbors) > 2000000:
            raise ValueError(
                "Too many candidate triplets. Reduce the triplet cutoff or simplify the parent."
            )
        cs, supercell, _, _ = prepare(base, spec)
        if cs.is_supercell_self_interacting(supercell):
            spec["warnings"].append(
                "Periodic self-interactions detected. Consider a larger cell or smaller cutoffs."
            )
        spec["components"] = dict(Counter(str(o["order"]) for o in cs.as_list))
        if not spec["components"].get("2"):
            raise ValueError(
                "No active pair correlations. Increase the cutoff or check the site groups."
            )
    return spec, structure.to(fmt="cif")
