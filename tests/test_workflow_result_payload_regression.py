"""Golden regression of the DOS and band-structure result payloads.

``backend.remote_result_parser`` is the self-contained parser sent to POWER and
executed beside the result files; ``backend.workflow_results`` renders the same
payloads for the web application. Both must produce identical scientific
outputs. The expected payloads in
``fixtures/workflow_result_payloads/golden.json`` were recorded from both
modules at bmd-compute 97ff61e, before the payload helpers were consolidated,
and every case is checked against both modules here.

The inputs are real pymatgen ``Dos`` and ``BandStructureSymmLine`` objects
(non-spin-polarised and spin-polarised) plus duck-typed objects for missing and
malformed data. The preceding static OUTCAR of a non-self-consistent band
structure is replaced by a stub reporting a controlled Fermi energy, as in
``test_pbe_band_fermi_reference.py``.

To re-record the golden file deliberately (only for an intended change of
scientific output, reviewed as such):

    python tests/test_workflow_result_payload_regression.py --record
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice
from pymatgen.electronic_structure.bandstructure import BandStructureSymmLine
from pymatgen.electronic_structure.core import Spin
from pymatgen.electronic_structure.dos import Dos

if __name__ == "__main__":  # allow ``python tests/<this file> --record``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import remote_result_parser, workflow_results
from backend.remote_result_parser import PRECEDING_STATIC_OUTCAR_KEY

GOLDEN = Path(__file__).parent / "fixtures" / "workflow_result_payloads" / "golden.json"
MODULES = {"remote_result_parser": remote_result_parser, "workflow_results": workflow_results}


# --------------------------------------------------------------------------- DOS inputs

ENERGIES = np.linspace(-6.0, 4.0, 11)
DOS_UP = np.array([0.0, 0.1, 0.4, 1.2, 2.0, 0.0, 0.0, 0.8, 1.5, 0.9, 0.2])
DOS_DOWN = np.array([0.0, 0.2, 0.3, 1.0, 1.8, 0.0, 0.1, 0.7, 1.4, 1.1, 0.3])


class DosVasprun:
    """The attributes of pymatgen's Vasprun that the DOS payload reads."""

    def __init__(self, *, tdos=None, complete_dos=None, efermi=None):
        self.tdos = tdos
        self.complete_dos = complete_dos
        self.efermi = efermi


class CompleteDosLike:
    def __init__(self, tdos):
        self.tdos = tdos


class DuckDos:
    """A total DOS whose fields are not pymatgen objects (string spins, missing values)."""

    def __init__(self, energies, densities, efermi):
        self.energies = energies
        self.densities = densities
        self.efermi = efermi


def dos_cases() -> dict[str, tuple]:
    files = {"doscar": {"path": "/runs/example/DOSCAR"}}
    return {
        "dos_non_spin_polarised": (DosVasprun(tdos=Dos(0.37, ENERGIES, {Spin.up: DOS_UP})), files),
        "dos_spin_polarised": (
            DosVasprun(tdos=Dos(0.37, ENERGIES, {Spin.up: DOS_UP, Spin.down: DOS_DOWN})),
            files,
        ),
        "dos_from_complete_dos_only": (
            DosVasprun(complete_dos=CompleteDosLike(Dos(-1.25, ENERGIES, {Spin.up: DOS_UP, Spin.down: DOS_DOWN}))),
            files,
        ),
        "dos_fermi_from_vasprun_when_dos_has_none": (
            DosVasprun(tdos=DuckDos(ENERGIES, {Spin.up: DOS_UP}, None), efermi=0.512),
            files,
        ),
        "dos_no_fermi_anywhere_absolute_energies": (
            DosVasprun(tdos=DuckDos(ENERGIES, {Spin.up: DOS_UP, Spin.down: DOS_DOWN}, None)),
            files,
        ),
        "dos_string_spin_keys_and_unreadable_values": (
            DosVasprun(
                tdos=DuckDos(
                    [-1.0, "0.0", None, 1.0],
                    {"up": [0.1, "bad", 0.3], "down": [0.2, 0.4, None], "empty": []},
                    "0.25",
                )
            ),
            files,
        ),
        "dos_non_finite_values": (
            DosVasprun(tdos=DuckDos([-1.0, 0.0, 1.0], {Spin.up: [0.1, float("nan"), float("inf")]}, 0.0)),
            files,
        ),
        "dos_missing_entirely": (DosVasprun(efermi=0.3), files),
        "dos_empty_energies": (DosVasprun(tdos=DuckDos([], {Spin.up: []}, 0.0)), files),
        "dos_no_densities": (DosVasprun(tdos=DuckDos(ENERGIES, {}, 0.0)), files),
        "dos_all_traces_empty": (DosVasprun(tdos=DuckDos(ENERGIES, {Spin.up: [], Spin.down: None}, 0.0)), files),
        "dos_missing_doscar_file_entry": (DosVasprun(tdos=Dos(0.37, ENERGIES, {Spin.up: DOS_UP})), {}),
    }


# --------------------------------------------------------------------------- band inputs

LATTICE = Lattice.cubic(5.43)
# A path Gamma -> X | U -> Gamma with a discontinuity (repeated distance at X|U).
KPOINTS = np.array(
    [[0.05 * i, 0.0, 0.0] for i in range(11)]
    + [[0.625, 0.25, 0.625]]
    + [[0.625 * (1 - j / 5), 0.25 * (1 - j / 5), 0.625 * (1 - j / 5)] for j in range(1, 6)]
)
LABELS = {
    "\\Gamma": [0.0, 0.0, 0.0],
    "X": [0.5, 0.0, 0.0],
    "U": [0.625, 0.25, 0.625],
}
N_K = len(KPOINTS)
T = np.linspace(0.0, 1.0, N_K)
DEEP = -5.0 + 0.3 * np.cos(np.pi * T)
SEMICONDUCTOR = [DEEP, -1.0 * T, 1.1 + 0.5 * (1.0 - T) ** 2]
METAL = [DEEP, -1.0 + 2.0 * T]
# Spin-down channel shifted: the majority/minority gaps differ.
SEMICONDUCTOR_DOWN = [DEEP + 0.1, -1.2 * T + 0.05, 1.4 + 0.4 * T]


def _bs(bands_by_spin, efermi):
    return BandStructureSymmLine(KPOINTS, bands_by_spin, LATTICE.reciprocal_lattice, efermi, LABELS)


class BandVasprun:
    """The parts of pymatgen's Vasprun that the band-structure payload reads."""

    def __init__(self, bands_by_spin, efermi, icharg=None):
        self.bands_by_spin = {spin: np.array(bands) for spin, bands in bands_by_spin.items()}
        self.efermi = efermi
        self.incar = {"ICHARG": icharg} if icharg is not None else {}

    def get_band_structure(self, kpoints_filename=None, line_mode=False, efermi=None):
        return _bs(self.bands_by_spin, self.efermi if efermi is None else efermi)


class PrebuiltBandVasprun:
    """A Vasprun-like object that already carries a band structure."""

    def __init__(self, band_structure):
        self.band_structure = band_structure
        self.incar = {}


class NoBandStructureVasprun:
    incar = {}


class DuckKpoint:
    def __init__(self, label):
        self.label = label


class DuckBandStructure:
    """Malformed band data: ragged rows, no distances, no Fermi energy, failing gap."""

    def __init__(self):
        self.bands = {"up": [[0.0, 1.0, 2.0], [0.5, 1.5], [1.0, 2.0, 3.0]], "down": None}
        self.kpoints = [DuckKpoint("$\\Gamma$"), DuckKpoint(None), DuckKpoint("GAMMA|K")]
        self.distance = [0.0, 0.5]
        self.efermi = None

    def get_band_gap(self):
        raise ValueError("no occupations")

    def is_metal(self):
        raise ValueError("no occupations")


def band_cases() -> dict[str, tuple]:
    files = {"kpoints": {"path": "/runs/example/KPOINTS"}}
    return {
        "band_self_consistent_semiconductor": (BandVasprun({Spin.up: SEMICONDUCTOR}, 0.0), files, {}, None),
        "band_self_consistent_metal": (BandVasprun({Spin.up: METAL}, 0.0), files, {}, None),
        "band_spin_polarised_semiconductor": (
            BandVasprun({Spin.up: SEMICONDUCTOR, Spin.down: SEMICONDUCTOR_DOWN}, 0.05),
            files,
            {},
            None,
        ),
        "band_spin_polarised_metal": (
            BandVasprun({Spin.up: METAL, Spin.down: [DEEP, -0.8 + 2.0 * T]}, 0.0),
            files,
            {},
            None,
        ),
        "band_non_scf_static_fermi_used": (
            BandVasprun({Spin.up: SEMICONDUCTOR}, 0.9, icharg=11),
            files,
            {"kpoints": "/runs/example/KPOINTS"},
            0.31,
        ),
        "band_non_scf_spin_polarised_static_fermi_used": (
            BandVasprun({Spin.up: SEMICONDUCTOR, Spin.down: SEMICONDUCTOR_DOWN}, 0.9, icharg=11),
            files,
            {},
            0.31,
        ),
        "band_non_scf_static_outcar_missing": (BandVasprun({Spin.up: SEMICONDUCTOR}, 0.9, icharg=11), files, {}, None),
        "band_non_scf_static_fermi_none": (BandVasprun({Spin.up: SEMICONDUCTOR}, 0.9, icharg=11), files, {}, "none"),
        "band_non_scf_static_fermi_not_finite": (
            BandVasprun({Spin.up: SEMICONDUCTOR}, 0.9, icharg=11),
            files,
            {},
            float("nan"),
        ),
        "band_non_scf_static_outcar_unreadable": (
            BandVasprun({Spin.up: SEMICONDUCTOR}, 0.9, icharg=11),
            files,
            {},
            "raise",
        ),
        "band_prebuilt_band_structure": (
            PrebuiltBandVasprun(_bs({Spin.up: SEMICONDUCTOR, Spin.down: SEMICONDUCTOR_DOWN}, 0.0)),
            files,
            {},
            None,
        ),
        "band_vasprun_without_band_structure": (NoBandStructureVasprun(), files, {}, None),
        "band_malformed_duck_band_structure": (PrebuiltBandVasprun(DuckBandStructure()), files, {}, None),
        "band_missing_kpoints_file_entry": (BandVasprun({Spin.up: SEMICONDUCTOR}, 0.0), {}, {}, None),
    }


# --------------------------------------------------------------------------- evaluation


class _StubOutcar:
    def __init__(self, efermi):
        self.efermi = efermi


def _install_static_outcar(monkeypatch_setattr, tmp_dir: Path, static: object, local_paths: dict) -> dict:
    """Point the preceding-static OUTCAR at a stub reporting ``static`` as its Fermi energy."""

    if static is None:
        return dict(local_paths)
    from pymatgen.io.vasp import outputs

    path = tmp_dir / "OUTCAR"
    path.write_text("static OUTCAR stub\n", encoding="utf-8")
    if static == "raise":

        def outcar(_path):
            raise ValueError("unreadable OUTCAR")

    else:
        efermi = None if static == "none" else static

        def outcar(_path):
            return _StubOutcar(efermi)

    monkeypatch_setattr(outputs, "Outcar", outcar)
    return {**local_paths, PRECEDING_STATIC_OUTCAR_KEY: str(path)}


def _canonical(value):
    """JSON-comparable form; non-finite floats become explicit strings."""

    if isinstance(value, float) and not math.isfinite(value):
        return f"float:{value!r}"
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def _strip_tmp_paths(payload, tmp_dir: Path):
    text = json.dumps(payload, sort_keys=True)
    return json.loads(text.replace(str(tmp_dir), "<tmp>"))


def compute_payloads(module, monkeypatch_setattr, tmp_dir: Path) -> dict:
    results = {}
    for name, (vasprun, files) in dos_cases().items():
        summary, visualization = module._dos_result_payload(vasprun, files)
        results[name] = {"summary": summary, "visualization": visualization}
    for name, (vasprun, files, local_paths, static) in band_cases().items():
        paths = _install_static_outcar(monkeypatch_setattr, tmp_dir, static, local_paths)
        summary, visualization = module._band_structure_result_payload(vasprun, files, paths)
        results[name] = {"summary": summary, "visualization": visualization}
    return _strip_tmp_paths(_canonical(results), tmp_dir)


def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_golden_covers_every_case():
    assert set(_golden()["payloads"]) == set(dos_cases()) | set(band_cases())


@pytest.mark.parametrize("module_name", sorted(MODULES))
def test_payloads_match_recorded_scientific_outputs(module_name, monkeypatch, tmp_path):
    actual = compute_payloads(MODULES[module_name], monkeypatch.setattr, tmp_path)
    expected = _golden()["payloads"]
    for case in expected:
        assert actual[case] == expected[case], case


def test_spin_polarised_cases_keep_both_channels():
    """Guard the golden file itself: spin-down DOS is negated, band traces carry both spins."""

    payloads = _golden()["payloads"]
    dos = payloads["dos_spin_polarised"]
    assert dos["summary"]["spin_channels"] == 2
    up, down = dos["visualization"]["plot"]["traces"]
    assert (up["name"], down["name"]) == ("Spin up", "Spin down")
    assert all(value <= 0 for value in down["y"]) and any(value < 0 for value in down["y"])
    bands = payloads["band_spin_polarised_semiconductor"]
    names = {trace["name"] for trace in bands["visualization"]["plot"]["traces"]}
    assert names == {"Spin up", "Spin down"}
    assert bands["summary"]["spin_channels"] == 2
    non_scf = payloads["band_non_scf_static_fermi_used"]["summary"]
    assert non_scf["fermi_level_source"] == "preceding_static"
    assert non_scf["fermi_level_ev"] == 0.31
    assert non_scf["band_gap_ev"] is None and non_scf["band_gap_unavailable_reason"]


def test_one_implementation_of_the_payloads():
    """The web application renders with the parser's own payload functions."""

    assert workflow_results._dos_result_payload is remote_result_parser._dos_result_payload
    assert workflow_results._band_structure_result_payload is remote_result_parser._band_structure_result_payload
    assert workflow_results.BAND_STRUCTURE_INITIAL_YAXIS_RANGE is remote_result_parser.BAND_STRUCTURE_INITIAL_YAXIS_RANGE


def test_remote_parser_stays_self_contained():
    """The POWER parser is sent as source and must not import the web application."""

    import ast

    tree = ast.parse(Path(remote_result_parser.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "backend" not in imported
    assert "compute_api" not in imported


def _record() -> None:
    import tempfile

    patches = []

    def setattr_(obj, name, value):
        patches.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    outputs = {}
    try:
        for module_name, module in MODULES.items():
            with tempfile.TemporaryDirectory() as tmp:
                outputs[module_name] = compute_payloads(module, setattr_, Path(tmp))
    finally:
        for obj, name, value in reversed(patches):
            setattr(obj, name, value)
    if outputs["remote_result_parser"] != outputs["workflow_results"]:
        raise SystemExit("remote_result_parser and workflow_results disagree; not recording.")
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(
        json.dumps({"payloads": outputs["remote_result_parser"]}, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"recorded {len(outputs['remote_result_parser'])} cases to {GOLDEN}")


if __name__ == "__main__" and "--record" in sys.argv:
    _record()
