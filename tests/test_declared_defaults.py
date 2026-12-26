"""Inherited defaults that are scientific choices (docs/methodology.md section 11).

``publication_methods/declared_defaults.json`` holds one row per default: its value, what sets it, the
pinned versions it was read at, its citation and the live values below. Raising a pin in
``constraints/scientific-runtime.txt`` fails ``test_every_row_is_read_at_the_pinned_versions`` until the
row is re-read at the new release (CONTRIBUTING.md, "Raising a pin"); a method rule with an ``applies``
range fails until the range is re-verified and widened. The live checks read the installed pinned stack,
which CI installs from the constraints file; they are skipped where a package is installed at another
version (a local environment), because the pins test reports that drift.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import warnings
from importlib import metadata
from pathlib import Path

import pytest

from publication_methods.registry import load_registry, method_applies

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_PATH = ROOT / "publication_methods" / "declared_defaults.json"
DEFAULTS = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
ROWS = {row["id"]: row for row in DEFAULTS["defaults"]}


def _pins() -> dict[str, str]:
    return dict(
        line.strip().split("==", 1)
        for line in (ROOT / "constraints" / "scientific-runtime.txt").read_text(encoding="utf-8").splitlines()
        if "==" in line and not line.lstrip().startswith("#")
    )


def _canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _live(row_id: str) -> dict:
    """The row's live values, or skip when the installed stack is not the row's pinned one."""

    row = ROWS[row_id]
    for package, version in row["pins"].items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            pytest.skip(f"{package} is not installed")
        if installed != version:
            pytest.skip(f"{package} {installed} is installed, the row was read at {version}")
    warnings.filterwarnings("ignore")
    return row["live"]


def test_rows_are_complete_and_cite_registered_methods():
    assert DEFAULTS["schema"] == "bmd_compute.declared_defaults" and DEFAULTS["schema_version"] == 1
    registry = load_registry()
    assert len(ROWS) == len(DEFAULTS["defaults"])
    for row in DEFAULTS["defaults"]:
        for field in ("default", "value", "set_by", "pins", "citation", "live"):
            assert row.get(field), (row["id"], field)
        if row.get("method") is not None:
            assert row["method"] in registry["methods"], row["id"]
    assert set(ROWS) == {"electronic_band_path", "phonon_qpath", "dos_smearing", "kpoint_density",
                         "dft_u_values", "starting_magnetic_moments", "potcar_choices"}


def test_every_row_is_read_at_the_pinned_versions():
    pins = _pins()
    for row in DEFAULTS["defaults"]:
        for package, version in row["pins"].items():
            assert pins.get(package) == version, (
                f"{row['id']}: read at {package} {version}, pinned {pins.get(package)}; "
                "re-read this default at the pinned release and update the row (CONTRIBUTING.md)")


def test_method_rules_with_a_version_range_cover_the_pins():
    registry = load_registry()
    pins = _pins()
    for row in DEFAULTS["defaults"]:
        method = row.get("method")
        if method is None or "applies" not in registry["methods"][method]:
            continue
        status = method_applies(method, pins, registry)
        assert status["status"] == "mapped", (
            f"{row['id']}: method {method} has no verified range for the pinned versions {status.get('versions')}; "
            "re-read the source at the new release, widen the range, then run tools/verify_citations.py lock")


def test_the_doc_table_lists_every_row():
    text = (ROOT / "docs" / "methodology.md").read_text(encoding="utf-8")
    section = text.split("## 11. Inherited defaults that are scientific choices", 1)[1].split("\n## ", 1)[0]
    for row in DEFAULTS["defaults"]:
        assert f"| {row['default']} |" in section, row["id"]
    assert "publication_methods/declared_defaults.json" in section


def test_electronic_band_path_live():
    live = _live("electronic_band_path")
    from pymatgen.symmetry.bandstructure import HighSymmKpath

    from backend.calculations.vasp_stage_definitions import BAND_STRUCTURE_LINE_DENSITY_DEFAULT

    assert inspect.signature(HighSymmKpath.__init__).parameters["path_type"].default == live["highsymmkpath_path_type"]
    assert BAND_STRUCTURE_LINE_DENSITY_DEFAULT == live["line_density"]


def test_phonon_qpath_live():
    live = _live("phonon_qpath")
    from backend.phonons.workflow import PHONON_KPATH_SCHEME

    assert PHONON_KPATH_SCHEME == live["kpath_scheme"]


def test_dos_smearing_live():
    live = _live("dos_smearing")
    from backend.calculations import bmd_standard

    assert bmd_standard.STATIC_ISMEAR == live["ISMEAR"]
    assert bmd_standard.SMALL_MESH_ISMEAR == live["small_mesh_ISMEAR"]
    assert bmd_standard.TETRAHEDRON_MINIMUM_KPOINTS == live["minimum_kpoints"]


def test_kpoint_density_live():
    live = _live("kpoint_density")
    from atomate2.vasp.sets.base import _BASE_VASP_SET
    from atomate2.vasp.sets.core import NonSCFSetGenerator

    from backend.calculations.static_kpoints import STATIC_KPOINT_SPACING

    assert STATIC_KPOINT_SPACING == live["static_spacing_per_angstrom"]
    assert _BASE_VASP_SET["KPOINTS"]["reciprocal_density"] == live["relaxation_reciprocal_density"]
    assert NonSCFSetGenerator().reciprocal_density == live["pbe_dos_reciprocal_density"]


def test_dft_u_values_live():
    live = _live("dft_u_values")
    import pymatgen.io.vasp as pymatgen_vasp
    from pymatgen.io.vasp.sets import MPRelaxSet

    yaml_path = Path(pymatgen_vasp.__file__).resolve().parent / "MPRelaxSet.yaml"
    assert hashlib.sha256(yaml_path.read_bytes()).hexdigest() == live["mprelaxset_yaml_sha256"]
    assert MPRelaxSet.CONFIG["INCAR"]["LDAUU"] == live["ldauu"]
    # The PAW datasets the Materials Project fitted these values with (named in the Methods DFT+U clause).
    assert {el: MPRelaxSet.CONFIG["POTCAR"][el] for el in live["mprelaxset_potcars"]} == live["mprelaxset_potcars"]
    assert set(live["mprelaxset_potcars"]) == set(live["ldauu"]["O"]) == set(live["ldauu"]["F"])


def test_starting_magnetic_moments_live():
    live = _live("starting_magnetic_moments")
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp.sets import MPRelaxSet

    assert _canonical_sha256(MPRelaxSet.CONFIG["INCAR"]["MAGMOM"]) == live["mprelaxset_magmom_sha256"]
    silicon = Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    assert MPRelaxSet(silicon).incar["MAGMOM"] == [live["unlisted_default"]] * 2


def test_potcar_choices_live():
    live = _live("potcar_choices")
    from atomate2.vasp.sets.base import _BASE_VASP_SET

    from backend.calculations import builder

    assert _canonical_sha256(_BASE_VASP_SET["POTCAR"]) == live["base_potcar_sha256"]
    assert _BASE_VASP_SET.get("POTCAR_FUNCTIONAL") == live["atomate2_potcar_functional"]
    assert f'potcar_functional or "{live["bmd_potcar_functional"]}"' in inspect.getsource(builder)


def test_verify_citations_check_names_a_range_that_does_not_cover_the_pin():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_citations", ROOT / "tools" / "verify_citations.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    registry = load_registry()
    pins = tool.pinned_versions()
    assert pins == _pins()
    assert tool.pin_problems(registry, pins) == []
    raised = {**pins, "pymatgen-core": "2099.1.1"}
    [problem] = tool.pin_problems(registry, raised)
    assert problem.startswith("method electronic_kpath:") and "pymatgen-core 2099.1.1" in problem
