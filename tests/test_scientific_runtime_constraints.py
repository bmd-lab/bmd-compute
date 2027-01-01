"""The declared production stack and the runtime-parity contract cannot drift apart."""

from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path

import yaml
from packaging.requirements import Requirement

from backend.provenance import SCIENTIFIC_PACKAGE_NAMES
from backend.runtime_environment import (
    ELECTRONIC_CHARACTER_PARITY_CRITICAL_PACKAGES,
    PARITY_CRITICAL_PACKAGES,
    PHONON_PARITY_CRITICAL_PACKAGES,
    REQUIRED_PACKAGE_VERSIONS,
    RECORDED_SUPPORTING_PACKAGES,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = REPO_ROOT / "constraints" / "scientific-runtime.txt"
PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9.]*)$")


def _tiers() -> dict[str, dict[str, str]]:
    tiers: dict[str, dict[str, str]] = {}
    current = None
    for raw in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("# Tier 1P"):
            current = "phonon_critical"
        elif line.startswith("# Tier 1C"):
            current = "electronic_character_critical"
        elif line.startswith("# Tier 1"):
            current = "critical"
        elif line.startswith("# Tier 2"):
            current = "supporting"
        if not line or line.startswith("#"):
            continue
        match = PIN.match(line)
        assert match, f"not an exact pin: {raw!r}"
        assert current, f"pin outside a tier: {raw!r}"
        name, version = match.groups()
        assert all(name not in tier for tier in tiers.values()), f"duplicate pin: {name}"
        tiers.setdefault(current, {})[name] = version
    return tiers


def test_every_entry_is_an_exact_pin_in_a_declared_tier():
    tiers = _tiers()
    assert set(tiers) == {"critical", "phonon_critical", "electronic_character_critical", "supporting"}


def test_tier_one_is_exactly_the_runtime_parity_set():
    assert list(_tiers()["critical"]) == list(PARITY_CRITICAL_PACKAGES)


def test_phonon_tier_is_exactly_the_phonon_parity_set():
    assert list(_tiers()["phonon_critical"]) == list(PHONON_PARITY_CRITICAL_PACKAGES)
    assert _tiers()["phonon_critical"] == {"phonopy": "4.8.1", "seekpath": "2.1.0"}


def test_electronic_character_tier_is_exactly_the_required_bmd_check():
    tier = _tiers()["electronic_character_critical"]
    assert list(tier) == list(ELECTRONIC_CHARACTER_PARITY_CRITICAL_PACKAGES)
    assert tier == REQUIRED_PACKAGE_VERSIONS == {"bmd-agent": "0.2.0"}


def test_tier_two_is_exactly_the_recorded_supporting_set():
    assert list(_tiers()["supporting"]) == list(RECORDED_SUPPORTING_PACKAGES)


def test_intentional_pins_are_preserved():
    critical = _tiers()["critical"]
    assert critical["atomate2"] == "0.1.5"
    assert critical["pymatgen"] == "2026.5.4"
    assert critical["pymatgen-core"] == "2026.7.16"


def test_monty_pin_satisfies_the_pinned_pymatgen_core():
    tiers = _tiers()
    assert metadata.version("pymatgen-core") == tiers["critical"]["pymatgen-core"]
    monty_requirements = [
        Requirement(text)
        for text in metadata.requires("pymatgen-core") or []
        if Requirement(text).name == "monty" and "extra" not in text
    ]
    assert monty_requirements
    for requirement in monty_requirements:
        assert requirement.specifier.contains(tiers["supporting"]["monty"])


def test_environment_yml_takes_the_scientific_stack_only_from_the_constraints():
    environment = yaml.safe_load((REPO_ROOT / "environment.yml").read_text(encoding="utf-8"))
    pinned = {name.lower() for tier in _tiers().values() for name in tier}
    conda_names = [item.split("=")[0].strip().lower() for item in environment["dependencies"] if isinstance(item, str)]
    pip_items = [item for item in environment["dependencies"] if isinstance(item, dict)][0]["pip"]

    assert pip_items == ["-r constraints/scientific-runtime.txt", "-r constraints/web-service.txt"]
    assert not pinned.intersection(conda_names)


WEB_SERVICE = REPO_ROOT / "constraints" / "web-service.txt"


def _web_service_pins() -> dict[str, str]:
    pins = {}
    for raw in WEB_SERVICE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = PIN.match(line)
        assert match, f"web-service.txt must hold exact pins only: {line!r}"
        pins[match.group(1).lower()] = match.group(2)
    return pins


def test_web_service_packages_are_pinned_and_never_repin_the_scientific_stack():
    pins = _web_service_pins()
    scientific = {name.lower() for tier in _tiers().values() for name in tier}

    assert pins == {"mp-api": "0.46.5", "ase": "3.30.0", "icet": "4.0"}
    assert not scientific.intersection(pins)


def test_installed_mp_api_matches_the_web_service_pin():
    try:
        installed = metadata.version("mp-api")
    except metadata.PackageNotFoundError:
        import pytest

        pytest.skip("mp-api is not installed here (CI installs only the scientific stack)")
    assert installed == _web_service_pins()["mp-api"]


def test_provenance_records_every_constrained_package():
    names = [name for tier in _tiers().values() for name in tier]
    assert sorted(SCIENTIFIC_PACKAGE_NAMES) == sorted(names)


def test_running_stack_matches_the_parity_critical_pins():
    tiers = _tiers()
    for name, version in {**tiers["critical"], **tiers["phonon_critical"], **tiers["electronic_character_critical"]}.items():
        assert metadata.version(name) == version, name
