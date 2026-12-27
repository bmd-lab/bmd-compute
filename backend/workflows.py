import os
import shlex

DFT_U_INCAR_KEYS = (
    "LDAU",
    "LDAUTYPE",
    "LDAUL",
    "LDAUU",
    "LDAUJ",
    "LDAUPRINT",
    "LMAXMIX",
)
VASP_STANDARD_EXECUTABLE = "vasp_std"
VASP_NCL_EXECUTABLE = "vasp_ncl"
WAVECAR_FILE = "WAVECAR"
_KNOWN_VASP_EXECUTABLES = frozenset(
    {
        VASP_STANDARD_EXECUTABLE,
        "vasp_gam",
        VASP_NCL_EXECUTABLE,
    }
)

from backend.config import DEFAULT_VASP_CMD
from backend.calculations.models import (
    CalculationSpec,
    Modifier,
    Purpose,
    StageSpec,
    StageType,
    Theory,
    WorkflowSpec,
)
from backend.calculations.resources import (
    ncore_for_execution_resources,
    stage_allows_automatic_ncore,
)
from backend.calculations import r2scan_standard
from backend.calculations.dispersion import dispersion_method_from_options
from backend.calculations.structure_constraints import reject_unsupported_structure_constraints
from backend.calculations.custodian_policy import (
    bmd_custodian_handlers,
    hse_band_structure_run_vasp_kwargs,
    relax_run_vasp_kwargs,
    unsuccessful_stage_stop_children_kwargs,
)
from backend.calculations.vasp_stage_definitions import (
    BAND_STRUCTURE_LINE_DENSITY_DEFAULT,
    HSE_DOS_RECIPROCAL_DENSITY_DEFAULT,
    HSE_BAND_STRUCTURE_RECIPROCAL_DENSITY_DEFAULT,
    apply_hse_dos_base_incar_settings,
    apply_hse_band_structure_base_incar_settings,
    apply_relax_compatibility_incar_settings,
    apply_stage_base_incar_settings,
    apply_stage_restart_incar_settings,
    apply_static_compatibility_incar_settings,
)
from backend.calculations.registry import (
    CalculationValidationError,
    calculation_stage_directories,
    calculation_spec_from_workflow_spec,
    calculation_spec_from_flow_spec,
    calculation_spec_from_legacy,
    legacy_workflow_from_spec,
    validate_calculation_spec,
    validate_workflow_spec,
    workflow_stage_directories,
    workflow_spec_from_flow_spec,
)
from backend.calculations.theory_policy import (
    CalculationStage,
    apply_theory_incar_settings,
    theory_incar_settings,
    theory_uses_hybrid_functional,
)


def _is_hse_incar(settings):
    if not isinstance(settings, dict):
        return False

    value = settings.get("LHFCALC")
    if isinstance(value, str) and value.strip().strip(".").upper() in ("T", "TRUE", "YES"):
        return True
    if value is True:
        return True

    for key in ("AEXX", "HFSCREEN", "ALDAC", "LHFCALC_HYBRID"):
        if key in settings:
            return True

    gga = settings.get("GGA")
    if isinstance(gga, str) and "HSE" in gga.upper():
        return True

    return False


def incar_static(settings, allow_ncore=True):
    return apply_static_compatibility_incar_settings(settings)


def incar_relax(settings, user=None):
    """
    INCAR for relax steps, preserving the reference notebook defaults.
    """

    explicit_user_settings = dict(user or {})
    user_settings = apply_relax_compatibility_incar_settings(
        settings,
        explicit_user_settings=explicit_user_settings,
    )

    if _is_hse_incar(user_settings) or _is_hse_incar(explicit_user_settings):
        hse_relax_settings = theory_incar_settings(
            Theory.HSE06,
            CalculationStage.RELAX,
        )
        user_settings.setdefault("PRECFOCK", hse_relax_settings["PRECFOCK"])
        user_settings.setdefault("ALGO", hse_relax_settings["ALGO"])

    return user_settings


def ksettings(structure, kpoints_config):
    if not kpoints_config:
        return None

    mode = kpoints_config.get("mode")
    value = kpoints_config.get("value")

    if mode == "gamma":
        return {"grid_density": 1.0}

    if mode == "mesh":
        from pymatgen.io.vasp.inputs import Kpoints

        nx, ny, nz = (int(value[0]), int(value[1]), int(value[2]))
        natoms = len(structure)

        def mesh_for(kppa):
            kpoints = Kpoints.automatic_density(structure, int(max(1, kppa)))
            if kpoints.kpts:
                mesh = kpoints.kpts[0]
                if isinstance(mesh, (list, tuple)) and len(mesh) >= 3:
                    return (int(mesh[0]), int(mesh[1]), int(mesh[2]))
            return (0, 0, 0)

        target = (nx, ny, nz)
        kppa = max(1, nx * ny * nz * max(1, natoms))
        seen = set()
        found = None

        for _ in range(64):
            mesh = mesh_for(kppa)
            if mesh == target:
                found = kppa
                break
            if mesh in seen:
                break

            seen.add(mesh)
            target_product = nx * ny * nz
            mesh_product = max(1, mesh[0] * mesh[1] * mesh[2])
            scale = max(
                target_product / mesh_product,
                nx / max(1, mesh[0]),
                ny / max(1, mesh[1]),
                nz / max(1, mesh[2]),
            )
            kppa = int(max(1, kppa * (1.25 if scale < 1 else min(3.0, 1.15 * scale))))

        if found is None:
            kppa_start = max(1, nx * ny * nz * max(1, natoms))
            for factor in [1, 1.3, 1.6, 2, 3, 4, 6, 8, 12]:
                mesh = mesh_for(int(kppa_start * factor))
                if mesh[0] >= nx and mesh[1] >= ny and mesh[2] >= nz:
                    found = int(kppa_start * factor)
                    break

        return {"grid_density": float(found if found is not None else kppa)}

    return {mode: float(value)}


def apply_spin_settings(
    user_incar,
    *,
    spin_polarized: bool,
    non_collinear: bool = False,
):
    settings = dict(user_incar or {})
    if non_collinear:
        return settings

    settings["ISPIN"] = 2 if spin_polarized else 1

    return settings


def calculation_modifiers_from_options(
    *,
    modifiers=None,
    spin_polarized: bool = False,
) -> frozenset[Modifier]:
    normalized = set(modifiers or ())
    if spin_polarized:
        normalized.add(Modifier.SPIN_POLARIZED)
    return frozenset(Modifier.from_value(modifier) for modifier in normalized)


def vasp_executable_for_modifiers(modifiers) -> str:
    normalized_modifiers = calculation_modifiers_from_options(modifiers=modifiers)
    if Modifier.SOC in normalized_modifiers:
        return VASP_NCL_EXECUTABLE
    return VASP_STANDARD_EXECUTABLE


def _replace_vasp_executable(command: str | None, executable: str) -> str:
    parts = shlex.split(command or DEFAULT_VASP_CMD)
    if not parts:
        return executable

    for index in range(len(parts) - 1, -1, -1):
        token = parts[index]
        basename = token.replace("\\", "/").rsplit("/", 1)[-1]
        if basename in _KNOWN_VASP_EXECUTABLES:
            parts[index] = token[: len(token) - len(basename)] + executable
            return shlex.join(parts)

    parts.append(executable)
    return shlex.join(parts)


def vasp_command_for_modifiers(modifiers, *, base_command: str | None = None) -> str:
    command = base_command or os.environ.get("VASP_CMD") or DEFAULT_VASP_CMD
    return _replace_vasp_executable(
        command,
        vasp_executable_for_modifiers(modifiers),
    )


def vasp_job_kwargs_for_modifiers(modifiers) -> dict:
    """Return Custodian VaspJob options that BMD sets for a stage.

    Custodian's ``auto_gamma`` replaces the configured command with a
    gamma-only executable whenever KPOINTS holds a single unshifted 1x1x1
    mesh point. That substitution does not check for non-collinear input, so
    SOC stages disable it to keep ``vasp_ncl``.
    """

    if vasp_executable_for_modifiers(modifiers) == VASP_NCL_EXECUTABLE:
        return {"auto_gamma": False}
    return {}


def run_vasp_kwargs_for_modifiers(modifiers) -> dict:
    kwargs = {"handlers": bmd_custodian_handlers()}
    if vasp_executable_for_modifiers(modifiers) == VASP_NCL_EXECUTABLE:
        kwargs["vasp_cmd"] = vasp_command_for_modifiers(modifiers)
    vasp_job_kwargs = vasp_job_kwargs_for_modifiers(modifiers)
    if vasp_job_kwargs:
        kwargs["vasp_job_kwargs"] = vasp_job_kwargs
    return kwargs


def wavecar_carry_forward_transition(
    upstream: StageSpec | None,
    downstream: StageSpec | None,
) -> bool:
    # No WAVECAR carry-forward transition is currently validated. The generic
    # artifact plumbing remains available for future reviewed transitions.
    return False


def workflow_stage_artifact_policies(workflow: WorkflowSpec) -> tuple[dict, ...]:
    normalized = validate_workflow_spec(workflow)
    policies = []
    stages = normalized.stages
    for index, stage in enumerate(stages):
        next_stage = stages[index + 1] if index + 1 < len(stages) else None
        previous_stage = stages[index - 1] if index > 0 else None
        policies.append(
            {
                "write_wavecar": wavecar_carry_forward_transition(stage, next_stage),
                "copy_from_previous": (
                    (WAVECAR_FILE,)
                    if wavecar_carry_forward_transition(previous_stage, stage)
                    else ()
                ),
            }
        )
    return tuple(policies)


def stage_feeds_phonon_forces(workflow: WorkflowSpec, index: int) -> bool:
    """Whether stage ``index`` (0-based) is the relax that feeds a phonon stage."""

    stages = workflow.stages
    return (
        stages[index].stage_type is StageType.RELAX
        and index + 1 < len(stages)
        and stages[index + 1].stage_type is StageType.PHONON_FORCES
    )


def apply_phonon_precursor_incar_settings(
    user_incar,
    *,
    workflow: WorkflowSpec,
    index: int,
) -> dict:
    """Phonon-grade convergence for the relax that feeds a phonon force stage.

    Applied identically by workflow construction and input previews.
    """

    settings = dict(user_incar or {})
    if stage_feeds_phonon_forces(workflow, index):
        from backend.phonons.workflow import PHONON_PRECURSOR_RELAX_INCAR

        settings.update(PHONON_PRECURSOR_RELAX_INCAR)
    return settings


def apply_geometry_relaxation_incar_settings(
    user_incar,
    *,
    workflow: WorkflowSpec,
    index: int,
) -> dict:
    """Relaxation settings of stage ``index`` (0-based), for builds and previews.

    A Geometry Optimisation stage with a frozen plane-wave cutoff record uses
    the BMD Standard Geometry Relaxation settings
    (``backend.calculations.geometry_relaxation``); a Static Energy stage after
    it (and a PBE DOS/Band Structure reading that static's charge density)
    never uses a lower ENCUT, and a Static Energy with its own cutoff record
    never runs below it (BMD standard ``bmd_compute.static_energy_cutoff``).
    Stages recorded before that protocol keep the former phonon-precursor rule.
    """

    from backend.calculations.geometry_relaxation import (
        downstream_cutoff_floor,
        relaxation_incar_settings,
        stage_cutoff_record,
    )

    stage = workflow.stages[index]
    if stage.stage_type is StageType.RELAX and stage_cutoff_record(stage) is not None:
        settings = dict(user_incar or {})
        settings.update(relaxation_incar_settings(workflow, index))
        return settings
    floor = downstream_cutoff_floor(workflow, index)
    if floor is not None:
        # A Static Energy's floor is max(its own plane_wave_cutoff/1 record,
        # the producing relaxation's cutoff); a PBE restart stage keeps its
        # static's. The stage's own ENCUT floor (620 eV, BMD standard) still
        # applies on top.
        settings = dict(user_incar or {})
        try:
            current = int(float(settings.get("ENCUT", 0)))
        except (TypeError, ValueError):
            current = 0
        settings["ENCUT"] = max(current, floor)
        return settings
    return apply_phonon_precursor_incar_settings(user_incar, workflow=workflow, index=index)


def apply_stage_artifact_incar_settings(user_incar, *, artifact_policy=None) -> dict:
    settings = dict(user_incar or {})
    policy = dict(artifact_policy or {})
    if policy.get("write_wavecar") and "LWAVE" not in settings:
        settings["LWAVE"] = True
    return settings


def apply_modifier_incar_settings(user_incar, *, modifiers) -> dict:
    settings = dict(user_incar or {})
    normalized_modifiers = calculation_modifiers_from_options(modifiers=modifiers)
    spin_polarized = Modifier.SPIN_POLARIZED in normalized_modifiers
    non_collinear = Modifier.SOC in normalized_modifiers

    settings = apply_spin_settings(
        settings,
        spin_polarized=spin_polarized,
        non_collinear=non_collinear,
    )
    settings = apply_dft_u_settings(
        settings,
        dft_u=Modifier.DFT_U in normalized_modifiers,
    )

    if Modifier.SOC in normalized_modifiers:
        settings["LSORBIT"] = True
        settings["LNONCOLLINEAR"] = True
        settings["ISYM"] = 0
        settings.setdefault("SAXIS", [0, 0, 1])
        settings["GGA_COMPAT"] = False
        settings["LELF"] = None
        settings["ISPIN"] = None

    return settings


def apply_frozen_dft_u_settings(user_incar, *, frozen_dft_u=None, modifiers=None) -> dict:
    """Write frozen BMD +U parameters as explicit user INCAR settings.

    ``frozen_dft_u`` is ``{"parameters": ..., "expected_generated": ...}``;
    the parameters are the MP/pymatgen values frozen at preparation.
    """

    settings = dict(user_incar or {})
    if not frozen_dft_u:
        return settings
    if Modifier.DFT_U not in calculation_modifiers_from_options(modifiers=modifiers):
        raise CalculationValidationError(
            "Frozen DFT+U parameters require the DFT+U modifier on the same stage.",
            suggestion="Rebuild the calculation, then try again.",
        )
    from backend.calculations.dft_u_policy import frozen_user_incar

    settings.update(frozen_user_incar(frozen_dft_u["parameters"]))
    return settings


def _generator_class_for_frozen_dft_u(base_class, frozen_dft_u):
    if not frozen_dft_u:
        return base_class
    from backend.calculations.dft_u_policy import frozen_dft_u_generator_class

    return frozen_dft_u_generator_class(base_class)


def _frozen_dft_u_generator_kwargs(frozen_dft_u) -> dict:
    return {"bmd_frozen_dft_u": dict(frozen_dft_u)} if frozen_dft_u else {}


def frozen_dft_u_for_stage(stage: StageSpec, expected_generated=None) -> dict | None:
    from backend.calculations.dft_u_policy import stage_frozen_dft_u

    parameters = stage_frozen_dft_u(stage)
    if parameters is None:
        return None
    return {"parameters": parameters, "expected_generated": expected_generated}


def apply_dft_u_settings(user_incar, *, dft_u: bool) -> dict:
    settings = dict(user_incar or {})
    if dft_u:
        return settings

    # Deliberate BMD policy: plain PBE means no Hubbard U unless DFT+U is
    # explicitly selected, even when pymatgen would add chemistry-based U tags.
    for key in DFT_U_INCAR_KEYS:
        settings[key] = None

    return settings


def apply_resource_incar_settings(user_incar, *, resources=None, allow_ncore=True) -> dict:
    settings = dict(user_incar or {})
    if not allow_ncore:
        settings.pop("NCORE", None)
        return settings

    settings["NCORE"] = ncore_for_execution_resources(resources)
    return settings


def apply_stage_resource_incar_settings(
    user_incar,
    *,
    stage_type: StageType | str,
    resources=None,
    allow_ncore=True,
) -> dict:
    settings = dict(user_incar or {})
    if allow_ncore and stage_allows_automatic_ncore(stage_type):
        settings["NCORE"] = ncore_for_execution_resources(resources)
    return settings


def ksettings_for_modifiers(structure, kpoints_config, *, modifiers):
    normalized_modifiers = calculation_modifiers_from_options(modifiers=modifiers)
    if Modifier.GAMMA_ONLY in normalized_modifiers:
        return ksettings(structure, {"mode": "gamma", "value": 1})

    return ksettings(structure, kpoints_config)


def line_mode_density(kpoints_config=None):
    if kpoints_config:
        mode = str(kpoints_config.get("mode") or "").strip().lower()
        value = kpoints_config.get("value")
        if mode in ("line", "line_density"):
            return int(float(value))

        if "line_density" in kpoints_config:
            return int(float(kpoints_config["line_density"]))

    return BAND_STRUCTURE_LINE_DENSITY_DEFAULT


def line_mode_ksettings(kpoints_config=None):
    return {"line_density": line_mode_density(kpoints_config)}


def validate_input_set_for_modifiers(input_set, *, spec: CalculationSpec) -> None:
    if Modifier.DFT_U in spec.modifiers and not _input_set_has_active_dft_u(input_set):
        raise CalculationValidationError(
            "DFT+U was requested, but no U values are available for this structure "
            "with the current PBE input set.",
            suggestion=(
                "Remove DFT+U for this material: no Materials Project U values "
                "apply to this composition."
            ),
        )


def _input_set_has_active_dft_u(input_set) -> bool:
    incar = getattr(input_set, "incar", {}) or {}
    if not _truthy_incar_value(incar.get("LDAU")):
        return False

    return any(_numeric_values(incar.get("LDAUU")))


def _truthy_incar_value(value) -> bool:
    if isinstance(value, str):
        return value.strip().strip(".").upper() in {"T", "TRUE", "YES", "1"}
    return bool(value)


def _numeric_values(value):
    if isinstance(value, dict):
        for nested in value.values():
            yield from _numeric_values(nested)
        return

    if isinstance(value, (list, tuple)):
        for nested in value:
            yield from _numeric_values(nested)
        return

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return

    if abs(numeric) > 1e-12:
        yield numeric


def _is_vector(value) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return False

    try:
        for item in value:
            float(item)
    except (TypeError, ValueError):
        return False

    return True


def _soc_axis_from_settings(settings: dict) -> tuple[float, float, float]:
    value = settings.get("SAXIS") or [0, 0, 1]
    try:
        x, y, z = (float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, ValueError, IndexError):
        return (0.0, 0.0, 1.0)

    norm = (x * x + y * y + z * z) ** 0.5
    if norm <= 0:
        return (0.0, 0.0, 1.0)

    return (x / norm, y / norm, z / norm)


def _soc_vector_from_scalar(value, axis: tuple[float, float, float]) -> list[float]:
    moment = float(value)
    # ``+ 0.0`` normalises negative zero so zero moments print as 0.0.
    return [component * moment + 0.0 for component in axis]


def _native_magmom_defaults() -> dict:
    from pymatgen.io.vasp.sets import MPRelaxSet

    return dict((MPRelaxSet.CONFIG.get("INCAR") or {}).get("MAGMOM") or {})


def _site_magmom_candidates(site) -> tuple[str, ...]:
    candidates = []
    for attribute in ("species_string", "specie"):
        value = getattr(site, attribute, None)
        if value is not None:
            candidates.append(str(value))

    specie = getattr(site, "specie", None)
    symbol = getattr(specie, "symbol", None)
    if symbol:
        candidates.append(str(symbol))

    element = getattr(specie, "element", None)
    element_symbol = getattr(element, "symbol", None)
    if element_symbol:
        candidates.append(str(element_symbol))

    return tuple(dict.fromkeys(candidates))


def _site_scalar_magmom(site, defaults: dict) -> float:
    properties = getattr(site, "properties", {}) or {}
    if "magmom" in properties:
        value = properties["magmom"]
        if _is_vector(value):
            return float(value[2])
        try:
            return float(value)
        except (TypeError, ValueError):
            pass

    specie = getattr(site, "specie", None)
    spin = getattr(specie, "spin", None)
    if spin is not None:
        try:
            return float(spin)
        except (TypeError, ValueError):
            pass

    for candidate in _site_magmom_candidates(site):
        if candidate in defaults:
            return float(defaults[candidate])

    return 0.6


def _magmom_value_for_site(magmom: dict, site):
    for candidate in _site_magmom_candidates(site):
        if candidate in magmom:
            return magmom[candidate]
    return None


def _coerce_soc_magmom_value(value, axis: tuple[float, float, float]):
    if _is_vector(value):
        return [float(component) for component in value]
    return _soc_vector_from_scalar(value, axis)


def _soc_magmom_key_for_site(site) -> str:
    for candidate in _site_magmom_candidates(site):
        if candidate:
            return candidate
    return str(site)


def _magmom_dict_from_site_values(structure, values, axis: tuple[float, float, float]):
    vectors = {}
    for site, value in zip(structure, values):
        key = _soc_magmom_key_for_site(site)
        vectors.setdefault(key, _coerce_soc_magmom_value(value, axis))
    return vectors


def _site_explicit_scalar_magmom(site) -> float:
    properties = getattr(site, "properties", {}) or {}
    if "magmom" in properties:
        value = properties["magmom"]
        if _is_vector(value):
            return float(value[2])
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    return 0.0


def _coerce_soc_magmom_setting(
    magmom,
    structure,
    axis: tuple[float, float, float],
    *,
    magnetic: bool,
):
    if magnetic:
        defaults = _native_magmom_defaults()

        def default_scalar(site) -> float:
            return _site_scalar_magmom(site, defaults)
    else:
        # Non-magnetic SOC: only moments given explicitly on the structure
        # sites are kept; everything else starts from a zero vector.
        def default_scalar(site) -> float:
            return _site_explicit_scalar_magmom(site)

    if isinstance(magmom, dict):
        vectors = {}
        for site in structure:
            key = _soc_magmom_key_for_site(site)
            if key in vectors:
                continue
            value = _magmom_value_for_site(magmom, site)
            if value is None:
                value = default_scalar(site)
            vectors[key] = _coerce_soc_magmom_value(value, axis)
        return vectors

    if isinstance(magmom, (list, tuple)) and magmom:
        if len(magmom) == len(structure):
            return _magmom_dict_from_site_values(structure, magmom, axis)
        if len(magmom) == 3 * len(structure):
            values = [
                [float(magmom[index]), float(magmom[index + 1]), float(magmom[index + 2])]
                for index in range(0, len(magmom), 3)
            ]
            return _magmom_dict_from_site_values(structure, values, axis)

    vectors = {}
    for site in structure:
        key = _soc_magmom_key_for_site(site)
        if key not in vectors:
            vectors[key] = _soc_vector_from_scalar(
                default_scalar(site),
                axis,
            )
    return vectors


def soc_initial_moments_are_magnetic(modifiers, *, structure=None) -> bool:
    """Return whether an SOC stage starts from non-zero magnetic moments.

    BMD policy: a non-collinear stage keeps the pymatgen/Materials Project
    magnetic starting moments when the stage is Spin Polarised or the
    structure contains an element in the spin method-consideration screen.
    Every automatic SOC stage of a Desired Output is Spin Polarised (method
    considerations policy v8), so it always starts from those moments; a
    Custom SOC stage that is not Spin Polarised and has no screen element
    starts from zero vector moments.
    """

    if Modifier.SPIN_POLARIZED in calculation_modifiers_from_options(modifiers=modifiers):
        return True
    return structure_triggers_spin_screen(structure)


def structure_triggers_spin_screen(structure) -> bool:
    from backend.calculations.method_considerations import SPIN_TRIGGER_ELEMENT_CLASSES

    return any(
        symbol in SPIN_TRIGGER_ELEMENT_CLASSES
        for symbol in _structure_element_symbols(structure)
    )


def _structure_element_symbols(structure) -> set[str]:
    symbols: set[str] = set()
    try:
        sites = list(structure)
    except TypeError:
        return symbols
    for site in sites:
        species = getattr(site, "species", None)
        elements = getattr(species, "elements", None)
        if elements:
            for element in elements:
                symbol = getattr(element, "symbol", None)
                if symbol:
                    symbols.add(str(symbol))
            continue
        specie = getattr(site, "specie", None)
        symbol = getattr(specie, "symbol", None)
        if symbol:
            symbols.add(str(symbol))
    return symbols


def apply_soc_magmom_settings(user_incar, *, structure, magnetic: bool) -> dict:
    settings = dict(user_incar or {})
    try:
        site_count = len(structure)
    except TypeError:
        return settings

    if site_count <= 0:
        return settings

    try:
        sites = list(structure)
    except TypeError:
        return settings

    if not sites or not all(hasattr(site, "species_string") for site in sites):
        return settings

    axis = _soc_axis_from_settings(settings)
    settings["MAGMOM"] = _coerce_soc_magmom_setting(
        settings.get("MAGMOM"),
        sites,
        axis,
        magnetic=magnetic,
    )
    return settings


def dispersion_method_for_stage(stage: StageSpec) -> str | None:
    if Modifier.DISPERSION not in stage.modifiers:
        return None
    return dispersion_method_from_options(stage.options)


def _dispersion_vdw_for_modifiers(modifiers, method=None) -> str | None:
    calculation_modifiers = calculation_modifiers_from_options(modifiers=modifiers)
    if Modifier.DISPERSION not in calculation_modifiers:
        return None
    return dispersion_method_from_options({"dispersion": {"method": method}})


def build_relax_input_set_generator(
    structure,
    *,
    isif=None,
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    dispersion_method=None,
    frozen_dft_u=None,
):
    from atomate2.vasp.sets.core import RelaxSetGenerator

    calculation_modifiers = calculation_modifiers_from_options(
        modifiers=modifiers,
        spin_polarized=spin_polarized,
    )
    user_incar = dict(incar or {})
    user_incar = apply_modifier_incar_settings(
        user_incar,
        modifiers=calculation_modifiers,
    )
    user_incar = apply_frozen_dft_u_settings(
        user_incar,
        frozen_dft_u=frozen_dft_u,
        modifiers=calculation_modifiers,
    )
    if Modifier.SOC in calculation_modifiers:
        user_incar = apply_soc_magmom_settings(
            user_incar,
            structure=structure,
            magnetic=soc_initial_moments_are_magnetic(
                calculation_modifiers,
                structure=structure,
            ),
        )
    if isif is not None:
        user_incar["ISIF"] = isif
    policy_theory = Theory.from_value(theory)
    user_incar = apply_theory_incar_settings(
        user_incar,
        theory=policy_theory,
        stage=CalculationStage.RELAX,
    )
    user_incar = apply_stage_base_incar_settings(
        StageType.RELAX,
        user_incar,
        explicit_user_settings=incar,
    )
    user_incar = apply_stage_resource_incar_settings(
        user_incar,
        stage_type=StageType.RELAX,
        resources=resources,
    )
    vdw = _dispersion_vdw_for_modifiers(calculation_modifiers, dispersion_method)

    return _generator_class_for_frozen_dft_u(RelaxSetGenerator, frozen_dft_u)(
        vdw=vdw,
        user_potcar_functional=potcar_functional,
        user_kpoints_settings=ksettings_for_modifiers(
            structure,
            kpoints,
            modifiers=calculation_modifiers,
        ),
        user_incar_settings=user_incar,
        **_frozen_dft_u_generator_kwargs(frozen_dft_u),
    )


def build_relax_flow(
    structure,
    *,
    label="vasp_run",
    name=".",
    isif=None,
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    dispersion_method=None,
):
    from atomate2.vasp.jobs.core import RelaxMaker
    from jobflow import Flow

    generator = build_relax_input_set_generator(
        structure,
        isif=isif,
        theory=theory,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
        dispersion_method=dispersion_method,
    )
    maker = RelaxMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=generator,
        name=("relax_ions" if isif == 2 else "relax"),
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    )

    step_name = name.replace("00_", "").replace("01_", "").replace("02_", "").strip("./")
    flow_name = label if name in (".", "") else label + "_" + step_name

    return Flow([maker.make(structure)], name=flow_name)


def build_double_relax_flow(
    structure,
    *,
    label="vasp_run",
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    dispersion_method=None,
):
    from atomate2.vasp.jobs.core import RelaxMaker
    from jobflow import Flow

    stage_directories = calculation_stage_directories(
        CalculationSpec(Purpose.DOUBLE_RELAX, modifiers=modifiers or ())
    )
    first_stage_dir, second_stage_dir = stage_directories

    first_generator = build_relax_input_set_generator(
        structure,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
        dispersion_method=dispersion_method,
    )
    first_maker = RelaxMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=first_generator,
        name=first_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    )
    first_relax = first_maker.make(structure)

    second_generator = build_relax_input_set_generator(
        first_relax.output.structure,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
        dispersion_method=dispersion_method,
    )
    second_maker = RelaxMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=second_generator,
        name=second_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    )
    second_relax = second_maker.make(first_relax.output.structure)

    try:
        return Flow(
            [first_relax, second_relax],
            name=f"{label}_double_relax",
            metadata={"bmd_stage_directories": stage_directories},
        )
    except TypeError:
        flow = Flow([first_relax, second_relax], name=f"{label}_double_relax")
        flow.bmd_stage_directories = stage_directories
        return flow


def build_relax_static_flow(
    structure,
    *,
    label="vasp_run",
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    dispersion_method=None,
):
    from atomate2.vasp.jobs.core import RelaxMaker, StaticMaker
    from jobflow import Flow

    calculation_theory = Theory.from_value(theory)
    stage_directories = calculation_stage_directories(
        CalculationSpec(
            Purpose.RELAX_STATIC,
            theory=calculation_theory,
            modifiers=modifiers or (),
        )
    )
    relax_stage_dir, static_stage_dir = stage_directories

    relax_generator = build_relax_input_set_generator(
        structure,
        theory=calculation_theory,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
        dispersion_method=dispersion_method,
    )
    relax_job = RelaxMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=relax_generator,
        name=relax_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(structure)

    static_generator = build_static_input_set_generator(
        relax_job.output.structure,
        hse=_is_hse_incar(incar or {}),
        intent="final",
        theory=calculation_theory,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
        dispersion_method=dispersion_method,
    )
    static_job = StaticMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=static_generator,
        name=static_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(
        relax_job.output.structure,
        prev_dir=relax_job.output.dir_name,
    )

    try:
        return Flow(
            [relax_job, static_job],
            name=f"{label}_relax_static",
            metadata={"bmd_stage_directories": stage_directories},
        )
    except TypeError:
        flow = Flow([relax_job, static_job], name=f"{label}_relax_static")
        flow.bmd_stage_directories = stage_directories
        return flow


def _static_user_incar_settings(
    *,
    hse=False,
    prep_for_gw=False,
    intent="final",
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    resource_stage_type=StageType.STATIC,
    structure=None,
    magmom_structure=None,
):
    calculation_modifiers = calculation_modifiers_from_options(
        modifiers=modifiers,
        spin_polarized=spin_polarized,
    )
    user_incar = dict(incar or {})
    user_incar = apply_modifier_incar_settings(
        user_incar,
        modifiers=calculation_modifiers,
    )
    if Modifier.SOC in calculation_modifiers:
        user_incar = apply_soc_magmom_settings(
            user_incar,
            structure=magmom_structure or structure,
            magnetic=soc_initial_moments_are_magnetic(
                calculation_modifiers,
                structure=magmom_structure or structure,
            ),
        )

    policy_theory = Theory.HSE06 if hse else Theory.from_value(theory)
    user_incar = apply_theory_incar_settings(
        user_incar,
        theory=policy_theory,
        stage=CalculationStage.STATIC,
    )
    hybrid = theory_uses_hybrid_functional(policy_theory) or _is_hse_incar(user_incar)
    if hybrid:
        for key in ("KPAR", "NPAR"):
            user_incar.pop(key, None)

    user_incar = apply_stage_base_incar_settings(
        StageType.STATIC,
        user_incar,
        intent=intent,
    )

    if prep_for_gw:
        user_incar["LWAVE"] = True
        user_incar["LCHARG"] = True

    if prep_for_gw:
        user_incar = apply_resource_incar_settings(
            user_incar,
            resources=resources,
            allow_ncore=False,
        )
    else:
        user_incar = apply_stage_resource_incar_settings(
            user_incar,
            stage_type=resource_stage_type,
            resources=resources,
        )

    return user_incar


def _static_restart_incar_settings(
    *,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    resource_stage_type=StageType.STATIC,
    structure=None,
    magmom_structure=None,
):
    settings = _static_user_incar_settings(
        hse=_is_hse_incar(incar or {}),
        intent="final",
        theory=Theory.HSE06 if _is_hse_incar(incar or {}) else Theory.PBE,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        resource_stage_type=resource_stage_type,
        structure=structure,
        magmom_structure=magmom_structure,
    )
    return apply_stage_restart_incar_settings(resource_stage_type, settings)


def _hse_band_structure_incar_settings(
    *,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    structure=None,
):
    calculation_modifiers = calculation_modifiers_from_options(
        modifiers=modifiers,
        spin_polarized=spin_polarized,
    )
    user_incar = dict(incar or {})
    user_incar = apply_modifier_incar_settings(
        user_incar,
        modifiers=calculation_modifiers,
    )
    if Modifier.SOC in calculation_modifiers and structure is not None:
        user_incar = apply_soc_magmom_settings(
            user_incar,
            structure=structure,
            magnetic=soc_initial_moments_are_magnetic(
                calculation_modifiers,
                structure=structure,
            ),
        )

    user_incar = apply_hse_band_structure_base_incar_settings(user_incar)

    user_incar = apply_theory_incar_settings(
        user_incar,
        theory=Theory.HSE06,
        stage=CalculationStage.BAND_STRUCTURE,
    )
    user_incar = apply_stage_resource_incar_settings(
        user_incar,
        stage_type=StageType.BAND_STRUCTURE,
        resources=resources,
    )
    return user_incar


def _hse_dos_incar_settings(
    *,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    structure=None,
):
    calculation_modifiers = calculation_modifiers_from_options(
        modifiers=modifiers,
        spin_polarized=spin_polarized,
    )
    user_incar = dict(incar or {})
    user_incar = apply_modifier_incar_settings(
        user_incar,
        modifiers=calculation_modifiers,
    )
    if Modifier.SOC in calculation_modifiers and structure is not None:
        user_incar = apply_soc_magmom_settings(
            user_incar,
            structure=structure,
            magnetic=soc_initial_moments_are_magnetic(
                calculation_modifiers,
                structure=structure,
            ),
        )

    user_incar = apply_hse_dos_base_incar_settings(user_incar)

    user_incar = apply_theory_incar_settings(
        user_incar,
        theory=Theory.HSE06,
        stage=CalculationStage.DOS,
    )
    user_incar = apply_stage_resource_incar_settings(
        user_incar,
        stage_type=StageType.DOS,
        resources=resources,
    )
    return user_incar


def _static_generator_base_class(atomate2_static_generator, *, hybrid: bool):
    """Generator class of a Static Energy: BMD's static k-point standard
    (``backend.calculations.static_kpoints``) for semilocal statics, atomate2's
    own static generator (reciprocal density 64) for hybrid-functional ones."""

    if hybrid:
        return atomate2_static_generator
    from backend.calculations.static_kpoints import bmd_static_generator_class

    return bmd_static_generator_class(atomate2_static_generator)


def build_static_input_set_generator(
    structure,
    *,
    hse=False,
    prep_for_gw=False,
    intent="final",
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    magmom_structure=None,
    dispersion_method=None,
    frozen_dft_u=None,
):
    from atomate2.vasp.sets.core import StaticSetGenerator

    calculation_modifiers = calculation_modifiers_from_options(
        modifiers=modifiers,
        spin_polarized=spin_polarized,
    )
    user_incar_settings = _static_user_incar_settings(
        hse=hse,
        prep_for_gw=prep_for_gw,
        intent=intent,
        theory=theory,
        modifiers=calculation_modifiers,
        resources=resources,
        incar=incar,
        structure=structure,
        magmom_structure=magmom_structure,
    )
    user_incar_settings = apply_frozen_dft_u_settings(
        user_incar_settings,
        frozen_dft_u=frozen_dft_u,
        modifiers=calculation_modifiers,
    )

    vdw = _dispersion_vdw_for_modifiers(calculation_modifiers, dispersion_method)

    return _generator_class_for_frozen_dft_u(
        _static_generator_base_class(
            StaticSetGenerator,
            hybrid=(
                hse
                or theory_uses_hybrid_functional(theory)
                or _is_hse_incar(user_incar_settings)
                or _is_hse_incar(incar or {})
            ),
        ),
        frozen_dft_u,
    )(
        vdw=vdw,
        user_potcar_functional=potcar_functional,
        user_kpoints_settings=ksettings_for_modifiers(
            structure,
            kpoints,
            modifiers=calculation_modifiers,
        ),
        user_incar_settings=user_incar_settings,
        **_frozen_dft_u_generator_kwargs(frozen_dft_u),
    )


def build_static_flow(
    structure,
    *,
    label="vasp_run",
    hse=False,
    prep_for_gw=False,
    intent="final",
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    dispersion_method=None,
):
    from atomate2.vasp.jobs.core import StaticMaker
    from jobflow import Flow

    hybrid_static = (
        hse
        or theory_uses_hybrid_functional(theory)
        or _is_hse_incar(incar or {})
    )
    generator = build_static_input_set_generator(
        structure,
        hse=hse,
        prep_for_gw=prep_for_gw,
        intent=intent,
        theory=theory,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
        dispersion_method=dispersion_method,
    )
    maker = StaticMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=generator,
        name=("hse_static" if hybrid_static else "static"),
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    )

    return Flow(
        [maker.make(structure)],
        name=label + ("_hse_static" if hybrid_static else "_static"),
    )


def build_dos_input_set_generator(
    structure,
    *,
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    magmom_structure=None,
):
    calculation_modifiers = calculation_modifiers_from_options(
        modifiers=modifiers,
        spin_polarized=spin_polarized,
    )
    policy_theory = Theory.from_value(theory)
    if theory_uses_hybrid_functional(policy_theory):
        from atomate2.vasp.sets.core import HSEBSSetGenerator

        dos_incar = _hse_dos_incar_settings(
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=incar,
            structure=magmom_structure or structure,
        )
        return HSEBSSetGenerator(
            mode="uniform",
            reciprocal_density=HSE_DOS_RECIPROCAL_DENSITY_DEFAULT,
            user_potcar_functional=potcar_functional,
            user_kpoints_settings=ksettings_for_modifiers(
                structure,
                kpoints,
                modifiers=calculation_modifiers,
            ),
            user_incar_settings=dos_incar,
        )

    from atomate2.vasp.sets.core import NonSCFSetGenerator

    from backend.calculations.dos_smearing import bmd_dos_generator_class

    # Keep the DOS grid and basis compatible with the preceding static CHGCAR.
    dos_incar = _static_restart_incar_settings(
        spin_polarized=spin_polarized,
        modifiers=calculation_modifiers,
        resources=resources,
        incar=incar,
        resource_stage_type=StageType.DOS,
        structure=structure,
        magmom_structure=magmom_structure,
    )

    # BMD sets the small-mesh smearing itself (bmd_compute.static_smearing/2).
    return bmd_dos_generator_class(NonSCFSetGenerator)(
        mode="uniform",
        user_potcar_functional=potcar_functional,
        user_kpoints_settings=ksettings_for_modifiers(
            structure,
            kpoints,
            modifiers=calculation_modifiers,
        ),
        user_incar_settings=dos_incar,
    )


def build_dos_flow(
    structure,
    *,
    label="vasp_run",
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
):
    from atomate2.vasp.jobs.core import NonSCFMaker, RelaxMaker, StaticMaker
    from jobflow import Flow

    stage_directories = calculation_stage_directories(
        CalculationSpec(Purpose.DOS, modifiers=modifiers or ())
    )
    relax_stage_dir, static_stage_dir, dos_stage_dir = stage_directories

    relax_generator = build_relax_input_set_generator(
        structure,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )
    relax_job = RelaxMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=relax_generator,
        name=relax_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(structure)

    static_generator = build_static_input_set_generator(
        relax_job.output.structure,
        hse=_is_hse_incar(incar or {}),
        intent="final",
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )
    static_job = StaticMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=static_generator,
        name=static_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(
        relax_job.output.structure,
        prev_dir=relax_job.output.dir_name,
    )

    dos_generator = build_dos_input_set_generator(
        static_job.output.structure,
        theory=Theory.PBE,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )
    dos_job = NonSCFMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=dos_generator,
        name=dos_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(
        static_job.output.structure,
        prev_dir=static_job.output.dir_name,
        mode="uniform",
    )

    try:
        return Flow(
            [relax_job, static_job, dos_job],
            name=f"{label}_dos",
            metadata={"bmd_stage_directories": stage_directories},
        )
    except TypeError:
        flow = Flow([relax_job, static_job, dos_job], name=f"{label}_dos")
        flow.bmd_stage_directories = stage_directories
        return flow


def build_band_structure_input_set_generator(
    structure,
    *,
    theory=Theory.PBE,
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
    magmom_structure=None,
    evidence_stage_index=None,
):
    calculation_modifiers = calculation_modifiers_from_options(
        modifiers=modifiers,
        spin_polarized=spin_polarized,
    )
    if Modifier.GAMMA_ONLY in calculation_modifiers:
        raise CalculationValidationError(
            "Gamma-only k-points are not compatible with a Band Structure calculation.",
            suggestion=(
                "Remove Gamma-only so BMD Compute can generate the required "
                "high-symmetry line-mode k-point path."
            ),
        )

    policy_theory = Theory.from_value(theory)
    if theory_uses_hybrid_functional(policy_theory):
        from atomate2.vasp.sets.core import HSEBSSetGenerator

        band_incar = _hse_band_structure_incar_settings(
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=incar,
            structure=magmom_structure or structure,
        )
        from backend.calculations.hse_band_kpoints import (
            full_zone_hse_band_structure_generator_class,
            uses_full_zone_weighted_kpoints,
        )

        generator_class = HSEBSSetGenerator
        if uses_full_zone_weighted_kpoints(
            StageType.BAND_STRUCTURE,
            policy_theory,
            calculation_modifiers,
        ):
            # SOC keeps ISYM=0, so the weighted SCF mesh must span the full
            # zone rather than pymatgen's symmetry-reduced set. Non-SOC HSE06
            # band structures keep the unmodified atomate2 generator.
            generator_class = full_zone_hse_band_structure_generator_class()
        from backend.calculations.hse_band_sigma import hse_band_sigma_generator_class

        # The initial SIGMA follows BMD Check C2's assessment of the preceding
        # HSE06 static at run time (backend.calculations.hse_band_sigma).
        return hse_band_sigma_generator_class(generator_class)(
            mode="line",
            line_density=line_mode_density(kpoints),
            reciprocal_density=HSE_BAND_STRUCTURE_RECIPROCAL_DENSITY_DEFAULT,
            user_potcar_functional=potcar_functional,
            user_incar_settings=band_incar,
            bmd_sigma_evidence_stage_index=evidence_stage_index,
        )

    from atomate2.vasp.sets.core import NonSCFSetGenerator

    # Keep the band path grid and basis compatible with the preceding static CHGCAR.
    band_incar = _static_restart_incar_settings(
        spin_polarized=spin_polarized,
        modifiers=calculation_modifiers,
        resources=resources,
        incar=incar,
        resource_stage_type=StageType.BAND_STRUCTURE,
        structure=structure,
        magmom_structure=magmom_structure,
    )
    # A k-point path has no tetrahedra: Gaussian smearing, set explicitly
    # rather than left to pymatgen's too-few-k-points fallback (SIGMA = 0.05).
    band_incar["ISMEAR"] = 0

    return NonSCFSetGenerator(
        mode="line",
        user_potcar_functional=potcar_functional,
        user_kpoints_settings=line_mode_ksettings(kpoints),
        user_incar_settings=band_incar,
    )


def build_band_structure_flow(
    structure,
    *,
    label="vasp_run",
    spin_polarized=False,
    modifiers=None,
    resources=None,
    incar=None,
    kpoints=None,
    potcar_functional="PBE_64",
):
    from atomate2.vasp.jobs.core import NonSCFMaker, RelaxMaker, StaticMaker
    from jobflow import Flow

    stage_directories = calculation_stage_directories(
        CalculationSpec(Purpose.BAND_STRUCTURE, modifiers=modifiers or ())
    )
    relax_stage_dir, static_stage_dir, band_stage_dir = stage_directories

    relax_generator = build_relax_input_set_generator(
        structure,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )
    relax_job = RelaxMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=relax_generator,
        name=relax_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(structure)

    static_generator = build_static_input_set_generator(
        relax_job.output.structure,
        hse=_is_hse_incar(incar or {}),
        intent="final",
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )
    static_job = StaticMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=static_generator,
        name=static_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(
        relax_job.output.structure,
        prev_dir=relax_job.output.dir_name,
    )

    band_generator = build_band_structure_input_set_generator(
        static_job.output.structure,
        theory=Theory.PBE,
        spin_polarized=spin_polarized,
        modifiers=modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )
    band_job = NonSCFMaker(
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
        input_set_generator=band_generator,
        name=band_stage_dir,
        run_vasp_kwargs=run_vasp_kwargs_for_modifiers(modifiers),
    ).make(
        static_job.output.structure,
        prev_dir=static_job.output.dir_name,
        mode="line",
    )

    try:
        return Flow(
            [relax_job, static_job, band_job],
            name=f"{label}_band_structure",
            metadata={"bmd_stage_directories": stage_directories},
        )
    except TypeError:
        flow = Flow([relax_job, static_job, band_job], name=f"{label}_band_structure")
        flow.bmd_stage_directories = stage_directories
        return flow


def _stage_options(stage: StageSpec) -> dict:
    return dict(stage.options or {})


def _stage_incar(stage: StageSpec, global_incar: dict | None) -> dict:
    user_incar = dict(global_incar or {})
    user_incar.update(_stage_options(stage).get("incar") or {})
    return user_incar


def _stage_kpoints(stage: StageSpec, global_kpoints):
    return _stage_options(stage).get("kpoints", global_kpoints)


def _single_stage_job_name(stage: StageSpec, user_incar: dict | None = None) -> str:
    if stage.stage_type is StageType.RELAX:
        return "relax_ions" if Modifier.IONS_ONLY in stage.modifiers else "relax"

    if stage.stage_type is StageType.STATIC:
        return "hse_static" if theory_uses_hybrid_functional(stage.theory) or _is_hse_incar(user_incar or {}) else "static"

    if stage.stage_type is StageType.DOS:
        return "dos"

    if stage.stage_type is StageType.BAND_STRUCTURE:
        return "band_structure"

    if stage.stage_type is StageType.PHONON_FORCES:
        return "phonon"

    return stage.stage_type.value


def _workflow_flow_suffix(workflow: WorkflowSpec) -> str:
    # Naming only: the relaxation protocol marks and frozen cutoff records do
    # not change which legacy flow name a stage sequence has always had.
    from backend.calculations.geometry_relaxation import without_relaxation_options

    compatible_spec = calculation_spec_from_workflow_spec(without_relaxation_options(workflow))
    if compatible_spec is not None:
        if (
            compatible_spec.purpose is Purpose.RELAX
            and Modifier.IONS_ONLY not in compatible_spec.modifiers
        ):
            return ""
        if (
            compatible_spec.purpose is Purpose.STATIC
            and theory_uses_hybrid_functional(compatible_spec.theory)
        ):
            return "hse_static"
        return legacy_workflow_from_spec(compatible_spec)

    if workflow.stages and workflow.stages[-1].stage_type is StageType.PHONON_FORCES:
        return "phonons"

    return "custom_workflow"


def _stage_artifact_metadata(stage_artifacts: tuple[dict, ...] | None) -> list[dict]:
    return [
        {
            "write_wavecar": bool(policy.get("write_wavecar")),
            "copy_from_previous": list(policy.get("copy_from_previous") or ()),
        }
        for policy in (stage_artifacts or ())
    ]


def _flow_with_stage_metadata(
    jobs,
    *,
    name: str,
    stage_directories: tuple[str, ...],
    stage_artifacts: tuple[dict, ...] | None = None,
):
    from jobflow import Flow

    metadata = {"bmd_stage_directories": stage_directories}
    artifact_metadata = _stage_artifact_metadata(stage_artifacts)
    if artifact_metadata:
        metadata["bmd_stage_artifacts"] = artifact_metadata

    if stage_directories:
        try:
            return Flow(
                jobs,
                name=name,
                metadata=metadata,
            )
        except TypeError:
            flow = Flow(jobs, name=name)
            flow.bmd_stage_directories = stage_directories
            if artifact_metadata:
                flow.bmd_stage_artifacts = artifact_metadata
            return flow

    return Flow(jobs, name=name)


def build_atomate2_flow_for_workflow_spec(
    structure,
    workflow_spec: WorkflowSpec,
    *,
    label="vasp_run",
    incar=None,
    kpoints=None,
    resources=None,
    potcar_functional="PBE_64",
    dft_u_expectations=None,
):
    from atomate2.vasp.jobs.core import NonSCFMaker, RelaxMaker, StaticMaker

    reject_unsupported_structure_constraints(structure)
    workflow = validate_workflow_spec(workflow_spec)
    from backend.calculations.geometry_relaxation import require_cutoff_functional

    require_cutoff_functional(workflow, potcar_functional)
    stage_directories = workflow_stage_directories(workflow)
    stage_artifacts = workflow_stage_artifact_policies(workflow)
    jobs = []
    previous_job = None
    # Runner layout: the workflow stages plus the adaptive geometry-convergence
    # controller directly after the final protocol pass (its own directory; the
    # workflow's stage numbering and directories are unchanged).
    runner_directories: list[str] = []
    runner_artifacts: list[dict] = []
    controller = None
    controller_position = None

    for index, stage in enumerate(workflow.stages):
        user_incar = _stage_incar(stage, incar)
        user_incar = apply_stage_artifact_incar_settings(
            user_incar,
            artifact_policy=stage_artifacts[index],
        )
        user_incar = apply_geometry_relaxation_incar_settings(
            user_incar,
            workflow=workflow,
            index=index,
        )
        stage_kpoints = _stage_kpoints(stage, kpoints)
        stage_structure = (
            previous_job.output.structure
            if previous_job is not None
            else structure
        )
        stage_name = (
            stage_directories[index]
            if stage_directories
            else _single_stage_job_name(stage, user_incar)
        )
        spin_polarized = Modifier.SPIN_POLARIZED in stage.modifiers
        stage_dispersion_method = dispersion_method_for_stage(stage)
        run_vasp_kwargs = run_vasp_kwargs_for_modifiers(stage.modifiers)
        frozen_dft_u = frozen_dft_u_for_stage(
            stage,
            expected_generated=(dft_u_expectations or {}).get(index + 1),
        )

        standard_job = r2scan_standard.implicit_job(stage)
        if standard_job is not None:
            # The r2SCAN standard: atomate2's own MP24 maker for this job
            # (r2SCAN spec section 2.3). Its KSPACING comes from the previous
            # job's band gap, read from prev_dir; the r2SCAN relaxation and
            # static also copy WAVECAR and CHGCAR from it.
            relax_maker = r2scan_standard.build_maker(
                stage,
                name=stage_name,
                ncore=(
                    ncore_for_execution_resources(resources)
                    if stage_allows_automatic_ncore(stage.stage_type)
                    else None
                ),
                run_vasp_kwargs=run_vasp_kwargs,
                magmom_structure=structure,
            )
            if previous_job is None:
                job = relax_maker.make(stage_structure)
            else:
                job = relax_maker.make(stage_structure, prev_dir=previous_job.output.dir_name)

        elif stage.stage_type is StageType.RELAX:
            generator = build_relax_input_set_generator(
                stage_structure,
                isif=2 if Modifier.IONS_ONLY in stage.modifiers else None,
                theory=stage.theory,
                spin_polarized=spin_polarized,
                modifiers=stage.modifiers,
                resources=resources,
                incar=user_incar,
                kpoints=stage_kpoints,
                potcar_functional=potcar_functional,
                dispersion_method=stage_dispersion_method,
                frozen_dft_u=frozen_dft_u,
            )
            relax_maker = RelaxMaker(
                stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
                input_set_generator=generator,
                name=stage_name,
                # One SIGMA for every relaxation: no LargeSigmaHandler.
                run_vasp_kwargs=relax_run_vasp_kwargs(run_vasp_kwargs),
            )
            job = relax_maker.make(stage_structure)

        elif stage.stage_type is StageType.STATIC:
            generator = build_static_input_set_generator(
                stage_structure,
                hse=_is_hse_incar(user_incar),
                intent="final",
                theory=stage.theory,
                spin_polarized=spin_polarized,
                modifiers=stage.modifiers,
                resources=resources,
                incar=user_incar,
                kpoints=stage_kpoints,
                potcar_functional=potcar_functional,
                magmom_structure=structure,
                dispersion_method=stage_dispersion_method,
                frozen_dft_u=frozen_dft_u,
            )
            maker = StaticMaker(
                stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
                input_set_generator=generator,
                name=stage_name,
                run_vasp_kwargs=run_vasp_kwargs,
            )
            if previous_job is None:
                job = maker.make(stage_structure)
            else:
                job = maker.make(
                    stage_structure,
                    prev_dir=previous_job.output.dir_name,
                )

        elif stage.stage_type is StageType.DOS:
            generator = build_dos_input_set_generator(
                stage_structure,
                theory=stage.theory,
                spin_polarized=spin_polarized,
                modifiers=stage.modifiers,
                resources=resources,
                incar=user_incar,
                kpoints=stage_kpoints,
                potcar_functional=potcar_functional,
                magmom_structure=structure,
            )
            if theory_uses_hybrid_functional(stage.theory):
                from atomate2.vasp.jobs.core import HSEBSMaker

                hse_run_vasp_kwargs = dict(run_vasp_kwargs)
                hse_run_vasp_kwargs.update(hse_band_structure_run_vasp_kwargs())
                job = HSEBSMaker(
                    stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
                    input_set_generator=generator,
                    name=stage_name,
                    run_vasp_kwargs=hse_run_vasp_kwargs,
                ).make(
                    stage_structure,
                    prev_dir=previous_job.output.dir_name,
                    mode="uniform",
                )
            else:
                job = NonSCFMaker(
                    stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
                    input_set_generator=generator,
                    name=stage_name,
                    run_vasp_kwargs=run_vasp_kwargs,
                ).make(
                    stage_structure,
                    prev_dir=previous_job.output.dir_name,
                    mode="uniform",
                )

        elif stage.stage_type is StageType.BAND_STRUCTURE:
            generator = build_band_structure_input_set_generator(
                stage_structure,
                theory=stage.theory,
                spin_polarized=spin_polarized,
                modifiers=stage.modifiers,
                resources=resources,
                incar=user_incar,
                kpoints=stage_kpoints,
                potcar_functional=potcar_functional,
                magmom_structure=structure,
                # Validation places the Static Energy stage immediately before.
                evidence_stage_index=index,
            )
            if theory_uses_hybrid_functional(stage.theory):
                from atomate2.vasp.jobs.core import HSEBSMaker
                from backend.calculations.hse_band_sigma import COPIED_PREVIOUS_STAGE_FILES

                hse_run_vasp_kwargs = dict(run_vasp_kwargs)
                hse_run_vasp_kwargs.update(hse_band_structure_run_vasp_kwargs())
                job = HSEBSMaker(
                    stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
                    input_set_generator=generator,
                    name=stage_name,
                    run_vasp_kwargs=hse_run_vasp_kwargs,
                    copy_vasp_kwargs={"additional_vasp_files": COPIED_PREVIOUS_STAGE_FILES},
                ).make(
                    stage_structure,
                    prev_dir=previous_job.output.dir_name,
                    mode="line",
                )
            else:
                job = NonSCFMaker(
                    stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
                    input_set_generator=generator,
                    name=stage_name,
                    run_vasp_kwargs=run_vasp_kwargs,
                ).make(
                    stage_structure,
                    prev_dir=previous_job.output.dir_name,
                    mode="line",
                )

        elif stage.stage_type is StageType.PHONON_FORCES:
            # atomate2's phonon flow on the previous relax output. Phonopy
            # (through atomate2) generates the supercell, the displacements
            # and the force constants at run time; validation guarantees the
            # previous stage is a full PBE relax and that this stage is last.
            job = build_phonon_forces_flow(
                stage_structure,
                stage=stage,
                name=stage_name,
                potcar_functional=potcar_functional,
                run_vasp_kwargs=run_vasp_kwargs,
            )

        else:
            raise CalculationValidationError(
                f"Unsupported stage type: {stage.stage_type.value}"
            )

        jobs.append(job)
        previous_job = job
        if stage_directories:
            runner_directories.append(stage_directories[index])
            runner_artifacts.append(stage_artifacts[index])

        from backend.calculations.geometry_convergence import STAGE_DIRECTORY, stage_convergence_record

        convergence = stage_convergence_record(stage)
        if convergence is not None and stage.stage_type is StageType.RELAX:
            from backend.calculations.geometry_convergence_jobs import controller_job

            if controller is not None:
                # Defensive (validation already refuses it): every controller
                # would share one directory and one record.
                raise CalculationValidationError(
                    "BMD Compute v1 supports one BMD Geometry Relaxation (with its adaptive "
                    "geometry convergence) per workflow.",
                    suggestion="Keep one BMD Geometry Relaxation pair, then rebuild the calculation.",
                    diagnostic={"code": "geometry_relaxation_multiple_pairs"},
                )

            # Downstream stages receive the controller's output: the accepted
            # geometry and the accepted relaxation's directory.
            controller = controller_job(job, convergence, maker=relax_maker, theory=stage.theory.value)
            controller_position = len(jobs)
            jobs.append(controller)
            previous_job = controller
            if stage_directories:
                runner_directories.append(STAGE_DIRECTORY)
                runner_artifacts.append({"write_wavecar": False, "copy_from_previous": ()})

    if controller is not None:
        controller.function_kwargs["downstream_cutoffs"] = _downstream_cutoffs(
            jobs[controller_position + 1 :],
            workflow.stages[len(jobs[: controller_position]) :],
        )

    suffix = _workflow_flow_suffix(workflow)
    flow_name = label if not suffix else f"{label}_{suffix}"
    return _flow_with_stage_metadata(
        jobs,
        name=flow_name,
        stage_directories=tuple(runner_directories) if stage_directories else stage_directories,
        stage_artifacts=tuple(runner_artifacts) if stage_directories else stage_artifacts,
    )


def _downstream_cutoffs(jobs, stages) -> list[dict]:
    """ENCUT of every stage after the geometry-convergence controller (record)."""

    cutoffs = []
    for job, stage in zip(jobs, stages):
        makers = []
        maker = getattr(job, "maker", None)
        if maker is not None:
            makers.append(maker)
        for sub in getattr(job, "jobs", None) or ():
            nested = (getattr(sub, "function_kwargs", None) or {}).get("phonon_maker")
            if nested is not None:
                makers.append(nested)
        encuts = sorted(
            {
                (getattr(getattr(m, "input_set_generator", None), "user_incar_settings", None) or {}).get("ENCUT")
                for m in makers
            }
            - {None}
        )
        cutoffs.append(
            {
                "stage_type": stage.stage_type.value,
                "theory": stage.theory.value,
                "encut": encuts[0] if len(encuts) == 1 else (encuts or None),
            }
        )
    return cutoffs


def build_phonon_force_input_set_generator_for_stage(
    stage: StageSpec,
    *,
    potcar_functional="PBE_64",
):
    """atomate2's phonon-grade force-calculation generator for ``stage``."""

    from backend.calculations.geometry_relaxation import stage_cutoff_record
    from backend.phonons.workflow import build_phonon_force_input_set_generator

    from backend.calculations.geometry_convergence import stage_convergence_record

    # The species-dependent cutoff of the relaxation that produced the
    # structure (frozen on this stage at planning); with the adaptive
    # geometry convergence, the probe cutoff at which the accepted geometry
    # was verified. Stages recorded before the BMD Standard Geometry
    # Relaxation keep atomate2's phonon ENCUT.
    record = stage_cutoff_record(stage)
    convergence = stage_convergence_record(stage)
    if convergence is not None:
        force_encut = int(convergence["probe_encut"])
    elif record is not None:
        force_encut = int(record["ENCUT"])
    else:
        force_encut = None
    return build_phonon_force_input_set_generator(
        incar={"ENCUT": force_encut} if force_encut is not None else None,
        potcar_functional=potcar_functional,
        dispersion_vdw=_dispersion_vdw_for_modifiers(
            stage.modifiers,
            dispersion_method_for_stage(stage),
        ),
    )


def build_phonon_forces_flow(
    structure,
    *,
    stage: StageSpec,
    name: str,
    potcar_functional="PBE_64",
    run_vasp_kwargs=None,
):
    from backend.calculations.custodian_policy import phonon_force_run_vasp_kwargs
    from backend.phonons.workflow import build_phonon_flow, build_phonon_maker

    maker = build_phonon_maker(
        force_input_set_generator=build_phonon_force_input_set_generator_for_stage(
            stage,
            potcar_functional=potcar_functional,
        ),
        name=name,
        # One SIGMA across every displacement: no LargeSigmaHandler.
        run_vasp_kwargs=phonon_force_run_vasp_kwargs(run_vasp_kwargs),
        stop_children_kwargs=unsuccessful_stage_stop_children_kwargs(),
    )
    return build_phonon_flow(structure, maker)


def build_vasp_input_set_generator_for_spec(
    structure,
    spec: CalculationSpec,
    *,
    incar=None,
    kpoints=None,
    resources=None,
    potcar_functional="PBE_64",
):
    calculation_spec = validate_calculation_spec(spec)
    user_incar = dict(incar or {})
    calculation_modifiers = calculation_spec.modifiers
    spin_polarized = Modifier.SPIN_POLARIZED in calculation_modifiers

    if calculation_spec.purpose is Purpose.STATIC:
        return build_static_input_set_generator(
            structure,
            hse=_is_hse_incar(user_incar),
            intent="final",
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
            dispersion_method=dispersion_method_from_options({}),
        )

    if calculation_spec.purpose in (Purpose.RELAX, Purpose.DOUBLE_RELAX):
        return build_relax_input_set_generator(
            structure,
            isif=2 if Modifier.IONS_ONLY in calculation_spec.modifiers else None,
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
            dispersion_method=dispersion_method_from_options({}),
        )

    if calculation_spec.purpose is Purpose.RELAX_STATIC:
        return build_static_input_set_generator(
            structure,
            hse=_is_hse_incar(user_incar),
            intent="final",
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
            dispersion_method=dispersion_method_from_options({}),
        )

    if calculation_spec.purpose is Purpose.DOS:
        return build_dos_input_set_generator(
            structure,
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
        )

    if calculation_spec.purpose is Purpose.BAND_STRUCTURE:
        return build_band_structure_input_set_generator(
            structure,
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
        )

    raise ValueError(
        "Only single-step VASP input generation is migrated. "
        f"Purpose '{calculation_spec.purpose.value}' requires execution or non-Atomate2 logic."
    )


def build_vasp_input_set_for_spec(
    structure,
    spec: CalculationSpec,
    *,
    incar=None,
    kpoints=None,
    resources=None,
    potcar_functional="PBE_64",
):
    calculation_spec = validate_calculation_spec(spec)
    generator = build_vasp_input_set_generator_for_spec(
        structure,
        calculation_spec,
        incar=incar,
        kpoints=kpoints,
        resources=resources,
        potcar_functional=potcar_functional,
    )
    input_set = generator.get_input_set(structure, potcar_spec=True)
    validate_input_set_for_modifiers(input_set, spec=calculation_spec)
    return input_set


def build_atomate2_flow_for_spec(
    structure,
    spec: CalculationSpec,
    *,
    label="vasp_run",
    incar=None,
    kpoints=None,
    resources=None,
    potcar_functional="PBE_64",
):
    reject_unsupported_structure_constraints(structure)
    calculation_spec = validate_calculation_spec(spec)
    user_incar = dict(incar or {})
    calculation_modifiers = calculation_spec.modifiers
    spin_polarized = Modifier.SPIN_POLARIZED in calculation_modifiers

    if calculation_spec.purpose is Purpose.STATIC:
        return build_static_flow(
            structure,
            label=label,
            hse=_is_hse_incar(user_incar),
            intent="final",
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
            dispersion_method=dispersion_method_from_options({}),
        )

    if calculation_spec.purpose is Purpose.RELAX:
        return build_relax_flow(
            structure,
            label=label,
            isif=2 if Modifier.IONS_ONLY in calculation_spec.modifiers else None,
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
            dispersion_method=dispersion_method_from_options({}),
        )

    if calculation_spec.purpose is Purpose.RELAX_STATIC:
        return build_relax_static_flow(
            structure,
            label=label,
            theory=calculation_spec.theory,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
            dispersion_method=dispersion_method_from_options({}),
        )

    if calculation_spec.purpose is Purpose.DOUBLE_RELAX:
        return build_double_relax_flow(
            structure,
            label=label,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
            dispersion_method=dispersion_method_from_options({}),
        )

    if calculation_spec.purpose is Purpose.DOS:
        return build_dos_flow(
            structure,
            label=label,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
        )

    if calculation_spec.purpose is Purpose.BAND_STRUCTURE:
        return build_band_structure_flow(
            structure,
            label=label,
            spin_polarized=spin_polarized,
            modifiers=calculation_modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=kpoints,
            potcar_functional=potcar_functional,
        )

    raise ValueError(
        "Only single-step Atomate2 flow construction is migrated. "
        f"Purpose '{calculation_spec.purpose.value}' requires execution or non-Atomate2 logic."
    )


def build_atomate2_flow(
    structure,
    workflow,
    *,
    label="vasp_run",
    incar=None,
    kpoints=None,
    resources=None,
    potcar_functional="PBE_64",
):
    calculation_spec = calculation_spec_from_legacy(workflow, potcar_functional)
    from backend.calculations.builder import build_calculation_flow

    return build_calculation_flow(
        structure=structure,
        spec=calculation_spec,
        label=label,
        incar=incar,
        kpoints=kpoints,
        resources=resources,
        potcar_functional=potcar_functional,
    )


def frozen_dft_u_expectations_from_flow_spec(flow_spec: dict | None) -> dict[int, dict]:
    """Per-stage +U settings recorded at preparation, keyed by 1-based stage index."""

    treatments = dict((flow_spec or {}).get("automatic_treatments") or {})
    record = dict(treatments.get("dft_u") or {})
    expectations = {}
    for stage in record.get("generated_stages") or ():
        if isinstance(stage, dict) and isinstance(stage.get("stage_index"), int):
            expectations[stage["stage_index"]] = dict(stage)
    return expectations


def build_atomate2_flow_from_spec(
    structure,
    flow_spec: dict,
    *,
    run_name: str,
    resources=None,
):
    """
    Build the Atomate2 Flow represented by a SubmissionSpec flow_spec.

    Remote execution preserves the notebook behaviour of naming the Jobflow
    Flow after the concrete run directory while reusing the same scientific
    workflow construction used by the browser preview.
    """

    workflow_spec = workflow_spec_from_flow_spec(flow_spec)
    potcar_functional = flow_spec.get("potcar_functional") or "PBE_64"
    execution_resources = resources or flow_spec.get("execution_resources")
    from backend.calculations.builder import build_calculation_flow

    flow = build_calculation_flow(
        structure=structure,
        spec=workflow_spec,
        label=run_name,
        incar=flow_spec.get("incar") or flow_spec.get("incar_overrides") or {},
        kpoints=flow_spec.get("kpoints"),
        resources=execution_resources,
        potcar_functional=potcar_functional,
        dft_u_expectations=frozen_dft_u_expectations_from_flow_spec(flow_spec),
    )

    if getattr(flow, "name", None) == run_name:
        return flow

    try:
        flow.name = run_name
        return flow
    except Exception:
        from jobflow import Flow

        return Flow(list(getattr(flow, "jobs", []) or []), name=run_name)


__all__ = [
    "build_atomate2_flow",
    "build_atomate2_flow_from_spec",
    "build_atomate2_flow_for_spec",
    "build_atomate2_flow_for_workflow_spec",
    "build_band_structure_flow",
    "build_band_structure_input_set_generator",
    "build_dos_flow",
    "build_dos_input_set_generator",
    "build_double_relax_flow",
    "build_relax_static_flow",
    "build_relax_flow",
    "build_relax_input_set_generator",
    "build_static_flow",
    "build_static_input_set_generator",
    "build_vasp_input_set_for_spec",
    "build_vasp_input_set_generator_for_spec",
    "apply_soc_magmom_settings",
    "soc_initial_moments_are_magnetic",
    "structure_triggers_spin_screen",
    "vasp_job_kwargs_for_modifiers",
    "apply_stage_resource_incar_settings",
    "apply_spin_settings",
    "incar_relax",
    "incar_static",
    "ksettings",
    "line_mode_density",
    "line_mode_ksettings",
    "run_vasp_kwargs_for_modifiers",
    "vasp_command_for_modifiers",
    "vasp_executable_for_modifiers",
    "wavecar_carry_forward_transition",
    "workflow_stage_artifact_policies",
]
