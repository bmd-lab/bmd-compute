from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from backend.calculations.admission import stage_is_admissible_for_new_calculation
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    CalculationValidationError,
    modifier_display_name,
    stage_display_name,
    theory_display_name,
    validate_stage_spec,
    validate_workflow_spec,
)
# Load the pinned pymatgen +U table with this module rather than lazily
# inside a structure evaluation.
import pymatgen.io.vasp.sets  # noqa: F401

from backend.calculations.dft_u_policy import (
    CONSIDERATION_ID as DFT_U_POLICY_CONSIDERATION_ID,
    DECISION_SUPPRESS as DFT_U_DECISION_SUPPRESS,
    evaluate_dft_u,
)
from backend.structure_dimensionality import (
    OBSERVED as DIMENSIONALITY_OBSERVED,
    StructureDimensionalityObservation,
    observe_structure_dimensionality,
)


"""
Structure-aware method considerations for BMD Compute.

This module describes deterministic BMD Compute policy about optional VASP
treatments that may be worth considering for a submitted structure. It does
not modify workflows, generated inputs, or execution state.
"""


POLICY_VERSION = 9
# Policy v9 (r2SCAN spec PR 4, sections 4.1 and 8.1): considerations follow
# the functional of the plan's stages. The r2SCAN standard has no Hubbard U,
# so the DFT+U consideration is raised only when the plan has a PBE
# Geometry Optimisation or Static Energy stage (a PBE exception: Custom PBE
# precursors, phonons, the phase-diagram static until PR 5), the stages the
# U rule acts on; a plan with no such stage gets none. Phonons refuse a
# structure the U rule would treat whatever the plan: that refusal reads the
# DFT+U evaluation itself. The dispersion considerations are raised on every
# plan: BMD places dispersion only on PBE stages (section 4.2), and on a plan
# with no PBE stage the consideration is shown as the r2SCAN standard's
# stated limitation (decision C). Spin (always on) and SOC are unchanged
# (section 4.3). The composition-level considerations of a structure search
# are unchanged here; the search ladder moves in PR 6. Records made under
# v1-v8 stay readable: every consideration ID is kept.
DFT_U_ONLY_ON_PLANS_WITH_A_PBE_RELAX_OR_STATIC_FROM_VERSION = 9
DFT_U_CONSIDERATION_ID = DFT_U_POLICY_CONSIDERATION_ID
DFT_U_RECOMMENDED_STATUS = "recommended_for_consideration"
DFT_U_SUPPRESSED_STATUS = "suppressed_by_d0_gate"
SOC_HEAVY_ELEMENTS_CONSIDERATION_ID = "soc.heavy_elements"
# Policy v1-v7 raised spin only for elements in SPIN_TRIGGER_CLASSES. From v8
# a structure's own calculation is always spin-polarised (spin.always_on) and
# the element screen is evidence on that consideration (it still decides SOC
# starting moments, phonon refusal and structure-search admission). The
# element-screen consideration is still raised by the composition-level
# considerations a structure search uses (composition_method_consideration_payload),
# and its ID keeps records made under v1-v7 readable.
SPIN_COMPOSITION_CONSIDERATION_ID = "spin.composition_screen"
SPIN_ALWAYS_ON_CONSIDERATION_ID = "spin.always_on"
DISPERSION_TWO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID = (
    "dispersion.two_dimensional_connectivity"
)
DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID = (
    "dispersion.zero_dimensional_connectivity"
)
SOC_RECOMMENDED_STATUS = "recommended_for_consideration"
SPIN_RECOMMENDED_STATUS = "recommended_for_consideration"
DISPERSION_RECOMMENDED_STATUS = "recommended_for_consideration"
WORKFLOW_NOT_PROVIDED = "workflow_not_provided"
NOT_SELECTED = "not_selected"
ALREADY_SELECTED = "already_selected"
UNSUPPORTED_FOR_WORKFLOW = "unsupported_for_workflow"
INVALID_WORKFLOW = "invalid_workflow"

_ELEMENT_PRESENT_DETECTION_TYPE = "element_present"
_STRUCTURE_DIMENSIONALITY_OBSERVATION_ID = "structure_dimensionality.bonded_connectivity"
_TWO_DIMENSIONAL_CONNECTIVITY_TRIGGER = "two_dimensional_bonded_connectivity"
_ZERO_DIMENSIONAL_CONNECTIVITY_TRIGGER = "zero_dimensional_bonded_connectivity"
_SPIN_ALWAYS_ON_TRIGGER = "always_on"


def _build_trigger_element_classes(
    trigger_classes: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    element_classes: dict[str, list[str]] = {}
    for class_name, elements in trigger_classes.items():
        for element in elements:
            element_classes.setdefault(element, []).append(class_name)
    return {
        element: tuple(classes)
        for element, classes in sorted(element_classes.items())
    }


SOC_TRIGGER_CLASSES: Mapping[str, tuple[str, ...]] = {
    "4d_transition_metals": ("Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"),
    "5d_transition_metals": ("Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"),
    "lanthanides": (
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
    ),
    "actinides": (
        "Ac",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
        "Cm",
        "Bk",
        "Cf",
        "Es",
        "Fm",
        "Md",
        "No",
        "Lr",
    ),
    "heavy_p_block": ("Tl", "Pb", "Bi", "Po"),
}
SOC_TRIGGER_ELEMENT_CLASSES: Mapping[str, tuple[str, ...]] = (
    _build_trigger_element_classes(SOC_TRIGGER_CLASSES)
)
SPIN_TRIGGER_CLASSES: Mapping[str, tuple[str, ...]] = {
    "3d_spin_screen": ("Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni"),
    "4d_spin_screen": ("Mo", "Tc", "Ru", "Rh"),
    "5d_spin_screen": ("Re", "Os", "Ir"),
    "lanthanide_spin_screen": (
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
    ),
    "actinide_spin_screen": ("U", "Np", "Pu", "Am", "Cm", "Bk", "Cf"),
}
SPIN_TRIGGER_ELEMENT_CLASSES: Mapping[str, tuple[str, ...]] = (
    _build_trigger_element_classes(SPIN_TRIGGER_CLASSES)
)

_POLICY_SOURCE = {
    "policy_id": "bmd_compute.method_considerations",
    "policy_version": POLICY_VERSION,
    "implementation": "backend.calculations.method_considerations",
    "authority": "BMD Compute executable method-consideration policy",
}
_HEAVY_ELEMENT_SOC_REASON = (
    "This structure contains one or more heavy elements for which spin-orbit "
    "coupling may be important. Consider SOC when relativistic effects may "
    "materially affect the calculated properties."
)
_HEAVY_ELEMENT_SOC_LIMITATIONS = (
    "This is a composition-based screening consideration. Elemental presence "
    "alone does not establish that SOC materially affects the property of interest.",
    "This analysis does not determine oxidation state, bonding, band character, "
    "orbital contributions, or whether SOC is required.",
)
_SPIN_POLARISATION_REASON = (
    "This structure contains one or more elements for which spin-polarized "
    "electronic states may be relevant. Consider enabling Spin Polarised."
)
_SPIN_POLARISATION_LIMITATIONS = (
    "This is a composition-based screening consideration. Elemental presence "
    "alone does not establish that the material is magnetic, its magnetic "
    "ordering, or its ground-state magnetic moments.",
)
_SPIN_ALWAYS_ON_REASON = (
    "BMD Compute runs every structure spin-polarised, as the Materials Project "
    "does: spin polarisation can only lower or keep the energy, and a "
    "non-magnetic material converges to the same result as without it. "
    "Calculations start from ferromagnetic moments."
)
_SPIN_ALWAYS_ON_LIMITATIONS = (
    "Calculations start from the Materials Project/pymatgen ferromagnetic "
    "moments (0.6 uB for elements without a listed value). They can converge "
    "to a ferromagnetic or metastable state rather than the "
    "antiferromagnetic or ferrimagnetic ground state; no other magnetic "
    "orderings are searched.",
    "A non-magnetic material can keep a small spurious moment if the "
    "self-consistent cycle does not relax it to zero. Spin-orbit coupling "
    "stages also start from these moments, so non-magnetic heavy-element "
    "compounds may keep small spurious moments there and need extra SCF steps.",
    "Records made before policy version 8 ran without spin polarisation unless "
    "the structure contained an element of the former spin screen; compare "
    "energies only between records with the same spin state.",
)
_SPIN_ALWAYS_ON_REFERENCES = (
    {
        "role": "precedent: every calculation spin-polarised, ferromagnetic start",
        "citation": (
            "Materials Project documentation, Methodology: Calculation details"
        ),
        "url": (
            "https://docs.materialsproject.org/methodology/"
            "materials-methodology/calculation-details"
        ),
    },
    {
        "role": "starting moments (ISPIN = 2, MAGMOM table, 0.6 uB default)",
        "citation": "pymatgen MPRelaxSet (pymatgen.io.vasp.sets)",
    },
    {
        "role": "limitation: a ferromagnetic start may miss the magnetic ground state",
        "citation": (
            "M. K. Horton, J. H. Montoya, M. Liu and K. A. Persson, "
            "npj Comput. Mater. 5 (2019)"
        ),
        "doi": "10.1038/s41524-019-0199-7",
    },
)
_DISPERSION_CORRECTION_REASON = (
    "This structure has two-dimensional bonded connectivity. Dispersion "
    "interactions may therefore be important for interactions between the "
    "low-dimensional components. Consider enabling a dispersion correction."
)
_DFT_U_REASON = (
    "This oxide or fluoride contains an element for which the Materials Project "
    "GGA+U methodology applies a Hubbard U correction."
)
_DFT_U_LIMITATIONS = (
    "The U values are the Materials Project/pymatgen oxide and fluoride "
    "parameterisation, fitted to formation enthalpies. They are not determined "
    "for this material and are not uniquely required.",
    "Oxidation states are pymatgen charge-balance guesses from the composition, "
    "used only to recognise formally d0 compounds.",
)
_DISPERSION_CORRECTION_LIMITATIONS = (
    "This recommendation is based on bonded-connectivity dimensionality. It "
    "does not establish the magnitude of dispersion interactions or that a "
    "particular dispersion treatment is required.",
)
_ZERO_DIMENSIONAL_DISPERSION_REASON = (
    "This structure has zero-dimensional bonded connectivity: it consists of "
    "discrete molecules or atoms with no bonds between them (a molecular "
    "solid). Dispersion interactions may therefore be important for the "
    "interactions between those components. Consider enabling a dispersion "
    "correction."
)
_ZERO_DIMENSIONAL_DISPERSION_LIMITATIONS = (
    *_DISPERSION_CORRECTION_LIMITATIONS,
    "Zero-dimensional connectivity is read from CrystalNN bonds, which can miss "
    "hydrogen bonds and contacts to molecular ions. Ammonium salts such as "
    "NH4Cl and hydrogen-bonded ice are therefore also classified as "
    "zero-dimensional.",
    "Solid noble gases (for example Ar or Xe) and a single molecule in a "
    "vacuum box are also zero-dimensional.",
)
# Published methods behind the 0D rule. The two D3(BJ) references match the
# grimme2010_d3 and grimme2011_d3bj entries of the methods citation registry.
_ZERO_DIMENSIONAL_DISPERSION_REFERENCES = (
    {
        "role": "bonded connectivity (CrystalNN)",
        "citation": (
            "H. Pan, A. M. Ganose, M. Horton, M. Aykol, K. A. Persson, "
            "N. E. R. Zimmermann and A. Jain, Inorg. Chem. 60, 1590 (2021)"
        ),
        "doi": "10.1021/acs.inorgchem.0c02996",
    },
    {
        "role": "dimensionality of the bonded network (Larsen)",
        "citation": (
            "P. M. Larsen, M. Pandey, M. Strange and K. W. Jacobsen, "
            "Phys. Rev. Materials 3, 034003 (2019)"
        ),
        "doi": "10.1103/PhysRevMaterials.3.034003",
    },
    {
        "role": "DFT-D3 dispersion correction",
        "citation": (
            "S. Grimme, J. Antony, S. Ehrlich and H. Krieg, "
            "J. Chem. Phys. 132, 154104 (2010)"
        ),
        "doi": "10.1063/1.3382344",
    },
    {
        "role": "Becke-Johnson damping for D3",
        "citation": (
            "S. Grimme, S. Ehrlich and L. Goerigk, "
            "J. Comput. Chem. 32, 1456 (2011)"
        ),
        "doi": "10.1002/jcc.21759",
    },
)


@dataclass(frozen=True)
class StructureDetection:
    """
    Factual structure/composition evidence derived from a pymatgen Structure.
    """

    id: str
    type: str
    observed: bool
    element: str
    observed_evidence: Mapping[str, Any] = field(default_factory=dict)
    soc_trigger_classes: tuple[str, ...] = field(default_factory=tuple)
    spin_trigger_classes: tuple[str, ...] = field(default_factory=tuple)
    source: str = "pymatgen.Structure.composition.elements"

    def __post_init__(self) -> None:
        object.__setattr__(self, "observed_evidence", _json_safe_dict(self.observed_evidence))
        object.__setattr__(
            self,
            "soc_trigger_classes",
            tuple(str(item) for item in self.soc_trigger_classes),
        )
        object.__setattr__(
            self,
            "spin_trigger_classes",
            tuple(str(item) for item in self.spin_trigger_classes),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "observed": self.observed,
            "element": self.element,
            "soc_trigger_classes": list(self.soc_trigger_classes),
            "spin_trigger_classes": list(self.spin_trigger_classes),
            "observed_evidence": _json_safe_value(self.observed_evidence),
            "source": self.source,
        }


@dataclass(frozen=True)
class MethodConsideration:
    """
    BMD Compute policy applied to factual structure evidence.
    """

    id: str
    method: str
    modifier: str
    display_name: str
    status: str
    trigger_detection_ids: tuple[str, ...]
    trigger_elements: tuple[str, ...]
    trigger_classes: tuple[str, ...]
    observed_evidence: Mapping[str, Any]
    reason: str
    applicable_stage_types: tuple[str, ...]
    bmd_compute_support: Mapping[str, Any]
    selection_state: str
    policy_source: Mapping[str, Any]
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "display_name", str(self.display_name))
        object.__setattr__(
            self,
            "trigger_detection_ids",
            tuple(str(item) for item in self.trigger_detection_ids),
        )
        object.__setattr__(
            self,
            "trigger_elements",
            tuple(str(item) for item in self.trigger_elements),
        )
        object.__setattr__(
            self,
            "trigger_classes",
            tuple(str(item) for item in self.trigger_classes),
        )
        object.__setattr__(self, "observed_evidence", _json_safe_dict(self.observed_evidence))
        object.__setattr__(self, "applicable_stage_types", tuple(self.applicable_stage_types))
        object.__setattr__(self, "bmd_compute_support", _json_safe_dict(self.bmd_compute_support))
        object.__setattr__(self, "policy_source", _json_safe_dict(self.policy_source))
        object.__setattr__(self, "limitations", tuple(str(item) for item in self.limitations))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "method": self.method,
            "modifier": self.modifier,
            "display_name": self.display_name,
            "status": self.status,
            "trigger_detection_ids": list(self.trigger_detection_ids),
            "trigger_elements": list(self.trigger_elements),
            "trigger_classes": list(self.trigger_classes),
            "observed_evidence": _json_safe_value(self.observed_evidence),
            "reason": self.reason,
            "applicable_stage_types": list(self.applicable_stage_types),
            "bmd_compute_support": _json_safe_value(self.bmd_compute_support),
            "selection_state": self.selection_state,
            "policy_source": _json_safe_value(self.policy_source),
            "limitations": list(self.limitations),
        }


def detect_structure_features(structure) -> tuple[StructureDetection, ...]:
    """
    Return factual detections from an already parsed pymatgen Structure.
    """

    elements = _structure_element_symbols(structure)
    detections: list[StructureDetection] = []
    for element in elements:
        soc_trigger_classes = _soc_trigger_classes_for_element(element)
        spin_trigger_classes = _spin_trigger_classes_for_element(element)
        if not soc_trigger_classes and not spin_trigger_classes:
            continue
        observed_evidence: dict[str, Any] = {
            "element": element,
            "elements": list(elements),
        }
        if soc_trigger_classes:
            observed_evidence["soc_trigger_classes"] = list(soc_trigger_classes)
        if spin_trigger_classes:
            observed_evidence["spin_trigger_classes"] = list(spin_trigger_classes)
        detections.append(
            StructureDetection(
                id=_element_detection_id(element),
                type=_ELEMENT_PRESENT_DETECTION_TYPE,
                observed=True,
                element=element,
                soc_trigger_classes=soc_trigger_classes,
                spin_trigger_classes=spin_trigger_classes,
                observed_evidence=observed_evidence,
            )
        )
    return tuple(detections)


def method_considerations_for_structure(
    structure,
    *,
    workflow: WorkflowSpec | Mapping[str, Any] | None = None,
) -> tuple[MethodConsideration, ...]:
    detections = detect_structure_features(structure)
    dimensionality_observation = observe_structure_dimensionality(structure)
    return _method_considerations_from_evidence(
        detections,
        dimensionality_observation=dimensionality_observation,
        dft_u_evaluation=evaluate_dft_u(structure),
        workflow=workflow,
    )


def composition_method_consideration_payload(
    structure,
    *,
    workflow: WorkflowSpec | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Composition-level considerations only, for a structure search.

    A search's INCARs are shared by every candidate, so they may carry only
    treatments that depend on the composition alone: spin polarisation from
    the element screen (SPIN_TRIGGER_CLASSES, raised as
    ``spin.composition_screen``), the heavy-element SOC screen and the DFT+U
    rule. Structure-dependent rules are never evaluated here: no bonded
    connectivity (so no DFT-D3, whatever cell is passed) and no always-on
    spin, which applies to a structure's own calculation (finalists).
    """

    detections = detect_structure_features(structure)
    considerations = _method_considerations_from_evidence(
        detections,
        dft_u_evaluation=evaluate_dft_u(structure),
        workflow=workflow,
        composition_only=True,
    )
    return {
        "policy_version": POLICY_VERSION,
        "scope": (
            "BMD Compute composition-level method considerations (structure "
            "search); structure-dependent rules are not evaluated"
        ),
        "detections": [detection.to_dict() for detection in detections],
        "structure_observations": {},
        "considerations": [
            consideration.to_dict()
            for consideration in considerations
        ],
    }


def method_considerations_from_detections(
    detections: tuple[StructureDetection, ...] | list[StructureDetection],
    *,
    workflow: WorkflowSpec | Mapping[str, Any] | None = None,
) -> tuple[MethodConsideration, ...]:
    return _method_considerations_from_evidence(detections, workflow=workflow)


def _method_considerations_from_evidence(
    detections: tuple[StructureDetection, ...] | list[StructureDetection],
    *,
    dimensionality_observation: StructureDimensionalityObservation | None = None,
    dft_u_evaluation: Mapping[str, Any] | None = None,
    workflow: WorkflowSpec | Mapping[str, Any] | None = None,
    composition_only: bool = False,
) -> tuple[MethodConsideration, ...]:
    considerations: list[MethodConsideration] = []
    workflow_spec = _coerce_workflow_spec(workflow)
    if composition_only:
        pass
    elif _is_two_dimensional_connectivity(dimensionality_observation):
        considerations.append(
            _dispersion_correction_consideration(dimensionality_observation, workflow_spec)
        )
    elif _is_zero_dimensional_connectivity(dimensionality_observation):
        considerations.append(
            _zero_dimensional_dispersion_consideration(
                dimensionality_observation,
                workflow_spec,
            )
        )

    spin_detections = tuple(
        detection
        for detection in detections
        if detection.observed
        and detection.type == _ELEMENT_PRESENT_DETECTION_TYPE
        and _spin_trigger_classes_for_element(detection.element)
    )
    if not composition_only:
        considerations.append(_spin_always_on_consideration(spin_detections, workflow_spec))
    elif spin_detections:
        considerations.append(_spin_polarisation_consideration(spin_detections, workflow_spec))

    soc_detections = tuple(
        detection
        for detection in detections
        if detection.observed
        and detection.type == _ELEMENT_PRESENT_DETECTION_TYPE
        and _soc_trigger_classes_for_element(detection.element)
    )
    if soc_detections:
        considerations.append(_heavy_element_soc_consideration(soc_detections, workflow_spec))

    if (
        dft_u_evaluation is not None
        and dft_u_evaluation.get("mp_rule_triggered")
        and (
            composition_only
            or POLICY_VERSION < DFT_U_ONLY_ON_PLANS_WITH_A_PBE_RELAX_OR_STATIC_FROM_VERSION
            or _plan_has_a_pbe_relax_or_static(workflow_spec)
        )
    ):
        considerations.append(_dft_u_consideration(dft_u_evaluation, workflow_spec))
    return tuple(considerations)


def _plan_has_a_pbe_relax_or_static(workflow_spec: WorkflowSpec | None) -> bool:
    # Policy v9. With no plan (observation only) the consideration is raised,
    # as before v9: nothing yet says which functional the stages will use.
    if workflow_spec is None:
        return True
    return any(
        stage.theory is Theory.PBE and stage.stage_type in {StageType.RELAX, StageType.STATIC}
        for stage in workflow_spec.stages
    )


def method_consideration_payload(
    structure,
    *,
    workflow: WorkflowSpec | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    detections = detect_structure_features(structure)
    dimensionality_observation = observe_structure_dimensionality(structure)
    considerations = _method_considerations_from_evidence(
        detections,
        dimensionality_observation=dimensionality_observation,
        dft_u_evaluation=evaluate_dft_u(structure),
        workflow=workflow,
    )
    return {
        "policy_version": POLICY_VERSION,
        "scope": "BMD Compute structure-aware method considerations; observation only",
        "detections": [detection.to_dict() for detection in detections],
        "structure_observations": {
            "dimensionality": dimensionality_observation.to_dict(),
        },
        "considerations": [
            consideration.to_dict()
            for consideration in considerations
        ],
    }


def _dft_u_consideration(
    evaluation: Mapping[str, Any],
    workflow: WorkflowSpec | None,
) -> MethodConsideration:
    support = _modifier_support_payload(workflow, Modifier.DFT_U)
    elements = tuple(evaluation.get("triggering_elements") or ())
    anion = evaluation.get("deciding_anion")
    suppressed = evaluation.get("decision") == DFT_U_DECISION_SUPPRESS
    return MethodConsideration(
        id=DFT_U_CONSIDERATION_ID,
        method="dft_u",
        modifier=Modifier.DFT_U.value,
        display_name=modifier_display_name(Modifier.DFT_U),
        status=DFT_U_SUPPRESSED_STATUS if suppressed else DFT_U_RECOMMENDED_STATUS,
        trigger_detection_ids=tuple(_element_detection_id(element) for element in elements),
        trigger_elements=elements,
        trigger_classes=(f"mp_ggau_{str(anion).lower()}",) if anion else (),
        observed_evidence={
            "trigger_elements": list(elements),
            "deciding_anion": anion,
            "dft_u_evaluation": dict(evaluation),
        },
        reason=_DFT_U_REASON,
        applicable_stage_types=tuple(
            sorted(
                {
                    capability["stage_type"]
                    for capability in support["supported_stage_capabilities"]
                }
            )
        ),
        bmd_compute_support=support,
        selection_state=support["workflow"]["selection_state"],
        policy_source={
            **_POLICY_SOURCE,
            "rule_id": DFT_U_CONSIDERATION_ID,
            "dft_u_policy_id": evaluation.get("policy_id"),
            "dft_u_policy_version": evaluation.get("policy_version"),
        },
        limitations=_DFT_U_LIMITATIONS,
    )


def _heavy_element_soc_consideration(
    detections: tuple[StructureDetection, ...],
    workflow: WorkflowSpec | None,
) -> MethodConsideration:
    support = _modifier_support_payload(workflow, Modifier.SOC)
    trigger_detection_ids = tuple(detection.id for detection in detections)
    trigger_elements = tuple(detection.element for detection in detections)
    trigger_classes = _ordered_soc_trigger_classes(detections)
    return MethodConsideration(
        id=SOC_HEAVY_ELEMENTS_CONSIDERATION_ID,
        method="soc",
        modifier=Modifier.SOC.value,
        display_name=modifier_display_name(Modifier.SOC),
        status=SOC_RECOMMENDED_STATUS,
        trigger_detection_ids=trigger_detection_ids,
        trigger_elements=trigger_elements,
        trigger_classes=trigger_classes,
        observed_evidence={
            "trigger_detection_ids": list(trigger_detection_ids),
            "trigger_elements": list(trigger_elements),
            "trigger_classes": list(trigger_classes),
            "detections": [
                _detection_evidence_for_consideration(
                    detection,
                    _soc_trigger_classes_for_element(detection.element),
                )
                for detection in detections
            ],
        },
        reason=_HEAVY_ELEMENT_SOC_REASON,
        applicable_stage_types=tuple(
            sorted(
                {
                    capability["stage_type"]
                    for capability in support["supported_stage_capabilities"]
                }
            )
        ),
        bmd_compute_support=support,
        selection_state=support["workflow"]["selection_state"],
        policy_source={
            **_POLICY_SOURCE,
            "rule_id": SOC_HEAVY_ELEMENTS_CONSIDERATION_ID,
        },
        limitations=_HEAVY_ELEMENT_SOC_LIMITATIONS,
    )


def _spin_always_on_consideration(
    spin_screen_detections: tuple[StructureDetection, ...],
    workflow: WorkflowSpec | None,
) -> MethodConsideration:
    """Spin polarisation for every structure (policy v8).

    The former element screen is recorded as evidence: it no longer decides
    whether spin is applied, but it still decides the starting moments of
    automatic SOC stages, which structures phonon workflows refuse, and
    structure-search admission.
    """

    support = _modifier_support_payload(workflow, Modifier.SPIN_POLARIZED)
    screen_detection_ids = tuple(detection.id for detection in spin_screen_detections)
    screen_elements = tuple(detection.element for detection in spin_screen_detections)
    screen_classes = _ordered_spin_trigger_classes(spin_screen_detections)
    return MethodConsideration(
        id=SPIN_ALWAYS_ON_CONSIDERATION_ID,
        method="spin_polarisation",
        modifier=Modifier.SPIN_POLARIZED.value,
        display_name="Spin Polarisation",
        status=SPIN_RECOMMENDED_STATUS,
        trigger_detection_ids=(),
        trigger_elements=(),
        trigger_classes=(_SPIN_ALWAYS_ON_TRIGGER,),
        observed_evidence={
            "rule": "always_on",
            "spin_screen_detection_ids": list(screen_detection_ids),
            "spin_screen_elements": list(screen_elements),
            "spin_screen_classes": list(screen_classes),
        },
        reason=_SPIN_ALWAYS_ON_REASON,
        applicable_stage_types=tuple(
            sorted(
                {
                    capability["stage_type"]
                    for capability in support["supported_stage_capabilities"]
                }
            )
        ),
        bmd_compute_support=support,
        selection_state=support["workflow"]["selection_state"],
        policy_source={
            **_POLICY_SOURCE,
            "rule_id": SPIN_ALWAYS_ON_CONSIDERATION_ID,
            "references": [dict(reference) for reference in _SPIN_ALWAYS_ON_REFERENCES],
        },
        limitations=_SPIN_ALWAYS_ON_LIMITATIONS,
    )


def _spin_polarisation_consideration(
    detections: tuple[StructureDetection, ...],
    workflow: WorkflowSpec | None,
) -> MethodConsideration:
    """The element-screen spin consideration (composition-level only from v8)."""

    support = _modifier_support_payload(workflow, Modifier.SPIN_POLARIZED)
    trigger_detection_ids = tuple(detection.id for detection in detections)
    trigger_elements = tuple(detection.element for detection in detections)
    trigger_classes = _ordered_spin_trigger_classes(detections)
    return MethodConsideration(
        id=SPIN_COMPOSITION_CONSIDERATION_ID,
        method="spin_polarisation",
        modifier=Modifier.SPIN_POLARIZED.value,
        display_name="Spin Polarisation",
        status=SPIN_RECOMMENDED_STATUS,
        trigger_detection_ids=trigger_detection_ids,
        trigger_elements=trigger_elements,
        trigger_classes=trigger_classes,
        observed_evidence={
            "trigger_detection_ids": list(trigger_detection_ids),
            "trigger_elements": list(trigger_elements),
            "trigger_classes": list(trigger_classes),
            "detections": [
                _detection_evidence_for_consideration(
                    detection,
                    _spin_trigger_classes_for_element(detection.element),
                )
                for detection in detections
            ],
        },
        reason=_SPIN_POLARISATION_REASON,
        applicable_stage_types=tuple(
            sorted(
                {
                    capability["stage_type"]
                    for capability in support["supported_stage_capabilities"]
                }
            )
        ),
        bmd_compute_support=support,
        selection_state=support["workflow"]["selection_state"],
        policy_source={
            **_POLICY_SOURCE,
            "rule_id": SPIN_COMPOSITION_CONSIDERATION_ID,
        },
        limitations=_SPIN_POLARISATION_LIMITATIONS,
    )


def _dispersion_correction_consideration(
    dimensionality_observation: StructureDimensionalityObservation,
    workflow: WorkflowSpec | None,
) -> MethodConsideration:
    support = _modifier_support_payload(workflow, Modifier.DISPERSION)
    observation_payload = dimensionality_observation.to_dict()
    trigger_detection_id = _STRUCTURE_DIMENSIONALITY_OBSERVATION_ID
    return MethodConsideration(
        id=DISPERSION_TWO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID,
        method="dispersion",
        modifier=Modifier.DISPERSION.value,
        display_name="Dispersion Correction",
        status=DISPERSION_RECOMMENDED_STATUS,
        trigger_detection_ids=(trigger_detection_id,),
        trigger_elements=(),
        trigger_classes=(_TWO_DIMENSIONAL_CONNECTIVITY_TRIGGER,),
        observed_evidence={
            "trigger_detection_ids": [trigger_detection_id],
            "trigger_elements": [],
            "trigger_classes": [_TWO_DIMENSIONAL_CONNECTIVITY_TRIGGER],
            "triggers": [
                {
                    "id": trigger_detection_id,
                    "type": "structure_dimensionality",
                    "label": "Two-dimensional bonded connectivity",
                    "dimensionality": observation_payload["dimensionality"],
                    "method": observation_payload["method"],
                    "components": observation_payload["components"],
                }
            ],
        },
        reason=_DISPERSION_CORRECTION_REASON,
        applicable_stage_types=tuple(
            sorted(
                {
                    capability["stage_type"]
                    for capability in support["supported_stage_capabilities"]
                }
            )
        ),
        bmd_compute_support=support,
        selection_state=support["workflow"]["selection_state"],
        policy_source={
            **_POLICY_SOURCE,
            "rule_id": DISPERSION_TWO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID,
        },
        limitations=_DISPERSION_CORRECTION_LIMITATIONS,
    )


def _zero_dimensional_dispersion_consideration(
    dimensionality_observation: StructureDimensionalityObservation,
    workflow: WorkflowSpec | None,
) -> MethodConsideration:
    support = _modifier_support_payload(workflow, Modifier.DISPERSION)
    observation_payload = dimensionality_observation.to_dict()
    trigger_detection_id = _STRUCTURE_DIMENSIONALITY_OBSERVATION_ID
    return MethodConsideration(
        id=DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID,
        method="dispersion",
        modifier=Modifier.DISPERSION.value,
        display_name="Dispersion Correction",
        status=DISPERSION_RECOMMENDED_STATUS,
        trigger_detection_ids=(trigger_detection_id,),
        trigger_elements=(),
        trigger_classes=(_ZERO_DIMENSIONAL_CONNECTIVITY_TRIGGER,),
        observed_evidence={
            "trigger_detection_ids": [trigger_detection_id],
            "trigger_elements": [],
            "trigger_classes": [_ZERO_DIMENSIONAL_CONNECTIVITY_TRIGGER],
            "triggers": [
                {
                    "id": trigger_detection_id,
                    "type": "structure_dimensionality",
                    "label": "Zero-dimensional bonded connectivity (molecular solid)",
                    "dimensionality": observation_payload["dimensionality"],
                    "method": observation_payload["method"],
                    "components": observation_payload["components"],
                }
            ],
        },
        reason=_ZERO_DIMENSIONAL_DISPERSION_REASON,
        applicable_stage_types=tuple(
            sorted(
                {
                    capability["stage_type"]
                    for capability in support["supported_stage_capabilities"]
                }
            )
        ),
        bmd_compute_support=support,
        selection_state=support["workflow"]["selection_state"],
        policy_source={
            **_POLICY_SOURCE,
            "rule_id": DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID,
            "references": [dict(item) for item in _ZERO_DIMENSIONAL_DISPERSION_REFERENCES],
        },
        limitations=_ZERO_DIMENSIONAL_DISPERSION_LIMITATIONS,
    )


def _modifier_support_payload(
    workflow: WorkflowSpec | None,
    modifier: Modifier,
) -> dict[str, Any]:
    capabilities = _supported_modifier_stage_capabilities(modifier)
    workflow_support = _workflow_modifier_support(workflow, modifier)
    return {
        "modifier": modifier.value,
        "modifier_label": modifier_display_name(modifier),
        "global_supported": bool(capabilities),
        "supported_stage_capabilities": capabilities,
        "workflow": workflow_support,
    }


def _supported_modifier_stage_capabilities(modifier: Modifier) -> list[dict[str, Any]]:
    capabilities: list[dict[str, Any]] = []
    for stage_type in sorted(StageType, key=lambda item: item.value):
        for theory in sorted(Theory, key=lambda item: item.value):
            stage = StageSpec(stage_type, theory, {modifier})
            if _stage_is_supported(stage):
                capabilities.append(
                    {
                        "stage_type": stage_type.value,
                        "stage_label": stage_display_name(stage_type),
                        "theory": theory.value,
                        "theory_label": theory_display_name(theory),
                    }
                )
    return capabilities


def _workflow_modifier_support(
    workflow: WorkflowSpec | None,
    modifier: Modifier,
) -> dict[str, Any]:
    if workflow is None:
        return {
            "provided": False,
            "support_status": WORKFLOW_NOT_PROVIDED,
            "selection_state": WORKFLOW_NOT_PROVIDED,
            "selected_stage_indices": [],
            "supported_stage_indices": [],
            "unsupported_selected_stage_indices": [],
        }

    try:
        normalized = validate_workflow_spec(workflow)
    except CalculationValidationError as exc:
        return {
            "provided": True,
            "support_status": INVALID_WORKFLOW,
            "selection_state": INVALID_WORKFLOW,
            "selected_stage_indices": _selected_stage_indices(workflow, modifier),
            "supported_stage_indices": [],
            "unsupported_selected_stage_indices": [],
            "message": exc.message,
            "suggestion": exc.suggestion,
        }

    selected_supported: list[int] = []
    selected_unsupported: list[int] = []
    supported_candidates: list[int] = []
    for index, stage in enumerate(normalized.stages, start=1):
        has_modifier = modifier in stage.modifiers
        if has_modifier:
            if _stage_is_supported(stage):
                selected_supported.append(index)
                supported_candidates.append(index)
            else:
                selected_unsupported.append(index)
        elif _stage_is_supported(_stage_with_modifier(stage, modifier)):
            supported_candidates.append(index)

    supported_candidates = sorted(set(supported_candidates))
    if selected_supported:
        selection_state = ALREADY_SELECTED
    elif supported_candidates:
        selection_state = NOT_SELECTED
    else:
        selection_state = UNSUPPORTED_FOR_WORKFLOW

    return {
        "provided": True,
        "support_status": selection_state,
        "selection_state": selection_state,
        "selected_stage_indices": selected_supported,
        "supported_stage_indices": supported_candidates,
        "unsupported_selected_stage_indices": selected_unsupported,
    }


def _stage_with_modifier(stage: StageSpec, modifier: Modifier) -> StageSpec:
    return StageSpec(
        stage_type=stage.stage_type,
        theory=stage.theory,
        modifiers=frozenset({*stage.modifiers, modifier}),
        label=stage.label,
        options=stage.options,
    )


def _selected_stage_indices(workflow: WorkflowSpec, modifier: Modifier) -> list[int]:
    return [
        index
        for index, stage in enumerate(workflow.stages, start=1)
        if modifier in stage.modifiers
    ]


def _stage_is_supported(stage: StageSpec) -> bool:
    """
    Whether BMD Compute can run this stage as a new calculation.

    Method considerations advise on new calculations, so a combination that is
    structurally valid but closed to new calculations (HSE06 + SOC; see
    backend.calculations.admission) is never offered as a supported option.
    """

    try:
        validate_stage_spec(stage)
    except CalculationValidationError:
        return False
    return stage_is_admissible_for_new_calculation(stage)


def _coerce_workflow_spec(
    workflow: WorkflowSpec | Mapping[str, Any] | None,
) -> WorkflowSpec | None:
    if workflow is None:
        return None
    if isinstance(workflow, WorkflowSpec):
        return workflow
    if isinstance(workflow, Mapping):
        return WorkflowSpec.from_dict(dict(workflow))
    raise TypeError(f"Unsupported workflow type: {type(workflow).__name__}")


def _structure_element_symbols(structure) -> tuple[str, ...]:
    composition = getattr(structure, "composition", None)
    elements = getattr(composition, "elements", None) or ()
    symbols = {
        str(getattr(element, "symbol", element))
        for element in elements
    }
    return tuple(sorted(symbols))


def _element_detection_id(element: str) -> str:
    return f"element.{element.lower()}.present"


def _soc_trigger_classes_for_element(element: str) -> tuple[str, ...]:
    return SOC_TRIGGER_ELEMENT_CLASSES.get(str(element), ())


def _spin_trigger_classes_for_element(element: str) -> tuple[str, ...]:
    return SPIN_TRIGGER_ELEMENT_CLASSES.get(str(element), ())


def _is_two_dimensional_connectivity(
    observation: StructureDimensionalityObservation | None,
) -> bool:
    return (
        observation is not None
        and observation.status == DIMENSIONALITY_OBSERVED
        and observation.dimensionality == 2
    )


def _is_zero_dimensional_connectivity(
    observation: StructureDimensionalityObservation | None,
) -> bool:
    return (
        observation is not None
        and observation.status == DIMENSIONALITY_OBSERVED
        and observation.dimensionality == 0
    )


def _detection_evidence_for_consideration(
    detection: StructureDetection,
    trigger_classes: tuple[str, ...],
) -> dict[str, Any]:
    payload = detection.to_dict()
    payload["trigger_classes"] = list(trigger_classes)
    return payload


def _ordered_soc_trigger_classes(
    detections: tuple[StructureDetection, ...],
) -> tuple[str, ...]:
    observed_classes = {
        class_name
        for detection in detections
        for class_name in _soc_trigger_classes_for_element(detection.element)
    }
    return tuple(
        class_name
        for class_name in SOC_TRIGGER_CLASSES
        if class_name in observed_classes
    )


def _ordered_spin_trigger_classes(
    detections: tuple[StructureDetection, ...],
) -> tuple[str, ...]:
    observed_classes = {
        class_name
        for detection in detections
        for class_name in _spin_trigger_classes_for_element(detection.element)
    }
    return tuple(
        class_name
        for class_name in SPIN_TRIGGER_CLASSES
        if class_name in observed_classes
    )


def _json_safe_dict(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): _json_safe_value(value)
        for key, value in sorted(dict(mapping or {}).items(), key=lambda item: str(item[0]))
    }


def _json_safe_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return _json_safe_dict(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    raise TypeError(f"Value is not JSON-native: {type(value).__name__}")


__all__ = [
    "ALREADY_SELECTED",
    "DFT_U_CONSIDERATION_ID",
    "DFT_U_RECOMMENDED_STATUS",
    "DFT_U_SUPPRESSED_STATUS",
    "DISPERSION_RECOMMENDED_STATUS",
    "DISPERSION_TWO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID",
    "DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID",
    "INVALID_WORKFLOW",
    "MethodConsideration",
    "NOT_SELECTED",
    "POLICY_VERSION",
    "SOC_HEAVY_ELEMENTS_CONSIDERATION_ID",
    "SOC_RECOMMENDED_STATUS",
    "SOC_TRIGGER_CLASSES",
    "SOC_TRIGGER_ELEMENT_CLASSES",
    "SPIN_ALWAYS_ON_CONSIDERATION_ID",
    "SPIN_COMPOSITION_CONSIDERATION_ID",
    "SPIN_RECOMMENDED_STATUS",
    "SPIN_TRIGGER_CLASSES",
    "SPIN_TRIGGER_ELEMENT_CLASSES",
    "StructureDetection",
    "UNSUPPORTED_FOR_WORKFLOW",
    "WORKFLOW_NOT_PROVIDED",
    "composition_method_consideration_payload",
    "detect_structure_features",
    "method_consideration_payload",
    "method_considerations_for_structure",
    "method_considerations_from_detections",
]
