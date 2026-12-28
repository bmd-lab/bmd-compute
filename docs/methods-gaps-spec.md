# Publication Methods for every result: gap specification

Status: **specification, decided 26 Dec 2026** (section 10a). PR 1 (gap 5,
gap 2 with the standard-cell check, and the two stale statements) is merged
(#111). PR 2 (the section 8 references and gap 4, without gap 3) is merged
(#112). PR 3 (the USPEX references and the structure-search Methods,
sections 2.2-2.3) is implemented on its own branch. The phase-diagram
Methods (2.4) wait for the r²SCAN standard; gap 3 waits on question 3. Approved for specification by
Lee Burton ("Spec it"). Prepared by Claude, an AI agent, from `main` at
`1588592` (v1.10.0).

**Purpose.** Lee Burton has set the principle that "everything in bmd needs
to be built around the methods laid down in bmd-compute". The Methods output
is therefore the record the rest of BMD cites for how a result was made, not
a convenience for papers: it must be complete for every result bmd-compute
generates, and every statement in it must trace to recorded evidence.

**VASP only.** "bmd-compute is only set up to work with vasp currently"
(Lee Burton, 26 Dec 2026). Every citation rule in the registry, and every
design below, assumes VASP: settings are read from `vasprun.xml` and rules are
keyed to VASP tags. A second code would need its own evidence reader and
rules, and must not inherit these silently.

Requirement (Lee Burton): "bmd-compute upon completion is supposed to provide
a publication output for anything succesfully generated". The criteria are the
lab's: traceable, reproducible, keeping up with the literature. Every method
needs a reference (D-020/D-023), no unpublished lab data, and no claim of
priority over other groups.

This document covers five gaps in the publication Methods output
(`docs/methods.md`, package `publication_methods/`). For each gap it gives the
design, the files touched and the tests to add. Then come the runtime-digest
statement (section 7), the pending reference list (section 8), one decision
left to Lee (section 9) and numbered questions (section 10).

## 0. Summary

| # | Gap | Where now | Change |
| --- | --- | --- | --- |
| 1 | Methods exist only for single-calculation results | `context.with_methods`, called from `main.py` `resume_existing_calculation` and `submit_workflow` | One Methods builder per result kind: calculation (as now), structure search, phase diagram |
| 2 | The electronic band path always says "Setyawan and Curtarolo" | `render.py:359` | Name the convention only when recorded versions are in a verified range; otherwise use neutral wording and a "Check before use" note |
| 3 | DFT+U values have no source | `render.py:_treatments` | Name the value set (MP GGA+U, as in pinned pymatgen-core `MPRelaxSet.yaml`) and cite its source (pending verification) |
| 4 | Implicit defaults are not listed | `docs/methodology.md` | Add a short table of the defaults that are scientific choices, each with a citation and version pin, plus a check that runs when a pin is raised |
| 5 | Stale runtime-manifest numbers | `docs/methods.md:43` | 80 files / `09f75d91…` → 86 files / `594603c9…` |

## 1. Rules carried over unchanged

Every new builder follows the rules the calculation builder already
follows (`render.py` docstring, `docs/methods.md`):

- **Evidence only.** Text comes from recorded evidence. A value that was not
  recorded is left out and listed under **Check before use**. It is never
  filled with an assumed value.
- **Recorded versions, not installed ones.** Citations follow the version
  recorded for the run. If a version was recorded at the moment the web
  service did the analysis (for example the hull), it counts as recorded
  evidence. The version installed when the page is viewed never counts.
- **Requested and achieved stay apart.** A frozen plan is what was requested
  and verified as staged. Executed evidence is what ran. If they differ, the
  difference becomes a note.
- **Pending references are never rendered.** They show as "Reference pending
  verification" and are left out of the BibTeX
  (`registry.REFERENCE_STATUSES`, `render.reference_entry`).
- **Never raises.** If anything fails, the page shows as it did before,
  without the card (`with_methods` contract).
- **Outside `backend/`.** See section 7.

## 2. Gap 1: Methods for every successfully generated result

### 2.1 Current state (checked on `main`)

- `publication_methods.context.with_methods` adds `methods` only to a
  single-calculation `results_summary`. It resolves the run with
  `backend.results.resolve_results_location`, runs `evidence.py` on POWER as
  one read-only command and renders with `render.build_methods`.
- **Structure searches** (`/structure-searches/<id>`,
  `main._structure_search_page`) get no Methods. The context comes from
  `compute_api.structure_search_browser.view` and
  `structure_search_browser_finalists.view`.
- **Phase diagrams** (`/phase-diagram/<group>`) get only the "Methods:"
  summary line in `templates/index.html` (`data-phase-diagram-methods`). It is
  built from `phase_diagram.service.methods_text()`, which holds fixed
  constants (`LEVEL_OF_THEORY`, `LAB_DECISION`, `GAS_LABEL`), not run
  evidence, and has no references or BibTeX.

**Do finalist statics already get Methods through the single-calculation
path?** Partly, and only by hand:

- Each finalist static is an ordinary calculation attempt
  (`execute_attempt`, Desired Output `phase_diagram_static`) with a `job_id`.
  So `/resume` with that job ID and "load results" goes through
  `with_methods` and should produce the calculation Methods for that one
  static. This was not exercised on a live run for this spec.
- The finalist table (`templates/index.html`, `data-finalist`) shows the job
  ID as text with no link. Nothing on the search page shows or combines
  those Methods.
- Even when reached, that text describes one static. It does not say the
  static was a search finalist, why dispersion was removed, or how the
  finalists were chosen.

So the answer is: reachable by hand per finalist, not linked, and not a
Methods section for the search.

The same holds for phase-diagram member statics: each has a `job_id` and an
`output_dir` in the group record.

### 2.2 Common design

The Methods schema gains a version and a subject. Today `methods` carries
`schema = bmd_compute.methods` at v1. Under v2 it adds
`subject: "calculation" | "structure_search" | "phase_diagram"`. Everything
else stays as it is: `paragraphs`, `references`, `notes`, `text`, `bibtex`
and `status` (`complete`, `review` or `unavailable`). The existing card
(`data-methods-section`) moves into a Jinja partial
(`templates/_methods_card.html`) included by all three pages, so Copy and
BibTeX behave the same everywhere.

The citation numbering (`render.Citations`) and the reference and BibTeX
helpers are shared. One section has one numbering across all its parts. For
example, the search section cites VASP and PAW once, whether they come up for
the ladder or for the finalist statics.

The new modules, all under `publication_methods/`:

| Module | Role |
| --- | --- |
| `render.py` | Unchanged entry point `build_methods` (calculation). Its electronic-structure sentences are factored into reusable functions, so the other builders describe a static with the same words. |
| `search_render.py` | `build_search_methods(plan_record, search_evidence, finalist_evidence, finalists_record, versions)` |
| `phase_diagram_render.py` | `build_phase_diagram_methods(group_record, hull_payload, member_evidence, versions)` |
| `search_evidence.py` | Standard-library collector for a search run directory (same pattern as `evidence.py`: self-contained, read-only, prints between markers) |
| `context.py` | Adds `with_search_methods(view_context, attempt_id)` and `with_phase_diagram_methods(group_context, record)`. Both use one remote command, an in-memory cache and the never-raise contract. Member statics reuse `evidence.collect_methods_evidence` over several run directories in that one command (a list of contexts in, a list of evidence out). |

**When a section is shown.** It appears only for a successful outcome:

- **Search:** once the search is `SEARCH_COMPLETED` and its results are
  fetched. The finalist paragraph is added once at least one finalist static
  has succeeded. Until every finalist has finished, the status is `review`
  with a note.
- **Phase diagram:** once the hull is built (`hull_for_group` returns entries
  on the hull).

Failed or cancelled searches and groups get no section.

### 2.3 Structure-search Methods

**Evidence.** Every item is already recorded unless the table says "new
record".

| Evidence | Source | Where it is read |
| --- | --- | --- |
| Frozen search plan and its digest (`sha256:`…) | the search attempt's `StructureSearchPlan` (`search_plan.json`, schema `bmd_compute.structure_search_plan` v1), verified against the staged directory by `verify_prepared_directory` | local API state |
| Composition, cell-size range (`minAt`/`maxAt`), population, initial population, generations, stop criterion, random seed if set, external pressure | plan `request`/`search`, and the `INPUT.txt` text it renders (`input_writer.render_input_file`) | local; `INPUT.txt` also read on POWER and compared |
| USPEX version 25.0 and program identity (payload SHA-256) | plan `runtime` (`structure_search.runtime.USPEX_VERSION`, checked against the image at staging) | local |
| Variation operators | **not written** to `INPUT.txt` (BMD writes only the keywords listed in `input_writer`), so USPEX 25.0's own defaults apply. The text says exactly that and gives no numbers | local (absence in the rendered `INPUT.txt`) |
| Screening ladder: five steps, their roles, ENCUT, ISIF, IBRION, smearing, EDIFF/EDIFFG, `KresolStart` per step, BMD treatments (spin, +U, SOC), step-5 ranking = BMD Static standard (`ISMEAR = -5`, `KresolStart` 0.020) | plan `screening_and_ranking`, `incar_files`, `kpoints`, `screening_and_ranking.bmd_treatments` | local; executed per-step INCARs (archived with each candidate's evidence) read on POWER for comparison |
| Per-candidate DFT-D3(BJ) on the last relaxation of 0D/2D candidates | archived candidate evidence (`launch.dispersion_decision` of INCAR policy 5 searches; the check, `bridge/dispersion_check.py`, was removed with policy 6) | POWER, read-only (`search_evidence.py`) |
| PAW datasets | plan `potcar` (TITEL, dataset SHA-256; never POTCAR contents) | local |
| VASP version that ran the ladder | a candidate's `vasprun.xml` header (as `evidence.py` reads it) | POWER |
| Candidate validity criteria | plan `candidate_validity` | local |
| Finalist selection: 5 meV/atom margin, StructureMatcher method and tolerances | `finalists.json` `selection` (`finalists.select_finalists_from_search`) | local |
| pymatgen-core version that ran finalist selection | **new record**: `compute_api/structure_search_browser_finalists.select` writes `analysis_versions` (`pymatgen`, `pymatgen-core`) into `finalists.json` when it selects | local |
| Finalist statics: executed settings | each member's run directory, read with the existing `evidence.collect_methods_evidence` | POWER |
| Finalist energies and ranking, D3 absence, SOC moment check | `finalists.json` members `outputs` | local |

**Text outline.** These are the paragraphs, each built only from the evidence
above.

1. *Search.* "Crystal structures of ⟨composition⟩ were searched with the
   evolutionary algorithm USPEX 25.0 [USPEX refs], with ⟨min⟩–⟨max⟩ atoms per
   cell, a population of ⟨n⟩ (initial ⟨n0⟩), ⟨g⟩ generations and a stopping
   criterion of ⟨s⟩ generations without improvement, at ⟨p⟩ GPa. Variation
   operators were USPEX 25.0's defaults."
   - Wording such as "evolutionary algorithm" is fixed in a template and
     must match the verified references. What `stopCrit` means is worded
     from the USPEX 25.0 manual, not assumed.
   - Each number appears only if the plan records it.
2. *Screening and ranking.* One sentence per ladder step, or a compact table
   rendered as prose. Steps 1–4 are relaxations with their ISIF, cutoffs,
   smearing and k-point resolution. Step 5 is the ranking single point, the
   BMD Static standard (PBE, tetrahedron method [Blöchl], Γ-centred
   `KresolStart` 0.020 Å⁻¹). The functional, PAW, VASP version and
   treatments are reused from `render.py`.
   - One clause covers D3(BJ) on the last relaxation of 0D/2D candidates
     [Grimme 2010, 2011], and only if a candidate's evidence shows it was
     applied.
   - One sentence: the search ranking energies rank candidates only.
3. *Finalists.* "Every structurally distinct candidate within ⟨5⟩ meV/atom
   of the lowest (pymatgen StructureMatcher [pymatgen], ⟨tolerances⟩) was
   recalculated as a static at the search geometry, ⟨settings from evidence,
   via render.py⟩, without a dispersion correction. The reported structure
   is the finalist with the lowest final static energy per atom."
   - Follow it with one sentence that no search can guarantee the global
     minimum. That is a limitation statement, not a claim.

**Notes (Check before use), always present while true:**

- The search methodology (ladder, defaults, resources) is **provisional and
  not validated** (`docs/structure_search.md`, Status). This note stays until
  Lee records validation.
- If a finalist did not finish, or failed a check, the note says which one.
- If any executed per-step INCAR differs from the frozen plan's
  `incar_files`, the note says so.
- The USPEX references stay pending until verified (section 8).

### 2.4 Phase-diagram Methods

**Evidence:**

| Evidence | Source | Where |
| --- | --- | --- |
| Source compound: BMD job ID, Desired Output, whether D3 was on in its relaxation | group member `source` (`kind: bmd_run`) | local group record |
| Competing phases: MP IDs, merged duplicate IDs, selection rank, MP `energy_above_hull` used for selection, `theoretical=False`, the 30-phase cut and the safeguard rows | member `source` (`kind: materials_project`) | local |
| Materials Project database version | member `source.database_version` (`mp_source._mp_api_fetch`) | local |
| mp-api client version | **new record**: `phase_diagram.service.create_group` stores `analysis_versions.mp-api` | local |
| Member statics: executed settings | each member's `output_dir`, read with `evidence.collect_methods_evidence` in one remote command | POWER |
| Compatibility check: what was required and which phases were excluded, with reasons | `compatibility.select_hull_runs` result, kept in the hull payload (`excluded`, `not_finished`) | local |
| Hull construction: pymatgen `PhaseDiagram` on raw energies, no correction scheme | `phase_diagram.hull.build_hull` | local (code path), plus the version below |
| pymatgen / pymatgen-core version that built the hull and ran StructureMatcher | **new record**: `service.hull_for_group` and `create_group` write `analysis_versions` into the group record when they run. A later view uses the stored versions. If the stored versions differ from the installed ones when the hull is rebuilt, the rebuilt hull records its own versions and a note says so | local |
| Gas-element label | `service.GAS_LABEL` when `has_gas_element` | local |

**Text outline:**

1. *Phases.* "The 0 K phase stability of ⟨compound⟩ (BMD job ⟨id⟩) was
   assessed against the experimentally reported phases of the ⟨A–B–C⟩
   system in the Materials Project database [MP] (version ⟨v⟩, accessed
   with mp-api ⟨v⟩): the ⟨n⟩ phases with the lowest reported energy above
   the hull ⟨and safeguard⟩, duplicates merged with pymatgen StructureMatcher
   [pymatgen]."
2. *Statics.* "Every phase was recalculated as a spin-polarised single point
   at its ⟨BMD-relaxed / MP-relaxed⟩ geometry without a dispersion
   correction". The settings come from member evidence, through the shared
   `render.py` sentences. If the members differ beyond what the
   compatibility check allows, a note says so.
3. *Hull.* "Phases passing the compatibility check (⟨list of what is
   checked⟩) were combined into a convex hull with pymatgen's
   `PhaseDiagram` [pymatgen; phase-diagram method ref] using the raw DFT
   energies, without an energy correction scheme." Excluded phases are
   given with their reasons.
4. The gas-element label, when it applies, and the limitation sentence
   already on the page (0 K, only the phases calculated).

The lab's rationale sentence ("Rationale (Lee Burton): …") is a lab
decision, not a published method. Question 4 asks whether it belongs in the
Methods text.

### 2.5 Files touched (gap 1)

- `publication_methods/search_render.py` and
  `publication_methods/phase_diagram_render.py` (new)
- `publication_methods/search_evidence.py` (new)
- `publication_methods/render.py`, `publication_methods/context.py`
- `publication_methods/citations.json` and `citations.lock.json`: new
  **pending** entries only, at first (section 8)
- `phase_diagram/service.py`: the `analysis_versions` record and a call into
  `with_phase_diagram_methods`
- `compute_api/structure_search_browser_finalists.py`: the
  `analysis_versions` record at selection
- `main.py`: `_structure_search_page` and the phase-diagram handlers call
  the new context functions
- `templates/index.html` and `templates/_methods_card.html` (new partial):
  - a link from each finalist and member job ID to `/resume`;
  - the summary line `data-phase-diagram-methods` is kept until the card
    replaces it.
- `docs/methods.md`, `docs/phase_diagram.md`, `docs/structure_search.md`

### 2.6 Tests (gap 1)

- `tests/test_methods_search.py`: a frozen-plan fixture plus fake candidate
  and finalist evidence. Check:
  - the text has the USPEX version, population and generations exactly as
    in the plan;
  - variation operators are described as USPEX 25.0 defaults, with no
    numbers;
  - the provisional-methodology note is present;
  - pending USPEX references are marked and left out of the BibTeX;
  - an executed INCAR that differs from the plan gives a note;
  - an unfinished finalist gives status `review`;
  - the output is deterministic.
- `tests/test_methods_phase_diagram.py`: a group-record fixture. Check:
  - the database version and mp-api version are in the text;
  - phases excluded by the compatibility check are listed with reasons;
  - "no correction scheme" is stated;
  - the gas label appears only with a gas element;
  - a missing `analysis_versions` gives a note and no pymatgen version.
- Never-raise tests for `with_search_methods` and
  `with_phase_diagram_methods`, mirroring
  `test_with_methods_never_breaks_a_result`.
- Page tests: the search page and the phase-diagram page show the card with
  Copy and BibTeX, and the finalist and member job IDs link to `/resume`.
- `test_the_methods_package_stays_outside_the_runtime_package` is extended
  to the new modules. The digest stays unchanged (section 7).

## 3. Gap 2: the band-path citation must come from evidence

**Now.** `render.electronic_sentences` (line 359) always writes "along the
high-symmetry path of Setyawan and Curtarolo" with `setyawan2010_kpath`, for
PBE line-mode and HSE06 zero-weight paths alike. The claim is correct for
today's pinned stack, but it is not evidence-based:

- `HighSymmKpath.__init__` defaults to `path_type="setyawan_curtarolo"`. This
  was checked in `pymatgen/symmetry/bandstructure.py`, which ships in the
  **pymatgen-core** distribution (2026.7.16 pinned), **not** in the
  `pymatgen` meta-package (2026.5.4).
- `pymatgen.io.vasp.sets` calls `HighSymmKpath(self.structure,
  **kconfig.get("kpath_kwargs", {}))` for both `line_density` and
  `zero_weighted_line_density`.
- atomate2 0.1.5 passes no `kpath_kwargs`; its sets give only
  `line_density`. BMD `backend/` passes none either. Both were checked by
  search.
- The Setyawan–Curtarolo path is defined on that paper's standard primitive
  cell. pymatgen warns when the input cell differs ("The input structure
  does not match the expected standard primitive!"). BMD does not
  standardise the cell before a band structure.

**Design:**

1. The registry gains **version applicability** for method rules. The
   method `electronic_kpath` gets an `applies` list, verified like the
   phonopy software ranges:

   ```json
   "electronic_kpath": {
     "description": "...",
     "cite": ["setyawan2010_kpath"],
     "applies": [{
       "requires": {"pymatgen-core": {"min": "2026.7.16", "max": "2026.7.16"},
                    "atomate2": {"min": "0.1.5", "max": "0.1.5"}},
       "source": "pymatgen-core 2026.7.16 symmetry/bandstructure.py HighSymmKpath default path_type; atomate2 0.1.5 vasp/sets passes no kpath_kwargs"
     }]
   }
   ```

   `registry_problems` checks that every `requires` entry has a minimum
   version. Because `applies` is part of `methods`, it falls under the lock
   fingerprint. A widened range must therefore be verified and locked again,
   exactly like software guidance.
2. `render.electronic_sentences` reads the recorded `pymatgen-core` and
   `atomate2` versions (`_versions`: the runtime record, else the
   `runtime_parity` record).
   - **Both in a verified range:** keep today's sentence and citation.
   - **Otherwise:** write "along a high-symmetry path generated by pymatgen"
     with no convention and no citation. Add a note: "The band-path
     convention could not be confirmed from the recorded pymatgen-core /
     atomate2 versions; check which convention generated the path before
     citing one."
3. **KPOINTS labels as supporting evidence.** `evidence.py` additionally
   reads the band stage's `KPOINTS` (or `KPOINTS.gz`) and records the label
   set: line-mode labels for PBE, and labels on zero-weight points for
   HSE06. Labels never *establish* a convention, because the vocabularies
   overlap across conventions. They are used only to *contradict* one: a
   label outside the Setyawan–Curtarolo vocabulary (held as data beside the
   rule, from the paper's tables, verified with it) suppresses the citation
   and adds a note. With missing labels the version gate alone decides.
4. **Standard cell** (decided, question 2: a service-side check). When the
   convention is named, the web service compares the band stage's recorded
   starting cell (`initialpos` in its `vasprun.xml` header) with the
   Setyawan–Curtarolo standard primitive cell, using pymatgen-core's own
   construction and comparison (`KPathSetyawanCurtarolo`, `numpy.allclose`
   of the lattice matrices, `HighSymmKpath`'s default tolerances, which are
   what ran). A cell that differs gets a "Check before use" note. The check
   runs only when the service has the pymatgen-core and spglib versions
   recorded for the run; otherwise the note says it could not be checked.
   Nothing runs on POWER and the runtime digest is unchanged
   (`publication_methods/standard_cell.py`).

**Files:** `publication_methods/citations.json`, `citations.lock.json`,
`registry.py` (the `applies` and `label_vocabulary` schema and checks,
`method_applies`), `render.py` (`band_path_phrase`), `evidence.py` (labels
and starting cell of band stages), `standard_cell.py` (new).

**Tests:**

- The registry refuses an `applies` entry without a minimum version.
- In-range versions give today's text.
- An out-of-range or unrecorded `pymatgen-core` gives the neutral text and
  the note, with no `setyawan2010_kpath` in the references or BibTeX.
- A contradicting label suppresses the citation.
- Labels are read from gzipped `KPOINTS`.
- `test_pbe_band_structure_path_and_explicit_hse_band_kpoints` is updated:
  it currently passes with no recorded versions, so under the gate it must
  either supply versions or expect the neutral text.

## 4. Gap 3: the source of the DFT+U values

**Now.** The text gives U_eff per element and cites Dudarev et al. for the
LDAUTYPE = 2 formalism. It does not say where the U values come from.
`backend/calculations/dft_u_policy.py` reads them unchanged from the pinned
pymatgen `MPRelaxSet.yaml`. That file ships in pymatgen-core (SHA-256
`c9b0a519…3083` in the local environment), and the README says these are
"standard empirical MP values". The frozen submission record already holds
`parameter_source`, `mprelaxset_yaml_sha256` and the package versions
(`dft_u_policy.parameter_source_record`).

**Design:**

1. Add a new method rule `dft_u_values_mp` with `cite` = the MP GGA+U
   fitting references (pending, section 8), and an `applies` range on
   `pymatgen-core` like gap 2. The verification step records which papers
   the Materials Project documentation gives as the source of the values in
   that `MPRelaxSet.yaml`. That includes checking that every value in the
   table (Co, Cr, Fe, Mn, Mo, Ni, V, W, for O and F) traces to a cited
   source.
2. Text, only when the frozen record shows `parameter_source` = MPRelaxSet
   and the recorded pymatgen-core version is in range: "…the rotationally
   invariant DFT+U approach of Dudarev et al. [n], with the Materials
   Project GGA+U values (U_eff = 5.3 eV on Fe d, …) [m]".
   - The pymatgen-core version and the `MPRelaxSet.yaml` SHA-256 go into the
     notes, so the value set can be traced exactly.
   - Out of range or unrecorded: the values are stated, the source is not
     cited, and a note says so.
3. Evidence source: `submission_spec` (or the recorded spec) frozen
   `dft_u` options, which `build_methods` already receives. No new remote
   read is needed.

**An observation for Lee, not a change.**

- `MPRelaxSet`'s own docstring says its U values differ from others
  "due to the different PSPs used, which result in different fitted values".
  That is, the values were fitted with MPRelaxSet's POTCARs: Fe_pv, Mn_pv,
  Ni_pv, Cr_pv, Mo_pv, V_pv, W_pv and Co, on PBE.
- BMD uses the atomate2 `_BASE_VASP_SET` choices (`MPScanRelaxSet`, PBE_64),
  for example Fe, Ni, Mo_sv, V_sv and W_sv (`docs/methodology.md` §5).
- So the text should not imply the values were fitted for the datasets
  used. Question 3 asks how to word this. The methodology is not touched.

**Files:** `citations.json` and its lock, `render.py:_treatments`.

**Tests:**

- A +U fixture with an in-range version names the MP value set, cites it
  (as pending until verified) and puts the YAML SHA-256 in the notes.
- An unrecorded parameter source gives the values without a source citation,
  plus a note.
- LDAUTYPE ≠ 2 behaves as today.

## 5. Gap 4: the defaults that are scientific choices

The policy stays as it is, as agreed: "pymatgen/atomate2 defaults unless
otherwise stated" (README). `docs/methodology.md` gains a short section,
"Inherited defaults that are scientific choices". It holds one row per
default: what it is, its value, the code that sets it, the version pin and
the citation (verified or pending).

| Default | Value today | Set by (pinned) | Citation |
| --- | --- | --- | --- |
| Electronic band path | Setyawan–Curtarolo, on the cell as given (not standardised); line density 40 (BMD) | pymatgen-core 2026.7.16 `HighSymmKpath` default; atomate2 0.1.5 passes no `kpath_kwargs` | Setyawan & Curtarolo 2010 (verified) |
| Phonon q-path | Hinuma et al. (SeeK-path) | atomate2 `kpath_scheme="seekpath"` (BMD sets it); seekpath 2.1.0 | Hinuma et al. 2017 (verified) |
| DOS smearing | `ISMEAR = -5`; below 4 k-points BMD sets `ISMEAR = 0`, `SIGMA = 0.05` (`static_smearing/2`), replacing pymatgen's own tetrahedron fallback, which only warned | BMD rule over pymatgen-core input sets | Blöchl, Jepsen & Andersen 1994 (verified) |
| k-point density rules | static: spacing 0.020 Å⁻¹ (BMD); relaxation: reciprocal density 64; PBE DOS: 100 (adopted) | `static_kpoints/1`; atomate2 `_BASE_VASP_SET`; pymatgen `automatic_density_by_vol` | none needed for a density rule. Γ-centred meshes are stated, not cited |
| DFT+U values | MP GGA+U set (O/F rule) | pymatgen-core `MPRelaxSet.yaml` (SHA-256 recorded) | MP GGA+U fitting papers (pending, section 8) |
| Starting magnetic moments | MP defaults: ferromagnetic, 5 µB on Fe/Mn/Ni, 0.6 µB otherwise | pymatgen-core `MPRelaxSet` `MAGMOM` | none: a starting guess, not a method. Stated as such |
| POTCAR symbol choices | atomate2 `_BASE_VASP_SET` (MPScanRelaxSet), PBE_64 | atomate2 0.1.5 | PAW refs (verified) |

The table lists choices only. Output flags and mechanics stay in §9 of
`methodology.md`.

**Check when a pin is raised.** Most of this exists already. On every pin
change, `tests/test_bmd_standard.py::test_generated_inputs_match_the_golden_file`
fails on any change to the generated INCAR or KPOINTS, which includes
line-mode paths. `test_declared_upstream_versions_are_the_pinned_runtime`
fails when the declared versions drift. Three things are added:

1. `tests/test_declared_defaults.py`:
   - Each table row is held as data (`backend`-free, in
     `publication_methods/declared_defaults.json`).
   - The test asserts that every row's pinned version equals
     `constraints/scientific-runtime.txt`.
   - It asserts that every row citing a method rule with `applies` has the
     pinned version inside a verified range. So raising pymatgen-core or
     atomate2 fails until someone re-reads the source at the new version
     and widens the range (verify, then lock).
   - It asserts that the live values match: `HighSymmKpath` default
     `path_type`, the `MPRelaxSet.yaml` SHA-256, the `MAGMOM` defaults and
     the k-point densities, each read from the installed pinned stack in CI.
2. `tools/verify_citations.py check` reports any rule whose `applies` range
   does not cover the pin, so the failure is explained in one line.
3. A checklist line in `CONTRIBUTING.md` (raising a pin): run the test
   above, re-read the changed defaults at the new release, update the table
   and the ranges.

**Files:** `docs/methodology.md`, `publication_methods/declared_defaults.json`
(new), `tests/test_declared_defaults.py` (new), `tools/verify_citations.py`,
`CONTRIBUTING.md`.

## 6. Gap 5: stale numbers in `docs/methods.md`

`docs/methods.md` line 43 says "the runtime manifest (80 files,
`09f75d91…`)". It is now 86 files, `594603c9…`, as pinned by
`tests/test_methods.py::test_the_methods_package_stays_outside_the_runtime_package`
and `tests/test_machine_api_structure_search_monitoring.py`. Change: name
the test instead of a number that goes stale, for example "the runtime
manifest (pinned by `test_the_methods_package_stays_outside_the_runtime_package`;
86 files, `594603c9…` at v1.10.0)".

## 7. Runtime digest: unchanged

All the changes above are outside `backend/`:

- `publication_methods/`, `phase_diagram/`, `compute_api/`, `main.py`,
  `templates/`, `docs/`, `tools/`, `tests/`, `constraints/` (read only).

The runtime manifest therefore stays **86 files,
`594603c92ac69776e42df26b679f4435800ffd24c39a843d8e8ba0620ab10d77`**, and no
prepared attempt changes.

- The two new records (`analysis_versions` in phase-diagram groups and in
  finalist records) are written by service-side code in `phase_diagram/`
  and `compute_api/`.
- `backend/structure_search/finalists.py` (in the runtime package) is
  called, not edited.
- Nothing in `backend/` will import `publication_methods`. The existing
  test enforces this.

Two options *would* touch `backend/`. Neither is proposed:

- recording, at run time, whether a band-structure cell was the standard
  primitive (question 2, option c);
- recording the variation operators in the plan.

If Lee picks either, the digest changes and that PR must say so.

## 8. References needed: all **pending** until verified

The candidates below come from the agent's knowledge and were **not**
checked. Each is added as a `pending` entry (label and `doi_candidate`
only). It is verified per the registry policy (`tools/verify_citations.py
lookup/accept`, compared with the publisher's page) before it is ever
rendered. Software citation guidance (which papers a release asks for) is
read in the release itself.

| Proposed key | Use | Label | DOI candidate |
| --- | --- | --- | --- |
| `oganov2006_uspex` | USPEX method | Oganov & Glass, J. Chem. Phys. 124, 244704 (2006) | 10.1063/1.2210932 |
| `oganov2011_uspex` | USPEX method | Oganov, Lyakhov & Valle, Acc. Chem. Res. 44, 227 (2011) | 10.1021/ar1001318 |
| `lyakhov2013_uspex` | USPEX method | Lyakhov, Oganov, Stokes & Zhu, Comput. Phys. Commun. 184, 1172 (2013) | 10.1016/j.cpc.2012.12.009 |
| `horton2025_mp` | Materials Project database (decided 26 Dec 2026; verified) | Horton et al., Nat. Mater. 24, 1522 (2025) | 10.1038/s41563-025-02272-0 |
| `jain2013_mp` | Materials Project database (superseded; pending, unwired) | Jain et al., APL Mater. 1, 011002 (2013) | 10.1063/1.4812323 |
| `ong2015_mpapi` | Materials API (if MP's guidance asks for it) | Ong et al., Comput. Mater. Sci. 97, 209 (2015) | 10.1016/j.commatsci.2014.10.037 |
| `ong2008_phasediagram` | pymatgen phase-diagram construction (if pymatgen's guidance for `PhaseDiagram` names it) | Ong, Wang, Kang & Ceder, Chem. Mater. 20, 1798 (2008) | 10.1021/cm702327g |
| `wang2006_ggau` | MP GGA+U values (fitting) | Wang, Maxisch & Ceder, Phys. Rev. B 73, 195107 (2006) | 10.1103/PhysRevB.73.195107 |
| `jain2011_ggau` | MP GGA+U values (mixing, extended fit) | Jain et al., Phys. Rev. B 84, 045115 (2011) | 10.1103/PhysRevB.84.045115 |

Software guidance to add, read in the release:

- **USPEX 25.0:** the papers the USPEX 25.0 manual asks to be cited. The
  manual is on POWER at
  `/powerapps/share/rocky9/uspex-25/uspex_manual_english_v2025.pdf`; this
  spec did not read it. Which of the three USPEX papers it names decides the
  USPEX citation, not this table.
- **Materials Project:** MP's "how to cite" page for the database version
  in use. If the selection by MP `energy_above_hull` needs the
  correction-scheme paper of that database version, it is added per
  database version (question 5).
- **mp-api 0.46.x:** package metadata. **pymatgen** for `PhaseDiagram` and
  `StructureMatcher`: pymatgen's own citation guidance (already registered
  `ong2013_pymatgen` for 2026.5.4). Ranges are extended to pymatgen-core
  where the code lives (question 6).

Already verified and reused: VASP (7 papers), PAW, PBE, tetrahedron (Blöchl
1994), DFT-D3 and BJ damping, Dudarev, spin–orbit (Steiner 2016), Setyawan &
Curtarolo 2010, Hinuma et al. 2017, pymatgen (Ong 2013), atomate2 (Ganose
2025).

## 9. Decision left to Lee (out of scope): band-path conventions

Electronic band paths use Setyawan–Curtarolo (pymatgen's `HighSymmKpath`
default). Phonon q-paths use Hinuma et al. (SeeK-path, set by BMD through
atomate2's `kpath_scheme`). The options, stated neutrally:

- **Keep both as they are.** Each follows its upstream default, so no
  generated input changes. A paper with both an electronic and a phonon
  dispersion has two conventions and two citations, and labels for the same
  point may differ between the figures. The Setyawan–Curtarolo path assumes
  its own standard primitive cell, which BMD does not enforce.
- **Hinuma for both.** One convention and one citation. SeeK-path defines
  the standardised cell it expects and returns the transformation. This
  changes the electronic band path, which needs a methodology decision, a
  new golden file and a BMD standard version raise. pymatgen's Hinuma path
  is transformed to the input cell's basis, with a warning.
- **Setyawan–Curtarolo for both.** One convention. This changes the phonon
  path away from the upstream atomate2 phonon setting BMD chose, with the
  same version and golden-file consequences.

This spec implements none of these. Gap 2 only makes the text follow
whichever is recorded.

## 10. Questions for Lee

Each question has a recommendation, which is the agent's.

1. **Which Methods does a search section include?** Search-only, or search
   plus finalist statics in one section with one reference list?
   *Recommend:* one section with one numbering, finalist paragraph
   included. The reported structure comes from the finalist statics.
2. **Standard cell for Setyawan–Curtarolo paths.** (a) A fixed note on every
   band structure. (b) A service-side check of the stage's input cell
   against its standard primitive. (c) A run-time record, which touches
   `backend/` and changes the digest.
   *Recommend:* (a) now. Decide (b) or (c) together with the section 9
   decision.
3. **Wording for the MP U values with different POTCARs.** Should the text
   say the values are the MP GGA+U set, fitted by the Materials Project with
   its own PAW datasets and used here with the datasets listed? Or name the
   set only?
   *Recommend:* say it. It is true, short and traceable, and it keeps
   readers from assuming the values were fitted for these datasets.
4. **Lab rationale in the phase-diagram Methods.** Should "Rationale (Lee
   Burton): …" appear in the publication text?
   *Recommend:* no. Keep the method statement (what was done, at which
   level of theory). Keep the rationale and attribution on the page, but
   outside the Methods card.
5. **The MP `energy_above_hull` used for selection.** Cite MP's correction
   scheme of that database version? Or state only that phases were selected
   by MP's reported energy above hull, database version ⟨v⟩?
   *Recommend:* state the version and the selection basis. Cite the scheme
   only once it is verified per database version. The scheme's energies are
   never used in the hull.
6. **pymatgen vs pymatgen-core in citation guidance.** The k-path,
   `MPRelaxSet.yaml`, `PhaseDiagram` and `StructureMatcher` code ships in
   pymatgen-core 2026.7.16, while the registry's pymatgen guidance is keyed
   to the meta-package 2026.5.4. Should both versions be shown and gated?
   *Recommend:* yes. Show "pymatgen 2026.5.4 (pymatgen-core 2026.7.16)",
   gate method rules on pymatgen-core, and keep the pymatgen citation as
   registered.
7. **Phase-diagram card vs summary line.** Should the card replace the
   existing "Methods:" summary line?
   *Recommend:* yes, once the card renders. Keep the gas-element label
   visible above the hull either way.
8. **Variation operators.** Is "USPEX 25.0's defaults" an acceptable
   statement, given that BMD does not write them?
   *Recommend:* yes, it is exactly what was recorded. Writing them
   explicitly would be a methodology change and a `backend/` change.
9. **Order of work.** *Recommend:* five PRs, each small and separately
   testable:
   1. gap 5 and gap 2;
   2. gap 3 and the pending references;
   3. gap 4;
   4. phase-diagram Methods;
   5. search Methods.

   Then verify the references (on a networked machine, and on POWER for the
   USPEX manual).

## 10a. Decisions (Lee Burton, 26 Dec 2026)

Asked "Accept the Methods-spec recommendations, with the cell check for
Q2?", Lee answered: "Yes, with the check".

- Questions 1 and 4–9: as recommended above.
- Question 2, changed: a **service-side standard-cell check** (section 3,
  design point 4), not a fixed note.
- Band-path convention: Lee confirmed the pymatgen default
  (Setyawan–Curtarolo), with no switch to Hinuma et al. paths: "band paths
  is pymatgen default" (Lee Burton, 26 Dec 2026).
- Question 3 (wording for the MP U values, fitted with MP's POTCARs and used
  here with the atomate2/PBE_64 datasets): **open**. Lee is undecided, so it
  is not resolved in PR 1 and gap 3 waits on it.
- The two stale statements of section 11 are fixed in PR 1, docs only. The
  `input_writer` docstring is in `backend/`, so editing it would change the
  runtime digest; PR 1 corrects the statement in `docs/structure_search.md`
  instead and leaves the docstring for a later `backend/` change.
- VASP-only scope and the purpose of the Methods output: recorded at the top
  of this document.
- USPEX citations stay pending: reading the USPEX 25.0 manual on POWER is
  not yet approved.
- PR 2 scope (26 Dec 2026, via the supervising session): the section 8
  references and gap 4 together; gap 3 waits on question 3.
  - Crossref is used to verify by DOI. `ong2008_phasediagram` is verified:
    pymatgen-core 2026.7.16's own `PhaseDiagram` docstring names it, and it
    also names Ong et al. 2010 (Electrochem. Commun.), added as pending.
  - **Materials Project citation, a finding:** MP's documentation now gives
    Horton et al., Nat. Mater. (2025), DOI 10.1038/s41563-025-02272-0, as
    "the" Materials Project citation; Jain et al. 2013 appears there only on
    one app page. MP's "how to cite" page refused automated access. So
    `jain2013_mp` stays pending and unwired. **Decided** (Lee Burton,
    26 Dec 2026, "i'm also happy to update the MP reference to the Horton
    2025 paper"): the Materials Project citation is `horton2025_mp`,
    verified against Crossref and MP's own documentation (the Nature page
    was unavailable, HTTP 503). No rule cites the Materials Project yet;
    the phase-diagram and search Methods (gap 1) cite `horton2025_mp`
    wherever MP data are used. MP's documentation names no paper for the API, so
    `ong2015_mpapi` stays pending.
  - GGA+U fitting papers and the USPEX papers: pending, cited by no rule.
  - The section 5 POTCAR row is corrected: atomate2 0.1.5's own default
    functional is PBE_54; BMD sets PBE_64.
- USPEX citation requirement (read by the supervising session from the BMD
  library copy of the USPEX 25.0 manual, the same 2,573,049-byte file as on
  POWER, after Lee approved reading it, "sure", 26 Dec 2026): section 2.2
  "Necessary citations", printed page 14, requires the original papers in all
  publications ("you must cite the original papers"); its example cites refs
  2, 13 and 18 = `oganov2006_uspex`, `lyakhov2013_uspex`, `oganov2011_uspex`,
  now verified (Crossref) and cited by the `uspex` software guidance. The
  manual also points to each run's OUTPUT.txt for the main references.
- `stopCrit` wording: section 4.2 "Population", printed page 31 (fixed
  composition: stop when the best structure is unchanged for stopCrit
  generations or numGenerations runs out); section 4.13, printed page 49
  (variable composition: the most generations a structure can be a parent).
- PR 3 scope (26 Dec 2026): the USPEX references and the structure-search
  Methods (sections 2.2-2.3); the phase-diagram Methods wait for the r²SCAN
  standard. The ladder paragraph is built from the plan's INCARs, so it
  follows the switch of steps 4-5 to r²SCAN without code changes.
- Methfessel–Paxton smearing (steps 1-3 of the ladder, USPEX's recommended
  INCARs) now cites Methfessel & Paxton 1989 (Crossref and the APS page); the
  registry note that BMD never uses it was wrong for searches.

## 11. Noticed in passing (not part of this spec)

- `docs/methodology.md` §10 still says "No structure search can be started
  from bmd-compute yet". The website now submits searches.
- The `backend/structure_search/input_writer.py` docstring says BMD "never
  leaves a value to a USPEX default". This holds for the keywords it writes.
  Variation operators are not written and so take USPEX defaults. Wording
  only.
