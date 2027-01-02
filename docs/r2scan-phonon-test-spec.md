# r2SCAN phonon test: spec

Status: **signed** by Lee Burton, 2 Jan 2027 ("Signed, accept all": Q1–Q4 as recommended). Prepared by Claude, an AI agent (supervisor), 2 Jan 2027, at Lee's request ("yes draft the r2scan phonon test spec please").

This spec carries out the test that `r2scan-standard-spec.md` section 3 recommended under option (a). That section kept the phonon workflow on the base functional (PBE, then PBEsol under section 13.1) and said to "run one r2SCAN phonon test (Si, and a metal such as Au) in the validation campaign and decide afterwards". The test was never scheduled. This spec schedules it, fixes its pass criteria before any run, and lists the code it needs.

## 1. Why

- **Consistency.** Every other BMD energy is r2SCAN (v2.0.0 onwards), while phonons are PBEsol (phonon workflow 4, v3.0.0). A student who combines phonon free energies with r2SCAN total energies mixes two functionals. This is common in the literature, but Lee's aim is one level of theory ("lets unify the base level of theory to be consistent").
- **One Hamiltonian per phonon calculation.** The relaxation and the displaced forces must use the same functional; section 3's reason still holds. The test therefore compares two whole workflows: all-PBEsol and all-r2SCAN.
- **The open risk is numerical, not physical.**
  - SCAN's sensitivity to the integration grid in plane-wave codes is documented (Yao and Kanai 2017).
  - r2SCAN was built to reduce it (Furness et al. 2020; regularisation after Bartók and Yates 2019).
  - Nobody has established whether BMD's finite-displacement settings give clean r2SCAN phonons. The failure mode is noisy or spurious imaginary low-frequency modes.
  - The test is designed to detect exactly that.
- **Cost.** V0's S1 measured r2SCAN at about 2.1× PBEsol per SCF step. The test measures the whole-workflow ratio.

## 2. What is compared

Two materials, both dynamically stable with published neutron dispersion curves:

| Material | Cell | Why | Experimental reference |
| --- | --- | --- | --- |
| Si, diamond | 2-atom primitive, the V0 S1 input | Covalent semiconductor; the standard phonon benchmark | G. Nilsson and G. Nelin, Phys. Rev. B 6, 3777 (1972), doi:10.1103/PhysRevB.6.3777 [meta] |
| Au, fcc | 1-atom primitive, the V0 S2 input | Metal (smearing and mesh sensitivity); heavy element | J. W. Lynn, H. G. Smith and R. M. Nicklow, Phys. Rev. B 8, 3493 (1973), doi:10.1103/PhysRevB.8.3493 [meta] |

[meta]: the bibliographic record and abstract were confirmed on 2 Jan 2027, but the paper has not been read. The paper must be added to the library and read before its numbers are used in section 5.

**Excluded, with reasons:**
- *Polar materials such as MgO.* The phonon workflow has no non-analytical correction (`born_maker = None`, `backend/phonons/workflow.py`), so LO–TO splitting would be wrong under both functionals. That is a separate capability.
- *Magnetic materials.* The phonon workflow is non-magnetic only (signed).

### 2.1 Runs

Each run is the Phonons workflow, starting from the same input structure.

| Run | Functional | FFT grid | Purpose |
| --- | --- | --- | --- |
| P-Si | PBEsol (production phonon workflow 4) | VASP default | Reference. This is A8, the Si PBEsol phonon check already planned after v3.0.0, so the same job serves both |
| P-Au | PBEsol (production) | default | Reference |
| R-Si | r2SCAN | default | Candidate |
| R-Au | r2SCAN | default | Candidate |
| G-Si | r2SCAN | 1.5× | Grid sensitivity of R-Si |
| G-Au | r2SCAN | 1.5× | Grid sensitivity of R-Au |

**Identical in all six runs:** every phonon setting of workflow 4 except the functional:
- supercell: Phonopy automatic, minimum image length 10 Å;
- displacement 0.01 Å;
- relaxation chain: `geometry_relaxation/2`, two passes, EDIFF 1e-6 then 1e-7, EDIFFG -0.01 then -0.001 eV/Å;
- forces: EDIFF 1e-7, ISMEAR 0, SIGMA 0.2, reciprocal density 100;
- ENCUT 680 eV, ENAUG 1360 eV;
- MP24 POTCARs;
- ISPIN 1.

**r2SCAN runs** replace `GGA = PS` with MP24's r2SCAN tags on every stage, relaxation and forces alike: `METAGGA = R2SCAN`, `LASPH = True`, `LMIXTAU = True`, `LMAXMIX = 6`. This is exactly the set `MP24RelaxSet`/`MP24StaticSet` use, so the r2SCAN phonon Hamiltonian is the standard's.

**Grid runs (G-)** set `NGX, NGY, NGZ` and `NGXF, NGYF, NGZF` to 1.5× the values VASP chose in the matching R- run, as read from its OUTCAR, rounded up to allowed FFT sizes. Nothing else changes. If the frequencies move when only the integration grid changes, the grid is not converged.

## 3. Pass criteria for the r2SCAN candidate

These are fixed before any run. A material passes if all of C1–C3 hold for its R- run.

| # | Criterion | Threshold |
| --- | --- | --- |
| C1 | No imaginary modes: the lowest frequency on the Phonopy DOS mesh and on the band path | ≥ −0.10 THz everywhere |
| C2 | Acoustic modes at Γ, as the workflow reports them | each \|ν\| ≤ 0.05 THz. The record states whether force-constant symmetrisation was applied |
| C3 | Grid convergence: largest change of any frequency on the band path between R- and G- | ≤ 0.05 THz or 1 %, whichever is larger |

**Reported, not pass criteria:**
- **Experiment (C4):** frequencies at Γ, X and L for both functionals against the neutron data of section 2, as signed deviations. Lee's standing rule applies: "raise standard if needed to match experiment".
- **Cost (C5):** core-hours of each R- run against its P- run, and the G-/R- ratio.
- **Other differences (C6):** lattice parameter of the relaxed structure, and the Phonopy free energy at 300 K, between P- and R-.

The PBEsol references must also meet C1 and C2. If one does not, the test is void until that is explained.

## 4. Decision after the test

Lee decides. The possible outcomes:
- **(a)** Both materials pass and the cost is acceptable. Phonons move to r2SCAN in the next major version, closing the last functional split.
- **(b)** A material fails C3. Tighten the grid (the G- setting becomes the r2SCAN phonon standard) and retest. Or keep PBEsol.
- **(c)** A material fails C1 or C2 with the grid converged. Keep PBEsol as the declared phonon exception, now with evidence, and cite this test in the Methods text.
- **(d)** Mixed or unclear results. Extend the test (for example, a second metal, or a denser force mesh) before deciding.

## 5. Code needed (one PR, after v3.0.0 is merged)

1. **A validation route for phonons,** on the pattern of r2SCAN spec PR 8. The machine API `validation` object gains:
   - `{"phonon_functional": "r2scan"}`;
   - optionally `{"fft_grid_factor": 1.5}`, accepted only together with the r2SCAN phonon option.

   Plans, results and Methods say **"not the BMD standard"**. The browser never offers it, and no other Desired Output accepts it.
2. **The r2SCAN phonon input set:** workflow 4 with the functional tags of section 2.1. The workflow record carries the functional and the grid factor, so the digest and records distinguish the runs. No new phonon workflow version is needed while this is validation-only.
3. **The grid option:** reading the base run's FFT grid from its record, and writing the NG* tags. The G- run must reference its R- run. It is refused without one.
4. **A comparison script** in `tools/` that reads the six records and prints C1–C6 as a table. It only reads the records and compares values against the thresholds written in this spec; it never refuses or changes anything (D-035/D-036).
5. **Tests:** the INCARs of each stage for both functionals, the refusals, and the label.

## 6. Campaign

- Six runs, submitted through the machine API as `claude-supervisor`.
- Lee approves the batch before submission. The planner's resource estimates are shown at approval.
- P-Si is A8 and runs first, as soon as v3.0.0 is deployed.
- Results go in a `V1-phonon-results.md`, then to Lee for the decision in section 4.

## 7. Questions for Lee

| # | Question | Decision (signed 2 Jan 2027, as recommended) |
| --- | --- | --- |
| Q1 | Si and Au only, or add a third material now? | Si and Au, as section 3 of the r2SCAN spec planned. Add more only under outcome (d) |
| Q2 | Accept the thresholds C1–C3 as written? | Yes. They are set at about the numerical noise of finite-displacement phonons at 0.01 Å |
| Q3 | Validation-only route (machine API), never in the browser, until the decision? | Yes. This is the same pattern as the Au/Cu k-point check |
| Q4 | If (a), switch phonons to r2SCAN in the next major version? | Yes. This is the "one level of theory" aim |

## References

- J. Yao and Y. Kanai, J. Chem. Phys. 146, 224105 (2017), doi:10.1063/1.4984939 (cited in `r2scan-standard-spec.md` section 3).
- A. P. Bartók and J. R. Yates, J. Chem. Phys. 150, 161101 (2019), doi:10.1063/1.5094646 (as above).
- J. W. Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020), doi:10.1021/acs.jpclett.0c02405 (verified in the r2SCAN spec).
- G. Nilsson and G. Nelin, Phys. Rev. B 6, 3777 (1972), doi:10.1103/PhysRevB.6.3777 [meta].
- J. W. Lynn, H. G. Smith and R. M. Nicklow, Phys. Rev. B 8, 3493 (1973), doi:10.1103/PhysRevB.8.3493 [meta].
