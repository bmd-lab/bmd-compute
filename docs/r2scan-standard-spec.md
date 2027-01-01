# Moving the BMD standard from PBE(+U) to r2SCAN: specification

Status: **specification, decided 26 Dec 2026**: Lee Burton accepted all 14
recommendations of section 11 ("i agree with all of them", 26 Dec 2026).
Nothing is implemented and nothing is submitted. The stopgap PR (section 9)
comes first; the implementation PRs follow in the order of section 10.
Approved for specification by Lee Burton on 26 Dec 2026 ("but yes start a
new session and begin please", after "look its a lull between christmas and
new year, this is probably the best time to actually do a leap forward like
this" and "but we can say consistently applied MP r2SCAN settings").
Prepared by Claude, an AI agent, from `main` at `4036cac` (after PR #111;
the live service is v1.10.0).

**POTCAR decision, 27 Dec 2026.** P2 changes 26 POTCARs, not the 14 this
spec first counted (section 2.6). Lee Burton decided the full MP24 POTCAR
table for all 26 elements, including the ten `_h` lanthanides ("Yes to
both", 27 Dec 2026, answering "Adopt the full MP24 set, including the ten
_h lanthanides, and approve the Be_sv marker check?").

**Amendment, 27 Dec 2026: MP24 unmodified, one flat method.** Lee Burton
signed off the amendment "PR 4 adopts the atomate2 MP24 makers unmodified"
("Sign off as recommended", 27 Dec 2026, answering "Do you sign off the
amendment as recommended?"). It rests on two decisions of his, the same day:
- "no those tighter settings were from cheaper methods, we should reduce
  them so everything is in line with mp methods";
- "having some with dispersion corrections and some not creates other
  issues for eg phase diagram. i prefer just settling this new level to a
  flat method superior to all of the rickety fudges we were adding before
  and then corrections etc", and "+U and D3 are empirical corrections.
  upgrading the method allows for fewer fudges, brings us in line with the
  community".

The r2SCAN standard is therefore atomate2 0.1.5 `MP24DoubleRelaxStaticMaker`
as it stands, with no BMD override of its numbers, no +U and no dispersion
correction. The amendment rewrites sections 0, 2.3–2.5, 3, 4.2, 5, 6, 7,
8.1, 10 and 11, adds sections 2.7 (dropped BMD steps and what each loses)
and 4.5 (Custodian and `KPAR`), and supersedes questions 1 and 4–8 of
section 11. Where earlier text in this spec says BMD keeps a stricter value,
the amendment replaces it. It is docs only; PR 4 implements it.

**Amendment, 1 Jan 2027: PBEsol as the single semi-local base (signed 1 Jan
2027).** Lee Burton signed it on 1 Jan 2027: "Signed, accept all",
accepting questions A1–A9 of section 13.7 as recommended. Lee Burton, 1 Jan 2027: "if pbesol is
being used for uspex and normal relaxations for pre-stage i want it to be
consistently pbesol for the phonon workflow. i dont want pbe AND pbesol
being used alongside r2scan and hse06" and "lets unify the base level of
theory to be consistent. if we need pbesol then that." Section 13 replaces
every remaining PBE exchange-correlation stage (phonons, the Custom PBE
chains of decision D1) with PBEsol and removes PBE as a level of theory for
new calculations. It amends sections 0, 2.6, 3, 4.1, 4.5, 8.1 and 12 where
marked. It is docs only; the code PR implements it.

**Why this can be done in one place.** Lee Burton: "this is precisely why i
wanted methods centrally called under bmd-compute so updates like this are
less disperse". The numbers live in `backend/calculations/bmd_standard.py`
(`BMD_STANDARD_VERSION`, currently 2) and the rules it names; the Methods
text and citations live in `publication_methods/`. This spec lists every
place the functional choice reaches, so the switch is one versioned change,
not a scatter of edits.

**Principles applied** (the lab's): traceable, reproducible, keeping up with
the literature. Every method needs a published reference (D-020/D-023), no
unpublished lab data or lab-fitted parameters, no priority claims. BMD data
and claims rest only on bmd-compute's own VASP runs; Materials Project (MP)
data are used for comparison only. The BMD standard is definitive. The
first version of this spec read that as "where a choice is between MP's
value and a stricter BMD value, the stricter one wins". The amendment of
27 Dec 2026 replaces that rule for the r2SCAN standard: the standard is
MP24 unmodified, and BMD's own runs of it are what is definitive.

**Two corrections to the brief, found while checking the pinned code**
(pushback, stated up front because they change the wording Lee approved):

1. *BMD's POTCAR choices are not MP's r2SCAN choices.* BMD takes them from
   atomate2 0.1.5's `_BASE_VASP_SET` (`atomate2/vasp/sets/base.py:17-54`).
   That set starts from pymatgen's `MPScanRelaxSet` but atomate2 then
   **overrides 14 elements**: Be, Bi (`Bi_d`), Cu, Eu (`Eu_2`), Fe, Gd
   (`Gd_3`), Mg, Mo (`Mo_sv`), Nb (`Nb_sv`), Ni, Os, Re, Ti (`Ti_sv`), V
   (`V_sv`). MP's r2SCAN sets use `Be_sv`, `Bi`, `Cu_pv`, `Eu`, `Fe_pv`,
   `Gd`, `Mg_pv`, `Mo_pv`, `Nb_pv`, `Ni_pv`, `Os_pv`, `Re_pv`, `Ti_pv`,
   `V_pv` (pymatgen-core 2026.7.16 `MPSCANRelaxSet.yaml`, `PBE64Base.yaml`;
   checked in the pinned venv, 26 Dec 2026). So "MP r2SCAN settings" is
   literally true only if BMD also adopts MP's POTCAR choices (section 2.6,
   question 3). The PBE+U mismatch in section 1.1 is the same 14-element
   difference. *Correction, 27 Dec 2026:* these 14 compare BMD with
   `MPSCANRelaxSet`. The adopted MP24 table (`PBE64Base.yaml`) differs from
   BMD's in 12 more elements, 26 in all (section 2.6).
2. *MP itself offers two r2SCAN input sets*, not one: `MPScanRelaxSet`
   (PBE_54 POTCARs; the set MP's r2SCAN database uses, per the MP
   pseudopotential page) and `MP24RelaxSet` (PBE_64 POTCARs, `LREAL =
   False`, `ALGO = Normal`, `LMAXMIX = 6`, `GGA_COMPAT = False`; MP's
   2023-24 benchmark set, used by atomate2's `MP24*Maker`s). "MP r2SCAN
   settings" must name which (section 2.1).

## 0. Summary

| # | Topic | Recommendation |
| --- | --- | --- |
| 1 | Why | PBE+U as BMD runs it cannot be made both consistent and citable; r2SCAN without U can |
| 2 | Numbers | *Amended 27 Dec 2026:* atomate2 0.1.5 `MP24DoubleRelaxStaticMaker` unmodified (PBEsol pre-relax, r2SCAN relax, r2SCAN static; `MP24RelaxSet`/`MP24StaticSet`, PBE_64 with the MP24 POTCARs). BMD's stricter static mesh, EDIFF/EDIFFG, two-pass relaxation and convergence controller are dropped (section 2.7) |
| 3 | Scope | r2SCAN for relaxations, statics, phase-diagram statics and the USPEX step 4/5 and finalists; USPEX steps 1–3 PBEsol; HSE06 stays HSE06 on r2SCAN geometries; phonons stay PBE (whole workflow), lanthanide `_h` phonons unsupported. *Amended 1 Jan 2027 (signed, section 13):* phonons and the Custom DOS/band chains become PBEsol; PBE is no longer a level of theory for new calculations |
| 4 | Treatments | +U removed; *amended:* no dispersion correction of any kind (one flat method); SOC and spin unchanged |
| 5 | Phase diagrams | r2SCAN for every member, raw energies, no mixing; +U anywhere is a refusal |
| 6 | Citations | Furness 2020 (verified), Kingsbury 2022 x2, plus limitation references: all new ones pending; *amended:* the Ehlert 2021 entry is removed and `d3_bj_r2scan` retired |
| 7 | Validation | before the switch, on POWER, every sbatch approved by Lee; Au, Si, MgO, Li–O hull, Fe–O hull, Fe metal; *amended:* V0 adds the Au/Cu `KSPACING` check, the small-mesh tetrahedron check and NiO (AFM-II) and/or MnO |
| 8 | Versions | `BMD_STANDARD_VERSION` 2 → 3; release Lee's call; in-flight PBE work: options listed |
| 9 | Stopgaps | refuse mixed-U hulls with a message; honest U wording |
| 10 | Plan | seven PRs, listed with files |

## 1. Why move

### 1.1 The U values do not belong to BMD's PAW datasets

BMD's automatic DFT+U (`backend/calculations/dft_u_policy.py`, policy
`bmd_compute.dft_u` v1) reads `LDAUU`, `LDAUL`, `LDAUJ`, `LDAUTYPE` unchanged
from pymatgen's `MPRelaxSet.yaml` (Fe 5.3, Mn 3.9, Ni 6.2, Co 3.32, Cr 3.7,
V 3.25, Mo 4.38, W 6.2 eV, for oxides and fluorides). MP fitted those
values with its own GGA POTCARs (`Fe_pv`, `Mn_pv`, `Ni_pv`, `Cr_pv`,
`Mo_pv`, `V_pv`, `W_pv`; `MPRelaxSet.yaml`, PBE). BMD applies them with
atomate2's PBE_64 choices (`Fe`, `Ni`, `Mo_sv`, `V_sv`, ...; `methodology.md`
section 5). A U value is fitted to a specific projector set, so the value
BMD uses was never fitted for the datasets it is used with. This is already
the open question 3 of `docs/methods-gaps-spec.md` (section 10a: "Lee is
undecided").

### 1.2 Phase diagrams mix U and no-U energies, and the current check drops data silently

`phase_diagram/compatibility.py` (`select_hull_runs`) requires one U value
per element across a hull. Where runs disagree it **keeps the majority and
excludes the rest** (ties: the larger U). In any transition-metal oxide or
fluoride system the metal endpoint has U = 0 and the oxides have U > 0:

- if oxides are the majority (the usual case), Fe metal is excluded, the hull
  has no Fe endpoint and `phase_diagram/hull.py` returns
  `missing_endpoints`: no diagram at all;
- if metal phases are the majority, every oxide is excluded and the hull is
  built from Fe and O only: a diagram that looks valid but has lost the
  compounds it was asked about.

Either way the Fe–O, Mn–O, Ni–O, ... hulls are wrong or absent. The
published remedy is a mixing correction: MP's own GGA/GGA+U scheme (fitted
O2/metal corrections with MP's POTCARs and U values) or the
GGA/GGA+U/r2SCAN mixing scheme of Kingsbury et al. (npj Comput. Mater. 8,
195 (2022), doi:10.1038/s41524-022-00881-w, which MP's documentation cites
for its own diagrams). Both are calibrated to MP's settings, not BMD's, so
neither applies to BMD energies as they stand.

### 1.3 A BMD-fitted U is not an option

Refitting U (or mixing corrections) for BMD's datasets would be unpublished
lab data and an unpublished method. Every BMD method must be citable
(D-020/D-023), so this route is closed.

### 1.4 r2SCAN removes the problem at its root

r2SCAN (Furness, Kaplan, Ning, Perdew and Sun, J. Phys. Chem. Lett. 11, 8208
(2020), doi:10.1021/acs.jpclett.0c02405; already a verified entry,
`furness2020_r2scan`) is a meta-GGA designed to keep SCAN's accuracy with
better numerical stability. MP runs it without U (the r2SCAN parameter page
of the MP documentation names no U, and `MPSCANRelaxSet.yaml` and
`MP24RelaxSet.yaml` carry no `LDAU*` keys). With one functional, no U and no
corrections, every energy on a BMD hull is made the same way, and the method
is fully cited. MP's r2SCAN workflow and its benchmark are published:
Kingsbury et al., Phys. Rev. Materials 6, 013801 (2022),
doi:10.1103/PhysRevMaterials.6.013801.

What r2SCAN does **not** fix is stated in section 4.4: it is not a cure for
self-interaction error in every transition-metal oxide, and it
overestimates moments in itinerant magnets such as Fe.

## 2. Numerical settings

### 2.1 What MP's r2SCAN sets specify (pinned runtime)

Read from the pinned venv (`constraints/scientific-runtime.txt`: atomate2
0.1.5, pymatgen-core 2026.7.16), 26 Dec 2026, and from the MP documentation
(r2SCAN calculation pages, retrieved 26 Dec 2026).

| Setting | `MPScanRelaxSet` (MP database) | `MP24RelaxSet` / `MP24StaticSet` | atomate2 `MPMetaGGA*Maker` |
| --- | --- | --- | --- |
| POTCAR library | PBE_54 | PBE_64 | as its set |
| `METAGGA` | `R2SCAN` | `R2SCAN` | `R2SCAN` |
| `ENCUT` / `ENAUG` | 680 / 1360 eV | 680 / 1360 eV | as set |
| `EDIFF` / `EDIFFG` | 1e-5 / -0.02 | 1e-5 / -0.02 | as set |
| `ALGO` | All | Normal | relax All; static Fast |
| `LREAL` | Auto | False | relax Auto; static False |
| `LASPH`, `LMIXTAU` | True, True | True, True | True, True |
| `LMAXMIX` | pymatgen rule | 6 | as set |
| `PREC` | Accurate | Accurate | Accurate |
| k-points | `KSPACING` 0.22 Å⁻¹ (metals) to 0.44 (by GGA band gap; Wisesa, McGill and Mueller, PRB 93, 155109 (2016), doi:10.1103/PhysRevB.93.155109) | same rule (up to 0.5 for gap > 4.5 eV) | as set |
| Smearing, relax | metal: Methfessel–Paxton order 2, 0.2 eV; insulator: tetrahedron | Gaussian 0.05 eV (`auto_ismear = False`) | Gaussian 0.05 eV |
| Smearing, static | tetrahedron (`ISMEAR = -5`) | tetrahedron | tetrahedron |
| Pre-relaxation | — | PBEsol (`MP24PreRelaxMaker`) | PBEsol, `EDIFFG = -0.05` (`MPPreRelaxMaker`) |
| Spin | `ISPIN = 2`, MP high-spin ferromagnetic start | same | same |
| Dispersion | rVV10 only (pymatgen) | rVV10 or D4 | none by default |

MP's documentation states the database workflow as a PBEsol relaxation
followed by an r2SCAN relaxation, ENCUT 680 eV, KSPACING 0.22–0.44 Å⁻¹ from
the GGA band gap, tetrahedron integration, and the PBE_54 POTCARs of
`MPScanRelaxSet`. It does not state EDIFF/EDIFFG; the values above are the
pymatgen sets'.

VASP: `METAGGA = R2SCAN` is available since VASP 6.2.0 (VASP wiki, METAGGA
page); POWER runs VASP 6.4.1 (`docs/structure_search.md`). Meta-GGAs need
POTCARs carrying the core kinetic-energy density; PBE_64 has them except a
few `_GW` sets (VASP wiki). `LASPH = True` is "strongly recommended" (same
page), and BMD already sets it.

### 2.2 BMD's current numbers, beside MP's

The VASP `KSPACING` convention includes 2π; BMD's static rule
`N_i = ceil(|b_i| / 0.020)` does not, so BMD's 0.020 Å⁻¹ equals `KSPACING`
0.1257 Å⁻¹. BMD's relaxation reciprocal density 64 corresponds to about
0.25 Å⁻¹ in the `KSPACING` convention (`methodology.md` section 10).

| Setting | BMD now (PBE) | MP r2SCAN | Stricter |
| --- | --- | --- | --- |
| Relax `ENCUT` | `ceil(1.3·ENMAX/50)·50` (`plane_wave_cutoff/1`) | 680 eV | MP for every POTCAR in BMD's PBE_64 set (the rule never exceeds 680 eV over the 97 datasets in `potcar_enmax_PBE_64.json` or the 97 in `potcar_enmax_PBE_64_mp24.json`; highest: 650 eV for `Li_sv` and `He`) |
| Static `ENCUT` | `max(620, rule, relax cutoff)` | 680 eV | MP |
| `ENAUG` | not set (VASP default) | 1360 eV | MP |
| Relax k-points | reciprocal density 64 (≈ 0.25 Å⁻¹) | 0.22–0.44(0.5) Å⁻¹ by gap | MP for metals and small gaps; BMD for wide gaps |
| Static k-points | 0.020 Å⁻¹ without 2π (= 0.1257) | 0.22–0.44(0.5) | BMD, always |
| Relax smearing | Gaussian 0.2 eV | Gaussian 0.05 (MP24/atomate2) | not a strictness question (2.4) |
| Static smearing | tetrahedron, `static_smearing/2` small-mesh rule | tetrahedron | same; BMD's small-mesh rule is explicit |
| `EDIFF` | 1e-6 (relax pass 1, static), 1e-7 (pass 2) | 1e-5 | BMD |
| `EDIFFG` | -0.01 / -0.001 eV/Å | -0.02 | BMD |
| Relaxation protocol | two passes + adaptive geometry convergence (`geometry_relaxation/1`, `geometry_convergence/1`) | pre-relax (PBEsol) + one r2SCAN relax (MP docs: relaxed "two times in consecutive runs") | BMD |
| `PREC`, `LREAL`, `LASPH` | Accurate, False, True | Accurate, False (MP24), True | same |
| `ALGO` | relax Fast, static Normal | MP24 Normal; MPScan All | see 2.4 |
| `LMIXTAU` | not set | True | MP (needed for meta-GGA density mixing) |
| `NELM` | 200 (inherited) | 200 | same |

The "Stricter" column records the comparison as it stood on 26 Dec 2026.
Under the amendment of 27 Dec 2026 BMD adopts MP's values in every row
(section 2.3) and the stricter BMD values are dropped (section 2.7).

### 2.3 The r2SCAN numbers: MP24 unmodified

*Amended 27 Dec 2026.* The standard is **atomate2 0.1.5
`MP24DoubleRelaxStaticMaker`, unmodified**, built on pymatgen-core 2026.7.16
`MP24RelaxSet`/`MP24StaticSet` (parent `PBE64Base`). It runs three jobs:

1. `MP24PreRelaxMaker`: a PBEsol relaxation (`MP24RelaxSet` with
   `xc_functional = "PBEsol"`). It writes `WAVECAR`.
2. `MP24RelaxMaker`: an r2SCAN relaxation. It copies `WAVECAR` and `CHGCAR`
   from job 1.
3. `MP24StaticMaker`: an r2SCAN static.

Values read from the pinned source (pymatgen-core 2026.7.16
`MP24RelaxSet.yaml` and `sets.py`; atomate2 0.1.5 `vasp/jobs/mp.py`,
`vasp/flows/mp.py`, `vasp/run.py`), 27 Dec 2026:

| Setting | Value | Jobs |
| --- | --- | --- |
| Functional | PBEsol (job 1); `METAGGA = R2SCAN` (jobs 2, 3) | as listed |
| POTCARs | PBE_64, `PBE64Base` choices: `potcar_enmax_PBE_64_mp24.json` (section 2.6) | all |
| `ENCUT` / `ENAUG` | 680 / 1360 eV, fixed; no BMD cutoff rule | all |
| `PREC`, `LREAL`, `LASPH`, `LMIXTAU` | Accurate, False, True, True | all |
| `ALGO` | Normal | all |
| `LMAXMIX`, `GGA_COMPAT` | 6, False | all |
| `EDIFF` / `EDIFFG` | 1e-5 / -0.02 eV/Å | all |
| `NSW`, `IBRION`, `ISIF` | 99, 2, 3 | relaxations |
| `ISPIN` | 2, MP high-spin ferromagnetic start (section 4.3) | all |
| k-points | `KSPACING` from the previous job's band gap (`auto_kspacing`, `_multi_sigmoid_interp`): 0.22 Å⁻¹ for metals or an unknown gap, 0.22→0.44 for gaps up to 4.5 eV, 0.44→0.5 above | all |
| k-points, job by job | job 1 has no previous job, so 0.22; job 2 uses the PBEsol gap of job 1; job 3 uses the r2SCAN gap of job 2 | — |
| Smearing | Gaussian, `SIGMA` 0.05 eV (`ISMEAR = 0`) | relaxations |
| Smearing | tetrahedron (`ISMEAR = -5`) | static |
| Static outputs | `LELF`, `LAECHG`, `LVTOT`, `LCHARG` True; `LELF` forces `KPAR = 1` (section 4.5) | static |
| Dispersion | none (`dispersion = None`, MP24's default); no option is offered (section 4.2) | all |
| +U | none | all |
| Custodian | atomate2's default handlers, `FrozenJobErrorHandler` excluded (section 4.5) | all |

There is no BMD column: no value differs from MP24's. The earlier lab rule
"no band-gap-dependent choice" (16 Dec 2026) is superseded for the r2SCAN
standard; it remains the rule of the PBE standard 2.

### 2.4 Conventions checked against the source

- **Γ-centred meshes.** *Corrected 27 Dec 2026.* The first version said that
  `KSPACING` gives Monkhorst–Pack grids. That is wrong: VASP's `KGAMMA`
  defaults to `.TRUE.` (VASP wiki, KGAMMA and KSPACING pages), and MP24 does
  not set it, so `KSPACING` meshes are Γ-centred. Γ-centring is not a
  deviation from MP.
- **Relaxation smearing.** Gaussian 0.05 eV, as MP24. Smaller smearing has
  less smearing error in forces and stress but more SCF and force noise on a
  coarse mesh. BMD's Au scatter came from Gaussian smearing on a coarse mesh,
  so V0 checks it for MP24 (section 7). Reported energies come from the
  tetrahedron static.
- **ALGO.** `Normal` in all three jobs. The first version proposed `All`
  for relaxations. The converged result does not depend on `ALGO`; only
  robustness does.
- **Pre-relaxation.** PBEsol, as MP24. The first version's BMD two-pass
  r2SCAN relaxation is dropped (section 2.7).

### 2.5 Wording options for the Methods and the website

- **(a) Adopted (amended 27 Dec 2026):** "r2SCAN with the Materials
  Project r2SCAN workflow (atomate2 0.1.5 `MP24DoubleRelaxStaticMaker`,
  pymatgen-core 2026.7.16 `MP24RelaxSet`/`MP24StaticSet`), unmodified,
  applied consistently to every calculation." It is literally true because
  the POTCARs are MP24's (P2) and no setting is overridden.
- (b) "consistently applied MP r2SCAN settings" (Lee's phrase). Under the
  amendment it is accurate, but it does not say which of MP's two r2SCAN
  sets (section 2.1), so (a) names it.
- (c) "BMD r2SCAN standard (based on the Materials Project r2SCAN set)". True,
  but hides which settings are MP's.

### 2.6 POTCAR choice

- **(P1) Keep atomate2's choices** (`Fe`, `Ni`, `Mo_sv`, `V_sv`, `Ti_sv`,
  `Mg`, `Cu`, `Bi_d`, ...). No metadata change; continuity with PBE
  records. The wording cannot then say "MP r2SCAN settings" without a
  qualification, and comparison with MP data carries a POTCAR difference
  for 14 elements, including Fe, Ni, Ti, V, Mg and Cu.
- **(P2) Recommended: MP24's choices on PBE_64** (`PBE64Base.yaml`:
  `Fe_pv`, `Ni_pv`, `Mo_pv`, `V_pv`, `Ti_pv`, `Mg_pv`, `Cu_pv`, `Bi`, ...).
  BMD keeps its PBE_64 library, and the wording becomes literally true.
  Needs a regenerated `potcar_enmax_PBE_64.json` (read-only on POWER with
  `potcar_enmax_metadata.py`, header values and SHA-256 only), so it needs
  Lee's approval for the POWER read. Differences from MP's *database* remain
  (PBE_54 vs PBE_64 versions, and 12 lanthanide/Ba/Xe choices:
  `Ba_sv_GW`, `Xe_GW`, `*_h` vs `*_3`). Note that `Ba_sv_GW` and `Xe_GW`
  are `_GW` sets, which the VASP wiki names as possible exceptions to the
  kinetic-energy-density requirement; check them before admitting Ba or Xe.

**P2 changes 26 POTCARs, decided 27 Dec 2026.** Against BMD's 97 current
datasets, `PBE64Base.yaml` (pymatgen-core 2026.7.16) changes 26 elements.
- **The 14 above:** `Be_sv`, `Bi`, `Cu_pv`, `Eu`, `Fe_pv`, `Gd`, `Mg_pv`,
  `Mo_pv`, `Nb_pv`, `Ni_pv`, `Os_pv`, `Re_pv`, `Ti_pv`, `V_pv`.
- **12 more:** `Ba_sv` → `Ba_sv_GW`, `Xe` → `Xe_GW`, and ten lanthanides from
  `_3` to `_h`: Dy, Er, Ho, Nd, Pm, Pr, Sm, Tb, Tm, Yb.

Lee Burton adopted the full MP24 table for all 26 on 27 Dec 2026, the ten
`_h` lanthanides included, by explicit decision.

**Physics note.** A `_3` dataset freezes the 4f electrons in the core. An
`_h` dataset treats them as valence. Under r2SCAN without U, the 4f shell is
therefore computed explicitly: its occupation, magnetism and SCF convergence
become part of the result. Lanthanide results under the r2SCAN standard are
not comparable with BMD's PBE `_3` records.

**Read-only probe on POWER, 27 Dec 2026** (approved by Lee Burton; header
lines and counts only). All 26 datasets exist in
`/bmd-db/potcars/POT_PAW_PBE_64`, with these findings:

- **Kinetic-energy density.** Each dataset has the `kinetic energy-density`
  section, so both `_GW` sets qualify.
  - `Be_sv` has only that section.
  - `Be` and the other 24 datasets also have `mkinetic energy-density
    pseudized`, the section that pairs with a partial-core correction.
  - `Be_sv` treats all four electrons as valence (1s²2s²), so it has no
    frozen core and nothing to pseudize. Its single section is expected,
    and `Be_sv` is admitted.
- **Cutoff.** The highest new ENMAX is 429.583 eV (`Er_h`), so the cutoff
  rule gives at most 600 eV. The ceiling over all 123 distinct datasets stays 650 eV,
  and the 680 eV floor still applies to every dataset.
- **The `PBE_64` folder is filed by element, not by symbol.**
  - `PBE_64/Bi/POTCAR` holds `Bi_d`, `PBE_64/Eu` holds `Eu_2`, and
    `PBE_64/Gd` holds `Gd_3`.
  - The MP24 symbols `Bi`, `Eu` and `Gd` are therefore read only from
    `POT_PAW_PBE_64`, which is what pymatgen and atomate2 read at run time.
  - The metadata builder takes `--primary-only Bi,Eu,Gd` and records it.
- **Python environment.** atomate2 0.1.5, pymatgen 2026.5.4 and
  pymatgen-core 2026.7.16, the same as the pinned venv.
- (P3) `MPScanRelaxSet` choices on PBE_54: identical to MP's database
  r2SCAN, but needs a PBE_54 library on POWER (not checked) and moves BMD
  off its newest datasets.

**Which file each step reads (amendment, 27 Dec 2026).** Since PR 3 there
are two metadata files: `potcar_enmax_PBE_64.json` (the atomate2 set) and
`potcar_enmax_PBE_64_mp24.json` (the MP24 set).
- **The r2SCAN standard reads `potcar_enmax_PBE_64_mp24.json` in every
  step:** the PBEsol pre-relax, USPEX steps 1–5 and phonons. That is one
  POTCAR per element across a calculation or a search. For the pre-relax
  it is not a choice: `MP24PreRelaxMaker` is `MP24RelaxSet` with PBEsol,
  which has the same `PBE64Base` POTCARs. A search stages one POTCAR per
  element for all its steps, so steps 1–3 must match steps 4 and 5.
- **PBE DOS and band structure** (Custom only, part of the PBE standard)
  stay on `potcar_enmax_PBE_64.json`. *Amended 1 Jan 2027 (signed,
  section 13.2, question A1):* the Custom chains become PBEsol and read
  `potcar_enmax_PBE_64_mp24.json`, so every new calculation reads the MP24
  table; `potcar_enmax_PBE_64.json` stays, byte-identical, for rebuilding
  and reading earlier records.
- **Screening cost, to be measured.** The `_pv`/`_sv` and `_h` datasets
  carry more valence electrons, and every screening structure of USPEX
  steps 1–3 pays for that. A validation search (V6) measures the cost
  against a search on the atomate2 set's numbers.

### 2.7 BMD-only steps that are dropped, and what each loses

*Amendment, 27 Dec 2026.* Running MP24 unmodified drops every step BMD had
added on top of MP. The losses are stated here so that the Methods text and
any reader of BMD data can see them.

| BMD step | What dropping it loses |
| --- | --- |
| Two r2SCAN passes with `EDIFF` 1e-6 / 1e-7 and `EDIFFG` -0.01 / -0.001 eV/Å (`geometry_relaxation/1`) | Force precision falls from about 1 meV/Å to 20 meV/Å. Lattice parameters stay good to about 0.01 Å. The loss matters for small energy differences between polymorphs and for anything later computed from the geometry (elastic constants, defects). Phonons are not affected, because they are an exception (section 3). |
| Adaptive cutoff convergence: probe at `max(700, E0+300)`, refinement at `E0+150` (`geometry_convergence/1`) | BMD no longer checks, per material, that energy and stress have converged with the basis (Pulay stress). MP relies on the fixed 680 eV, at least 1.36 × the largest ENMAX in the MP24 set (499.034 eV, `Li_sv`). |
| Static mesh of 0.020 Å⁻¹ without 2π (= `KSPACING` 0.126) | The static mesh becomes 1.7× to 4× coarser per direction (0.22 to 0.5). Total-energy convergence for metals goes from sub-meV to about 1–5 meV/atom with the tetrahedron method. A DOS made from this static is coarser. |
| Relaxation mesh of about 0.25 Å⁻¹ for every material | The mesh depends on the band gap: metals get a denser mesh (0.22), wide-gap materials a coarser one (up to 0.5). |
| `static_smearing/2` small-mesh rule | That rule switches to Gaussian smearing when a mesh is too small for the tetrahedron method. MP24 has no such rule: pymatgen's fallback applies only to an explicit KPOINTS file, and MP24 uses `KSPACING`. A large cell (USPEX finalists, supercells) at 0.44–0.5 Å⁻¹ can get fewer than 4 k-points with `ISMEAR = -5`, and VASP then stops ("Tetrahedron method fails (number of k-points < 4)"). Under atomate2's default handlers (section 4.5), Custodian's `VaspErrorHandler` catches this error (`tet`) and reruns with `ISMEAR = 0`, `SIGMA = 0.05` (custodian 2025.12.14, `vasp/handlers.py`), so the job finishes with Gaussian smearing instead of the tetrahedron method, and only `custodian.json` shows it. **V0 must check this case** (section 7), and the run record must show any such correction. *This corrects the signed text, which said only that VASP stops; Lee Burton accepted the correction on 27 Dec 2026 ("Accept the correction", answering "Do you accept #119's correction to the signed text?").* Custodian also catches VASP's `DENTET` warning (the tetrahedron method cannot place the Fermi level accurately) and stops the run. For a cell of fewer than 50 sites it then reruns on a denser mesh, lowering `KSPACING` (`increase_k_point_density`, about 10 % more density per step) until the estimated mesh has at least 4 k-points and more than before, up to twice; after that, or for 50 sites or more, it falls back to `ISMEAR = 0`, `SIGMA = 0.05` (custodian 2025.12.14, `vasp/handlers.py`, `vasp/utils.py`). Such a static runs on a denser mesh than `auto_kspacing` chose; the run record shows the executed `KSPACING` and the correction (PR 4b), and V0's small-mesh check covers this case too. *Added 27 Dec 2026 with Lee Burton's acceptance ("Yes, reproduce it", decision Q-D4, section 11).* |
| Automatic dispersion (CrystalNN + Larsen 0D/2D triggers, D3(BJ)) | Layered and molecular solids lose their dispersion correction (section 4.2, limitation (ii) of section 4.4). |
| PBE(+U) | Removed by the original spec. |

## 3. Scope per Desired Output and stage

| Desired Output / stage | Now | Recommended | Reason |
| --- | --- | --- | --- |
| BMD Standard Geometry Relaxation (Relaxed structure, Relaxed Energy, DOS, band structure) | PBE(+U), two passes | *amended:* `MP24DoubleRelaxMaker` (PBEsol pre-relax, r2SCAN relax), section 2.3 | the geometry is part of the standard |
| PBE Static Energy (Relaxed Energy, Energy only, Custom) | PBE(+U), tetrahedron, 0.020 | **r2SCAN Static Energy**: *amended:* `MP24StaticMaker` | the energy is the standard |
| Phase-diagram static | PBE, spin, no D3 | r2SCAN, spin, no dispersion: `MP24StaticMaker` (recipe v2) | section 5 |
| HSE06 Static, DOS, Band Structure | HSE06 on a PBE(+U) geometry | **HSE06 unchanged, on the r2SCAN geometry** | HSE06 is the electronic-structure method; the geometry should be the standard's. HSE06 never had U, so nothing else changes |
| PBE DOS / Band Structure (Custom) | PBE | unchanged, Custom only; *D1, 27 Dec 2026:* PBE relaxation and static stages are allowed in Custom only as their precursor, and a Custom workflow ending in a PBE relaxation or static is refused | user-managed; an r2SCAN DOS/band stage would be a new capability. *Amended 1 Jan 2027 (signed, section 13.2):* **PBEsol** relaxation, static, DOS and band structure, MP24 POTCARs |
| Phonons | PBE relaxation + PBE forces, non-magnetic, +U refused | **stay PBE for the whole workflow** (relaxation and forces), declared as an exception; MP24 POTCARs; *amended:* lanthanide compounds that use `_h` POTCARs are refused. *Amended 1 Jan 2027 (signed, section 13.1):* **PBEsol for the whole workflow**, settings otherwise unchanged, phonon workflow 4 | below |
| USPEX steps 1–3 | USPEX manual INCARs, PBE (+U carried) | *amended:* **PBEsol, no +U** (`MP24RelaxSet` with `xc_functional = "PBEsol"`, as `MP24PreRelaxMaker`) | screening geometries at the pre-relax level |
| USPEX step 4 | BMD pass-1 relax settings, PBE(+U), per-candidate D3 | *amended:* **`MP24RelaxMaker`** (r2SCAN), without the PBEsol pre-relax; no dispersion | the finalist geometry must be at the standard; steps 1–3 already relaxed it in PBEsol |
| USPEX step 5 (ranking) | BMD static, PBE, `KresolStart` 0.020 | *amended:* **`MP24StaticMaker`**; the gap-dependent `KSPACING` replaces `KresolStart` 0.020 | ranking Hamiltonian = final Hamiltonian |
| USPEX finalists | `phase_diagram_static` (PBE) | `phase_diagram_static` v2 (r2SCAN) | the final step is the BMD standard |

**Phonons.** A phonon calculation needs the relaxation and the displaced
forces at one Hamiltonian, so the phonon workflow cannot use the r2SCAN
geometry with PBE forces. SCAN's sensitivity to the integration grid in
plane-wave codes is documented (Yao and Kanai, J. Chem. Phys. 146, 224105
(2017), doi:10.1063/1.4984939); r2SCAN was built to reduce it (Furness 2020;
the regularisation follows Bartók and Yates, J. Chem. Phys. 150, 161101
(2019), doi:10.1063/1.5094646). Whether BMD's finite-displacement settings
give clean r2SCAN phonons is not established. Options:
(a) **recommended:** keep the Phonons Desired Output wholly PBE (no U, as
now, since phonons already refuse +U structures), labelled as an exception
to the r2SCAN standard; run one r2SCAN phonon test (Si, and a metal such as
Au) in the validation campaign and decide afterwards;
(b) switch phonons at once (risk: noisy low-frequency modes);
(c) withdraw phonons until tested.

*Amendment, 27 Dec 2026.* Phonons stay wholly PBE (option (a)), with the
MP24 POTCARs (section 2.6). Phonons of lanthanide compounds that use the
`_h` POTCARs are **declared unsupported and refused**, as +U structures
already are, not computed silently: PBE without U with the 4f electrons in
the valence is likely to give metallic 4f bands and unreliable frequencies.
MP24's `EDIFFG` of -0.02 eV/Å would be too loose for phonons, so the phonon
workflow keeps its own relaxation settings; this is part of the declared
exception.

*Amendment, 1 Jan 2027 (signed, section 13.1).* The functional of the
whole phonon workflow becomes PBEsol; every other phonon setting above
stays.

**USPEX ladder.** Steps 1–3 are search-grade screening from the USPEX manual
and are not the BMD standard (`methodology.md` section 10). The decided
rule is that the final step is the BMD standard; under r2SCAN that is the
step-5 ranking and the finalist static, and the finalist static is a single
point, so its geometry must come from an r2SCAN step 4. The alternative,
step 4 in PBE and only step 5 in r2SCAN, is cheaper but gives finalists
r2SCAN single points on PBE geometries, which is not the standard. The
search INCAR policy goes 5 → 6 and every search plan digest changes.

*Amendment, 27 Dec 2026.* Steps 1–3 run PBEsol without U (`MP24RelaxSet`
with `xc_functional = "PBEsol"`, as `MP24PreRelaxMaker`), so screening
geometries are at the level of the standard's pre-relax. Step 4 is
`MP24RelaxMaker` without the PBEsol pre-relax, because steps 1–3 have just
relaxed the structure at that level. Step 5 is `MP24StaticMaker`, and its
gap-dependent `KSPACING` replaces `KresolStart` 0.020. No step carries a
dispersion correction. All five steps read the MP24 POTCAR file.

## 4. Treatments

### 4.1 DFT+U: removed under r2SCAN

- No automatic +U on any r2SCAN stage. `dft_u_policy.py` stays for reading
  historical records, explicit Custom PBE+U stages (user-managed, as now) and
  the phonon refusal. *Amendment, 27 Dec 2026:* its run-time comparison of
  generated +U inputs with the values recorded at preparation is removed,
  under Lee Burton's rule "Code no path can reach after v2.0.0 is removed
  together with its tests": no v2.0.0 ordinary plan carries an automatic
  +U record, and an older submission runs the runtime package shipped with
  it. v1.11.0 reproduces the check. The rest of the automatic +U machinery
  stays while the structure search reaches it and is removed in PR 6
  (section 10), once the search carries no +U.
- The resolver records the decision: consideration `dftu.mp_oxide_fluoride`
  is raised only on a plan with a PBE Geometry Optimisation or Static
  Energy stage (method considerations policy 8 → 9). *Amendment, 27 Dec
  2026 (supervisor, on Lee Burton's dispersion rule of decision C):*
  considerations follow the functional of the plan's stages. A plan with
  no PBE stage gets no +U consideration; a PBE exception plan keeps
  v1.11.0's behaviour, so a Custom PBE DOS of a transition-metal oxide still
  shows the DFT+U advisory. Reason: plain PBE gets such oxides
  qualitatively wrong (NiO comes out metallic), and a student must not
  receive that result without the advisory. The DFT+U row of `methodology.md` section 2 becomes "not applied
  (r2SCAN standard, `BMD_STANDARD_VERSION` 3)" with a history line.
- The search's composition resolver (`resolve_composition_treatments`) stops
  returning +U, so search steps carry no `LDAU*` (INCAR policy 6).
- Optional evidence: record the d-count gate result (the existing
  `evaluate_dft_u` record) as an *observation* on TM oxides, so a reader can
  see which r2SCAN results fall in the class with known residual
  self-interaction error (4.4). No setting depends on it.
- *Amendment, 1 Jan 2027 (signed, section 13.3):* with PBE gone, the
  explicit Custom PBE+U stages go too (question A4), and the DFT+U
  advisory follows the Custom PBEsol relaxation and static instead
  (method considerations 9 → 10, question A5).

### 4.2 Dispersion: none (amended 27 Dec 2026)

*Amendment, 27 Dec 2026, decided by Lee Burton (quoted in the header).* The
r2SCAN standard is one flat method: r2SCAN with no dispersion correction of
any kind, in every stage and every Desired Output. There is no D3, D4 or
rVV10 option and no per-study opt-in.

- **Why.** Energies with and without a dispersion correction on one hull
  would recreate, for every hull containing a layered or molecular phase,
  the mixing problem that section 1.2 describes for +U. A flat method has no
  such boundary.
- **What leaves the standard.** The BMD van der Waals rule (CrystalNN +
  Larsen, 0D/2D triggers, `IVDW = 12`), D3(BJ) and the r2SCAN D3(BJ)
  damping parameters, which had not been verified against Ehlert et al.
  (2021). The method key `d3_bj_r2scan` (added as pending by PR 2, #116) is
  retired in PR 4, and the pending citation `ehlert2021_r2scan_d4` is
  removed. The question of whether VASP 6.4.1 honours `VDW_S8`/`VDW_A1`/
  `VDW_A2` with r2SCAN, and whether POWER's VASP has the DFT-D4 library, is
  moot; V0 no longer tests D3.
- **The PBE standard 2 is unchanged.** Its D3(BJ) rule stays for PBE runs
  and history.
- **The limitation is stated, not corrected:** section 4.4, limitation (ii).
- **Any future dispersion treatment** would be a new standard version
  applied to every calculation, never an option.

### 4.3 SOC, spin and starting moments: unchanged

- Always-on spin (`spin.always_on`, policy v8), MP high-spin ferromagnetic
  starting moments from `MPRelaxSet` (`methodology.md` section 6): unchanged.
  MP's r2SCAN sets use the same `MAGMOM` table.
- SOC trigger and stages: unchanged. r2SCAN with `LSORBIT` is **not
  documented** on the VASP wiki METAGGA page (neither allowed nor
  forbidden), so it is a validation item (Au with SOC, section 7). If VASP
  6.4.1 refuses or misbehaves, SOC statics would need a decision before the
  switch.
- `GGA_COMPAT = False` is already set on SOC stages and is MP24's value.

### 4.4 Known r2SCAN limits for the Methods text

To be stated in the Methods output and on the website, each with a
citation (all pending verification, section 6):

- **Transition-metal oxides.** r2SCAN reduces but does not remove
  self-interaction error; for several TM oxides it still misplaces
  oxidation energetics or gaps. Swathilakshmi, Devi and Sai Gautam,
  J. Chem. Theory Comput. 19, 4202 (2023), doi:10.1021/acs.jctc.3c00030;
  for SCAN, Sai Gautam and Carter, Phys. Rev. Materials 2, 095401 (2018),
  doi:10.1103/PhysRevMaterials.2.095401.
- **Itinerant magnets.** SCAN overestimates the moments and magnetic
  energies of itinerant ferromagnets such as Fe (Fu and Singh, Phys. Rev.
  Lett. 121, 207201 (2018), doi:10.1103/PhysRevLett.121.207201); r2SCAN is
  reported to share the tendency (Mejía-Rodríguez and Trickey, Phys. Rev. B
  102, 121109 (2020), doi:10.1103/PhysRevB.102.121109; Crossref lists a
  correction to this article, to be read before citing). The exact claim
  each paper supports must be read from the paper, not from this summary.
- **Thermodynamic stability benchmark.** Kothakonda et al., ACS Mater. Au 3,
  102 (2023), doi:10.1021/acsmaterialsau.2c00059 (r2SCAN with and without a
  vdW correction): candidate reference for what r2SCAN formation energies
  can and cannot be trusted for.

No BMD number is claimed for these limits until BMD's own validation runs
(section 7) measure them.

*Amendment, 27 Dec 2026.* Two limitations are stated in the Methods text
and on the website, and are **not corrected** by any setting:

- **(i) Residual self-interaction error for localised d and f states**
  under r2SCAN without U: band gaps, magnetic moments and redox energies of
  correlated oxides, and now also the explicit 4f shell of the `_h`
  lanthanides (section 2.6). Supported by the transition-metal-oxide
  references above (Sai Gautam and Carter 2018; Swathilakshmi et al. 2023;
  Kothakonda et al. 2023). V0 measures it on NiO (AFM-II) and/or MnO
  (section 7).
- **(ii) No long-range dispersion.** Layered and molecular solids are
  underbound: interlayer spacings come out too large and binding too weak.
  The r2SCAN+rVV10 and r2SCAN-D4 literature may be named as context only,
  with no claim made for BMD.

### 4.5 Custodian and `KPAR` (amendment, 27 Dec 2026)

- **Custodian.** The r2SCAN standard runs atomate2 0.1.5's default
  handlers (`atomate2/vasp/run.py`, `DEFAULT_HANDLERS`), including
  `LargeSigmaHandler`, `IncorrectSmearingHandler` and
  `KspacingMetalHandler`. The last resets `KSPACING` to 0.22 when a run
  set up for a gapped material turns out metallic; it is part of how MP24
  keeps the gap-dependent mesh safe. `FrozenJobErrorHandler` stays excluded
  (`backend/calculations/custodian_policy.py`): that is an operational
  choice on POWER, not a setting of the method. BMD's present exclusion of
  `LargeSigmaHandler` from relaxations does not carry over to the r2SCAN
  standard; the phonon exclusion stays with the PBE phonon exception.
  *Amended 1 Jan 2027 (signed, section 13.1):* the exclusion stays with
  the phonon exception, which becomes PBEsol; today the code keys "no
  exclusion" on the theory `pbesol`, and that must change.
  Custodian's `tet` correction is the case described in section 2.7: the
  run record must show it.
- **`KPAR = 1` in the static.** `MP24StaticMaker` sets `LELF = True`, which
  forces `KPAR = 1`. ELF is an output and changes no energy, but the static
  runs slower in POWER's multi-node jobs. Accepted as part of "unmodified",
  unless V0 shows a large cost, in which case it comes back to Lee.

## 5. Phase diagrams

- Every member, the BMD target and every MP-selected phase, gets one
  r2SCAN static at BMD settings: recipe `bmd_compute.phase_diagram_static/2`
  (spin-polarised, no dispersion; *amended:* `MP24StaticMaker` unmodified,
  680 eV, gap-dependent `KSPACING`, tetrahedron). No mixing of
  functionals, no correction scheme, raw energies, as now.
- **Geometries.** The BMD target is the r2SCAN-relaxed structure. MP phases
  are taken as served. Recommended (question 10): when MP serves an
  r2SCAN-relaxed structure for a material, use that one and record it, so
  every geometry on the hull is at or near an r2SCAN minimum; otherwise the
  MP GGA(+U) structure, as now. Provenance already records MP's calc type.
- **Compatibility check** (`phase_diagram/compatibility.py`):
  - functional: `METAGGA = R2SCAN`, `GGA` unset or `--`, no `LHFCALC`
    (today: plain PBE required); PBE statics are then excluded with the
    reason "functional is not r2SCAN (earlier BMD standard)";
  - required recipe policy `/2`;
  - **any `LDAU = True` is a refusal of that run** ("r2SCAN standard runs
    carry no +U"); the majority-U logic is deleted, because no valid run can
    differ in U;
  - POTCAR per element: the one-POTCAR-per-element check stays (it would
    catch a mixed P1/P2 history);
  - k-point rule, spin and convergence checks: unchanged in kind; the
    k-point check follows MP24's gap-dependent `KSPACING` (amendment).
- **Reuse:** statics are reused only within recipe `/2`. PBE statics are
  never reused into an r2SCAN hull.
- **Gas-element label.** The current label says "PBE O2 overbinding". It
  must be rewritten for r2SCAN; any statement about r2SCAN's O2 binding
  needs its own citation. Until one is verified, the label states only the
  facts (r2SCAN single points, no corrections, experimental solid references
  at MP geometries).
- **Level of theory line:** "Spin-polarised r2SCAN single points on
  BMD r2SCAN-relaxed or MP-relaxed geometries." (*Amended:* no D3.)

## 6. Methods and citations

Every method citation is centralised in `publication_methods/`
(`citations.json`, `citations.lock.json`, `registry.py`, `render.py`), and
`render.py` already detects `METAGGA = R2SCAN` and names "the r²SCAN
meta-generalised-gradient approximation" (method key `r2scan` →
`furness2020_r2scan`). So the functional sentence works today; what changes
is the rest.

| Entry | Status now | Action | Used for |
| --- | --- | --- | --- |
| `furness2020_r2scan` | verified | none | functional |
| `kingsbury2022_r2scan_workflow` (Phys. Rev. Materials 6, 013801, doi:10.1103/PhysRevMaterials.6.013801) | absent | add as **pending** | MP r2SCAN workflow and input set |
| `kingsbury2022_mixing` (npj Comput. Mater. 8, 195, doi:10.1038/s41524-022-00881-w) | absent | add as pending; cite only where the Methods explains why BMD does *not* mix | phase-diagram Methods |
| `ehlert2021_r2scan_d4` (J. Chem. Phys. 154, 061101, doi:10.1063/5.0041008) | pending (PR 2, #116) | *amended 27 Dec 2026:* **removed in PR 4**; no dispersion in the r2SCAN standard (4.2) | — |
| `ning2022_r2scan_rvv10` (doi:10.1103/PhysRevB.106.075422) | absent | *amended:* not added; no dispersion option | — |
| `wisesa2016_kspacing` (doi:10.1103/PhysRevB.93.155109) | absent | *amended:* the standard now uses MP's gap-dependent `KSPACING`, so add as pending in PR 4 if the Methods text describes the rule | gap-dependent k-points |
| limitation references of 4.4 | absent | add as pending | limitations paragraph |
| `dudarev1998_dftu` | verified | stays (Custom PBE+U and history) | — |

Rule changes in `citations.json` `methods`:

- new method key `d3_bj_r2scan` ("DFT-D3(BJ) with r2SCAN damping
  parameters") citing `grimme2010_d3`, `grimme2011_d3bj`,
  `ehlert2021_r2scan_d4`; `render.py` chooses it when the run's functional
  is r2SCAN and `IVDW = 12`, and refuses to render a D3 sentence if the
  recorded `VDW_*` values differ from the registered ones. *Amended
  27 Dec 2026:* added by PR 2 (#116) and **retired in PR 4**, since the
  r2SCAN standard has no dispersion;
- new method key `mp_r2scan_input_set` citing
  `kingsbury2022_r2scan_workflow`, gated on the recorded
  `BMD_STANDARD_VERSION` 3 and the pinned pymatgen-core version (as the
  `electronic_kpath` rule is gated);
- the DFT+U sentence is rendered only for runs that carry `LDAU`.

Bibliographic metadata of every new entry above was checked against
Crossref on 26 Dec 2026. Each still starts as **pending** and is verified
against the publisher page by the implementing PR, per the registry policy.
Pending entries are never rendered.

## 7. Validation campaign, before the switch

Nothing in this section is submitted by an agent. Every sbatch is shown to
Lee with its core-hour estimate and needs his explicit approval. Results are
BMD's own runs; MP's r2SCAN data (database v2022.10.28 onwards) and
experiment are used for comparison only.

| Step | Systems | What it shows | Pass criterion (proposed) |
| --- | --- | --- | --- |
| V0 smoke | Si static; Au static with SOC (*amended:* the 2D/0D D3 run is dropped) | VASP 6.4.1 accepts the unmodified MP24 jobs (`METAGGA = R2SCAN`, `LMIXTAU`, `ENAUG`, `KSPACING`) and `LSORBIT`; measured cost per SCF step vs PBE, and the cost of `KPAR = 1` in the static (4.5) | OUTCAR shows r2SCAN and the MP24 values, converged SCF; SOC run converges |
| V0 Au/Cu mesh check (amended) | Au (fcc), Cu (fcc) | the Au scatter diagnosis (Gaussian smearing on a coarse mesh) under MP24: relaxed lattice parameter and static energy at −10 % `KSPACING` and at the standard 0.22 Å⁻¹. *Amended 1 Jan 2027 (Lee Burton): MP24's Custodian `KspacingMetalHandler` reruns a metal coarser than 0.22 at 0.22 and stays on everywhere ("so dont let it be coarser than that ever then, not just for validation", for metals), which rules out the +10 % side; insulators keep MP24's gap-dependent `KSPACING`.* | lattice parameter moves by at most about 0.002 Å and energy by at most about 1 meV/atom; any scatter is reported as a finding about MP24, not fixed by an override |
| V0 small-mesh tetrahedron (amended) | one large cell whose gap gives `KSPACING` 0.44–0.5 and fewer than 4 k-points | section 2.7: VASP stops under `ISMEAR = -5`, and Custodian's `tet` correction reruns with Gaussian 0.05; a `DENTET` warning instead gets a denser mesh first (section 2.7) | what happens is recorded and the run record shows the correction; the outcome comes back to Lee |
| V0 correlated oxide (amended) | NiO (AFM-II) and/or MnO | limitation (i) of 4.4: residual self-interaction error without U | band gap, moment and lattice parameter reported vs experiment; documented, not "passed" |
| V1 references | Au (fcc), Si (diamond), MgO (rock salt) | full Relaxed Energy at the new standard; 1- vs 2-atom cell energy agreement (the 16 Dec static criterion) | cell agreement ≤ 0.5 meV/atom as for PBE; lattice constants vs experiment and MP r2SCAN reported |
| V2 Li–O hull | Li, Li2O, Li2O2, (LiO2, O2 solid) | a no-U hull: PBE vs r2SCAN, same pipeline | hull builds; Li2O, Li2O2 stable or as MP r2SCAN reports; formation energies reported vs experiment |
| V3 Fe–O hull | bcc Fe, FeO, Fe3O4, Fe2O3, O2 solid | the case PBE(+U) gets wrong today | hull builds with all endpoints; ordering vs experiment and MP r2SCAN reported |
| V4 Fe metal | bcc Fe | the itinerant-moment limit (4.4) | moment reported vs experiment (2.2 μB) and MP; documented, not "passed" |
| V5 phonons (optional) | Si, Au | r2SCAN phonon noise (section 3) | no imaginary modes at Γ beyond the acoustic-sum tolerance |
| V6 search (optional) | Si or Au USPEX with PBEsol steps 1–3 and the MP24 step 4/5 | the ladder runs at the new standard; *amended:* the screening cost of the MP24 POTCARs (2.6) | finalists reproduce the known ground state; cost per screening structure reported |
| V7 CuAu-1 (planned, r2SCAN only) | fcc Cu, Cu3Au, CuAu, CuAu3, fcc Au: five BMD Compute calculations (Relaxed Energy) | the first released BMD formation energies for Cu–Au | formation energies per atom of Cu3Au, CuAu and CuAu3 against fcc Cu and fcc Au reported, with their signs and ordering, beside Wei, Mbaye, Ferreira and Zunger, Phys. Rev. B 36, 4163 (1987) (bmd-lean data source D-WEI1987; itself a computed data set, used for comparison only) |

Comparisons recorded per material: total energy per atom vs cell size,
lattice parameters, formation energies, magnetic moments, and the same
quantities from MP r2SCAN (comparison only).

**Core-hours (estimates; to be replaced by the planner's automatic estimate
shown before each approval).** Assumption: an r2SCAN calculation costs
about 2–3× the same PBE calculation (more expensive SCF steps, often more of
them); V0 measures the actual factor before anything larger is asked for.
Anchor: a recent PBE Au SOC static used about 15 core-hours
(`v5-soc-rerun-14` note).

| Step | Rough estimate |
| --- | --- |
| V0 | 10–50 core-hours |
| V1 | 100–300 |
| V2 (≈ 5–10 phases) | 200–800 |
| V3 (≈ 10–20 phases incl. Fe3O4, Fe2O3 cells) | 1,000–4,000 |
| V4 | inside V1/V3 |
| V5 | 200–1,000 |
| V6 | depends on the search size; ask separately |
| V7 CuAu-1 | 50–300 |

Order: V0 alone first; then V1; then V2 and V3. Each step is a separate
approval.

*Single switch, 27 Dec 2026 (section 8.1):* V0 runs straight after Lee
deploys v2.0.0, and **must be finished before students return on
11 January 2027** (Lee Burton: "students return on 11 January"). v1.11.0
is the rollback. The post-switch testing is done by the supervising agent
session, which proposes each set of VASP runs (V0 first) with core-hour
estimates for Lee's separate approval.

**CuAu-1** (V7) was set aside from the PBE service and moved to this
campaign by Lee Burton on 26 Dec 2026: "set them aside please bring them back
for the r2scan". It runs only under the r2SCAN standard; there are no PBE runs
of it. It needs the r2SCAN implementation (section 10, PR 4) and, like every
step, Lee's approval for each sbatch.

## 8. Versioning and in-flight work

### 8.1 Versions: one switch, released as v2.0.0

*Decided by Lee Burton, 27 Dec 2026.* He rejected a selectable standard:
"if i understand i dont approve. one of the core features of bmd-compute is
simplicity for the reader providing multiple options with unhelpful names
like "standard 3" is against that principle. i want everything switched over
now on the holiday break". Then, answering the terms below: "Yes, switch
over".

- **One switch, no option.** The BMD standard becomes MP24 r2SCAN,
  unmodified, with the signed exceptions (section 3). There is no flag, no
  selectable standard and no second set of policy versions. The version
  number `BMD_STANDARD_VERSION = 3` is recorded for provenance only; no
  reader-facing text calls it "standard 3".
- **Nothing stays on the old method** except the signed exceptions: phonons
  (PBE, `_h` lanthanide compounds refused) and PBE DOS and band structure
  (Custom only). *Amended 1 Jan 2027 (signed, section 13):* both become
  PBEsol; no new calculation runs PBE.
- **Release v2.0.0** (Lee Burton, 27 Dec 2026: "Use v2.0.0") carries
  PRs 4–8 together (section 10). The live
  release before it, **v1.11.0** (feb3628), is the rollback.

| Identifier | v1.11.0 | v2.0.0 |
| --- | --- | --- |
| `bmd_compute.bmd_standard` | 2 | **3**, recorded only: atomate2 0.1.5 `MP24DoubleRelaxStaticMaker` unmodified; MP24 POTCARs; +U and dispersion removed |
| `bmd_compute.static_energy_cutoff` | 1 (620 floor) | no longer reached by a Desired Output (fixed 680 eV, MP24) |
| `bmd_compute.geometry_relaxation` | 1 | used only by the PBE phonon exception |
| `bmd_compute.geometry_convergence` | 1 | dropped (section 2.7) |
| method considerations | 8 | 9 (+U raised only on plans with a PBE Geometry Optimisation or Static Energy stage; dispersion raised on every plan, shown as the stated limitation when the plan has no PBE stage) |
| `bmd_compute.dft_u` | 1 | 1; automatic +U placement reached by no v2.0.0 Desired Output (phonons refuse such structures); the advisory on Custom PBE plans and explicit Custom PBE+U remain |
| `bmd_compute.phase_diagram_static` | 1 | 2 (`MP24StaticMaker`) |
| `bmd_compute.static_kpoints`, `static_smearing` | 1, 2 | used only by the Custom PBE DOS and band structure |
| `bmd_compute.vasp` (Custodian) | 1 | 2 (atomate2's defaults less `FrozenJobErrorHandler`, section 4.5) |
| automatic resources | 3 | 4 (`KSPACING` meshes counted at 0.22) |
| search INCAR policy | 5 | 6 (steps 1–3 PBEsol, step 4 MP24Relax, step 5 MP24Static, no D3) |
| search admission | 4 | 5 |
| phonon workflow | 2 | 3 (PBE pinned, MP24 POTCARs, `_h` lanthanide compounds refused) |
| POTCAR metadata | `potcar_enmax_PBE_64.json` | `potcar_enmax_PBE_64_mp24.json` for everything except the Custom PBE DOS and band structure (PR 3, #117) |

Consequences:

- **Digests move.** Every calculation plan digest, every search plan digest
  and the runtime package digest change.
- **Pinned values in tests move, with history.** A test that rebuilds an old
  plan or package (the v1.3.1 search pins, the USPEX kit tests, the package
  pins) gets the new value and a history note naming the release whose code
  reproduces the old one: v1.11.0. No pinned value is changed silently.
- **No stored record of a finished run is rewritten**: run records, the
  run-record fixtures and evidence tables stay as they are. Past results
  stay traceable through their recorded digests and the release tag; the
  v2.0.0 code still reads them but does not rebuild them.
- PBE and r2SCAN energies are never compared or placed on one hull
  (section 5's check).
- `tests/test_bmd_standard.py` golden files are regenerated deliberately,
  with a reviewed diff.
- **Validation after deployment.** Lee deploys v2.0.0 over the break and
  V0 runs straight after, each sbatch approved separately. **V0 must be
  finished before students return on 11 January 2027.** If V0 shows a
  blocking failure, Lee redeploys v1.11.0; plans and runs made under
  v2.0.0 keep their recorded digests.
- Only Lee merges, tags, releases and deploys.

### 8.2 In-flight PBE work (each one Lee's call)

| Item | State | Options |
| --- | --- | --- |
| Li2O SLURM job 24531193 | pending | (a) keep: completes as a PBE record and becomes the PBE baseline for V2; (b) hold until the switch decision; (c) cancel and re-plan under the new standard |
| MgO SLURM job 24456432 | pending | same three options; a PBE MgO result is also the PBE baseline for V1 |
| USPEX Au V5 validation | in progress | (a) finish under PBE as validation of the search *machinery* (Au has no +U, so the U problem does not touch it); re-run only the finalist statics under r2SCAN later; (b) stop and restart under INCAR policy 6 |
| First "Li–O hull (BMD)" data release | planned | (a) release as PBE, labelled `BMD_STANDARD_VERSION` 2 (Li–O has no +U, so it is not affected by section 1.2); (b) hold so that the first BMD data release is on the r2SCAN standard, using V2 |

Recommendations, for Lee to accept or not: keep both pending jobs if they
serve as PBE baselines (cheap, and the comparison is part of V1/V2); finish
Au V5 under PBE; **hold the Li–O release** so that BMD's first public data
are not on a standard already being replaced. An agent cancels, holds or
releases nothing.

## 9. Interim stopgaps on the live PBE service

Both can ship before the switch in one small PR, and both stay correct after
it (for history).

1. **Refuse mixed-U hulls.** In `select_hull_runs`, when the runs
   containing an element disagree on U, refuse the whole hull instead of
   dropping the minority: status `mixed_dft_u`, message "This diagram would
   combine GGA and GGA+U energies for ⟨element⟩ (U = ⟨values⟩ eV). BMD does
   not mix them and applies no correction scheme, so no hull is built. The
   r2SCAN standard (in preparation) removes this limitation." Nothing is
   silently excluded. The POTCAR-disagreement case gets the same treatment.
   Files: `phase_diagram/compatibility.py`, `phase_diagram/hull.py` (status),
   `phase_diagram/service.py` and `page.py` (message), `tests/test_phase_diagram.py`.
   No `backend/` change, so the runtime digest is unchanged.
2. **Honest U wording** in the Methods output and `methodology.md`: "The U
   values are the Materials Project GGA+U values (pymatgen-core 2026.7.16
   `MPRelaxSet.yaml`), fitted by the Materials Project with its own PAW
   datasets; here they are used with the PAW datasets listed above." This is
   the open question 3 of `methods-gaps-spec.md`; answering it here unblocks
   that spec's gap 3. Files: `publication_methods/render.py`,
   `docs/methodology.md` section 2, `docs/methods.md`, the matching test.

## 10. Implementation plan

Each PR is small and separately testable; none submits anything to POWER.

1. **Stopgaps** (section 9). Files above.
2. **Citations, pending** (section 6): `publication_methods/citations.json`,
   `citations.lock.json`, `registry.py`/`render.py` method keys
   (`d3_bj_r2scan`, `mp_r2scan_input_set`), tests in
   `tests/test_publication_methods*.py`. No rendering change for PBE runs.
3. **POTCAR metadata** (P2 adopted): read the MP24 datasets' header values
   from POWER. This is read-only and needs Lee's approval. Tests go in
   `tests/test_geometry_relaxation_protocol.py`. The POTCAR-choice table
   moves to PR 4, where the standard reads it.
   *Done 27 Dec 2026:* read on POWER with Lee's approval ("Approve
   command 2").
   - The run covered 123 datasets, the atomate2 and MP24 choices together,
     with metadata digest `sha256:b6aa0f30…a695af`. The 97 existing entries
     were unchanged: same TITEL, ENMAX, SHA-256 and library paths.
   - **One file per symbol set.** Every plan records the digest of the
     whole metadata file it read (`geometry_relaxation.py`, the cutoff
     record). Adding the MP24 datasets to `potcar_enmax_PBE_64.json` would
     therefore move every rebuilt PBE plan's digest, including the pinned
     v1.3.1 and USPEX kit plans.
     - `potcar_enmax_PBE_64.json` stays byte-identical. It is the atomate2
       set, read by the PBE standard.
     - The MP24 set goes in `potcar_enmax_PBE_64_mp24.json`: 97 datasets
       selected unchanged from the run, digest `sha256:fe90f30c…f032e8`.
       The 71 datasets shared with the PBE file are identical in both. PR 4
       reads this file for the r2SCAN standard.
     - The builder takes `--symbol-set {atomate2,mp24}`.
   - The highest new ENMAX is 429.583 eV (`Er_h`). The highest overall is
     still 499.034 eV (`Li_sv`).
*Single switch, decided by Lee Burton on 27 Dec 2026 (section 8.1).* PRs 4–8
are no longer a flag followed by a default switch. They are one switch,
split into reviewable PRs that merge in order to `main` and end in the
**v2.0.0** tag. Until the tag, `main` is between methods and is not
deployed; the live service stays on v1.11.0. Each PR's scope goes to the
supervisor before coding; only Lee merges, tags and deploys.

4a. **Spec: single switch** (docs only): this section and section 8.1.
4b. **Record Custodian corrections and executed values**: every stage's
    `custodian.json` corrections (`tet`, `KspacingMetalHandler`,
    `LargeSigma`, ...) and the executed `KSPACING`, `ISMEAR`, `SIGMA` and
    `ENCUT`, in the run record and on the result page (section 2.7).
4. **The switch**: the three MP24 makers built unmodified (BMD sets only the
   job name, the handlers and `NCORE`; MP24's `KPAR = 1` in the static
   stays); `bmd_standard.py` (version 3, recorded only); Relaxed Energy,
   Relaxed structure and Energy only on MP24; the MP24 POTCAR file; +U and
   dispersion no longer raised (method considerations 9); Custodian policy 2;
   automatic resources 4 (`KSPACING` meshes); the SOC treatment kept.
5. **Phase diagram**: `phase_diagram_static/2` (`MP24StaticMaker`), the
   r2SCAN-only compatibility check with the +U refusal, MP r2SCAN geometries
   preferred (question 10), the gas-element label.
6. **USPEX**: INCAR policy 6 outright (steps 1–2 the USPEX manual's
   screening settings in PBEsol, step 3 MP24's PBEsol pre-relax, step 4
   MP24Relax, step 5 MP24Static without output-only flags, no D3, MP24
   POTCARs; Custodian's `tet`, `dentet` and `KspacingMetalHandler`
   reproduced by the launcher; decisions Q-D1 to Q-D4, section 11),
   admission 5, finalists. (The USPEX execution kit was frozen to v1.11.0
   in PR 4: D2, section 11.) A design note comes first: USPEX writes KPOINTS
   from `KresolStart`, and VASP ignores `KSPACING` when a KPOINTS file is
   present, so the launch bridge must apply MP24's gap-dependent mesh per
   candidate.
7. **HSE06, phonons, website, Methods text**: HSE06 DOS and band structure
   on the MP24 geometry; phonon workflow 3 (PBE, MP24 POTCARs, `_h`
   lanthanide compounds refused); the website and Methods wording of
   section 2.5 (a); `d3_bj_r2scan` retired, `ehlert2021_r2scan_d4` removed,
   the two section 4.4 limitations as pending text; README, ROADMAP and the
   architecture documents.
8. **V0 tools**, kept out of the reader's way: per-site starting magnetic
   moments as a plain structure-input field (Machine API and website),
   recorded in the plan, for NiO and MnO AFM-II; and validation-only plans
   for the Au/Cu `KSPACING` check (−10 % and the standard 0.22; Lee Burton, 1 Jan 2027), recorded as "not the BMD standard",
   never offered on the website and never shown as BMD results.

Then Lee tags **v2.0.0** and deploys it, and V0 runs straight after, each
sbatch approved separately. V0 must be finished before students return on
11 January 2027.
v1.11.0 is the rollback.

PRs 1–3 are merged (#114, #116, #117), and the amendment is merged (#119).

## 11. Questions for Lee

Each question has a recommendation, which is the agent's.

**Decided (Lee Burton, 26 Dec 2026): every recommendation below is accepted
as it stands** ("i agree with all of them", answering a summary of this
section that asked whether he accepted the 14 recommendations).

**Amendment (Lee Burton, 27 Dec 2026): "Sign off as recommended"**,
answering "Do you sign off the amendment as recommended?". The signed
recommendations:
- **Standard:** atomate2 0.1.5 `MP24DoubleRelaxStaticMaker`, unmodified
  (section 2.3).
- **Dropped BMD steps:** dropped, with the losses stated (section 2.7),
  including the small-mesh tetrahedron risk, to be checked in V0.
  *Correction accepted 27 Dec 2026:* the signed text said VASP stops;
  under atomate2's default handlers Custodian's `VaspErrorHandler` catches
  the `tet` error and reruns with `ISMEAR = 0`, `SIGMA = 0.05`. V0 checks
  the case and the run record must show it. Lee Burton: "Accept the
  correction", answering "Do you accept #119's correction to the signed
  text?" (section 2.7).
- **Dispersion:** one flat method, no D3, D4 or rVV10 option;
  `d3_bj_r2scan` retired and `ehlert2021_r2scan_d4` removed (section 4.2).
- **Limitations** stated in the Methods text, not corrected: residual
  self-interaction error for d and f states, including the `_h` 4f; no
  long-range dispersion. V0 adds NiO (AFM-II) and/or MnO (sections 4.4,
  7). Each V0 sbatch still needs Lee's separate approval.
- **`KPAR = 1`** in the static (forced by `LELF`): accepted unless V0 shows
  a large cost (section 4.5).
- **Custodian:** atomate2's defaults, `KspacingMetalHandler` included;
  `FrozenJobErrorHandler` stays excluded as an operational choice on POWER
  (section 4.5).
- **Exceptions** (section 3): phonons stay wholly PBE, and phonons of
  lanthanide compounds with `_h` POTCARs are refused; USPEX steps 1–3
  PBEsol without U; step 4 `MP24RelaxMaker` without the PBEsol pre-relax;
  step 5 `MP24StaticMaker`, gap-dependent `KSPACING` replacing
  `KresolStart` 0.020; HSE06 stays on the r2SCAN geometry; PBE DOS and band
  structure stay Custom only.
- **POTCARs:** `potcar_enmax_PBE_64_mp24.json` throughout the r2SCAN
  standard (pre-relax, USPEX steps 1–5, phonons); PBE DOS and band
  structure stay on `potcar_enmax_PBE_64.json`; the screening cost is
  measured in a validation search (section 2.6).
- **V0** also includes the Au/Cu `KSPACING` check (about 0.002 Å and
  1 meV/atom between −10 % and the standard 0.22; the +10 % side is ruled out
  by MP24's `KspacingMetalHandler`, Lee Burton, 1 Jan 2027); any scatter is reported as a finding about
  MP24, not fixed by an override (section 7).
- **Corrections:** §2.4 (Γ-centred `KSPACING` meshes), the §2.3 table
  (MP24 values), the §2.5 (a) wording.

Questions 1 and 4–8 below are superseded by the amendment, and question 9
is amended; each is marked.

**Single switch (Lee Burton, 27 Dec 2026).** He rejected a selectable
standard ("if i understand i dont approve. one of the core features of
bmd-compute is simplicity for the reader providing multiple options with
unhelpful names like "standard 3" is against that principle. i want
everything switched over now on the holiday break") and accepted these terms
with "Yes, switch over":
1. one switch, no flag and no selectable standard; the version number is
   recorded for provenance only;
2. pinned values in tests that rebuild old plans move, each with a history
   note naming v1.11.0; no stored record of a finished run is rewritten;
3. V0 runs straight after deployment, each sbatch approved separately, and is
   finished before students return; v1.11.0 is the rollback;
4. release v2.0.0 carries PRs 4–7 and the Methods-text changes (PR 8, the
   V0 tools, added since);
5. V0 tools kept out of the reader's way (starting moments; validation-only
   `KSPACING` plans);
6. `NCORE` only; the SOC treatment kept, with r2SCAN + `LSORBIT` and `LELF`
   with SOC as V0 checks.

**Two decisions on the switch (Lee Burton, 27 Dec 2026).** "i approve. the
bmd-compute interface itself precludes high-throughput calculations so the
additional expense in the method isnt nice but is better implemented there."
- **D1, Custom PBE.** A Custom workflow may contain PBE relaxation or static
  stages only as the precursor of a PBE DOS or band structure. A Custom
  workflow that ends in a PBE relaxation or static is refused, because its
  result would be an old-method energy or structure.
- **D2, the USPEX execution kit**
  (`reference/uspex_pilot/staging_validation/`). It is frozen to v1.11.0:
  on v2.0.0 it refuses to run, with a message that it reproduces the
  v1.11.0 acceptance search and must be run from the v1.11.0 tag. (Landed
  in PR 4, before the search moves in PR 6.) Its
  evidence tables are records of finished runs and are not rewritten. A new
  r2SCAN acceptance search is V6, with its own approval.
- **Cost.** The extra cost of the MP24 method (r2SCAN, the `_pv`/`_sv`/`_h`
  POTCARs, the pre-relax) is accepted, because BMD Compute is not a
  high-throughput interface.

**Four decisions on the USPEX ladder, PR 6 (Lee Burton, 27 Dec 2026),**
answering the PR 6 design note's questions. His choices, verbatim:
- **Q-D1, steps 1–3:** "Cheap 1–2, MP24 3 (Recommended)". Steps 1–2 keep
  the USPEX manual's screening settings, in PBEsol on the MP24 POTCARs;
  step 3 is exactly MP24's PBEsol pre-relax (`MP24PreRelaxMaker`'s
  settings, `KSPACING` 0.22).
- **Q-D2, Custodian's mesh corrections inside a search:** "Reproduce both
  (Recommended)". No Custodian runs inside a search, so the launcher
  reproduces the `tet` correction (`ISMEAR = 0`, `SIGMA = 0.05`) and
  `KspacingMetalHandler` (rerun at `KSPACING` 0.22 when a step above 0.22
  comes out metallic), each recorded in the candidate's evidence. `tet` is
  applied reactively: the launcher detects VASP's own error in the run's
  output and reruns once, because VASP counts irreducible k-points and a
  count from the full mesh before the run would miss cases. Both runs are
  archived. `LargeSigmaHandler` is not reproduced for the step-3 and
  step-4 relaxations, and the docs say so.
- **Q-D3, step 5:** "Drop them (Recommended)". The step-5 ranking drops
  MP24's output-only flags (`LELF` and the rest of
  `OUTPUT_ONLY_STATIC_KEYS`), so `KPAR` stays at 4; energies are
  unchanged.
- **Q-D4, Custodian's `dentet` correction:** "Yes, reproduce it". The
  launcher also reproduces `dentet` exactly as custodian 2025.12.14 does
  (a denser `KSPACING` first, through custodian's own
  `increase_k_point_density`, at most twice for fewer than 50 sites, then
  `ISMEAR = 0`, `SIGMA = 0.05`), on the same rerun path as `tet` and
  `KspacingMetalHandler`, recorded in the evidence. Section 2.7 now
  describes `dentet` too, because ordinary r2SCAN statics get it through
  atomate2's default handlers.

1. **Wording of the standard.** (a) "MP r2SCAN input set (`MP24RelaxSet`),
   applied consistently, with BMD's stricter convergence settings where they
   differ", (b) "consistently applied MP r2SCAN settings" with a table, or
   (c) "BMD r2SCAN standard based on MP's set"?
   *Recommend:* (a). It is literally true (with question 3 = P2) and says
   where BMD is stricter.
   *Superseded 27 Dec 2026:* (a) in its amended wording, section 2.5.
2. **Which MP set.** `MP24RelaxSet` (PBE_64, MP's 2023-24 benchmark set) or
   `MPScanRelaxSet` (PBE_54, MP's database set)?
   *Recommend:* MP24, because BMD already uses PBE_64; MP database data stay
   comparison only.
3. **POTCAR choices.** Keep atomate2's (P1), adopt MP24's on PBE_64 (P2) or
   MPScan's on PBE_54 (P3)?
   *Recommend:* P2. It makes the wording true and removes the 14-element
   difference; it needs one read-only POWER step.
   *Decided 27 Dec 2026:* P2 in full, covering 26 elements and including
   the ten `_h` lanthanides (section 2.6).
4. **Cutoff.** `max(680 eV, plane_wave_cutoff/1)` for every stage, replacing
   the 620 eV static floor?
   *Recommend:* yes (680 eV for every current dataset).
   *Superseded 27 Dec 2026:* fixed 680 eV, MP24; no BMD cutoff rule.
5. **Relaxation k-points and pre-relaxation.** Uniform 0.22 Å⁻¹
   (`KSPACING` convention) for every relaxation, no PBEsol pre-relaxation,
   both passes r2SCAN?
   *Recommend:* yes. Never coarser than MP, no band-gap dependence, and the
   two-pass protocol is stricter than MP's.
   *Superseded 27 Dec 2026:* MP24's gap-dependent `KSPACING` and PBEsol
   pre-relaxation, one r2SCAN relaxation (sections 2.3, 2.7).
6. **Relaxation smearing.** Keep Gaussian 0.2 eV (BMD) or take MP24's
   Gaussian 0.05 eV?
   *Recommend:* keep 0.2 eV for the first validation (V1 and V4 measure the
   geometry effect on Au and Fe), and say in the wording that relaxation
   smearing is BMD's. Reported energies come from the tetrahedron static in
   both cases.
   *Superseded 27 Dec 2026:* MP24's Gaussian 0.05 eV; V0 checks Au and Cu.
7. **Dispersion.** D3(BJ) with r2SCAN parameters (Ehlert 2021, after
   verification and a VASP 6.4.1 test), or rVV10 (MP24's option, native in
   VASP), or D4 (external library)?
   *Recommend:* D3(BJ), which keeps BMD's established D3 rule and changes
   only its parameters, provided V0 shows VASP 6.4.1 uses them; otherwise
   come back to Lee.
   *Superseded 27 Dec 2026:* no dispersion of any kind (section 4.2).
8. **USPEX ladder.** Step 4 and step 5 in r2SCAN, steps 1–3 PBE without +U?
   *Recommend:* yes. The finalist geometry must be at the standard; screening
   steps stay cheap.
   *Superseded 27 Dec 2026:* steps 1–3 PBEsol without U; step 4
   `MP24RelaxMaker` without pre-relax; step 5 `MP24StaticMaker` (section 3).
9. **Phonons.** Keep the Phonons Desired Output wholly PBE, as a declared
   exception, and test r2SCAN phonons (V5) before deciding?
   *Recommend:* yes.
   *Amended 27 Dec 2026:* yes, with the MP24 POTCARs, and phonons of
   lanthanide compounds with `_h` POTCARs refused (section 3).
10. **Phase-diagram geometries.** Prefer MP's r2SCAN-relaxed structure when
    MP serves one?
    *Recommend:* yes, recorded in provenance; otherwise as now.
11. **Stopgap.** Refuse mixed-U hulls now (section 9.1) and adopt the U
    wording (section 9.2, also methods-gaps question 3)?
    *Recommend:* yes to both, in one small PR before anything else.
12. **In-flight work.** Li2O 24531193 and MgO 24456432: keep, hold or
    cancel? Au V5: finish under PBE? Li–O release: PBE now or hold?
    *Recommend:* keep both jobs as PBE baselines; finish Au V5 under PBE;
    hold the Li–O release for r2SCAN.
13. **Validation.** Approve V0 first (estimate 10–50 core-hours, shown with
    the planner's figure before sbatch), then V1–V3 step by step?
    *Recommend:* yes, after PR 4 exists.
14. **Release number.** v2.0.0 for the switch?
    *Recommend:* yes; a functional change changes what every result means.

## 12. Noticed in passing (not part of this spec)

- pymatgen-core's `MPScanRelaxSet` and `MP24RelaxSet` docstrings give the
  r2SCAN paper's year as 2022; it is 2020 (`furness2020_r2scan`). BMD
  cites its own verified entry, so nothing in BMD is affected.
- `README.md` and `ROADMAP.md` list r2SCAN as unavailable/future; they change
  with PR 7, not before.
- *Added 1 Jan 2027.* **The automatic resource model has no memory model
  for PBEsol or r2SCAN stages.** `automatic_resources.py:549-568` falls
  back to 128 GB for any stage whose theory is not `pbe` (the live preview
  says "pbesol is not PBE: no memory model, 128 GB fallback"), so every
  v2.0.0 plan requests 128 GB, and PBEsol phonons and Custom chains would
  too after section 13. This is a known gap, not fixed by the PBEsol
  amendment: a memory model for these stages needs measured data, which
  V0 gives. It becomes its own change, with the measurements, afterwards.
- *Added 1 Jan 2027.* The front-page Phase diagram card
  (`FRONT_PAGE_CHOICES`, `main.py:183`) says "one spin-polarised PBE
  static per phase"; v2.0.0 runs one r2SCAN static per phase
  (`phase_diagram_static/2`), as the phase-diagram page says. Text only;
  fixed in the section 13 code PR.
- *Added 1 Jan 2027.* `perdew2008_pbesol` is still **pending** in
  `citations.json`, although v2.0.0 already runs PBEsol (pre-relax, USPEX
  steps 1–3). Section 13 makes PBEsol a whole workflow, so its
  verification is a condition of the code PR (section 13.5).
- *Added 1 Jan 2027.* The structure-search spec and admission store
  `theory = "pbe"` (`structure_search/spec.py:44`, `:171`;
  `admission.py:37`, `:108-110`, `:192`; `capabilities.py:71`) although
  the ladder runs PBEsol and r2SCAN. It is a label, not a setting, but a
  reader sees PBE (question A7).

## 13. Amendment, 1 Jan 2027: PBEsol as the single semi-local base

Status: **signed by Lee Burton, 1 Jan 2027** ("Signed, accept all",
answering PR #134). Questions A1–A9 (section 13.7) are accepted as
recommended. The code PR implements it. Prepared by Claude, an AI agent, from `main` at `7361499`
(the v2.0.0 tag, 73614995).

**Decision (Lee Burton, 1 Jan 2027, verbatim).** "if pbesol is being used
for uspex and normal relaxations for pre-stage i want it to be consistently
pbesol for the phonon workflow. i dont want pbe AND pbesol being used
alongside r2scan and hse06" and "lets unify the base level of theory to be
consistent. if we need pbesol then that."

**What this amends.** v2.0.0 runs three functionals for new calculations
besides HSE06: r2SCAN (the standard), PBEsol (the MP24 pre-relax and USPEX
steps 1–3) and PBE (the phonon exception and the Custom chains of decision
D1). After this amendment it runs two: r2SCAN and PBEsol, with HSE06 for
electronic structure. PBEsol is the single semi-local base level of theory.

**Two things that stay, because they are not PBE the functional.**
- *The "PBE" PAW datasets.* The POTCARs are the VASP PBE_64 library
  (`POT_PAW_PBE_64`), generated with PBE. Every functional uses them,
  r2SCAN and PBEsol included, as MP24 does. They stay.
- *HSE06.* HSE06 is built on PBE by definition (PBE exchange with a
  screened 25 % Fock term, PBE correlation; VASP `GGA = PE`, `LHFCALC`,
  `HFSCREEN = 0.2`). It is its own level of theory and stays as it is.

### 13.1 Phonons: PBEsol for the whole workflow (phonon workflow 4)

- The relaxation and the displaced-force calculations both run PBEsol
  (`GGA = PS`), always on one functional, so the force constants are taken
  at the minimum of the same Hamiltonian.
- Every other phonon setting stays as signed on 27 Dec 2026: `EDIFF`
  1e-6/1e-7, `EDIFFG` -0.01/-0.001 eV/Å (the two-pass
  `geometry_relaxation/1`), non-magnetic, reciprocal density 64/100,
  `ALGO` Fast, Gaussian 0.2 eV, the common settings of phonon workflow 3
  (ENCUT 680 eV, ENAUG 1360 eV, LORBIT 11), the MP24 POTCARs, +U
  structures refused, and compounds whose MP24 POTCAR for a lanthanide is
  an `_h` dataset refused (the 4f electrons are valence in `_h`, and a
  semi-local functional without U is as likely to give metallic 4f bands
  under PBEsol as under PBE). Custodian's `LargeSigmaHandler` stays
  excluded from the phonon relaxation and forces (one `SIGMA` per force
  set).
- `PHONON_WORKFLOW_VERSION` 3 → 4. Phonon records of versions 1–3 (PBE)
  stay readable; v2.0.0 rebuilds them.
- *Note, 1 Jan 2027:* automatic D3(BJ) no longer reaches the phonon
  workflow: section 4.2 applies to PBEsol phonons (supervisor, 1 Jan 2027,
  applying signed text; Lee informed). Section 4.2 makes the standard one
  flat method with no dispersion correction of any kind; the D3(BJ) rule
  survived only for PBE runs, which section 13.3 closes to new
  calculations, and D3(BJ) on PBEsol would be a new treatment (its own
  damping parameters and citation) that nothing signed covers. Phonons of
  layered and molecular solids therefore lose D3, and the website shows
  the dispersion limitation on their plans.
- **Precedent, checked from the primary source.** Petretto, Dwaraknath,
  P. C. Miranda, Winston, Giantomassi, van Setten, Gonze, Persson, Hautier and
  Rignanese, "High-throughput density-functional perturbation theory
  phonons for inorganic materials", Sci. Data 5, 180065 (2018),
  doi:10.1038/sdata.2018.65, read in full (PubMed Central PMC5928854,
  1 Jan 2027). Section Methods: PBEsol is used for all simulations (ABINIT,
  DFPT, PseudoDojo 0.3 norm-conserving pseudopotentials), chosen because it
  "has proven to provide accurate phonon frequencies compared to
  experimental data". Their Technical Validation compares room-temperature
  vibrational entropies of 27 compounds with experiment: mean absolute
  relative error 2.97 % with PBEsol against 4.25 % with PBE. Authors,
  volume, article number and DOI checked against the PubMed record (PMID
  29714723); nature.com itself required a login and was not read.
- **phonondb (Togo).** Togo's own repository
  (github.com/atztogo/phonondb, README, read 1 Jan 2027) says the original
  site phonondb.mtl.kyoto-u.ac.jp has closed, that the data moved to the
  NIMS Materials Data Repository (MDR), and labels the phonondb data
  "(PBEsol)". The same README says the finite-displacement forces for the
  103 compounds of A. Togo, J. Phys. Soc. Jpn. 92, 012001 (2023) were
  computed with PBEsol. That JPSJ paper could not be read here (the
  publisher returned 403), and no journal paper stating phonondb's
  functional was found. **So phonondb is a precedent, not a published
  reference**: it may be named in this spec and in `methodology.md` as
  practice, but the Methods text cites only published references
  (question A6).
- The published reference for the functional is Perdew et al., Phys. Rev.
  Lett. 100, 136406 (2008) (`perdew2008_pbesol`), pending today
  (section 13.5).
- **Validation.** One PBEsol phonon run of Si (the V5 system) after the
  code PR is deployed, its sbatch approved by Lee like every other. The
  phonondb Si dataset (mp-149, on MDR) is a comparison only, never a BMD
  result (question A8).

### 13.2 Custom chains: PBE → PBEsol

- The Custom relaxation, static, DOS and band-structure stages of decision
  D1 become PBEsol stages. D1's rule carries over unchanged: a PBEsol
  relaxation or static is allowed in Custom only as the precursor of a
  PBEsol DOS or band structure (or of phonons), and a Custom workflow
  ending in a PBEsol relaxation or static is refused. The refusal code
  `custom_pbe_stage_without_pbe_analysis` is stored in records; the code PR
  either keeps the string with new text or adds a new code and keeps the
  old one for reading (the code PR's choice, stated in it).
- **Settings.** Only the functional changes (`GGA = PS` instead of
  removing atomate2's `GGA`): the relaxation stays `geometry_relaxation/1`
  (two passes, the same relaxation the phonon exception uses), the static
  and DOS/band stay `static_kpoints/1`, `static_smearing/2` and the DOS
  smearing rules (question A2). There is then one exception relaxation,
  PBEsol `geometry_relaxation/1`, shared by phonons and Custom, beside the
  standard's own PBEsol pre-relax.
- **POTCARs.** The chains read the MP24 table
  (`potcar_enmax_PBE_64_mp24.json`, pymatgen-core 2026.7.16
  `PBE64Base.yaml`), not atomate2's (`potcar_enmax_PBE_64.json`), so that
  every new calculation uses one POTCAR per element (question A1). This
  changes the POTCAR of 26 elements for these chains (section 2.6), and
  Custom DOS of the ten `_h` lanthanides then treats the 4f electrons as
  valence.
- **HSE06 after a Custom static.** An HSE06 DOS that may follow a PBE
  static in a Custom chain follows a PBEsol static instead. HSE06's own
  settings are unchanged.
- **SOC.** SOC stays available on the Custom PBEsol static, as it was on
  the PBE static (SOC is a physical term, not an empirical correction).
- The PBE band-structure Fermi reference (`backend/results.py:341-355`,
  the preceding static's OUTCAR) applies to PBEsol band structures too.

### 13.3 PBE removed as a level of theory for new calculations

- The Level of Theory menu, Custom workflows, the Machine API and
  admission no longer offer or accept PBE (`Theory.PBE`) for a new
  calculation. A submission naming it is refused at planning with a
  message saying that PBEsol replaced PBE on 1 Jan 2027 (amendment,
  section 13) and naming the PBEsol stage to choose.
- **Records of earlier PBE runs stay readable**: `Theory.PBE` stays in the
  model for `from_dict`, legacy workflow mapping, run records, results,
  Methods rendering (`perdew1996_pbe` stays, also as HSE06's base), phase
  diagram history and the test fixtures of v1 records. No stored record is
  rewritten.
- **Explicit Custom +U and D3 on PBEsol stages: not offered** (question
  A4). They existed only on PBE stages; Lee Burton's rule of 27 Dec 2026
  ("+U and D3 are empirical corrections. upgrading the method allows for
  fewer fudges") argues against carrying them to PBEsol.
- **DFT+U advisory.** Method considerations 9 raise the DFT+U advisory
  only on plans with a PBE relaxation or static. It moves to plans with a
  Custom PBEsol relaxation or static (policy 9 → 10), because semi-local
  PBEsol gets transition-metal oxides such as NiO qualitatively wrong just
  as PBE does (question A5). v9 records stay readable.
- The structure search's stored `theory = "pbe"` label (section 12):
  question A7.

### 13.4 Website, Methods and methodology text

- The website's standard statement (`templates/index.html:2185`) becomes:
  "The declared exceptions are phonons (PBEsol) and Custom PBEsol density
  of states and band structure; HSE06 runs on the r2SCAN geometry with the
  same PAW datasets." (The rest of the sentence as now.)
- The Methods text describes a PBEsol phonon or Custom stage as the
  declared exception it is. Today `publication_methods/render.py:544-551`
  treats every `pbesol` stage as part of the r2SCAN standard ("the r2SCAN
  workflow, unmodified"); that would misdescribe PBEsol phonons. The
  `pbesol` method entry in `citations.json` ("the pre-relaxation of the
  r2SCAN standard") gets a description that covers all three uses.
- `methodology.md`: the exception table (section 2), the declared
  exceptions paragraph, the Phonons row, the Custom PBE sections and the
  k-point table move to PBEsol, with history lines naming v2.0.0 as the
  release that reproduces PBE. `phonon_workflow.md`,
  `calculation_architecture.md`, `atomate2_capabilities.md`, README and
  ROADMAP follow.
- The front-page Phase diagram card wording (section 12) is fixed in the
  same code PR.

### 13.5 Conditions, versions and identity

- **`perdew2008_pbesol` verified** against the publisher page before the
  code PR merges, moving from `pending_cite` to `cite`. Petretto 2018 is
  added as a verified entry only if Lee wants it cited (question A6).
- **Which job a PBEsol stage runs must not depend on the theory alone.**
  In v2.0.0 `Theory.PBESOL` means "the MP24 pre-relax": `implicit_job()`
  (`r2scan_standard.py:121-136`) turns any unmarked PBEsol relaxation into
  `MP24PreRelaxMaker`, and `custodian_policy.py:32`, `:110` give
  `pbesol` no handler exclusions. The code PR gives the MP24 pre-relax an
  explicit job identity (or the exception stages one), so a PBEsol phonon
  or Custom relaxation is never built as the MP24 pre-relax, and the
  standard's pre-relax is unchanged. Digests of standard plans must not
  move for this; a test pins that.
- **Versions.** Phonon workflow 3 → 4; method considerations 9 → 10;
  `BMD_STANDARD_VERSION` stays 3 (the r2SCAN standard itself is unchanged;
  `DECLARED_EXCEPTIONS` in `bmd_standard.py` changes), question A3;
  automatic resources unchanged (section 12's gap); the plan digests of
  phonon and Custom plans move; standard and search digests do not, unless
  question A7 is answered "relabel".
- **Release:** question A9.
- **In flight.** Plans already submitted under v2.0.0 finish on the
  runtime package they were submitted with. A saved PBE plan not yet
  submitted is refused after deployment, with the section 13.3 message.

### 13.6 Where PBE is reachable in v2.0.0 (for the code PR)

From a search of `main` at `7361499` (code, templates, tests, docs);
"switch" means the later code PR changes behaviour, "text" means wording
only, "keep" means it stays for reading earlier records. Line numbers are
v2.0.0's.

**Behaviour switches**
- Phonon recipe: `registry.py:428-443`; default theory of
  `protocol_relaxation_stages`, `geometry_relaxation.py:141-150`.
- Phonon force INCAR: `phonons/workflow.py:89-91` (`"GGA": None` forces
  PBE); version `:50`.
- Custom stage INCAR: `vasp_stage_definitions.py:97-101`, `:145-151`
  (`"GGA": None`); DOS/band inherit it.
- Supported stages: `theory_policy.py:38` (`PBESOL_SUPPORTED_STAGES` is
  relax only), `:99-121` (PBE purposes).
- Modifiers and placement: `registry.py:67-80`, `:216-224`, `:598-601`,
  `:700-709` (HSE06 after a static), `:1008-1045` (D1 validator),
  `:1185-1187` (+U), `:1224-1263` (D3), `:1275-1291`, `:1454-1470`
  (Level of Theory menu, `pbe_relaxation_pass_options`); implicit PBE
  defaults `models.py:84`, `:123` and recipes `registry.py:307-331`.
- Admission and capabilities: `admission.py:54-58`, `:140`, `:160`;
  `capabilities.py:255`; `dispersion.py:90`;
  `default_treatments.py:443-459`, `:515-516`, `:703`, `:748-753`.
- Considerations: `method_considerations.py:44-56`, `:515-530`.
- POTCAR table rule: `potcar_symbol_set.py:30-41`.
- PBEsol identity: `r2scan_standard.py:57`, `:121-136`;
  `geometry_relaxation.py:124-127`, `:203`, `:537-539`;
  `workflows.py:1746`, `:1847`; `generated_inputs.py:299`;
  `custodian_policy.py:32`, `:110`.
- Builders: `workflows.py:778`, `854`, `963`, `1043`, `1121`, `1235`,
  `1304`, `1351`, `1476`, `1510`, `1657` (`theory=Theory.PBE` defaults and
  hard-coded PBE in DOS/band flows).
- Results: `results.py:61-62`, `:341-355` (band Fermi reference).
- Methods: `publication_methods/render.py:544-551`; `citations.json`
  `pbesol` method and `perdew2008_pbesol`.
- Website: `main.py:502`, `:896`, `:1172-1177` (dispersion limitation
  keyed on `Theory.PBE`); `templates/index.html:3918-3925`, `:4053`,
  `:4116`, `:4149`, `:4251`, `:4284` (JS defaults to `"pbe"`).
- Resources (decision recorded in section 12, not fixed here):
  `automatic_resources.py:549-568`, `:758`.

**Text only**
- `main.py:183` (front page), `:934-936`, `:1257`, `:1364`, `:1400`;
  `templates/index.html:2185` (standard statement).
- `bmd_standard.py:16-21`, `:41-46`, `:71-75`, `:245-248`, `:323-333`
  (`DECLARED_EXCEPTIONS`); `geometry_relaxation.py:9-11`;
  `phonons/workflow.py:4`, `:37-49`, `:66-70`, `:81-84`;
  `phonons/plan.py:8`; `default_treatments.py:84-87`, `:469`, `:790-798`;
  `admission.py:52`, `:120`; `capabilities.py:301`;
  `custodian_policy.py:10-13`; `potcar_symbol_set.py:1-18`, `:85`, `:103`;
  `potcar_enmax_metadata.py:26-29`; `vasp_stage_definitions.py:290`,
  `:322`; `workflows.py:406-410`, `:466`, `:1744`, `:2013`;
  `dos_smearing.py:1-3`; `static_kpoints.py:15-17`, `:102`;
  `models.py:43-44`; `compute_api/plan_digest.py:154`;
  `compute_api/schemas.py:349`; `phase_diagram/source_run.py:10-11`;
  `structure_search/finalists.py:58`, `:78`, `search_plan.py:579`,
  `admission.py:20`, `:197`.
- Stored keys to keep with new meaning (renaming them would break
  records): `pbe_dos_reciprocal_density` (`bmd_standard.py:143-146`,
  `declared_defaults.json:57`, `:68`), `phonons_require_nonmagnetic_pbe`,
  `custom_pbe_stage_without_pbe_analysis`.

**Keep (earlier records)**
- `models.py:41` (`Theory.PBE`), `:106`, `:148`; `registry.py:116-165`,
  `:936-940`, `:1510-1512`; `run_records.py:42`;
  `phase_diagram/compatibility.py:13`, `:158-159`;
  `phase_diagram_recipe.py`; `method_considerations.py` v1–v9 paths;
  `render.py:105-131` (`functional()`, phrases);
  `search_render.py:73-76`; `perdew1996_pbe`; `theory_policy.py:40-45`
  (PBE_64 library) and `:60` (HSE06 `GGA = PE`); the v1 run-record
  fixtures.

**Tests that encode the behaviour to change** (about 1,225 PBE lines in
92 files; the ones that matter): `test_phonon_workflow.py`,
`test_phonon_end_to_end_fake.py`, `test_machine_api.py:1064-1070` (the
mutation table uses 4 as the "mutated" phonon version: move it to 5),
`test_desired_output_ui.py`, `test_bmd_standard.py` with
`fixtures/bmd_standard/generated_inputs.json` (`*/phonons`,
`*/custom_static_*_then_pbe_dos`, regenerated with a reviewed diff),
`test_potcar_symbol_set.py`, `test_r2scan_standard.py`,
`test_new_calculation_admission.py`, `test_dos_stage_chaining.py`,
`test_band_structure_stage_chaining.py`, `test_automatic_resources.py`,
`test_method_considerations*.py`, `test_automatic_dft_u.py`,
`test_dispersion_modifier.py`, `test_capabilities_contract.py`,
`test_capability_descriptions.py`, `test_geometry_relaxation_protocol.py`,
`test_generated_inputs.py`, `test_hse06_dos_workflow.py`,
`test_pbe_band_fermi_reference.py`, `test_methods.py` (new PBEsol phonon
Methods cases). No test asserts the website standard statement or the
front-page card text; the code PR adds one for each.

**Docs:** `methodology.md` (sections 2, 3, 5–7 and the k-point table),
`phonon_workflow.md`, `calculation_architecture.md`,
`atomate2_capabilities.md`, `automatic_resources.md`, `methods.md:150`,
`input_reference_contract.md`, `phonon_displacement_plan.md`,
`deployment.md:138`, `README.md:47-89`, `ROADMAP.md`.

### 13.7 Questions for Lee

Each has the agent's recommendation.

**Decided (Lee Burton, 1 Jan 2027): "Signed, accept all".** Every
recommendation A1–A9 below is accepted as it stands.

- **A1. POTCAR table of the Custom PBEsol chains.** MP24's
  (`PBE64Base.yaml`) or atomate2's (today's for Custom PBE)?
  *Recommend:* MP24's. One POTCAR per element for every new calculation is
  what the consistency rule asks; the atomate2 table then serves only to
  read and rebuild earlier records.
- **A2. Custom PBEsol settings.** Change only the functional (keep
  `geometry_relaxation/1`, `static_kpoints/1`, `static_smearing/2`), or
  run the Custom relaxation on the standard's PBEsol pre-relax settings
  (`MP24PreRelaxMaker`)?
  *Recommend:* only the functional. The Custom relaxation then matches the
  phonon relaxation exactly, so the exceptions share one relaxation, and
  the DOS/band precursors keep the tighter settings a DOS needs.
- **A3. `BMD_STANDARD_VERSION`.** Keep 3, or bump to 4 because
  `DECLARED_EXCEPTIONS` changes?
  *Recommend:* keep 3. The r2SCAN standard is unchanged; the exception
  records carry their own versions (phonon workflow 4, considerations 10,
  the stage theory `pbesol`).
- **A4. Explicit +U and D3 in Custom.** Drop them with PBE, or offer them
  on PBEsol stages?
  *Recommend:* drop them, per "+U and D3 are empirical corrections"
  (27 Dec 2026). `dudarev1998_dftu` stays for earlier records.
- **A5. DFT+U advisory.** Raise it on Custom PBEsol relaxation and static
  plans (considerations 10)?
  *Recommend:* yes; a student must not get a metallic NiO DOS without the
  advisory.
- **A6. Citing the phonon precedent.** Cite Petretto 2018 in the Methods
  phonon paragraph, or only in this spec and `methodology.md`?
  *Recommend:* spec and `methodology.md` only. The Methods text cites the
  functional (`perdew2008_pbesol`, once verified) and the codes; phonondb
  is named as practice only, since no published source stating its
  functional could be read.
- **A7. The structure search's `theory = "pbe"` label.** Relabel it (moves
  every search plan digest; admission 5 → 6) or leave it?
  *Recommend:* relabel in the same code PR. A stored PBE label on a
  PBEsol/r2SCAN search is untraceable for a reader; V6 has not run yet.
- **A8. PBEsol phonon validation.** One Si PBEsol phonon run after
  deployment, compared with phonondb's Si for comparison only?
  *Recommend:* yes, before students return on 11 January 2027 if the
  queue allows; the sbatch needs your approval as usual.
- **A9. Release number.** v2.1.0 or v3.0.0?
  *Recommend:* v3.0.0. The Machine API stops accepting `pbe`, a value it
  accepted in v2.0.0, and phonon results change functional; by the rule
  used for v2.0.0 ("a functional change changes what every result
  means"), that is a major version.
