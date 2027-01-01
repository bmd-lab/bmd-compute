# SQS generator

Open **Generate SQS** on the homepage or visit `/sqs`. The browser talks to a web-side
package in `sqs/`. Only the standalone worker, normalized parent POSCAR, settings
and batch script go to POWER. The reviewed VASP runtime package is unchanged.

## Deployment

- Install the existing Python 3.12 environment, including the Git-pinned BMD Check
  dependency described in `constraints/scientific-runtime.txt`. Install the web
  pins from `constraints/web-service.txt` under those constraints. Building ICET
  from source may require a C++ compiler.
- On POWER, set up ICET 4.0 and ASE 3.30.0 in the environment visible to the
  submitting service account on compute nodes. Set `BMD_ICET_PYTHON` on the
  web server to the absolute interpreter path. The job uses the interpreter directly.
  Submission requires this setting.
  Verify read and execute permissions as the service account. The worker checks
  its ICET version against the reviewed job and records runtime versions.
- Use the existing private, writable `BMD_API_STATE_DIR` outside the repository.
  SQS stores job records and cached downloads in `sqs.sqlite3`. All web workers
  must see the same database and support SQLite locking. Back it up with service
  state. Unsubmitted drafts are pruned after 24 hours as new drafts are saved.
  Submitted jobs and POWER working directories are retained.
- SQS uses BMD's SSH profile, queue validation, account, wall-time validation
  and QOS. The serial ICET search requests one task on one CPU, no GPU,
  4 GB and one hour by default. Users can request 8 or 16 GB or adjust wall time.
- Materials Project imports need the existing server-side `MP_API_KEY`. SLURM
  imports require a tracked, completed BMD standard relaxation, a readable final
  CONTCAR and affirmative electronic and ionic convergence from vasprun.xml.
- The submitter receives a private resume code. Status, files, scripts and
  archives require that code or the matching HttpOnly session cookie.
  Serve the application over HTTPS and treat the code as a bearer credential.
  Keep the service behind the intended access controls. 3Dmol and Plotly use
  the same external script hosts as the existing results page.

## Scientific behavior

Start with an ordered parent. The importer rejects partial occupancies in CIF
files. Enter occupations manually for the selected groups in step 2.

One result is a finite-cell approximation for a single seed. Its correlations
and calculated properties can depend on cell size, shape and seed. Repeat the
search with several seeds or compare larger cells to check convergence of
the property of interest before drawing conclusions about a disordered material.

The user specifies bulk or slab before loading a parent. A slab uses the largest
projected gap as a suggestion for the vacuum direction. Confirm it manually.
Only in-plane transformations are accepted. ICET uses a periodic cell with real
vacuum. Both cutoffs must be smaller than that projected gap. The generator does
not impose a mirror relationship or independent layer compositions.

An occupation group combines the selected sites into a single target. Unselected
sites remain fixed. The site picker uses a symmetry tolerance of 0.01 Å. Review
the listed positions for relaxed, distorted cells. ICET groups identical symbol
sets and keys probabilities by element. For independent groups with overlapping
elements, the worker uses disjoint temporary occupation labels, ordered by atomic
number, and decodes before verification, SRO and export. X denotes a vacancy.
The worker keeps vacancy sites for statistics and removes them from the final
structures. Selective-dynamics flags are carried by site into the VASP output.

The planner uses integer largest-remainder allocation separately per group.
Tolerance is the largest absolute change to any species in percentage points.
Adjusted counts require explicit acceptance. ICET targets the accepted fractions.
Automatic sizing counts occupied atoms and searches parent multiples up to 2,048
lattice sites. It considers diagonal factorizations and a sample of reduced shears,
not an exhaustive set of superlattices. It prioritizes composition fidelity, then
occupied size, then compactness when requested. The review shows the chosen
matrix. One ICET search runs on that matrix. Manual positive repetitions and
positive-determinant integer transformations are supported.

The web planner bounds cell size, matrix bounding volume, neighbor fan-out,
cutoffs, composition groups and steps to limit resource use. Review warnings
about periodic self-interactions before submitting. A completed run verifies
the counts on every group. Correlations use ICET's random target vector and
the same objective as the search. ICET pair radius equals half the pair distance.
The fully matched distance requires every component through that shell to agree
within 1e-5. Warren–Cowley values use directed pairs within the pair cutoff,
distances rounded to 0.0001 Å and the accepted destination-group composition.
The convergence plot reads ICET's rounded log every 1,000 steps plus the exact
final score. A successful job does not guarantee a close random-alloy match.

## Operations and validation

Review alone never contacts the scheduler. Submission reserves a single-use
review token and creates a private `sqs-<review-token>` directory under the POWER flows
directory. If acknowledgment is lost after submission, check scheduler records
and that directory before submitting another job. The private resume code is
separate from the review token. Save the code with the job ID at submission.
Resume via the homepage or `/sqs?job=<SLURM ID>`. On a new browser or after
the session ends, enter both values under **Resume an SQS calculation**.
Download the archive to reproduce the calculation in an
empty local directory with the same dependencies using
`python generate-sqs-icet.py`. The archived SLURM script contains the original
absolute paths. Do not resubmit it in the original working directory.

**Relax structure** is available for bulk SQS only. The first POSCAR line
carries the source job ID, and BMD verifies the structure against the stored
result. Slab handoff is blocked because the bulk recipe (ISIF = 3) can change
the vacuum. Download the slab for a separate vacuum-preserving workflow.

Run `python -m pytest tests/test_sqs.py -q` with the web dependencies installed.
The tests run real ICET calculations on small cells and replace POWER transport.
For a cluster smoke test, use two-atom BCC Nb, 4×4×4, Nb/Ta/Ti/V at 25% each,
cutoffs 6 and 4 Å, 200,000 steps and seed 0. Expect 32 atoms per species.
Verify status, results, downloads and relaxation review before general use.

## Method references

- A. Zunger, S.-H. Wei, L. G. Ferreira and J. E. Bernard, [Special quasirandom structures](https://doi.org/10.1103/PhysRevLett.65.353), *Physical Review Letters* **65**, 353–356 (1990). Introduces the SQS method.
- M. Ångqvist et al., [ICET, a Python library for constructing and sampling alloy cluster expansions](https://doi.org/10.1002/adts.201900015), *Advanced Theory and Simulations* **2**, 1900015 (2019). Describes the cluster-space software.
- A. van de Walle et al., [Efficient stochastic generation of special quasirandom structures](https://doi.org/10.1016/j.calphad.2013.06.006), *CALPHAD* **42**, 13–18 (2013). Describes the objective used by [ICET’s SQS search](https://icet.materialsmodeling.org/advanced_topics/sqs_generation.html), combining correlation mismatch with a reward for matching short-range pairs.
