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
- The service uses BMD's SSH profile, allowed queues, CPU counts, memory sizes,
  account and QOS. A request allocates one task with the selected CPUs. No GPU
  is requested. Confirm the queue supports that many CPUs on one node. Review
  the resource cost because ICET's annealing loop is a single search.
- Materials Project imports need the existing server-side `MP_API_KEY`. SLURM
  imports require a tracked, completed BMD standard relaxation, a readable final
  CONTCAR and affirmative electronic and ionic convergence from vasprun.xml.
- Like the existing resume screen, SQS uses job IDs for lookup. Anyone with
  site access and a job ID can retrieve that job's structures and downloads.
  Keep the service behind the intended access controls. 3Dmol and Plotly use
  the same external script hosts as the existing results page.

## Scientific behavior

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
review token and creates a private `sqs-<token>` directory under the POWER flows
directory. If acknowledgment is lost after submission, check scheduler records
and that directory before submitting another job. Resume via the homepage or
`/sqs?job=<SLURM ID>`. Download the archive to reproduce the calculation in an
empty local directory with the same dependencies using
`python generate-sqs-icet.py`. The archived SLURM script contains the original
absolute paths. Do not resubmit it in the original working directory.

**Relax structure** opens the existing relaxation review flow. The first line
of the POSCAR carries the SQS source. BMD checks the structure against the saved
result before recording the source job, dimensionality and vacuum axis. This
handoff does not change the existing VASP relaxation recipe. Review slab settings
before submitting a relaxation.

Run `python -m pytest tests/test_sqs.py -q` with the web dependencies installed.
The tests run real ICET calculations on small cells and replace POWER transport.
For a cluster smoke test, use two-atom BCC Nb, 4×4×4, Nb/Ta/Ti/V at 25% each,
cutoffs 6 and 4 Å, 200,000 steps and seed 0. Expect 32 atoms per species.
Verify status, results, downloads and relaxation review before general use.
