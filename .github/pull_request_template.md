## Why

<!-- The problem this solves. Link the issue: "Closes #NN" or "Part of #NN". -->

## What changed

<!-- Files and behaviour affected. Note anything a reviewer could miss. -->

## Validation

- [ ] `python -m pytest tests -q`
- [ ] `python -m compileall backend tests`
- [ ] `git diff --check`
- [ ] Other (cluster run, manual check), described here:

## Review needed

- [ ] Scientific methodology change (needs BMD review, see `docs/methodology.md`)
- [ ] Execution-policy change (resources, runtime parity, submission rules)
- [ ] Neither

## Result criteria (BMD Lab policy D-035)

BMD Compute returns VASP's results; only VASP decides. A result criterion is any rule by which BMD Compute
itself refuses, fails, aborts, cancels, times out, withholds, hides, truncates, filters or labels a result or
a search candidate (`docs/result_criteria.json`).

- [ ] This PR adds or changes no result criterion.
- [ ] This PR adds or changes a result criterion. Decision ID signed by the PI: D-___
      (D-035 (5): an agent's or a reviewer's approval is not enough, and a PR without the D-ID is not
      listed for merge.)
- [ ] This PR adds `bmd-criterion: none` exemptions. For each, why it is not a criterion:

## Never committed

- [ ] No credentials, SSH keys, POTCARs, or unpublished research data (see `CONTRIBUTING.md`)

## AI assistance

<!-- Say whether AI tools were used, and for what. Say who reviewed the result. -->

- AI tools used: <!-- none / which tool, for what -->
- Reviewed by a person: <!-- name -->
