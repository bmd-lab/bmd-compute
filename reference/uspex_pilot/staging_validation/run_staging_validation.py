"""The USPEX staging, promotion and execution acceptance kit, frozen to v1.11.0 (decision D2).

This kit reproduced the USPEX acceptance searches on POWER (steps 4C and 4D, and the Si and Au execution
acceptances) with the v1.11.0 structure-search planner. Lee Burton decided on 27 Dec 2026 (r2SCAN spec,
section 11, D2) that it is frozen to v1.11.0. From v2.0.0, BMD standard 3 and the r2SCAN switch, it
refuses to run. To reproduce a v1.11.0 acceptance search, check out the v1.11.0 tag (feb3628) and run the
kit from there, as its README describes. A new r2SCAN acceptance search is V6 of the r2SCAN spec
(docs/r2scan-standard-spec.md, the validation table), with its own approval.

The evidence of the finished runs (RESULTS_*.md here, ../execution_validation/ACCEPTANCE_209898bc.md) is a
record and is unchanged. The refusal comes before anything is read, planned, staged or submitted. The
script reads no ROOT and imports neither ``backend`` nor ``compute_api``.

The approved plans below are the history constants. Lee approved the kit runs as these plan records, by
digest, and v1.11.0's planner reproduces them. They are not re-pointed. Under v2.0.0 the same requests give
other digests: the plan records differ only in the method considerations policy version that
``per_candidate_dispersion`` records (8 -> 9), and their INPUT.txt, INCARs, KPOINTS and resource requests
are byte-identical. A record Lee did not approve is still a different record.
"""

from __future__ import annotations

import sys

FROZEN_AT_VERSION = "v1.11.0"
FROZEN_AT_COMMIT = "feb3628"
SUBCOMMANDS = ("setup", "preflight", "run", "promote", "evidence", "submit", "observe", "cancel",
               "acceptance-evidence", "execution-evidence", "archive")
# The v1.11.0 approved execution plans, by profile (history constants; v1.11.0 reproduces them).
APPROVED_PLAN_DIGESTS = {
    "execution": "sha256:063369d17f120a00fffcad60a554d6487f5435a8e156cc991b72efd9b790f3b0",
    "execution_shared": "sha256:98ac87d6ed469062ecea0bc68c8eba9aeccbf9332c626599c8f0cc89d7e6294a",
    "execution_au_shared": "sha256:1907c09f0f67930e3c8a6521b0001d946b64ac67aece308432a844c129f03a86",
}
EXECUTION_PLAN_DIGEST = APPROVED_PLAN_DIGESTS["execution"]
REFUSAL = (
    f"This kit reproduces the {FROZEN_AT_VERSION} USPEX acceptance searches and is frozen (decision D2): "
    f"run it from the {FROZEN_AT_VERSION} tag ({FROZEN_AT_COMMIT}). Nothing was read, planned, staged or "
    "submitted. A new r2SCAN acceptance search is V6 of the r2SCAN spec, with its own approval."
)


def main(argv=None) -> int:
    print(REFUSAL, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
