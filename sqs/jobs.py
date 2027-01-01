"""Durable reviewed submissions, POWER transport and allow-listed result files."""

import json
import os
import re
import shlex
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from backend.config import DEFAULT_FLOWS_DIR, DEFAULT_QOS
from backend.remote import BatchSubmissionRequest
from backend.remote_runtime import connected_remote_runner, default_connection_profile
from compute_api.ledger import AttemptLedger, LedgerUnavailable


@contextmanager
def store():
    try:
        root = AttemptLedger.state_root_from_environment()
    except LedgerUnavailable:
        raise ValueError("Configure a private BMD_API_STATE_DIR to use SQS.") from None
    db = sqlite3.connect(root / "sqs.sqlite3", timeout=10)
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                token TEXT PRIMARY KEY, state TEXT, payload TEXT, job TEXT UNIQUE,
                created INTEGER DEFAULT (unixepoch()))""")
            yield db
    finally:
        db.close()


def save(data, state):
    token = uuid.uuid4().hex
    with store() as db:
        db.execute(
            "DELETE FROM jobs WHERE state IN ('parent','review') AND created<unixepoch()-86400"
        )
        db.execute(
            "INSERT INTO jobs(token,state,payload) VALUES(?,?,?)",
            (token, state, json.dumps(data, allow_nan=False)),
        )
    return token


def lookup(key, by_job=False):
    with store() as db:
        row = db.execute(
            "SELECT token,state,payload,job FROM jobs WHERE "
            + ("job" if by_job else "token")
            + "=?",
            (key,),
        ).fetchone()
    if not row:
        raise ValueError("No matching SQS record. Drafts expire after 24 hours.")
    return dict(token=row[0], state=row[1], job=row[3], **json.loads(row[2]))


def resume(job):
    if not re.fullmatch("[0-9]+", job) or not os.environ.get("BMD_API_STATE_DIR"):
        return None
    try:
        return bool(lookup(job, True)["job"])
    except (ValueError, sqlite3.Error):
        return None


def inputs(record, root):
    spec = record["spec"]
    r = spec["resources"]
    python = os.environ.get("BMD_ICET_PYTHON", "")
    if not re.fullmatch(r"/[a-zA-Z0-9_./+-]+", python):
        raise ValueError(
            "Set BMD_ICET_PYTHON to the absolute path of the ICET interpreter on POWER."
        )
    script = f"""#!/bin/bash
#SBATCH --job-name=BMD-SQS
#SBATCH --partition={r["partition"]}
#SBATCH --account={r["account"]}
#SBATCH --qos={DEFAULT_QOS}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem={r["mem_gb"]}G
#SBATCH --time={r["walltime"]}
#SBATCH --chdir={root}
#SBATCH --output={root}/log-sqs
#SBATCH --error={root}/log-sqs
set -euo pipefail
ulimit -s 81920
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
date
{shlex.quote(python)} -u generate-sqs-icet.py
date
"""
    return {
        "input.vasp": record["parent"]["poscar"],
        "settings.json": json.dumps(spec, indent=2),
        "generate-sqs-icet.py": Path(__file__).with_name("worker.py").read_text(),
        "job-script-icet.script": script,
    }


def submit(token, accepted):
    record = lookup(token)
    if record["state"] != "review":
        raise ValueError("Already submitted or not reviewed.")
    spec = record["spec"]
    if spec["adjusted"] and not accepted:
        raise ValueError("Accept the adjusted composition before submitting.")
    if spec["resources"]["ntasks"] != 1:
        raise ValueError("Review this job again with the single-CPU SQS settings.")
    root = f"{DEFAULT_FLOWS_DIR}/sqs-{token}"
    spec["submitted"] = datetime.now(UTC).isoformat()
    files = inputs(record, root)
    r = spec["resources"]
    request = BatchSubmissionRequest(
        script_path=root + "/job-script-icet.script",
        partition=r["partition"],
        account=r["account"],
        nodes=1,
        ntasks=1,
        mem_gb=r["mem_gb"],
        walltime=r["walltime"],
        qos=DEFAULT_QOS,
    )
    payload = {
        "parent": record["parent"],
        "spec": spec,
        "options": record["options"],
        "root": root,
        "files": files,
    }
    with store() as db:
        if (
            db.execute(
                "UPDATE jobs SET state='submitting',payload=? WHERE token=? AND state='review'",
                (json.dumps(payload), token),
            ).rowcount
            != 1
        ):
            raise ValueError("Already submitted.")
    attempted = False
    try:
        with connected_remote_runner(profile=default_connection_profile()) as runner:
            runner.run("mkdir -m 700 -- " + shlex.quote(root), check=True)
            for name, data in files.items():
                runner.put_text(root + "/" + name, data)
            attempted = True
            job = str(runner.submit_batch(request).job_id)
            if not re.fullmatch("[0-9]+", job):
                raise RuntimeError("Missing scheduler ID")
            # Never use a review token that appears in URLs or scheduler
            # paths as the capability for the submitted job.
            access = uuid.uuid4().hex
            with store() as db:
                db.execute(
                    "UPDATE jobs SET state='PENDING', job=?, token=? WHERE token=?",
                    (job, access, token),
                )
    except Exception as exc:
        if attempted:
            raise RuntimeError(
                f"Submission status uncertain. Check POWER for sqs-{token} before retrying."
            ) from exc
        raise RuntimeError(
            "Staging failed before submission. Check POWER access and review again."
        ) from exc
    return job, access


def verify_export(spec, text):
    """Check the actual relaxation input, independently of the worker summary."""
    import numpy as np
    from pymatgen.io.vasp import Poscar

    structure = Poscar.from_str(text).structure
    counts = Counter()
    for group in spec["groups"]:
        counts.update(group["counts"])
    counts.pop("X", None)
    if (
        len(structure) != spec["atoms"]
        or Counter(site.specie.symbol for site in structure) != counts
        or not np.allclose(
            structure.lattice.parameters, spec["lattice"], atol=1e-6, rtol=1e-7
        )
        or not np.isfinite(structure.cart_coords).all()
    ):
        raise ValueError(
            "Returned POSCAR does not match the reviewed composition or lattice."
        )


def refresh(token):
    record = lookup(token)
    if not record["job"]:
        raise ValueError("This calculation has not been submitted.")
    if "result" in record:
        return record
    with connected_remote_runner(profile=default_connection_profile()) as runner:
        status = runner.query_job(record["job"])
        state = status.state.upper().split("+")[0]

        def fetch(name):
            return runner.read_contained_file(
                record["root"], [name], max_bytes=32 * 1024 * 1024
            ).decode()

        if runner.is_file(record["root"] + "/log-sqs"):
            record["files"]["log-sqs"] = fetch("log-sqs")
        if state == "COMPLETED":
            spec = record["spec"]
            record["files"]["result.json"] = fetch("result.json")
            result = json.loads(record["files"]["result.json"])
            if result["counts"] != [
                {s: n for s, n in g["counts"].items() if n} for g in spec["groups"]
            ]:
                raise ValueError(
                    "The returned occupation counts differ from the reviewed job."
                )
            for name in (
                "correlations.csv",
                "sro.csv",
                "convergence.csv",
                spec["stem"] + ".vasp",
                spec["stem"] + ".cif",
            ):
                record["files"][name] = fetch(name)
            verify_export(spec, record["files"][spec["stem"] + ".vasp"])
            record["result"] = result
    payload = {k: v for k, v in record.items() if k not in ("token", "state", "job")}
    with store() as db:
        db.execute(
            "UPDATE jobs SET state=?,payload=? WHERE token=? AND state!='COMPLETED'",
            (state, json.dumps(payload), token),
        )
    return lookup(token)


def transfer(record):
    if record["spec"]["system"] != "bulk":
        raise ValueError(
            "Slab SQS relaxation is unavailable until a vacuum-preserving recipe is approved."
        )
    poscar = record["files"][record["spec"]["stem"] + ".vasp"]
    return (
        f"BMD SQS {record['job']} {record['spec']['system']}\n"
        + poscar.split("\n", 1)[1]
    )


def provenance(text):
    if not text or not text.startswith("BMD SQS "):
        return None
    match = re.match(r"BMD SQS ([0-9]+) (bulk|slab)\n", text.replace("\r", ""))
    if match:
        record = lookup(match[1], True)
        if (
            "result" not in record
            or text.replace("\r", "").strip() != transfer(record).strip()
        ):
            raise ValueError(
                "SQS structure changed. Remove its SQS comment to submit as a separate input."
            )
        return {
            "job_id": record["job"],
            "system": match[2],
            "vacuum_axis": record["spec"]["axis"],
        }
