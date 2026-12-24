"""Fit and check the automatic-resource envelopes from measurements.csv.

Standard library only. Run from this folder:  python fit_envelope.py
"""
from __future__ import annotations

import collections
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PER_RANK_GB = 0.1          # fixed: the smallest jobs used 1.6-1.9 GB on 24 ranks (0.07-0.08 GB per rank)
STEP_COEFFICIENT = 1.61e-6  # policy 2 per-SCF-step envelope, checked (not refitted) here
STEP_EXPONENT = 0.75


def rows():
    with open(os.path.join(HERE, "measurements.csv"), newline="") as handle:
        return list(csv.DictReader(handle))


def grid_points(row):
    a, b, c = (int(v) for v in row["fft_grid"].split("x"))
    return a * b * c


def wavefunction_term(row):
    """X = k-points x bands x FFT points x (2 for spin or SOC)."""
    factor = 2 if (int(row["spin"]) or int(row["soc"])) else 1
    return int(row["kpoints"]) * int(row["bands"]) * grid_points(row) * factor


def projector_term(row):
    """P = k-points x atoms x FFT points."""
    return int(row["kpoints"]) * int(row["atoms"]) * grid_points(row)


def descriptor(row):
    ng = grid_points(row)
    factor = 2 if (int(row["spin"]) or int(row["soc"])) else 1
    return int(row["kpoints"]) * int(row["bands"]) * ng * math.log2(ng) * factor


def memory_jobs(data):
    """PBE-only jobs: (job, ranks, measured GB, [(X, P), ...] per stage)."""
    jobs = collections.defaultdict(list)
    for row in data:
        jobs[row["job_id"]].append(row)
    out = []
    for job, stages in jobs.items():
        if any(stage["theory"] != "pbe" for stage in stages):
            continue
        out.append((job, int(stages[0]["ranks"]), float(stages[0]["job_peak_memory_gb"]),
                    [(wavefunction_term(s), projector_term(s)) for s in stages], stages))
    return out


def predicted(job, a, b):
    _, ranks, _, terms, _ = job
    return PER_RANK_GB * ranks + max(a * x + b * p for x, p in terms)


def fit(jobs):
    """Smallest mean over-prediction among (a, b) that cover every job."""
    best = None
    for i in range(1, 201):
        a = i * 0.05e-9
        # For this a, the smallest b that covers every job.
        b = 0.0
        for job in jobs:
            _, ranks, measured, terms, _ = job
            need = min(
                (measured - PER_RANK_GB * ranks - a * x) / p if p else (0.0 if measured <= PER_RANK_GB * ranks + a * x else math.inf)
                for x, p in terms
            )
            b = max(b, need)
        if math.isinf(b):
            continue
        score = sum(predicted(job, a, b) / job[2] for job in jobs) / len(jobs)
        if best is None or score < best[0]:
            best = (score, a, b)
    return best


def ceil2(value):
    """Round up to two significant figures."""
    if value <= 0:
        return 0.0
    exponent = math.floor(math.log10(value)) - 1
    return math.ceil(value / 10 ** exponent - 1e-9) * 10 ** exponent


def main():
    data = rows()
    jobs = memory_jobs(data)
    score, a, b = fit(jobs)
    a, b = ceil2(a), ceil2(b)
    print(f"memory envelope: {PER_RANK_GB} GB x ranks + {a:.2g} X + {b:.2g} P   (PBE jobs: {len(jobs)})")
    worst = min(predicted(job, a, b) / job[2] for job in jobs)
    ratios = sorted(predicted(job, a, b) / job[2] for job in jobs)
    print(f"  envelope / measured: min {worst:.2f}, median {ratios[len(ratios)//2]:.2f}, max {ratios[-1]:.2f}")
    for job in sorted(jobs, key=lambda j: j[2]):
        name, ranks, measured, terms, stages = job
        print(f"  {name:>12} {stages[0]['system']:<15} {measured:6.2f} GB  envelope {predicted(job, a, b):6.2f}")
    print("\nper-SCF-step envelope check (24 ranks, PBE, completed):")
    for row in data:
        if row["theory"] != "pbe" or not row["mean_scf_step_s"] or row["stage_status"] != "complete":
            continue
        d = descriptor(row)
        bound = STEP_COEFFICIENT * d ** STEP_EXPONENT
        ratio = float(row["mean_scf_step_s"]) / bound
        flag = "  <-- above" if ratio > 1 else ""
        print(f"  {row['job_id']:>12} {row['system']:<15} {row['stage_type']:<14} D={d:9.3g} step {float(row['mean_scf_step_s']):8.2f} s  envelope {bound:8.2f} s  ratio {ratio:.2f}{flag}")
    return a, b


if __name__ == "__main__":
    main()
