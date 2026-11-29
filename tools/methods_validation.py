"""Read-only validation of the Methods section against a real completed result (development use).

Run on the VM, from a separate checkout of the development branch, as the account the service uses
(the same SSH configuration and known-hosts trust), never from the production checkout:

    python tools/methods_validation.py --job-id 12345678 --out /tmp/methods_validation_12345678

It does exactly what the results page does for "Resume by Job ID" with "Load results" (monitoring,
results, Methods), in this process only, and then copies the raw evidence it relied on for review:

* the Methods text, references, notes, BibTeX and the evidence the collector read;
* for each stage: INCAR, KPOINTS and the first 256 KiB of vasprun.xml (generator, INCAR, k-points,
  parameters and PAW titles; never POTCAR contents);
* phonopy.yaml (first 2 MiB), the first line of phonon_dos.yaml, runtime_environment.json;
* the results page rendered with this result (plot and diagnostics counts) and the timings.

Every remote operation is a read (sacct/job state through monitoring, SFTP reads, and the
read-only evidence collector). Nothing is submitted, cancelled, written or deleted on POWER, the
production service and its caches are not touched, and VASP is never started.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HEADER_BYTES = 256 * 1024
YAML_BYTES = 2 * 1024 * 1024


def _write(out: Path, name: str, data) -> None:
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (bytes, bytearray)):
        path.write_bytes(data)
    elif isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, indent=1, sort_keys=True, default=str), encoding="utf-8")


def copy_raw_evidence(out: Path, monitoring_result: dict, recorded_spec: dict | None) -> list[str]:
    from backend.remote_runtime import connected_remote_runner, default_connection_profile
    from backend.results import resolve_results_location
    from publication_methods.context import methods_context

    copied = []
    with connected_remote_runner(profile=default_connection_profile()) as runner:
        location = resolve_results_location(runner, monitoring_result, None)
        context = methods_context(location, recorded_spec) or {}
        _write(out, "evidence_context.json", context)
        wanted = []
        for stage in context.get("stages") or []:
            directory = stage["dir"]
            label = f"stage_{stage['index']:02d}_{stage['stage_type']}"
            if stage["stage_type"] == "phonon_forces":
                # The directory the collector reads: run_phonon_displacements/phonon_static_1_of_<N>.
                base = posixpath.join(directory, "run_phonon_displacements")
                try:
                    names = sorted(n for n in runner.run(f"ls -1 {shlex.quote(base)}", check=False).stdout.split() if n.startswith("phonon_static_1_of_"))
                except Exception:
                    names = []
                directory = posixpath.join(base, names[0]) if names else directory
            for name, limit in (("INCAR", None), ("KPOINTS", None), ("vasprun.xml", HEADER_BYTES)):
                wanted.append((posixpath.join(directory, name), f"{label}/{name}", limit))
        if context.get("phonopy_yaml"):
            wanted.append((context["phonopy_yaml"], "phonon/phonopy.yaml", YAML_BYTES))
        if context.get("phonon_dos"):
            wanted.append((context["phonon_dos"], "phonon/phonon_dos.yaml.head", 4096))
        run_dir = context.get("run_dir") or location.get("run_dir")
        if run_dir:
            wanted.append((posixpath.join(run_dir, "runtime_environment.json"), "runtime_environment.json", None))
            wanted.append((posixpath.join(run_dir, "geometry_convergence", "geometry_convergence.json"),
                           "geometry_convergence.json", None))
        for remote, local, limit in wanted:
            if "POTCAR" in remote:
                continue
            if not runner.is_file(remote):
                copied.append(f"missing: {remote}")
                continue
            _write(out, f"raw/{local}", runner.read_bytes(remote, max_bytes=limit))
            copied.append(f"copied: {remote} -> raw/{local}" + (f" (first {limit} bytes)" if limit else ""))
    return copied


def render_page(result: dict) -> dict:
    import main
    from starlette.requests import Request

    request = Request({"type": "http", "method": "POST", "path": "/resume", "headers": []})
    started = time.perf_counter()
    html = main.templates.get_template("index.html").render(
        request=request, **main.page_context(results_summary=result, show_submitted_workflow=True))
    return {
        "html": html,
        "render_s": round(time.perf_counter() - started, 4),
        "plots": html.count("data-result-plot="),
        "visualizations": len(result.get("visualizations") or []),
        "results_diagnostics": "<summary>Results Diagnostics</summary>" in html,
        "methods_card": html.count("data-methods-section"),
    }


def main_(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    from backend.monitoring import RESUMED_SUBMISSION_SPEC_KEY, monitor_job
    from backend.results import load_results_for_completed_job, monitoring_indicates_success
    from publication_methods.context import with_methods

    timings = {}
    started = time.perf_counter()
    monitoring_result = monitor_job(args.job_id)
    timings["monitoring_s"] = time.perf_counter() - started
    recorded_spec = monitoring_result.pop(RESUMED_SUBMISSION_SPEC_KEY, None) if isinstance(monitoring_result, dict) else None
    if not monitoring_indicates_success(monitoring_result):
        _write(out, "monitoring.json", monitoring_result)
        print("The job is not a successfully completed job; nothing else was done.")
        return 1

    started = time.perf_counter()
    plain = load_results_for_completed_job(monitoring_result)
    timings["results_s"] = time.perf_counter() - started
    started = time.perf_counter()
    result = with_methods(plain, monitoring_result,
                          recorded_spec=recorded_spec if isinstance(recorded_spec, dict) else None)
    timings["methods_first_view_s"] = time.perf_counter() - started
    started = time.perf_counter()
    with_methods(plain, monitoring_result, recorded_spec=recorded_spec if isinstance(recorded_spec, dict) else None)
    timings["methods_cached_view_s"] = time.perf_counter() - started

    methods = result.get("methods") or {}
    _write(out, "methods.json", methods)
    _write(out, "methods.txt", methods.get("text", "(no Methods section)") + "\n")
    _write(out, "methods.bib", methods.get("bibtex", ""))
    _write(out, "result_without_methods.json", plain)
    page = render_page(result)
    _write(out, "results_page.html", page.pop("html"))
    _write(out, "page_checks.json", page)
    _write(out, "raw_copy_log.txt", "\n".join(copy_raw_evidence(out, monitoring_result, recorded_spec)) + "\n")
    _write(out, "timings.json", {k: round(v, 3) for k, v in timings.items()})
    print(f"Methods status: {methods.get('status')}; written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_(sys.argv[1:]))
