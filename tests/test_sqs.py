"""Scientific checks use the real ICET worker. POWER is replaced at the transport boundary."""

import json
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

pytest.importorskip("icet")
from ase.io import read
from fastapi.testclient import TestClient

import main
from backend.config import DEFAULT_PARTITION
from sqs import jobs, worker
from sqs.planning import Options, Parent, acquire, plan


@pytest.fixture
def parent():
    return acquire(Parent(system="bulk", source="bcc", value="Nb", a=3.3))


def options(**kwargs):
    return Options(
        **dict(
            {
                "queue": DEFAULT_PARTITION,
                "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                "steps": 20,
                "groups": [{"sites": [0, 1], "fractions": {"Nb": 0.5, "Ta": 0.5}}],
            },
            **kwargs,
        )
    )


def execute(tmp_path, monkeypatch, parent, spec):
    monkeypatch.chdir(tmp_path)
    Path("input.vasp").write_text(parent["poscar"])
    Path("settings.json").write_text(json.dumps(spec))
    worker.run()
    return json.loads(Path("result.json").read_text())


def test_reference_counts(parent):
    spec, _ = plan(
        parent,
        options(
            groups=[
                {
                    "sites": [0, 1],
                    "fractions": dict.fromkeys(["Nb", "Ta", "Ti", "V"], 0.25),
                }
            ],
            matrix=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        ),
    )
    assert spec["groups"][0]["counts"] == dict.fromkeys(["Nb", "Ta", "Ti", "V"], 32)
    assert spec["stem"] == "sqs_NbTaTiV_128"


def test_tolerance_and_independent_groups(parent):
    groups = [{"sites": [0, 1], "fractions": {"Nb": 0.8, "Ta": 0.2}}]
    with pytest.raises(ValueError, match="Nearest counts"):
        plan(parent, options(groups=groups))
    spec, _ = plan(parent, options(groups=groups, tolerance=1.25))
    assert spec["groups"][0]["counts"] == {"Nb": 13, "Ta": 3}
    assert spec["adjusted"]
    with pytest.raises(ValueError, match="one group"):
        plan(parent, options(groups=groups * 2))


@pytest.mark.parametrize(
    "size,low,high", [("max", 1, 17), ("range", 15, 17), ("exact", 1, 16)]
)
def test_automatic(parent, size, low, high):
    spec, _ = plan(parent, options(mode="auto", low=low, high=high, size=size))
    assert spec["atoms"] == 16


def test_shared_species(parent, tmp_path, monkeypatch):
    groups = [
        {"sites": [0], "fractions": {"Nb": 0.5, "Ta": 0.5}},
        {"sites": [1], "fractions": {"Nb": 0.25, "Ta": 0.75}},
    ]
    spec, _ = plan(parent, options(groups=groups))
    result = execute(tmp_path, monkeypatch, parent, spec)
    assert result["counts"] == [{"Nb": 4, "Ta": 4}, {"Nb": 2, "Ta": 6}]
    assert result["convergence"][0]["step"] == 0
    assert result["convergence"][-1]["step"] == 20
    assert result["sro"] and result["correlations"]


def test_slab_and_vacancies(tmp_path, monkeypatch):
    parent = acquire(
        Parent(
            system="slab",
            source="poscar",
            value="""Pt slab
1
3 0 0
0 3 0
0 0 20
Pt
2
Selective dynamics
Direct
0 0 0.43 F F F
0.5 0.5 0.55 T T T
""",
        )
    )
    assert parent["axis"] == 2
    automatic, _ = plan(parent, options(mode="auto", size="exact", high=10))
    assert automatic["matrix"][2] == [0, 0, 1]
    assert [row[2] for row in automatic["matrix"]] == [0, 0, 1]
    assert automatic["lattice"][2] == pytest.approx(20)
    with pytest.raises(ValueError, match="vacuum vector"):
        plan(parent, options())
    with pytest.raises(ValueError, match="vacuum gap"):
        plan(parent, options(axis=0))
    spec, _ = plan(
        parent,
        options(
            mode="matrix",
            matrix=[[2, 1, 0], [-1, 2, 0], [0, 0, 1]],
            groups=[{"sites": [0, 1], "fractions": {"Pt": 0.6, "Ni": 0.2, "X": 0.2}}],
        ),
    )
    result = execute(tmp_path, monkeypatch, parent, spec)
    assert result["counts"] == [{"Pt": 6, "Ni": 2, "X": 2}]
    output = read(spec["stem"] + ".vasp", format="vasp")
    assert len(output) == 8 and output.cell[2, 2] == 20 and output.constraints


def test_sqs_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("BMD_API_STATE_DIR", str(tmp_path))
    client = TestClient(main.app)
    assert 'href="/sqs"' in client.get("/").text
    assert "ICET settings" in client.get("/sqs").text
    p = client.post(
        "/sqs/parent", json={"system": "bulk", "source": "bcc", "value": "Nb", "a": 3.3}
    )
    assert p.status_code == 200, p.text
    review = client.post("/sqs/plan/" + p.json()["token"], json=options().model_dump())
    assert review.status_code == 200, review.text
    token = review.json()["token"]
    monkeypatch.setenv("BMD_ICET_PYTHON", "/test/icet/bin/python")
    files = {}

    class Runner:
        def run(self, command, check):
            assert command.startswith("mkdir -m 700")

        def put_text(self, path, data):
            files[Path(path).name] = data

        def submit_batch(self, request):
            assert request.ntasks == 1 and request.partition == DEFAULT_PARTITION
            assert "#SBATCH --cpus-per-task=24" in files["job-script-icet.script"]
            return SimpleNamespace(job_id="777")

        def query_job(self, job):
            return SimpleNamespace(state="COMPLETED")

        def is_file(self, path):
            return False

        def read_contained_file(self, root, parts, max_bytes):
            return (tmp_path / parts[0]).read_bytes()

    @contextmanager
    def fake(**kwargs):
        yield Runner()

    monkeypatch.setattr(jobs, "connected_remote_runner", fake)
    assert client.post("/sqs/submit/" + token).json() == {"job": "777"}
    assert client.post("/sqs/submit/" + token).status_code == 422
    with monkeypatch.context() as m:
        execute(tmp_path, m, p.json()["parent"], json.loads(files["settings.json"]))
    result = client.post("/sqs/status/777")
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["result"]["counts"] == [{"Nb": 8, "Ta": 8}]
    assert jobs.provenance(data["poscar"])["job_id"] == "777"
    response = client.post(
        "/analyze",
        data={
            "structure": data["poscar"],
            "fmt": "poscar",
            "output": "relaxed_structure",
        },
    )
    assert (
        response.context["summary"]
        and response.context["selected_workflow"]["desired_output"]
        == "relaxed_structure"
    )
    assert (
        client.post("/resume", data={"job_id": "777"}, follow_redirects=False).headers[
            "location"
        ]
        == "/sqs?job=777"
    )
    archive = client.get("/sqs/download/" + token + "/sqs-results.zip")
    assert "correlations.csv" in ZipFile(BytesIO(archive.content)).namelist()
    assert client.get("/sqs/download/" + token + "/other").status_code == 404


def test_fixed_sites_and_aliased_replacement(parent, tmp_path, monkeypatch):
    # The fixed site and one allowed occupation have the same chemical label.
    spec, _ = plan(
        parent, options(groups=[{"sites": [0], "fractions": {"Nb": 0.5, "Ti": 0.5}}])
    )
    result = execute(tmp_path, monkeypatch, parent, spec)
    assert result["counts"] == [{"Nb": 4, "Ti": 4}, {"Nb": 8}]
    text = Path(spec["stem"] + ".vasp").read_text()
    jobs.verify_export(spec, text)
    with pytest.raises(ValueError, match="POSCAR"):
        jobs.verify_export(spec, text.replace("Ti", "Ta"))


def test_adjusted_counts_require_confirmation(parent, tmp_path, monkeypatch):
    monkeypatch.setenv("BMD_API_STATE_DIR", str(tmp_path))
    opt = options(
        groups=[{"sites": [0, 1], "fractions": {"Nb": 0.8, "Ta": 0.2}}], tolerance=1.25
    )
    spec, _ = plan(parent, opt)
    token = jobs.save(
        {"spec": spec, "parent": parent, "options": opt.model_dump()}, "review"
    )
    with pytest.raises(ValueError, match="Accept"):
        jobs.submit(token, False)
    assert jobs.lookup(token)["state"] == "review"


def test_import_relaxation_requires_both_convergence_flags(parent, monkeypatch):
    from contextlib import nullcontext

    from pymatgen.io.vasp import Poscar

    from backend import remote_runtime, results
    from phase_diagram import source_run

    def source(job, max_elements):
        assert job == "480" and max_elements is None
        return SimpleNamespace(
            structure=Poscar.from_str(parent["poscar"]).structure,
            contcar_path="/test/CONTCAR",
        )

    monkeypatch.setattr(source_run, "load_source_run", source)
    monkeypatch.setattr(
        remote_runtime, "connected_remote_runner", lambda **kw: nullcontext(None)
    )
    flags = {"converged_ionic": False, "converged_electronic": True}
    monkeypatch.setattr(results, "extract_remote_vasp_result", lambda *args: flags)
    p = Parent(system="bulk", source="slurm", value="480")
    with pytest.raises(ValueError, match="convergence"):
        acquire(p)
    flags["converged_ionic"] = True
    assert acquire(p)["reference"] == "480"
