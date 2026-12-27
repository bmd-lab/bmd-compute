"""Browser endpoints for the SQS workbench."""

import io
import logging
import zipfile
from functools import wraps

from fastapi import APIRouter, HTTPException, Request, Response

from backend.calculations.resources import (
    ALLOWED_CPU_COUNTS,
    ALLOWED_MEMORY_GB,
    ALLOWED_QUEUES,
)

from . import jobs
from .planning import Options, Parent, acquire, plan


def guarded(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logging.getLogger(__name__).exception("SQS action failed")
            message = (
                str(exc)
                if type(exc) is RuntimeError
                and str(exc).startswith(
                    ("Submission status uncertain", "Staging failed")
                )
                else "SQS operation failed. Check the source, configured environment and server log."
            )
            raise HTTPException(503, message) from exc

    return call


def routes(templates, context):
    router = APIRouter(prefix="/sqs")

    @router.get("")
    def page(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                **context(page_mode="sqs"),
                "sqs_resources": {
                    "cpus": ALLOWED_CPU_COUNTS,
                    "memory": ALLOWED_MEMORY_GB,
                    "queue": ALLOWED_QUEUES,
                },
            },
        )

    @router.post("/parent")
    @guarded
    def parent(data: Parent):
        value = acquire(data)
        return {"parent": value, "token": jobs.save({"parent": value}, "parent")}

    @router.post("/plan/{token}")
    @guarded
    def review(token: str, options: Options, preview: bool = False):
        parent = jobs.lookup(token)["parent"]
        spec, cif = plan(parent, options, check=not preview)
        key = (
            None
            if preview
            else jobs.save(
                {"parent": parent, "spec": spec, "options": options.model_dump()},
                "review",
            )
        )
        return {"token": key, "spec": spec, "cif": cif}

    @router.post("/submit/{token}")
    @guarded
    def submit(token: str, accepted: bool = False):
        return {"job": jobs.submit(token, accepted)}

    @router.post("/status/{job}")
    @guarded
    def status(job: str):
        token = jobs.lookup(job, True)["token"]
        record = jobs.refresh(token)
        files = record.pop("files")
        record["files"] = list(files)
        record["log"] = files.get("log-sqs", "")[-12000:]
        if record.get("result"):
            record["cif"] = files[record["spec"]["stem"] + ".cif"]
            record["poscar"] = jobs.transfer({**record, "files": files})
        record.pop("root")
        return record

    @router.get("/download/{token}/{name}")
    @guarded
    def download(token: str, name: str):
        files = jobs.lookup(token).get("files", {})
        if name == "sqs-results.zip" and files:
            output = io.BytesIO()
            with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
                for path, data in files.items():
                    archive.writestr(path, data)
            data = output.getvalue()
        elif name in files:
            data = files[name]
        else:
            raise HTTPException(404)
        return Response(
            data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    return router
