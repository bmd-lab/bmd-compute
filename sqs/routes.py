"""Browser endpoints for the SQS workbench."""

import io
import logging
import re
import secrets
import zipfile
from functools import wraps

from fastapi import APIRouter, Body, HTTPException, Request, Response

from backend.calculations.resources import (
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


def remember(request, response, job, code):
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        f"sqs_{job}",
        code,
        httponly=True,
        path="/sqs",
        samesite="strict",
        secure=request.url.scheme == "https",
    )


def authorize(request, job, code=""):
    denied = HTTPException(403, "Enter this job’s private resume code.")
    if not re.fullmatch("[0-9]+", job):
        raise denied
    code = code or request.cookies.get(f"sqs_{job}", "")
    if not re.fullmatch("[a-f0-9]{32}", code):
        raise denied
    try:
        record = jobs.lookup(code)
    except ValueError:
        raise denied from None
    if not record["job"] or not secrets.compare_digest(record["job"], job):
        raise denied
    return record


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
                    "cpus": (1,),
                    "memory": (4, 8, 16),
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
        draft = jobs.lookup(token)
        if draft["state"] != "parent":
            raise HTTPException(404)
        parent = draft["parent"]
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
    def submit(
        request: Request, response: Response, token: str, accepted: bool = False
    ):
        job, code = jobs.submit(token, accepted)
        remember(request, response, job, code)
        return {"job": job, "resume_code": code}

    @router.post("/status/{job}")
    @guarded
    def status(
        request: Request,
        response: Response,
        job: str,
        code: str = Body("", embed=True),
        edit: bool = False,
    ):
        saved = authorize(request, job, code)
        remember(request, response, job, saved["token"])
        if edit:
            return {"token": jobs.save({"parent": saved["parent"]}, "parent")}
        record = jobs.refresh(saved["token"])
        files = record["files"]
        public = {
            k: record[k]
            for k in ("job", "state", "spec", "options", "parent", "result")
            if k in record
        }
        public["files"] = list(files)
        public["log"] = files.get("log-sqs", "")[-12000:]
        if record.get("result"):
            public["cif"] = files[record["spec"]["stem"] + ".cif"]
            if record["spec"]["system"] == "bulk":
                public["poscar"] = jobs.transfer(record)
        return public

    @router.get("/download/{job}/{name}")
    @guarded
    def download(request: Request, job: str, name: str):
        files = authorize(request, job)["files"]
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
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'attachment; filename="{name}"',
            },
        )

    return router
