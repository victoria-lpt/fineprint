"""The web app: one page and one JSON endpoint over the same diff() the CLI uses.

Only public Hub models can be checked: no local paths and no tokens, so a public
deployment can't be used to read files or private models. One check runs at a time
(the free CPU plan is small) and recent answers are cached.
"""

from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from ..adapter import declared_base
from ..classifier import load as load_classifier
from ..compare import DiffReport, diff
from ..model import NoSafetensors
from ..sources import HubSource, Source
from .examples import load as load_examples

STATIC = Path(__file__).parent / "static"
REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
CACHE_SIZE = 256
# The same page lives on Hugging Face as plain files and asks this server only for new checks.
SPACE = "https://victoria-lpt-fineprint.static.hf.space"

OpenSource = Callable[[str], Source]


def hub(repo_id: str) -> Source:
    return HubSource(repo_id, anonymous=True)


def pose(rep: DiffReport) -> str:
    """The narwhal's mood: happy, suspicious about the model card, alarmed, or still looking."""
    v = rep.verdict
    if v.category == "unknown":
        return "inspect"
    if v.category == "unrelated" or (v.claim_warning and v.category == "copy"):
        return "alarmed"
    return "suspicious" if v.claim_warning else "happy"


def summary(rep: DiffReport) -> dict:
    v = rep.verdict
    return {
        "model": rep.model,
        "base": rep.base,
        "label": v.label,
        "category": v.category,
        "title": v.title,
        "explanation": v.explanation,
        "warning": v.claim_warning,
        "confidence": v.confidence,
        "probability": v.probability,
        "zones": v.zones,
        "where": v.where,
        "evidence": v.evidence,
        "claimed": rep.claimed_relation,
        "odds": v.odds,
        "per_layer": [None if math.isnan(x) else x for x in rep.per_layer()],
        "pose": pose(rep),
        "bytes_read": rep.bytes_read,
        "model_bytes": rep.model_bytes,
        "seconds": round(rep.seconds, 2),
    }


class Checker:
    """Runs one check at a time and remembers recent answers.

    `known` answers (the page's examples) are always served from memory.
    """

    def __init__(self, open_source: OpenSource, known: list[dict] = ()) -> None:
        self.open = open_source
        self.lock = threading.Lock()
        self.known = {(e["result"]["model"], None): e["result"] for e in known}
        self.cache: OrderedDict[tuple[str, str | None], dict] = OrderedDict()

    def __call__(self, model: str, base: str | None) -> dict:
        key = (model, base)
        if key in self.known:
            return self.known[key]
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            result = self.run(model, base)
            self.cache[key] = result
            if len(self.cache) > CACHE_SIZE:
                self.cache.popitem(last=False)
            return result

    def run(self, model: str, base: str | None) -> dict:
        src = self.open(model)
        if base is None:
            declared = declared_base(src)
            if not declared:
                raise HTTPException(422, "Its model card names no base model. Add one to compare.")
            base = declared[0]
        if not REPO_ID.match(base):
            raise HTTPException(422, f"It names an unusual base model: {base}")
        return summary(diff(src, self.open(base)))


def check_id(value: str | None, what: str) -> str | None:
    if value is None or value == "":
        return None
    value = value.strip().removeprefix("https://huggingface.co/").rstrip("/")
    if not REPO_ID.match(value):
        raise HTTPException(400, f"That doesn't look like a {what} ID (owner/name).")
    return value


@asynccontextmanager
async def warm_up(app: FastAPI):
    """Load the classifier at startup, so the first visitor doesn't wait for it."""
    await run_in_threadpool(load_classifier)
    yield


def create_app(open_source: OpenSource = hub, examples: list[dict] | None = None) -> FastAPI:
    app = FastAPI(title="FinePrint", docs_url=None, redoc_url=None, lifespan=warm_up)
    app.add_middleware(CORSMiddleware, allow_origins=[SPACE], allow_methods=["GET"])
    checker = Checker(open_source, load_examples() if examples is None else examples)

    @app.get("/api/ready")
    async def ready() -> dict:
        """The page calls this when it opens, to wake a sleeping server early."""
        return {"ready": True}

    @app.get("/api/check")
    async def check(
        model: str = Query(max_length=200), base: str | None = Query(None, max_length=200)
    ) -> dict:
        model_id = check_id(model, "model")
        if model_id is None:
            raise HTTPException(400, "Paste a model ID like owner/name.")
        base_id = check_id(base, "base model")
        try:
            return await run_in_threadpool(checker, model_id, base_id)
        except HTTPException:
            raise
        except NoSafetensors:
            raise HTTPException(422, "This model has no safetensors weights to read.") from None
        except (RepositoryNotFoundError, GatedRepoError):
            raise HTTPException(404, "Couldn't find that public model on the Hub.") from None
        except Exception:  # network trouble, odd files
            raise HTTPException(502, "Couldn't read the model from the Hub. Try again.") from None

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
