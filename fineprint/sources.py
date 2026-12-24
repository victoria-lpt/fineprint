"""Where model files come from: the Hugging Face Hub (range requests) or a local folder.

Both expose the same small interface so the rest of the code never knows the difference,
and tests run fully offline against local fixtures.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx


@dataclass(frozen=True)
class FileInfo:
    name: str
    size: int | None
    sha256: str | None  # LFS sha256 from Hub metadata, or computed for local files


class Source(Protocol):
    id: str
    bytes_read: int

    def files(self) -> list[FileInfo]: ...
    def read_range(self, filename: str, start: int, length: int) -> bytes: ...
    def read_small(self, filename: str) -> bytes: ...
    def declared_base(self) -> list[str]: ...


class _Counter:
    def __init__(self) -> None:
        self.bytes_read = 0
        self._lock = threading.Lock()

    def _count(self, n: int) -> None:
        with self._lock:
            self.bytes_read += n


def _base_from_readme(text: str) -> list[str]:
    """Pull base_model out of README YAML front matter without a YAML dependency."""
    if not text.startswith("---"):
        return []
    end = text.find("\n---", 3)
    front = text[3:end] if end > 0 else ""
    out: list[str] = []
    lines = front.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("base_model:"):
            val = line.split(":", 1)[1].strip()
            if val:
                out.append(val.strip("'\""))
            else:
                for nxt in lines[i + 1 :]:
                    s = nxt.strip()
                    if not s.startswith("- "):
                        break
                    out.append(s[2:].strip().strip("'\""))
    return out


@dataclass
class LocalSource(_Counter):
    """A folder with safetensors files (and optionally README.md / index json)."""

    path: Path
    id: str = ""
    _sha: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _Counter.__init__(self)
        self.path = Path(self.path)
        self.id = self.id or str(self.path)

    def files(self) -> list[FileInfo]:
        out = []
        for p in sorted(self.path.iterdir()):
            if p.is_file():
                if p.suffix == ".safetensors" and p.name not in self._sha:
                    h = hashlib.sha256()
                    with p.open("rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            h.update(chunk)
                    self._sha[p.name] = h.hexdigest()
                out.append(FileInfo(p.name, p.stat().st_size, self._sha.get(p.name)))
        return out

    def read_range(self, filename: str, start: int, length: int) -> bytes:
        with (self.path / filename).open("rb") as f:
            f.seek(start)
            b = f.read(length)
        self._count(len(b))
        return b

    def read_small(self, filename: str) -> bytes:
        return (self.path / filename).read_bytes()

    def declared_base(self) -> list[str]:
        readme = self.path / "README.md"
        return _base_from_readme(readme.read_text(errors="replace")) if readme.exists() else []


class RangeNotSupported(RuntimeError):
    pass


class HubSource(_Counter):
    """A Hub model repo. Metadata via the Hub API; weights via HTTP Range requests only."""

    def __init__(
        self,
        repo_id: str,
        revision: str | None = None,
        token: str | None = None,
        timeout: float = 30.0,
        anonymous: bool = False,
    ) -> None:
        """`anonymous` never sends a token, so only public models can be read."""
        super().__init__()
        from huggingface_hub import HfApi, get_token

        self.id = repo_id
        self.revision = revision
        self._token = None if anonymous else token or os.environ.get("HF_TOKEN") or get_token()
        self._api = HfApi(token=False if anonymous else self._token)
        headers = {"User-Agent": "fineprint/0.1"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        limits = httpx.Limits(max_connections=32)
        self._http = httpx.Client(
            follow_redirects=True, timeout=timeout, headers=headers, limits=limits
        )
        # Signed storage URLs found after the Hub's redirect, cached per file so later range
        # reads skip the redirect. Requests to them never carry the Hub token.
        self._cdn = httpx.Client(
            timeout=timeout, headers={"User-Agent": headers["User-Agent"]}, limits=limits
        )
        self._final: dict[str, str] = {}
        self._info = None

    def _model_info(self):
        if self._info is None:
            self._info = self._api.model_info(self.id, revision=self.revision, files_metadata=True)
        return self._info

    def files(self) -> list[FileInfo]:
        out = []
        for s in self._model_info().siblings or []:
            lfs = getattr(s, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs else None
            out.append(FileInfo(s.rfilename, getattr(s, "size", None), sha))
        return out

    def _url(self, filename: str) -> str:
        from huggingface_hub import hf_hub_url

        return hf_hub_url(self.id, filename, revision=self.revision)

    def read_range(self, filename: str, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        rng = f"bytes={start}-{start + length - 1}"
        delay = 1.0
        for attempt in range(5):
            cached = self._final.get(filename)
            if cached:
                r = self._cdn.get(cached, headers={"Range": rng})
                if r.status_code in (401, 403, 404, 410):  # signed URL expired: re-resolve
                    self._final.pop(filename, None)
                    continue
            else:
                r = self._http.get(self._url(filename), headers={"Range": rng})
                if r.status_code == 206 and r.history:
                    self._final[filename] = str(r.url)
            if r.status_code == 206:
                self._count(len(r.content))
                return r.content
            if r.status_code == 200:
                raise RangeNotSupported(f"server ignored Range for {filename}")
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(delay)
                delay *= 2
                continue
            r.raise_for_status()
        raise RuntimeError("unreachable")

    def read_small(self, filename: str) -> bytes:
        r = self._http.get(self._url(filename))
        r.raise_for_status()
        self._count(len(r.content))
        return r.content

    def declared_relation(self) -> str | None:
        """What the Hub says this model is relative to its base: finetune, adapter,
        quantized or merge (from tags like base_model:quantized:org/name)."""
        for t in self._model_info().tags or []:
            parts = t.split(":")
            if len(parts) == 3 and parts[0] == "base_model":
                return parts[1]
        return None

    def relation_in_card(self) -> bool:
        """Did the author write that relation? If not, the Hub guessed it."""
        card = self._model_info().card_data
        return bool(card and card.get("base_model_relation"))

    def declared_base(self) -> list[str]:
        info = self._model_info()
        card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
        base = None
        if card is not None:
            base = card.get("base_model") if hasattr(card, "get") else None
        if base is None:
            tags = [t for t in (info.tags or []) if t.startswith("base_model:")]
            # tags look like base_model:org/name or base_model:finetune:org/name
            return sorted({t.split(":")[-1] for t in tags})
        return [base] if isinstance(base, str) else list(base)


def open_source(ref: str, revision: str | None = None) -> Source:
    """A local directory path, or a Hub repo id."""
    p = Path(ref).expanduser()
    if p.is_dir():
        return LocalSource(p)
    return HubSource(ref, revision=revision)


def load_index(src: Source) -> dict[str, str] | None:
    """weight_map from model.safetensors.index.json when the model is sharded."""
    names = {f.name for f in src.files()}
    if "model.safetensors.index.json" not in names:
        return None
    return json.loads(src.read_small("model.safetensors.index.json"))["weight_map"]
