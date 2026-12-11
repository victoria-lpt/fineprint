"""Compare two models: free re-upload check from file hashes, then sampled weight deltas."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np

from .model import ModelIndex, build_index, layer_of, tensor_kind
from .plan import Slice, make_plan
from .safetensors_io import read_rows
from .sources import FileInfo, Source

CHANGED = 1e-6  # relative delta below this counts as unchanged


@dataclass
class ReuploadCheck:
    identical: bool
    matching_files: int
    weight_files: int
    note: str


def reupload_check(a: list[FileInfo], b: list[FileInfo]) -> ReuploadCheck:
    """Identical if every weight file of A has a byte-identical file (same sha256) in B."""
    wa = [f for f in a if f.name.endswith(".safetensors")]
    shas_b = {f.sha256 for f in b if f.name.endswith(".safetensors") and f.sha256}
    if not wa or any(f.sha256 is None for f in wa):
        return ReuploadCheck(False, 0, len(wa), "no hashes available")
    match = sum(1 for f in wa if f.sha256 in shas_b)
    ident = match == len(wa) and len(shas_b) == len(wa)
    note = "all weight files identical" if ident else f"{match}/{len(wa)} weight files identical"
    return ReuploadCheck(ident, match, len(wa), note)


@dataclass
class TensorDiff:
    name: str
    kind: str
    layer: int | None
    shape: list[int]
    dtype_a: str
    dtype_b: str
    rows_read: int
    rel_delta: float
    cosine: float

    @property
    def changed(self) -> bool:
        return self.rel_delta > CHANGED


@dataclass
class DiffReport:
    model: str
    base: str
    declared_base: list[str]
    reupload: ReuploadCheck
    tensors: list[TensorDiff] = field(default_factory=list)
    only_in_model: list[str] = field(default_factory=list)
    only_in_base: list[str] = field(default_factory=list)
    shape_mismatch: list[str] = field(default_factory=list)
    bytes_read: int = 0
    model_bytes: int = 0
    seconds: float = 0.0

    def per_layer(self) -> list[float]:
        """Max relative delta per layer index (missing layers are NaN)."""
        n = 1 + max((t.layer for t in self.tensors if t.layer is not None), default=-1)
        out = [float("nan")] * n
        for t in self.tensors:
            if t.layer is not None:
                v = out[t.layer]
                out[t.layer] = t.rel_delta if np.isnan(v) else max(v, t.rel_delta)
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["per_layer"] = [None if np.isnan(v) else v for v in self.per_layer()]
        return d


def _delta(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    na = np.linalg.norm(a64)
    d = np.linalg.norm(b64 - a64)
    rel = float(d / na) if na > 0 else float(d > 0)
    nb = np.linalg.norm(b64)
    cos = float(a64 @ b64 / (na * nb)) if na > 0 and nb > 0 else float(na == nb)
    return rel, cos


def diff(
    model_src: Source,
    base_src: Source,
    k: int = 4,
    budget: int = 24 * 2**20,
    workers: int = 16,
    seed: int = 0,
    force: bool = False,
) -> DiffReport:
    t0 = time.perf_counter()
    rep = DiffReport(
        model=model_src.id,
        base=base_src.id,
        declared_base=model_src.declared_base(),
        reupload=reupload_check(model_src.files(), base_src.files()),
    )
    if rep.reupload.identical and not force:
        rep.seconds = time.perf_counter() - t0
        rep.bytes_read = model_src.bytes_read + base_src.bytes_read
        return rep

    m: ModelIndex = build_index(model_src)
    b: ModelIndex = build_index(base_src)
    rep.model_bytes = m.total_bytes
    shared = sorted(set(m.tensors) & set(b.tensors))
    rep.only_in_model = sorted(set(m.tensors) - set(b.tensors))
    rep.only_in_base = sorted(set(b.tensors) - set(m.tensors))
    same_shape = []
    for n in shared:
        (same_shape if m.tensors[n].shape == b.tensors[n].shape else rep.shape_mismatch).append(n)

    plan = make_plan(m, same_shape, k=k, budget=budget, seed=seed)

    def one(s: Slice) -> TensorDiff:
        ti, tb = m.tensors[s.name], b.tensors[s.name]
        fa, fb = m.file_of[s.name], b.file_of[s.name]
        xa = read_rows(lambda st, n: model_src.read_range(fa, st, n), ti, s.row0, s.k)
        xb = read_rows(lambda st, n: base_src.read_range(fb, st, n), tb, s.row0, s.k)
        rel, cos = _delta(xb, xa)
        return TensorDiff(
            s.name,
            tensor_kind(s.name),
            layer_of(s.name),
            list(ti.shape),
            ti.dtype,
            tb.dtype,
            xa.shape[0],
            rel,
            cos,
        )

    with ThreadPoolExecutor(workers) as ex:
        rep.tensors = list(ex.map(one, plan))
    rep.bytes_read = model_src.bytes_read + base_src.bytes_read
    rep.seconds = time.perf_counter() - t0
    return rep
