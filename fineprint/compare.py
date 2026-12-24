"""Compare two models: free re-upload check from file hashes, then sampled weight deltas."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from threadpoolctl import threadpool_limits

from . import adapter
from .adapter import AdapterInfo
from .model import ModelIndex, build_index, layer_of, tensor_kind
from .plan import Slice, make_plan
from .safetensors_io import read_rows
from .sources import FileInfo, Source

if TYPE_CHECKING:
    from .verdict import Verdict

CHANGED = 1e-6  # relative delta below this counts as unchanged
MIN_RANK_ROWS = 16  # row blocks at least this tall get a spectrum / effective rank
# Relative spacing of representable numbers (upper bound) per storage dtype: rounding a
# changed weight back to this dtype adds full-rank noise that must not count as "rank".
ULP_REL = {"BF16": 2.0**-7, "F16": 2.0**-10, "F32": 2.0**-23, "F64": 2.0**-52}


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
    eff_rank: int | None = None  # rank of the change above rounding noise (deep probes only)
    spectrum: list[float] | None = None  # top singular values of the change, normalised
    frac_changed: float = 0.0  # share of the sampled values that differ at all

    @property
    def changed(self) -> bool:
        return self.rel_delta > CHANGED

    @property
    def short(self) -> str:
        """Short tensor type, e.g. 'q_proj', 'embed_tokens', 'input_layernorm'."""
        parts = [p for p in self.name.split(".") if p not in ("weight", "bias")]
        return parts[-1] if parts else self.name


@dataclass
class DiffReport:
    model: str
    base: str
    declared_base: list[str]
    reupload: ReuploadCheck
    claimed_relation: str | None = None
    claim_in_card: bool = False  # written by the author, not guessed by the Hub
    adapter_only: bool = False  # the weights are a separate adapter, e.g. an unmerged LoRA
    adapter: AdapterInfo | None = None  # set when that adapter is a LoRA we can read
    tensors: list[TensorDiff] = field(default_factory=list)
    only_in_model: list[str] = field(default_factory=list)
    only_in_base: list[str] = field(default_factory=list)
    shape_mismatch: list[str] = field(default_factory=list)
    shape_changes: dict[str, tuple[list[int], list[int]]] = field(default_factory=dict)
    n_layers: int = 0
    bytes_read: int = 0
    model_bytes: int = 0
    seconds: float = 0.0
    verdict: Verdict | None = None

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


def _delta(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Relative change, cosine similarity and share of changed values from a to b."""
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    na = np.linalg.norm(a64)
    d = np.linalg.norm(b64 - a64)
    rel = float(d / na) if na > 0 else float(d > 0)
    nb = np.linalg.norm(b64)
    cos = float(a64 @ b64 / (na * nb)) if na > 0 and nb > 0 else float(na == nb)
    frac = float(np.mean(a64 != b64)) if a64.size else 0.0
    return rel, cos, frac


def change_rank(
    model_rows: np.ndarray, base_rows: np.ndarray, dtype: str
) -> tuple[int, list[float]]:
    """Effective rank of the change on a block of rows, ignoring rounding noise.

    Returns (rank, top-16 singular values normalised to the largest). The rank is the
    smallest r whose leftover energy is within 1 % of the total, or within twice the
    energy that rounding to the model's storage dtype would add, whichever is larger.
    """
    d = model_rows.astype(np.float64) - base_rows.astype(np.float64)
    s = np.linalg.svd(d, compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return 0, []
    energy = s**2
    total = energy.sum()
    noise = (
        2 * (ULP_REL.get(dtype, 0.0) ** 2 / 12) * float((model_rows.astype(np.float64) ** 2).sum())
    )
    thr = max(0.01 * total, noise)
    tail = total - np.cumsum(energy)  # tail[r-1] = energy left after keeping r values
    rank = int(np.argmax(tail <= thr)) + 1 if (tail <= thr).any() else len(s)
    if total <= noise:  # the whole change is at the rounding-noise level
        rank = 0
    return rank, [float(x) for x in (s[:16] / s[0])]


def claimed_relation(src: Source) -> str | None:
    fn = getattr(src, "declared_relation", None)
    return fn() if callable(fn) else None


def claim_in_card(src: Source) -> bool:
    fn = getattr(src, "relation_in_card", None)
    return fn() if callable(fn) else False


def measure_adapter(
    rep: DiffReport, model_src: Source, base_src: Source, b: ModelIndex, **options
) -> bool:
    """Fill the report from a separate LoRA file; False if it can't be read as one."""
    config = adapter.load_config(model_src)
    found = config and adapter.inspect(model_src, base_src, b, config, **options)
    if not found:
        return False
    rep.adapter, changes = found
    rep.tensors = []
    rep.n_layers = b.n_layers
    rep.model_bytes = adapter.file_size(model_src)
    for name, old, new in changes:
        info = b.tensors[name]
        rel, cos, frac = _delta(old, new)
        rep.tensors.append(
            TensorDiff(
                name,
                tensor_kind(name),
                layer_of(name),
                list(info.shape),
                info.dtype,
                info.dtype,
                old.shape[0],
                rel,
                cos,
                frac_changed=frac,
            )
        )
    return True


def diff(
    model_src: Source,
    base_src: Source,
    k: int = 4,
    budget: int = 24 * 2**20,
    workers: int = 16,
    seed: int = 0,
    force: bool = False,
    deep_k: int = 64,
    judged: bool = True,
) -> DiffReport:
    """Measure how a model differs from its base; `judged` also adds the verdict."""
    from .verdict import judge

    t0 = time.perf_counter()
    rep = DiffReport(
        model=model_src.id,
        base=base_src.id,
        declared_base=adapter.declared_base(model_src),
        reupload=reupload_check(model_src.files(), base_src.files()),
        claimed_relation=claimed_relation(model_src),
        claim_in_card=claim_in_card(model_src),
    )
    if rep.reupload.identical and not force:
        rep.seconds = time.perf_counter() - t0
        rep.bytes_read = model_src.bytes_read + base_src.bytes_read
        rep.verdict = judge(rep) if judged else None
        return rep

    b: ModelIndex = build_index(base_src)
    rep.adapter_only = adapter.holds_only_adapter(model_src)
    lora_options = {
        "k": k,
        "budget": min(budget, adapter.BUDGET),
        "workers": workers,
        "seed": seed,
    }
    if rep.adapter_only and measure_adapter(rep, model_src, base_src, b, **lora_options):
        rep.bytes_read = model_src.bytes_read + base_src.bytes_read
        rep.seconds = time.perf_counter() - t0
        rep.verdict = judge(rep) if judged else None
        return rep

    m: ModelIndex = build_index(model_src)
    rep.model_bytes = m.total_bytes
    rep.n_layers = max(m.n_layers, b.n_layers)
    shared = sorted(set(m.tensors) & set(b.tensors))
    rep.only_in_model = sorted(set(m.tensors) - set(b.tensors))
    rep.only_in_base = sorted(set(b.tensors) - set(m.tensors))
    same_shape = []
    for n in shared:
        if m.tensors[n].shape == b.tensors[n].shape:
            same_shape.append(n)
        else:
            rep.shape_mismatch.append(n)
            rep.shape_changes[n] = (list(b.tensors[n].shape), list(m.tensors[n].shape))

    plan = make_plan(m, same_shape, k=k, budget=budget, seed=seed, deep_k=deep_k)

    def one(s: Slice) -> TensorDiff:
        ti, tb = m.tensors[s.name], b.tensors[s.name]
        fa, fb = m.file_of[s.name], b.file_of[s.name]
        xa = read_rows(lambda st, n: model_src.read_range(fa, st, n), ti, s.row0, s.k)
        xb = read_rows(lambda st, n: base_src.read_range(fb, st, n), tb, s.row0, s.k)
        rel, cos, frac = _delta(xb, xa)
        td = TensorDiff(
            s.name,
            tensor_kind(s.name),
            layer_of(s.name),
            list(ti.shape),
            ti.dtype,
            tb.dtype,
            xa.shape[0],
            rel,
            cos,
            frac_changed=frac,
        )
        if td.changed and len(ti.shape) == 2 and xa.shape[0] >= MIN_RANK_ROWS:
            td.eff_rank, td.spectrum = change_rank(xa, xb, ti.dtype)
        return td

    # The work is many small matrices read over the network: one BLAS thread per reader
    # thread, or idle BLAS threads spin and burn CPU (badly so on small hosts).
    with threadpool_limits(1), ThreadPoolExecutor(workers) as ex:
        rep.tensors = list(ex.map(one, plan))
    if not any(t.changed for t in rep.tensors):
        # An unchanged copy of the base may sit next to a LoRA, which is then the real change.
        measure_adapter(rep, model_src, base_src, b, **lora_options)
    rep.bytes_read = model_src.bytes_read + base_src.bytes_read
    rep.seconds = time.perf_counter() - t0
    rep.verdict = judge(rep) if judged else None
    return rep
