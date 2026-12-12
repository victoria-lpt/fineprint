"""Labelled synthetic derivatives of a base model, numpy only.

Each recipe takes the base tensors and a random generator and returns a Variant: the
derivative's tensors and storage dtypes, plus (rarely) a replacement base. Recipes work
tensor by tensor, so memory stays at about one extra copy of the model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from fineprint.model import layer_of
from fineprint.zones import ATTENTION, EMBED, HEAD, MLP, OUTPUT_PROJ

Tensors = dict[str, np.ndarray]
LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_TARGETS = (
    ("q_proj", "v_proj"),
    ("q_proj", "k_proj", "v_proj", "o_proj"),
    LINEAR,
    ("q_proj", "v_proj", "up_proj", "down_proj"),
)


@dataclass
class Variant:
    label: str
    recipe: str
    tensors: Tensors
    dtype: str | dict[str, str] = "BF16"
    base: tuple[Tensors, str] | None = None  # replacement base (tensors, dtype)
    copy: bool = False  # byte-for-byte copy of the base file


@dataclass
class Base:
    tensors: Tensors
    n_layers: int
    hidden: int
    names: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.names = list(self.tensors)


# ---------------------------------------------------------------- small helpers


def short(name: str) -> str:
    parts = [p for p in name.split(".") if p not in ("weight", "bias")]
    return parts[-1]


def is_embed(name: str) -> bool:
    return any(e in name for e in (*EMBED, *HEAD))


def depth(name: str, n_layers: int) -> float:
    i = layer_of(name)
    return 0.5 if i is None else i / max(1, n_layers - 1)


def scale_to(delta: np.ndarray, w: np.ndarray, rel: float) -> np.ndarray:
    nd = np.linalg.norm(delta)
    return delta * (rel * np.linalg.norm(w) / nd) if nd > 0 else delta


def log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(10 ** rng.uniform(lo, hi))


def decaying(rng: np.random.Generator, n: int, alpha: float) -> np.ndarray:
    return (np.arange(1, n + 1) ** -alpha).astype(np.float32) * rng.uniform(0.8, 1.2, n)


def lowrank(shape, r, rng, alpha) -> np.ndarray:
    m, n = shape
    b = rng.standard_normal((m, r), dtype=np.float32) * decaying(rng, r, alpha)
    return b @ rng.standard_normal((r, n), dtype=np.float32)


def fullrank(shape, rng, alpha, noise) -> np.ndarray:
    """Structured full-rank change: decaying spectrum plus a little iid noise."""
    m, n = shape
    r = min(m, n)
    d = (rng.standard_normal((m, r), dtype=np.float32) * decaying(rng, r, alpha)) @ (
        rng.standard_normal((r, n), dtype=np.float32) / np.sqrt(r)
    )
    d /= np.linalg.norm(d)
    iid = rng.standard_normal((m, n), dtype=np.float32)
    return d + noise * iid / np.linalg.norm(iid)


def jitter(rng: np.random.Generator, sigma: float) -> float:
    return float(np.exp(rng.normal(0, sigma)))


def map_tensors(base: Base, fn: Callable[[str, np.ndarray], np.ndarray | None]) -> Tensors:
    out = {}
    for n, w in base.tensors.items():
        d = fn(n, w)
        out[n] = w if d is None else (w + d).astype(np.float32)
    return out


# ---------------------------------------------------------------- change generators
# A generator maps (name, base weight) to a delta, or None for "unchanged".

Delta = Callable[[str, np.ndarray], np.ndarray | None]


def finetune_delta(base: Base, rng: np.random.Generator, level: float) -> Delta:
    """Full fine-tune: full-rank deltas, growing with depth, norms and vocab trained."""
    slope = rng.uniform(-0.3, 1.5)
    kind = {k: jitter(rng, 0.35) for k in (*LINEAR, "norm", "bias", "embed")}
    alpha = rng.uniform(0.1, 0.9)
    noise = rng.uniform(0.05, 0.6)
    frozen = set()
    if rng.random() < 0.15:
        frozen.add("vectors")
    if rng.random() < 0.25:
        frozen.add("embed")
    if rng.random() < 0.1:
        frozen |= set(MLP if rng.random() < 0.5 else ATTENTION)

    def delta(name: str, w: np.ndarray) -> np.ndarray | None:
        s = short(name)
        rel = level * (1 + slope * depth(name, base.n_layers)) * jitter(rng, 0.15)
        if w.ndim == 1:
            if "vectors" in frozen:
                return None
            return w * rng.standard_normal(w.shape, dtype=np.float32) * rel * kind["norm"]
        if is_embed(name):
            if "embed" in frozen:
                return None
            return scale_to(fullrank(w.shape, rng, alpha, noise), w, rel * kind["embed"])
        if s in frozen:
            return None
        return scale_to(fullrank(w.shape, rng, alpha, noise), w, rel * kind.get(s, 1.0))

    return delta


def lora_delta(base: Base, rng: np.random.Generator, level: float) -> Delta:
    targets = set(LORA_TARGETS[rng.integers(len(LORA_TARGETS))])
    rank = int(rng.choice([2, 4, 8, 16, 32, 64]))
    alpha = rng.uniform(0.3, 1.5)
    slope = rng.uniform(-0.3, 1.0)

    def delta(name: str, w: np.ndarray) -> np.ndarray | None:
        if w.ndim != 2 or short(name) not in targets or layer_of(name) is None:
            return None
        rel = level * (1 + slope * depth(name, base.n_layers)) * jitter(rng, 0.3)
        return scale_to(lowrank(w.shape, rank, rng, alpha), w, rel)

    return delta


def any_training(base: Base, rng: np.random.Generator) -> Delta:
    if rng.random() < 0.3:
        return lora_delta(base, rng, log_uniform(rng, -2.5, -1.0))
    return finetune_delta(base, rng, log_uniform(rng, -2.6, -1.0))


# ---------------------------------------------------------------- merges


def curve(rng: np.random.Generator) -> np.ndarray:
    """A mergekit-style gradient: a few anchor values interpolated across depth."""
    return rng.uniform(0, 1, rng.integers(2, 6))


def at(anchors: np.ndarray, x: float) -> float:
    return float(np.interp(x, np.linspace(0, 1, len(anchors)), anchors))


def trim(d: np.ndarray, density: float) -> np.ndarray:
    k = max(1, int(d.size * density))
    cut = np.partition(np.abs(d).ravel(), -k)[-k]
    return np.where(np.abs(d) >= cut, d, 0)


def ties(ds: list[np.ndarray], weights, density: float) -> np.ndarray:
    t = [trim(d, density) * w for d, w in zip(ds, weights, strict=True)]
    sign = np.sign(sum(t))
    agree = [np.where(np.sign(x) == sign, x, 0) for x in t]
    count = sum((x != 0).astype(np.float32) for x in agree)
    return sum(agree) / np.maximum(count, 1)


def dare(ds: list[np.ndarray], weights, drop: float, rng) -> np.ndarray:
    return sum(
        w * d * (rng.random(d.shape) >= drop) / (1 - drop) for d, w in zip(ds, weights, strict=True)
    )


def merge_delta(base: Base, rng: np.random.Generator) -> tuple[Delta, str]:
    parts = [any_training(base, rng), any_training(base, rng)]
    method = str(rng.choice(["slerp", "ties", "dare", "layerwise"]))
    with_base = method == "slerp" and rng.random() < 0.4  # second model is the base itself
    attn_t, mlp_t, other_t = curve(rng), curve(rng), curve(rng)
    weights = rng.uniform(0.3, 1.0, 2)
    density, drop = rng.uniform(0.2, 0.7), rng.uniform(0.3, 0.9)
    per_layer = rng.uniform(0, 1, base.n_layers + 1)

    def delta(name: str, w: np.ndarray) -> np.ndarray | None:
        ds = [p(name, w) for p in parts]
        ds = [np.zeros_like(w) if d is None else d for d in ds]
        if with_base:
            ds[1] = np.zeros_like(w)
        x = depth(name, base.n_layers)
        if method == "slerp":
            s = short(name)
            t = at(attn_t if s in ATTENTION else mlp_t if s in MLP else other_t, x)
            return (1 - t) * ds[0] + t * ds[1]
        if method == "layerwise":
            t = per_layer[layer_of(name) if layer_of(name) is not None else -1]
            return (1 - t) * ds[0] + t * ds[1]
        if method == "ties":
            return ties(ds, weights, density)
        return dare(ds, weights / weights.sum(), drop, rng)

    return delta, method


# ---------------------------------------------------------------- recipes


def grow_vocab(t: Tensors, rng, new_rows: int, fill: str) -> Tensors:
    out = dict(t)
    for n, w in t.items():
        if w.ndim == 2 and is_embed(n):
            if fill == "zeros":
                extra = np.zeros((new_rows, w.shape[1]), np.float32)
            else:
                extra = w.mean(0) + w.std() * rng.standard_normal((new_rows, w.shape[1]))
            out[n] = np.vstack([w, extra.astype(np.float32)])
    return out


def stored(rng: np.random.Generator) -> str:
    return str(rng.choice(["BF16"] * 8 + ["F32", "F16"]))


def exact_copy(base: Base, rng) -> Variant:
    return Variant("exact_copy", "copy", base.tensors, copy=True)


def same_weights(base: Base, rng) -> Variant:
    recipe = str(rng.choice(["f32", "pad", "pad+f32"]))
    t = base.tensors
    if "pad" in recipe:
        vocab = next(w.shape[0] for n, w in t.items() if is_embed(n) and w.ndim == 2)
        mult = int(rng.choice([64, 128, 256]))
        pad = int(rng.integers(1, 200)) if rng.random() < 0.3 else -vocab % mult or mult
        t = grow_vocab(t, rng, pad, "zeros" if rng.random() < 0.6 else "mean")
    return Variant("same_weights", recipe, t, "F32" if "f32" in recipe else "BF16")


def precision_change(base: Base, rng) -> Variant:
    """An F32 original stored in a smaller float format."""
    fine = {
        n: (w * (1 + rng.standard_normal(w.shape, dtype=np.float32) * 2**-10)).astype(np.float32)
        for n, w in base.tensors.items()
    }
    dtype = str(rng.choice(["BF16", "F16"]))
    return Variant("precision_change", f"f32->{dtype}", fine, dtype, base=(fine, "F32"))


def fp8(base: Base, rng) -> Variant:
    out, dtypes = {}, {}
    for n, w in base.tensors.items():
        out[n], dtypes[n] = w, "BF16"
        if w.ndim == 2 and layer_of(n) is not None:
            scale = np.float32(np.abs(w).max() / 448)
            out[n], dtypes[n] = w / scale, "F8_E4M3"
            sn = n.removesuffix(".weight") + ".weight_scale"
            out[sn], dtypes[sn] = np.array([scale], np.float32), "F32"
    return Variant("quantized", "fp8", out, dtypes)


def unrelated(base: Base, rng) -> Variant:
    def other(n: str, w: np.ndarray) -> np.ndarray:
        if w.ndim == 1:
            return (w.mean() + w.std() * rng.standard_normal(w.shape)).astype(np.float32) - w
        return (rng.standard_normal(w.shape, dtype=np.float32) * w.std()) - w

    return Variant("base_mismatch", "random", map_tensors(base, other))


def lora(base: Base, rng) -> Variant:
    d = lora_delta(base, rng, log_uniform(rng, -2.7, -0.9))
    return Variant("lora", "lora", map_tensors(base, d), stored(rng))


def finetune(base: Base, rng) -> Variant:
    tier = str(rng.choice(["light", "moderate", "heavy"]))
    lo, hi = {"light": (-3.2, -2.0), "moderate": (-2.0, -1.3), "heavy": (-1.3, -0.7)}[tier]
    d = finetune_delta(base, rng, log_uniform(rng, lo, hi))
    return Variant("full_finetune", tier, map_tensors(base, d), stored(rng))


def merge(base: Base, rng) -> Variant:
    d, method = merge_delta(base, rng)
    return Variant("merge", method, map_tensors(base, d), stored(rng))


def targeted_edit(base: Base, rng) -> Variant:
    """Rank-1 projection on output projections (and sometimes the embedding)."""
    r = rng.standard_normal(base.hidden).astype(np.float32)
    r /= np.linalg.norm(r)
    targets = set(OUTPUT_PROJ) if rng.random() < 0.6 else {str(rng.choice(["o_proj", "down_proj"]))}
    lo, hi = sorted(rng.integers(0, base.n_layers, 2))
    if rng.random() < 0.5:
        lo, hi = 0, base.n_layers - 1
    strength = rng.uniform(0.3, 1.0)
    with_embed = rng.random() < 0.3

    def delta(n: str, w: np.ndarray) -> np.ndarray | None:
        i = layer_of(n)
        if w.ndim != 2:
            return None
        if i is not None and short(n) in targets and lo <= i <= hi and w.shape[0] == len(r):
            return -strength * np.outer(r, r @ w)
        if with_embed and i is None and is_embed(n) and w.shape[1] == len(r):
            return -strength * np.outer(w @ r, r)
        return None

    return Variant("directional_edit", "rank1", map_tensors(base, delta))


def vocab_finetune(base: Base, rng) -> Variant:
    d = finetune_delta(base, rng, log_uniform(rng, -2.5, -1.0))
    t = grow_vocab(map_tensors(base, d), rng, int(rng.integers(100, 20000)), "mean")
    return Variant("vocab_finetune", "vocab", t, stored(rng))


RECIPES: dict[str, Callable[[Base, np.random.Generator], Variant]] = {
    "exact_copy": exact_copy,
    "same_weights": same_weights,
    "precision_change": precision_change,
    "quantized": fp8,
    "base_mismatch": unrelated,
    "lora": lora,
    "directional_edit": targeted_edit,
    "full_finetune": finetune,
    "merge": merge,
    "vocab_finetune": vocab_finetune,
}
