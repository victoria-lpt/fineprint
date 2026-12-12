"""A DiffReport as a fixed-length vector of numbers, for the change classifier.

The same function is used to build the training data and at inference time, so the two
can never drift apart. Missing values are NaN; the classifier handles them natively.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .compare import DiffReport, TensorDiff
from .zones import ATTENTION, MLP, ZONES, vocab_growth, zone_of, zone_scores

NAN = float("nan")
KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PACKED = ("qweight", "qzeros", ".absmax", ".quant_map", "quant_state", "weight_packed")
SCALES = ("weight_scale", "weight_scale_inv", "input_scale")
SPECTRUM_AT = (1, 3, 7, 15)


def _log(x: float) -> float:
    return float(np.log10(x + 1e-9))


def _stat(values: Iterable[float], fn, default: float = NAN) -> float:
    v = np.asarray(list(values), dtype=np.float64)
    return float(fn(v)) if v.size else default


def _share(flags: Iterable[bool]) -> float:
    return _stat(flags, np.mean)


def _layer_matrices(rep: DiffReport) -> list[TensorDiff]:
    return [t for t in rep.tensors if len(t.shape) == 2 and t.layer is not None]


def _per_layer(ts: list[TensorDiff], keep=lambda t: True) -> dict[int, float]:
    """Mean log relative change per layer index."""
    by: dict[int, list[float]] = {}
    for t in ts:
        if keep(t):
            by.setdefault(t.layer, []).append(_log(t.rel_delta))
    return {k: float(np.mean(v)) for k, v in sorted(by.items())}


def structure(rep: DiffReport) -> dict[str, float]:
    growth = vocab_growth(rep)
    n = max(1, len(rep.tensors))
    return {
        "identical_files": float(rep.reupload.identical),
        "dtype_changed": _share(t.dtype_a != t.dtype_b for t in rep.tensors),
        "fp8": float(any(t.dtype_a.startswith("F8") for t in rep.tensors)),
        "scales_added": float(any(x.endswith(SCALES) for x in rep.only_in_model)),
        "packed": float(any(p in x for x in rep.only_in_model for p in PACKED)),
        "vocab_growth": np.log2(growth[1] / growth[0]) if growth else 0.0,
        "shape_changed": len(rep.shape_mismatch) / n,
        "extra_tensors": len(rep.only_in_model) / n,
    }


def magnitude(rep: DiffReport) -> dict[str, float]:
    mats = _layer_matrices(rep)
    vectors = [t for t in rep.tensors if len(t.shape) == 1]
    rel = [_log(t.rel_delta) for t in mats]
    embed = [t for t in rep.tensors if zone_of(t, rep.n_layers) == "vocabulary"]
    out = {
        "changed_all": _share(t.changed for t in rep.tensors),
        "changed_matrices": _share(t.changed for t in mats),
        "changed_vectors": _share(t.changed for t in vectors),
        "rel_median": _stat(rel, np.median),
        "rel_p10": _stat(rel, lambda v: np.percentile(v, 10)),
        "rel_p90": _stat(rel, lambda v: np.percentile(v, 90)),
        "rel_max": _stat(rel, np.max),
        "rel_spread": _stat(rel, np.std),
        "cos_gap": _stat((_log(1 - t.cosine) for t in mats), np.median),
        "rel_vectors": _stat((_log(t.rel_delta) for t in vectors), np.median),
        "rel_embed": _stat((_log(t.rel_delta) for t in embed), np.max),
        "values_changed": _stat((t.frac_changed for t in mats if t.changed), np.median),
        "values_changed_p10": _stat(
            (t.frac_changed for t in mats if t.changed), lambda v: np.percentile(v, 10)
        ),
    }
    for kind in KINDS:
        out[f"changed_{kind}"] = _share(t.changed for t in mats if t.short == kind)
    return out


def placement(rep: DiffReport) -> dict[str, float]:
    """Where the change sits: zones, trend with depth, attention vs MLP."""
    mats = _layer_matrices(rep)
    zones = zone_scores(rep, vocab_growth(rep) is not None)
    out = {f"zone_{z}": zones[z] for z in ZONES}
    layers = _per_layer(mats)
    if len(layers) >= 3:
        depth = np.array(list(layers)) / max(1, rep.n_layers - 1)
        level = np.array(list(layers.values()))
        out["depth_slope"] = float(np.polyfit(depth, level, 1)[0])
        out["depth_roughness"] = float(np.mean(np.abs(np.diff(level, 2))))
        out["depth_range"] = float(level.max() - level.min())
    else:
        out.update(depth_slope=NAN, depth_roughness=NAN, depth_range=NAN)
    out["layers_untouched"] = _share(
        not any(t.changed for t in mats if t.layer == i) for i in layers
    )
    attn = _per_layer(mats, lambda t: t.short in ATTENTION)
    mlp = _per_layer(mats, lambda t: t.short in MLP)
    both = sorted(set(attn) & set(mlp))
    ratio = [attn[i] - mlp[i] for i in both]
    out["attn_vs_mlp"] = _stat(ratio, np.mean)
    out["attn_vs_mlp_spread"] = _stat(ratio, np.std)
    return out


def shape_of_change(rep: DiffReport) -> dict[str, float]:
    """Rank and singular-value decay of the change on the deep row blocks."""
    ranked = [t for t in rep.tensors if t.eff_rank is not None and t.spectrum]
    share = [t.eff_rank / t.rows_read for t in ranked]
    out = {
        "rank_share": _stat(share, np.median),
        "rank_share_min": _stat(share, np.min),
        "rank_share_max": _stat(share, np.max),
        "rank_log": _stat((np.log2(1 + t.eff_rank) for t in ranked), np.median),
        "spectrum_mean": _stat((np.mean(t.spectrum) for t in ranked), np.median),
    }
    for i in SPECTRUM_AT:
        out[f"spectrum_{i}"] = _stat(
            (t.spectrum[i] for t in ranked if len(t.spectrum) > i), np.median
        )
    return out


GROUPS = (structure, magnitude, placement, shape_of_change)


def feature_dict(rep: DiffReport) -> dict[str, float]:
    out: dict[str, float] = {}
    for group in GROUPS:
        out.update(group(rep))
    return out


def features(rep: DiffReport) -> np.ndarray:
    """The report as a vector, ordered like FEATURE_NAMES."""
    d = feature_dict(rep)
    return np.array([d[n] for n in FEATURE_NAMES], dtype=np.float64)


def _names() -> tuple[str, ...]:
    from .compare import ReuploadCheck

    empty = DiffReport("", "", [], ReuploadCheck(False, 0, 0, ""))
    return tuple(feature_dict(empty))


FEATURE_NAMES = _names()
