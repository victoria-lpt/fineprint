"""Where in the model a tensor lives: vocabulary, early/middle/late layers, or output."""

from __future__ import annotations

import statistics

from .compare import DiffReport, TensorDiff

ZONES = ("vocabulary", "early", "middle", "late", "output")
EMBED = ("embed_tokens", "wte", "word_embeddings", "tok_embeddings")
HEAD = ("lm_head", "embed_out")
ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "query_key_value"}
MLP = {"gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2", "c_fc", "w1", "w2", "w3"}
OUTPUT_PROJ = {"o_proj", "down_proj", "dense", "c_proj", "out_proj"}


def zone_of(t: TensorDiff, n_layers: int) -> str | None:
    if t.layer is not None:
        third = max(1, n_layers) / 3
        return ("early", "middle", "late")[min(2, int(t.layer // third))]
    if any(e in t.name for e in EMBED):
        return "vocabulary"
    if any(h in t.name for h in HEAD) or t.name.endswith("norm.weight"):
        return "output"
    return None


def vocab_growth(rep: DiffReport) -> tuple[int, int] | None:
    """(old, new) row count of the embedding table if it was resized."""
    return next(
        (
            (old[0], new[0])
            for name, (old, new) in rep.shape_changes.items()
            if any(e in name for e in EMBED) and old and new and old[0] != new[0]
        ),
        None,
    )


def zone_scores(rep: DiffReport, vocab_grew: bool) -> dict[str, float]:
    """Mean relative change per zone, scaled so the most-changed zone is 1."""
    values: dict[str, list[float]] = {z: [] for z in ZONES}
    for t in rep.tensors:
        z = zone_of(t, rep.n_layers)
        if z:
            values[z].append(t.rel_delta)
    raw = {z: statistics.fmean(v) if v else 0.0 for z, v in values.items()}
    if vocab_grew:
        raw["vocabulary"] = max(raw.values()) or 1.0
    top = max(raw.values())
    return {z: v / top if top > 0 else 0.0 for z, v in raw.items()}
