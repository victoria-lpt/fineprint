"""Turn measured differences into a plain-language verdict.

Facts are computed once from a DiffReport; then an ordered list of small rules is tried
and the first one that applies wins. Adding a new kind of verdict means adding a rule,
not editing the others.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass, field

from .compare import ULP_REL, DiffReport, TensorDiff

ZONES = ("vocabulary", "early", "middle", "late", "output")
ZONE_NAMES = {
    "vocabulary": "vocabulary",
    "early": "early layers",
    "middle": "middle layers",
    "late": "late layers",
    "output": "output",
}
STRONG_ZONE = 0.5  # zones at or above this share of the top zone count as "changed"

EMBED = ("embed_tokens", "wte", "word_embeddings", "tok_embeddings")
HEAD = ("lm_head", "embed_out")
OUTPUT_PROJ = {"o_proj", "down_proj", "dense", "c_proj", "out_proj"}
PACKED = ("qweight", "qzeros", ".absmax", ".quant_map", "quant_state", "weight_packed")
SCALES = ("weight_scale", "weight_scale_inv", "input_scale")
QUANT_ULP = {**ULP_REL, "F8_E4M3": 2.0**-3, "F8_E5M2": 2.0**-2}


@dataclass
class Verdict:
    label: str  # machine label, e.g. "lora", "full_finetune"
    title: str  # one line, e.g. "Light fine-tune (LoRA) of SmolLM2-135M"
    explanation: str  # one or two plain sentences
    confidence: str  # "high" | "medium"
    category: str  # copy | precision | trained | unrelated
    zones: dict[str, float] = field(default_factory=dict)  # 0..1 intensity per zone
    where: str = ""  # e.g. "vocabulary and early layers"
    claim_warning: str | None = None
    evidence: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- zones


def zone_of(t: TensorDiff, n_layers: int) -> str | None:
    if t.layer is not None:
        third = max(1, n_layers) / 3
        return ("early", "middle", "late")[min(2, int(t.layer // third))]
    if any(e in t.name for e in EMBED):
        return "vocabulary"
    if any(h in t.name for h in HEAD) or t.name.endswith("norm.weight"):
        return "output"
    return None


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


def describe_where(zones: dict[str, float]) -> str:
    if not zones or max(zones.values()) == 0:
        return "nothing"
    strong = [z for z in ZONES if zones[z] >= STRONG_ZONE]
    if len(strong) >= 4:
        top = max(ZONES, key=lambda z: zones[z])
        return f"everywhere, most in the {ZONE_NAMES[top]}"
    names = [ZONE_NAMES[z] for z in strong]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


# ---------------------------------------------------------------- facts


@dataclass
class Facts:
    """Everything the rules need, computed once."""

    rep: DiffReport
    base: str
    changed: list[TensorDiff]
    matrices: list[TensorDiff]  # 2-D weights outside the embedding table
    vocab_growth: tuple[int, int] | None
    zones: dict[str, float]
    where: str
    norms_changed: bool  # 1-D tensors (norm gains, biases) moved: adapters never do that
    rank: float | None  # median effective rank of the change on deep row blocks
    rank_rows: float | None  # median height of those row blocks
    kinds: list[str]  # short names of changed 2-D tensors

    @classmethod
    def from_report(cls, rep: DiffReport) -> Facts:
        growth = next(
            (
                (old[0], new[0])
                for name, (old, new) in rep.shape_changes.items()
                if any(e in name for e in EMBED) and old and new and old[0] != new[0]
            ),
            None,
        )
        zones = zone_scores(rep, growth is not None)
        changed = [t for t in rep.tensors if t.changed]
        ranked = [t for t in changed if t.eff_rank is not None]
        return cls(
            rep=rep,
            base=rep.base.rstrip("/").split("/")[-1],
            changed=changed,
            matrices=[
                t
                for t in rep.tensors
                if len(t.shape) == 2 and zone_of(t, rep.n_layers) != "vocabulary"
            ],
            vocab_growth=growth,
            zones=zones,
            where=describe_where(zones),
            norms_changed=any(len(t.shape) == 1 for t in changed),
            rank=statistics.median(t.eff_rank for t in ranked) if ranked else None,
            rank_rows=statistics.median(t.rows_read for t in ranked) if ranked else None,
            kinds=sorted({t.short for t in changed if len(t.shape) == 2}),
        )

    def verdict(self, label, title, explanation, confidence, category, evidence=()) -> Verdict:
        summary = f"{len(self.changed)} of {len(self.rep.tensors)} sampled tensors changed"
        return Verdict(
            label,
            title,
            explanation,
            confidence,
            category,
            self.zones,
            self.where,
            evidence=[summary, *evidence],
        )


# ---------------------------------------------------------------- rules

Rule = Callable[[Facts], Verdict | None]


def exact_copy(f: Facts) -> Verdict | None:
    if not f.rep.reupload.identical:
        return None
    v = f.verdict(
        "exact_copy",
        f"Exact copy of {f.base}",
        "The weight files are byte-for-byte identical. Nothing was changed.",
        "high",
        "copy",
        [f.rep.reupload.note],
    )
    v.zones, v.where = dict.fromkeys(ZONES, 0.0), "nothing"
    return v


def packed_quantization(f: Facts) -> Verdict | None:
    if not any(p in n for n in f.rep.only_in_model for p in PACKED):
        return None
    return f.verdict(
        "quantized",
        f"Quantized copy of {f.base}",
        "Weights packed into low-bit integers to save memory. Expect a small quality loss.",
        "high",
        "precision",
        ["packed quantized weight tensors present"],
    )


def fp8_quantization(f: Facts) -> Verdict | None:
    fp8 = any(t.dtype_a.startswith("F8") for t in f.rep.tensors)
    if not (fp8 and any(n.endswith(SCALES) for n in f.rep.only_in_model)):
        return None
    return f.verdict(
        "quantized",
        f"8-bit copy of {f.base}",
        "Weights stored in FP8 with scale factors: about half the size, nearly identical "
        "behaviour.",
        "high",
        "precision",
        ["FP8 weights with separate scale tensors"],
    )


def base_mismatch(f: Facts) -> Verdict | None:
    if not f.matrices:
        return None
    similarity = statistics.median(t.cosine for t in f.matrices)
    if similarity >= 0.5:  # fine-tunes stay near 1, unrelated models sit near 0
        return None
    return f.verdict(
        "base_mismatch",
        f"Doesn't match {f.base}",
        "Its weights are unrelated to the declared base model.",
        "high",
        "unrelated",
        [f"median weight similarity to the base: {similarity:.2f}"],
    )


def same_weights(f: Facts) -> Verdict | None:
    if f.changed:
        return None
    notes, evidence = [], []
    recast = sorted({(t.dtype_b, t.dtype_a) for t in f.rep.tensors if t.dtype_a != t.dtype_b})
    if recast:
        old, new = recast[0]
        notes.append(f"Stored as {new} instead of {old}.")
        evidence.append(f"dtype {old} → {new} without changing values")
    if f.vocab_growth:
        old, new = f.vocab_growth
        notes.append(f"The vocabulary table was resized from {old:,} to {new:,} rows.")
        evidence.append("embedding shape changed, all shared weights identical")
    return f.verdict(
        "same_weights",
        f"Same weights as {f.base}",
        " ".join(["Re-saved without changing any weights.", *notes]),
        "high",
        "copy",
        evidence,
    )


def precision_change(f: Facts) -> Verdict | None:
    if not all(t.dtype_a != t.dtype_b for t in f.changed):
        return None
    new, old = f.changed[0].dtype_a, f.changed[0].dtype_b
    biggest = max(t.rel_delta for t in f.changed)
    # Re-casting moves each weight by at most about half a unit in the last place.
    if biggest >= 0.6 * QUANT_ULP.get(new, 0.0):
        return None
    return f.verdict(
        "precision_change",
        f"Precision change of {f.base}",
        f"Stored as {new} instead of {old}. No training.",
        "high",
        "precision",
        [f"stored as {new} instead of {old}; max change {biggest:.4f}"],
    )


def low_rank(f: Facts) -> Verdict | None:
    if f.rank is None or f.rank_rows is None:
        return None
    # A merged adapter leaves norms and the vocabulary alone and has a low-rank change.
    adapter_shape = not f.norms_changed and not f.vocab_growth
    if not (f.rank <= max(1, f.rank_rows / 4) or (adapter_shape and f.rank <= f.rank_rows / 2)):
        return None
    evidence = [f"rank of the change ≈ {f.rank:g} (measured on {f.rank_rows:g}-row blocks)"]
    if not f.norms_changed:
        evidence.append("norm and bias vectors untouched")
    if f.rank <= 1 and set(f.kinds) <= OUTPUT_PROJ:
        layers = len({t.layer for t in f.changed if t.layer is not None})
        return f.verdict(
            "directional_edit",
            f"Targeted edit of {f.base}",
            f"A single-direction (rank-1) edit in {layers} layers' output projections, "
            "without training.",
            "medium",
            "trained",
            evidence,
        )
    target = ", ".join(f.kinds) if len(f.kinds) <= 4 else "all weight matrices"
    return f.verdict(
        "lora",
        f"Light fine-tune (LoRA) of {f.base}",
        f"A small low-rank update (about rank {round(f.rank)}) was merged into {target}. "
        "Changes style more than knowledge.",
        "medium",
        "trained",
        evidence,
    )


def finetune(f: Facts) -> Verdict:
    rels = [t.rel_delta for t in f.matrices if t.changed] or [t.rel_delta for t in f.changed]
    median = statistics.median(rels)
    evidence = [f"median relative change of weight matrices: {median:.3f}"]
    if f.rank is not None:
        evidence.append(f"rank of the change ≈ {f.rank:g} (measured on {f.rank_rows:g}-row blocks)")
    recast = next((t for t in f.changed if t.dtype_a != t.dtype_b), None)
    if recast:
        evidence.append(f"also stored as {recast.dtype_a} instead of {recast.dtype_b}")
    if f.vocab_growth:
        added = f.vocab_growth[1] - f.vocab_growth[0]
        return f.verdict(
            "vocab_finetune",
            f"Vocabulary-extended fine-tune of {f.base}",
            f"Added {added:,} tokens to the vocabulary and trained further; changed {f.where}.",
            "medium",
            "trained",
            evidence,
        )
    intensity = "Light" if median < 0.01 else "Moderate" if median < 0.05 else "Heavy"
    return f.verdict(
        "full_finetune",
        f"{intensity} fine-tune of {f.base}",
        f"All parts of the model were trained further; changed {f.where}.",
        "medium",
        "trained",
        evidence,
    )


RULES: tuple[Rule, ...] = (
    exact_copy,
    packed_quantization,
    fp8_quantization,
    base_mismatch,
    same_weights,
    precision_change,
    low_rank,
)


# ---------------------------------------------------------------- model-card check

CLAIMED = {
    "finetune": "a fine-tune",
    "adapter": "an adapter",
    "merge": "a merge",
    "quantized": "a quantized copy",
}


def claim_warning(rep: DiffReport, v: Verdict) -> str | None:
    """Warn only where the model card clearly disagrees with the weights."""
    if v.category == "unrelated":
        return "Its model card names the wrong base model."
    claimed = rep.claimed_relation
    if not claimed or (rep.declared_base and rep.base not in rep.declared_base):
        return None
    said = CLAIMED.get(claimed, claimed)
    if v.category == "copy" and claimed in ("finetune", "adapter", "merge"):
        return f"Its model card calls it {said}. Nothing was changed."
    if v.category == "precision" and claimed in ("finetune", "adapter"):
        return f"Its model card calls it {said}. Only the number precision changed."
    if v.category == "trained" and claimed == "quantized":
        return "Its model card calls it a quantized copy, but the weights were trained."
    return None


def judge(rep: DiffReport) -> Verdict:
    facts = Facts.from_report(rep)
    verdict = next((v for rule in RULES if (v := rule(facts))), None) or finetune(facts)
    verdict.claim_warning = claim_warning(rep, verdict)
    return verdict
