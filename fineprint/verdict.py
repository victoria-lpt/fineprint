"""Turn measured differences into a plain-language verdict.

Facts are computed once from a DiffReport; then an ordered list of small rules is tried
and the first one that applies wins. Adding a new kind of verdict means adding a rule,
not editing the others.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass, field

from .adapter import AdapterInfo
from .classifier import predict, top_two
from .compare import ULP_REL, DiffReport, TensorDiff
from .zones import ZONES, vocab_growth, zone_of, zone_scores

ZONE_NAMES = {
    "vocabulary": "vocabulary",
    "early": "early layers",
    "middle": "middle layers",
    "late": "late layers",
    "output": "output",
}
STRONG_ZONE = 0.5  # zones at or above this share of the top zone count as "changed"

PACKED = ("qweight", "qzeros", ".absmax", ".quant_map", "quant_state", "weight_packed")
SCALES = ("weight_scale", "weight_scale_inv", "input_scale")
QUANT_ULP = {**ULP_REL, "F8_E4M3": 2.0**-3, "F8_E5M2": 2.0**-2}


@dataclass
class Verdict:
    label: str  # machine label, e.g. "lora", "full_finetune"
    title: str  # one line, e.g. "Light fine-tune (LoRA) of SmolLM2-135M"
    explanation: str  # one or two plain sentences
    confidence: str  # "high" | "medium" | "low" | "none"
    category: str  # copy | precision | trained | adapter | unrelated | unknown
    zones: dict[str, float] = field(default_factory=dict)  # 0..1 intensity per zone
    where: str = ""  # e.g. "vocabulary and early layers"
    claim_warning: str | None = None
    evidence: list[str] = field(default_factory=list)
    probability: float | None = None  # calibrated classifier probability, when it decided
    odds: list[tuple[str, float]] = field(
        default_factory=list
    )  # every kind it weighed, likeliest first


# ---------------------------------------------------------------- zones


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
        growth = vocab_growth(rep)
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


MIN_MEASURED = 12  # fewer sampled matrices than this can't give high confidence


def lora_file(f: Facts) -> Verdict | None:
    """A separate LoRA: say what it adjusts and how strongly, and only certain problems."""
    a = f.rep.adapter
    if a is None:
        return None
    where = " and ".join(filter(None, [", ".join(a.parts[:-1]), a.parts[-1]]))
    evidence = [
        f"rank {a.rank}, scaling {a.scaling:.3g}",
        f"adjusts {a.modules} weight matrices: {', '.join(a.targets[:6])}"
        + (" and more" if len(a.targets) > 6 else ""),
        fit_evidence(a),
    ]
    if a.replaced:
        evidence.append(f"also replaces {len(a.replaced)} whole tensors, e.g. {a.replaced[0]}")

    if a.size_clashes > a.modules / 2:
        v = f.verdict(
            "lora_mismatch",
            f"LoRA made for a different base than {f.base}",
            "Its layer sizes don't match this model, so it can't be loaded on it.",
            "high",
            "unrelated",
        )
        v.evidence = evidence
        return v

    if a.untrained:
        text, confidence = f"Set up to adjust the {where} layers, but it holds no changes.", "high"
    elif f.changed:
        median = median_change(f)
        text = f"A {intensity(median).lower()} adjustment to the {where} layers."
        evidence.append(
            f"median relative change: {median:.3f}, from {len(f.rep.tensors)} of these matrices"
        )
        enough = len(f.rep.tensors) >= min(a.modules, MIN_MEASURED)
        confidence = "high" if enough and a.matched == a.modules else "medium"
    else:
        text = f"Adjusts the {where} layers. FinePrint couldn't measure how strongly."
        confidence = "low"
    v = f.verdict(
        "lora_file",
        f"LoRA add-on for {f.base}",
        f"{text} Needs the base model to run.",
        confidence,
        "adapter",
    )
    v.evidence = evidence
    if not f.changed:
        v.zones, v.where = {}, ""
    if a.untrained:
        v.claim_warning = "It has no effect: it was never trained."
    return v


def fit_evidence(a: AdapterInfo) -> str:
    if a.layout == "partial":
        return f"{a.matched} of {a.modules} matched to the base by name; the rest not checked"
    if a.layout == "prefix":
        return "matches the base, though its files name the layers differently"
    if not a.measurable:
        return "matches the base by name; sizes not checked"
    return "matches the base by name and size"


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


def not_comparable(f: Facts) -> Verdict | None:
    """No weight matrix lines up with the base, so "no change found" would mean nothing."""
    compared = any(
        len(t.shape) >= 2 and zone_of(t, f.rep.n_layers) != "vocabulary" for t in f.rep.tensors
    )
    if compared:
        return None
    if f.rep.adapter_only:
        why = (
            "This is a separate adapter file that is loaded on top of the base model. "
            "FinePrint can only read standard LoRA files so far."
        )
    else:
        why = (
            "Its main weights are named or stored differently from the base, so FinePrint "
            "can't tell whether they were changed."
        )
    v = f.verdict("not_comparable", f"Can't compare with {f.base}", why, "none", "unknown")
    v.evidence = [
        "no weight matrix outside the vocabulary matches the base by name and shape",
        f"{len(f.rep.only_in_model)} tensors only in this model, "
        f"{len(f.rep.only_in_base)} only in the base, "
        f"{len(f.rep.shape_mismatch)} with a different shape",
    ]
    v.zones, v.where = {}, ""
    return v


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


# ---------------------------------------------------------------- trained models
# Once the clear-cut rules have passed, the model was trained or edited. The learned
# classifier decides which kind; these functions put its answer into words.


def rank_evidence(f: Facts) -> list[str]:
    if f.rank is None:
        return []
    return [f"rank of the change ≈ {f.rank:g} (measured on {f.rank_rows:g}-row blocks)"]


def median_change(f: Facts) -> float:
    rels = [t.rel_delta for t in f.matrices if t.changed] or [t.rel_delta for t in f.changed]
    return statistics.median(rels)


def intensity(median: float) -> str:
    return "Light" if median < 0.01 else "Moderate" if median < 0.05 else "Heavy"


def recast_evidence(f: Facts) -> list[str]:
    t = next((t for t in f.changed if t.dtype_a != t.dtype_b), None)
    return [f"also stored as {t.dtype_a} instead of {t.dtype_b}"] if t else []


def lora(f: Facts) -> Verdict:
    target = ", ".join(f.kinds) if len(f.kinds) <= 4 else "all weight matrices"
    size = f" (about rank {round(f.rank)})" if f.rank else ""
    evidence = rank_evidence(f)
    if not f.norms_changed:
        evidence.append("norm and bias vectors untouched")
    return f.verdict(
        "lora",
        f"Light fine-tune (LoRA) of {f.base}",
        f"A small low-rank update{size} was merged into {target}. "
        "Changes style more than knowledge.",
        "medium",
        "trained",
        evidence,
    )


def directional_edit(f: Facts) -> Verdict:
    layers = len({t.layer for t in f.changed if t.layer is not None})
    return f.verdict(
        "directional_edit",
        f"Targeted edit of {f.base}",
        f"A single-direction (rank-1) edit in {layers} layers' output projections, "
        "without training.",
        "medium",
        "trained",
        rank_evidence(f),
    )


def full_finetune(f: Facts) -> Verdict:
    median = median_change(f)
    return f.verdict(
        "full_finetune",
        f"{intensity(median)} fine-tune of {f.base}",
        f"All parts of the model were trained further; changed {f.where}.",
        "medium",
        "trained",
        [f"median relative change of weight matrices: {median:.3f}", *rank_evidence(f)]
        + recast_evidence(f),
    )


def vocab_finetune(f: Facts) -> Verdict:
    added = f"Added {f.vocab_growth[1] - f.vocab_growth[0]:,} tokens to the vocabulary"
    return f.verdict(
        "vocab_finetune",
        f"Vocabulary-extended fine-tune of {f.base}",
        f"{added if f.vocab_growth else 'Extended the vocabulary'} and trained further; "
        f"changed {f.where}.",
        "medium",
        "trained",
        [f"median relative change of weight matrices: {median_change(f):.3f}"],
    )


def merge(f: Facts) -> Verdict:
    return f.verdict(
        "merge",
        f"Merge built on {f.base}",
        f"A blend of several fine-tuned models rather than one training run; changed {f.where}.",
        "medium",
        "trained",
        [f"median relative change of weight matrices: {median_change(f):.3f}"] + recast_evidence(f),
    )


DESCRIBE: dict[str, Callable[[Facts], Verdict]] = {
    "lora": lora,
    "directional_edit": directional_edit,
    "full_finetune": full_finetune,
    "vocab_finetune": vocab_finetune,
    "merge": merge,
}
LABEL_NAMES = {
    "lora": "LoRA",
    "directional_edit": "targeted edit",
    "full_finetune": "fine-tune",
    "vocab_finetune": "vocabulary fine-tune",
    "merge": "merge",
}
CONFIDENCE = ((0.85, "high"), (0.6, "medium"), (0.0, "low"))


def trained(f: Facts) -> Verdict:
    guess = predict(f.rep, among=set(DESCRIBE))
    v = DESCRIBE[guess.label](f)
    v.probability = guess.probability
    v.confidence = next(name for p, name in CONFIDENCE if guess.probability >= p)
    v.odds = [
        (LABEL_NAMES[k], p) for k, p in sorted(guess.probabilities.items(), key=lambda kv: -kv[1])
    ]
    odds = ", ".join(f"{LABEL_NAMES[k]} {p:.0%}" for k, p in top_two(guess))
    v.evidence.append(f"learned classifier: {odds}")
    return v


RULES: tuple[Rule, ...] = (
    lora_file,
    exact_copy,
    packed_quantization,
    fp8_quantization,
    not_comparable,
    base_mismatch,
    same_weights,
    precision_change,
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
    if rep.adapter:
        return v.claim_warning  # the card's labels describe whole models
    if v.category == "unrelated":
        return "Its model card names the wrong base model."
    claimed = rep.claimed_relation
    if not claimed or (rep.declared_base and rep.base not in rep.declared_base):
        return None
    who = "Its model card calls it" if rep.claim_in_card else "Hugging Face lists it as"
    said = f"{who} {CLAIMED.get(claimed, claimed)}"
    if v.category == "copy" and claimed in ("finetune", "adapter", "merge"):
        return f"{said}. Nothing was changed."
    if v.category == "precision" and claimed in ("finetune", "adapter"):
        return f"{said}. Only the number precision changed."
    # The Hub guesses "quantized" even for some trained models, so trust only the card here.
    if v.category == "trained" and claimed == "quantized" and rep.claim_in_card:
        return f"{said}, but the weights were trained."
    return None


def judge(rep: DiffReport) -> Verdict:
    facts = Facts.from_report(rep)
    verdict = next((v for rule in RULES if (v := rule(facts))), None) or trained(facts)
    verdict.claim_warning = claim_warning(rep, verdict)
    return verdict
