"""Check the full verdict (rules plus classifier) on hand-labelled real Hub models.

    uv run python -m training.evaluate_hub

Reads a few MB per model over the network. Labels come from model cards and from
checking the weights by hand.
"""

from __future__ import annotations

from collections import Counter

from fineprint.compare import diff
from fineprint.sources import open_source

SMOL = "HuggingFaceTB/SmolLM2-135M"
SMOL_IT = "HuggingFaceTB/SmolLM2-135M-Instruct"
QWEN = "Qwen/Qwen2.5-0.5B"

# (model, base, expected label)
LABELLED = [
    ("unsloth/SmolLM2-135M-Instruct", SMOL_IT, "same_weights"),
    ("mlx-community/SmolLM2-135M-Instruct", SMOL_IT, "same_weights"),
    ("unsloth/SmolLM2-135M", SMOL, "same_weights"),
    ("Sexyparabola/smollm2-135m-tictactoe", SMOL_IT, "lora"),
    ("MostafaHanafy/smollm2-prompt-enhancer", SMOL_IT, "lora"),
    ("richowell7/taller-destilacion-slm-merged", SMOL_IT, "lora"),
    (SMOL_IT, SMOL, "full_finetune"),
    ("HuggingFaceTB/smollm2-135M-SFT-Only", SMOL, "full_finetune"),
    ("vonjack/SmolLM2-135M-Merged", SMOL, "merge"),
    ("ThomasTheMaker/smollm2-135m-soup1", SMOL_IT, "merge"),
    ("Qwen/Qwen2.5-0.5B-Instruct", QWEN, "full_finetune"),
    ("mergekit-community/mergekit-slerp-lxmmvuv", QWEN, "merge"),
    ("WonseokJayJung/film-check-slerp-0626-090942", QWEN, "merge"),
    ("MergekitCloud/mergekit-125", QWEN, "merge"),
]
SAME = {"exact_copy": "same_weights"}  # an exact copy also counts as "same weights"


def main() -> None:
    hits = Counter()
    print(f"{'model':<42} {'expected':<14} {'verdict':<17} confidence")
    for model, base, expected in LABELLED:
        v = diff(open_source(model), open_source(base)).verdict
        got = SAME.get(v.label, v.label)
        hits[got == expected] += 1
        p = f" ({v.probability:.0%})" if v.probability is not None else ""
        mark = "✓" if got == expected else "✗"
        print(f"{model:<42} {expected:<14} {v.label:<17} {v.confidence}{p} {mark}")
    print(f"\n{hits[True]}/{len(LABELLED)} right")


if __name__ == "__main__":
    main()
