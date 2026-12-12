"""The learned change classifier: a calibrated gradient-boosted model over report features.

It ships inside the package as a skops file (no pickle). Loading only accepts scikit-learn
and numpy types, and checks that the features it was trained on match today's features.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path

from .compare import DiffReport
from .features import FEATURE_NAMES, features

MODEL_FILE = Path(str(files("fineprint") / "data" / "change_model.skops"))
SAFE_PREFIXES = ("sklearn.", "numpy.", "builtins.", "collections.")


@dataclass(frozen=True)
class Prediction:
    label: str
    probability: float
    probabilities: dict[str, float]


def save(model, path: Path = MODEL_FILE) -> None:
    import zipfile

    import skops.io as sio

    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "features": list(FEATURE_NAMES)}
    sio.dump(bundle, path, compression=zipfile.ZIP_DEFLATED, compresslevel=9)


@cache
def load(path: Path = MODEL_FILE):
    import skops.io as sio

    untrusted = sio.get_untrusted_types(file=path)
    unsafe = [t for t in untrusted if not t.startswith(SAFE_PREFIXES)]
    if unsafe:
        raise ValueError(f"refusing to load {path.name}: unexpected types {unsafe}")
    bundle = sio.load(path, trusted=untrusted)
    if tuple(bundle["features"]) != FEATURE_NAMES:
        raise ValueError(f"{path.name} was trained on different features; retrain it")
    return bundle["model"]


def predict(rep: DiffReport, among: set[str] | None = None) -> Prediction:
    """Most likely kind of change, optionally restricted to some labels (renormalised)."""
    model = load()
    p = model.predict_proba(features(rep).reshape(1, -1))[0]
    probs = dict(zip(model.classes_, p.tolist(), strict=True))
    if among:
        probs = {k: v for k, v in probs.items() if k in among}
        total = sum(probs.values()) or 1.0
        probs = {k: v / total for k, v in probs.items()}
    label = max(probs, key=probs.__getitem__)
    return Prediction(label, probs[label], probs)


def top_two(pred: Prediction) -> list[tuple[str, float]]:
    return sorted(pred.probabilities.items(), key=lambda kv: -kv[1])[:2]
