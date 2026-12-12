"""Train the change classifier on feature tables and evaluate it.

    uv run python -m training.train data/smollm2.csv data/qwen.csv [--save]

Evaluation leaves one base family out at a time (train on the others, test on it). With
--save, a final model is fitted on all families and written into the package.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

from fineprint.classifier import save
from fineprint.features import FEATURE_NAMES


def make_model(seed: int = 0) -> CalibratedClassifierCV:
    gb = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=7,
        min_samples_leaf=8,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=seed,
    )
    return CalibratedClassifierCV(gb, method="sigmoid", cv=3, ensemble=False)


def load(paths: list[str]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return df[df.label != "exact_copy"]  # decided by file hashes before the classifier runs


def xs(df: pd.DataFrame) -> np.ndarray:
    return df[list(FEATURE_NAMES)].to_numpy()


def matrix(y_true, y_pred, labels) -> str:
    m = confusion_matrix(y_true, y_pred, labels=labels)
    short = [lab[:6] for lab in labels]
    rows = ["true \\ pred".ljust(18) + " ".join(s.rjust(6) for s in short)]
    rows += [
        lab.ljust(18) + " ".join(f"{v:6d}" for v in r) for lab, r in zip(labels, m, strict=True)
    ]
    return "\n".join(rows)


def evaluate(df: pd.DataFrame) -> None:
    labels = sorted(df.label.unique())
    for family in df.family.unique():
        train, test = df[df.family != family], df[df.family == family]
        if train.empty:
            continue
        model = make_model().fit(xs(train), train.label.to_numpy())
        proba = model.predict_proba(xs(test))
        pred = model.classes_[proba.argmax(1)]
        conf = proba.max(1)
        right = pred == test.label.to_numpy()
        print(f"\n== held out: {family}  ({len(test)} variants, trained on {len(train)})")
        print(
            f"accuracy {accuracy_score(test.label, pred):.3f}   "
            f"log loss {log_loss(test.label, proba, labels=model.classes_):.3f}"
        )
        for lo, hi in ((0.0, 0.6), (0.6, 0.85), (0.85, 1.01)):
            sel = (conf >= lo) & (conf < hi)
            if sel.any():
                print(
                    f"  confidence {lo:.2f}–{min(hi, 1):.2f}: {sel.sum():4d} cases, "
                    f"{right[sel].mean():.0%} right (mean confidence {conf[sel].mean():.0%})"
                )
        print(matrix(test.label, pred, labels))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    df = load(a.tables)
    print(df.groupby(["family", "label"]).size().unstack(0).fillna(0).astype(int))
    evaluate(df)
    if a.save:
        model = make_model().fit(xs(df), df.label.to_numpy())
        save(model)
        print("\nsaved", np.unique(df.label).tolist())


if __name__ == "__main__":
    main()
