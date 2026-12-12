"""Build a feature table from synthetic derivatives of one base model.

    uv run python -m training.build_dataset HuggingFaceTB/SmolLM2-135M \
        --family smollm2 --out training/data/smollm2.csv

Downloads the base once, then for each variant writes a temporary safetensors file, runs
the same diff() as the CLI against the local base, keeps only the features and deletes
the file. Only one variant per worker is on disk at any time.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fineprint.compare import diff
from fineprint.features import FEATURE_NAMES, features
from fineprint.model import layer_of
from fineprint.safetensors_io import decode, parse_header, write_safetensors
from fineprint.sources import LocalSource
from training.factory import RECIPES, Base, Variant

# Variants per class for one base family; the trained classes are the hard ones.
COUNTS = {
    "exact_copy": 4,
    "same_weights": 20,
    "precision_change": 12,
    "quantized": 12,
    "base_mismatch": 12,
    "lora": 90,
    "directional_edit": 35,
    "full_finetune": 90,
    "merge": 90,
    "vocab_finetune": 35,
}
_BASE: Base | None = None
_BASE_DIR: Path | None = None


def load_base(path: Path) -> Base:
    raw = path.read_bytes()
    header = parse_header(lambda s, n: raw[s : s + n], len(raw))
    tensors = {
        n: decode(raw[i.start : i.end], i.dtype).reshape(i.shape) for n, i in header.tensors.items()
    }
    n_layers = 1 + max(layer_of(n) or 0 for n in tensors)
    hidden = next(w.shape[1] for n, w in tensors.items() if "embed" in n and w.ndim == 2)
    return Base(tensors, n_layers, hidden)


def fetch_base(ref: str, into: Path) -> Path:
    """A local model.safetensors (alone in its folder) or a Hub repo's weights."""
    if Path(ref).is_file():
        return Path(ref)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(ref, "model.safetensors", local_dir=into))


def write_variant(v: Variant, base_file: Path, folder: Path) -> tuple[Path, Path]:
    model_dir, base_dir = folder / "model", folder / "base"
    model_dir.mkdir()
    if v.copy:
        shutil.copy(base_file, model_dir / "model.safetensors")
    else:
        write_safetensors(str(model_dir / "model.safetensors"), v.tensors, v.dtype)
    if v.base is None:
        return model_dir, base_file.parent
    base_dir.mkdir()
    write_safetensors(str(base_dir / "model.safetensors"), *v.base)
    return model_dir, base_dir


def one(job: tuple[str, int, str]) -> list[str | float]:
    label, seed, scratch = job
    rng = np.random.default_rng(seed)
    with threadpool_limits(3):  # several workers share the CPU
        v = RECIPES[label](_BASE, rng)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        model_dir, base_dir = write_variant(v, _BASE_DIR / "model.safetensors", Path(tmp))
        rep = diff(LocalSource(model_dir), LocalSource(base_dir), workers=4, judged=False)
    return [v.label, v.recipe, seed, *features(rep)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="Hub repo id or a local model.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", required=True, help="base family, used for the group split")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the per-class counts")
    ap.add_argument("--only", nargs="*", help="build only these labels")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scratch", default=tempfile.gettempdir())
    a = ap.parse_args()

    global _BASE, _BASE_DIR
    work = Path(tempfile.mkdtemp(dir=a.scratch, prefix="fineprint-base-"))
    try:
        _BASE_DIR = fetch_base(a.base, work).parent
        _BASE = load_base(_BASE_DIR / "model.safetensors")
        jobs = [
            (label, a.seed * 1_000_003 + 1000 * i + j, a.scratch)
            for i, (label, n) in enumerate(COUNTS.items())
            for j in range(max(1, round(n * a.scale)))
            if not a.only or label in a.only
        ]
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with out.open("w", newline="") as f, get_context("fork").Pool(a.workers) as pool:
            w = csv.writer(f)
            w.writerow(["family", "label", "recipe", "seed", *FEATURE_NAMES])
            for k, row in enumerate(pool.imap_unordered(one, jobs), 1):
                w.writerow([a.family, *row])
                f.flush()
                took = time.time() - t0
                print(f"{k}/{len(jobs)} {row[0]:<17} {row[1]:<10} {took:.0f}s", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
