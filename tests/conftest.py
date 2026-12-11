"""Tiny synthetic models on disk. No network needed."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from fineprint.safetensors_io import write_safetensors

N_LAYERS = 4


def base_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    r = np.random.default_rng(seed)
    t = {"model.embed_tokens.weight": r.normal(size=(50, 32)).astype(np.float32)}
    for i in range(N_LAYERS):
        p = f"model.layers.{i}."
        t[p + "self_attn.q_proj.weight"] = r.normal(size=(32, 32)).astype(np.float32)
        t[p + "self_attn.v_proj.weight"] = r.normal(size=(32, 32)).astype(np.float32)
        t[p + "mlp.down_proj.weight"] = r.normal(size=(32, 64)).astype(np.float32)
        t[p + "input_layernorm.weight"] = np.ones(32, dtype=np.float32)
    t["model.norm.weight"] = np.ones(32, dtype=np.float32)
    return t


def save(
    dir_: Path, tensors: dict[str, np.ndarray], readme: str | None = None, dtype: str = "F32"
) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    write_safetensors(str(dir_ / "model.safetensors"), tensors, dtype=dtype)
    if readme:
        (dir_ / "README.md").write_text(readme)
    return dir_


@pytest.fixture
def base_dir(tmp_path: Path) -> Path:
    return save(tmp_path / "base", base_tensors())


@pytest.fixture
def reupload_dir(tmp_path: Path, base_dir: Path) -> Path:
    d = tmp_path / "reupload"
    d.mkdir()
    shutil.copy(base_dir / "model.safetensors", d / "model.safetensors")
    (d / "README.md").write_text("---\nbase_model: org/base\n---\nA totally new model!\n")
    return d


@pytest.fixture
def lora_dir(tmp_path: Path) -> Path:
    """Rank-2 update on q_proj only, like a merged LoRA."""
    t = base_tensors()
    r = np.random.default_rng(1)
    for i in range(N_LAYERS):
        b = r.normal(size=(32, 2)).astype(np.float32) * 0.05
        a = r.normal(size=(2, 32)).astype(np.float32)
        t[f"model.layers.{i}.self_attn.q_proj.weight"] += b @ a
    return save(tmp_path / "lora", t, readme="---\nbase_model:\n- org/base\n---\n")
