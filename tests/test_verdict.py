"""One synthetic derivative per verdict, checked end to end through diff()."""

import numpy as np
import pytest

from fineprint.compare import change_rank, diff
from fineprint.safetensors_io import write_safetensors
from fineprint.sources import LocalSource
from fineprint.verdict import describe_where
from tests.conftest import N_LAYERS, base_tensors, save


class ClaimingSource(LocalSource):
    """A local model whose 'model card' claims a relation, or the Hub guesses one."""

    def __init__(self, path, relation, base, in_card):
        super().__init__(path)
        self.relation, self.base, self.in_card = relation, base, in_card

    def declared_relation(self):
        return self.relation

    def relation_in_card(self):
        return self.in_card

    def declared_base(self):
        return [self.base]


def run(model_dir, base_dir, relation=None, in_card=True):
    src = LocalSource(model_dir)
    if relation:
        src = ClaimingSource(model_dir, relation, str(base_dir), in_card)
    return diff(src, LocalSource(base_dir)).verdict


def lowrank(rank, rows, cols, scale, seed):
    r = np.random.default_rng(seed)
    return (r.normal(size=(rows, rank)) @ r.normal(size=(rank, cols))).astype(np.float32) * scale


def assert_not_comparable(v):
    assert v.label == "not_comparable" and v.category == "unknown"
    assert v.confidence == "none" and v.claim_warning is None
    assert v.zones == {} and v.where == ""


def test_separate_lora_is_not_called_a_copy(tmp_path, base_dir):
    t = {}
    for i in range(N_LAYERS):
        p = f"base_model.model.model.layers.{i}.self_attn.q_proj."
        t[p + "lora_A.weight"] = lowrank(2, 2, 32, 1.0, i)
        t[p + "lora_B.weight"] = lowrank(2, 32, 2, 0.05, i)
    d = tmp_path / "adapter"
    d.mkdir()
    write_safetensors(str(d / "adapter_model.safetensors"), t)
    v = run(d, base_dir, relation="adapter")
    assert_not_comparable(v)
    assert "separate adapter file" in v.explanation


def test_no_names_in_common(tmp_path, base_dir):
    t = {f"other.{n}": w for n, w in base_tensors().items()}
    v = run(save(tmp_path / "renamed", t), base_dir, relation="finetune")
    assert_not_comparable(v)
    assert "adapter" not in v.explanation


def test_only_norms_match(tmp_path, base_dir):
    """Like a 4-bit MLX copy: matrices are packed into another shape, norms are untouched."""
    t = {n: w[:, ::8] if w.ndim == 2 else w for n, w in base_tensors().items()}
    assert_not_comparable(run(save(tmp_path / "packed", t), base_dir, relation="finetune"))


def test_exact_copy_with_false_claim(base_dir, reupload_dir):
    v = run(reupload_dir, base_dir, relation="finetune")
    assert v.label == "exact_copy" and v.category == "copy"
    assert v.claim_warning == "Its model card calls it a fine-tune. Nothing was changed."
    v = run(reupload_dir, base_dir, relation="finetune", in_card=False)
    assert v.claim_warning == "Hugging Face lists it as a fine-tune. Nothing was changed."


def test_lora(base_dir, lora_dir):
    v = run(lora_dir, base_dir)
    assert v.label == "lora"
    assert "about rank 2" in v.explanation and "q_proj" in v.explanation


def test_lora_survives_bf16_rounding(tmp_path):
    t = base_tensors()
    b = save(tmp_path / "b", t, dtype="BF16")
    for i in range(N_LAYERS):
        t[f"model.layers.{i}.self_attn.q_proj.weight"] += lowrank(4, 32, 32, 0.03, i)
        t[f"model.layers.{i}.self_attn.v_proj.weight"] += lowrank(4, 32, 32, 0.03, 10 + i)
    m = save(tmp_path / "m", t, dtype="BF16")
    v = run(m, b)
    assert v.label == "lora", v.evidence
    assert "q_proj, v_proj" in v.explanation


def test_directional_edit(tmp_path, base_dir):
    t = base_tensors()
    r = np.random.default_rng(3)
    d = r.normal(size=32).astype(np.float32)
    d /= np.linalg.norm(d)
    for i in range(N_LAYERS):
        w = t[f"model.layers.{i}.mlp.down_proj.weight"]
        t[f"model.layers.{i}.mlp.down_proj.weight"] = w - np.outer(d, d @ w)
    v = run(save(tmp_path / "edit", t), base_dir)
    assert v.label == "directional_edit"


def test_full_finetune_with_zones(tmp_path, base_dir):
    t = base_tensors()
    r = np.random.default_rng(4)
    for n, w in t.items():
        layer = int(n.split(".")[2]) if ".layers." in n else 0
        t[n] = w + r.normal(size=w.shape).astype(np.float32) * 0.008 * (1 + layer / 2)
    model = save(tmp_path / "ft", t)
    v = run(model, base_dir, relation="quantized")
    assert v.label == "full_finetune" and v.title.startswith("Moderate")
    assert v.zones["late"] == 1.0
    assert v.claim_warning and "weights were trained" in v.claim_warning
    assert run(model, base_dir, relation="quantized", in_card=False).claim_warning is None


def test_precision_change(tmp_path, base_dir):
    v = run(save(tmp_path / "bf16", base_tensors(), dtype="BF16"), base_dir, relation="finetune")
    assert v.label == "precision_change"
    assert "BF16 instead of F32" in v.explanation
    assert v.claim_warning and "precision" in v.claim_warning


def test_same_weights_vocab_resized(tmp_path, base_dir):
    t = base_tensors()
    t["model.embed_tokens.weight"] = np.vstack(
        [t["model.embed_tokens.weight"], np.zeros((14, 32), np.float32)]
    )
    v = run(save(tmp_path / "pad", t), base_dir)
    assert v.label == "same_weights"
    assert "from 50 to 64 rows" in v.explanation


def test_vocab_finetune(tmp_path, base_dir):
    t = base_tensors()
    t["model.embed_tokens.weight"] = np.vstack(
        [t["model.embed_tokens.weight"], np.ones((10, 32), np.float32)]
    )
    r = np.random.default_rng(5)
    for i in range(N_LAYERS):
        n = f"model.layers.{i}.mlp.down_proj.weight"
        t[n] = t[n] + r.normal(size=t[n].shape).astype(np.float32) * 0.05
    v = run(save(tmp_path / "vocab", t), base_dir)
    assert v.label == "vocab_finetune" and "10 tokens" in v.explanation


def test_packed_quantization(tmp_path, base_dir):
    t = base_tensors()
    t["model.layers.0.self_attn.q_proj.qweight"] = np.zeros((4, 32), np.float32)
    v = run(save(tmp_path / "gptq", t), base_dir)
    assert v.label == "quantized"


def test_unrelated_base(tmp_path, base_dir):
    v = run(save(tmp_path / "other", base_tensors(seed=99)), base_dir)
    assert v.label == "base_mismatch"
    assert v.claim_warning == "Its model card names the wrong base model."


def test_change_rank_ignores_rounding_noise():
    r = np.random.default_rng(0)
    base = r.normal(size=(64, 128)).astype(np.float32)
    model = base + lowrank(3, 64, 128, 0.05, 1)
    rank, spectrum = change_rank(model, base, "F32")
    assert rank == 3 and spectrum[0] == 1.0
    noisy = model + r.normal(size=model.shape).astype(np.float32) * 2.0**-9 * np.abs(model)
    assert change_rank(noisy, base, "BF16")[0] <= 4


@pytest.mark.parametrize(
    "zones,expected",
    [
        (
            {"vocabulary": 1, "early": 0.8, "middle": 0.2, "late": 0.1, "output": 0.1},
            "vocabulary and early layers",
        ),
        (
            {"vocabulary": 0.7, "early": 0.7, "middle": 0.8, "late": 1, "output": 0.9},
            "everywhere, most in the late layers",
        ),
        ({"vocabulary": 0, "early": 0, "middle": 0, "late": 0, "output": 0}, "nothing"),
    ],
)
def test_describe_where(zones, expected):
    assert describe_where(zones) == expected


def test_merge(tmp_path, base_dir):
    """Two fine-tunes combined TIES-style: sparse, sign-elected deltas everywhere."""
    from training.factory import ties

    t = base_tensors()
    r = np.random.default_rng(6)
    for n, w in t.items():
        if w.ndim == 2:
            ds = [r.normal(size=w.shape).astype(np.float32) * 0.05 for _ in range(2)]
            t[n] = w + ties(ds, [0.5, 0.5], density=0.3)
    v = run(save(tmp_path / "merge", t), base_dir)
    assert v.label == "merge", v.evidence
    assert v.title.startswith("Merge") and v.probability is not None
