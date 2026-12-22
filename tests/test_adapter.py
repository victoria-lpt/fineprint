"""Separate LoRA files: measured without merging, and never blamed without proof."""

import json

import numpy as np
import pytest

from fineprint.adapter import Module, pick
from fineprint.compare import diff
from fineprint.safetensors_io import TensorInfo, write_safetensors
from fineprint.sources import FileInfo, LocalSource
from tests.conftest import N_LAYERS, base_tensors, save

RANK, ALPHA = 2, 8


def pairs(targets=("self_attn.q_proj",), scale=0.05, prefix="model."):
    """LoRA A and B matrices for each target in each layer of the synthetic base."""
    r = np.random.default_rng(3)
    base = base_tensors()
    out = {}
    for i in range(N_LAYERS):
        for target in targets:
            rows, cols = base[f"model.layers.{i}.{target}.weight"].shape
            name = f"{prefix}layers.{i}.{target}"
            a = r.normal(size=(RANK, cols)).astype(np.float32)
            b = r.normal(size=(rows, RANK)).astype(np.float32) * scale
            out[name] = (a, b)
    return out


def save_adapter(dir_, loras, extra=None, **config):
    t = dict(extra or {})
    for name, (a, b) in loras.items():
        t[f"base_model.model.{name}.lora_A.weight"] = a
        t[f"base_model.model.{name}.lora_B.weight"] = b
    dir_.mkdir()
    write_safetensors(str(dir_ / "adapter_model.safetensors"), t)
    settings = {"peft_type": "LORA", "r": RANK, "lora_alpha": ALPHA} | config
    (dir_ / "adapter_config.json").write_text(json.dumps(settings))
    return dir_


def check(adapter_dir, base_dir, **options):
    return diff(LocalSource(adapter_dir), LocalSource(base_dir), **options)


def test_explains_a_lora(tmp_path, base_dir):
    rep = check(save_adapter(tmp_path / "a", pairs()), base_dir)
    v = rep.verdict
    assert v.label == "lora_file" and v.category == "adapter" and v.confidence == "high"
    assert v.title == "LoRA add-on for base" and "to the attention layers" in v.explanation
    assert v.claim_warning is None
    assert rep.adapter.rank == RANK and rep.adapter.scaling == ALPHA / RANK
    assert rep.adapter.matched == rep.adapter.modules == N_LAYERS
    assert v.zones["middle"] > 0 and v.zones["vocabulary"] == 0


@pytest.mark.parametrize(
    "config, scaling",
    [
        ({}, 4),
        ({"use_rslora": True}, 8 / 2**0.5),
        ({"alpha_pattern": {"q_proj": 2}}, 1),
        ({"rank_pattern": {"self_attn.q_proj": 4}}, 2),
    ],
)
def test_strength_equals_a_real_merge(tmp_path, base_dir, config, scaling):
    loras = pairs()
    merged = base_tensors()
    for name, (a, b) in loras.items():
        merged[f"{name}.weight"] += (scaling * (b @ a)).astype(np.float32)
    separate = check(save_adapter(tmp_path / "a", loras, **config), base_dir)
    real = check(save(tmp_path / "merged", merged), base_dir, deep_k=4)
    expected = {t.name: t.rel_delta for t in real.tensors if t.changed}
    got = {t.name: t.rel_delta for t in separate.tensors}
    assert got == pytest.approx(expected, rel=1e-3)


def test_sideways_matrices(tmp_path):
    """GPT-2 keeps its matrices transposed; PEFT marks that with fan_in_fan_out."""
    base = {k: v.T.copy() if v.ndim == 2 else v for k, v in base_tensors().items()}
    base_dir = save(tmp_path / "base", base)
    loras = pairs(("self_attn.q_proj", "mlp.down_proj"))
    merged = dict(base)
    for name, (a, b) in loras.items():
        merged[f"{name}.weight"] = base[f"{name}.weight"] + (4 * (b @ a).T).astype(np.float32)
    separate = check(save_adapter(tmp_path / "a", loras, fan_in_fan_out=True), base_dir)
    real = check(save(tmp_path / "merged", merged), base_dir, deep_k=4)
    expected = {t.name: t.rel_delta for t in real.tensors if t.changed}
    assert {t.name: t.rel_delta for t in separate.tensors} == pytest.approx(expected, rel=1e-3)


def test_other_layer_layout_still_matches(tmp_path, base_dir):
    loras = pairs(prefix="model.language_model.")
    rep = check(save_adapter(tmp_path / "a", loras), base_dir)
    assert rep.adapter.layout == "prefix" and rep.verdict.label == "lora_file"
    assert rep.tensors and rep.verdict.claim_warning is None


def test_unknown_names_are_not_called_broken(tmp_path, base_dir):
    rep = check(save_adapter(tmp_path / "a", pairs(prefix="encoder.")), base_dir)
    v = rep.verdict
    assert v.label == "lora_file" and v.confidence == "low" and v.claim_warning is None
    assert "couldn't measure" in v.explanation and v.zones == {}


def test_untrained_lora(tmp_path, base_dir):
    v = check(save_adapter(tmp_path / "a", pairs(scale=0)), base_dir).verdict
    assert "never trained" in v.claim_warning and v.zones == {}


def test_replaced_tensors_are_an_effect(tmp_path, base_dir):
    head = {"base_model.model.lm_head.weight": np.ones((50, 32), dtype=np.float32)}
    rep = check(save_adapter(tmp_path / "a", pairs(scale=0), extra=head), base_dir)
    assert rep.verdict.claim_warning is None
    assert rep.adapter.replaced == ["lm_head.weight"]


def test_one_trained_layer_is_enough(tmp_path, base_dir):
    loras = pairs(scale=0)
    loras |= dict(list(pairs().items())[:1])
    assert check(save_adapter(tmp_path / "a", loras), base_dir).verdict.claim_warning is None


def test_made_for_another_size(tmp_path, base_dir):
    wide = {n: (np.hstack([a, a]), np.vstack([b, b])) for n, (a, b) in pairs().items()}
    v = check(save_adapter(tmp_path / "a", wide), base_dir).verdict
    assert v.label == "lora_mismatch" and v.category == "unrelated"


def test_packed_base_is_not_a_mismatch(tmp_path):
    """4-bit bases store weights in another shape, which says nothing about the LoRA."""
    packed = {
        n: np.zeros((w.size // 2, 1), dtype=np.uint8) if w.ndim == 2 else w
        for n, w in base_tensors().items()
    }
    d = tmp_path / "packed"
    d.mkdir()
    write_packed(d / "model.safetensors", packed)
    rep = check(save_adapter(tmp_path / "a", pairs()), d)
    assert rep.verdict.label == "lora_file" and rep.adapter.size_clashes == 0
    assert not rep.adapter.measurable


def write_packed(path, tensors):
    """write_safetensors() stores one dtype for all; here U8 and F32 are mixed."""
    header, body = {}, b""
    for n, w in tensors.items():
        raw = w.tobytes()
        dtype = "U8" if w.dtype == np.uint8 else "F32"
        header[n] = {
            "dtype": dtype,
            "shape": list(w.shape),
            "data_offsets": [len(body), len(body) + len(raw)],
        }
        body += raw
    head = json.dumps(header).encode()
    path.write_bytes(len(head).to_bytes(8, "little") + head + body)


@pytest.mark.parametrize("config", [{"use_dora": True}, {"peft_type": "LOHA"}])
def test_other_adapter_types_are_left_alone(tmp_path, base_dir, config):
    v = check(save_adapter(tmp_path / "a", pairs(), **config), base_dir).verdict
    assert v.label == "not_comparable" and "separate adapter file" in v.explanation


def test_extra_copies_in_subfolders(tmp_path, base_dir):
    class Nested(LocalSource):
        def files(self):
            return [*super().files(), FileInfo(extra, (self.path / extra).stat().st_size, "0")]

    extra = "mlx/adapters.safetensors"
    d = save_adapter(tmp_path / "a", pairs())
    (d / "mlx").mkdir()
    (d / extra).write_bytes((d / "adapter_model.safetensors").read_bytes())
    assert diff(Nested(d), LocalSource(base_dir)).verdict.label == "lora_file"


def test_lora_beside_a_copy_of_the_base(tmp_path, base_dir):
    d = save_adapter(tmp_path / "a", pairs())
    save(d, base_tensors())
    v = check(d, base_dir).verdict
    assert v.label == "lora_file" and "to the attention layers" in v.explanation


def test_few_matches_are_not_measured(tmp_path, base_dir):
    """In a multi-part model a few names can match a part the LoRA isn't for."""
    loras = pairs() | pairs(prefix="decoder.")
    v = check(save_adapter(tmp_path / "a", loras), base_dir).verdict
    assert v.confidence == "low" and v.zones == {} and v.claim_warning is None


def test_stays_within_the_read_budget(tmp_path, base_dir):
    loras = pairs(("self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj"))
    d = save_adapter(tmp_path / "a", loras)
    full, small = check(d, base_dir), check(d, base_dir, budget=3000)
    assert len(full.tensors) == 3 * N_LAYERS
    assert 0 < len(small.tensors) < len(full.tensors)


def test_tight_budget_still_covers_the_whole_model():
    def module(layer, part):
        info = TensorInfo("x", "F32", (2, 32), 0, 256)
        return Module(f"model.layers.{layer}.{part}", info, info)

    modules = [module(i, p) for i in range(30) for p in ("a", "b", "c", "d")]
    for budget in (120, 40, 12, 3):
        chosen = pick(modules, lambda m: 1, budget)
        assert len(chosen) <= budget
        thirds = {int(m.name.split(".")[2]) // 10 for m in chosen}
        parts = {m.name.split(".")[2]: set() for m in chosen}
        for m in chosen:
            parts[m.name.split(".")[2]].add(m.name[-1])
        assert thirds == {0, 1, 2} and len({frozenset(p) for p in parts.values()}) == 1


def test_output_layer_is_named(tmp_path):
    t = base_tensors() | {"lm_head.weight": np.ones((50, 32), dtype=np.float32)}
    lora = {"lm_head": (np.ones((2, 32), np.float32), np.ones((50, 2), np.float32))}
    v = check(save_adapter(tmp_path / "a", lora), save(tmp_path / "b", t)).verdict
    assert "to the output layers" in v.explanation


def test_base_from_adapter_settings(tmp_path, base_dir):
    d = save_adapter(tmp_path / "a", pairs(), base_model_name_or_path="org/base")
    assert check(d, base_dir).declared_base == ["org/base"]
