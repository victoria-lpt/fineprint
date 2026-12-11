import json

import numpy as np
from typer.testing import CliRunner

from fineprint.cli import app, sparkline
from fineprint.compare import diff, reupload_check
from fineprint.model import build_index, tensor_kind
from fineprint.plan import make_plan
from fineprint.sources import FileInfo, LocalSource, _base_from_readme
from tests.conftest import N_LAYERS, base_tensors, save


def test_reupload_detected_without_reading_weights(base_dir, reupload_dir):
    m, b = LocalSource(reupload_dir), LocalSource(base_dir)
    rep = diff(m, b)
    assert rep.reupload.identical
    assert rep.tensors == [] and rep.bytes_read == 0


def test_reupload_check_partial():
    a = [FileInfo("a.safetensors", 1, "x"), FileInfo("b.safetensors", 1, "y")]
    b = [FileInfo("a.safetensors", 1, "x"), FileInfo("b.safetensors", 1, "z")]
    r = reupload_check(a, b)
    assert not r.identical and r.matching_files == 1


def test_lora_changes_only_q_proj(base_dir, lora_dir):
    rep = diff(LocalSource(lora_dir), LocalSource(base_dir), k=32)
    changed = {t.name for t in rep.tensors if t.changed}
    assert changed == {f"model.layers.{i}.self_attn.q_proj.weight" for i in range(N_LAYERS)}
    assert all(t.rel_delta == 0 for t in rep.tensors if not t.changed)
    assert len(rep.per_layer()) == N_LAYERS


def test_identical_weights_different_files_give_zero_delta(tmp_path, base_dir):
    # same tensors written with metadata -> different sha256, same weights
    from fineprint.safetensors_io import write_safetensors

    d = tmp_path / "copy"
    d.mkdir()
    write_safetensors(str(d / "model.safetensors"), base_tensors(), metadata={"x": "y"})
    rep = diff(LocalSource(d), LocalSource(base_dir))
    assert not rep.reupload.identical
    assert rep.tensors and not any(t.changed for t in rep.tensors)


def test_shape_change_reported(tmp_path, base_dir):
    t = base_tensors()
    t["model.embed_tokens.weight"] = np.zeros((60, 32), np.float32)  # vocab grew
    t["model.extra.weight"] = np.zeros((4, 4), np.float32)
    d = save(tmp_path / "grown", t)
    rep = diff(LocalSource(d), LocalSource(base_dir))
    assert rep.shape_mismatch == ["model.embed_tokens.weight"]
    assert rep.only_in_model == ["model.extra.weight"]


def test_plan_respects_budget_and_keeps_ends(base_dir):
    idx = build_index(LocalSource(base_dir))
    names = sorted(idx.tensors)
    full = make_plan(idx, names, k=4, budget=10**9)
    tiny = make_plan(idx, names, k=4, budget=4000)
    layers_full = {n.split(".")[2] for n in (s.name for s in full) if ".layers." in n}
    layers_tiny = {n.split(".")[2] for n in (s.name for s in tiny) if ".layers." in n}
    assert layers_full == {"0", "1", "2", "3"}
    assert {"0", "3"} <= layers_tiny < layers_full
    # same seed -> same rows; rows stay inside the tensor
    again = make_plan(idx, names, k=4, budget=10**9)
    assert full == again
    for s in full:
        assert s.row0 + s.k <= max(1, idx.tensors[s.name].rows)


def test_tensor_kind():
    assert (
        tensor_kind("model.layers.12.mlp.experts.7.up.weight")
        == "model.layers.*.mlp.experts.*.up.weight"
    )


def test_readme_base_parsing():
    assert _base_from_readme("---\nbase_model: org/a\n---\n") == ["org/a"]
    assert _base_from_readme(
        "---\nlicense: mit\nbase_model:\n- org/a\n- org/b\ntags: [x]\n---"
    ) == ["org/a", "org/b"]
    assert _base_from_readme("no front matter") == []


def test_sparkline():
    assert sparkline([0.0, 0.5, 1.0, float("nan")])[-1] == "·"
    assert sparkline([0.0, 0.0]) == "  "


def test_cli_diff_uses_declared_base_and_json(tmp_path, base_dir, lora_dir):
    r = CliRunner().invoke(app, ["diff", str(lora_dir), str(base_dir), "--json", "--rows", "32"])
    assert r.exit_code == 0, r.output
    d = json.loads(r.output)
    assert d["declared_base"] == ["org/base"]
    assert sum(1 for t in d["tensors"] if t["rel_delta"] > 0) == N_LAYERS

    r = CliRunner().invoke(app, ["diff", str(lora_dir), str(base_dir)])
    assert r.exit_code == 0 and "Light fine-tune (LoRA)" in r.output
    r = CliRunner().invoke(app, ["diff", str(lora_dir), str(base_dir), "--details"])
    assert r.exit_code == 0 and "rank" in r.output


def test_cli_info(base_dir):
    r = CliRunner().invoke(app, ["info", str(base_dir)])
    assert r.exit_code == 0 and "4 layers" in r.output
