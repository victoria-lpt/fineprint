"""The web API over local fixtures: no network."""

import pytest
from fastapi.testclient import TestClient

from fineprint.sources import LocalSource
from fineprint.web import examples
from fineprint.web.app import SPACE, create_app
from tests.conftest import N_LAYERS, base_tensors, save
from tests.test_adapter import pairs, save_adapter


@pytest.fixture
def client(tmp_path, base_dir, lora_dir, reupload_dir):
    folders = {"org/base": base_dir, "org/lora": lora_dir, "org/copy": reupload_dir}
    nameless = tmp_path / "nameless"
    nameless.mkdir()
    (nameless / "model.safetensors").write_bytes((lora_dir / "model.safetensors").read_bytes())
    folders["org/nameless"] = nameless
    folders["org/renamed"] = save(
        tmp_path / "renamed", {f"other.{n}": w for n, w in base_tensors().items()}
    )
    folders["org/adapter"] = save_adapter(
        tmp_path / "adapter", pairs(), base_model_name_or_path="org/base"
    )

    def open_source(repo_id):
        src = LocalSource(folders[repo_id], id=repo_id)
        if repo_id in ("org/lora", "org/copy"):
            src.declared_base = lambda: ["org/base"]
        return src

    return TestClient(create_app(open_source, examples=[]))


def test_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200 and "FinePrint" in r.text
    assert client.get("/static/narwhal.js").status_code == 200


def test_only_our_space_may_call_the_server(client):
    r = client.get("/api/ready", headers={"Origin": SPACE})
    assert r.json() == {"ready": True}
    assert r.headers["access-control-allow-origin"] == SPACE
    r = client.get("/api/ready", headers={"Origin": "https://example.org"})
    assert "access-control-allow-origin" not in r.headers


def test_check_lora(client):
    r = client.get("/api/check", params={"model": "https://huggingface.co/org/lora"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "lora" and body["base"] == "org/base"
    assert body["pose"] == "happy" and 0 < body["probability"] <= 1
    assert set(body["zones"]) == {"vocabulary", "early", "middle", "late", "output"}
    assert body["odds"][0][0] == "LoRA" and len(body["per_layer"]) == N_LAYERS


def test_copy_with_explicit_base(client):
    body = client.get("/api/check", params={"model": "org/copy", "base": "org/base"}).json()
    assert body["label"] == "exact_copy"


def test_says_when_it_cannot_compare(client):
    body = client.get("/api/check", params={"model": "org/renamed", "base": "org/base"}).json()
    assert body["label"] == "not_comparable" and body["pose"] == "inspect"
    assert body["warning"] is None and body["zones"] == {}


def test_separate_lora_uses_the_base_it_names(client):
    body = client.get("/api/check", params={"model": "org/adapter"}).json()
    assert body["label"] == "lora_file" and body["base"] == "org/base"
    assert body["pose"] == "happy" and body["title"] == "LoRA add-on for base"


@pytest.mark.parametrize("bad", ["", "../etc/passwd", "/tmp/x", "no-slash", "a/b/c"])
def test_rejects_anything_but_repo_ids(client, bad):
    assert client.get("/api/check", params={"model": bad}).status_code == 400


def test_needs_a_base(client):
    r = client.get("/api/check", params={"model": "org/nameless"})
    assert r.status_code == 422 and "base model" in r.json()["detail"]


def test_examples_answer_without_reading_anything():
    def no_network(repo_id):
        raise AssertionError("examples must not be checked again")

    known = [{"name": "LoRA", "result": {"model": "org/lora", "title": "Light fine-tune"}}]
    client = TestClient(create_app(no_network, examples=known))
    assert (
        client.get("/api/check", params={"model": "org/lora"}).json()["title"] == "Light fine-tune"
    )


def test_shipped_examples_are_complete():
    shipped = examples.load()
    assert [e["name"] for e in shipped] == [name for name, _ in examples.EXAMPLES]
    assert all(e["result"]["title"] and e["result"]["zones"] for e in shipped)
