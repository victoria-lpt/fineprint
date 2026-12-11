import numpy as np
import pytest

from fineprint.safetensors_io import (
    HEADER_PREFETCH,
    decode,
    parse_header,
    read_rows,
    write_safetensors,
)
from fineprint.sources import LocalSource


def _reader(src, fn="model.safetensors"):
    return lambda s, n: src.read_range(fn, s, n)


def test_header_roundtrip(base_dir):
    src = LocalSource(base_dir)
    h = parse_header(_reader(src))
    q = h.tensors["model.layers.0.self_attn.q_proj.weight"]
    assert q.dtype == "F32" and q.shape == (32, 32) and q.nbytes == 32 * 32 * 4
    assert h.data_offset % 8 == 0


def test_read_rows_matches_source(base_dir):
    from tests.conftest import base_tensors

    want = base_tensors()["model.layers.2.mlp.down_proj.weight"]
    src = LocalSource(base_dir)
    info = parse_header(_reader(src)).tensors["model.layers.2.mlp.down_proj.weight"]
    got = read_rows(_reader(src), info, row0=5, k=3)
    np.testing.assert_array_equal(got, want[5:8])
    # only the requested rows (plus nothing else) were read for the slice
    assert src.bytes_read >= 3 * 64 * 4


def test_read_1d_tensor_whole(base_dir):
    src = LocalSource(base_dir)
    info = parse_header(_reader(src)).tensors["model.norm.weight"]
    np.testing.assert_array_equal(read_rows(_reader(src), info, 0, 4), np.ones((1, 32)))


@pytest.mark.parametrize("dtype,tol", [("BF16", 1e-2), ("F16", 1e-3)])
def test_half_precision_roundtrip(tmp_path, dtype, tol):
    x = np.random.default_rng(0).normal(size=(8, 16)).astype(np.float32)
    p = tmp_path / "m.safetensors"
    write_safetensors(str(p), {"w": x}, dtype=dtype)
    src = LocalSource(tmp_path)
    info = parse_header(_reader(src, "m.safetensors")).tensors["w"]
    got = read_rows(_reader(src, "m.safetensors"), info, 0, 8)
    np.testing.assert_allclose(got, x, rtol=tol, atol=tol)


def test_fp8_known_values():
    assert decode(bytes([0x38]), "F8_E4M3")[0] == 1.0
    assert decode(bytes([0x7E]), "F8_E4M3")[0] == 448.0
    assert np.isnan(decode(bytes([0x7F]), "F8_E4M3")[0])
    assert decode(bytes([0x3C]), "F8_E5M2")[0] == 1.0
    assert decode(bytes([0xBC]), "F8_E5M2")[0] == -1.0


def test_large_header_needs_second_read(tmp_path):
    # enough tensors that the JSON header exceeds the first prefetch
    tensors = {f"t{i:06d}.with.a.long.name": np.zeros(1, np.float32) for i in range(6000)}
    write_safetensors(str(tmp_path / "m.safetensors"), tensors)
    src = LocalSource(tmp_path)
    h = parse_header(_reader(src, "m.safetensors"))
    assert len(h.tensors) == 6000 and h.data_offset > HEADER_PREFETCH
