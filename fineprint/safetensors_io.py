"""Read safetensors headers and row slices through byte-range reads.

Format: 8-byte little-endian header length N, N bytes of JSON header, then raw tensor data.
Each header entry has a dtype, a shape and data_offsets relative to the start of the data.
Tensors are row-major, so a block of consecutive rows is one contiguous byte range.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# How many bytes to fetch on the first header request. Most headers fit; larger ones get a
# second request for the remainder.
HEADER_PREFETCH = 256 * 1024
MAX_HEADER = 100 * 1024 * 1024

ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
FLOAT_DTYPES = {"F8_E4M3", "F8_E5M2", "F16", "BF16", "F32", "F64"}

# reader(start, length) -> bytes
RangeReader = Callable[[int, int], bytes]


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int  # absolute byte offset in the file
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start

    @property
    def rows(self) -> int:
        """Rows when viewed as a 2-D matrix [shape[0], prod(shape[1:])]."""
        return self.shape[0] if self.shape else 1

    @property
    def row_bytes(self) -> int:
        cols = int(np.prod(self.shape[1:])) if len(self.shape) > 1 else 1
        return cols * ITEMSIZE[self.dtype] if len(self.shape) > 1 else self.nbytes


@dataclass(frozen=True)
class Header:
    tensors: dict[str, TensorInfo]
    metadata: dict[str, str]
    data_offset: int


def parse_header(read: RangeReader, file_size: int | None = None) -> Header:
    first = read(0, HEADER_PREFETCH if file_size is None else min(HEADER_PREFETCH, file_size))
    if len(first) < 8:
        raise ValueError("file too small to be safetensors")
    (n,) = struct.unpack("<Q", first[:8])
    if n > MAX_HEADER:
        raise ValueError(f"implausible safetensors header length {n}")
    raw = first[8 : 8 + n]
    if len(raw) < n:
        raw += read(8 + len(raw), n - len(raw))
    obj = json.loads(raw)
    data_offset = 8 + n
    metadata = obj.pop("__metadata__", {}) or {}
    tensors = {}
    for name, entry in obj.items():
        s, e = entry["data_offsets"]
        tensors[name] = TensorInfo(
            name=name,
            dtype=entry["dtype"],
            shape=tuple(entry["shape"]),
            start=data_offset + s,
            end=data_offset + e,
        )
    return Header(tensors=tensors, metadata=metadata, data_offset=data_offset)


def _fp8_table(exp_bits: int, man_bits: int, bias: int, fn: bool) -> np.ndarray:
    """Lookup table from byte code to float32 for an 8-bit float format."""
    out = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        e = (code >> man_bits) & ((1 << exp_bits) - 1)
        m = code & ((1 << man_bits) - 1)
        if fn and e == (1 << exp_bits) - 1 and m == (1 << man_bits) - 1:
            out[code] = np.nan  # E4M3FN: only S.1111.111 is NaN, no infinities
        elif not fn and e == (1 << exp_bits) - 1:
            out[code] = sign * (np.inf if m == 0 else np.nan)
        elif e == 0:
            out[code] = sign * (m / (1 << man_bits)) * 2.0 ** (1 - bias)
        else:
            out[code] = sign * (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)
    return out


_E4M3 = _fp8_table(4, 3, 7, fn=True)
_E5M2 = _fp8_table(5, 2, 15, fn=False)


def decode(buf: bytes, dtype: str) -> np.ndarray:
    """Decode raw little-endian tensor bytes to a float32 vector."""
    if dtype == "BF16":
        u = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32)
    if dtype == "F16":
        return np.frombuffer(buf, dtype="<f2").astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(buf, dtype="<f4").copy()
    if dtype == "F64":
        return np.frombuffer(buf, dtype="<f8").astype(np.float32)
    if dtype == "F8_E4M3":
        return _E4M3[np.frombuffer(buf, dtype=np.uint8)]
    if dtype == "F8_E5M2":
        return _E5M2[np.frombuffer(buf, dtype=np.uint8)]
    raise ValueError(f"unsupported dtype for decoding: {dtype}")


def read_rows(read: RangeReader, info: TensorInfo, row0: int, k: int) -> np.ndarray:
    """Read rows [row0, row0+k) of a tensor as a float32 matrix of shape (k, cols).

    1-D and 0-D tensors are returned whole as a single row.
    """
    if len(info.shape) <= 1:
        return decode(read(info.start, info.nbytes), info.dtype).reshape(1, -1)
    k = max(1, min(k, info.rows - row0))
    rb = info.row_bytes
    buf = read(info.start + row0 * rb, k * rb)
    return decode(buf, info.dtype).reshape(k, -1)


def encode_fp8(a: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest F8_E4M3 code (saturating at ±448)."""
    pos = _E4M3[:0x7F]  # codes 0x00..0x7E: the finite non-negative values, ascending
    x = np.abs(a.ravel())
    i = np.clip(np.searchsorted(pos, x), 1, len(pos) - 1)
    code = np.where(x - pos[i - 1] <= pos[i] - x, i - 1, i).astype(np.uint8)
    return (code | (np.signbit(a.ravel()).astype(np.uint8) << 7)).reshape(a.shape)


def encode(a: np.ndarray, dtype: str) -> bytes:
    """Encode a float array as raw little-endian bytes (F32/F16/BF16/F8_E4M3)."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    if dtype == "F32":
        return a.astype("<f4").tobytes()
    if dtype == "F16":
        return a.astype("<f2").tobytes()
    if dtype == "BF16":
        u = a.view(np.uint32)  # round to nearest even
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()
    if dtype == "F8_E4M3":
        return encode_fp8(a).tobytes()
    raise ValueError(f"unsupported dtype for encoding: {dtype}")


def write_safetensors(
    path: str,
    tensors: dict[str, np.ndarray],
    dtype: str | dict[str, str] = "F32",
    metadata: dict[str, str] | None = None,
) -> None:
    """Minimal writer used by tests and the synthetic-derivative factory.

    `dtype` is one storage dtype for all tensors, or a per-tensor map (default F32).
    """
    header: dict[str, object] = {}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        dt = dtype.get(name, "F32") if isinstance(dtype, dict) else dtype
        b = encode(arr, dt)
        header[name] = {
            "dtype": dt,
            "shape": list(np.shape(arr)),
            "data_offsets": [offset, offset + len(b)],
        }
        blobs.append(b)
        offset += len(b)
    if metadata:
        header["__metadata__"] = metadata
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)  # align data to 8 bytes like the reference implementation
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
