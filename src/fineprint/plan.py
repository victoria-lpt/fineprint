"""Choose which tensors and rows to read, within a byte budget.

The same names and the same rows are used for both models, so their slices line up.
Row choice is a deterministic function of the tensor name and a seed.
"""

from __future__ import annotations

import zlib
from collections import defaultdict
from dataclasses import dataclass

from .model import ModelIndex, expert_of, layer_of
from .safetensors_io import FLOAT_DTYPES, TensorInfo


@dataclass(frozen=True)
class Slice:
    name: str
    row0: int
    k: int


def _h(s: str, seed: int) -> int:
    return zlib.crc32(f"{seed}:{s}".encode())


def row_block(info: TensorInfo, k: int, seed: int) -> tuple[int, int]:
    if len(info.shape) <= 1:
        return 0, 1
    k = min(k, info.rows)
    return _h(info.name, seed) % (info.rows - k + 1), k


def slice_bytes(info: TensorInfo, k: int) -> int:
    return info.nbytes if len(info.shape) <= 1 else min(k, info.rows) * info.row_bytes


def make_plan(
    a: ModelIndex,
    names: list[str],
    k: int = 4,
    budget: int = 24 * 2**20,
    max_experts: int = 2,
    seed: int = 0,
) -> list[Slice]:
    """Pick slices for the given shared tensor names.

    Keeps every non-layer tensor, at most `max_experts` experts per layer (deterministic),
    and thins out layers evenly if the per-model byte budget would be exceeded.
    """
    keep = []
    by_layer: dict[int, list[str]] = defaultdict(list)
    n_experts: dict[int, int] = defaultdict(int)
    for n in names:
        e = expert_of(n)
        if e is not None:
            lay = layer_of(n) or 0
            n_experts[lay] = max(n_experts[lay], e + 1)
    for n in names:
        info = a.tensors[n]
        if info.dtype not in FLOAT_DTYPES:
            continue
        e = expert_of(n)
        if e is not None:
            lay = layer_of(n) or 0
            ne = n_experts[lay]
            chosen = {(_h(f"L{lay}", seed) + i * 7919) % ne for i in range(max_experts)}
            if e not in chosen:
                continue
        lay = layer_of(n)
        if lay is None:
            keep.append(n)
        else:
            by_layer[lay].append(n)

    def cost(ns: list[str]) -> int:
        return sum(slice_bytes(a.tensors[n], k) for n in ns)

    layers = sorted(by_layer)
    stride = 1
    while stride < max(1, len(layers)):
        chosen_layers = layers[::stride]
        if layers and layers[-1] not in chosen_layers:
            chosen_layers.append(layers[-1])
        total = cost(keep) + sum(cost(by_layer[layer]) for layer in chosen_layers)
        if total <= budget:
            break
        stride += 1
    else:
        chosen_layers = layers[:1] + layers[-1:] if layers else []

    selected = keep + [n for layer in chosen_layers for n in by_layer[layer]]
    out = []
    for n in sorted(selected, key=lambda x: (layer_of(x) if layer_of(x) is not None else -1, x)):
        r0, kk = row_block(a.tensors[n], k, seed)
        out.append(Slice(n, r0, kk))
    return out
