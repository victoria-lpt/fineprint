"""A model as a map of tensor name -> (file, TensorInfo), built from headers only."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .safetensors_io import Header, TensorInfo, parse_header
from .sources import Source, load_index

LAYER_RE = re.compile(r"\.(?:layers|h|blocks|layer|block)\.(\d+)\.")
EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


class NoSafetensors(RuntimeError):
    pass


@dataclass
class ModelIndex:
    source: Source
    tensors: dict[str, TensorInfo]
    file_of: dict[str, str]
    weight_files: list[str]

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())

    @property
    def n_layers(self) -> int:
        idx = [layer_of(n) for n in self.tensors]
        return max((i for i in idx if i is not None), default=-1) + 1

    @property
    def dtypes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors.values():
            out[t.dtype] = out.get(t.dtype, 0) + 1
        return out


def layer_of(name: str) -> int | None:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def expert_of(name: str) -> int | None:
    m = EXPERT_RE.search(name)
    return int(m.group(1)) if m else None


def tensor_kind(name: str) -> str:
    """Name with the layer/expert numbers removed, e.g. 'model.layers.*.self_attn.q_proj.weight'."""
    return EXPERT_RE.sub(
        ".experts.*.", LAYER_RE.sub(lambda m: m.group(0).replace(m.group(1), "*"), name)
    )


def build_index(src: Source, workers: int = 8) -> ModelIndex:
    files = {f.name: f for f in src.files()}
    weight_map = load_index(src)
    if weight_map is not None:
        weight_files = sorted(set(weight_map.values()))
    else:
        weight_files = sorted(n for n in files if n.endswith(".safetensors"))
    if not weight_files:
        gguf = [n for n in files if n.endswith(".gguf")]
        hint = " (GGUF files aren't supported yet)" if gguf else ""
        raise NoSafetensors(f"{src.id}: no .safetensors weights found{hint}")

    def header(fn: str) -> tuple[str, Header]:
        return fn, parse_header(
            lambda s, n: src.read_range(fn, s, n), files[fn].size if fn in files else None
        )

    tensors: dict[str, TensorInfo] = {}
    file_of: dict[str, str] = {}
    with ThreadPoolExecutor(workers) as ex:
        for fn, h in ex.map(header, weight_files):
            for name, info in h.tensors.items():
                tensors[name] = info
                file_of[name] = fn
    return ModelIndex(src, tensors, file_of, weight_files)
