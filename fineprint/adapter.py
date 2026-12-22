"""Read a separate LoRA file and measure what it would change in its base.

A LoRA stores two small matrices per layer, A and B. Loading it adds scaling * (B @ A) to
the base weight, so the change can be computed for a few rows without merging anything.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from threadpoolctl import threadpool_limits

from .model import ModelIndex, expert_of, layer_of
from .plan import row_block
from .safetensors_io import FLOAT_DTYPES, TensorInfo, parse_header, read_rows
from .sources import Source

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
PEFT_PREFIX = "base_model.model."
LORA_RE = re.compile(r"^(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$")
# The same text layers are filed under different prefixes by different tools and versions.
TEXT_PREFIXES = (
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "transformer.",
    "model.",
    "",
)
SCALED = (".weight_scale", ".weight_scale_inv")  # stored values are not the real weights
ZERO_CHECK_BYTES = 32 * 2**20
MAX_EXPERTS = 2
BUDGET = 16 * 2**20  # LoRAs are small, so less reading than for whole models is enough


@dataclass
class Module:
    """One adapted layer: its LoRA pair and the base weight it changes, if found."""

    name: str
    a: TensorInfo
    b: TensorInfo
    base: str | None = None

    @property
    def rank(self) -> int:
        return self.a.shape[0]


@dataclass
class AdapterInfo:
    rank: int  # the most common rank
    scaling: float  # the most common scaling
    modules: int
    matched: int  # modules whose base weight was found by name
    layout: str  # same | prefix | partial: how layer names compare with the base
    parts: list[str]  # attention | feed-forward | output | vocabulary | other
    targets: list[str]  # short layer names, e.g. q_proj
    replaced: list[str] = field(default_factory=list)  # whole tensors shipped with the LoRA
    size_clashes: int = 0
    measurable: bool = True  # False when the base stores its weights packed
    untrained: bool = False


def holds_only_adapter(src: Source) -> bool:
    """True if the main folder has adapter weights and no full model beside them."""
    weights = [f.name for f in src.files() if f.name.endswith(".safetensors") and "/" not in f.name]
    return bool(weights) and all(n.startswith("adapter") for n in weights)


def file_size(src: Source) -> int | None:
    return next((f.size for f in src.files() if f.name == WEIGHTS), None)


def load_config(src: Source) -> dict | None:
    """The adapter's settings if it is a plain LoRA that FinePrint can read, else None."""
    names = {f.name for f in src.files()}
    if WEIGHTS not in names or CONFIG not in names:
        return None
    config = json.loads(src.read_small(CONFIG))
    plain = config.get("peft_type") == "LORA" and not config.get("use_dora")
    return config if plain else None


def declared_base(src: Source) -> list[str]:
    """The base named by the model card or, failing that, by the adapter's own settings."""
    declared = src.declared_base()
    if not declared and any(f.name == CONFIG for f in src.files()):
        name = json.loads(src.read_small(CONFIG)).get("base_model_name_or_path")
        declared = [name] if name else []
    return declared


def _pattern(patterns: dict | None, name: str, default: float) -> float:
    """PEFT's per-layer overrides: a key matches a whole name or its dotted ending."""
    for key, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", name):
            return value
    return default


def rank_of(config: dict, m: Module) -> int:
    # The settings come first: PEFT stores packed experts with all their ranks in one matrix.
    return _pattern(config.get("rank_pattern"), m.name, config.get("r") or m.rank)


def scaling_of(config: dict, m: Module) -> float:
    r = rank_of(config, m)
    alpha = _pattern(config.get("alpha_pattern"), m.name, config.get("lora_alpha") or r)
    return alpha / (math.sqrt(r) if config.get("use_rslora") else r)


def read_modules(tensors: dict[str, TensorInfo]) -> tuple[list[Module], list[str]]:
    """LoRA pairs, plus the names of tensors the adapter replaces outright."""
    pairs: dict[str, dict[str, TensorInfo]] = defaultdict(dict)
    replaced = []
    for name, info in tensors.items():
        short = name.removeprefix(PEFT_PREFIX)
        if m := LORA_RE.match(short):
            pairs[m[1]][m[2]] = info
        elif "lora_" not in short:
            replaced.append(short)
    modules = [
        Module(n, p["A"], p["B"])
        for n, p in sorted(pairs.items())
        if len(p) == 2 and len(p["A"].shape) == len(p["B"].shape) == 2
    ]
    return modules, sorted(replaced)


def match_base(modules: list[Module], base: ModelIndex) -> str:
    """Find each module's base weight; returns how the layer names compare."""
    owners = {n.rsplit(".", 1)[0] for n in base.tensors}

    def renamed(name: str) -> str | None:
        head = next(p for p in TEXT_PREFIXES if name.startswith(p))
        found = {p + name[len(head) :] for p in TEXT_PREFIXES} & owners
        return found.pop() if len(found) == 1 else None

    moved = 0
    for m in modules:
        owner = m.name if m.name in owners else renamed(m.name)
        moved += owner is not None and owner != m.name
        m.base = owner and f"{owner}.weight"
    if any(m.base is None for m in modules):
        return "partial"
    return "prefix" if moved else "same"


def part_of(name: str) -> str:
    if name.endswith(("lm_head", "embed_out")):
        return "output"
    if name.endswith(("embed_tokens", "wte")):
        return "vocabulary"
    if re.search(r"attn|attention|(^|\.)(q|k|v|o|out)_proj$", name):
        return "attention"
    if re.search(r"mlp|feed_forward|ffn|experts|(gate|up|down)_proj$", name):
        return "feed-forward"
    return "other"


def _fits(m: Module, w: TensorInfo, sideways: bool) -> bool:
    shape = (m.b.shape[0], m.a.shape[1])
    return w.shape == (shape[::-1] if sideways else shape)


def spread(n: int, total: int) -> list[int]:
    """n positions spaced evenly over range(total)."""
    return sorted({int((i + 0.5) * total / n) for i in range(n)})


def pick(modules: list[Module], cost: Callable[[Module], int], budget: int) -> list[Module]:
    """Choose what to read within the budget: whole layers, spread evenly over the model.

    When even three whole layers are too much, read the same few matrices from each of them,
    so that layers stay comparable.
    """
    if not modules:
        return []
    layers: dict[int | None, list[Module]] = defaultdict(list)
    experts: dict[int | None, set[int]] = defaultdict(set)
    for m in modules:
        layer, expert = layer_of(m.name), expert_of(m.name)
        if expert is not None:
            if expert not in experts[layer] and len(experts[layer]) == MAX_EXPERTS:
                continue
            experts[layer].add(expert)
        layers[layer].append(m)
    loose = layers.pop(None, [])  # e.g. the output layer
    groups = [layers[n] for n in sorted(layers)]

    def fits(chosen: list[Module]) -> bool:
        return sum(map(cost, chosen)) <= budget

    fewest = min(3, len(groups))
    for n in range(len(groups), fewest, -1):
        chosen = loose + [m for g in spread(n, len(groups)) for m in groups[g]]
        if fits(chosen):
            return chosen
    few = [groups[g] for g in spread(fewest, len(groups))] if groups else []
    longest = max(map(len, [loose, *few]))
    for step in range(1, longest + 1):
        chosen = loose[::step] + [m for group in few for m in group[::step]]
        if fits(chosen):
            break
    return chosen


def inspect(
    src: Source,
    base_src: Source,
    base: ModelIndex,
    config: dict,
    k: int = 4,
    budget: int = BUDGET,
    workers: int = 16,
    seed: int = 0,
) -> tuple[AdapterInfo, list[tuple[str, np.ndarray, np.ndarray]]] | None:
    """Describe a LoRA and return (base tensor, base rows, rows with the LoRA added)."""
    size = file_size(src)

    def read(start: int, n: int) -> bytes:
        return src.read_range(WEIGHTS, start, n)

    tensors = parse_header(read, size).tensors
    modules, replaced = read_modules(tensors)
    if not modules:
        return None
    layout = match_base(modules, base)
    sideways = bool(config.get("fan_in_fan_out"))  # GPT-2 stores matrices transposed
    scaled = any(n.endswith(SCALED) for n in base.tensors)

    found = [(m, base.tensors[m.base]) for m in modules if m.base in base.tensors]
    if sum(m.base is not None for m in modules) <= len(modules) / 2:
        found = []  # so few matches may be chance, e.g. another part of a multi-part model
    plain = [(m, w) for m, w in found if w.dtype in FLOAT_DTYPES and len(w.shape) == 2]
    usable = [(m, w) for m, w in plain if _fits(m, w, sideways) and not scaled]
    weight = {m.name: w for m, w in usable}

    info = AdapterInfo(
        rank=Counter(rank_of(config, m) for m in modules).most_common(1)[0][0],
        scaling=Counter(scaling_of(config, m) for m in modules).most_common(1)[0][0],
        modules=len(modules),
        matched=sum(m.base is not None for m in modules),
        layout=layout,
        parts=sorted({part_of(m.name) for m in modules}),
        targets=sorted({m.name.rsplit(".", 1)[-1] for m in modules}),
        replaced=replaced,
        size_clashes=sum(not _fits(m, w, sideways) for m, w in plain),
        measurable=bool(usable),
    )

    def cost(m: Module) -> int:
        w = weight[m.name]
        lora = m.a.nbytes + (m.b.nbytes if sideways else k * m.b.row_bytes)
        return lora + k * w.row_bytes

    def change(m: Module) -> tuple[str, np.ndarray, np.ndarray]:
        w = weight[m.name]
        row0, rows = row_block(w, k, seed)
        a = read_rows(read, m.a, 0, m.a.rows)
        if sideways:
            b = read_rows(read, m.b, 0, m.b.rows)
            delta = a.T[row0 : row0 + rows] @ b.T
        else:
            delta = read_rows(read, m.b, row0, rows) @ a
        file = base.file_of[m.base]
        old = read_rows(lambda s, n: base_src.read_range(file, s, n), w, row0, rows)
        return m.base, old, old + scaling_of(config, m) * delta

    with threadpool_limits(1), ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(change, pick([m for m, _ in usable], cost, budget)))
        only_pairs = len(tensors) == 2 * len(modules)
        if only_pairs and all(np.array_equal(old, new) for _, old, new in rows):
            # B starts at zero and training moves it. Read every B before saying so.
            total = sum(m.b.nbytes for m in modules)
            info.untrained = total <= ZERO_CHECK_BYTES and not any(
                ex.map(lambda m: read_rows(read, m.b, 0, m.b.rows).any(), modules)
            )
    return info, rows
