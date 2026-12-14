"""Example results shown on the page without waiting: real models, checked ahead of time.

uv run python -m fineprint.web.examples   # re-check them and rewrite examples.json
"""

from __future__ import annotations

import json
from pathlib import Path

EXAMPLES = (
    ("LoRA", "Sexyparabola/smollm2-135m-tictactoe"),
    ("fine-tune", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("merge", "MergekitCloud/mergekit-125"),
    ("re-upload", "unsloth/SmolLM2-135M-Instruct"),
)
EXAMPLES_FILE = Path(__file__).parent / "static" / "examples.json"


def load(path: Path = EXAMPLES_FILE) -> list[dict]:
    """[{"name": ..., "result": <same JSON as /api/check>}, ...]; empty if missing."""
    return json.loads(path.read_text()) if path.exists() else []


def main() -> None:
    from .app import Checker, hub

    check = Checker(hub)
    out = [{"name": name, "result": check(model, None)} for name, model in EXAMPLES]
    EXAMPLES_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for e in out:
        print(f"{e['name']:<10} {e['result']['title']}")


if __name__ == "__main__":
    main()
