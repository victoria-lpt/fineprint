"""fineprint command line: `info` and `diff`."""

from __future__ import annotations

import json
import math
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .compare import DiffReport, diff
from .model import NoSafetensors, build_index
from .sources import open_source

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Read the fine print of any Hugging Face model: see what was changed vs its base.",
)
console = Console()
BLOCKS = " ▁▂▃▄▅▆▇█"


def _mb(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n} B"


def sparkline(values: list[float]) -> str:
    finite = [v for v in values if not math.isnan(v)]
    top = max(finite, default=0.0)
    if top <= 0:
        return "".join("·" if math.isnan(v) else BLOCKS[0] for v in values)
    out = []
    for v in values:
        if math.isnan(v):
            out.append("·")
        else:
            out.append(BLOCKS[min(8, max(1 if v > 1e-6 else 0, round(math.sqrt(v / top) * 8)))])
    return "".join(out)


@app.command()
def version() -> None:
    """Print the version."""
    console.print(__version__)


@app.command()
def info(
    model: Annotated[str, typer.Argument(help="Hub repo id or local folder")],
    revision: Annotated[str | None, typer.Option(help="Branch, tag or commit")] = None,
) -> None:
    """Show declared base, weight files and tensor summary (headers only)."""
    src = open_source(model, revision)
    idx = build_index(src)
    console.print(f"[bold]{src.id}[/bold]")
    console.print(f"declared base : {', '.join(src.declared_base()) or '—'}")
    console.print(f"weight files  : {len(idx.weight_files)}")
    console.print(f"tensors       : {len(idx.tensors)}  ({idx.n_layers} layers)")
    console.print(f"dtypes        : {', '.join(f'{k}×{v}' for k, v in idx.dtypes.items())}")
    console.print(f"weights size  : {_mb(idx.total_bytes)}")
    console.print(f"[dim]read {_mb(src.bytes_read)}[/dim]")


def _print_report(r: DiffReport, top: int) -> None:
    console.print(f"[bold]{r.model}[/bold]  vs  [bold]{r.base}[/bold]")
    if r.declared_base:
        mark = "✓" if r.base in r.declared_base else "≠"
        console.print(
            f"declared base: {', '.join(r.declared_base)}  [dim]({mark} compared base)[/dim]"
        )
    else:
        console.print("declared base: — [dim](none in model card)[/dim]")

    if r.reupload.identical:
        console.print(
            f"\n[bold yellow]Exact re-upload[/bold yellow]: {r.reupload.note}. No weights read."
        )
        console.print(f"[dim]read {_mb(r.bytes_read)} · {r.seconds:.1f}s[/dim]")
        return
    console.print(f"file hashes  : {r.reupload.note}")

    changed = [t for t in r.tensors if t.changed]
    console.print(f"\ntensors compared: {len(r.tensors)}   changed: {len(changed)}")
    if r.only_in_model or r.only_in_base or r.shape_mismatch:
        console.print(
            f"[yellow]structure: {len(r.only_in_model)} only in model, "
            f"{len(r.only_in_base)} only in base, "
            f"{len(r.shape_mismatch)} shape changes[/yellow]"
        )
    pl = r.per_layer()
    if pl:
        console.print(f"changed per layer  [dim]0[/dim] {sparkline(pl)} [dim]{len(pl) - 1}[/dim]")

    if changed:
        t = Table(box=None, show_header=True, header_style="dim", pad_edge=False)
        t.add_column("tensor")
        t.add_column("rel Δ", justify="right")
        t.add_column("cos", justify="right")
        for d in sorted(changed, key=lambda x: -x.rel_delta)[:top]:
            t.add_row(d.name, f"{d.rel_delta:.4g}", f"{d.cosine:.5f}")
        console.print()
        console.print(t)
    console.print(
        f"\n[dim]read {_mb(r.bytes_read)} of {_mb(r.model_bytes)} · {r.seconds:.1f}s[/dim]"
    )


@app.command("diff")
def diff_cmd(
    model: Annotated[str, typer.Argument(help="Derivative: Hub repo id or local folder")],
    base: Annotated[
        str | None, typer.Argument(help="Base to compare against (default: the declared base)")
    ] = None,
    rows: Annotated[int, typer.Option(help="Rows sampled per tensor")] = 4,
    budget_mb: Annotated[float, typer.Option(help="Max MB read per model")] = 24,
    seed: Annotated[int, typer.Option(help="Row-sampling seed")] = 0,
    top: Annotated[int, typer.Option(help="Most-changed tensors to list")] = 10,
    force: Annotated[bool, typer.Option(help="Read weights even if files are identical")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON")] = False,
) -> None:
    """Compare a derivative with its base."""
    src = open_source(model)
    if base is None:
        declared = src.declared_base()
        if not declared:
            console.print("[red]No base_model in the model card; pass BASE explicitly.[/red]")
            raise typer.Exit(2)
        base = declared[0]
    try:
        rep = diff(
            src, open_source(base), k=rows, budget=int(budget_mb * 2**20), seed=seed, force=force
        )
    except NoSafetensors as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(2) from None
    if as_json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        _print_report(rep, top)


if __name__ == "__main__":
    app()
