"""fineprint command line: `info` and `diff`."""

from __future__ import annotations

import json
import math
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .adapter import declared_base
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
    console.print(f"declared base : {', '.join(declared_base(src)) or '—'}")
    console.print(f"weight files  : {len(idx.weight_files)}")
    console.print(f"tensors       : {len(idx.tensors)}  ({idx.n_layers} layers)")
    console.print(f"dtypes        : {', '.join(f'{k}×{v}' for k, v in idx.dtypes.items())}")
    console.print(f"weights size  : {_mb(idx.total_bytes)}")
    console.print(f"[dim]read {_mb(src.bytes_read)}[/dim]")


SHADES = " ░▒▓█"
ZONE_LABELS = {
    "vocabulary": "Vocabulary",
    "early": "Early",
    "middle": "Middle",
    "late": "Late",
    "output": "Output",
}


def _zones_line(zones: dict[str, float]) -> str:
    parts = []
    for z, label in ZONE_LABELS.items():
        v = zones.get(z, 0.0)
        shade = SHADES[0] if v <= 0 else SHADES[min(4, 1 + int(v * 3.999))]
        parts.append(f"{label} [magenta]{shade * 3}[/magenta]")
    return "  ".join(parts)


def _print_report(r: DiffReport, top: int, details: bool) -> None:
    v = r.verdict
    console.print(f"[dim]{r.model}  vs  {r.base}[/dim]\n")
    if v is not None:
        console.print(f"[bold]{v.title}[/bold]")
        console.print(v.explanation)
        if v.claim_warning:
            console.print(f"[yellow]⚠ {v.claim_warning}[/yellow]")
        if v.zones and v.where not in ("", "nothing"):
            console.print(f"\nChanged: [bold]{v.where}[/bold]")
            console.print(_zones_line(v.zones))
    total = f" of {_mb(r.model_bytes)}" if r.model_bytes else ""
    hint = "" if details else "  · --details for the numbers"
    console.print(f"\n[dim]read {_mb(r.bytes_read)}{total} · {r.seconds:.1f}s{hint}[/dim]")
    if details:
        _print_details(r, top)


def _print_details(r: DiffReport, top: int) -> None:
    v = r.verdict
    console.print()
    if v is not None:
        p = f" ({v.probability:.0%})" if v.probability is not None else ""
        console.print(f"[dim]confidence:[/dim] {v.confidence}{p}")
        for e in v.evidence:
            console.print(f"[dim]·[/dim] {e}")
    console.print(
        f"[dim]declared base:[/dim] {', '.join(r.declared_base) or '—'}"
        f"   [dim]card says:[/dim] {r.claimed_relation or '—'}"
    )
    console.print(f"[dim]file hashes:[/dim] {r.reupload.note}")
    if r.only_in_model or r.only_in_base or r.shape_mismatch:
        console.print(
            f"[dim]structure:[/dim] {len(r.only_in_model)} only in model, "
            f"{len(r.only_in_base)} only in base, {len(r.shape_mismatch)} shape changes"
        )
    pl = r.per_layer()
    if pl:
        console.print(f"[dim]per layer:[/dim] 0 {sparkline(pl)} {len(pl) - 1}")
    changed = [t for t in r.tensors if t.changed]
    if changed:
        t = Table(box=None, show_header=True, header_style="dim", pad_edge=False)
        t.add_column("tensor")
        t.add_column("rel Δ", justify="right")
        t.add_column("cos", justify="right")
        t.add_column("rank", justify="right")
        for d in sorted(changed, key=lambda x: -x.rel_delta)[:top]:
            rank = "" if d.eff_rank is None else f"{d.eff_rank}/{d.rows_read}"
            t.add_row(d.name, f"{d.rel_delta:.4g}", f"{d.cosine:.5f}", rank)
        console.print()
        console.print(t)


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
    details: Annotated[bool, typer.Option(help="Show evidence and per-tensor numbers")] = False,
) -> None:
    """Compare a derivative with its base."""
    src = open_source(model)
    if base is None:
        declared = declared_base(src)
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
        _print_report(rep, top, details)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Address to listen on")] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="PORT", help="Port")] = 7860,
) -> None:
    """Run the web page (needs the `web` extra: pip install "model-fineprint[web]")."""
    try:
        import uvicorn

        from .web.app import app as web_app
    except ImportError:
        console.print(
            '[red]The web page needs extra packages: pip install "model-fineprint[web]"[/red]'
        )
        raise typer.Exit(2) from None
    uvicorn.run(web_app, host=host, port=port)


if __name__ == "__main__":
    app()
