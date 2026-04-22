"""roboeval CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from roboeval import __version__
from roboeval.hashing import content_hash
from roboeval.registry import (
    list_metrics,
    list_policies,
    list_suites,
    load_metric,
    load_policy,
    load_suite,
)
from roboeval.runner import run_eval
from roboeval.schema import EvalResult

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Universal evaluation harness for robot policies.",
)
list_app = typer.Typer(no_args_is_help=True, help="List discovered plugins.")
schema_app = typer.Typer(no_args_is_help=True, help="Inspect the EvalResult JSON schema.")
app.add_typer(list_app, name="list")
app.add_typer(schema_app, name="schema")
console = Console()


def _split_revision(spec: str) -> tuple[str, str | None]:
    """'name@rev' -> ('name', 'rev'); 'name' -> ('name', None)."""
    if "@" in spec:
        name, rev = spec.split("@", 1)
        return name, rev or None
    return spec, None


@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version")] = False,
) -> None:
    if version:
        typer.echo(f"roboeval {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


@list_app.command("policies")
def _list_policies() -> None:
    for n in list_policies():
        typer.echo(n)


@list_app.command("suites")
def _list_suites() -> None:
    for n in list_suites():
        typer.echo(n)


@list_app.command("metrics")
def _list_metrics() -> None:
    for n in list_metrics():
        typer.echo(n)


@app.command()
def run(
    policy: Annotated[str, typer.Option("--policy", "-p", help="Registered policy name.")],
    suite: Annotated[str, typer.Option("--suite", "-s", help="Registered suite name.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Where to write the result JSON.")],
    episodes: Annotated[int | None, typer.Option("--episodes", "-n", help="Override episode count.")] = None,
    seed: Annotated[int, typer.Option("--seed", help="Top-level seed.")] = 0,
    container_digest: Annotated[str | None, typer.Option(help="OCI digest of the runner image.")] = None,
    metric: Annotated[
        list[str] | None,
        typer.Option(
            "--metric",
            "-m",
            help="Metric names to aggregate. Defaults to all built-in metrics.",
        ),
    ] = None,
) -> None:
    """Run a policy against a suite and write a schema-valid EvalResult."""

    metric_names = metric if metric else list_metrics()
    metric_instances = [load_metric(m)() for m in metric_names]

    policy_name, policy_rev_override = _split_revision(policy)
    suite_name, suite_rev_override = _split_revision(suite)

    policy_obj = load_policy(policy_name)()
    if policy_rev_override:
        policy_obj.revision = policy_rev_override
    suite_obj = load_suite(suite_name)()
    if suite_rev_override:
        suite_obj.revision = suite_rev_override

    command = "roboeval " + " ".join(sys.argv[1:])

    result = run_eval(
        policy=policy_obj,
        suite=suite_obj,
        metrics=metric_instances,
        seed=seed,
        command=command,
        n_episodes=episodes,
        container_digest=container_digest,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    _print_summary(result)
    typer.echo(f"\nWrote {out}")


@app.command()
def validate(
    path: Annotated[Path, typer.Argument(help="Path to a result.json")],
) -> None:
    """Validate that a result file conforms to the current schema."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        EvalResult.model_validate(raw)
    except ValidationError as exc:
        console.print(f"[red]INVALID[/red] {path}")
        console.print(str(exc))
        raise typer.Exit(code=2) from None
    console.print(f"[green]OK[/green] {path}")


@app.command()
def report(
    path: Annotated[Path, typer.Argument(help="Path to a result.json")],
) -> None:
    """Pretty-print a result to the terminal."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    result = EvalResult.model_validate(raw)
    _print_summary(result)


@app.command(name="hash")
def hash_(
    path: Annotated[Path, typer.Argument(help="Path to a result.json")],
) -> None:
    """Print a deterministic content hash of a result (excludes wallclock/timestamps)."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    typer.echo(content_hash(EvalResult.model_validate(raw)))


@schema_app.command("export")
def schema_export(
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write JSON Schema here. Default: stdout."),
    ] = None,
) -> None:
    """Export the EvalResult JSON Schema for non-Python consumers (TS, Rust, ...)."""

    schema = EvalResult.model_json_schema()
    payload = json.dumps(schema, indent=2, sort_keys=True)
    if out is None:
        typer.echo(payload)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        typer.echo(f"Wrote {out}")


def _print_summary(result: EvalResult) -> None:
    header = Table.grid(padding=(0, 2))
    header.add_row("policy", f"{result.policy_id}@{result.policy_revision}")
    header.add_row("suite", f"{result.suite_id}@{result.suite_revision}")
    header.add_row("episodes", str(len(result.episodes)))
    header.add_row("wallclock", f"{result.wallclock_s:.2f}s" if result.wallclock_s else "?")
    console.print(header)

    table = Table(title="Aggregated metrics", show_header=True, header_style="bold")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_column("unit")
    table.add_column("hib")
    for m in result.metrics:
        table.add_row(m.name, f"{m.value:.4f}", m.unit or "", "↑" if m.higher_is_better else "↓")
    console.print(table)


if __name__ == "__main__":
    app()
