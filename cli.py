#!/usr/bin/env python3
"""
SchemaInfer-AI CLI

Infer database schemas from CSV, JSON, or JSONL files from the terminal.

Usage examples:
    python cli.py data.csv
    python cli.py data.json --dialect mysql --output schema.sql
    python cli.py data.csv --mock --report
    python cli.py data.csv --json-output schema.json
    python cli.py --compare schema_a.csv schema_b.csv
    python cli.py --version
"""

import argparse
import json
import os
import sys

# Default to mock when no API key is configured; real-key users can pass --no-mock
os.environ.setdefault("MOCK_MODE", "true")

from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.progress import Progress, SpinnerColumn, TextColumn  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.text import Text  # noqa: E402
from rich import box  # noqa: E402

from schemainfer_ai import (  # noqa: E402
    infer_schema_from_file,
    compare_schemas,
    _SUPPORTED_DIALECTS,
)

__version__ = "0.1.0"

console = Console()


def _print_banner() -> None:
    """Print the startup banner using Rich."""
    title = Text()
    title.append("SchemaInfer-AI", style="bold cyan")
    title.append(f"  v{__version__}", style="dim")
    subtitle = Text("Infer database schemas from CSV / JSON / JSONL using AI\n", style="italic")
    subtitle.append("Built autonomously by NEO · https://heyneo.so", style="dim blue")
    console.print(Panel(Text.assemble(title, "\n", subtitle), expand=False, border_style="cyan"))


def _print_result(result: dict, show_report: bool = False, output_sql: str | None = None) -> None:
    """Render schema inference results as Rich tables."""
    enhanced = result["enhanced_schema"]
    raw = result["raw_schema"]
    ddl = result["ddl"]
    quality = result["quality_report"]

    # ── Header ────────────────────────────────────────────────────────────────
    console.print()
    header = Table.grid(padding=(0, 1))
    header.add_row(
        f"[bold cyan]Table:[/] [bold]{enhanced.get('table_name', '?')}[/]",
        f"[dim]{raw['row_count']:,} rows × {raw['column_count']} columns[/]",
    )
    if enhanced.get("description"):
        header.add_row(f"[italic]{enhanced['description']}[/]")
    console.print(header)
    console.print(f"[dim]Generated at: {raw.get('generated_at', '—')}[/]")
    console.print()

    # ── Schema columns table ───────────────────────────────────────────────────
    schema_table = Table(
        title="[bold]Inferred Schema[/]",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold cyan",
    )
    schema_table.add_column("Column", style="bold", min_width=16)
    schema_table.add_column("SQL Type", style="green", min_width=16)
    schema_table.add_column("Nullable", justify="center", min_width=8)
    schema_table.add_column("Confidence", justify="right", min_width=10)
    schema_table.add_column("Constraints")

    for col_name, info in enhanced.get("columns", {}).items():
        raw_col = raw["columns"].get(col_name, {})
        nullable_val = raw_col.get("nullable")
        nullable = "[yellow]NULL[/]" if nullable_val else "[green]NOT NULL[/]"
        confidence_val = raw_col.get("confidence")
        confidence = f"{confidence_val:.0%}" if confidence_val is not None else "—"
        constraints = ", ".join(
            c for c in info.get("constraints", []) if c != "NOT NULL"
        )
        schema_table.add_row(col_name, info.get("sql_type", ""), nullable, confidence, constraints)

    console.print(schema_table)

    pk = enhanced.get("primary_key_suggestion")
    if pk:
        console.print(f"  [bold]Suggested primary key:[/] [cyan]{pk}[/]")

    idxs = enhanced.get("suggested_indexes", [])
    if idxs:
        console.print(f"  [bold]Suggested indexes:[/] {', '.join(idxs)}")

    # ── DDL ───────────────────────────────────────────────────────────────────
    console.print()
    console.print("[bold]Generated DDL:[/]")
    console.print(Panel(ddl, style="dim", border_style="green", expand=False))

    # ── Data quality report (optional) ────────────────────────────────────────
    if show_report:
        console.print()
        quality_table = Table(
            title="[bold]Data Quality Report[/]",
            box=box.ROUNDED,
            show_lines=True,
            header_style="bold magenta",
        )
        quality_table.add_column("Column", style="bold", min_width=16)
        quality_table.add_column("Complete", justify="right")
        quality_table.add_column("Unique", justify="right")
        quality_table.add_column("Outliers")

        for col_name, col_q in quality["columns"].items():
            completeness = f"{col_q['completeness']:.1%}"
            uniqueness = f"{col_q['uniqueness']:.1%}"
            outliers = (
                f"{col_q['outlier_count']} ({col_q['outlier_pct']:.1f}%)"
                if "outlier_count" in col_q
                else "—"
            )
            quality_table.add_row(col_name, completeness, uniqueness, outliers)

        summary_grid = Table.grid(padding=(0, 2))
        summary_grid.add_row(
            f"[bold]Overall completeness:[/] [green]{quality['overall_completeness']:.1%}[/]",
            f"[bold]Duplicate rows:[/] [yellow]{quality['duplicate_rows']}[/] "
            f"[dim]({quality['duplicate_pct']:.1f}%)[/]",
        )
        console.print(summary_grid)
        console.print(quality_table)

    # ── Write DDL to file ─────────────────────────────────────────────────────
    if output_sql:
        with open(output_sql, "w") as fh:
            fh.write(ddl)
        console.print(f"\n[green]✓ DDL written to {output_sql}[/]")


def main() -> None:
    """CLI entry point for SchemaInfer-AI."""
    parser = argparse.ArgumentParser(
        description="SchemaInfer-AI — infer database schemas from CSV/JSON/JSONL files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("file", nargs="?", help="CSV, JSON, or JSONL file to analyse")
    parser.add_argument(
        "--dialect",
        choices=list(_SUPPORTED_DIALECTS),
        default=os.getenv("SQL_DIALECT", "postgresql"),
        help="SQL dialect for DDL generation (default: postgresql)",
    )
    parser.add_argument(
        "--output", "-o",
        metavar="FILE",
        help="Write generated DDL to this .sql file",
    )
    parser.add_argument(
        "--json-output",
        metavar="FILE",
        help="Write full schema JSON (including quality report) to this file",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force mock mode — skip LLM call",
    )
    parser.add_argument(
        "--no-mock",
        action="store_true",
        help="Disable mock mode (requires API key in environment)",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print a per-column data quality report",
    )
    parser.add_argument(
        "--compare",
        metavar="FILE_B",
        help="Compare schema of FILE against FILE_B and print the diff",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"SchemaInfer-AI {__version__}",
    )

    args = parser.parse_args()

    _print_banner()

    if not args.file:
        parser.print_help()
        sys.exit(1)

    # Resolve mock mode
    if args.no_mock:
        os.environ["MOCK_MODE"] = "false"
    elif args.mock:
        os.environ["MOCK_MODE"] = "true"

    force_mock = os.getenv("MOCK_MODE", "true").lower() in ("1", "true", "yes")

    if args.compare:
        # ── Schema comparison mode ─────────────────────────────────────────────
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task("Analysing files…", total=None)
                with open(args.file, "rb") as fa:
                    result_a = infer_schema_from_file(
                        fa, args.file, force_mock=force_mock, dialect=args.dialect
                    )
                with open(args.compare, "rb") as fb:
                    result_b = infer_schema_from_file(
                        fb, args.compare, force_mock=force_mock, dialect=args.dialect
                    )
                progress.update(task, completed=True)
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]Error: {exc}[/]", file=sys.stderr)
            sys.exit(1)

        diff = compare_schemas(
            result_a["enhanced_schema"],
            result_b["enhanced_schema"],
            name_a=os.path.basename(args.file),
            name_b=os.path.basename(args.compare),
        )

        summary = diff["summary"]
        cmp_table = Table(
            title="[bold]Schema Comparison[/]",
            box=box.ROUNDED,
            header_style="bold cyan",
        )
        cmp_table.add_column("Metric")
        cmp_table.add_column("Count", justify="right")
        cmp_table.add_row(f"Only in {os.path.basename(args.file)}", str(summary["columns_only_in_a"]))
        cmp_table.add_row(f"Only in {os.path.basename(args.compare)}", str(summary["columns_only_in_b"]))
        cmp_table.add_row("[yellow]Type conflicts[/]", f"[yellow]{summary['type_conflicts']}[/]")
        cmp_table.add_row("[green]Compatible columns[/]", f"[green]{summary['compatible']}[/]")
        console.print(cmp_table)

        if diff["type_conflicts"]:
            conflict_table = Table(
                title="[bold yellow]Type Conflicts[/]",
                box=box.SIMPLE,
                header_style="bold yellow",
            )
            conflict_table.add_column("Column", style="bold")
            conflict_table.add_column(f"In {os.path.basename(args.file)}", style="cyan")
            conflict_table.add_column(f"In {os.path.basename(args.compare)}", style="magenta")
            name_a_key = os.path.basename(args.file)
            name_b_key = os.path.basename(args.compare)
            for col, info in diff["type_conflicts"].items():
                conflict_table.add_row(col, info.get(f"in_{name_a_key}", ""), info.get(f"in_{name_b_key}", ""))
            console.print(conflict_table)
        else:
            console.print(json.dumps(diff, indent=2))
        return

    # ── Single-file inference ──────────────────────────────────────────────────
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task(f"Analysing [cyan]{args.file}[/]…", total=None)
            with open(args.file, "rb") as fh:
                result = infer_schema_from_file(
                    fh, args.file, force_mock=force_mock, dialect=args.dialect
                )
    except FileNotFoundError:
        console.print(f"[red]Error: file not found: {args.file}[/]", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/]", file=sys.stderr)
        sys.exit(1)

    if result["enhanced_schema"].get("_mock"):
        console.print("[yellow]⚠ Running in mock mode — descriptions are heuristic, not AI-generated.[/]")

    _print_result(result, show_report=args.report, output_sql=args.output)

    if args.json_output:
        enhanced = result["enhanced_schema"]
        export = {k: v for k, v in enhanced.items() if k != "_raw_schema"}
        export["quality_report"] = result["quality_report"]
        with open(args.json_output, "w") as fh:
            json.dump(export, fh, indent=2)
        console.print(f"\n[green]✓ Schema JSON written to {args.json_output}[/]")


if __name__ == "__main__":
    main()
