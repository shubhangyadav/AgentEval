"""Click-based CLI for AgentEval."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="agenteval")
def main() -> None:
    """AgentEval — 4-Layer Agent Tool-Calling Evaluation Framework."""
    pass


@main.command()
@click.argument("config_path", type=click.Path(exists=True, path_type=Path))
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Output JSON path (default: results/<experiment_id>.json)")
@click.option("--live", is_flag=True, default=False,
              help="Use real Anthropic API (requires ANTHROPIC_API_KEY)")
@click.option("--mock", "use_mock", is_flag=True, default=False,
              help="Force mock mode (no API key needed, uses mock_responses.yaml)")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.option("--no-phoenix", is_flag=True, help="Skip Phoenix tracing setup")
def run(config_path: Path, output: Path | None, live: bool, use_mock: bool,
        verbose: bool, no_phoenix: bool) -> None:
    """Run an evaluation experiment from a config file.

    By default, runs in mock mode (no API key needed).
    Use --live to call the real Anthropic API.
    """
    import logging

    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    # Resolve live vs mock (--mock takes precedence if both specified)
    is_live = live and not use_mock
    mode_label = "[bold red]LIVE[/bold red]" if is_live else "[bold blue]MOCK[/bold blue]"

    if is_live:
        from agenteval.core.agent import check_api_key
        if not check_api_key():
            console.print(
                "[red]Error:[/red] ANTHROPIC_API_KEY not set.\n"
                "  Set it:   export ANTHROPIC_API_KEY=sk-ant-...\n"
                "  Or use:   agenteval run <config> --mock"
            )
            raise SystemExit(1)

    if not no_phoenix and is_live:
        try:
            from agenteval.observability.setup import setup_phoenix_tracing
            setup_phoenix_tracing()
            console.print("[dim]Phoenix tracing enabled -> http://127.0.0.1:6006[/dim]")
        except ImportError:
            console.print("[dim]Phoenix not installed, skipping tracing[/dim]")

    from agenteval.core.experiment import ExperimentRunner

    console.print(f"\n[bold]Running experiment:[/bold] {config_path} ({mode_label})")

    runner = ExperimentRunner(config_path, live=is_live)

    # Cost estimation for live mode
    if is_live:
        from agenteval.core.dataset import YAMLGoldenDataset
        dataset_path = config_path.parent / runner._config.dataset
        if dataset_path.exists():
            ds = YAMLGoldenDataset(dataset_path)
            num_cases = len(ds.specs)
            # Estimate: ~2K input + 0.5K output tokens per case, ~3 turns avg
            est_input_tokens = num_cases * 2000 * 3
            est_output_tokens = num_cases * 500 * 3
            # Sonnet pricing: $3/MTok input, $15/MTok output
            est_cost = (est_input_tokens * 3 + est_output_tokens * 15) / 1_000_000
            console.print(
                f"\n[yellow]Estimated cost:[/yellow] ~${est_cost:.2f} "
                f"({num_cases} cases x ~3 turns, sonnet pricing)"
            )
            if not click.confirm("Continue?"):
                raise SystemExit(0)

    with console.status("[bold green]Running experiment...") as status:
        def progress(current: int, total: int, tc_id: str) -> None:
            status.update(f"[bold green]Test case {current}/{total}: {tc_id}")

        result = runner.run(progress_callback=progress)

    # Save result
    if output is None:
        prefix = "live_" if is_live else ""
        output = Path("results") / f"{prefix}{result.experiment_id}.json"

    ExperimentRunner.save_result(result, output)
    console.print(f"\n[green]Results saved to:[/green] {output}")

    # Print summary table
    _print_summary(result)

    if is_live:
        console.print(
            "\n[dim]View traces in Phoenix: http://127.0.0.1:6006[/dim]"
        )


@main.command()
@click.argument("baseline_path", type=click.Path(exists=True, path_type=Path))
@click.argument("candidate_path", type=click.Path(exists=True, path_type=Path))
def diff(baseline_path: Path, candidate_path: Path) -> None:
    """Compare two experiment results and show regressions/improvements."""
    from agenteval.core.experiment import ExperimentDiff, ExperimentRunner

    baseline = ExperimentRunner.load_result(baseline_path)
    candidate = ExperimentRunner.load_result(candidate_path)

    differ = ExperimentDiff(baseline, candidate)
    comparison = differ.compare()

    # Delta table
    table = Table(title="Experiment Comparison")
    table.add_column("Metric", style="bold")
    table.add_column(f"Baseline ({baseline.experiment_id})", justify="right")
    table.add_column(f"Candidate ({candidate.experiment_id})", justify="right")
    table.add_column("Delta", justify="right")

    for layer_key in ["layer1", "layer2", "layer3", "layer4", "composite"]:
        b_val = baseline.overall.get(f"{layer_key}_avg", baseline.overall.get(layer_key, 0))
        c_val = candidate.overall.get(f"{layer_key}_avg", candidate.overall.get(layer_key, 0))
        delta = comparison.per_layer_delta.get(layer_key, 0)

        delta_pct = f"{delta * 100:+.1f}%"
        if delta > 0.02:
            delta_str = f"[green]{delta_pct}[/green]"
        elif delta < -0.02:
            delta_str = f"[red]{delta_pct}[/red]"
        else:
            delta_str = delta_pct

        label = layer_key.upper() if layer_key != "composite" else "COMPOSITE"
        table.add_row(
            label,
            f"{b_val * 100:.1f}%",
            f"{c_val * 100:.1f}%",
            delta_str,
        )

    console.print(table)

    # Regressions
    if comparison.regressions:
        console.print(f"\n[red bold]Regressions ({len(comparison.regressions)}):[/red bold]")
        for reg in comparison.regressions:
            console.print(
                f"  [red]- {reg['test_case_id']}: "
                f"{reg['delta'] * 100:+.1f}%[/red]"
            )

    if comparison.improvements:
        console.print(f"\n[green bold]Improvements ({len(comparison.improvements)}):[/green bold]")
        for imp in comparison.improvements:
            console.print(
                f"  [green]+ {imp['test_case_id']}: "
                f"{imp['delta'] * 100:+.1f}%[/green]"
            )

    # Insights
    if comparison.insights:
        console.print("\n[bold]Insights:[/bold]")
        for insight in comparison.insights:
            if "REGRESSION" in insight:
                console.print(f"  [red]! {insight}[/red]")
            else:
                console.print(f"  > {insight}")


@main.command()
@click.argument("results_dir", type=click.Path(exists=True, path_type=Path))
def trends(results_dir: Path) -> None:
    """Show accuracy trends across multiple experiments."""
    from agenteval.core.experiment import ExperimentRunner

    result_files = sorted(results_dir.glob("*.json"))
    if not result_files:
        console.print("[yellow]No result files found[/yellow]")
        return

    table = Table(title="Experiment Trends")
    table.add_column("Experiment", style="bold")
    table.add_column("L1", justify="right")
    table.add_column("L2", justify="right")
    table.add_column("L3", justify="right")
    table.add_column("L4", justify="right")
    table.add_column("Composite", justify="right")
    table.add_column("Pass Rate", justify="right")

    for path in result_files:
        result = ExperimentRunner.load_result(path)
        o = result.overall
        table.add_row(
            result.experiment_id,
            f"{o['layer1_avg'] * 100:.1f}%",
            f"{o['layer2_avg'] * 100:.1f}%",
            f"{o['layer3_avg'] * 100:.1f}%",
            f"{o['layer4_avg'] * 100:.1f}%",
            f"{o['composite_avg'] * 100:.1f}%",
            f"{o['pass_rate'] * 100:.1f}%",
        )

    console.print(table)


@main.command()
@click.argument("dataset_path", type=click.Path(exists=True, path_type=Path))
def validate(dataset_path: Path) -> None:
    """Validate a YAML test case dataset for correctness."""
    from agenteval.core.dataset import YAMLGoldenDataset

    dataset = YAMLGoldenDataset(dataset_path)
    issues = dataset.validate()

    if not issues:
        console.print(f"[green]Dataset valid:[/green] {len(dataset.specs)} test cases")
        # Show complexity breakdown
        from collections import Counter
        counts = Counter(s.complexity.value for s in dataset.specs if s.complexity)
        for tier, count in sorted(counts.items()):
            console.print(f"  {tier}: {count}")
    else:
        console.print(f"[red]Found {len(issues)} issue(s):[/red]")
        for issue in issues:
            console.print(f"  [red]- {issue}[/red]")


@main.command()
@click.option("--results", "-r", type=click.Path(exists=True, path_type=Path),
              default="results", help="Results directory")
@click.option("--port", "-p", type=int, default=8501, help="Streamlit port")
def dashboard(results: Path, port: int) -> None:
    """Launch the Streamlit dashboard."""
    import subprocess
    import sys

    dashboard_path = Path(__file__).parent.parent.parent / "dashboard" / "app.py"
    if not dashboard_path.exists():
        console.print("[red]Dashboard not found at expected path[/red]")
        return

    console.print(f"[green]Launching dashboard on port {port}...[/green]")
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_path),
            "--server.port", str(port),
            "--", str(results),
        ],
        check=False,
    )


@main.command()
def quickstart() -> None:
    """Run a full demo: validate, run baseline & skills experiments, compare.

    No API key needed - uses mock mode for instant results.
    """
    from agenteval.core.dataset import YAMLGoldenDataset
    from agenteval.core.experiment import ExperimentDiff, ExperimentRunner

    # Find example data
    pkg_root = Path(__file__).parent.parent.parent
    examples_dir = pkg_root / "examples" / "ecommerce"
    if not examples_dir.exists():
        console.print("[red]Examples directory not found. Run from the project root.[/red]")
        raise SystemExit(1)

    console.print("[bold]AgentEval Quickstart Demo[/bold]\n")
    console.print("This runs everything in [blue]mock mode[/blue] — no API key needed.\n")

    # Step 1: Validate dataset
    console.print("[bold]Step 1/4:[/bold] Validating dataset...")
    dataset_path = examples_dir / "datasets" / "ecommerce_40_cases.yaml"
    dataset = YAMLGoldenDataset(dataset_path)
    issues = dataset.validate()
    if issues:
        console.print(f"[red]Dataset has {len(issues)} issues[/red]")
        raise SystemExit(1)
    console.print(f"  [green]Valid:[/green] {len(dataset.specs)} test cases\n")

    # Step 2: Run baseline
    console.print("[bold]Step 2/4:[/bold] Running baseline experiment (no skills)...")
    baseline_config = examples_dir / "experiments" / "baseline.yaml"
    baseline_runner = ExperimentRunner(baseline_config, live=False)
    baseline_result = baseline_runner.run()
    console.print(f"  [green]Done:[/green] composite={baseline_result.overall['composite_avg'] * 100:.1f}%\n")

    # Step 3: Run with skills
    console.print("[bold]Step 3/4:[/bold] Running full skills experiment...")
    skills_config = examples_dir / "experiments" / "full_skills.yaml"
    skills_runner = ExperimentRunner(skills_config, live=False)
    skills_result = skills_runner.run()
    console.print(f"  [green]Done:[/green] composite={skills_result.overall['composite_avg'] * 100:.1f}%\n")

    # Step 4: Diff
    console.print("[bold]Step 4/4:[/bold] Comparing experiments...\n")
    differ = ExperimentDiff(baseline_result, skills_result)
    comparison = differ.compare()

    # Print comparison table
    table = Table(title="Baseline vs Full Skills")
    table.add_column("Layer", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Full Skills", justify="right")
    table.add_column("Delta", justify="right")

    for layer_key in ["layer1", "layer2", "layer3", "layer4", "composite"]:
        b_val = baseline_result.overall.get(f"{layer_key}_avg", 0)
        c_val = skills_result.overall.get(f"{layer_key}_avg", 0)
        delta = comparison.per_layer_delta.get(layer_key, 0)
        delta_pct = f"{delta * 100:+.1f}%"
        if delta > 0.02:
            delta_str = f"[green]{delta_pct}[/green]"
        elif delta < -0.02:
            delta_str = f"[red]{delta_pct}[/red]"
        else:
            delta_str = delta_pct

        label = layer_key.upper() if layer_key != "composite" else "COMPOSITE"
        table.add_row(label, f"{b_val * 100:.1f}%", f"{c_val * 100:.1f}%", delta_str)

    console.print(table)

    if comparison.insights:
        console.print("\n[bold]Insights:[/bold]")
        for insight in comparison.insights:
            console.print(f"  > {insight}")

    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    ExperimentRunner.save_result(baseline_result, results_dir / "quickstart_baseline.json")
    ExperimentRunner.save_result(skills_result, results_dir / "quickstart_full_skills.json")

    console.print(f"\n[green]Results saved to:[/green] {results_dir}/")

    # Next steps
    console.print("\n[bold]What's next?[/bold]")
    console.print("  1. View the dashboard:")
    console.print("     [cyan]agenteval dashboard --results results/[/cyan]")
    console.print("  2. Run with a real API key:")
    console.print("     [cyan]export ANTHROPIC_API_KEY=sk-ant-...[/cyan]")
    console.print("     [cyan]agenteval run examples/ecommerce/experiments/baseline.yaml --live[/cyan]")
    console.print("  3. Compare live results:")
    console.print("     [cyan]agenteval diff results/live_baseline.json results/live_full_skills.json[/cyan]")
    console.print("  4. View traces in Phoenix:")
    console.print("     [cyan]agenteval phoenix[/cyan]  (then re-run with --live)")


@main.command()
@click.option("--port", "-p", type=int, default=6006, help="Phoenix port")
def phoenix(port: int) -> None:
    """Launch a local Phoenix instance for trace visualization."""
    try:
        from agenteval.observability.setup import launch_phoenix
    except ImportError:
        console.print(
            "[red]Phoenix not installed.[/red]\n"
            "  Install: [cyan]pip install -e '.[observability]'[/cyan]"
        )
        raise SystemExit(1)

    console.print(f"[green]Launching Phoenix on port {port}...[/green]")
    console.print(f"  View traces at: [cyan]http://127.0.0.1:{port}[/cyan]")
    console.print("  Press Ctrl+C to stop.\n")
    launch_phoenix(port=port)


def _print_summary(result: "ExperimentResult") -> None:
    """Print a summary table of experiment results."""
    table = Table(title=f"Results: {result.experiment_id}")
    table.add_column("Tier", style="bold")
    table.add_column("Count", justify="right")
    table.add_column("L1", justify="right")
    table.add_column("L2", justify="right")
    table.add_column("L3", justify="right")
    table.add_column("L4", justify="right")
    table.add_column("Composite", justify="right")

    for agg in result.tier_aggregates:
        l4 = f"{agg.layer4_avg * 100:.1f}%" if agg.layer4_avg is not None else "N/A"
        table.add_row(
            agg.tier,
            str(agg.count),
            f"{agg.layer1_avg * 100:.1f}%",
            f"{agg.layer2_avg * 100:.1f}%",
            f"{agg.layer3_avg * 100:.1f}%",
            l4,
            f"{agg.composite_avg * 100:.1f}%",
        )

    # Overall row
    o = result.overall
    table.add_row(
        "[bold]OVERALL[/bold]",
        str(len(result.test_results)),
        f"{o['layer1_avg'] * 100:.1f}%",
        f"{o['layer2_avg'] * 100:.1f}%",
        f"{o['layer3_avg'] * 100:.1f}%",
        f"{o['layer4_avg'] * 100:.1f}%",
        f"[bold]{o['composite_avg'] * 100:.1f}%[/bold]",
    )

    console.print(table)
    console.print(f"\nPass rate: {o['pass_rate'] * 100:.1f}%")


if __name__ == "__main__":
    main()
