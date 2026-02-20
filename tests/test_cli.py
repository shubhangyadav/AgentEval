"""CLI smoke tests — fully self-contained with inline fixtures."""

from collections import defaultdict
from pathlib import Path

import pytest
from click.testing import CliRunner

from agenteval.cli import main
from agenteval.core.experiment import ExperimentRunner
from agenteval.core.models import (
    AgentRunResult,
    Complexity,
    ExperimentResult,
    LayerScore,
    TestCaseEvalResult,
    TierAggregate,
)


# ---------------------------------------------------------------------------
# Helpers — build minimal ExperimentResult objects for CLI tests
# ---------------------------------------------------------------------------


def _make_eval(tc_id, comp, l1, l2, l3, l4, cs):
    return TestCaseEvalResult(
        test_case_id=tc_id,
        query=f"Query for {tc_id}",
        complexity=comp,
        layers=[
            LayerScore(layer=1, name="L1", score=l1, success=l1 >= 0.7),
            LayerScore(layer=2, name="L2", score=l2, success=l2 >= 0.7),
            LayerScore(layer=3, name="L3", score=l3, success=l3 >= 0.7),
            LayerScore(layer=4, name="L4", score=l4, success=l4 >= 0.7),
        ],
        composite_score=cs,
        agent_run=AgentRunResult(test_case_id=tc_id, input=f"Query for {tc_id}"),
    )


def _build_result(exp_id, scores):
    results = [_make_eval(*s) for s in scores]
    n = len(results)
    tier_groups = defaultdict(list)
    for r in results:
        tier_groups[r.complexity.value].append(r)
    tier_aggs = []
    for tier, group in sorted(tier_groups.items()):
        gn = len(group)
        tier_aggs.append(
            TierAggregate(
                tier=tier,
                count=gn,
                layer1_avg=round(sum(r.layers[0].score for r in group) / gn, 4),
                layer2_avg=round(sum(r.layers[1].score for r in group) / gn, 4),
                layer3_avg=round(sum(r.layers[2].score for r in group) / gn, 4),
                layer4_avg=round(sum(r.layers[3].score for r in group) / gn, 4),
                composite_avg=round(sum(r.composite_score for r in group) / gn, 4),
            )
        )
    return ExperimentResult(
        experiment_id=exp_id,
        timestamp="2025-02-17T09:00:00Z",
        description=f"Test {exp_id}",
        model="claude-sonnet-4-5-20250929",
        system_prompt_path="prompts/base.txt",
        skills_used=[],
        dataset_path="datasets/test.yaml",
        test_results=results,
        tier_aggregates=tier_aggs,
        overall={
            "layer1_avg": round(sum(r.layers[0].score for r in results) / n, 4),
            "layer2_avg": round(sum(r.layers[1].score for r in results) / n, 4),
            "layer3_avg": round(sum(r.layers[2].score for r in results) / n, 4),
            "layer4_avg": round(sum(r.layers[3].score for r in results) / n, 4),
            "composite_avg": round(sum(r.composite_score for r in results) / n, 4),
            "pass_rate": round(
                sum(1 for r in results if all(l.success for l in r.layers)) / n, 4
            ),
        },
    )


_SCORES_A = [
    ("tc1", Complexity.SINGLE_STEP, 0.9, 0.8, 0.7, 1.0, 0.8),
    ("tc2", Complexity.MULTI_SEQUENTIAL, 0.85, 0.75, 0.65, 1.0, 0.73),
]
_SCORES_B = [
    ("tc1", Complexity.SINGLE_STEP, 0.95, 0.90, 0.85, 1.0, 0.90),
    ("tc2", Complexity.MULTI_SEQUENTIAL, 0.88, 0.86, 0.80, 1.0, 0.84),
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def result_files(tmp_path):
    """Write two result JSON files into a temp directory for CLI tests."""
    baseline = _build_result("baseline", _SCORES_A)
    candidate = _build_result("candidate", _SCORES_B)
    bp = tmp_path / "baseline.json"
    cp = tmp_path / "candidate.json"
    ExperimentRunner.save_result(baseline, bp)
    ExperimentRunner.save_result(candidate, cp)
    return bp, cp, tmp_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCLI:
    def test_version(self, runner):
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_validate_command(self, runner):
        dataset_path = (
            Path(__file__).parent.parent
            / "examples"
            / "ecommerce"
            / "datasets"
            / "ecommerce_40_cases.yaml"
        )
        if not dataset_path.exists():
            pytest.skip("Dataset not found")
        result = runner.invoke(main, ["validate", str(dataset_path)])
        assert result.exit_code == 0
        assert "40 test cases" in result.output

    def test_diff_command(self, runner, result_files):
        bp, cp, _ = result_files
        result = runner.invoke(main, ["diff", str(bp), str(cp)])
        assert result.exit_code == 0
        assert "LAYER1" in result.output or "Experiment Comparison" in result.output

    def test_trends_command(self, runner, result_files):
        _, _, results_dir = result_files
        result = runner.invoke(main, ["trends", str(results_dir)])
        assert result.exit_code == 0
        assert "baseline" in result.output

    def test_validate_invalid_path(self, runner):
        result = runner.invoke(main, ["validate", "/nonexistent/path.yaml"])
        assert result.exit_code != 0
