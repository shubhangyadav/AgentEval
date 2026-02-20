"""Tests for ExperimentDiff — self-contained with inline fixtures."""

from collections import defaultdict

import pytest

from agenteval.core.experiment import ExperimentDiff, ExperimentRunner
from agenteval.core.models import (
    AgentRunResult,
    Complexity,
    ExperimentResult,
    LayerScore,
    TestCaseEvalResult,
    TierAggregate,
)


# ---------------------------------------------------------------------------
# Helpers to build ExperimentResult objects inline
# ---------------------------------------------------------------------------


def _make_eval_result(
    test_case_id: str,
    complexity: Complexity,
    l1: float,
    l2: float,
    l3: float,
    l4: float,
    composite: float,
) -> TestCaseEvalResult:
    """Build a minimal TestCaseEvalResult for diff testing."""
    return TestCaseEvalResult(
        test_case_id=test_case_id,
        query=f"Query for {test_case_id}",
        complexity=complexity,
        layers=[
            LayerScore(layer=1, name="L1", score=l1, success=l1 >= 0.7),
            LayerScore(layer=2, name="L2", score=l2, success=l2 >= 0.7),
            LayerScore(layer=3, name="L3", score=l3, success=l3 >= 0.7),
            LayerScore(layer=4, name="L4", score=l4, success=l4 >= 0.7),
        ],
        composite_score=composite,
        agent_run=AgentRunResult(
            test_case_id=test_case_id,
            input=f"Query for {test_case_id}",
        ),
    )


def _build_experiment(
    experiment_id: str,
    description: str,
    skills: list,
    test_scores: list,
) -> ExperimentResult:
    """Build a minimal ExperimentResult from score tuples.

    Each entry in ``test_scores`` is
    ``(id, complexity, l1, l2, l3, l4, composite)``.
    """
    test_results = [
        _make_eval_result(tc_id, comp, l1, l2, l3, l4, cs)
        for tc_id, comp, l1, l2, l3, l4, cs in test_scores
    ]

    n = len(test_results)
    overall = {
        "layer1_avg": round(sum(t.layers[0].score for t in test_results) / n, 4),
        "layer2_avg": round(sum(t.layers[1].score for t in test_results) / n, 4),
        "layer3_avg": round(sum(t.layers[2].score for t in test_results) / n, 4),
        "layer4_avg": round(sum(t.layers[3].score for t in test_results) / n, 4),
        "composite_avg": round(sum(t.composite_score for t in test_results) / n, 4),
        "pass_rate": round(
            sum(1 for t in test_results if all(l.success for l in t.layers)) / n, 4
        ),
    }

    # Group by complexity for tier aggregates
    tier_groups: dict = defaultdict(list)
    for t in test_results:
        tier_groups[t.complexity.value].append(t)

    tier_aggregates = []
    for tier_name, group in sorted(tier_groups.items()):
        gn = len(group)
        tier_aggregates.append(
            TierAggregate(
                tier=tier_name,
                count=gn,
                layer1_avg=round(sum(t.layers[0].score for t in group) / gn, 4),
                layer2_avg=round(sum(t.layers[1].score for t in group) / gn, 4),
                layer3_avg=round(sum(t.layers[2].score for t in group) / gn, 4),
                layer4_avg=round(sum(t.layers[3].score for t in group) / gn, 4),
                composite_avg=round(sum(t.composite_score for t in group) / gn, 4),
            )
        )

    return ExperimentResult(
        experiment_id=experiment_id,
        timestamp="2025-02-17T09:00:00Z",
        description=description,
        model="claude-sonnet-4-5-20250929",
        system_prompt_path="prompts/base.txt",
        skills_used=skills,
        dataset_path="datasets/test.yaml",
        test_results=test_results,
        tier_aggregates=tier_aggregates,
        overall=overall,
    )


# ---------------------------------------------------------------------------
# Test data — chosen so assertions hold reliably
# ---------------------------------------------------------------------------

# Baseline: lower scores, no skills
_BASELINE_SCORES = [
    ("single_001", Complexity.SINGLE_STEP, 0.95, 0.80, 0.70, 1.0, 0.80),
    ("single_002", Complexity.SINGLE_STEP, 0.90, 0.78, 0.68, 1.0, 0.77),
    ("multi_001", Complexity.MULTI_SEQUENTIAL, 0.85, 0.75, 0.65, 1.0, 0.73),
    ("cond_001", Complexity.MULTI_CONDITIONAL, 0.80, 0.72, 0.60, 0.65, 0.68),
]

# Full skills: better L2/L3 scores
_FULL_SKILLS_SCORES = [
    ("single_001", Complexity.SINGLE_STEP, 0.96, 0.90, 0.85, 1.0, 0.90),
    ("single_002", Complexity.SINGLE_STEP, 0.92, 0.88, 0.82, 1.0, 0.87),
    ("multi_001", Complexity.MULTI_SEQUENTIAL, 0.88, 0.86, 0.80, 1.0, 0.84),
    ("cond_001", Complexity.MULTI_CONDITIONAL, 0.84, 0.82, 0.78, 0.80, 0.80),
]

# Regression candidate: L2 regresses vs full_skills
_REGRESSION_SCORES = [
    ("single_001", Complexity.SINGLE_STEP, 0.96, 0.85, 0.84, 1.0, 0.88),
    ("single_002", Complexity.SINGLE_STEP, 0.92, 0.82, 0.81, 1.0, 0.85),
    ("multi_001", Complexity.MULTI_SEQUENTIAL, 0.87, 0.80, 0.79, 1.0, 0.82),
    ("cond_001", Complexity.MULTI_CONDITIONAL, 0.83, 0.76, 0.77, 0.78, 0.77),
]

_SKILLS_LIST = [
    "skills/product_search_skill.md",
    "skills/intent_classification_skill.md",
    "skills/parameter_validation_skill.md",
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def baseline_result():
    return _build_experiment("baseline", "No skills", [], _BASELINE_SCORES)


@pytest.fixture
def full_skills_result():
    return _build_experiment(
        "full_skills", "All skills enabled", _SKILLS_LIST, _FULL_SKILLS_SCORES
    )


@pytest.fixture
def regression_result():
    return _build_experiment(
        "regression_candidate",
        "Regression candidate for diff testing",
        _SKILLS_LIST,
        _REGRESSION_SCORES,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestExperimentDiff:
    def test_compare_baseline_vs_full_skills(self, baseline_result, full_skills_result):
        diff = ExperimentDiff(baseline_result, full_skills_result)
        comparison = diff.compare()

        assert comparison.baseline_id == "baseline"
        assert comparison.candidate_id == "full_skills"

        # Full skills should improve over baseline
        assert comparison.per_layer_delta["layer3"] > 0, "L3 should improve with skills"
        assert comparison.per_layer_delta["composite"] > 0, "Composite should improve"

    def test_regression_detection(self, full_skills_result, regression_result):
        diff = ExperimentDiff(full_skills_result, regression_result)
        comparison = diff.compare()

        # Regression candidate should show L2 regression vs full_skills
        l2_delta = comparison.per_layer_delta["layer2"]
        assert l2_delta < 0, "L2 should regress in regression candidate"

    def test_insights_generated(self, baseline_result, full_skills_result):
        diff = ExperimentDiff(baseline_result, full_skills_result)
        comparison = diff.compare()

        assert len(comparison.insights) > 0
        # Should mention skills added
        assert any("Skills added" in i for i in comparison.insights)

    def test_per_tier_deltas(self, baseline_result, full_skills_result):
        diff = ExperimentDiff(baseline_result, full_skills_result)
        comparison = diff.compare()

        assert len(comparison.per_tier_delta) > 0
        for tier, deltas in comparison.per_tier_delta.items():
            assert "layer1" in deltas
            assert "layer2" in deltas

    def test_load_and_save(self, baseline_result, tmp_path):
        """Test saving and reloading a result."""
        out_path = tmp_path / "test_result.json"
        ExperimentRunner.save_result(baseline_result, out_path)
        loaded = ExperimentRunner.load_result(out_path)
        assert loaded.experiment_id == baseline_result.experiment_id
        assert len(loaded.test_results) == len(baseline_result.test_results)

    def test_self_comparison(self, baseline_result):
        """Comparing an experiment to itself should show zero deltas."""
        diff = ExperimentDiff(baseline_result, baseline_result)
        comparison = diff.compare()

        for key, delta in comparison.per_layer_delta.items():
            assert abs(delta) < 0.001, f"{key} delta should be ~0"
        assert len(comparison.regressions) == 0
        assert len(comparison.improvements) == 0
