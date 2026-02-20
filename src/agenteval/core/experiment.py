"""ExperimentRunner and ExperimentDiff — run experiments and compare results."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

import yaml

from agenteval.core.agent import (
    AgentRunner,
    MockAgentRunner,
    build_mock_executor_from_yaml,
    load_tools_from_json,
)
from agenteval.core.dataset import YAMLGoldenDataset
from agenteval.core.evaluator import FourLayerEvaluator
from agenteval.core.models import (
    Complexity,
    ExperimentComparison,
    ExperimentConfig,
    ExperimentResult,
    TestCaseEvalResult,
    TierAggregate,
)
from agenteval.core.skills import SkillsLoader

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Orchestrates a full evaluation experiment.

    Args:
        config_path: Path to experiment YAML config.
        base_dir: Base directory for resolving relative paths (default: config's parent).
        live: If True, calls real Anthropic API (requires ANTHROPIC_API_KEY).
              If False (default), uses mock tool execution from mock_responses.yaml.
    """

    def __init__(
        self,
        config_path: str | Path,
        base_dir: Optional[Path] = None,
        live: bool = False,
    ) -> None:
        self._config_path = Path(config_path)
        self._base_dir = base_dir or self._config_path.parent
        self._config = self._load_config()
        self._live = live

    def _load_config(self) -> ExperimentConfig:
        raw = yaml.safe_load(self._config_path.read_text(encoding="utf-8"))
        return ExperimentConfig(**raw)

    def _resolve_path(self, relative: str) -> Path:
        """Resolve a path relative to the base directory.

        Tries base_dir first, then base_dir's parent (for configs in
        subdirectories like experiments/).
        """
        p = Path(relative)
        if p.is_absolute():
            return p
        candidate = self._base_dir / p
        if candidate.exists():
            return candidate
        # Try parent directory (e.g., config in experiments/ but paths relative to project)
        parent_candidate = self._base_dir.parent / p
        if parent_candidate.exists():
            return parent_candidate
        return candidate  # Return original for better error messages

    def run(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> ExperimentResult:
        """Execute the full experiment.

        Args:
            progress_callback: Optional callback(current, total, test_case_id).
        """
        # Build system prompt
        base_prompt_path = self._resolve_path(self._config.system_prompt)
        base_prompt = base_prompt_path.read_text(encoding="utf-8").strip()

        skill_paths = [
            str(self._resolve_path(s)) for s in self._config.skills
        ]

        # Inject skill content into the system prompt
        system_prompt = SkillsLoader.build_system_prompt(
            base_prompt, skill_paths
        )

        # Load tools
        tools_path = self._resolve_path(
            self._config.dataset.replace("datasets/", "").replace(
                ".yaml", ""
            )
        )
        # Try to find tools.json near the config
        tools_json = self._base_dir / "tools.json"
        if not tools_json.exists():
            tools_json = self._base_dir.parent / "tools.json"
        tools = load_tools_from_json(tools_json) if tools_json.exists() else []

        # Load dataset
        dataset_path = self._resolve_path(self._config.dataset)
        dataset = YAMLGoldenDataset(dataset_path)

        # Build mock executor
        mock_executor = None
        mock_path = self._base_dir / "mock_responses.yaml"
        if not mock_path.exists():
            mock_path = self._base_dir.parent / "mock_responses.yaml"
        if mock_path.exists():
            mock_executor = build_mock_executor_from_yaml(mock_path)

        # Create agent (real or mock) and evaluator
        if self._live:
            logger.info("Live mode: calling real Anthropic API")
            agent: AgentRunner | MockAgentRunner = AgentRunner(
                model=self._config.model,
                mock_executor=mock_executor,
            )
        else:
            logger.info("Mock mode: simulating agent runs from expected workflows")
            agent = MockAgentRunner(
                model=self._config.model,
                mock_executor=mock_executor,
            )

        evaluator = FourLayerEvaluator()

        # Get tracer for parent spans (None if Phoenix not configured)
        tracer = None
        try:
            from agenteval.observability.setup import get_tracer
            tracer = get_tracer()
        except ImportError:
            pass

        # Run all test cases
        test_results: List[TestCaseEvalResult] = []
        total = len(dataset.specs)

        for i, spec in enumerate(dataset.specs):
            if progress_callback:
                progress_callback(i + 1, total, spec.id)

            logger.info("Running test case %d/%d: %s", i + 1, total, spec.id)

            # Derive expectations
            expectations = dataset.derive_all(spec)

            # Wrap in a parent span so Phoenix groups all API calls per test case
            if tracer is not None:
                with tracer.start_as_current_span(
                    f"test_case: {spec.id}",
                    attributes={
                        "agenteval.test_case_id": spec.id,
                        "agenteval.query": spec.query,
                        "agenteval.complexity": expectations.get(
                            "complexity", ""
                        ).value if hasattr(expectations.get("complexity", ""), "value") else str(expectations.get("complexity", "")),
                        "agenteval.expected_steps": len(
                            spec.expected_workflow.steps
                        ),
                        "agenteval.experiment_id": self._config.id or "",
                    },
                ) as parent_span:
                    run_result, eval_result = self._run_single(
                        agent, evaluator, system_prompt, spec, tools,
                        expectations,
                    )
            else:
                run_result, eval_result = self._run_single(
                    agent, evaluator, system_prompt, spec, tools,
                    expectations,
                )

            test_results.append(eval_result)

        # Compute aggregates
        tier_aggs = self._compute_tier_aggregates(test_results)
        overall = self._compute_overall(test_results)

        return ExperimentResult(
            experiment_id=self._config.id or str(uuid4())[:8],
            timestamp=datetime.now(timezone.utc).isoformat(),
            description=self._config.description,
            model=self._config.model,
            system_prompt_path=self._config.system_prompt,
            skills_used=self._config.skills,
            dataset_path=self._config.dataset,
            test_results=test_results,
            tier_aggregates=tier_aggs,
            overall=overall,
        )

    def _run_single(
        self,
        agent: "AgentRunner | MockAgentRunner",
        evaluator: FourLayerEvaluator,
        system_prompt: str,
        spec: Any,
        tools: list,
        expectations: dict,
    ) -> tuple:
        """Run a single test case through the agent and evaluator.

        Returns (AgentRunResult, TestCaseEvalResult).
        """
        if isinstance(agent, MockAgentRunner):
            run_result = agent.run(
                system_prompt, spec.query, tools,
                expected_steps=spec.expected_workflow.steps,
            )
        else:
            run_result = agent.run(
                system_prompt, spec.query, tools,
            )
        run_result.test_case_id = spec.id

        eval_result = evaluator.evaluate(spec, run_result, expectations)
        return run_result, eval_result

    @staticmethod
    def _compute_tier_aggregates(
        results: List[TestCaseEvalResult],
    ) -> List[TierAggregate]:
        """Compute average scores grouped by complexity tier."""
        tiers: Dict[str, List[TestCaseEvalResult]] = defaultdict(list)
        for r in results:
            tiers[r.complexity.value].append(r)

        aggregates: List[TierAggregate] = []
        for tier_name, tier_results in sorted(tiers.items()):
            n = len(tier_results)

            def avg_layer(layer_num: int) -> float:
                scores = [
                    ls.score
                    for r in tier_results
                    for ls in r.layers
                    if ls.layer == layer_num
                ]
                return round(sum(scores) / len(scores), 4) if scores else 0.0

            # Layer 4 is N/A for non-conditional tiers
            has_conditional = tier_name in (
                Complexity.MULTI_CONDITIONAL.value,
                Complexity.COMPLEX_WORKFLOW.value,
            )

            composites = [r.composite_score for r in tier_results]

            aggregates.append(
                TierAggregate(
                    tier=tier_name,
                    count=n,
                    layer1_avg=avg_layer(1),
                    layer2_avg=avg_layer(2),
                    layer3_avg=avg_layer(3),
                    layer4_avg=avg_layer(4) if has_conditional else None,
                    composite_avg=round(sum(composites) / n, 4) if n > 0 else 0.0,
                )
            )
        return aggregates

    @staticmethod
    def _compute_overall(results: List[TestCaseEvalResult]) -> Dict[str, float]:
        """Compute overall averages across all test cases."""
        if not results:
            return {
                "layer1_avg": 0.0,
                "layer2_avg": 0.0,
                "layer3_avg": 0.0,
                "layer4_avg": 0.0,
                "composite_avg": 0.0,
                "pass_rate": 0.0,
            }

        n = len(results)

        def avg_layer(layer_num: int) -> float:
            scores = [
                ls.score for r in results for ls in r.layers if ls.layer == layer_num
            ]
            return round(sum(scores) / len(scores), 4) if scores else 0.0

        composites = [r.composite_score for r in results]
        pass_count = sum(
            1 for r in results if all(ls.success for ls in r.layers)
        )

        return {
            "layer1_avg": avg_layer(1),
            "layer2_avg": avg_layer(2),
            "layer3_avg": avg_layer(3),
            "layer4_avg": avg_layer(4),
            "composite_avg": round(sum(composites) / n, 4),
            "pass_rate": round(pass_count / n, 4),
        }

    @staticmethod
    def save_result(result: ExperimentResult, output_path: str | Path) -> Path:
        """Save experiment result as JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info("Saved result to %s", path)
        return path

    @staticmethod
    def load_result(path: str | Path) -> ExperimentResult:
        """Load an ExperimentResult from JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return ExperimentResult(**raw)


class ExperimentDiff:
    """Compares two ExperimentResult objects to find regressions and improvements."""

    REGRESSION_THRESHOLD = 0.02  # 2% drop

    def __init__(
        self,
        baseline: ExperimentResult,
        candidate: ExperimentResult,
    ) -> None:
        self.baseline = baseline
        self.candidate = candidate

    def compare(self) -> ExperimentComparison:
        """Compute the diff between baseline and candidate."""
        # Per-layer deltas
        per_layer_delta = {
            "layer1": round(
                self.candidate.overall["layer1_avg"]
                - self.baseline.overall["layer1_avg"],
                4,
            ),
            "layer2": round(
                self.candidate.overall["layer2_avg"]
                - self.baseline.overall["layer2_avg"],
                4,
            ),
            "layer3": round(
                self.candidate.overall["layer3_avg"]
                - self.baseline.overall["layer3_avg"],
                4,
            ),
            "layer4": round(
                self.candidate.overall["layer4_avg"]
                - self.baseline.overall["layer4_avg"],
                4,
            ),
            "composite": round(
                self.candidate.overall["composite_avg"]
                - self.baseline.overall["composite_avg"],
                4,
            ),
        }

        # Per-tier deltas
        baseline_tiers = {t.tier: t for t in self.baseline.tier_aggregates}
        candidate_tiers = {t.tier: t for t in self.candidate.tier_aggregates}
        per_tier_delta: Dict[str, Dict[str, float]] = {}
        for tier in set(baseline_tiers.keys()) | set(candidate_tiers.keys()):
            bt = baseline_tiers.get(tier)
            ct = candidate_tiers.get(tier)
            if bt and ct:
                per_tier_delta[tier] = {
                    "layer1": round(ct.layer1_avg - bt.layer1_avg, 4),
                    "layer2": round(ct.layer2_avg - bt.layer2_avg, 4),
                    "layer3": round(ct.layer3_avg - bt.layer3_avg, 4),
                    "composite": round(ct.composite_avg - bt.composite_avg, 4),
                }

        # Per-test-case regressions and improvements
        baseline_by_id = {r.test_case_id: r for r in self.baseline.test_results}
        candidate_by_id = {r.test_case_id: r for r in self.candidate.test_results}

        regressions: List[Dict[str, Any]] = []
        improvements: List[Dict[str, Any]] = []

        for tc_id in baseline_by_id:
            if tc_id not in candidate_by_id:
                continue
            b = baseline_by_id[tc_id]
            c = candidate_by_id[tc_id]
            delta = c.composite_score - b.composite_score

            if delta < -self.REGRESSION_THRESHOLD:
                per_layer = {}
                for bl, cl in zip(b.layers, c.layers):
                    per_layer[f"layer{bl.layer}"] = round(cl.score - bl.score, 4)
                regressions.append(
                    {
                        "test_case_id": tc_id,
                        "baseline_score": b.composite_score,
                        "candidate_score": c.composite_score,
                        "delta": round(delta, 4),
                        "per_layer": per_layer,
                    }
                )
            elif delta > self.REGRESSION_THRESHOLD:
                per_layer = {}
                for bl, cl in zip(b.layers, c.layers):
                    per_layer[f"layer{bl.layer}"] = round(cl.score - bl.score, 4)
                improvements.append(
                    {
                        "test_case_id": tc_id,
                        "baseline_score": b.composite_score,
                        "candidate_score": c.composite_score,
                        "delta": round(delta, 4),
                        "per_layer": per_layer,
                    }
                )

        insights = self._generate_insights(
            per_layer_delta, regressions, improvements
        )

        return ExperimentComparison(
            baseline_id=self.baseline.experiment_id,
            candidate_id=self.candidate.experiment_id,
            per_layer_delta=per_layer_delta,
            per_tier_delta=per_tier_delta,
            regressions=regressions,
            improvements=improvements,
            insights=insights,
        )

    def _generate_insights(
        self,
        per_layer_delta: Dict[str, float],
        regressions: List[Dict[str, Any]],
        improvements: List[Dict[str, Any]],
    ) -> List[str]:
        """Auto-generate human-readable insight strings."""
        insights: List[str] = []

        # Layer-level insights
        for layer_key, delta in per_layer_delta.items():
            if layer_key == "composite":
                continue
            pct = round(delta * 100, 1)
            if pct > 3:
                insights.append(f"{layer_key.upper()} improved by {pct}%")
            elif pct < -2:
                insights.append(
                    f"REGRESSION: {layer_key.upper()} dropped by {abs(pct)}%"
                )

        # Skills change insight
        baseline_skills = set(self.baseline.skills_used)
        candidate_skills = set(self.candidate.skills_used)
        added = candidate_skills - baseline_skills
        removed = baseline_skills - candidate_skills
        if added:
            insights.append(f"Skills added: {', '.join(added)}")
        if removed:
            insights.append(f"Skills removed: {', '.join(removed)}")

        # Regression count
        if regressions:
            insights.append(
                f"{len(regressions)} test case(s) regressed"
            )
            # Show worst regression
            worst = min(regressions, key=lambda r: r["delta"])
            insights.append(
                f"Worst regression: {worst['test_case_id']} "
                f"(delta={round(worst['delta'] * 100, 1)}%)"
            )

        if improvements:
            insights.append(f"{len(improvements)} test case(s) improved")

        # Cross-layer insight
        l2_delta = per_layer_delta.get("layer2", 0)
        l3_delta = per_layer_delta.get("layer3", 0)
        if l2_delta < -0.02 and l3_delta > 0.02:
            insights.append(
                "Tool selection worsened but parameter accuracy improved — "
                "model may be using different tools with better arguments"
            )
        if l2_delta < -0.02:
            insights.append(
                "Recommend reviewing tool selection patterns: "
                "check confusion matrix for search_products vs get_product_details swaps"
            )

        return insights
