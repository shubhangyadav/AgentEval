"""FourLayerEvaluator — orchestrates all 4 metrics on a single test case."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from deepeval.test_case import LLMTestCase, ToolCall

from agenteval.core.models import (
    AgentRunResult,
    Complexity,
    LayerScore,
    TestCaseEvalResult,
    TestCaseSpec,
)
from agenteval.metrics.layer1 import WorkflowPlanningMetric
from agenteval.metrics.layer2 import ToolSelectionMetric
from agenteval.metrics.layer3 import ParameterExtractionMetric
from agenteval.metrics.layer4 import ConditionalLogicMetric


class FourLayerEvaluator:
    """Runs all 4 evaluation layers on a single agent run result.

    Layer weights for composite score (configurable):
        Layer 1 (Workflow Planning):     0.20
        Layer 2 (Tool Selection):        0.30
        Layer 3 (Parameter Extraction):  0.35
        Layer 4 (Conditional Logic):     0.15
    """

    DEFAULT_WEIGHTS = {1: 0.20, 2: 0.30, 3: 0.35, 4: 0.15}

    def __init__(
        self,
        weights: Optional[Dict[int, float]] = None,
        thresholds: Optional[Dict[int, float]] = None,
    ) -> None:
        self.weights = weights or self.DEFAULT_WEIGHTS
        _t = thresholds or {}
        self.metrics = {
            1: WorkflowPlanningMetric(threshold=_t.get(1, 0.7)),
            2: ToolSelectionMetric(threshold=_t.get(2, 0.7)),
            3: ParameterExtractionMetric(threshold=_t.get(3, 0.7)),
            4: ConditionalLogicMetric(threshold=_t.get(4, 0.7)),
        }

    def build_test_case(
        self,
        spec: TestCaseSpec,
        run_result: AgentRunResult,
        layer_expectations: Dict[str, Any],
    ) -> LLMTestCase:
        """Convert an AgentRunResult into a DeepEval LLMTestCase.

        Maps:
            input = spec.query
            actual_output = run_result.actual_output
            tools_called = ToolCall objects from run_result.steps
            expected_tools = layer_expectations["layer2"]
            additional_metadata = {layer1, layer3, layer4, complexity, test_case_id}
        """
        tools_called = [
            ToolCall(
                name=step.tool_name,
                input_parameters=step.input_parameters,
                output=step.output,
            )
            for step in run_result.steps
        ]

        return LLMTestCase(
            input=spec.query,
            actual_output=run_result.actual_output or "(no output)",
            tools_called=tools_called,
            expected_tools=layer_expectations.get("layer2", []),
            additional_metadata={
                "layer1": layer_expectations.get("layer1", {}),
                "layer3": layer_expectations.get("layer3", []),
                "layer4": layer_expectations.get("layer4"),
                "complexity": layer_expectations.get("complexity", ""),
                "test_case_id": spec.id,
            },
        )

    def evaluate(
        self,
        spec: TestCaseSpec,
        run_result: AgentRunResult,
        layer_expectations: Dict[str, Any],
    ) -> TestCaseEvalResult:
        """Run all 4 layers and return a TestCaseEvalResult."""
        test_case = self.build_test_case(spec, run_result, layer_expectations)

        layers: List[LayerScore] = []
        for layer_num in [1, 2, 3, 4]:
            metric = self.metrics[layer_num]
            metric.measure(test_case)
            layers.append(
                LayerScore(
                    layer=layer_num,
                    name=metric.__name__,
                    score=metric.score or 0.0,
                    success=metric.is_successful(),
                    reason=metric.reason,
                    details=getattr(metric, "score_breakdown", None),
                )
            )

        composite = self._compute_composite(layers)
        complexity = layer_expectations.get("complexity", Complexity.SINGLE_STEP)
        if isinstance(complexity, str):
            complexity = Complexity(complexity)

        return TestCaseEvalResult(
            test_case_id=spec.id,
            query=spec.query,
            complexity=complexity,
            layers=layers,
            composite_score=round(composite, 4),
            agent_run=run_result,
        )

    def _compute_composite(self, layers: List[LayerScore]) -> float:
        """Weighted average of layer scores.

        For non-conditional cases, Layer 4 returns 1.0 with "No conditional
        branches" reason. In that case, redistribute L4 weight proportionally
        to L1-L3 for a more meaningful composite.
        """
        layer_map = {ls.layer: ls for ls in layers}
        l4 = layer_map.get(4)

        is_non_conditional = (
            l4 is not None
            and l4.reason == "No conditional branches to evaluate"
        )

        if is_non_conditional:
            # Redistribute L4 weight among L1-L3
            l4_weight = self.weights.get(4, 0.15)
            base_sum = sum(self.weights.get(i, 0) for i in [1, 2, 3])
            adjusted = {}
            for i in [1, 2, 3]:
                w = self.weights.get(i, 0)
                adjusted[i] = w + (l4_weight * w / base_sum) if base_sum > 0 else w
            total = sum(
                adjusted.get(ls.layer, 0) * ls.score
                for ls in layers
                if ls.layer != 4
            )
        else:
            total = sum(
                self.weights.get(ls.layer, 0) * ls.score for ls in layers
            )

        return total
