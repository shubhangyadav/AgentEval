"""YAML-based dataset loader with auto-derivation of 4-layer expectations.

Users write only: id, query, expected_workflow.
The framework auto-derives Layer 1-4 expectations and complexity.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import ToolCall

from agenteval.core.models import (
    Complexity,
    ConditionalLogicSpec,
    ExpectedStep,
    ExpectedWorkflow,
    TestCaseSpec,
)

logger = logging.getLogger(__name__)


class YAMLGoldenDataset:
    """Loads test cases from YAML and auto-derives all 4 layer expectations."""

    def __init__(self, yaml_path: str | Path) -> None:
        self._path = Path(yaml_path)
        self._specs: List[TestCaseSpec] = []
        self._load()

    def _load(self) -> None:
        """Parse the YAML file into TestCaseSpec objects."""
        raw = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        cases = raw.get("test_cases", raw) if isinstance(raw, dict) else raw
        for item in cases:
            wf_data = item.get("expected_workflow", {})
            steps_raw = wf_data.get("steps", [])
            cond_raw = wf_data.get("conditional_logic")

            steps = [ExpectedStep(**s) for s in steps_raw] if steps_raw else []

            conditional_logic: Optional[List[ConditionalLogicSpec]] = None
            if cond_raw:
                conditional_logic = [ConditionalLogicSpec(**c) for c in cond_raw]

            spec = TestCaseSpec(
                id=item["id"],
                query=item["query"],
                expected_workflow=ExpectedWorkflow(
                    steps=steps,
                    conditional_logic=conditional_logic,
                ),
                expected_behavior=item.get("expected_behavior"),
            )
            spec.complexity = self.detect_complexity(spec)
            self._specs.append(spec)

        logger.info("Loaded %d test cases from %s", len(self._specs), self._path)

    @property
    def specs(self) -> List[TestCaseSpec]:
        return list(self._specs)

    # ------------------------------------------------------------------
    # Complexity Detection
    # ------------------------------------------------------------------

    @staticmethod
    def detect_complexity(spec: TestCaseSpec) -> Complexity:
        """Auto-detect complexity from workflow structure.

        Rules:
            - 0 steps or expected_behavior == "reject" -> OUT_OF_SCOPE
            - 1 step -> SINGLE_STEP
            - 2+ steps, no conditional logic -> MULTI_SEQUENTIAL
            - 4+ steps with any conditions, or >2 conditions -> COMPLEX_WORKFLOW
            - Otherwise (2-3 steps with conditions) -> MULTI_CONDITIONAL
        """
        steps = spec.expected_workflow.steps
        cond = spec.expected_workflow.conditional_logic

        if spec.expected_behavior == "reject" or len(steps) == 0:
            return Complexity.OUT_OF_SCOPE

        if len(steps) == 1:
            return Complexity.SINGLE_STEP

        has_conditions = cond is not None and len(cond) > 0
        has_step_conditions = any(s.condition is not None for s in steps)

        if not has_conditions and not has_step_conditions:
            return Complexity.MULTI_SEQUENTIAL

        num_conditions = len(cond) if cond else sum(1 for s in steps if s.condition)
        if len(steps) >= 4 or num_conditions > 2:
            return Complexity.COMPLEX_WORKFLOW

        return Complexity.MULTI_CONDITIONAL

    # ------------------------------------------------------------------
    # Layer Expectation Derivation
    # ------------------------------------------------------------------

    @staticmethod
    def derive_layer1(spec: TestCaseSpec) -> Dict[str, Any]:
        """Derive Layer 1 (Workflow Planning) expectations.

        Returns:
            {"expected_step_count": int, "expected_tool_order": List[str]}
        """
        steps = spec.expected_workflow.steps
        return {
            "expected_step_count": len(steps),
            "expected_tool_order": [s.tool for s in steps],
        }

    @staticmethod
    def derive_layer2(spec: TestCaseSpec) -> List[ToolCall]:
        """Derive Layer 2 (Tool Selection) expectations as DeepEval ToolCall objects."""
        return [ToolCall(name=s.tool) for s in spec.expected_workflow.steps]

    @staticmethod
    def derive_layer3(spec: TestCaseSpec) -> List[Dict[str, Any]]:
        """Derive Layer 3 (Parameter Extraction) expectations.

        Returns list of dicts per step:
            [{"tool": str, "expected_params": Dict}, ...]

        Cross-step references like "{step1_output[cheapest].id}" are preserved
        as-is; the Layer 3 metric handles resolution at evaluation time.
        """
        return [
            {"tool": s.tool, "expected_params": dict(s.params)}
            for s in spec.expected_workflow.steps
        ]

    @staticmethod
    def derive_layer4(spec: TestCaseSpec) -> Optional[List[Dict[str, Any]]]:
        """Derive Layer 4 (Conditional Logic) expectations.

        Returns None if no steps have conditions. Otherwise returns:
            [{"step": int, "tool": str, "condition": Dict, "condition_type": str, ...}]
        """
        cond_logic = spec.expected_workflow.conditional_logic
        if not cond_logic:
            # Check individual steps for conditions
            step_conditions = [
                {
                    "step": s.step,
                    "tool": s.tool,
                    "condition": s.condition,
                }
                for s in spec.expected_workflow.steps
                if s.condition is not None
            ]
            return step_conditions if step_conditions else None

        return [
            {
                "step": c.step,
                "condition_type": c.condition_type,
                "check_field": c.check_field,
                "operator": c.operator,
                "value": c.value,
                "tool": next(
                    (s.tool for s in spec.expected_workflow.steps if s.step == c.step),
                    "unknown",
                ),
            }
            for c in cond_logic
        ]

    @staticmethod
    def derive_all(spec: TestCaseSpec) -> Dict[str, Any]:
        """Derive all layer expectations for a single test case.

        Returns:
            {
                "layer1": {...},
                "layer2": List[ToolCall],
                "layer3": [...],
                "layer4": [...] or None,
                "complexity": Complexity,
                "test_case_id": str,
            }
        """
        return {
            "layer1": YAMLGoldenDataset.derive_layer1(spec),
            "layer2": YAMLGoldenDataset.derive_layer2(spec),
            "layer3": YAMLGoldenDataset.derive_layer3(spec),
            "layer4": YAMLGoldenDataset.derive_layer4(spec),
            "complexity": spec.complexity or YAMLGoldenDataset.detect_complexity(spec),
            "test_case_id": spec.id,
        }

    # ------------------------------------------------------------------
    # DeepEval Integration
    # ------------------------------------------------------------------

    def to_goldens(self) -> List[Golden]:
        """Convert all test cases to DeepEval Golden objects.

        Maps:
            Golden.input = query
            Golden.expected_tools = Layer 2 ToolCall list
            Golden.additional_metadata = {layer1, layer3, layer4, complexity, test_case_id}
        """
        goldens: List[Golden] = []
        for spec in self._specs:
            expectations = self.derive_all(spec)
            golden = Golden(
                input=spec.query,
                expected_tools=expectations["layer2"],
                additional_metadata={
                    "layer1": expectations["layer1"],
                    "layer3": expectations["layer3"],
                    "layer4": expectations["layer4"],
                    "complexity": expectations["complexity"].value
                    if isinstance(expectations["complexity"], Complexity)
                    else expectations["complexity"],
                    "test_case_id": spec.id,
                    "expected_behavior": spec.expected_behavior,
                },
            )
            goldens.append(golden)
        return goldens

    def to_evaluation_dataset(self) -> EvaluationDataset:
        """Wrap goldens in a DeepEval EvaluationDataset."""
        return EvaluationDataset(goldens=self.to_goldens())

    def validate(self) -> List[str]:
        """Validate all test cases and return a list of issues (empty = valid)."""
        issues: List[str] = []
        seen_ids: set[str] = set()

        for spec in self._specs:
            if spec.id in seen_ids:
                issues.append(f"Duplicate test case ID: {spec.id}")
            seen_ids.add(spec.id)

            if not spec.query.strip():
                issues.append(f"{spec.id}: empty query")

            if spec.expected_behavior == "reject":
                if spec.expected_workflow.steps:
                    issues.append(
                        f"{spec.id}: reject cases should have empty steps"
                    )
                continue

            if not spec.expected_workflow.steps:
                issues.append(f"{spec.id}: no steps and not marked as reject")

            for step in spec.expected_workflow.steps:
                if not step.tool:
                    issues.append(f"{spec.id}: step {step.step} has no tool")

            # Validate conditional_logic references valid steps
            if spec.expected_workflow.conditional_logic:
                step_nums = {s.step for s in spec.expected_workflow.steps}
                for cl in spec.expected_workflow.conditional_logic:
                    if cl.step not in step_nums:
                        issues.append(
                            f"{spec.id}: conditional_logic references "
                            f"non-existent step {cl.step}"
                        )

        return issues
