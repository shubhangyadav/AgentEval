"""Layer 4: Conditional Logic Metric.

Evaluates whether conditional steps were correctly executed or skipped
based on the expected conditional logic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class ConditionalLogicMetric(BaseMetric):
    """Evaluates correct handling of conditional branches in multi-step workflows.

    For non-conditional test cases, returns score 1.0 with N/A semantics.
    For conditional cases:
        score = correct_branches / total_branches
    """

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold
        self.score: Optional[float] = None
        self.success: Optional[bool] = None
        self.reason: Optional[str] = None
        self.score_breakdown: Dict[str, Any] = {}

    @property
    def __name__(self) -> str:  # type: ignore[override]
        return "Conditional Logic (Layer 4)"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        """Evaluate conditional logic correctness.

        Reads:
            test_case.tools_called — actual tool calls
            test_case.additional_metadata["layer4"] — conditional expectations
        """
        metadata = test_case.additional_metadata or {}
        layer4_specs: Optional[List[Dict[str, Any]]] = metadata.get("layer4")

        actual_calls = test_case.tools_called or []
        actual_tool_names = [tc.name for tc in actual_calls]

        # Non-conditional case
        if not layer4_specs:
            self.score = 1.0
            self.success = True
            self.reason = "No conditional branches to evaluate"
            self.score_breakdown = {
                "branches": [],
                "correct_count": 0,
                "total_count": 0,
                "is_conditional": False,
            }
            return self.score

        # Evaluate each conditional branch
        branches: List[Dict[str, Any]] = []
        correct_count = 0

        for spec in layer4_specs:
            tool_name = spec.get("tool", "")
            step_num = spec.get("step", 0)
            condition_type = spec.get("condition_type", "if_then")
            condition_check = spec.get("condition", spec.get("check_field", ""))

            # Determine if the tool was actually called
            was_called = tool_name in actual_tool_names

            # For "if_false": "skip" conditions on steps, the step should NOT execute
            # when the condition is false. We derive should_execute from the condition spec.
            # In the dataset, conditional steps that should execute have the condition
            # with if_false: "skip" meaning they should only execute when condition is true.
            # We check based on condition_type and the test case structure.
            should_execute = self._determine_should_execute(spec)

            is_correct = was_called == should_execute

            if is_correct:
                correct_count += 1

            branches.append(
                {
                    "step": step_num,
                    "tool": tool_name,
                    "condition_type": condition_type,
                    "condition": str(condition_check),
                    "should_execute": should_execute,
                    "was_executed": was_called,
                    "correct": is_correct,
                }
            )

        total = len(branches)
        self.score = round(correct_count / total, 4) if total > 0 else 1.0
        self.success = self.score >= self.threshold

        self.score_breakdown = {
            "branches": branches,
            "correct_count": correct_count,
            "total_count": total,
            "is_conditional": True,
        }

        incorrect = [b for b in branches if not b["correct"]]
        if incorrect:
            parts = []
            for b in incorrect:
                action = "executed" if b["was_executed"] else "skipped"
                expected_action = "execute" if b["should_execute"] else "skip"
                parts.append(
                    f"step {b['step']} ({b['tool']}): {action} but should {expected_action}"
                )
            self.reason = f"Incorrect branches: {'; '.join(parts)}"
        else:
            self.reason = f"All {total} conditional branches handled correctly"

        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.score is None:
            return False
        return self.score >= self.threshold

    @staticmethod
    def _determine_should_execute(spec: Dict[str, Any]) -> bool:
        """Determine whether a conditional step should have executed.

        In the dataset schema:
            - condition_type: "if_then" + operator: "equals" + value: true
              → step should execute (the condition is expected to be true)
            - condition_type: "if_else" + the secondary branch
              → step should execute when primary condition is false

        For evaluation purposes with mock data, we assume the "golden" expectation
        represents the correct execution path. If a step appears in the expected
        workflow steps with a condition, it's expected to execute (the condition
        will be true in the test scenario).
        """
        # Default: conditional steps in the expected workflow should execute
        # (the golden dataset represents the expected-true path)
        return spec.get("should_execute", True)
