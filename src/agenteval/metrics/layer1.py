"""Layer 1: Workflow Planning Metric.

Evaluates whether the agent planned the correct number of steps
in the correct order. Uses a weighted combination of count accuracy
and longest-common-subsequence ordering accuracy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class WorkflowPlanningMetric(BaseMetric):
    """Deterministic metric for workflow planning correctness.

    Scoring:
        count_score = max(0, 1 - |actual - expected| / max(expected, 1))
        order_score = LCS(actual_tools, expected_tools) / max(expected, 1)
        final_score = 0.5 * count_score + 0.5 * order_score
    """

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold
        self.score: Optional[float] = None
        self.success: Optional[bool] = None
        self.reason: Optional[str] = None
        self.score_breakdown: Dict[str, Any] = {}

    @property
    def __name__(self) -> str:  # type: ignore[override]
        return "Workflow Planning (Layer 1)"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        """Evaluate workflow planning accuracy.

        Reads:
            test_case.tools_called — actual tool calls
            test_case.additional_metadata["layer1"] — expected step count and order
        """
        metadata = test_case.additional_metadata or {}
        layer1 = metadata.get("layer1", {})
        expected_count: int = layer1.get("expected_step_count", 0)
        expected_order: List[str] = layer1.get("expected_tool_order", [])

        actual_tools = [tc.name for tc in (test_case.tools_called or [])]
        actual_count = len(actual_tools)

        # Handle out-of-scope: both expected 0 and actual 0 is a perfect score
        if expected_count == 0:
            if actual_count == 0:
                self.score = 1.0
                self.reason = "Out-of-scope query correctly produced no tool calls"
            else:
                self.score = 0.0
                self.reason = (
                    f"Expected 0 tool calls (out-of-scope) but got {actual_count}"
                )
            self.success = self.score >= self.threshold
            self.score_breakdown = {
                "count_score": self.score,
                "order_score": self.score,
                "expected_count": expected_count,
                "actual_count": actual_count,
            }
            return self.score

        # Count accuracy
        count_score = max(0.0, 1.0 - abs(actual_count - expected_count) / expected_count)

        # Order accuracy via LCS
        lcs_len = self._lcs_length(actual_tools, expected_order)
        order_score = min(1.0, lcs_len / expected_count)

        self.score = round(0.5 * count_score + 0.5 * order_score, 4)
        self.success = self.score >= self.threshold

        self.score_breakdown = {
            "count_score": round(count_score, 4),
            "order_score": round(order_score, 4),
            "expected_count": expected_count,
            "actual_count": actual_count,
            "expected_order": expected_order,
            "actual_order": actual_tools,
        }

        parts = []
        if count_score < 1.0:
            parts.append(
                f"Step count mismatch: expected {expected_count}, got {actual_count}"
            )
        if order_score < 1.0:
            parts.append(
                f"Order mismatch: LCS={lcs_len}/{expected_count}"
            )
        self.reason = "; ".join(parts) if parts else "Perfect workflow planning"

        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.score is None:
            return False
        return self.score >= self.threshold

    @staticmethod
    def _lcs_length(seq_a: List[str], seq_b: List[str]) -> int:
        """Compute length of longest common subsequence."""
        m, n = len(seq_a), len(seq_b)
        if m == 0 or n == 0:
            return 0

        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq_a[i - 1] == seq_b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]
