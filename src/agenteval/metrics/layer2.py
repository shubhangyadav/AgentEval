"""Layer 2: Tool Selection Metric.

Wraps DeepEval's ToolCorrectnessMetric in ordering-aware LCS mode for
tool name matching, then adds AgentEval-specific diagnostics:
  - Per-step positional comparison
  - Confusion matrix (expected -> actual tool counts)
  - Extra-tool penalization (DeepEval normalizes by expected count only)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from deepeval.metrics import BaseMetric
from deepeval.metrics import ToolCorrectnessMetric as _DeepEvalTCM
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, ToolCall


class _NoOpLLM(DeepEvalBaseLLM):
    """Dummy LLM that satisfies ToolCorrectnessMetric initialization.

    TCM unconditionally calls initialize_model() in __init__, which requires
    an API key when model=None. This provides a no-op implementation for
    deterministic (LLM-free) usage.
    """

    def load_model(self) -> None:
        return None

    def generate(self, *args: Any, **kwargs: Any) -> str:
        return ""

    async def a_generate(self, *args: Any, **kwargs: Any) -> str:
        return ""

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return "noop"


class ToolSelectionMetric(BaseMetric):
    """Evaluates whether the agent selected the correct tool at each step.

    Built on top of DeepEval's ToolCorrectnessMetric (LCS-based ordering mode).
    DeepEval provides the core LCS matching; AgentEval adds:
        - Extra-tool penalization: score = deepeval_score * (expected / max(expected, actual))
        - Per-step positional breakdown with match/mismatch details
        - Confusion matrix for diagnostic analysis
    """

    def __init__(
        self,
        threshold: float = 0.7,
        consider_order: bool = True,
    ) -> None:
        self.threshold = threshold
        self.consider_order = consider_order
        self.score: Optional[float] = None
        self.success: Optional[bool] = None
        self.reason: Optional[str] = None
        self.score_breakdown: Dict[str, Any] = {}

        # DeepEval integration: ToolCorrectnessMetric for LCS-based scoring
        self._tcm = _DeepEvalTCM(
            should_consider_ordering=consider_order,
            evaluation_params=[],       # Tool names only, no param matching
            async_mode=False,           # Deterministic, synchronous
            model=_NoOpLLM(),           # No LLM required
            available_tools=None,       # Skip LLM-based tool selection scoring
            threshold=threshold,
        )

    @property
    def __name__(self) -> str:  # type: ignore[override]
        return "Tool Selection (Layer 2)"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        """Evaluate tool selection correctness.

        Uses DeepEval's ToolCorrectnessMetric for LCS-based tool name matching,
        then applies extra-tool penalization and builds diagnostic breakdowns.

        Reads:
            test_case.tools_called — actual tool calls
            test_case.expected_tools — expected tool calls (from Golden)
        """
        expected = test_case.expected_tools or []
        actual = test_case.tools_called or []

        expected_names = [tc.name for tc in expected]
        actual_names = [tc.name for tc in actual]

        # Handle empty cases (before delegating to DeepEval)
        if not expected_names and not actual_names:
            self.score = 1.0
            self.reason = "No tools expected or called (out-of-scope)"
            self.success = True
            self.score_breakdown = {
                "per_step": [],
                "confusion_matrix": {},
                "correct_count": 0,
                "total_count": 0,
                "deepeval_base_score": 1.0,
            }
            return self.score

        if not expected_names:
            self.score = 0.0
            self.reason = f"Expected no tools but {len(actual_names)} were called"
            self.success = False
            self.score_breakdown = {
                "per_step": [
                    {"step": i, "expected": None, "actual": a, "match": False}
                    for i, a in enumerate(actual_names)
                ],
                "confusion_matrix": self._build_confusion_matrix([], actual_names),
                "correct_count": 0,
                "total_count": len(actual_names),
                "deepeval_base_score": 0.0,
            }
            return self.score

        # === CORE: DeepEval's ToolCorrectnessMetric for LCS-based scoring ===
        deepeval_base_score = self._tcm.measure(
            test_case,
            _show_indicator=False,
            _log_metric_to_confident=False,
        )

        # Apply extra-tool penalty: DeepEval normalizes by len(expected) only,
        # so extra tools aren't penalized. We normalize by max(expected, actual).
        exp_count = len(expected_names)
        act_count = len(actual_names)
        total = max(exp_count, act_count)

        if act_count > exp_count and total > 0:
            self.score = round(deepeval_base_score * (exp_count / total), 4)
        else:
            self.score = round(deepeval_base_score, 4)

        self.success = self.score >= self.threshold

        # === AgentEval diagnostics: per-step breakdown + confusion matrix ===
        per_step = self._per_step_comparison(expected_names, actual_names)
        correct = sum(1 for s in per_step if s["match"])
        confusion = self._build_confusion_matrix(expected_names, actual_names)

        self.score_breakdown = {
            "per_step": per_step,
            "confusion_matrix": confusion,
            "correct_count": correct,
            "total_count": total,
            "deepeval_base_score": round(deepeval_base_score, 4),
        }

        mismatches = [s for s in per_step if not s["match"]]
        if mismatches:
            parts = [
                f"step {s['step']}: expected={s['expected']}, actual={s['actual']}"
                for s in mismatches
            ]
            self.reason = f"Tool mismatches: {'; '.join(parts)}"
        else:
            self.reason = "All tools selected correctly"

        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.score is None:
            return False
        return self.score >= self.threshold

    @staticmethod
    def _per_step_comparison(
        expected: List[str], actual: List[str]
    ) -> List[Dict[str, Any]]:
        """Compare expected and actual tool names step by step."""
        max_len = max(len(expected), len(actual))
        result: List[Dict[str, Any]] = []
        for i in range(max_len):
            exp = expected[i] if i < len(expected) else None
            act = actual[i] if i < len(actual) else None
            result.append(
                {
                    "step": i,
                    "expected": exp,
                    "actual": act,
                    "match": exp is not None and act is not None and exp == act,
                }
            )
        return result

    @staticmethod
    def _build_confusion_matrix(
        expected: List[str], actual: List[str]
    ) -> Dict[str, Dict[str, int]]:
        """Build a confusion matrix from aligned tool name sequences.

        Rows = expected tools, columns = actual tools.
        Extra actual tools go under "<extra>" row.
        Missing actual tools go under the expected tool's "<missing>" column.
        """
        matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        max_len = max(len(expected), len(actual), 0)
        for i in range(max_len):
            if i < len(expected) and i < len(actual):
                matrix[expected[i]][actual[i]] += 1
            elif i < len(expected):
                matrix[expected[i]]["<missing>"] += 1
            else:
                matrix["<extra>"][actual[i]] += 1

        # Convert to regular dicts for serialization
        return {k: dict(v) for k, v in matrix.items()}
