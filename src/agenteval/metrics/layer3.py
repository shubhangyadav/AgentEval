"""Layer 3: Parameter Extraction Metric.

Deterministic F1 scoring of tool parameters against expected values.
Extends DeepEval's BaseMetric with custom scoring because DeepEval's
ToolCorrectnessMetric._compare_dicts() uses simple key-union/intersection
matching with exact equality, which lacks:
  - F1 scoring (precision/recall per step)
  - Type coercion (numeric tolerance, case-insensitive strings, str-to-number)
  - Cross-step reference resolution ({step1_output[0].id})
  - Granular error classification (missing/wrong_value/extra)
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

# Matches cross-step references like {step1_output[cheapest].id}
# Only matches if the ENTIRE string is a reference (not embedded in other text)
CROSS_STEP_RE = re.compile(r"^\{step\d+_output.*?\}$")


class ParameterExtractionMetric(BaseMetric):
    """Evaluates whether the agent extracted correct parameters for each tool call.

    For each aligned step, computes precision, recall, and F1:
        - correct: key present + value matches (or cross-step ref resolved)
        - wrong_value: key present + value differs
        - missing: key expected but absent
        - extra: key present in actual but not expected

    Overall score = mean F1 across aligned steps.
    """

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold
        self.score: Optional[float] = None
        self.success: Optional[bool] = None
        self.reason: Optional[str] = None
        self.score_breakdown: Dict[str, Any] = {}

    @property
    def __name__(self) -> str:  # type: ignore[override]
        return "Parameter Extraction (Layer 3)"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        """Evaluate parameter extraction accuracy.

        Reads:
            test_case.tools_called — actual tool calls with input_parameters
            test_case.additional_metadata["layer3"] — expected params per step
        """
        metadata = test_case.additional_metadata or {}
        layer3_specs: List[Dict[str, Any]] = metadata.get("layer3", [])
        actual_calls = test_case.tools_called or []

        if not layer3_specs:
            # No parameters expected (out-of-scope or parameterless)
            if not actual_calls:
                self.score = 1.0
                self.reason = "No parameters expected or provided"
            else:
                self.score = 0.0
                self.reason = "No parameters expected but tools were called"
            self.success = self.score >= self.threshold
            self.score_breakdown = {"per_step": [], "error_summary": {}}
            return self.score

        # Align expected and actual steps by position
        per_step_results: List[Dict[str, Any]] = []
        total_correct = 0
        total_wrong = 0
        total_missing = 0
        total_extra = 0
        f1_scores: List[float] = []

        for i, spec in enumerate(layer3_specs):
            expected_params = spec.get("expected_params", {})
            tool_name = spec.get("tool", "")

            if i < len(actual_calls):
                actual_params = actual_calls[i].input_parameters or {}
            else:
                actual_params = {}

            correct, wrong, missing, extra, errors = self._compare_params(
                expected_params, actual_params
            )

            total_correct += correct
            total_wrong += wrong
            total_missing += missing
            total_extra += extra

            precision = (
                correct / (correct + wrong + extra)
                if (correct + wrong + extra) > 0
                else 0.0
            )
            recall = (
                correct / (correct + wrong + missing)
                if (correct + wrong + missing) > 0
                else 0.0
            )
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            # If no params expected and none provided, perfect score for this step
            if not expected_params and not actual_params:
                precision = recall = f1 = 1.0

            f1_scores.append(f1)

            per_step_results.append(
                {
                    "tool": tool_name,
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "correct": correct,
                    "wrong_value": wrong,
                    "missing": missing,
                    "extra": extra,
                    "errors": errors,
                }
            )

        # Overall score is mean F1 across steps
        self.score = round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0
        self.success = self.score >= self.threshold

        overall_p = (
            total_correct / (total_correct + total_wrong + total_extra)
            if (total_correct + total_wrong + total_extra) > 0
            else 0.0
        )
        overall_r = (
            total_correct / (total_correct + total_wrong + total_missing)
            if (total_correct + total_wrong + total_missing) > 0
            else 0.0
        )

        self.score_breakdown = {
            "per_step": per_step_results,
            "overall_precision": round(overall_p, 4),
            "overall_recall": round(overall_r, 4),
            "error_summary": {
                "missing": total_missing,
                "wrong_value": total_wrong,
                "extra": total_extra,
            },
        }

        issues = []
        if total_missing > 0:
            issues.append(f"{total_missing} missing params")
        if total_wrong > 0:
            issues.append(f"{total_wrong} wrong values")
        if total_extra > 0:
            issues.append(f"{total_extra} extra params")
        self.reason = "; ".join(issues) if issues else "All parameters correct"

        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.score is None:
            return False
        return self.score >= self.threshold

    @staticmethod
    def _compare_params(
        expected: Dict[str, Any],
        actual: Dict[str, Any],
    ) -> Tuple[int, int, int, int, List[Dict[str, Any]]]:
        """Compare parameters for a single step.

        Returns:
            (correct, wrong_value, missing, extra, errors_list)
        """
        correct = 0
        wrong_value = 0
        missing = 0
        extra = 0
        errors: List[Dict[str, Any]] = []

        for key, exp_val in expected.items():
            if key not in actual:
                missing += 1
                errors.append(
                    {"type": "missing", "param": key, "expected": exp_val}
                )
            elif _is_cross_step_ref(exp_val):
                # Cross-step reference: just check that actual has a non-null,
                # non-template value
                act_val = actual[key]
                if act_val is None or (
                    isinstance(act_val, str) and CROSS_STEP_RE.match(act_val)
                ):
                    wrong_value += 1
                    errors.append(
                        {
                            "type": "wrong_value",
                            "param": key,
                            "expected": "(resolved reference)",
                            "actual": act_val,
                        }
                    )
                else:
                    correct += 1
            elif _values_match(exp_val, actual[key]):
                correct += 1
            else:
                wrong_value += 1
                errors.append(
                    {
                        "type": "wrong_value",
                        "param": key,
                        "expected": exp_val,
                        "actual": actual[key],
                    }
                )

        for key in actual:
            if key not in expected:
                extra += 1
                errors.append(
                    {"type": "extra", "param": key, "actual": actual[key]}
                )

        return correct, wrong_value, missing, extra, errors


def _is_cross_step_ref(value: Any) -> bool:
    """Check if a value is a cross-step template reference."""
    return isinstance(value, str) and bool(CROSS_STEP_RE.search(value))


def _values_match(expected: Any, actual: Any) -> bool:
    """Compare expected and actual values with type coercion.

    - Numeric: tolerance of 0.01
    - String: case-insensitive, stripped
    - Dict/List: recursive
    - None: both must be None
    """
    if expected is None and actual is None:
        return True
    if expected is None or actual is None:
        return False

    # Numeric comparison
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(expected, actual, abs_tol=0.01)

    # Try numeric coercion for string-to-number
    if isinstance(expected, (int, float)) and isinstance(actual, str):
        try:
            return math.isclose(expected, float(actual), abs_tol=0.01)
        except ValueError:
            return False
    if isinstance(actual, (int, float)) and isinstance(expected, str):
        try:
            return math.isclose(float(expected), actual, abs_tol=0.01)
        except ValueError:
            return False

    # String comparison (case-insensitive)
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()

    # Dict comparison
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_values_match(expected[k], actual[k]) for k in expected)

    # List comparison (order-sensitive)
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_values_match(e, a) for e, a in zip(expected, actual))

    # Fallback: exact equality
    return expected == actual
