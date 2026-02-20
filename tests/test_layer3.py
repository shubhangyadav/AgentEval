"""Tests for ParameterExtractionMetric (Layer 3)."""

import pytest
from deepeval.test_case import LLMTestCase, ToolCall

from agenteval.metrics.layer3 import ParameterExtractionMetric, _is_cross_step_ref, _values_match


class TestParameterExtractionMetric:
    def setup_method(self):
        self.metric = ParameterExtractionMetric(threshold=0.7)

    def test_perfect_match(self, sample_llm_test_case):
        score = self.metric.measure(sample_llm_test_case)
        assert score == 1.0
        assert self.metric.is_successful()
        assert "All parameters correct" in self.metric.reason

    def test_missing_parameter(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products", input_parameters={"query": "laptop"}),
            ],
            additional_metadata={
                "layer3": [
                    {
                        "tool": "search_products",
                        "expected_params": {"query": "laptop", "category": "laptops"},
                    }
                ]
            },
        )
        score = self.metric.measure(tc)
        assert 0 < score < 1.0
        assert "missing" in self.metric.reason.lower()
        es = self.metric.score_breakdown["error_summary"]
        assert es["missing"] == 1

    def test_wrong_value(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products", input_parameters={"query": "laptop", "max_price": 500}),
            ],
            additional_metadata={
                "layer3": [
                    {
                        "tool": "search_products",
                        "expected_params": {"query": "laptop", "max_price": 1000},
                    }
                ]
            },
        )
        score = self.metric.measure(tc)
        assert 0 < score < 1.0
        assert "wrong" in self.metric.reason.lower()

    def test_extra_parameter(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(
                    name="search_products",
                    input_parameters={"query": "laptop", "category": "laptops", "sort_by": "price"},
                ),
            ],
            additional_metadata={
                "layer3": [
                    {
                        "tool": "search_products",
                        "expected_params": {"query": "laptop", "category": "laptops"},
                    }
                ]
            },
        )
        score = self.metric.measure(tc)
        # 2 correct, 1 extra: precision = 2/3, recall = 2/2 = 1.0
        assert 0.7 < score < 1.0

    def test_cross_step_reference_resolved(self):
        """Cross-step ref resolved to a real value = correct."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products", input_parameters={"brand": "Nike"}),
                ToolCall(name="get_product_details", input_parameters={"product_id": "s001"}),
            ],
            additional_metadata={
                "layer3": [
                    {"tool": "search_products", "expected_params": {"brand": "Nike"}},
                    {"tool": "get_product_details", "expected_params": {"product_id": "{step1_output[0].id}"}},
                ]
            },
        )
        score = self.metric.measure(tc)
        assert score == 1.0

    def test_cross_step_reference_unresolved(self):
        """Cross-step ref still a literal template = wrong."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products", input_parameters={"brand": "Nike"}),
                ToolCall(name="get_product_details", input_parameters={"product_id": "{step1_output[0].id}"}),
            ],
            additional_metadata={
                "layer3": [
                    {"tool": "search_products", "expected_params": {"brand": "Nike"}},
                    {"tool": "get_product_details", "expected_params": {"product_id": "{step1_output[0].id}"}},
                ]
            },
        )
        score = self.metric.measure(tc)
        assert score < 1.0

    def test_empty_params(self):
        """No params expected, no params provided = perfect."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[ToolCall(name="tool_a", input_parameters={})],
            additional_metadata={
                "layer3": [{"tool": "tool_a", "expected_params": {}}]
            },
        )
        score = self.metric.measure(tc)
        assert score == 1.0

    def test_no_actual_calls(self):
        """Expected params but no actual calls."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[],
            additional_metadata={
                "layer3": [
                    {"tool": "search_products", "expected_params": {"query": "test"}}
                ]
            },
        )
        score = self.metric.measure(tc)
        assert score == 0.0


class TestValueMatching:
    def test_numeric_equal(self):
        assert _values_match(100, 100)

    def test_numeric_tolerance(self):
        assert _values_match(100, 100.005)

    def test_numeric_beyond_tolerance(self):
        assert not _values_match(100, 101)

    def test_string_case_insensitive(self):
        assert _values_match("Nike", "nike")

    def test_string_stripped(self):
        assert _values_match("test", " test ")

    def test_dict_match(self):
        assert _values_match({"a": 1, "b": "c"}, {"a": 1, "b": "c"})

    def test_dict_mismatch(self):
        assert not _values_match({"a": 1}, {"a": 2})

    def test_list_match(self):
        assert _values_match([1, 2, 3], [1, 2, 3])

    def test_none_both(self):
        assert _values_match(None, None)

    def test_none_one(self):
        assert not _values_match(None, "value")

    def test_numeric_string_coercion(self):
        assert _values_match(100, "100")


class TestCrossStepRef:
    def test_is_ref(self):
        assert _is_cross_step_ref("{step1_output[0].id}")

    def test_is_ref_complex(self):
        assert _is_cross_step_ref("{step2_output[cheapest].id}")

    def test_not_ref(self):
        assert not _is_cross_step_ref("regular_value")

    def test_not_ref_partial(self):
        assert not _is_cross_step_ref("prefix {step1_output}")
