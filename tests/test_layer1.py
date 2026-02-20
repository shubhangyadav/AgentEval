"""Tests for WorkflowPlanningMetric (Layer 1)."""

import pytest
from deepeval.test_case import LLMTestCase, ToolCall

from agenteval.metrics.layer1 import WorkflowPlanningMetric


class TestWorkflowPlanningMetric:
    def setup_method(self):
        self.metric = WorkflowPlanningMetric(threshold=0.7)

    def test_perfect_match(self, sample_llm_test_case):
        score = self.metric.measure(sample_llm_test_case)
        assert score == 1.0
        assert self.metric.is_successful()
        assert "Perfect" in self.metric.reason

    def test_perfect_multi_step(self, multi_step_llm_test_case):
        score = self.metric.measure(multi_step_llm_test_case)
        assert score == 1.0

    def test_wrong_count_extra_tool(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products"),
                ToolCall(name="get_product_details"),
                ToolCall(name="add_to_cart"),  # Extra
            ],
            additional_metadata={
                "layer1": {
                    "expected_step_count": 2,
                    "expected_tool_order": ["search_products", "get_product_details"],
                }
            },
        )
        score = self.metric.measure(tc)
        assert 0 < score < 1.0
        assert "count mismatch" in self.metric.reason.lower()

    def test_wrong_order(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="get_product_details"),
                ToolCall(name="search_products"),  # Reversed
            ],
            additional_metadata={
                "layer1": {
                    "expected_step_count": 2,
                    "expected_tool_order": ["search_products", "get_product_details"],
                }
            },
        )
        score = self.metric.measure(tc)
        # Count is correct, but order is wrong (LCS = 1/2 = 0.5)
        assert 0.5 <= score < 1.0

    def test_empty_actual(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[],
            additional_metadata={
                "layer1": {
                    "expected_step_count": 2,
                    "expected_tool_order": ["search_products", "get_product_details"],
                }
            },
        )
        score = self.metric.measure(tc)
        assert score == 0.0
        assert not self.metric.is_successful()

    def test_out_of_scope_correct(self):
        """No tools expected, no tools called = perfect."""
        tc = LLMTestCase(
            input="What is AI?",
            actual_output="I can only help with products.",
            tools_called=[],
            additional_metadata={
                "layer1": {
                    "expected_step_count": 0,
                    "expected_tool_order": [],
                }
            },
        )
        score = self.metric.measure(tc)
        assert score == 1.0

    def test_out_of_scope_incorrect(self):
        """No tools expected but tools called."""
        tc = LLMTestCase(
            input="What is AI?",
            actual_output="test",
            tools_called=[ToolCall(name="search_products")],
            additional_metadata={
                "layer1": {
                    "expected_step_count": 0,
                    "expected_tool_order": [],
                }
            },
        )
        score = self.metric.measure(tc)
        assert score == 0.0

    def test_score_breakdown(self, sample_llm_test_case):
        self.metric.measure(sample_llm_test_case)
        bd = self.metric.score_breakdown
        assert "count_score" in bd
        assert "order_score" in bd
        assert bd["count_score"] == 1.0
        assert bd["order_score"] == 1.0


class TestLCS:
    def test_identical(self):
        assert WorkflowPlanningMetric._lcs_length(["a", "b"], ["a", "b"]) == 2

    def test_reversed(self):
        assert WorkflowPlanningMetric._lcs_length(["a", "b"], ["b", "a"]) == 1

    def test_empty(self):
        assert WorkflowPlanningMetric._lcs_length([], ["a"]) == 0
        assert WorkflowPlanningMetric._lcs_length(["a"], []) == 0

    def test_partial_overlap(self):
        assert WorkflowPlanningMetric._lcs_length(
            ["a", "b", "c"], ["a", "c", "b"]
        ) == 2
