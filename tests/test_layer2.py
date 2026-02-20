"""Tests for ToolSelectionMetric (Layer 2)."""

import pytest
from deepeval.test_case import LLMTestCase, ToolCall

from agenteval.metrics.layer2 import ToolSelectionMetric


class TestToolSelectionMetric:
    def setup_method(self):
        self.metric = ToolSelectionMetric(threshold=0.7)

    def test_perfect_match(self, sample_llm_test_case):
        score = self.metric.measure(sample_llm_test_case)
        assert score == 1.0
        assert self.metric.is_successful()

    def test_wrong_tool(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[ToolCall(name="get_product_details")],
            expected_tools=[ToolCall(name="search_products")],
        )
        score = self.metric.measure(tc)
        assert score == 0.0
        assert not self.metric.is_successful()

    def test_extra_tool(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products"),
                ToolCall(name="get_product_details"),  # Extra
            ],
            expected_tools=[ToolCall(name="search_products")],
        )
        score = self.metric.measure(tc)
        assert score == 0.5  # 1 correct / 2 total

    def test_missing_tool(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[ToolCall(name="search_products")],
            expected_tools=[
                ToolCall(name="search_products"),
                ToolCall(name="get_product_details"),
            ],
        )
        score = self.metric.measure(tc)
        assert score == 0.5  # 1 correct / 2 expected

    def test_empty_both(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[],
            expected_tools=[],
        )
        score = self.metric.measure(tc)
        assert score == 1.0

    def test_confusion_matrix_structure(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products"),
                ToolCall(name="get_product_details"),
            ],
            expected_tools=[
                ToolCall(name="search_products"),
                ToolCall(name="check_inventory"),  # Mismatch at step 2
            ],
        )
        self.metric.measure(tc)
        cm = self.metric.score_breakdown["confusion_matrix"]
        assert "search_products" in cm
        assert cm["search_products"]["search_products"] == 1
        assert cm["check_inventory"]["get_product_details"] == 1

    def test_per_step_breakdown(self, multi_step_llm_test_case):
        self.metric.measure(multi_step_llm_test_case)
        per_step = self.metric.score_breakdown["per_step"]
        assert len(per_step) == 2
        assert all(s["match"] for s in per_step)

    def test_multi_step_with_one_mismatch(self):
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="search_products"),
                ToolCall(name="add_to_cart"),  # Wrong
            ],
            expected_tools=[
                ToolCall(name="search_products"),
                ToolCall(name="get_product_details"),
            ],
        )
        score = self.metric.measure(tc)
        assert score == 0.5  # 1/2 correct
