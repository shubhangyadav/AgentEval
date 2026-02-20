"""Tests for ConditionalLogicMetric (Layer 4)."""

import pytest
from deepeval.test_case import LLMTestCase, ToolCall

from agenteval.metrics.layer4 import ConditionalLogicMetric


class TestConditionalLogicMetric:
    def setup_method(self):
        self.metric = ConditionalLogicMetric(threshold=0.7)

    def test_non_conditional_case(self, sample_llm_test_case):
        score = self.metric.measure(sample_llm_test_case)
        assert score == 1.0
        assert self.metric.reason == "No conditional branches to evaluate"
        assert self.metric.score_breakdown["is_conditional"] is False

    def test_conditional_correctly_executed(self, conditional_llm_test_case):
        score = self.metric.measure(conditional_llm_test_case)
        assert score == 1.0
        assert self.metric.is_successful()
        bd = self.metric.score_breakdown
        assert bd["is_conditional"] is True
        assert bd["correct_count"] == 1
        assert bd["total_count"] == 1

    def test_conditional_incorrectly_skipped(self):
        """Conditional step should execute but agent didn't call it."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="check_inventory"),
                # add_to_cart was NOT called (should have been)
            ],
            additional_metadata={
                "layer4": [
                    {
                        "step": 2,
                        "tool": "add_to_cart",
                        "condition_type": "if_then",
                        "should_execute": True,
                    }
                ]
            },
        )
        score = self.metric.measure(tc)
        assert score == 0.0
        assert not self.metric.is_successful()

    def test_conditional_correctly_skipped(self):
        """Conditional step should NOT execute and agent didn't call it."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="check_inventory"),
            ],
            additional_metadata={
                "layer4": [
                    {
                        "step": 2,
                        "tool": "add_to_cart",
                        "condition_type": "if_then",
                        "should_execute": False,
                    }
                ]
            },
        )
        score = self.metric.measure(tc)
        assert score == 1.0

    def test_mixed_branches(self):
        """Two branches: one correct, one incorrect."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[
                ToolCall(name="check_inventory"),
                ToolCall(name="add_to_cart"),  # Correct
                # check_white NOT called (but should have been)
            ],
            additional_metadata={
                "layer4": [
                    {
                        "step": 2,
                        "tool": "add_to_cart",
                        "condition_type": "if_else",
                        "should_execute": True,
                    },
                    {
                        "step": 3,
                        "tool": "check_white",
                        "condition_type": "if_else",
                        "should_execute": True,
                    },
                ]
            },
        )
        score = self.metric.measure(tc)
        assert score == 0.5  # 1/2 correct

    def test_empty_layer4_list(self):
        """Empty list (not None) should be treated as non-conditional."""
        tc = LLMTestCase(
            input="test",
            actual_output="test",
            tools_called=[ToolCall(name="search_products")],
            additional_metadata={"layer4": []},
        )
        score = self.metric.measure(tc)
        assert score == 1.0
        assert "No conditional branches" in self.metric.reason
