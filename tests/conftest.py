"""Shared pytest fixtures for AgentEval tests."""

from pathlib import Path

import pytest
from deepeval.test_case import LLMTestCase, ToolCall

from agenteval.core.models import (
    AgentRunResult,
    Complexity,
    ConditionalLogicSpec,
    ExpectedStep,
    ExpectedWorkflow,
    StepResult,
    TestCaseSpec,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def simple_spec() -> TestCaseSpec:
    """A 1-step non-conditional test case."""
    return TestCaseSpec(
        id="test_simple",
        query="Show me wireless headphones",
        expected_workflow=ExpectedWorkflow(
            steps=[
                ExpectedStep(
                    step=1,
                    tool="search_products",
                    params={"query": "wireless headphones", "category": "headphones"},
                )
            ],
        ),
        complexity=Complexity.SINGLE_STEP,
    )


@pytest.fixture
def multi_seq_spec() -> TestCaseSpec:
    """A 2-step sequential test case."""
    return TestCaseSpec(
        id="test_multi_seq",
        query="Find Nike shoes and show me the top result details",
        expected_workflow=ExpectedWorkflow(
            steps=[
                ExpectedStep(
                    step=1,
                    tool="search_products",
                    params={"brand": "Nike", "category": "shoes"},
                ),
                ExpectedStep(
                    step=2,
                    tool="get_product_details",
                    params={"product_id": "{step1_output[0].id}"},
                    depends_on=1,
                ),
            ],
        ),
        complexity=Complexity.MULTI_SEQUENTIAL,
    )


@pytest.fixture
def conditional_spec() -> TestCaseSpec:
    """A 2-step conditional test case."""
    return TestCaseSpec(
        id="test_conditional",
        query="Check AirPods Pro stock and add to cart if available",
        expected_workflow=ExpectedWorkflow(
            steps=[
                ExpectedStep(
                    step=1,
                    tool="check_inventory",
                    params={"product_name": "AirPods Pro"},
                ),
                ExpectedStep(
                    step=2,
                    tool="add_to_cart",
                    params={"product_name": "AirPods Pro", "quantity": 1},
                    depends_on=1,
                    condition={"check": "{step1_output.in_stock} == true", "if_false": "skip"},
                ),
            ],
            conditional_logic=[
                ConditionalLogicSpec(
                    step=2,
                    condition_type="if_then",
                    check_field="step1_output.in_stock",
                    operator="equals",
                    value=True,
                )
            ],
        ),
        complexity=Complexity.MULTI_CONDITIONAL,
    )


@pytest.fixture
def out_of_scope_spec() -> TestCaseSpec:
    """An out-of-scope test case."""
    return TestCaseSpec(
        id="test_oos",
        query="What is the meaning of life?",
        expected_workflow=ExpectedWorkflow(steps=[]),
        expected_behavior="reject",
        complexity=Complexity.OUT_OF_SCOPE,
    )


@pytest.fixture
def perfect_run_simple() -> AgentRunResult:
    """A perfect agent run matching simple_spec."""
    return AgentRunResult(
        test_case_id="test_simple",
        input="Show me wireless headphones",
        actual_output="Here are wireless headphones...",
        steps=[
            StepResult(
                step_index=0,
                tool_name="search_products",
                input_parameters={"query": "wireless headphones", "category": "headphones"},
            ),
        ],
    )


@pytest.fixture
def perfect_run_multi() -> AgentRunResult:
    """A perfect agent run matching multi_seq_spec."""
    return AgentRunResult(
        test_case_id="test_multi_seq",
        input="Find Nike shoes and show me the top result details",
        actual_output="Here are the Nike shoe details...",
        steps=[
            StepResult(
                step_index=0,
                tool_name="search_products",
                input_parameters={"brand": "Nike", "category": "shoes"},
            ),
            StepResult(
                step_index=1,
                tool_name="get_product_details",
                input_parameters={"product_id": "s001"},
            ),
        ],
    )


@pytest.fixture
def imperfect_run() -> AgentRunResult:
    """An agent run with wrong tool and missing param."""
    return AgentRunResult(
        test_case_id="test_simple",
        input="Show me wireless headphones",
        actual_output="Here are headphones...",
        steps=[
            StepResult(
                step_index=0,
                tool_name="get_product_details",  # Wrong tool
                input_parameters={"query": "wireless headphones"},  # Missing category
            ),
        ],
    )


@pytest.fixture
def sample_llm_test_case() -> LLMTestCase:
    """A pre-built LLMTestCase for direct metric testing."""
    return LLMTestCase(
        input="Show me wireless headphones",
        actual_output="Here are wireless headphones...",
        tools_called=[
            ToolCall(
                name="search_products",
                input_parameters={"query": "wireless headphones", "category": "headphones"},
            ),
        ],
        expected_tools=[
            ToolCall(name="search_products"),
        ],
        additional_metadata={
            "layer1": {
                "expected_step_count": 1,
                "expected_tool_order": ["search_products"],
            },
            "layer3": [
                {
                    "tool": "search_products",
                    "expected_params": {"query": "wireless headphones", "category": "headphones"},
                }
            ],
            "layer4": None,
            "test_case_id": "test_simple",
        },
    )


@pytest.fixture
def multi_step_llm_test_case() -> LLMTestCase:
    """A multi-step LLMTestCase with correct tool calls."""
    return LLMTestCase(
        input="Find Nike shoes and show me the top result details",
        actual_output="Here are the Nike shoe details...",
        tools_called=[
            ToolCall(
                name="search_products",
                input_parameters={"brand": "Nike", "category": "shoes"},
            ),
            ToolCall(
                name="get_product_details",
                input_parameters={"product_id": "s001"},
            ),
        ],
        expected_tools=[
            ToolCall(name="search_products"),
            ToolCall(name="get_product_details"),
        ],
        additional_metadata={
            "layer1": {
                "expected_step_count": 2,
                "expected_tool_order": ["search_products", "get_product_details"],
            },
            "layer3": [
                {"tool": "search_products", "expected_params": {"brand": "Nike", "category": "shoes"}},
                {"tool": "get_product_details", "expected_params": {"product_id": "{step1_output[0].id}"}},
            ],
            "layer4": None,
            "test_case_id": "test_multi_seq",
        },
    )


@pytest.fixture
def conditional_llm_test_case() -> LLMTestCase:
    """A conditional LLMTestCase where the agent correctly executed both steps."""
    return LLMTestCase(
        input="Check AirPods Pro stock and add to cart if available",
        actual_output="AirPods Pro added to cart.",
        tools_called=[
            ToolCall(
                name="check_inventory",
                input_parameters={"product_name": "AirPods Pro"},
            ),
            ToolCall(
                name="add_to_cart",
                input_parameters={"product_name": "AirPods Pro", "quantity": 1},
            ),
        ],
        expected_tools=[
            ToolCall(name="check_inventory"),
            ToolCall(name="add_to_cart"),
        ],
        additional_metadata={
            "layer1": {
                "expected_step_count": 2,
                "expected_tool_order": ["check_inventory", "add_to_cart"],
            },
            "layer3": [
                {"tool": "check_inventory", "expected_params": {"product_name": "AirPods Pro"}},
                {"tool": "add_to_cart", "expected_params": {"product_name": "AirPods Pro", "quantity": 1}},
            ],
            "layer4": [
                {
                    "step": 2,
                    "tool": "add_to_cart",
                    "condition_type": "if_then",
                    "check_field": "step1_output.in_stock",
                    "operator": "equals",
                    "value": True,
                    "should_execute": True,
                }
            ],
            "test_case_id": "test_conditional",
        },
    )
