"""Tests for Pydantic data models."""

from agenteval.core.models import (
    Complexity,
    ExpectedStep,
    ExpectedWorkflow,
    ExperimentResult,
    LayerScore,
    StepResult,
    TestCaseEvalResult,
    TestCaseSpec,
    TierAggregate,
)


class TestComplexity:
    def test_enum_values(self):
        assert Complexity.SINGLE_STEP.value == "single_step"
        assert Complexity.MULTI_SEQUENTIAL.value == "multi_sequential"
        assert Complexity.MULTI_CONDITIONAL.value == "multi_conditional"
        assert Complexity.COMPLEX_WORKFLOW.value == "complex_workflow"
        assert Complexity.OUT_OF_SCOPE.value == "out_of_scope"

    def test_from_string(self):
        assert Complexity("single_step") == Complexity.SINGLE_STEP


class TestExpectedStep:
    def test_minimal(self):
        step = ExpectedStep(step=1, tool="search_products")
        assert step.step == 1
        assert step.tool == "search_products"
        assert step.params == {}
        assert step.depends_on is None

    def test_full(self):
        step = ExpectedStep(
            step=2,
            tool="add_to_cart",
            params={"product_id": "123", "quantity": 1},
            depends_on=1,
            condition={"check": "{step1_output.in_stock}", "if_false": "skip"},
        )
        assert step.depends_on == 1
        assert step.condition is not None


class TestTestCaseSpec:
    def test_serialization(self, simple_spec):
        data = simple_spec.model_dump()
        assert data["id"] == "test_simple"
        assert data["query"] == "Show me wireless headphones"
        restored = TestCaseSpec(**data)
        assert restored.id == simple_spec.id

    def test_out_of_scope(self, out_of_scope_spec):
        assert out_of_scope_spec.expected_behavior == "reject"
        assert out_of_scope_spec.expected_workflow.steps == []


class TestLayerScore:
    def test_creation(self):
        ls = LayerScore(layer=1, name="Layer 1", score=0.85, success=True)
        assert ls.score == 0.85
        assert ls.success is True


class TestTierAggregate:
    def test_optional_l4(self):
        agg = TierAggregate(
            tier="single_step", count=10,
            layer1_avg=0.9, layer2_avg=0.8, layer3_avg=0.7,
            composite_avg=0.8,
        )
        assert agg.layer4_avg is None

    def test_with_l4(self):
        agg = TierAggregate(
            tier="multi_conditional", count=5,
            layer1_avg=0.8, layer2_avg=0.7, layer3_avg=0.6,
            layer4_avg=0.65, composite_avg=0.7,
        )
        assert agg.layer4_avg == 0.65
