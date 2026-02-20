"""Tests for FourLayerEvaluator."""

import pytest

from agenteval.core.dataset import YAMLGoldenDataset
from agenteval.core.evaluator import FourLayerEvaluator
from agenteval.core.models import Complexity


class TestFourLayerEvaluator:
    def setup_method(self):
        self.evaluator = FourLayerEvaluator()

    def test_evaluate_simple(self, simple_spec, perfect_run_simple):
        expectations = YAMLGoldenDataset.derive_all(simple_spec)
        result = self.evaluator.evaluate(simple_spec, perfect_run_simple, expectations)

        assert result.test_case_id == "test_simple"
        assert len(result.layers) == 4
        assert result.complexity == Complexity.SINGLE_STEP

        # All layers should pass for a perfect run
        for layer in result.layers:
            assert layer.score >= 0.7, f"Layer {layer.layer} failed: {layer.score}"

    def test_evaluate_multi_step(self, multi_seq_spec, perfect_run_multi):
        expectations = YAMLGoldenDataset.derive_all(multi_seq_spec)
        result = self.evaluator.evaluate(multi_seq_spec, perfect_run_multi, expectations)

        assert result.test_case_id == "test_multi_seq"
        assert len(result.layers) == 4
        assert result.complexity == Complexity.MULTI_SEQUENTIAL

        # L1 and L2 should be perfect
        l1 = next(l for l in result.layers if l.layer == 1)
        l2 = next(l for l in result.layers if l.layer == 2)
        assert l1.score == 1.0
        assert l2.score == 1.0

    def test_evaluate_imperfect(self, simple_spec, imperfect_run):
        expectations = YAMLGoldenDataset.derive_all(simple_spec)
        result = self.evaluator.evaluate(simple_spec, imperfect_run, expectations)

        # Tool selection should fail (wrong tool used)
        l2 = next(l for l in result.layers if l.layer == 2)
        assert l2.score < 1.0

    def test_composite_non_conditional(self, simple_spec, perfect_run_simple):
        """Non-conditional: L4 weight redistributed to L1-L3."""
        expectations = YAMLGoldenDataset.derive_all(simple_spec)
        result = self.evaluator.evaluate(simple_spec, perfect_run_simple, expectations)

        # With perfect scores, composite should be very close to 1.0
        assert result.composite_score > 0.9

    def test_build_test_case(self, simple_spec, perfect_run_simple):
        expectations = YAMLGoldenDataset.derive_all(simple_spec)
        tc = self.evaluator.build_test_case(simple_spec, perfect_run_simple, expectations)

        assert tc.input == "Show me wireless headphones"
        assert tc.tools_called is not None
        assert len(tc.tools_called) == 1
        assert tc.expected_tools is not None
        assert len(tc.expected_tools) == 1
        assert "layer1" in tc.additional_metadata

    def test_custom_weights(self, simple_spec, perfect_run_simple):
        evaluator = FourLayerEvaluator(weights={1: 0.5, 2: 0.5, 3: 0.0, 4: 0.0})
        expectations = YAMLGoldenDataset.derive_all(simple_spec)
        result = evaluator.evaluate(simple_spec, perfect_run_simple, expectations)
        assert result.composite_score > 0.0
