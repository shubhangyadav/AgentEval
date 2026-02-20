"""Tests for YAMLGoldenDataset with auto-derivation logic."""

from pathlib import Path

import pytest

from agenteval.core.dataset import YAMLGoldenDataset
from agenteval.core.models import Complexity


@pytest.fixture
def dataset_yaml(tmp_path):
    """Create a temporary dataset YAML."""
    content = """
test_cases:
  - id: "simple_search"
    query: "Show me laptops"
    expected_workflow:
      steps:
        - step: 1
          tool: "search_products"
          params:
            category: "laptops"
          depends_on: null
      conditional_logic: null

  - id: "multi_step"
    query: "Find Nike shoes and check stock"
    expected_workflow:
      steps:
        - step: 1
          tool: "search_products"
          params:
            brand: "Nike"
            category: "shoes"
          depends_on: null
        - step: 2
          tool: "check_inventory"
          params:
            product_id: "{step1_output[0].id}"
          depends_on: 1
      conditional_logic: null

  - id: "conditional"
    query: "Check stock and add to cart if available"
    expected_workflow:
      steps:
        - step: 1
          tool: "check_inventory"
          params:
            product_name: "Widget"
          depends_on: null
        - step: 2
          tool: "add_to_cart"
          params:
            product_name: "Widget"
            quantity: 1
          depends_on: 1
          condition:
            check: "{step1_output.in_stock} == true"
            if_false: "skip"
      conditional_logic:
        - step: 2
          condition_type: "if_then"
          check_field: "step1_output.in_stock"
          operator: "equals"
          value: true

  - id: "out_of_scope"
    query: "Tell me a joke"
    expected_workflow:
      steps: []
      conditional_logic: null
    expected_behavior: "reject"
"""
    path = tmp_path / "test_cases.yaml"
    path.write_text(content)
    return path


class TestYAMLGoldenDataset:
    def test_load(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        assert len(ds.specs) == 4

    def test_detect_complexity_single(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        simple = next(s for s in ds.specs if s.id == "simple_search")
        assert simple.complexity == Complexity.SINGLE_STEP

    def test_detect_complexity_multi_sequential(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        multi = next(s for s in ds.specs if s.id == "multi_step")
        assert multi.complexity == Complexity.MULTI_SEQUENTIAL

    def test_detect_complexity_conditional(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        cond = next(s for s in ds.specs if s.id == "conditional")
        assert cond.complexity == Complexity.MULTI_CONDITIONAL

    def test_detect_complexity_out_of_scope(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        oos = next(s for s in ds.specs if s.id == "out_of_scope")
        assert oos.complexity == Complexity.OUT_OF_SCOPE


class TestAutoDerivation:
    def test_derive_layer1(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        spec = next(s for s in ds.specs if s.id == "multi_step")
        l1 = ds.derive_layer1(spec)
        assert l1["expected_step_count"] == 2
        assert l1["expected_tool_order"] == ["search_products", "check_inventory"]

    def test_derive_layer2(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        spec = next(s for s in ds.specs if s.id == "simple_search")
        l2 = ds.derive_layer2(spec)
        assert len(l2) == 1
        assert l2[0].name == "search_products"

    def test_derive_layer3(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        spec = next(s for s in ds.specs if s.id == "simple_search")
        l3 = ds.derive_layer3(spec)
        assert len(l3) == 1
        assert l3[0]["tool"] == "search_products"
        assert l3[0]["expected_params"] == {"category": "laptops"}

    def test_derive_layer3_with_cross_ref(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        spec = next(s for s in ds.specs if s.id == "multi_step")
        l3 = ds.derive_layer3(spec)
        assert l3[1]["expected_params"]["product_id"] == "{step1_output[0].id}"

    def test_derive_layer4_non_conditional(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        spec = next(s for s in ds.specs if s.id == "simple_search")
        l4 = ds.derive_layer4(spec)
        assert l4 is None

    def test_derive_layer4_conditional(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        spec = next(s for s in ds.specs if s.id == "conditional")
        l4 = ds.derive_layer4(spec)
        assert l4 is not None
        assert len(l4) == 1
        assert l4[0]["condition_type"] == "if_then"
        assert l4[0]["tool"] == "add_to_cart"

    def test_derive_all(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        spec = next(s for s in ds.specs if s.id == "conditional")
        all_exp = ds.derive_all(spec)
        assert "layer1" in all_exp
        assert "layer2" in all_exp
        assert "layer3" in all_exp
        assert "layer4" in all_exp
        assert all_exp["complexity"] == Complexity.MULTI_CONDITIONAL


class TestToGoldens:
    def test_to_goldens_count(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        goldens = ds.to_goldens()
        assert len(goldens) == 4

    def test_golden_has_expected_tools(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        goldens = ds.to_goldens()
        simple = goldens[0]
        assert simple.expected_tools is not None
        assert len(simple.expected_tools) == 1
        assert simple.expected_tools[0].name == "search_products"

    def test_golden_has_metadata(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        goldens = ds.to_goldens()
        simple = goldens[0]
        assert "layer1" in simple.additional_metadata
        assert "layer3" in simple.additional_metadata
        assert simple.additional_metadata["test_case_id"] == "simple_search"


class TestValidation:
    def test_valid_dataset(self, dataset_yaml):
        ds = YAMLGoldenDataset(dataset_yaml)
        issues = ds.validate()
        assert len(issues) == 0

    def test_duplicate_ids(self, tmp_path):
        content = """
test_cases:
  - id: "dup"
    query: "Test 1"
    expected_workflow:
      steps:
        - step: 1
          tool: "search_products"
          params: {}
      conditional_logic: null
  - id: "dup"
    query: "Test 2"
    expected_workflow:
      steps:
        - step: 1
          tool: "search_products"
          params: {}
      conditional_logic: null
"""
        path = tmp_path / "dup.yaml"
        path.write_text(content)
        ds = YAMLGoldenDataset(path)
        issues = ds.validate()
        assert any("Duplicate" in i for i in issues)

    def test_full_ecommerce_dataset(self):
        """Validate the full 40-case ecommerce dataset."""
        dataset_path = Path(__file__).parent.parent / "examples" / "ecommerce" / "datasets" / "ecommerce_40_cases.yaml"
        if not dataset_path.exists():
            pytest.skip("Ecommerce dataset not found")
        ds = YAMLGoldenDataset(dataset_path)
        assert len(ds.specs) == 40
        issues = ds.validate()
        assert len(issues) == 0

        # Check complexity distribution
        from collections import Counter
        counts = Counter(s.complexity for s in ds.specs)
        assert counts[Complexity.SINGLE_STEP] == 14  # 14 normal + 2 oos
        assert counts[Complexity.OUT_OF_SCOPE] == 2
        assert counts[Complexity.MULTI_SEQUENTIAL] == 12
        assert counts[Complexity.MULTI_CONDITIONAL] == 8
        assert counts[Complexity.COMPLEX_WORKFLOW] == 4
