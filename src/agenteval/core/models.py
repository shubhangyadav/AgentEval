"""Shared Pydantic data models for AgentEval.

All modules import data types from here to prevent circular imports
and provide a single source of truth for data shapes.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Complexity(str, enum.Enum):
    """Auto-detected workflow complexity tier."""

    SINGLE_STEP = "single_step"
    MULTI_SEQUENTIAL = "multi_sequential"
    MULTI_CONDITIONAL = "multi_conditional"
    COMPLEX_WORKFLOW = "complex_workflow"
    OUT_OF_SCOPE = "out_of_scope"


# ---------------------------------------------------------------------------
# Input / Config Models
# ---------------------------------------------------------------------------


class ToolDefinition(BaseModel):
    """An Anthropic-style tool definition."""

    name: str
    description: str
    parameters: Dict[str, Any] = Field(default_factory=dict)


class ExpectedStep(BaseModel):
    """One step in an expected workflow from the YAML dataset."""

    step: int
    tool: str
    params: Dict[str, Any] = Field(default_factory=dict)
    depends_on: Optional[int] = None
    condition: Optional[Dict[str, str]] = None


class ConditionalLogicSpec(BaseModel):
    """Conditional logic expectation for a single step."""

    step: int
    condition_type: str  # "if_then" | "if_else"
    check_field: str
    operator: str  # "equals" | "exists" | "greater_than" | "less_than" | "and"
    value: Any = None


class ExpectedWorkflow(BaseModel):
    """Complete expected workflow for a test case."""

    steps: List[ExpectedStep] = Field(default_factory=list)
    conditional_logic: Optional[List[ConditionalLogicSpec]] = None


class TestCaseSpec(BaseModel):
    """A single test case as loaded from YAML."""

    id: str
    query: str
    expected_workflow: ExpectedWorkflow
    expected_behavior: Optional[str] = None  # "reject" for out-of-scope
    complexity: Optional[Complexity] = None  # auto-detected


class Skill(BaseModel):
    """A skill document loaded from a markdown file."""

    name: str
    content: str
    source_path: str


class ExperimentConfig(BaseModel):
    """Experiment configuration loaded from YAML."""

    id: str
    timestamp: Optional[str] = None
    description: str = ""
    system_prompt: str  # path to .txt file
    skills: List[str] = Field(default_factory=list)  # paths to skill .md files
    model: str = "claude-sonnet-4-5-20250929"
    dataset: str  # path to dataset YAML


# ---------------------------------------------------------------------------
# Runtime / Result Models
# ---------------------------------------------------------------------------


class StepResult(BaseModel):
    """Result of a single tool call step from an agent run."""

    step_index: int
    tool_name: str
    input_parameters: Dict[str, Any] = Field(default_factory=dict)
    output: Optional[Any] = None
    duration_ms: Optional[float] = None


class AgentRunResult(BaseModel):
    """Full result of running an agent on a single test case."""

    test_case_id: str
    input: str
    actual_output: str = ""
    steps: List[StepResult] = Field(default_factory=list)
    total_tokens: int = 0
    total_duration_ms: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Evaluation Result Models
# ---------------------------------------------------------------------------


class LayerScore(BaseModel):
    """Score from a single metric layer."""

    layer: int
    name: str
    score: float
    success: bool
    reason: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class TestCaseEvalResult(BaseModel):
    """Complete evaluation result for one test case across all 4 layers."""

    test_case_id: str
    query: str
    complexity: Complexity
    layers: List[LayerScore]
    composite_score: float
    agent_run: AgentRunResult


class TierAggregate(BaseModel):
    """Aggregate scores for a single complexity tier."""

    tier: str
    count: int
    layer1_avg: float
    layer2_avg: float
    layer3_avg: float
    layer4_avg: Optional[float] = None  # None for non-conditional tiers
    composite_avg: float


class ExperimentResult(BaseModel):
    """Full experiment result, serialized to JSON."""

    experiment_id: str
    timestamp: str
    description: str = ""
    model: str
    system_prompt_path: str
    skills_used: List[str]
    dataset_path: str
    test_results: List[TestCaseEvalResult]
    tier_aggregates: List[TierAggregate]
    overall: Dict[str, float]  # layer1_avg, layer2_avg, ... composite_avg


class ExperimentComparison(BaseModel):
    """Diff between two experiment results."""

    baseline_id: str
    candidate_id: str
    per_layer_delta: Dict[str, float]
    per_tier_delta: Dict[str, Dict[str, float]]
    regressions: List[Dict[str, Any]]
    improvements: List[Dict[str, Any]]
    insights: List[str]
