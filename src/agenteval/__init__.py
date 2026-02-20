"""AgentEval — 4-Layer Agent Tool-Calling Evaluation Framework.

Built on DeepEval, adding workflow planning, tool selection, parameter extraction,
and conditional logic evaluation for AI agents that orchestrate tool calls.
"""

from agenteval.core.agent import AgentRunner, MockAgentRunner
from agenteval.core.dataset import YAMLGoldenDataset
from agenteval.core.evaluator import FourLayerEvaluator
from agenteval.core.experiment import ExperimentDiff, ExperimentRunner
from agenteval.core.models import (
    AgentRunResult,
    Complexity,
    ExperimentComparison,
    ExperimentResult,
    LayerScore,
    TestCaseEvalResult,
    TestCaseSpec,
)
from agenteval.core.skills import SkillsLoader
from agenteval.metrics.layer1 import WorkflowPlanningMetric
from agenteval.metrics.layer2 import ToolSelectionMetric
from agenteval.metrics.layer3 import ParameterExtractionMetric
from agenteval.metrics.layer4 import ConditionalLogicMetric

__version__ = "0.1.0"

__all__ = [
    "AgentRunner",
    "MockAgentRunner",
    "AgentRunResult",
    "Complexity",
    "ConditionalLogicMetric",
    "ExperimentComparison",
    "ExperimentDiff",
    "ExperimentResult",
    "ExperimentRunner",
    "FourLayerEvaluator",
    "LayerScore",
    "ParameterExtractionMetric",
    "SkillsLoader",
    "TestCaseEvalResult",
    "TestCaseSpec",
    "ToolSelectionMetric",
    "WorkflowPlanningMetric",
    "YAMLGoldenDataset",
]
