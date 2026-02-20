"""AgentRunner — calls Anthropic Messages API with tools and handles multi-turn tool use.

Supports two modes:
- **Mock mode** (default): Uses mock tool execution for deterministic, reproducible results.
  No API key needed — tool responses come from mock_responses.yaml.
- **Live mode**: Calls real Anthropic API. Requires ANTHROPIC_API_KEY.

Set your API key via environment variable or .env file:
    export ANTHROPIC_API_KEY=sk-ant-...
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import anthropic
import yaml
from dotenv import load_dotenv

from agenteval.core.models import AgentRunResult, StepResult, ToolDefinition

# Load .env file if it exists (looks in cwd and parent dirs)
load_dotenv()

logger = logging.getLogger(__name__)

MockExecutor = Callable[[str, Dict[str, Any]], Any]


def check_api_key() -> bool:
    """Check if Anthropic API key is configured."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


class AgentRunner:
    """Runs an Anthropic Claude agent with tools, handling multi-turn tool-use loops."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-5-20250929",
        max_tokens: int = 4096,
        max_turns: int = 10,
        mock_executor: Optional[MockExecutor] = None,
    ) -> None:
        if not check_api_key():
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Either:\n"
                "  1. Export it:  export ANTHROPIC_API_KEY=sk-ant-...\n"
                "  2. Add it to a .env file:  cp .env.example .env\n"
                "  3. Use --mock mode to run without an API key"
            )
        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.mock_executor = mock_executor or _default_mock_executor

    def run(
        self,
        system_prompt: str,
        user_input: str,
        tools: List[ToolDefinition],
    ) -> AgentRunResult:
        """Execute a complete agent run with multi-turn tool use.

        Args:
            system_prompt: Full system prompt (including injected skills).
            user_input: The user query.
            tools: Tool definitions for the agent.

        Returns:
            AgentRunResult with all steps, output, and token counts.
        """
        anthropic_tools = self._to_anthropic_tools(tools)
        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": user_input}
        ]

        steps: List[StepResult] = []
        total_tokens = 0
        final_text = ""
        start_time = time.monotonic()

        for turn in range(self.max_turns):
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system_prompt,
                    tools=anthropic_tools,
                    messages=messages,
                )
            except anthropic.APIError as e:
                logger.error("Anthropic API error on turn %d: %s", turn, e)
                return AgentRunResult(
                    test_case_id="",
                    input=user_input,
                    actual_output="",
                    steps=steps,
                    total_tokens=total_tokens,
                    total_duration_ms=(time.monotonic() - start_time) * 1000,
                    error=str(e),
                )

            # Count tokens
            total_tokens += (response.usage.input_tokens + response.usage.output_tokens)

            # Append assistant message
            messages.append({"role": "assistant", "content": response.content})

            # Check stop reason
            if response.stop_reason != "tool_use":
                # Extract final text
                for block in response.content:
                    if block.type == "text":
                        final_text += block.text
                break

            # Extract tool calls and execute them
            tool_calls = self._extract_tool_calls(response)
            tool_results: List[Dict[str, Any]] = []

            for tc in tool_calls:
                step_start = time.monotonic()
                result = self.mock_executor(tc["name"], tc["input"])
                step_duration = (time.monotonic() - step_start) * 1000

                steps.append(
                    StepResult(
                        step_index=len(steps),
                        tool_name=tc["name"],
                        input_parameters=tc["input"],
                        output=result,
                        duration_ms=round(step_duration, 2),
                    )
                )

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc["id"],
                        "content": json.dumps(result) if not isinstance(result, str) else result,
                    }
                )

            # Send tool results back
            messages.append({"role": "user", "content": tool_results})

            # Also collect any text from the tool-use response
            for block in response.content:
                if block.type == "text":
                    final_text += block.text

        elapsed = (time.monotonic() - start_time) * 1000
        return AgentRunResult(
            test_case_id="",
            input=user_input,
            actual_output=final_text.strip(),
            steps=steps,
            total_tokens=total_tokens,
            total_duration_ms=round(elapsed, 2),
        )

    @staticmethod
    def _to_anthropic_tools(tools: List[ToolDefinition]) -> List[Dict[str, Any]]:
        """Convert internal ToolDefinition to Anthropic API format."""
        return [
            {
                "name": td.name,
                "description": td.description,
                "input_schema": td.parameters,
            }
            for td in tools
        ]

    @staticmethod
    def _extract_tool_calls(response: Any) -> List[Dict[str, Any]]:
        """Extract tool_use blocks from an Anthropic response."""
        calls: List[Dict[str, Any]] = []
        for block in response.content:
            if block.type == "tool_use":
                calls.append(
                    {
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )
        return calls


def _default_mock_executor(tool_name: str, params: Dict[str, Any]) -> Any:
    """Default mock: returns a generic success response."""
    return {
        "status": "success",
        "tool": tool_name,
        "data": {"message": f"Mock response for {tool_name}"},
    }


def build_mock_executor_from_yaml(yaml_path: str | Path) -> MockExecutor:
    """Build a mock executor from a YAML file of pre-defined responses.

    YAML format:
        search_products:
          default:
            results: [{id: "p1", name: "Widget", price: 29.99}]
          by_params:
            - match: {query: "laptop"}
              response: {results: [{id: "p2", name: "Laptop", price: 499}]}
        get_product_details:
          default:
            id: "p1"
            name: "Widget"
            price: 29.99
    """
    path = Path(yaml_path)
    mock_data: Dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def executor(tool_name: str, params: Dict[str, Any]) -> Any:
        tool_mocks = mock_data.get(tool_name, {})
        if not tool_mocks:
            return _default_mock_executor(tool_name, params)

        # Try param-specific matches first
        for match_entry in tool_mocks.get("by_params", []):
            match_criteria = match_entry.get("match", {})
            if all(
                str(params.get(k, "")).lower() == str(v).lower()
                for k, v in match_criteria.items()
            ):
                return match_entry["response"]

        # Fall back to default
        if "default" in tool_mocks:
            return tool_mocks["default"]

        return _default_mock_executor(tool_name, params)

    return executor


class MockAgentRunner:
    """Simulates agent runs by replaying expected workflows from test case specs.

    Used in --mock mode when no Anthropic API key is available. Produces
    deterministic results by executing the expected tool sequence with
    simulated parameters and mock tool outputs.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-5-20250929",
        mock_executor: Optional[MockExecutor] = None,
    ) -> None:
        self.model = model
        self.mock_executor = mock_executor or _default_mock_executor

    def run(
        self,
        system_prompt: str,
        user_input: str,
        tools: List[ToolDefinition],
        expected_steps: Optional[List[Any]] = None,
    ) -> AgentRunResult:
        """Simulate an agent run by replaying expected steps.

        Args:
            system_prompt: System prompt (logged but not used for generation).
            user_input: The user query.
            tools: Tool definitions (for validation).
            expected_steps: List of ExpectedStep from the test case spec.
                           If None, returns an empty run result.

        Returns:
            AgentRunResult with simulated steps matching expected workflow.
        """
        start_time = time.monotonic()
        steps: List[StepResult] = []

        if expected_steps:
            for i, exp_step in enumerate(expected_steps):
                # Use the expected tool and parameters
                tool_name = exp_step.tool
                # Resolve cross-step references to mock values
                params = self._resolve_params(exp_step.params, steps)

                # Execute mock tool
                result = self.mock_executor(tool_name, params)

                steps.append(
                    StepResult(
                        step_index=i,
                        tool_name=tool_name,
                        input_parameters=params,
                        output=result,
                        duration_ms=0.1,
                    )
                )

        elapsed = (time.monotonic() - start_time) * 1000
        return AgentRunResult(
            test_case_id="",
            input=user_input,
            actual_output="Mock response: completed expected workflow.",
            steps=steps,
            total_tokens=0,
            total_duration_ms=round(elapsed, 2),
        )

    @staticmethod
    def _resolve_params(
        params: Dict[str, Any], previous_steps: List[StepResult]
    ) -> Dict[str, Any]:
        """Resolve cross-step references in parameters to actual values.

        Replaces templates like {step1_output[0].id} with values from
        previous step outputs, or a placeholder if not resolvable.
        """
        import re
        resolved: Dict[str, Any] = {}
        ref_pattern = re.compile(r"^\{step(\d+)_output.*\}$")

        for key, value in params.items():
            if isinstance(value, str) and ref_pattern.match(value):
                # Extract step number
                match = ref_pattern.match(value)
                if match:
                    step_idx = int(match.group(1)) - 1  # 0-indexed
                    if 0 <= step_idx < len(previous_steps):
                        # Use a placeholder derived from the step output
                        step_output = previous_steps[step_idx].output
                        if isinstance(step_output, dict):
                            # Try to extract a reasonable value
                            if "results" in step_output and step_output["results"]:
                                resolved[key] = step_output["results"][0].get(
                                    "id", f"mock_{key}"
                                )
                            elif "id" in step_output:
                                resolved[key] = step_output["id"]
                            else:
                                resolved[key] = f"resolved_{key}"
                        else:
                            resolved[key] = f"resolved_{key}"
                    else:
                        resolved[key] = f"resolved_{key}"
                else:
                    resolved[key] = value
            else:
                resolved[key] = value

        return resolved


def load_tools_from_json(json_path: str | Path) -> List[ToolDefinition]:
    """Load tool definitions from a JSON file."""
    path = Path(json_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    tools: List[ToolDefinition] = []
    for item in raw:
        tools.append(
            ToolDefinition(
                name=item["name"],
                description=item["description"],
                parameters=item.get("parameters", {}),
            )
        )
    return tools
