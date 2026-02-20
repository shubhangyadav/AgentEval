<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/tests-106%20passing-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <a href="https://github.com/confident-ai/deepeval"><img src="https://img.shields.io/badge/built%20on-DeepEval-purple" alt="Built on DeepEval"></a>
</p>

# AgentEval

**Test what your AI agent *does*, not what it *says* — deterministic, 4-layer evaluation for tool-calling workflows. Built on [DeepEval](https://github.com/confident-ai/deepeval). No LLM judges.**

## The Problem

Your agent called `search_products` when it should have called `get_product_details`. The user saw irrelevant results. Your text-based eval said the response was "helpful and accurate."

Text evals don't catch tool misroutes, wrong parameters, or broken conditional logic. By the time you notice, it's in production.

AgentEval decomposes agent behavior into 4 deterministic layers — workflow planning, tool selection, parameter extraction, and conditional logic — so you catch these failures before your users do.

## What Does It Look Like?

**Compare two experiments with `agenteval diff`:**

```
$ agenteval diff results/baseline.json results/full_skills.json

          Experiment Comparison
┌───────────┬──────────────┬────────────────┬─────────┐
│ Metric    │ Baseline     │ Candidate      │ Delta   │
├───────────┼──────────────┼────────────────┼─────────┤
│ LAYER1    │ 84.2%        │ 87.1%          │ +2.9%   │
│ LAYER2    │ 79.0%        │ 89.3%          │ +10.3%  │
│ LAYER3    │ 71.4%        │ 85.0%          │ +13.6%  │
│ LAYER4    │ 88.0%        │ 92.0%          │ +4.0%   │
│ COMPOSITE │ 76.2%        │ 87.1%          │ +10.9%  │
└───────────┴──────────────┴────────────────┴─────────┘

Regressions (0):
  None

Improvements (12):
  + multi_cond_003: +18.5%
  + complex_002:    +15.2%
  + single_007:     +12.0%
  ...
```

**Zero-setup demo (no API key needed):**

```
$ agenteval quickstart

AgentEval Quickstart Demo

This runs everything in mock mode — no API key needed.

Step 1/4: Validating dataset...
  Valid: 40 test cases

Step 2/4: Running baseline experiment (no skills)...
  Done: composite=76.2%

Step 3/4: Running full skills experiment...
  Done: composite=87.1%

Step 4/4: Comparing experiments...
  Layer 2 improved by +10.3%, Layer 3 improved by +13.6%
```

## How It Works: 4 Evaluation Layers

| Layer | Metric | What It Measures | How It Scores |
|-------|--------|-----------------|---------------|
| **L1** | WorkflowPlanningMetric | Did the agent plan the right number of steps in the right order? | `0.5 * count_score + 0.5 * LCS_order_score` |
| **L2** | ToolSelectionMetric | Did the agent select the correct tool at each step? | Wraps DeepEval `ToolCorrectnessMetric` (LCS) + extra-tool penalty + confusion matrix |
| **L3** | ParameterExtractionMetric | Did the agent extract correct parameters for each tool? | Deterministic F1 (precision/recall per step, mean across steps) |
| **L4** | ConditionalLogicMetric | Were if/then conditional branches handled correctly? | `correct_branches / total_branches` |

All 4 layers score deterministically against reference workflows. No LLM judges. No flaky evals.

### Workflow Complexity (Auto-Detected)

| Type | Example | Active Layers |
|------|---------|--------------|
| **Single-step** | "Show me laptops" | L1, L2, L3 |
| **Multi-sequential** | "Find shoes and show details" | L1, L2, L3 |
| **Multi-conditional** | "Check stock, add if available" | L1, L2, L3, L4 |
| **Complex** | "Search, get details, check stock, add if price < $120" | L1, L2, L3, L4 |

## Architecture

```mermaid
graph TB
    subgraph Input
        YAML[YAML Dataset<br/>40 test cases] --> DS[YAMLGoldenDataset]
        SK[Skill .md files] --> SL[SkillsLoader]
        CFG[Experiment Config] --> ER[ExperimentRunner]
    end

    subgraph Execution
        DS --> |auto-derive<br/>expectations| ER
        SL --> |build system<br/>prompt| ER
        ER --> AR[AgentRunner]
        AR --> |Anthropic API<br/>+ mock tools| RES[AgentRunResult]
    end

    subgraph "4-Layer Evaluation"
        RES --> FLE[FourLayerEvaluator]
        FLE --> L1[Layer 1: Workflow Planning<br/>Step count + order via LCS]
        FLE --> L2[Layer 2: Tool Selection<br/>Wraps DeepEval ToolCorrectnessMetric]
        FLE --> L3[Layer 3: Parameter Extraction<br/>Deterministic F1 scoring]
        FLE --> L4[Layer 4: Conditional Logic<br/>Branch execution correctness]
    end

    subgraph Output
        L1 & L2 & L3 & L4 --> JSON[ExperimentResult JSON]
        JSON --> DIFF[ExperimentDiff<br/>Regression detection]
        JSON --> DASH[Streamlit Dashboard<br/>5-page analysis]
        JSON --> CLI[CLI Reports]
    end

    subgraph Observability
        AR -.-> |OpenInference| PH[Arize Phoenix<br/>Trace visualization]
    end

    style L1 fill:#e1f5fe
    style L2 fill:#f3e5f5
    style L3 fill:#e8f5e9
    style L4 fill:#fff3e0
```

## Quick Start

### Install

```bash
pip install -e .               # core framework
pip install -e ".[all]"        # + dashboard, observability, dev tools
```

### Try It Now (No API Key)

```bash
agenteval quickstart
```

Validates 40 test cases, runs baseline vs skills experiments in mock mode, compares them, and shows the improvement. Takes about 5 seconds.

### Going Live

```bash
# 1. Set your API key
export ANTHROPIC_API_KEY=sk-ant-...

# 2. Run baseline (no skills)
agenteval run examples/ecommerce/experiments/baseline.yaml --live -o results/baseline.json

# 3. Run with all skills
agenteval run examples/ecommerce/experiments/full_skills.yaml --live -o results/full_skills.json

# 4. Compare results
agenteval diff results/baseline.json results/full_skills.json

# 5. View trends across all experiments
agenteval trends results/

# 6. Launch interactive dashboard
agenteval dashboard --results results/
```

### Mock vs Live

| Flag | API Key | What Happens |
|------|---------|-------------|
| `--mock` (default) | Not needed | Replays expected workflows with mock tool responses. Instant. |
| `--live` | Required | Calls real Anthropic API. Agent decides tools autonomously. |

## Skills: Prompt Engineering with Quantified Feedback

Skills are markdown files containing domain knowledge. Drop them into your experiment config, and they get injected into the system prompt. Then measure exactly how much they help.

**Without skills** (`baseline.yaml`):
```yaml
id: "baseline"
description: "Baseline - minimal system prompt, no skills"
system_prompt: "prompts/base.txt"
skills: []
dataset: "datasets/ecommerce_40_cases.yaml"
```

**With skills** (`full_skills.yaml`):
```yaml
id: "full_skills"
description: "All three skills enabled"
system_prompt: "prompts/base.txt"
skills:
  - "skills/product_search_skill.md"
  - "skills/intent_classification_skill.md"
  - "skills/parameter_validation_skill.md"
dataset: "datasets/ecommerce_40_cases.yaml"
```

A skill file looks like this (excerpt from `product_search_skill.md`):

```markdown
# Product Search Skill

## When to Use search_products
Use search_products when the user wants to BROWSE or EXPLORE options:
- Keywords: "show me", "find", "search for", "browse", "look for"

## Parameter Extraction Rules

### Brand Recognition
Extract brand as a SEPARATE parameter, never inside query:
  "Nike running shoes" -> {brand: "Nike", query: "running", category: "shoes"}
```

In the reference implementation, adding three skills improved composite accuracy from 76% to 87% (+11%). Use `agenteval diff` to measure the impact of any skill change.

## Dashboard

5-page Streamlit dashboard for deep analysis of experiment results.

```bash
agenteval dashboard --results results/
# Opens at http://127.0.0.1:8501
```

| Page | What It Shows |
|------|--------------|
| **Overview** | Comparison table + accuracy trend line chart across experiments |
| **Layer Analysis** | L2 confusion matrix heatmap, L3 error type breakdown, L4 branch success |
| **Experiment Diff** | Delta table with color-coded regressions and improvements |
| **Skills Impact** | Grouped bar chart + per-skill attribution with layer deltas |
| **Test Case Drill-Down** | Filter by complexity or search, layer-by-layer detail with expandable JSON |

## Observability: OpenTelemetry + Phoenix

Every Anthropic API call is auto-traced via OpenInference. Each test case gets a parent span grouping all its API calls, with attributes like `test_case_id`, `query`, `complexity`, and `expected_steps`. View traces in Arize Phoenix.

```bash
pip install -e ".[observability]"
agenteval phoenix                              # launch Phoenix UI
agenteval run <config.yaml> --live             # traces auto-sent
# View at http://127.0.0.1:6006
```

## Adding Test Cases

You write only the query and expected workflow. The framework auto-derives all 4 layer expectations — you never manually specify what each layer should expect.

**Simple test case:**

```yaml
- id: "my_test"
  query: "Show me blue Nike shoes under $100"
  expected_workflow:
    steps:
      - step: 1
        tool: "search_products"
        params:
          brand: "Nike"
          color: "blue"
          max_price: 100
    conditional_logic: null
```

**Conditional test case:**

```yaml
- id: "conditional_test"
  query: "Check stock and add to cart if available"
  expected_workflow:
    steps:
      - step: 1
        tool: "check_inventory"
        params: { product_name: "Widget" }
      - step: 2
        tool: "add_to_cart"
        params: { product_name: "Widget", quantity: 1 }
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
```

## Why AgentEval?

| | Text-based evals | DeepEval ToolCorrectnessMetric | AgentEval |
|---|---|---|---|
| Evaluates tool calls | No | Yes (name matching) | Yes (4 layers) |
| Parameter accuracy | No | Key intersection + exact equality | F1 with type coercion + cross-step refs |
| Workflow ordering | No | Optional LCS | LCS + step count scoring |
| Conditional logic | No | No | Branch execution correctness |
| LLM judge required | Usually | Optional | Never |
| Prompt/skill impact measurement | No | No | Diff-based with regression detection |
| Confusion matrix | No | No | Per-tool expected vs actual |
| Observability | No | No | Phoenix + OpenTelemetry |

AgentEval wraps DeepEval's `ToolCorrectnessMetric` at Layer 2 and extends it with three additional deterministic layers. If you already use DeepEval, AgentEval is a drop-in enrichment for your tool-calling agent evals.

## Extending to New Domains

The e-commerce example (40 test cases across 5 complexity tiers) is a reference implementation. The framework is domain-agnostic — bring your own tools, test cases, and skills.

1. Define your tools in `tools.json`
2. Write test cases in YAML (query + expected workflow)
3. Create skill `.md` files for your domain
4. Write system prompts
5. Create experiment configs
6. Run experiments and compare

## CLI Reference

```
agenteval quickstart                               # Zero-setup demo (mock mode)
agenteval run <config.yaml> [-o out.json]          # Run experiment (--mock or --live)
agenteval diff <baseline.json> <candidate.json>    # Compare two results
agenteval trends <results_dir/>                    # Show all experiments side by side
agenteval validate <dataset.yaml>                  # Validate test case YAML
agenteval dashboard --results <dir/>               # Launch Streamlit dashboard
agenteval phoenix                                  # Launch Phoenix trace viewer
```

## Project Structure

```
AgentEval/
├── src/agenteval/
│   ├── core/              # agent.py, dataset.py, evaluator.py, experiment.py, models.py, skills.py
│   ├── metrics/           # layer1.py, layer2.py, layer3.py, layer4.py
│   ├── observability/     # Phoenix + OpenInference tracing setup
│   └── cli.py             # Click CLI (run, diff, trends, validate, dashboard, quickstart, phoenix)
├── examples/ecommerce/
│   ├── datasets/          # ecommerce_40_cases.yaml (40 test cases)
│   ├── experiments/       # baseline.yaml, full_skills.yaml
│   ├── prompts/           # base.txt (system prompt)
│   ├── skills/            # 3 skill .md files
│   ├── tools.json         # Tool definitions
│   └── mock_responses.yaml
├── dashboard/             # Streamlit 5-page dashboard (app.py)
├── results/               # Experiment output directory
└── tests/                 # 106 pytest tests
```

## Development

```bash
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=agenteval --cov-report=term-missing
```

## Roadmap

Actively working on:

- **Phoenix-native datasets & evaluation** — Upload test case datasets directly to Arize Phoenix and trigger eval runs from the Phoenix UI, replacing the CLI-only workflow
- **Phoenix-rendered dashboard** — Move the 5-page dashboard from standalone Streamlit into Phoenix's UI so traces, evals, and analytics live in one place
- **Test case management UI** — Visual interface for adding, editing, and organizing test cases instead of hand-editing YAML files
- **Anthropic-native Skills integration** — Migrate from markdown-appended-to-system-prompt to Anthropic's recommended [Skills architecture](https://docs.anthropic.com/en/docs/agents-and-tools/agent-skills/overview) (SKILL.md with YAML frontmatter, progressive disclosure, on-demand loading) for portable, context-efficient skill injection

## License

MIT — [Shubhang Yadav](https://github.com/shubhangyadav)
