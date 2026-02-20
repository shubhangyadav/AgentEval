"""AgentEval Streamlit Dashboard — 5-page experiment analysis tool."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

st.set_page_config(
    page_title="AgentEval Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Resolve results directory
if len(sys.argv) > 1:
    RESULTS_DIR = Path(sys.argv[-1])
else:
    RESULTS_DIR = Path(__file__).parent.parent / "results"


@st.cache_data
def load_all_results() -> Dict[str, Any]:
    """Load all experiment result JSONs from the results directory."""
    results = {}
    if not RESULTS_DIR.exists():
        return results
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        results[data["experiment_id"]] = data
    return results


def main() -> None:
    st.sidebar.title("AgentEval")
    st.sidebar.markdown("*4-Layer Agent Evaluation*")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "Layer Analysis", "Experiment Diff", "Skills Impact", "Test Case Drill-Down"],
    )

    results = load_all_results()

    if not results:
        st.error(f"No result files found in {RESULTS_DIR}")
        return

    if page == "Overview":
        page_overview(results)
    elif page == "Layer Analysis":
        page_layer_analysis(results)
    elif page == "Experiment Diff":
        page_diff(results)
    elif page == "Skills Impact":
        page_skills_impact(results)
    elif page == "Test Case Drill-Down":
        page_drilldown(results)


def page_overview(results: Dict[str, Any]) -> None:
    """Page 1: Experiment comparison table and accuracy trend charts."""
    st.title("Experiment Overview")

    # Comparison table
    import pandas as pd

    rows = []
    for exp_id, data in results.items():
        o = data["overall"]
        rows.append({
            "Experiment": exp_id,
            "Skills": len(data.get("skills_used", [])),
            "L1 (Workflow)": f"{o['layer1_avg'] * 100:.1f}%",
            "L2 (Tool Sel.)": f"{o['layer2_avg'] * 100:.1f}%",
            "L3 (Params)": f"{o['layer3_avg'] * 100:.1f}%",
            "L4 (Cond.)": f"{o['layer4_avg'] * 100:.1f}%",
            "Composite": f"{o['composite_avg'] * 100:.1f}%",
            "Pass Rate": f"{o['pass_rate'] * 100:.1f}%",
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Trend chart
    st.subheader("Accuracy Trend")
    import plotly.graph_objects as go

    fig = go.Figure()
    exp_ids = list(results.keys())
    for layer, color in [("layer1_avg", "#636EFA"), ("layer2_avg", "#EF553B"),
                          ("layer3_avg", "#00CC96"), ("layer4_avg", "#AB63FA"),
                          ("composite_avg", "#FFA15A")]:
        values = [results[e]["overall"][layer] * 100 for e in exp_ids]
        name = layer.replace("_avg", "").upper()
        fig.add_trace(go.Scatter(
            x=exp_ids, y=values, mode="lines+markers", name=name,
            line=dict(color=color),
        ))

    fig.update_layout(
        yaxis_title="Accuracy (%)",
        xaxis_title="Experiment",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Tier breakdown
    st.subheader("Accuracy by Complexity Tier")
    selected = st.selectbox("Select Experiment", list(results.keys()), key="overview_exp")
    data = results[selected]

    tier_rows = []
    for agg in data["tier_aggregates"]:
        l4 = f"{agg['layer4_avg'] * 100:.1f}%" if agg.get("layer4_avg") is not None else "N/A"
        tier_rows.append({
            "Tier": agg["tier"],
            "Count": agg["count"],
            "L1": f"{agg['layer1_avg'] * 100:.1f}%",
            "L2": f"{agg['layer2_avg'] * 100:.1f}%",
            "L3": f"{agg['layer3_avg'] * 100:.1f}%",
            "L4": l4,
            "Composite": f"{agg['composite_avg'] * 100:.1f}%",
        })
    st.dataframe(pd.DataFrame(tier_rows), use_container_width=True, hide_index=True)


def page_layer_analysis(results: Dict[str, Any]) -> None:
    """Page 2: Per-layer analysis with confusion matrix and error breakdowns."""
    st.title("Layer Analysis")

    selected = st.selectbox("Select Experiment", list(results.keys()), key="layer_exp")
    data = results[selected]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Layer 2: Tool Confusion Matrix")
        # Build confusion matrix from all test case results
        import plotly.figure_factory as ff

        tools = ["search_products", "get_product_details", "check_inventory", "add_to_cart", "get_order_status"]
        matrix = [[0] * len(tools) for _ in tools]

        for tr in data["test_results"]:
            for layer in tr["layers"]:
                if layer["layer"] == 2 and layer.get("details"):
                    cm = layer["details"].get("confusion_matrix", {})
                    for exp_tool, actuals in cm.items():
                        if exp_tool in tools:
                            ei = tools.index(exp_tool)
                            for act_tool, count in actuals.items():
                                if act_tool in tools:
                                    ai = tools.index(act_tool)
                                    matrix[ei][ai] += count

        short_names = ["search", "details", "inventory", "cart", "order"]
        import plotly.graph_objects as go
        fig = go.Figure(data=go.Heatmap(
            z=matrix, x=short_names, y=short_names,
            colorscale="Blues", showscale=True,
            text=matrix, texttemplate="%{text}",
        ))
        fig.update_layout(
            xaxis_title="Actual Tool", yaxis_title="Expected Tool",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Layer 3: Parameter Error Breakdown")
        import plotly.graph_objects as go

        missing_total = 0
        wrong_total = 0
        extra_total = 0
        for tr in data["test_results"]:
            for layer in tr["layers"]:
                if layer["layer"] == 3 and layer.get("details"):
                    es = layer["details"].get("error_summary", {})
                    missing_total += es.get("missing", 0)
                    wrong_total += es.get("wrong_value", 0)
                    extra_total += es.get("extra", 0)

        fig = go.Figure(data=[go.Bar(
            x=["Missing", "Wrong Value", "Extra"],
            y=[missing_total, wrong_total, extra_total],
            marker_color=["#EF553B", "#FFA15A", "#636EFA"],
        )])
        fig.update_layout(yaxis_title="Count", height=400)
        st.plotly_chart(fig, use_container_width=True)

    # Layer 4: Branch success rate
    st.subheader("Layer 4: Conditional Branch Success Rate")
    conditional_cases = [
        tr for tr in data["test_results"]
        if tr["complexity"] in ("multi_conditional", "complex_workflow")
    ]
    if conditional_cases:
        import pandas as pd
        l4_rows = []
        for tr in conditional_cases:
            l4 = next((l for l in tr["layers"] if l["layer"] == 4), None)
            if l4:
                l4_rows.append({
                    "Test Case": tr["test_case_id"],
                    "Score": f"{l4['score'] * 100:.1f}%",
                    "Success": "Pass" if l4["success"] else "Fail",
                })
        st.dataframe(pd.DataFrame(l4_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No conditional test cases in this experiment.")


def page_diff(results: Dict[str, Any]) -> None:
    """Page 3: Compare two experiments."""
    st.title("Experiment Diff")

    exp_ids = list(results.keys())
    col1, col2 = st.columns(2)
    with col1:
        baseline_id = st.selectbox("Baseline", exp_ids, index=0)
    with col2:
        candidate_id = st.selectbox("Candidate", exp_ids, index=min(len(exp_ids) - 1, 1))

    if baseline_id == candidate_id:
        st.warning("Select two different experiments to compare.")
        return

    baseline = results[baseline_id]
    candidate = results[candidate_id]

    # Delta table
    import pandas as pd

    rows = []
    for layer_key in ["layer1_avg", "layer2_avg", "layer3_avg", "layer4_avg", "composite_avg"]:
        b_val = baseline["overall"][layer_key]
        c_val = candidate["overall"][layer_key]
        delta = c_val - b_val
        delta_pct = f"{delta * 100:+.1f}%"

        rows.append({
            "Metric": layer_key.replace("_avg", "").upper(),
            "Baseline": f"{b_val * 100:.1f}%",
            "Candidate": f"{c_val * 100:.1f}%",
            "Delta": delta_pct,
            "_delta_raw": delta,
        })

    df = pd.DataFrame(rows)

    def color_delta(val: str) -> str:
        try:
            num = float(val.replace("%", "").replace("+", ""))
            if num > 2:
                return "color: green; font-weight: bold"
            elif num < -2:
                return "color: red; font-weight: bold"
        except ValueError:
            pass
        return ""

    styled = df[["Metric", "Baseline", "Candidate", "Delta"]].style.map(
        color_delta, subset=["Delta"]
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Regression detection
    regressions = []
    improvements = []
    b_by_id = {tr["test_case_id"]: tr for tr in baseline["test_results"]}
    c_by_id = {tr["test_case_id"]: tr for tr in candidate["test_results"]}

    for tc_id in b_by_id:
        if tc_id not in c_by_id:
            continue
        delta = c_by_id[tc_id]["composite_score"] - b_by_id[tc_id]["composite_score"]
        if delta < -0.02:
            regressions.append((tc_id, delta))
        elif delta > 0.02:
            improvements.append((tc_id, delta))

    col1, col2 = st.columns(2)
    with col1:
        if regressions:
            st.error(f"**{len(regressions)} Regression(s)**")
            for tc_id, delta in sorted(regressions, key=lambda x: x[1]):
                st.markdown(f"- `{tc_id}`: **{delta * 100:+.1f}%**")
        else:
            st.success("No regressions detected")

    with col2:
        if improvements:
            st.success(f"**{len(improvements)} Improvement(s)**")
            for tc_id, delta in sorted(improvements, key=lambda x: x[1], reverse=True):
                st.markdown(f"- `{tc_id}`: **{delta * 100:+.1f}%**")

    # Skills change
    b_skills = set(baseline.get("skills_used", []))
    c_skills = set(candidate.get("skills_used", []))
    added = c_skills - b_skills
    removed = b_skills - c_skills
    if added or removed:
        st.subheader("Skills Changes")
        if added:
            st.markdown(f"**Added:** {', '.join(added)}")
        if removed:
            st.markdown(f"**Removed:** {', '.join(removed)}")


def page_skills_impact(results: Dict[str, Any]) -> None:
    """Page 4: Attribute accuracy changes to skills."""
    st.title("Skills Impact Analysis")

    exp_ids = list(results.keys())
    if len(exp_ids) < 2:
        st.info("Need at least 2 experiments to analyze skills impact.")
        return

    import pandas as pd
    import plotly.graph_objects as go

    # Build a table showing layer accuracy vs skills used
    rows = []
    for exp_id, data in results.items():
        skills = data.get("skills_used", [])
        skill_names = [Path(s).stem for s in skills] if skills else ["(none)"]
        o = data["overall"]
        rows.append({
            "Experiment": exp_id,
            "Skills": ", ".join(skill_names),
            "L1": o["layer1_avg"],
            "L2": o["layer2_avg"],
            "L3": o["layer3_avg"],
            "L4": o["layer4_avg"],
            "Composite": o["composite_avg"],
        })

    df = pd.DataFrame(rows)

    # Show impact chart
    fig = go.Figure()
    for col, color in [("L1", "#636EFA"), ("L2", "#EF553B"), ("L3", "#00CC96"),
                        ("L4", "#AB63FA"), ("Composite", "#FFA15A")]:
        fig.add_trace(go.Bar(
            name=col, x=df["Experiment"], y=df[col] * 100,
            marker_color=color,
        ))

    fig.update_layout(
        barmode="group",
        yaxis_title="Accuracy (%)",
        height=500,
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Skills attribution
    st.subheader("Per-Skill Attribution")
    st.markdown("""
    Compare consecutive experiments to see the impact of adding each skill:
    """)

    for i in range(1, len(exp_ids)):
        prev = results[exp_ids[i - 1]]
        curr = results[exp_ids[i]]
        prev_skills = set(prev.get("skills_used", []))
        curr_skills = set(curr.get("skills_used", []))
        added = curr_skills - prev_skills

        if added:
            skill_names = [Path(s).stem for s in added]
            st.markdown(f"**{exp_ids[i-1]} → {exp_ids[i]}**: Added `{', '.join(skill_names)}`")
            deltas = {}
            for layer_key in ["layer1_avg", "layer2_avg", "layer3_avg", "layer4_avg"]:
                d = curr["overall"][layer_key] - prev["overall"][layer_key]
                deltas[layer_key.replace("_avg", "").upper()] = f"{d * 100:+.1f}%"
            st.json(deltas)

    # Recommendation
    st.subheader("Recommendation")
    best = max(results.items(), key=lambda x: x[1]["overall"]["composite_avg"])
    st.success(
        f"Best performing experiment: **{best[0]}** "
        f"(Composite: {best[1]['overall']['composite_avg'] * 100:.1f}%)"
    )


def page_drilldown(results: Dict[str, Any]) -> None:
    """Page 5: Per-test-case detailed results."""
    st.title("Test Case Drill-Down")

    selected = st.selectbox("Select Experiment", list(results.keys()), key="drill_exp")
    data = results[selected]

    # Filter options
    complexities = sorted(set(tr["complexity"] for tr in data["test_results"]))
    filter_complexity = st.multiselect("Filter by Complexity", complexities, default=complexities)

    search = st.text_input("Search by Test Case ID or Query")

    filtered = [
        tr for tr in data["test_results"]
        if tr["complexity"] in filter_complexity
        and (not search or search.lower() in tr["test_case_id"].lower()
             or search.lower() in tr.get("query", "").lower())
    ]

    if not filtered:
        st.info("No test cases match the filter.")
        return

    import pandas as pd

    rows = []
    for tr in filtered:
        layer_scores = {f"L{l['layer']}": f"{l['score'] * 100:.1f}%" for l in tr["layers"]}
        rows.append({
            "ID": tr["test_case_id"],
            "Complexity": tr["complexity"],
            **layer_scores,
            "Composite": f"{tr['composite_score'] * 100:.1f}%",
            "Pass": "Pass" if all(l["success"] for l in tr["layers"]) else "Fail",
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Detail view for selected test case
    st.subheader("Test Case Detail")
    tc_ids = [tr["test_case_id"] for tr in filtered]
    selected_tc = st.selectbox("Select Test Case", tc_ids)

    tr = next(t for t in filtered if t["test_case_id"] == selected_tc)
    st.markdown(f"**Query:** {tr.get('query', 'N/A')}")
    st.markdown(f"**Complexity:** `{tr['complexity']}`")

    for layer in tr["layers"]:
        with st.expander(f"Layer {layer['layer']}: {layer['name']} — {layer['score'] * 100:.1f}%"):
            st.markdown(f"**Score:** {layer['score'] * 100:.1f}%")
            st.markdown(f"**Success:** {'Pass' if layer['success'] else 'Fail'}")
            st.markdown(f"**Reason:** {layer.get('reason', 'N/A')}")
            if layer.get("details"):
                st.json(layer["details"])

    # Agent run details
    with st.expander("Agent Run Details"):
        run = tr.get("agent_run", {})
        st.markdown(f"**Tokens:** {run.get('total_tokens', 'N/A')}")
        st.markdown(f"**Duration:** {run.get('total_duration_ms', 'N/A')}ms")
        if run.get("steps"):
            st.json(run["steps"])

    st.info("Tip: Run Phoenix (`agenteval dashboard --results <dir>`) to visualize full traces.")


if __name__ == "__main__":
    main()
