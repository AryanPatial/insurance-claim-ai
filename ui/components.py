"""
ui/components.py
Responsibility: Reusable Streamlit display components.
Functions only — each renders one UI section.
"""

from typing import Any, Dict, List, Optional
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st


# ─── Status badge colours ─────────────────────────────────────────────────────
STATUS_COLOURS = {
    "approved": "#22c55e",
    "denied": "#ef4444",
    "under_review": "#f59e0b",
}

STATUS_ICONS = {
    "approved": "✅",
    "denied": "❌",
    "under_review": "⏳",
}


def render_health_badge(health: Dict[str, Any]) -> None:
    """Render a compact system health indicator in the sidebar."""
    status = health.get("status", "unknown")
    colour = "#22c55e" if status == "healthy" else "#f59e0b" if status == "degraded" else "#ef4444"
    icon = "🟢" if status == "healthy" else "🟡" if status == "degraded" else "🔴"

    st.sidebar.markdown(
        f"""
        <div style='background:{colour}22; border:1px solid {colour};
                    border-radius:8px; padding:10px; margin-bottom:8px;'>
            <b>{icon} System: {status.upper()}</b><br/>
            🤖 Ollama: {"✅" if health.get("ollama_available") else "❌"}<br/>
            📚 Vector Docs: {health.get("vector_store_docs", "?")}<br/>
            🗄️ SQL Claims: {health.get("sql_claims", "?")}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_answer_card(response: Dict[str, Any]) -> None:
    """Render a QA answer with metadata and source references."""
    answer = response.get("answer", "No answer returned.")
    lang = response.get("detected_language", "en")
    doc_count = response.get("retrieved_document_count", 0)
    web_used = response.get("web_search_used", False)
    confidence = response.get("confidence_score", 0.0)
    sources = response.get("sources", [])

    st.markdown(
        f"""
        <div style='background:#1e293b; border-left:4px solid #3b82f6;
                    padding:16px; border-radius:8px; margin:12px 0;'>
            <p style='color:#94a3b8; font-size:12px; margin:0 0 8px;'>
                🌐 Language: <b>{lang}</b> &nbsp;|&nbsp;
                📄 Docs retrieved: <b>{doc_count}</b> &nbsp;|&nbsp;
                🔍 Web search: <b>{"Yes" if web_used else "No"}</b> &nbsp;|&nbsp;
                🎯 Confidence: <b>{confidence:.0%}</b>
            </p>
            <div style='color:#e2e8f0; line-height:1.7;'>{answer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if sources:
        with st.expander(f"📚 {len(sources)} Source(s) used"):
            for i, src in enumerate(sources, 1):
                st.markdown(
                    f"**[{i}]** _{src.get('metadata', {}).get('category', 'General')}_  "
                    f"— Relevance: {src.get('relevance_score', 0):.2f}"
                )
                st.caption(src.get("content", "")[:200] + "…")


def render_prediction_card(prediction: Dict[str, Any]) -> None:
    """Render a claim prediction result with probability breakdown."""
    status = prediction.get("predicted_status", "unknown")
    confidence = prediction.get("confidence", 0.0)
    probabilities = prediction.get("probabilities", {})
    top_factors = prediction.get("top_factors", [])
    explanation = prediction.get("explanation", "")

    colour = STATUS_COLOURS.get(status, "#6b7280")
    icon = STATUS_ICONS.get(status, "❓")

    # Main prediction banner
    st.markdown(
        f"""
        <div style='background:{colour}22; border:2px solid {colour};
                    border-radius:12px; padding:20px; text-align:center; margin:12px 0;'>
            <div style='font-size:48px;'>{icon}</div>
            <div style='font-size:28px; font-weight:bold; color:{colour};'>
                {status.replace("_", " ").upper()}
            </div>
            <div style='color:#94a3b8; margin-top:4px;'>
                Confidence: <b style='color:{colour};'>{confidence:.1%}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        # Probability bar chart
        if probabilities:
            fig = go.Figure(
                go.Bar(
                    x=list(probabilities.values()),
                    y=[s.replace("_", " ").title() for s in probabilities.keys()],
                    orientation="h",
                    marker_color=[STATUS_COLOURS.get(s, "#6b7280") for s in probabilities],
                    text=[f"{v:.1%}" for v in probabilities.values()],
                    textposition="outside",
                )
            )
            fig.update_layout(
                title="Class Probabilities",
                xaxis=dict(range=[0, 1], tickformat=".0%"),
                height=220,
                margin=dict(l=10, r=10, t=40, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Top factors
        st.markdown("**🔑 Key Decision Factors**")
        for i, factor in enumerate(top_factors, 1):
            st.markdown(f"{i}. `{factor.replace('_', ' ')}`")

        if explanation:
            st.markdown("---")
            st.markdown("**💬 Explanation**")
            st.info(explanation)


def render_claims_table(claims: List[Dict[str, Any]]) -> None:
    """Render the claims list as a styled interactive table."""
    if not claims:
        st.warning("No claims found.")
        return

    import pandas as pd

    df = pd.DataFrame(claims)[
        ["claim_id", "claimant_name", "claim_type", "claim_amount",
         "incident_severity", "claim_status", "created_at"]
    ]

    # Add status emoji column
    df["Status"] = df["claim_status"].map(
        lambda s: f"{STATUS_ICONS.get(s, '❓')} {s.replace('_', ' ').title()}"
    )
    df["Amount"] = df["claim_amount"].map(lambda x: f"${x:,.0f}")

    display = df[["claim_id", "claimant_name", "claim_type", "Amount",
                  "incident_severity", "Status"]].rename(
        columns={
            "claim_id": "Claim ID",
            "claimant_name": "Claimant",
            "claim_type": "Type",
            "incident_severity": "Severity",
        }
    )
    st.dataframe(display, use_container_width=True, hide_index=True)


def render_stats_charts(stats: Dict[str, Any]) -> None:
    """Render claim statistics as Plotly charts."""
    by_status = stats.get("by_status", {})
    by_type = stats.get("by_type", {})

    col1, col2 = st.columns(2)

    with col1:
        if by_status:
            labels = [s.replace("_", " ").title() for s in by_status]
            values = [v["count"] for v in by_status.values()]
            colours = [STATUS_COLOURS.get(s, "#6b7280") for s in by_status]

            fig = go.Figure(
                go.Pie(
                    labels=labels,
                    values=values,
                    marker=dict(colors=colours),
                    hole=0.45,
                )
            )
            fig.update_layout(
                title="Claims by Status",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                height=300,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if by_type:
            fig = px.bar(
                x=list(by_type.keys()),
                y=list(by_type.values()),
                labels={"x": "Claim Type", "y": "Count"},
                title="Claims by Type",
                color=list(by_type.values()),
                color_continuous_scale="Blues",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                height=300,
                showlegend=False,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

    # Avg amount cards
    if by_status:
        st.markdown("#### 💰 Average Claim Amount by Status")
        cols = st.columns(len(by_status))
        for col, (status, data) in zip(cols, by_status.items()):
            col.metric(
                label=f"{STATUS_ICONS.get(status, '')} {status.replace('_', ' ').title()}",
                value=f"${data.get('avg_amount', 0):,.0f}",
            )
