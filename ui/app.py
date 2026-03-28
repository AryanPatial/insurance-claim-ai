"""
ui/app.py
Responsibility: Streamlit multi-page frontend for the Insurance Claim AI system.
All data access goes through ui/api_client.py — never imports agents or tools directly.
"""

import streamlit as st

from ui.api_client import (
    ask_question,
    predict_claim,
    list_claims,
    get_claim_stats,
    get_health,
    run_ingestion,
    train_model,
)
from ui.components import (
    render_health_badge,
    render_answer_card,
    render_prediction_card,
    render_claims_table,
    render_stats_charts,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Insurance Claim AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Global dark theme tweaks
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] { background-color: #0f172a; }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        color: white; border: none; border-radius: 8px;
        font-weight: 600; padding: 10px 20px;
    }
    .stButton > button:hover { opacity: 0.9; }
    h1, h2, h3 { color: #e2e8f0; }
    .stMetric label { color: #94a3b8 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🛡️ Insurance Claim AI")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        options=["💬 Multilingual Q&A", "🔮 Claim Prediction", "📋 Claims Dashboard", "⚙️ Admin"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Live health status
    health = get_health()
    render_health_badge(health)

    st.markdown(
        "<p style='color:#475569; font-size:11px;'>"
        "Powered by LangGraph · Ollama llama3.1:8b · ChromaDB · HuggingFace"
        "</p>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Page: Multilingual Q&A
# ─────────────────────────────────────────────────────────────────────────────

if page == "💬 Multilingual Q&A":
    st.title("💬 Multilingual Insurance Q&A")
    st.markdown(
        "Ask any insurance question in **any language**. "
        "The system will detect your language, retrieve relevant policy documents, "
        "and reply in the same language."
    )

    # Example queries
    with st.expander("💡 Try an example question"):
        examples = [
            "How do I file a medical insurance claim?",
            "¿Qué documentos necesito para una reclamación de automóvil?",
            "Comment faire appel si ma réclamation est refusée?",
            "What happens if I have 5 previous claims?",
            "How long does the claims review process take?",
        ]
        for ex in examples:
            if st.button(ex, key=f"ex_{ex[:20]}"):
                st.session_state["qa_query"] = ex

    query = st.text_area(
        "Your question",
        value=st.session_state.get("qa_query", ""),
        placeholder="Type your insurance question here… (any language supported)",
        height=100,
    )

    if st.button("🔍 Ask", disabled=not query.strip()):
        with st.spinner("Thinking… retrieving documents and generating answer…"):
            response = ask_question(query)

        if "error" in response:
            st.error(f"❌ {response['error']}")
        else:
            st.success("Answer generated!")
            render_answer_card(response)

            # Store in session history
            if "qa_history" not in st.session_state:
                st.session_state["qa_history"] = []
            st.session_state["qa_history"].insert(
                0, {"q": query, "a": response.get("answer", "")}
            )

    # Conversation history
    if st.session_state.get("qa_history"):
        st.markdown("---")
        st.markdown("#### 🕘 Recent Questions")
        for item in st.session_state["qa_history"][:5]:
            with st.expander(f"Q: {item['q'][:70]}…"):
                st.markdown(item["a"])


# ─────────────────────────────────────────────────────────────────────────────
# Page: Claim Prediction
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🔮 Claim Prediction":
    st.title("🔮 Claim Outcome Prediction")
    st.markdown(
        "Enter claim details to predict whether the claim will be **approved**, "
        "**denied**, or placed **under review**, with confidence scores and key factors."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Claimant Details")
            claimant_age = st.slider("Claimant Age", 18, 90, 35)
            claim_type = st.selectbox(
                "Claim Type", ["medical", "auto", "property", "life"]
            )
            incident_severity = st.selectbox(
                "Incident Severity", ["minor", "moderate", "major"]
            )

        with col2:
            st.subheader("Financial Details")
            claim_amount = st.number_input(
                "Claim Amount ($)", min_value=100.0, max_value=1_000_000.0,
                value=5000.0, step=100.0
            )
            policy_premium = st.number_input(
                "Annual Policy Premium ($)", min_value=100.0, max_value=50_000.0,
                value=1200.0, step=50.0
            )
            years_insured = st.slider("Years Insured", 0, 40, 3)
            num_previous_claims = st.slider("Number of Previous Claims", 0, 15, 0)

        incident_description = st.text_area(
            "Incident Description (optional)",
            placeholder="Briefly describe the incident…",
            height=80,
        )
        query = st.text_input(
            "Ask a question about this claim (optional)",
            placeholder="e.g. Will this claim be approved? What are my chances?",
        )

        submitted = st.form_submit_button("🔮 Predict Outcome")

    if submitted:
        claim_data = {
            "claimant_age": claimant_age,
            "claim_type": claim_type,
            "incident_severity": incident_severity,
            "claim_amount": claim_amount,
            "policy_premium": policy_premium,
            "years_insured": years_insured,
            "num_previous_claims": num_previous_claims,
            "incident_description": incident_description,
        }
        if query:
            claim_data["query"] = query

        with st.spinner("Running ML prediction and generating explanation…"):
            result = predict_claim(claim_data)

        if "error" in result:
            st.error(f"❌ {result['error']}")
        else:
            render_prediction_card(result)

            if result.get("answer"):
                st.markdown("---")
                st.markdown("#### 💬 Answer to Your Question")
                st.info(result["answer"])

    # Live risk preview
    st.markdown("---")
    with st.expander("📊 Risk Calculator (live preview)"):
        ratio = 0
        try:
            ratio = claim_amount / max(policy_premium, 1)
        except Exception:
            pass

        risk_level = "🟢 Low" if ratio < 5 else "🟡 Medium" if ratio < 15 else "🔴 High"
        st.metric("Claim-to-Premium Ratio", f"{ratio:.1f}×", help="Ratios above 15× increase denial risk")
        st.markdown(f"**Risk Level:** {risk_level}")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Claims Dashboard
# ─────────────────────────────────────────────────────────────────────────────

elif page == "📋 Claims Dashboard":
    st.title("📋 Claims Dashboard")

    # Stats
    stats = get_claim_stats()
    if "error" not in stats:
        total = stats.get("total_claims", 0)
        by_status = stats.get("by_status", {})

        # KPI row
        cols = st.columns(4)
        cols[0].metric("Total Claims", total)
        cols[1].metric("Approved", by_status.get("approved", {}).get("count", 0))
        cols[2].metric("Under Review", by_status.get("under_review", {}).get("count", 0))
        cols[3].metric("Denied", by_status.get("denied", {}).get("count", 0))

        st.markdown("---")
        render_stats_charts(stats)
    else:
        st.error(f"Could not load statistics: {stats['error']}")

    st.markdown("---")
    st.subheader("📄 All Claims")

    # Filters
    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        status_filter = st.selectbox(
            "Filter by status",
            ["All", "approved", "denied", "under_review"],
        )
    with filter_col2:
        limit = st.number_input("Max rows", 10, 200, 50)

    status_param = None if status_filter == "All" else status_filter
    claims = list_claims(status=status_param, limit=limit)

    if isinstance(claims, dict) and "error" in claims:
        st.error(f"Could not load claims: {claims['error']}")
    else:
        render_claims_table(claims)


# ─────────────────────────────────────────────────────────────────────────────
# Page: Admin
# ─────────────────────────────────────────────────────────────────────────────

elif page == "⚙️ Admin":
    st.title("⚙️ Admin Panel")
    st.markdown("Manage data ingestion, model training, and system diagnostics.")

    # Health details
    st.subheader("🩺 System Health")
    health = get_health()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status", health.get("status", "?").upper())
    col2.metric("Ollama", "✅ Online" if health.get("ollama_available") else "❌ Offline")
    col3.metric("Vector Docs", health.get("vector_store_docs", "?"))
    col4.metric("SQL Claims", health.get("sql_claims", "?"))

    if not health.get("ollama_available"):
        st.warning(
            "⚠️ Ollama is not running. Start it with:\n"
            "```bash\nollama serve\nollama pull llama3.1:8b\n```"
        )

    st.markdown("---")

    # Data Ingestion
    st.subheader("📥 Data Ingestion")
    st.markdown(
        "Seeds the vector store, SQL database, and MongoDB with insurance knowledge "
        "and synthetic claim records. Safe to run multiple times — no duplicates created."
    )
    if st.button("▶️ Run Ingestion"):
        with st.spinner("Ingesting data across all sources…"):
            result = run_ingestion()
        if "error" in result:
            st.error(f"Ingestion failed: {result['error']}")
        elif result.get("success"):
            st.success("✅ Ingestion complete!")
            records = result.get("records_processed", {})
            st.json(records)
        else:
            st.error(str(result))

    st.markdown("---")

    # Model Training
    st.subheader("🧠 Model Training")
    st.markdown(
        "Train the RandomForest claim prediction model on synthetic data. "
        "The model is saved to disk and loaded automatically on next prediction."
    )
    if st.button("🏋️ Train Model"):
        with st.spinner("Training ML model… this may take a moment…"):
            result = train_model()
        if "error" in result:
            st.error(f"Training failed: {result['error']}")
        elif result.get("success"):
            st.success(f"✅ Model trained! Accuracy: {result.get('accuracy', 0):.3f}")
            with st.expander("📊 Full Classification Report"):
                st.json(result.get("report", {}))
        else:
            st.error(str(result))

    st.markdown("---")

    # API links
    st.subheader("🔗 Quick Links")
    col1, col2 = st.columns(2)
    col1.markdown("- [📖 Swagger UI](http://localhost:8000/docs)")
    col1.markdown("- [📘 ReDoc](http://localhost:8000/redoc)")
    col2.markdown("- [🩺 Health Check](http://localhost:8000/api/v1/admin/health)")
    col2.markdown("- [📊 Claims Stats](http://localhost:8000/api/v1/claims/stats/summary)")
