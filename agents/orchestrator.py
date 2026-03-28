"""
agents/orchestrator.py
Responsibility: LangGraph StateGraph that routes queries through the full pipeline.
Each node is a function that receives state and returns ONLY what changed.
State is a TypedDict — shared data across all nodes.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict
from loguru import logger

from langgraph.graph import StateGraph, END

from tools.translator import detect_language, translate_text
from tools.web_search import search_web, format_search_results


# ─────────────────────────────────────────────────────────────────────────────
# State definition — TypedDict because it's shared data, not logic
# ─────────────────────────────────────────────────────────────────────────────

class ClaimQAState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────────
    query: str
    claim_data: Optional[Dict[str, Any]]

    # ── Language processing ────────────────────────────────────────────────
    detected_language: str
    translated_query: str

    # ── Routing ────────────────────────────────────────────────────────────
    intent: str  # "qa" | "claim_prediction" | "both"

    # ── Retrieval ──────────────────────────────────────────────────────────
    retrieved_documents: List[Dict[str, Any]]
    web_search_results: List[Dict[str, Any]]
    needs_web_search: bool

    # ── Claim prediction ───────────────────────────────────────────────────
    claim_prediction: Optional[Dict[str, Any]]

    # ── Answer generation ──────────────────────────────────────────────────
    answer: str
    translated_answer: str
    confidence_score: float

    # ── Error handling ─────────────────────────────────────────────────────
    error: Optional[str]


# ─────────────────────────────────────────────────────────────────────────────
# Node functions — each takes state, returns ONLY what changed
# ─────────────────────────────────────────────────────────────────────────────

def detect_language_node(state: ClaimQAState) -> Dict[str, Any]:
    """Detect language of the user query."""
    lang = detect_language(state["query"])
    logger.info(f"[ORCHESTRATOR] Language detected: {lang}")
    return {"detected_language": lang}


def translate_query_node(state: ClaimQAState) -> Dict[str, Any]:
    """Translate non-English queries to English for downstream processing."""
    lang = state["detected_language"]
    if lang == "en":
        return {"translated_query": state["query"]}

    translated = translate_text(state["query"], source_lang=lang, target_lang="en")
    logger.info(f"[ORCHESTRATOR] Query translated: {state['query'][:40]}… → {translated[:40]}…")
    return {"translated_query": translated}


def route_intent_node(state: ClaimQAState) -> Dict[str, Any]:
    """
    Determine user intent from the translated query.
    Returns 'claim_prediction', 'qa', or 'both'.
    """
    query = state.get("translated_query", state["query"]).lower()
    claim_data = state.get("claim_data")

    claim_keywords = {
        "predict", "approve", "denied", "status", "classify",
        "will my claim", "is my claim", "claim outcome",
    }

    is_claim = claim_data is not None or any(kw in query for kw in claim_keywords)
    is_qa = not is_claim or "?" in state["query"]

    if is_claim and not is_qa:
        intent = "claim_prediction"
    elif is_claim and is_qa:
        intent = "both"
    else:
        intent = "qa"

    logger.info(f"[ORCHESTRATOR] Intent: {intent}")
    return {"intent": intent}


def retrieve_documents_node(state: ClaimQAState) -> Dict[str, Any]:
    """Retrieve relevant documents from ChromaDB vector store."""
    from agents.retrieval_agent import retrieve_documents

    query = state.get("translated_query", state["query"])
    docs = retrieve_documents(query, n_results=5)
    logger.info(f"[ORCHESTRATOR] Retrieved {len(docs)} documents")
    return {
        "retrieved_documents": docs,
        "needs_web_search": len(docs) == 0 or (docs and docs[0]["relevance_score"] < 0.4),
    }


def web_search_node(state: ClaimQAState) -> Dict[str, Any]:
    """Perform a web search when vector store results are insufficient."""
    query = state.get("translated_query", state["query"])
    results = search_web(f"insurance {query}", max_results=3)
    logger.info(f"[ORCHESTRATOR] Web search returned {len(results)} results")
    return {"web_search_results": results}


def predict_claim_node(state: ClaimQAState) -> Dict[str, Any]:
    """Run the ML claim prediction agent."""
    from agents.claim_prediction_agent import predict_claim

    claim_data = state.get("claim_data") or {}
    prediction = predict_claim(claim_data)
    logger.info(f"[ORCHESTRATOR] Claim prediction: {prediction.get('predicted_status')}")
    return {
        "claim_prediction": prediction,
        "confidence_score": prediction.get("confidence", 0.0),
    }


def generate_answer_node(state: ClaimQAState) -> Dict[str, Any]:
    """Generate the final answer using the QA agent."""
    from agents.qa_agent import generate_answer

    query = state.get("translated_query", state["query"])
    docs = state.get("retrieved_documents", [])
    web_results = state.get("web_search_results", [])
    prediction = state.get("claim_prediction")
    intent = state.get("intent", "qa")

    # Build augmented context
    context_parts = []
    if docs:
        context_parts.append("=== Policy & Document Knowledge ===")
        for d in docs[:4]:
            context_parts.append(d["content"])

    if web_results:
        context_parts.append("=== Latest Web Information ===")
        context_parts.append(format_search_results(web_results))

    if prediction and intent in ("claim_prediction", "both"):
        context_parts.append("=== Claim Prediction Result ===")
        context_parts.append(
            f"Predicted status: {prediction.get('predicted_status')}\n"
            f"Confidence: {prediction.get('confidence', 0):.0%}\n"
            f"Key factors: {', '.join(prediction.get('top_factors', []))}"
        )

    context = "\n\n".join(context_parts)
    answer = generate_answer(query, context, language="en")
    logger.info(f"[ORCHESTRATOR] Answer generated ({len(answer)} chars)")
    return {"answer": answer}


def translate_answer_node(state: ClaimQAState) -> Dict[str, Any]:
    """Translate the answer back to the user's original language."""
    lang = state.get("detected_language", "en")
    answer = state.get("answer", "")

    if lang == "en":
        return {"translated_answer": answer}

    translated = translate_text(answer, source_lang="en", target_lang=lang)
    logger.info(f"[ORCHESTRATOR] Answer translated back to: {lang}")
    return {"translated_answer": translated}


# ─────────────────────────────────────────────────────────────────────────────
# Conditional routing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _needs_web_search(state: ClaimQAState) -> str:
    return "web_search" if state.get("needs_web_search") else "generate_answer"


def _route_by_intent(state: ClaimQAState) -> str:
    intent = state.get("intent", "qa")
    if intent == "claim_prediction":
        return "predict_claim"
    return "retrieve_documents"


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────

def build_graph():
    """Build and compile the LangGraph StateGraph."""
    graph = StateGraph(ClaimQAState)

    # Register nodes
    graph.add_node("detect_language", detect_language_node)
    graph.add_node("translate_query", translate_query_node)
    graph.add_node("route_intent", route_intent_node)
    graph.add_node("retrieve_documents", retrieve_documents_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("predict_claim", predict_claim_node)
    graph.add_node("generate_answer", generate_answer_node)
    graph.add_node("translate_answer", translate_answer_node)

    # Entry point
    graph.set_entry_point("detect_language")

    # Linear pre-processing
    graph.add_edge("detect_language", "translate_query")
    graph.add_edge("translate_query", "route_intent")

    # Intent-based routing
    graph.add_conditional_edges(
        "route_intent",
        _route_by_intent,
        {
            "retrieve_documents": "retrieve_documents",
            "predict_claim": "predict_claim",
        },
    )

    # Retrieval → optional web search
    graph.add_conditional_edges(
        "retrieve_documents",
        _needs_web_search,
        {
            "web_search": "web_search",
            "generate_answer": "generate_answer",
        },
    )

    # Claim prediction path also generates an answer
    graph.add_edge("predict_claim", "generate_answer")
    graph.add_edge("web_search", "generate_answer")
    graph.add_edge("generate_answer", "translate_answer")
    graph.add_edge("translate_answer", END)

    return graph.compile()


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point — called by API and UI
# ─────────────────────────────────────────────────────────────────────────────

# Module-level compiled graph (built once)
_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_pipeline(
    query: str,
    claim_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Main orchestrator function — run the full pipeline for a user query.
    Returns the final state dict.
    """
    initial_state: ClaimQAState = {
        "query": query,
        "claim_data": claim_data,
        "detected_language": "en",
        "translated_query": query,
        "intent": "qa",
        "retrieved_documents": [],
        "web_search_results": [],
        "needs_web_search": False,
        "claim_prediction": None,
        "answer": "",
        "translated_answer": "",
        "confidence_score": 0.0,
        "error": None,
    }

    try:
        graph = _get_graph()
        final_state = graph.invoke(initial_state)
        logger.success(f"Pipeline complete for query: '{query[:60]}…'")
        return final_state
    except Exception as exc:
        logger.error(f"Pipeline error: {exc}")
        return {**initial_state, "error": str(exc), "translated_answer": f"Error: {exc}"}
