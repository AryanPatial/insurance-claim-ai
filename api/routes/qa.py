"""
api/routes/qa.py
Responsibility: FastAPI routes for multilingual QA and claim prediction.
Routes are functions with decorators — one function per endpoint.
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from loguru import logger

from api.models import (
    QARequest,
    QAResponse,
    ClaimPredictionRequest,
    ClaimPredictionResponse,
)
from agents.orchestrator import run_pipeline
from agents.claim_prediction_agent import predict_claim
from agents.qa_agent import generate_claim_explanation

router = APIRouter(prefix="/api/v1", tags=["QA & Prediction"])


@router.post("/ask", response_model=QAResponse, summary="Multilingual Insurance Q&A")
def ask_question(request: QARequest) -> QAResponse:
    """
    Answer an insurance question in any supported language.
    Automatically detects language, retrieves context, and responds in the same language.
    """
    logger.info(f"[/ask] Query: '{request.query[:80]}…'")

    state = run_pipeline(query=request.query)

    if state.get("error"):
        raise HTTPException(status_code=500, detail=state["error"])

    answer = state.get("translated_answer") or state.get("answer", "No answer generated.")
    docs = state.get("retrieved_documents", [])
    web = state.get("web_search_results", [])

    sources = [
        {
            "content": d["content"][:200],
            "relevance_score": d.get("relevance_score", 0),
            "metadata": d.get("metadata", {}),
        }
        for d in docs[:3]
    ]

    return QAResponse(
        query=request.query,
        answer=answer,
        detected_language=state.get("detected_language", "en"),
        retrieved_document_count=len(docs),
        web_search_used=len(web) > 0,
        confidence_score=state.get("confidence_score", 0.0),
        sources=sources,
    )


@router.post(
    "/predict",
    response_model=ClaimPredictionResponse,
    summary="Predict Insurance Claim Outcome",
)
def predict_claim_outcome(request: ClaimPredictionRequest) -> ClaimPredictionResponse:
    """
    Predict whether an insurance claim will be approved, denied, or under review.
    Optionally accepts a natural language query to combine prediction with QA.
    """
    logger.info(
        f"[/predict] type={request.claim_type} amount={request.claim_amount} "
        f"severity={request.incident_severity}"
    )

    claim_dict = request.model_dump(exclude={"query"})

    # If there's also a question, run the full pipeline
    if request.query:
        state = run_pipeline(query=request.query, claim_data=claim_dict)
        if state.get("error"):
            raise HTTPException(status_code=500, detail=state["error"])

        prediction = state.get("claim_prediction") or predict_claim(claim_dict)
        answer = state.get("translated_answer") or state.get("answer")
    else:
        prediction = predict_claim(claim_dict)
        answer = None

    # Generate human-readable explanation
    explanation = generate_claim_explanation(claim_dict, prediction)

    return ClaimPredictionResponse(
        predicted_status=prediction["predicted_status"],
        confidence=prediction["confidence"],
        probabilities=prediction["probabilities"],
        top_factors=prediction["top_factors"],
        explanation=explanation,
        answer=answer,
    )
