"""
api/routes/admin.py
Responsibility: Admin endpoints — data ingestion, model training, system health.
Each route is a function with a decorator.
"""

from fastapi import APIRouter, BackgroundTasks, HTTPException
from loguru import logger

from api.models import IngestionResponse, ModelTrainResponse, HealthResponse
from tools.llm_client import check_ollama_health
from tools.sql_connector import SQLConnector
from agents.retrieval_agent import get_vector_store_stats

router = APIRouter(prefix="/api/v1/admin", tags=["Admin"])


@router.get("/health", response_model=HealthResponse, summary="System health check")
def health_check() -> HealthResponse:
    """Check connectivity for all system components."""
    ollama_ok = check_ollama_health()

    try:
        stats = get_vector_store_stats()
        vector_docs = stats["total_documents"]
    except Exception:
        vector_docs = -1

    try:
        sql = SQLConnector()
        sql_count = sql.get_claim_count()
        sql.close()
    except Exception:
        sql_count = -1

    overall = "healthy" if ollama_ok and vector_docs >= 0 else "degraded"

    logger.info(
        f"Health check — ollama={ollama_ok}, "
        f"vector_docs={vector_docs}, sql_claims={sql_count}"
    )

    return HealthResponse(
        status=overall,
        ollama_available=ollama_ok,
        vector_store_docs=vector_docs,
        sql_claims=sql_count,
    )


@router.post("/ingest", response_model=IngestionResponse, summary="Run data ingestion")
def run_data_ingestion(background_tasks: BackgroundTasks) -> IngestionResponse:
    """
    Seed the vector store, SQL DB, and MongoDB with initial insurance data.
    Safe to run multiple times — existing records are not duplicated.
    """
    from agents.data_ingestion_agent import run_ingestion

    try:
        logger.info("[ADMIN] Starting data ingestion…")
        results = run_ingestion()
        total = sum(results.values())
        return IngestionResponse(
            success=True,
            records_processed=results,
            message=f"Ingestion complete — {total} records processed.",
        )
    except Exception as exc:
        logger.error(f"Ingestion error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/train", response_model=ModelTrainResponse, summary="Train claim prediction model")
def train_prediction_model() -> ModelTrainResponse:
    """
    Train (or retrain) the ML model on synthetic claim data.
    The model is persisted to disk and loaded automatically on the next prediction.
    """
    from agents.claim_prediction_agent import train_model

    try:
        logger.info("[ADMIN] Training claim prediction model…")
        result = train_model()
        return ModelTrainResponse(
            success=True,
            accuracy=result["accuracy"],
            report=result["report"],
            message=f"Model trained successfully. Accuracy: {result['accuracy']:.3f}",
        )
    except Exception as exc:
        logger.error(f"Training error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/vector-store/reset", summary="Reset ChromaDB vector store")
def reset_vector_store() -> dict:
    """
    WARNING: Permanently deletes all documents from the vector store.
    You will need to re-run /admin/ingest afterwards.
    """
    from agents.retrieval_agent import reset_vector_store as do_reset

    do_reset()
    return {"success": True, "message": "Vector store reset. Run /admin/ingest to repopulate."}


@router.get("/vector-store/stats", summary="Vector store statistics")
def vector_store_stats() -> dict:
    """Return metadata about the ChromaDB vector store."""
    return get_vector_store_stats()
