"""
api/main.py
Responsibility: Create and configure the FastAPI application.
"""

import os
from contextlib import asynccontextmanager
from loguru import logger
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.qa import router as qa_router
from api.routes.claims import router as claims_router
from api.routes.admin import router as admin_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup tasks before serving requests."""
    logger.info("🚀 Insurance Claim AI — starting up…")

    # Ensure data directory exists
    os.makedirs("./data", exist_ok=True)

    # Auto-ingest on first boot if vector store is empty
    try:
        from agents.retrieval_agent import get_vector_store_stats
        stats = get_vector_store_stats()
        if stats["total_documents"] == 0:
            logger.info("Vector store empty — running initial ingestion…")
            from agents.data_ingestion_agent import run_ingestion
            run_ingestion()
    except Exception as exc:
        logger.warning(f"Startup ingestion skipped: {exc}")

    # Auto-train model if not present
    try:
        model_path = os.getenv("MODEL_SAVE_PATH", "./data/claim_model.joblib")
        if not os.path.exists(model_path):
            logger.info("No model found — training now…")
            from agents.claim_prediction_agent import train_model
            train_model()
    except Exception as exc:
        logger.warning(f"Startup model training skipped: {exc}")

    logger.success("✅ Startup complete — ready to serve requests.")
    yield
    logger.info("👋 Shutting down…")


def create_app() -> FastAPI:
    """Create and return the configured FastAPI application."""
    app = FastAPI(
        title="Insurance Claim AI",
        description=(
            "AI-driven multilingual QA and claim prediction system. "
            "Uses RAG (ChromaDB + HuggingFace), LangGraph orchestration, "
            "and a local Ollama LLM — no external API keys required."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS — allow Streamlit frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(qa_router)
    app.include_router(claims_router)
    app.include_router(admin_router)

    @app.get("/", tags=["Root"])
    def root():
        return {
            "name": "Insurance Claim AI API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/api/v1/admin/health",
        }

    return app


# ─── Entry point ──────────────────────────────────────────────────────────────

app = create_app()

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    uvicorn.run("api.main:app", host=host, port=port, reload=True)
