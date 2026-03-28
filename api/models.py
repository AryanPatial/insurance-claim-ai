"""
api/models.py
Responsibility: Define all Pydantic request/response schemas for the FastAPI routes.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─── Shared ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    vector_store_docs: int
    sql_claims: int
    version: str = "1.0.0"


# ─── QA ───────────────────────────────────────────────────────────────────────

class QARequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000, description="User question (any language)")
    use_web_search: bool = Field(default=True, description="Allow web search if vector store results are weak")

    model_config = {"json_schema_extra": {"example": {"query": "How do I file an auto insurance claim?"}}}


class QAResponse(BaseModel):
    query: str
    answer: str
    detected_language: str
    retrieved_document_count: int
    web_search_used: bool
    confidence_score: float
    sources: List[Dict[str, Any]]


# ─── Claim Prediction ─────────────────────────────────────────────────────────

class ClaimPredictionRequest(BaseModel):
    claimant_age: int = Field(..., ge=18, le=100)
    claim_type: str = Field(..., pattern="^(medical|auto|property|life)$")
    claim_amount: float = Field(..., gt=0)
    policy_premium: float = Field(..., gt=0)
    years_insured: int = Field(..., ge=0, le=50)
    num_previous_claims: int = Field(..., ge=0, le=20)
    incident_severity: str = Field(..., pattern="^(minor|moderate|major)$")
    incident_description: Optional[str] = Field(default="", max_length=1000)
    query: Optional[str] = Field(default=None, description="Optional natural language question about this claim")

    model_config = {
        "json_schema_extra": {
            "example": {
                "claimant_age": 35,
                "claim_type": "medical",
                "claim_amount": 4500.0,
                "policy_premium": 1200.0,
                "years_insured": 5,
                "num_previous_claims": 1,
                "incident_severity": "moderate",
                "incident_description": "Emergency appendectomy",
                "query": "Will my medical claim be approved?",
            }
        }
    }


class ClaimPredictionResponse(BaseModel):
    predicted_status: str
    confidence: float
    probabilities: Dict[str, float]
    top_factors: List[str]
    explanation: Optional[str] = None
    answer: Optional[str] = None  # Present if query was also provided


# ─── Claim CRUD ───────────────────────────────────────────────────────────────

class ClaimCreateRequest(BaseModel):
    claim_id: Optional[str] = None
    claimant_name: str
    claimant_age: int = Field(..., ge=18, le=100)
    claim_type: str
    claim_amount: float
    policy_premium: float
    years_insured: int
    num_previous_claims: int
    incident_severity: str
    incident_description: Optional[str] = ""
    claim_status: str = "under_review"


class ClaimResponse(BaseModel):
    id: Optional[int]
    claim_id: str
    claimant_name: Optional[str]
    claimant_age: Optional[int]
    claim_type: Optional[str]
    claim_amount: Optional[float]
    policy_premium: Optional[float]
    years_insured: Optional[int]
    num_previous_claims: Optional[int]
    incident_severity: Optional[str]
    incident_description: Optional[str]
    claim_status: Optional[str]
    created_at: Optional[str]
    updated_at: Optional[str]


# ─── Admin ────────────────────────────────────────────────────────────────────

class IngestionResponse(BaseModel):
    success: bool
    records_processed: Dict[str, int]
    message: str


class ModelTrainResponse(BaseModel):
    success: bool
    accuracy: float
    report: Dict[str, Any]
    message: str
