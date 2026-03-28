"""
api/routes/claims.py
Responsibility: FastAPI CRUD routes for structured insurance claim records.
Each route is a function with a decorator — one action per function.
"""

import uuid
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from loguru import logger

from api.models import ClaimCreateRequest, ClaimResponse
from tools.sql_connector import SQLConnector

router = APIRouter(prefix="/api/v1/claims", tags=["Claims"])

# Module-level connector — reused across requests
_sql: Optional[SQLConnector] = None


def _get_sql() -> SQLConnector:
    global _sql
    if _sql is None:
        _sql = SQLConnector()
    return _sql


@router.get("", response_model=List[ClaimResponse], summary="List all claims")
def list_claims(
    status: Optional[str] = Query(default=None, description="Filter by status: approved | denied | under_review"),
    limit: int = Query(default=50, ge=1, le=200),
) -> List[ClaimResponse]:
    """Return all insurance claims, optionally filtered by status."""
    sql = _get_sql()
    claims = sql.fetch_all_claims(status_filter=status, limit=limit)
    logger.info(f"[GET /claims] Returning {len(claims)} records")
    return [ClaimResponse(**c) for c in claims]


@router.get("/{claim_id}", response_model=ClaimResponse, summary="Get a claim by ID")
def get_claim(claim_id: str) -> ClaimResponse:
    """Fetch a single insurance claim by its claim_id."""
    sql = _get_sql()
    claim = sql.fetch_claim(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail=f"Claim '{claim_id}' not found.")
    return ClaimResponse(**claim)


@router.post("", response_model=ClaimResponse, status_code=201, summary="Create a new claim")
def create_claim(request: ClaimCreateRequest) -> ClaimResponse:
    """Insert a new insurance claim record into the database."""
    sql = _get_sql()

    # Auto-generate claim_id if not provided
    claim_dict = request.model_dump()
    if not claim_dict.get("claim_id"):
        claim_dict["claim_id"] = f"CLM-{uuid.uuid4().hex[:8].upper()}"

    # Verify uniqueness
    existing = sql.fetch_claim(claim_dict["claim_id"])
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Claim '{claim_dict['claim_id']}' already exists.",
        )

    sql.insert_claim(claim_dict)
    logger.info(f"[POST /claims] Created: {claim_dict['claim_id']}")
    return ClaimResponse(**sql.fetch_claim(claim_dict["claim_id"]))


@router.patch("/{claim_id}/status", response_model=dict, summary="Update claim status")
def update_claim_status(claim_id: str, status: str = Query(...)) -> dict:
    """
    Update the status of a claim.
    Valid values: approved | denied | under_review
    """
    valid_statuses = {"approved", "denied", "under_review"}
    if status not in valid_statuses:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid status '{status}'. Must be one of: {valid_statuses}",
        )

    sql = _get_sql()
    success = sql.update_claim_status(claim_id, status)
    if not success:
        raise HTTPException(status_code=404, detail=f"Claim '{claim_id}' not found.")

    logger.info(f"[PATCH /claims/{claim_id}/status] → {status}")
    return {"claim_id": claim_id, "new_status": status, "updated": True}


@router.get("/stats/summary", response_model=dict, summary="Claim statistics")
def get_claim_stats() -> dict:
    """Return aggregate claim statistics from the SQL database."""
    sql = _get_sql()

    rows = sql.execute_raw_query(
        """
        SELECT
            claim_status,
            COUNT(*) as count,
            AVG(claim_amount) as avg_amount,
            MAX(claim_amount) as max_amount,
            MIN(claim_amount) as min_amount
        FROM claims
        GROUP BY claim_status
        """
    )

    total = sql.get_claim_count()

    stats_by_status = {}
    for row in rows:
        stats_by_status[row["claim_status"]] = {
            "count": row["count"],
            "avg_amount": round(row["avg_amount"] or 0, 2),
            "max_amount": round(row["max_amount"] or 0, 2),
            "min_amount": round(row["min_amount"] or 0, 2),
        }

    type_rows = sql.execute_raw_query(
        "SELECT claim_type, COUNT(*) as count FROM claims GROUP BY claim_type"
    )

    return {
        "total_claims": total,
        "by_status": stats_by_status,
        "by_type": {r["claim_type"]: r["count"] for r in type_rows},
    }
