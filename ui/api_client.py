"""
ui/api_client.py
Responsibility: All HTTP calls from Streamlit to the FastAPI backend.
Functions only — each wraps exactly one API endpoint call.
Tools are NEVER imported directly in the UI; everything goes through the API.
"""

from typing import Any, Dict, List, Optional
import httpx
from loguru import logger

API_BASE = "http://localhost:8000/api/v1"
TIMEOUT = 120.0  # seconds — LLM inference can be slow


def _get(endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
    """Perform a GET request; return parsed JSON or an error dict."""
    try:
        resp = httpx.get(f"{API_BASE}{endpoint}", params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        return {"error": "Cannot reach the API server. Is it running on port 8000?"}
    except httpx.HTTPStatusError as exc:
        return {"error": f"API error {exc.response.status_code}: {exc.response.text}"}
    except Exception as exc:
        return {"error": str(exc)}


def _post(endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Perform a POST request; return parsed JSON or an error dict."""
    try:
        resp = httpx.post(f"{API_BASE}{endpoint}", json=payload, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        return {"error": "Cannot reach the API server. Is it running on port 8000?"}
    except httpx.HTTPStatusError as exc:
        return {"error": f"API error {exc.response.status_code}: {exc.response.text}"}
    except Exception as exc:
        return {"error": str(exc)}


# ─── Public API client functions ──────────────────────────────────────────────

def ask_question(query: str) -> Dict[str, Any]:
    """Send a multilingual question to the QA endpoint."""
    return _post("/ask", {"query": query})


def predict_claim(claim_data: Dict[str, Any]) -> Dict[str, Any]:
    """Submit claim data for ML prediction."""
    return _post("/predict", claim_data)


def predict_claim_with_question(claim_data: Dict[str, Any], query: str) -> Dict[str, Any]:
    """Submit claim data + a natural language question."""
    return _post("/predict", {**claim_data, "query": query})


def list_claims(status: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """Fetch all claims from the database."""
    params = {"limit": limit}
    if status:
        params["status"] = status
    result = _get("/claims", params=params)
    if isinstance(result, list):
        return result
    return []


def get_claim(claim_id: str) -> Dict[str, Any]:
    """Fetch a single claim by ID."""
    return _get(f"/claims/{claim_id}")


def get_claim_stats() -> Dict[str, Any]:
    """Fetch aggregate claim statistics."""
    return _get("/claims/stats/summary")


def get_health() -> Dict[str, Any]:
    """Check system health."""
    try:
        resp = httpx.get("http://localhost:8000/api/v1/admin/health", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {
            "status": "unreachable",
            "ollama_available": False,
            "vector_store_docs": -1,
            "sql_claims": -1,
        }


def run_ingestion() -> Dict[str, Any]:
    """Trigger data ingestion via the admin endpoint."""
    return _post("/admin/ingest", {})


def train_model() -> Dict[str, Any]:
    """Trigger model training via the admin endpoint."""
    return _post("/admin/train", {})
