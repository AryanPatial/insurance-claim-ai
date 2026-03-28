"""
agents/retrieval_agent.py
Responsibility: Retrieve relevant documents from ChromaDB; ingest new documents.
Main functions: retrieve_documents(), ingest_documents() — called by orchestrator and ingestion agent.
"""

from typing import Any, Dict, List, Optional
from loguru import logger

from tools.vector_store import VectorStoreClient

# Module-level singleton to avoid re-initialising ChromaDB on every call
_store: Optional[VectorStoreClient] = None


def _get_store() -> VectorStoreClient:
    global _store
    if _store is None:
        _store = VectorStoreClient()
    return _store


# ─────────────────────────────────────────────────────────────────────────────
# Main functions
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_documents(
    query: str,
    n_results: int = 5,
    doc_type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve the most semantically relevant documents for a query.
    Main function called by the orchestrator.

    Args:
        query:           The search query (in English)
        n_results:       Maximum number of documents to return
        doc_type_filter: Optional — filter by metadata 'doc_type' field

    Returns:
        List of dicts: {content, metadata, distance, relevance_score}
    """
    store = _get_store()

    if store.get_collection_count() == 0:
        logger.warning("Vector store is empty — no documents to retrieve. Run data ingestion first.")
        return []

    where_filter = {"doc_type": doc_type_filter} if doc_type_filter else None
    docs = store.query(query_text=query, n_results=n_results, where=where_filter)

    logger.info(f"Retrieved {len(docs)} docs for: '{query[:60]}…'")
    return docs


def ingest_documents(
    texts: List[str],
    metadatas: Optional[List[Dict[str, Any]]] = None,
    ids: Optional[List[str]] = None,
) -> int:
    """
    Embed and store documents in ChromaDB.
    Called by the data ingestion agent.

    Returns:
        Number of documents successfully added.
    """
    store = _get_store()
    count = store.add_documents(texts=texts, metadatas=metadatas, ids=ids)
    logger.info(f"Ingested {count} documents into vector store")
    return count


def get_vector_store_stats() -> Dict[str, Any]:
    """Return statistics about the current vector store state."""
    store = _get_store()
    return {
        "total_documents": store.get_collection_count(),
        "collection_name": store.collection_name,
        "persist_directory": store.persist_directory,
    }


def reset_vector_store() -> None:
    """Clear all documents from the vector store (destructive)."""
    store = _get_store()
    store.reset_collection()
    logger.warning("Vector store has been reset — all documents deleted.")
