"""
tools/vector_store.py
Responsibility: Wraps ChromaDB — stores and retrieves insurance documents.
One class = multiple operations sharing the same DB connection and collection.
"""

import os
from typing import List, Dict, Any, Optional
from loguru import logger
import chromadb
from chromadb.config import Settings

from tools.embeddings import get_embeddings

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "insurance_docs")


class VectorStoreClient:
    """Manages a ChromaDB persistent collection for insurance documents."""

    def __init__(
        self,
        collection_name: str = CHROMA_COLLECTION_NAME,
        persist_directory: str = CHROMA_PERSIST_DIR,
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        os.makedirs(persist_directory, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"VectorStoreClient initialised — collection: '{collection_name}', "
            f"docs: {self._collection.count()}"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────────────────────────────────────

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> int:
        """Embed and persist a list of text documents. Returns count added."""
        if not texts:
            return 0

        embeddings = get_embeddings(texts)

        if ids is None:
            existing = self._collection.count()
            ids = [f"doc_{existing + i}" for i in range(len(texts))]

        if metadatas is None:
            metadatas = [{}] * len(texts)

        self._collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info(f"Added {len(texts)} documents to '{self.collection_name}'")
        return len(texts)

    # ──────────────────────────────────────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """Return top-n similar documents with metadata and distances."""
        query_embedding = get_embeddings([query_text])

        kwargs: Dict[str, Any] = {
            "query_embeddings": query_embedding,
            "n_results": min(n_results, max(self._collection.count(), 1)),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        docs = []
        for i, doc in enumerate(results["documents"][0]):
            docs.append(
                {
                    "content": doc,
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    "relevance_score": round(1 - results["distances"][0][i], 4),
                }
            )

        logger.debug(f"Retrieved {len(docs)} docs for query: '{query_text[:60]}…'")
        return docs

    def get_collection_count(self) -> int:
        """Return total number of stored documents."""
        return self._collection.count()

    # ──────────────────────────────────────────────────────────────────────────
    # Maintenance
    # ──────────────────────────────────────────────────────────────────────────

    def reset_collection(self) -> None:
        """Delete and recreate the collection (use with caution)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning(f"Collection '{self.collection_name}' has been reset.")

    def document_exists(self, doc_id: str) -> bool:
        """Check whether a document ID already exists in the collection."""
        result = self._collection.get(ids=[doc_id])
        return len(result["ids"]) > 0
