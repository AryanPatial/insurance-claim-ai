"""
tools/mongo_connector.py
Responsibility: Manage unstructured insurance notes / documents in MongoDB.
Class — multiple methods share the same MongoClient connection.
"""

import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "insurance_db")


class MongoConnector:
    """
    Provides access to MongoDB for unstructured claim notes,
    adjuster comments, and policy documents.
    Falls back gracefully if MongoDB is unavailable (returns empty results).
    """

    def __init__(self, uri: str = MONGO_URI, db_name: str = MONGO_DB_NAME):
        self._uri = uri
        self._db_name = db_name
        self._client = None
        self._db = None
        self._available = False
        self._connect()

    def _connect(self) -> None:
        try:
            from pymongo import MongoClient
            from pymongo.errors import ConnectionFailure

            self._client = MongoClient(self._uri, serverSelectionTimeoutMS=3000)
            self._client.admin.command("ping")
            self._db = self._client[self._db_name]
            self._available = True
            logger.info(f"MongoConnector connected — db: {self._db_name}")
        except Exception as exc:
            logger.warning(
                f"MongoDB unavailable ({exc}). "
                "NoSQL operations will return empty results. "
                "Start MongoDB or set MONGO_URI to enable it."
            )
            self._available = False

    # ──────────────────────────────────────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────────────────────────────────────

    def insert_document(
        self, collection: str, document: Dict[str, Any]
    ) -> Optional[str]:
        """Insert a document; returns the inserted _id string or None."""
        if not self._available:
            return None
        document["_created_at"] = datetime.utcnow()
        result = self._db[collection].insert_one(document)
        logger.debug(f"Inserted doc into '{collection}': {result.inserted_id}")
        return str(result.inserted_id)

    def insert_many(
        self, collection: str, documents: List[Dict[str, Any]]
    ) -> int:
        """Insert multiple documents. Returns count inserted."""
        if not self._available or not documents:
            return 0
        for doc in documents:
            doc["_created_at"] = datetime.utcnow()
        result = self._db[collection].insert_many(documents)
        count = len(result.inserted_ids)
        logger.info(f"Inserted {count} docs into '{collection}'")
        return count

    # ──────────────────────────────────────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────────────────────────────────────

    def find_documents(
        self,
        collection: str,
        filter_dict: Optional[Dict[str, Any]] = None,
        limit: int = 50,
        projection: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Query documents from a collection; returns list of dicts."""
        if not self._available:
            return []
        proj = projection or {"_id": 0}
        cursor = (
            self._db[collection]
            .find(filter_dict or {}, proj)
            .limit(limit)
        )
        docs = list(cursor)
        logger.debug(f"Found {len(docs)} docs in '{collection}'")
        return docs

    def find_one(
        self,
        collection: str,
        filter_dict: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Return a single document matching the filter, or None."""
        if not self._available:
            return None
        doc = self._db[collection].find_one(filter_dict, {"_id": 0})
        return doc

    def count_documents(self, collection: str, filter_dict: Optional[Dict] = None) -> int:
        if not self._available:
            return 0
        return self._db[collection].count_documents(filter_dict or {})

    # ──────────────────────────────────────────────────────────────────────────
    # Maintenance
    # ──────────────────────────────────────────────────────────────────────────

    def create_text_index(self, collection: str, field: str) -> None:
        """Create a full-text search index on a field (optional optimisation)."""
        if not self._available:
            return
        self._db[collection].create_index([(field, "text")])
        logger.info(f"Text index created on '{collection}.{field}'")

    def close(self) -> None:
        if self._client:
            self._client.close()
            logger.info("MongoConnector closed.")

    @property
    def is_available(self) -> bool:
        return self._available
