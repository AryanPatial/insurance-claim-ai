"""
tools/sql_connector.py
Responsibility: Manage structured insurance claim records in SQLite/PostgreSQL.
Class — multiple methods share the same engine and session factory.
"""

import os
from typing import List, Dict, Any, Optional
from contextlib import contextmanager
from loguru import logger
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy import Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import DeclarativeBase
from datetime import datetime

SQL_DATABASE_URL = os.getenv("SQL_DATABASE_URL", "sqlite:///./data/insurance_claims.db")


class Base(DeclarativeBase):
    pass


class ClaimRecord(Base):
    """ORM model for a structured insurance claim."""

    __tablename__ = "claims"

    id = Column(Integer, primary_key=True, autoincrement=True)
    claim_id = Column(String(50), unique=True, nullable=False)
    claimant_name = Column(String(200))
    claimant_age = Column(Integer)
    claim_type = Column(String(50))       # medical, auto, property, life
    claim_amount = Column(Float)
    policy_premium = Column(Float)
    years_insured = Column(Integer)
    num_previous_claims = Column(Integer)
    incident_severity = Column(String(20)) # minor, moderate, major
    incident_description = Column(Text)
    claim_status = Column(String(20))      # approved, denied, under_review
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class SQLConnector:
    """Provides CRUD access to the relational insurance claims database."""

    def __init__(self, db_url: str = SQL_DATABASE_URL):
        self._engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False} if "sqlite" in db_url else {},
        )
        self._SessionFactory = sessionmaker(bind=self._engine)
        Base.metadata.create_all(self._engine)
        logger.info(f"SQLConnector initialised — db: {db_url}")

    # ──────────────────────────────────────────────────────────────────────────
    # Context manager helper
    # ──────────────────────────────────────────────────────────────────────────

    @contextmanager
    def _session(self):
        session: Session = self._SessionFactory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # ──────────────────────────────────────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────────────────────────────────────

    def insert_claim(self, claim_data: Dict[str, Any]) -> str:
        """Insert a new claim record. Returns the claim_id."""
        with self._session() as session:
            record = ClaimRecord(**claim_data)
            session.add(record)
        logger.info(f"Inserted claim: {claim_data.get('claim_id')}")
        return claim_data.get("claim_id", "")

    def update_claim_status(self, claim_id: str, status: str) -> bool:
        """Update the status of an existing claim. Returns True on success."""
        with self._session() as session:
            record = session.query(ClaimRecord).filter_by(claim_id=claim_id).first()
            if not record:
                logger.warning(f"Claim {claim_id} not found for update.")
                return False
            record.claim_status = status
            record.updated_at = datetime.utcnow()
        logger.info(f"Updated claim {claim_id} → status: {status}")
        return True

    # ──────────────────────────────────────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────────────────────────────────────

    def fetch_claim(self, claim_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single claim by ID. Returns a dict or None."""
        with self._session() as session:
            record = session.query(ClaimRecord).filter_by(claim_id=claim_id).first()
            if not record:
                return None
            return self._record_to_dict(record)

    def fetch_all_claims(
        self,
        status_filter: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch all claims, optionally filtered by status."""
        with self._session() as session:
            q = session.query(ClaimRecord)
            if status_filter:
                q = q.filter(ClaimRecord.claim_status == status_filter)
            records = q.limit(limit).all()
            return [self._record_to_dict(r) for r in records]

    def execute_raw_query(self, sql: str, params: Optional[Dict] = None) -> List[Dict]:
        """Run a raw SQL query and return rows as dicts."""
        with self._session() as session:
            result = session.execute(text(sql), params or {})
            keys = result.keys()
            return [dict(zip(keys, row)) for row in result.fetchall()]

    def get_claim_count(self) -> int:
        """Return total number of claim records."""
        with self._session() as session:
            return session.query(ClaimRecord).count()

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _record_to_dict(record: ClaimRecord) -> Dict[str, Any]:
        return {
            "id": record.id,
            "claim_id": record.claim_id,
            "claimant_name": record.claimant_name,
            "claimant_age": record.claimant_age,
            "claim_type": record.claim_type,
            "claim_amount": record.claim_amount,
            "policy_premium": record.policy_premium,
            "years_insured": record.years_insured,
            "num_previous_claims": record.num_previous_claims,
            "incident_severity": record.incident_severity,
            "incident_description": record.incident_description,
            "claim_status": record.claim_status,
            "created_at": str(record.created_at),
            "updated_at": str(record.updated_at),
        }

    def close(self) -> None:
        self._engine.dispose()
        logger.info("SQLConnector connection closed.")
