"""
agents/data_ingestion_agent.py
Responsibility: Seed the vector store and SQL/MongoDB with initial data.
Main function: run_ingestion() — called once at startup or via API.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List
from loguru import logger

from tools.sql_connector import SQLConnector
from tools.mongo_connector import MongoConnector
from agents.retrieval_agent import ingest_documents

# ─────────────────────────────────────────────────────────────────────────────
# Static insurance knowledge base
# ─────────────────────────────────────────────────────────────────────────────

INSURANCE_KNOWLEDGE_BASE: List[Dict[str, Any]] = [
    {
        "id": "kb_001",
        "text": (
            "Medical insurance claims require a completed claim form, "
            "itemised bills from healthcare providers, proof of payment, "
            "and a doctor's referral letter if the treatment was specialist care. "
            "Claims must be submitted within 90 days of treatment."
        ),
        "metadata": {"doc_type": "policy", "category": "medical", "lang": "en"},
    },
    {
        "id": "kb_002",
        "text": (
            "Auto insurance claims for collision damage require a police report "
            "filed within 24 hours, photographs of the damage, a repair estimate "
            "from a certified garage, and the other driver's insurance information. "
            "Contact your insurer within 48 hours of the incident."
        ),
        "metadata": {"doc_type": "policy", "category": "auto", "lang": "en"},
    },
    {
        "id": "kb_003",
        "text": (
            "Property insurance claims for water damage require documentation of "
            "the source of water (burst pipe, roof leak, flood), photographs taken "
            "before any repairs, a plumber or contractor's assessment report, "
            "and receipts for any emergency mitigation work undertaken."
        ),
        "metadata": {"doc_type": "policy", "category": "property", "lang": "en"},
    },
    {
        "id": "kb_004",
        "text": (
            "Life insurance claims require the original policy document, "
            "a certified death certificate, a completed claimant statement, "
            "and medical records if the cause of death requires investigation. "
            "Beneficiaries should file within 30 days of the insured's passing."
        ),
        "metadata": {"doc_type": "policy", "category": "life", "lang": "en"},
    },
    {
        "id": "kb_005",
        "text": (
            "Claims are evaluated using a risk scoring model that considers: "
            "claim-to-premium ratio (claims exceeding 20× annual premium are flagged), "
            "prior claim history (≥5 previous claims increases scrutiny), "
            "incident severity (major incidents trigger independent investigation), "
            "and policy tenure (customers insured <1 year face higher verification)."
        ),
        "metadata": {"doc_type": "underwriting", "category": "general", "lang": "en"},
    },
    {
        "id": "kb_006",
        "text": (
            "Appeals process: If your claim is denied, you have 60 days to submit "
            "a formal written appeal. Include all original documentation plus any "
            "additional evidence. An independent adjuster will review the case "
            "within 30 business days. You may request a supervisor review at any stage."
        ),
        "metadata": {"doc_type": "process", "category": "appeals", "lang": "en"},
    },
    {
        "id": "kb_007",
        "text": (
            "Fraud prevention: Providing false or misleading information on a claim "
            "form is a criminal offence and will result in immediate claim denial, "
            "policy cancellation, and potential legal prosecution. "
            "Our fraud detection team reviews claims flagged by automated risk scoring."
        ),
        "metadata": {"doc_type": "compliance", "category": "fraud", "lang": "en"},
    },
    {
        "id": "kb_008",
        "text": (
            "Multilingual support: Our claims team offers assistance in English, "
            "Spanish, French, German, Arabic, Hindi, and Mandarin. "
            "To request a multilingual claims adjuster, call our helpline or "
            "indicate your preferred language on the claim form."
        ),
        "metadata": {"doc_type": "support", "category": "multilingual", "lang": "en"},
    },
    {
        "id": "kb_009",
        "text": (
            "Claim status tracking: Once submitted, claims enter one of three states: "
            "'under_review' (initial assessment, typically 5-10 business days), "
            "'approved' (payment processed within 3-5 business days), "
            "or 'denied' (denial letter with reasons sent within 2 business days). "
            "Track your claim online using your claim reference number."
        ),
        "metadata": {"doc_type": "process", "category": "tracking", "lang": "en"},
    },
    {
        "id": "kb_010",
        "text": (
            "Premium calculation: Your annual premium is based on your risk profile "
            "including age, health history, location, type of coverage, and claim history. "
            "Customers with no claims for 3+ consecutive years qualify for a "
            "No-Claims Discount of up to 20%."
        ),
        "metadata": {"doc_type": "policy", "category": "premium", "lang": "en"},
    },
    {
        "id": "kb_011",
        "text": (
            "Documentos de reclamación médica: Para presentar una reclamación médica, "
            "necesita el formulario de reclamación completo, facturas detalladas, "
            "comprobante de pago y carta de derivación médica. "
            "Las reclamaciones deben presentarse en un plazo de 90 días."
        ),
        "metadata": {"doc_type": "policy", "category": "medical", "lang": "es"},
    },
    {
        "id": "kb_012",
        "text": (
            "Réclamation d'assurance automobile: Pour les dommages de collision, "
            "vous avez besoin d'un rapport de police, de photos des dégâts, "
            "d'un devis de réparation et des coordonnées de l'assurance de l'autre conducteur. "
            "Contactez votre assureur dans les 48 heures."
        ),
        "metadata": {"doc_type": "policy", "category": "auto", "lang": "fr"},
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic claim seed data
# ─────────────────────────────────────────────────────────────────────────────

SEED_CLAIMS: List[Dict[str, Any]] = [
    {
        "claim_id": "CLM-2024-001",
        "claimant_name": "Alice Johnson",
        "claimant_age": 34,
        "claim_type": "medical",
        "claim_amount": 4500.0,
        "policy_premium": 1200.0,
        "years_insured": 5,
        "num_previous_claims": 1,
        "incident_severity": "moderate",
        "incident_description": "Emergency appendectomy — hospitalised for 3 days.",
        "claim_status": "approved",
    },
    {
        "claim_id": "CLM-2024-002",
        "claimant_name": "Roberto García",
        "claimant_age": 45,
        "claim_type": "auto",
        "claim_amount": 18000.0,
        "policy_premium": 900.0,
        "years_insured": 2,
        "num_previous_claims": 4,
        "incident_severity": "major",
        "incident_description": "Rear-end collision on motorway, vehicle written off.",
        "claim_status": "under_review",
    },
    {
        "claim_id": "CLM-2024-003",
        "claimant_name": "Marie Dupont",
        "claimant_age": 58,
        "claim_type": "property",
        "claim_amount": 95000.0,
        "policy_premium": 2400.0,
        "years_insured": 10,
        "num_previous_claims": 0,
        "incident_severity": "major",
        "incident_description": "House fire — kitchen and living room completely destroyed.",
        "claim_status": "under_review",
    },
    {
        "claim_id": "CLM-2024-004",
        "claimant_name": "Kenji Tanaka",
        "claimant_age": 29,
        "claim_type": "medical",
        "claim_amount": 250.0,
        "policy_premium": 800.0,
        "years_insured": 1,
        "num_previous_claims": 0,
        "incident_severity": "minor",
        "incident_description": "GP consultation and prescribed medication.",
        "claim_status": "approved",
    },
    {
        "claim_id": "CLM-2024-005",
        "claimant_name": "Priya Sharma",
        "claimant_age": 62,
        "claim_type": "life",
        "claim_amount": 500000.0,
        "policy_premium": 3600.0,
        "years_insured": 15,
        "num_previous_claims": 2,
        "incident_severity": "major",
        "incident_description": "Beneficiary claim following policyholder's cardiac event.",
        "claim_status": "approved",
    },
]

SEED_MONGO_NOTES: List[Dict[str, Any]] = [
    {
        "claim_id": "CLM-2024-001",
        "adjuster_notes": "All documents received and verified. No discrepancies found. Proceeding with payment.",
        "risk_flags": [],
        "adjuster_id": "ADJ-042",
    },
    {
        "claim_id": "CLM-2024-002",
        "adjuster_notes": "High claim-to-premium ratio flagged. Previous claim history being reviewed. Awaiting independent assessment report.",
        "risk_flags": ["high_ratio", "prior_history"],
        "adjuster_id": "ADJ-017",
    },
    {
        "claim_id": "CLM-2024-003",
        "adjuster_notes": "Fire investigation team dispatched. Awaiting arson clearance from fire brigade. Customer has been informed of the process.",
        "risk_flags": ["requires_investigation"],
        "adjuster_id": "ADJ-031",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion functions
# ─────────────────────────────────────────────────────────────────────────────

def ingest_knowledge_base() -> int:
    """Ingest the static insurance knowledge base into ChromaDB."""
    texts = [doc["text"] for doc in INSURANCE_KNOWLEDGE_BASE]
    metadatas = [doc["metadata"] for doc in INSURANCE_KNOWLEDGE_BASE]
    ids = [doc["id"] for doc in INSURANCE_KNOWLEDGE_BASE]

    count = ingest_documents(texts=texts, metadatas=metadatas, ids=ids)
    logger.success(f"Knowledge base ingested: {count} documents")
    return count


def ingest_sql_seed_data() -> int:
    """Seed the SQL database with initial claim records."""
    sql = SQLConnector()
    inserted = 0
    for claim in SEED_CLAIMS:
        try:
            existing = sql.fetch_claim(claim["claim_id"])
            if not existing:
                sql.insert_claim(claim)
                inserted += 1
        except Exception as exc:
            logger.warning(f"Could not insert claim {claim['claim_id']}: {exc}")
    sql.close()
    logger.success(f"SQL seed: {inserted} new claims inserted")
    return inserted


def ingest_mongo_notes() -> int:
    """Seed MongoDB with adjuster notes for existing claims."""
    mongo = MongoConnector()
    if not mongo.is_available:
        logger.info("MongoDB not available — skipping adjuster notes ingestion.")
        return 0

    inserted = 0
    for note in SEED_MONGO_NOTES:
        existing = mongo.find_one("adjuster_notes", {"claim_id": note["claim_id"]})
        if not existing:
            mongo.insert_document("adjuster_notes", note)
            inserted += 1
    mongo.close()
    logger.success(f"MongoDB seed: {inserted} adjuster notes inserted")
    return inserted


def ingest_claims_as_vectors() -> int:
    """
    Convert structured SQL claims into text chunks and store in ChromaDB.
    This enables semantic search over claim descriptions.
    """
    sql = SQLConnector()
    claims = sql.fetch_all_claims()
    sql.close()

    if not claims:
        logger.warning("No SQL claims to vectorise.")
        return 0

    texts, metadatas, ids = [], [], []
    for claim in claims:
        text = (
            f"Insurance claim for {claim['claim_type']} incident. "
            f"Claimant age {claim['claimant_age']}, insured for {claim['years_insured']} years. "
            f"Claim amount: ${claim['claim_amount']:,.2f}. "
            f"Severity: {claim['incident_severity']}. "
            f"Description: {claim.get('incident_description', '')} "
            f"Status: {claim['claim_status']}."
        )
        texts.append(text)
        metadatas.append({
            "doc_type": "claim_record",
            "claim_id": claim["claim_id"],
            "claim_type": claim["claim_type"],
            "claim_status": claim["claim_status"],
        })
        ids.append(f"claim_vec_{claim['claim_id']}")

    count = ingest_documents(texts=texts, metadatas=metadatas, ids=ids)
    logger.success(f"Vectorised {count} claim records")
    return count


def run_ingestion() -> Dict[str, int]:
    """
    Main ingestion function — runs all ingestion steps.
    Called at startup or via the /admin/ingest API endpoint.
    """
    os.makedirs("./data", exist_ok=True)
    logger.info("Starting full data ingestion pipeline…")

    results = {
        "knowledge_base": ingest_knowledge_base(),
        "sql_claims": ingest_sql_seed_data(),
        "mongo_notes": ingest_mongo_notes(),
        "claim_vectors": ingest_claims_as_vectors(),
    }

    total = sum(results.values())
    logger.success(f"Ingestion complete — total records processed: {total}")
    return results
