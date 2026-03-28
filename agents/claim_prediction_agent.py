"""
agents/claim_prediction_agent.py
Responsibility: Predict insurance claim outcome using a trained ML model.
Main function: predict_claim(claim_data) → called by the orchestrator.
"""

from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Tuple
from loguru import logger

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ─── Paths ────────────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_SAVE_PATH", "./data/claim_model.joblib")
SCALER_PATH = os.getenv("SCALER_SAVE_PATH", "./data/claim_scaler.joblib")
ENCODER_PATH = os.getenv("ENCODER_SAVE_PATH", "./data/claim_encoder.joblib")

# ─── Feature schema ───────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "claimant_age",
    "claim_amount",
    "policy_premium",
    "years_insured",
    "num_previous_claims",
    "claim_to_premium_ratio",  # engineered
    "age_group",               # engineered
]
CATEGORICAL_FEATURES = ["claim_type", "incident_severity"]
TARGET = "claim_status"
CLASSES = ["approved", "denied", "under_review"]

# Module-level model cache
_model: RandomForestClassifier | None = None
_scaler: StandardScaler | None = None
_encoders: Dict[str, LabelEncoder] | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering helpers
# ─────────────────────────────────────────────────────────────────────────────

def _engineer_features(row: Dict[str, Any]) -> Dict[str, Any]:
    """Create derived features from raw claim data."""
    claim_amount = float(row.get("claim_amount", 0))
    policy_premium = float(row.get("policy_premium", 1))
    age = int(row.get("claimant_age", 30))

    row["claim_to_premium_ratio"] = claim_amount / max(policy_premium, 1)
    row["age_group"] = age // 10  # 20s → 2, 30s → 3, …
    return row


def _encode_categoricals(
    row: Dict[str, Any], encoders: Dict[str, LabelEncoder], fit: bool = False
) -> Dict[str, Any]:
    """Label-encode categorical features, handle unseen values gracefully."""
    for feat in CATEGORICAL_FEATURES:
        val = str(row.get(feat, "unknown")).lower()
        if fit:
            pass  # Handled during training on full DataFrame
        else:
            enc = encoders.get(feat)
            if enc is not None:
                classes = list(enc.classes_)
                if val not in classes:
                    val = classes[0]  # fallback to first class
                row[feat] = enc.transform([val])[0]
            else:
                row[feat] = 0
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def _generate_synthetic_data(n_samples: int = 3000) -> pd.DataFrame:
    """Generate realistic synthetic insurance claim training data."""
    rng = np.random.default_rng(42)

    claim_types = ["medical", "auto", "property", "life"]
    severities = ["minor", "moderate", "major"]

    data = {
        "claimant_age": rng.integers(18, 80, n_samples),
        "claim_type": rng.choice(claim_types, n_samples),
        "incident_severity": rng.choice(severities, n_samples),
        "years_insured": rng.integers(1, 30, n_samples),
        "num_previous_claims": rng.integers(0, 8, n_samples),
        "policy_premium": rng.uniform(500, 5000, n_samples).round(2),
    }

    # Claim amount correlated with severity
    severity_multiplier = np.where(
        np.array(data["incident_severity"]) == "major", 3.0,
        np.where(np.array(data["incident_severity"]) == "moderate", 1.5, 0.5),
    )
    data["claim_amount"] = (
        rng.uniform(1000, 50000, n_samples) * severity_multiplier
    ).round(2)

    df = pd.DataFrame(data)

    # Deterministic labelling rules (simulate real underwriting)
    ratio = df["claim_amount"] / df["policy_premium"]
    conditions = [
        # Likely approved
        (ratio < 5) & (df["num_previous_claims"] < 3) & (df["incident_severity"] != "major"),
        # Likely denied
        (ratio > 20) | (df["num_previous_claims"] >= 5),
    ]
    choices = ["approved", "denied"]
    df["claim_status"] = np.select(conditions, choices, default="under_review")

    # Add a little noise
    mask = rng.random(n_samples) < 0.08
    df.loc[mask, "claim_status"] = rng.choice(CLASSES, mask.sum())

    return df


def train_model() -> Dict[str, Any]:
    """
    Train a RandomForest on synthetic claim data and persist model artifacts.
    Returns evaluation metrics.
    """
    os.makedirs("./data", exist_ok=True)
    logger.info("Generating synthetic training data…")
    df = _generate_synthetic_data(3000)

    # Feature engineering
    df["claim_to_premium_ratio"] = df["claim_amount"] / df["policy_premium"]
    df["age_group"] = df["claimant_age"] // 10

    # Encode categoricals
    encoders: Dict[str, LabelEncoder] = {}
    for feat in CATEGORICAL_FEATURES:
        enc = LabelEncoder()
        df[feat] = enc.fit_transform(df[feat].astype(str))
        encoders[feat] = enc

    target_enc = LabelEncoder()
    y = target_enc.fit_transform(df[TARGET])
    encoders[TARGET] = target_enc

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train RandomForest
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=target_enc.classes_, output_dict=True
    )

    # Persist
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoders, ENCODER_PATH)

    logger.success(f"Model trained — accuracy: {acc:.3f}. Saved to {MODEL_PATH}")
    return {"accuracy": acc, "report": report, "classes": list(target_enc.classes_)}


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def _load_artifacts() -> Tuple[RandomForestClassifier, StandardScaler, Dict]:
    """Load (and cache) model, scaler, and encoders from disk."""
    global _model, _scaler, _encoders

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            logger.info("No trained model found — training now…")
            train_model()
        _model = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
        _encoders = joblib.load(ENCODER_PATH)
        logger.info("Model artifacts loaded from disk.")

    return _model, _scaler, _encoders


def predict_claim(claim_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict the outcome of an insurance claim.
    Main function called by the orchestrator.

    Args:
        claim_data: dict with keys matching NUMERIC_FEATURES + CATEGORICAL_FEATURES

    Returns:
        dict with predicted_status, confidence, probabilities, top_factors
    """
    model, scaler, encoders = _load_artifacts()
    target_enc: LabelEncoder = encoders[TARGET]

    # Fill defaults for any missing fields
    defaults = {
        "claimant_age": 35,
        "claim_amount": 5000.0,
        "policy_premium": 1200.0,
        "years_insured": 3,
        "num_previous_claims": 0,
        "claim_type": "medical",
        "incident_severity": "moderate",
    }
    filled = {**defaults, **claim_data}

    # Engineer features
    filled = _engineer_features(filled)

    # Encode categoricals
    for feat in CATEGORICAL_FEATURES:
        enc = encoders.get(feat)
        if enc:
            val = str(filled.get(feat, "")).lower()
            classes = list(enc.classes_)
            if val not in classes:
                val = classes[0]
            filled[feat] = int(enc.transform([val])[0])

    # Build feature vector
    feature_vector = np.array(
        [[filled[f] for f in NUMERIC_FEATURES + CATEGORICAL_FEATURES]]
    )
    feature_vector_scaled = scaler.transform(feature_vector)

    # Predict
    pred_idx = int(model.predict(feature_vector_scaled)[0])
    proba = model.predict_proba(feature_vector_scaled)[0]
    predicted_status = target_enc.inverse_transform([pred_idx])[0]
    confidence = float(proba[pred_idx])

    # Feature importance for top factors
    importances = model.feature_importances_
    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    sorted_feats = sorted(
        zip(all_features, importances), key=lambda x: x[1], reverse=True
    )
    top_factors = [f for f, _ in sorted_feats[:3]]

    # Class probabilities as dict
    prob_dict = {
        target_enc.inverse_transform([i])[0]: round(float(p), 4)
        for i, p in enumerate(proba)
    }

    logger.info(
        f"Claim prediction: {predicted_status} ({confidence:.0%} confidence)"
    )

    return {
        "predicted_status": predicted_status,
        "confidence": confidence,
        "probabilities": prob_dict,
        "top_factors": top_factors,
        "input_features": {k: filled[k] for k in NUMERIC_FEATURES + CATEGORICAL_FEATURES},
    }
