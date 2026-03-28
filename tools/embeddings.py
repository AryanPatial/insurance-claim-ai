"""
tools/embeddings.py
Responsibility: Produce sentence embeddings via HuggingFace — free, runs locally.
Functions only — each call is stateless; the model is cached at module level.
"""

from typing import List
from functools import lru_cache
from loguru import logger
from sentence_transformers import SentenceTransformer

# Multilingual model — understands 50+ languages out of the box
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Load (and cache) the SentenceTransformer model once per process."""
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Convert a list of strings into their embedding vectors.
    Returns a list of float lists (one per input text).
    """
    if not texts:
        return []

    model = _load_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def get_embedding(text: str) -> List[float]:
    """
    Convert a single string into its embedding vector.
    Returns a flat list of floats.
    """
    return get_embeddings([text])[0]
