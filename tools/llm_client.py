"""
tools/llm_client.py
Responsibility: Talk to the local Ollama LLM — one function per interaction pattern.
Functions only — wrapping an external API = no shared state needed.
"""

import os
from typing import Optional
import httpx
from loguru import logger

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert insurance assistant. "
    "Answer questions accurately and concisely based on the provided context. "
    "If you are unsure, say so — do not hallucinate."
)


def query_llm(
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: str = OLLAMA_MODEL,
    temperature: float = 0.2,
) -> str:
    """
    Send a single prompt to Ollama and return the text response.
    Raises RuntimeError if Ollama is unreachable.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": temperature},
        "stream": False,
    }

    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        answer = data["message"]["content"].strip()
        logger.debug(f"LLM responded ({len(answer)} chars)")
        return answer

    except httpx.ConnectError:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running: `ollama serve`"
        )
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"Ollama HTTP error: {exc.response.status_code} — {exc.response.text}")


def query_llm_with_context(
    query: str,
    context: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: str = OLLAMA_MODEL,
) -> str:
    """
    Ask the LLM to answer a question using a supplied context block.
    This is the standard RAG generation step.
    """
    prompt = (
        f"Context information:\n"
        f"---\n{context}\n---\n\n"
        f"Based only on the context above, answer the following question:\n"
        f"{query}\n\n"
        f"If the context does not contain enough information, say so clearly."
    )
    return query_llm(prompt, system_prompt=system_prompt, model=model)


def check_ollama_health() -> bool:
    """Return True if Ollama is reachable and the configured model is available."""
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        available = any(OLLAMA_MODEL in m for m in models)
        if not available:
            logger.warning(
                f"Model '{OLLAMA_MODEL}' not found. Available: {models}. "
                f"Run: ollama pull {OLLAMA_MODEL}"
            )
        return available
    except Exception:
        return False
