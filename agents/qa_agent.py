"""
agents/qa_agent.py
Responsibility: Generate a grounded answer from retrieved context using the local LLM.
Main function: generate_answer(query, context, language) → called by orchestrator.
"""

from typing import List, Dict, Any
from loguru import logger

from tools.llm_client import query_llm_with_context

QA_SYSTEM_PROMPT = """You are an expert insurance advisor with deep knowledge of:
- Insurance claim procedures and policies
- Medical, auto, property, and life insurance
- Regulatory requirements and compliance
- Multilingual claim support

Your answers must be:
1. Grounded in the provided context — do not invent facts
2. Clear and accessible to non-experts
3. Empathetic when handling sensitive claim situations
4. Concise but complete

If information is insufficient, say: "Based on the available information, I cannot fully
answer this question. I recommend contacting your insurance provider directly."
"""


def generate_answer(
    query: str,
    context: str,
    language: str = "en",
) -> str:
    """
    Generate a contextually grounded answer using the local Ollama LLM.
    Main function called by the orchestrator.

    Args:
        query:    The user's question (in English, already translated)
        context:  Combined retrieved documents + web results as a string
        language: Original language code (for logging purposes)

    Returns:
        The generated answer string (in English — translation handled by orchestrator)
    """
    if not context or context.strip() == "":
        logger.warning("QA agent received empty context — generating from model knowledge only")
        context = "No specific context documents were found for this query."

    try:
        answer = query_llm_with_context(
            query=query,
            context=context,
            system_prompt=QA_SYSTEM_PROMPT,
        )
        logger.info(
            f"QA agent generated answer ({len(answer)} chars) "
            f"for query in lang={language}"
        )
        return answer

    except RuntimeError as exc:
        error_msg = str(exc)
        if "Ollama" in error_msg:
            return (
                "The AI assistant is currently unavailable (Ollama not running). "
                "Please start Ollama with `ollama serve` and ensure the model is pulled: "
                "`ollama pull llama3.1:8b`"
            )
        logger.error(f"QA agent error: {exc}")
        return f"An error occurred while generating the answer: {exc}"


def generate_claim_explanation(
    claim_data: Dict[str, Any],
    prediction: Dict[str, Any],
) -> str:
    """
    Generate a human-friendly explanation of a claim prediction result.
    Called when the user wants to understand WHY a prediction was made.
    """
    prompt = (
        f"An insurance claim has been evaluated with the following details:\n\n"
        f"Claim Type: {claim_data.get('claim_type', 'N/A')}\n"
        f"Claim Amount: ${claim_data.get('claim_amount', 0):,.2f}\n"
        f"Incident Severity: {claim_data.get('incident_severity', 'N/A')}\n"
        f"Years Insured: {claim_data.get('years_insured', 0)}\n"
        f"Previous Claims: {claim_data.get('num_previous_claims', 0)}\n\n"
        f"Prediction Result: {prediction.get('predicted_status', 'N/A').upper()}\n"
        f"Confidence: {prediction.get('confidence', 0):.0%}\n"
        f"Key Factors: {', '.join(prediction.get('top_factors', []))}\n\n"
        f"Please write a 2-3 sentence explanation of this decision that a claimant "
        f"could understand, and suggest next steps if applicable."
    )

    explanation_system = (
        "You are an empathetic insurance case manager. "
        "Explain claim decisions in plain, compassionate language. "
        "Always suggest a clear next step for the claimant."
    )

    return query_llm_with_context(
        query=prompt,
        context="",
        system_prompt=explanation_system,
    )
