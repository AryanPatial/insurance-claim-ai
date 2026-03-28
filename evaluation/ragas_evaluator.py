"""
evaluation/ragas_evaluator.py
Responsibility: Evaluate RAG pipeline quality using RAGAS metrics and LLM-as-a-Judge.
Functions only — each runs one evaluation step.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
from loguru import logger

EVAL_RESULTS_PATH = os.getenv("EVAL_RESULTS_PATH", "./data/eval_results.json")

# ─── Ground-truth test dataset ────────────────────────────────────────────────

EVAL_DATASET: List[Dict[str, str]] = [
    {
        "question": "What documents are needed to file a medical insurance claim?",
        "ground_truth": (
            "To file a medical insurance claim you need a completed claim form, "
            "itemised bills from healthcare providers, proof of payment, and a "
            "doctor's referral letter for specialist care. Claims must be submitted "
            "within 90 days of treatment."
        ),
    },
    {
        "question": "What happens if my insurance claim is denied?",
        "ground_truth": (
            "If your claim is denied you have 60 days to submit a formal written appeal. "
            "Include all original documentation plus additional evidence. An independent "
            "adjuster will review the case within 30 business days."
        ),
    },
    {
        "question": "How is the claim-to-premium ratio used in underwriting?",
        "ground_truth": (
            "Claims exceeding 20 times the annual premium are flagged for additional "
            "scrutiny. The ratio is one of several risk factors evaluated alongside "
            "prior claim history, incident severity, and policy tenure."
        ),
    },
    {
        "question": "How long does it take for a claim to be approved?",
        "ground_truth": (
            "Claims under review typically take 5-10 business days for initial assessment. "
            "Once approved, payment is processed within 3-5 business days. "
            "Denied claims receive a denial letter within 2 business days."
        ),
    },
    {
        "question": "What is the No-Claims Discount?",
        "ground_truth": (
            "Customers with no claims for 3 or more consecutive years qualify for a "
            "No-Claims Discount of up to 20% on their annual premium."
        ),
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Core evaluation functions
# ─────────────────────────────────────────────────────────────────────────────

def build_rag_responses(dataset: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Run the RAG pipeline for each test question and collect responses with contexts.
    Returns enriched dataset ready for RAGAS scoring.
    """
    from agents.orchestrator import run_pipeline

    enriched = []
    for i, item in enumerate(dataset):
        logger.info(f"Evaluating question {i + 1}/{len(dataset)}: {item['question'][:60]}…")
        try:
            state = run_pipeline(query=item["question"])
            answer = state.get("answer") or state.get("translated_answer", "")
            contexts = [
                d["content"] for d in state.get("retrieved_documents", [])[:3]
            ]
            enriched.append(
                {
                    "question": item["question"],
                    "answer": answer,
                    "contexts": contexts if contexts else ["No context retrieved."],
                    "ground_truth": item["ground_truth"],
                }
            )
        except Exception as exc:
            logger.error(f"Pipeline failed for question {i + 1}: {exc}")
            enriched.append(
                {
                    "question": item["question"],
                    "answer": f"Error: {exc}",
                    "contexts": [],
                    "ground_truth": item["ground_truth"],
                }
            )
    return enriched


def score_with_ragas(enriched_dataset: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Score the enriched dataset using RAGAS metrics:
    - faithfulness: answer is grounded in retrieved context
    - answer_relevancy: answer addresses the question
    - context_precision: retrieved contexts are relevant to the question
    - context_recall: retrieved contexts cover the ground truth
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )

        hf_dataset = Dataset.from_list(enriched_dataset)
        results = evaluate(
            hf_dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        scores = {
            "faithfulness": round(float(results["faithfulness"]), 4),
            "answer_relevancy": round(float(results["answer_relevancy"]), 4),
            "context_precision": round(float(results["context_precision"]), 4),
            "context_recall": round(float(results["context_recall"]), 4),
        }
        logger.success(f"RAGAS scores: {scores}")
        return scores

    except ImportError as exc:
        logger.warning(f"RAGAS not fully available ({exc}) — using fallback scoring.")
        return _fallback_llm_judge_scores(enriched_dataset)
    except Exception as exc:
        logger.error(f"RAGAS evaluation error: {exc}")
        return _fallback_llm_judge_scores(enriched_dataset)


def _fallback_llm_judge_scores(enriched_dataset: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    LLM-as-a-Judge fallback: Ask the local Ollama model to score each answer.
    Used when RAGAS dependencies are unavailable.
    """
    from tools.llm_client import query_llm

    JUDGE_PROMPT = """You are an impartial QA evaluator for an insurance AI system.
Score the following answer on two criteria (0.0–1.0 each):
1. Faithfulness: Is the answer grounded in the context? (1.0 = fully grounded, 0.0 = hallucinated)
2. Relevancy: Does the answer address the question? (1.0 = fully relevant, 0.0 = off-topic)

Respond ONLY with a JSON object: {{"faithfulness": 0.XX, "relevancy": 0.XX}}

Question: {question}
Context: {context}
Answer: {answer}
Ground Truth: {ground_truth}
"""

    all_faithfulness, all_relevancy = [], []

    for item in enriched_dataset:
        context_text = " ".join(item.get("contexts", []))[:500]
        prompt = JUDGE_PROMPT.format(
            question=item["question"],
            context=context_text,
            answer=item["answer"][:400],
            ground_truth=item["ground_truth"][:400],
        )
        try:
            raw = query_llm(prompt, temperature=0.0)
            # Parse JSON from LLM response
            start, end = raw.find("{"), raw.rfind("}") + 1
            scores = json.loads(raw[start:end])
            all_faithfulness.append(float(scores.get("faithfulness", 0.5)))
            all_relevancy.append(float(scores.get("relevancy", 0.5)))
        except Exception as exc:
            logger.warning(f"Judge scoring failed for one item: {exc}")
            all_faithfulness.append(0.5)
            all_relevancy.append(0.5)

    avg = lambda lst: round(sum(lst) / len(lst), 4) if lst else 0.0
    return {
        "faithfulness": avg(all_faithfulness),
        "answer_relevancy": avg(all_relevancy),
        "context_precision": None,
        "context_recall": None,
        "method": "llm_as_judge",
    }


def save_results(results: Dict[str, Any]) -> None:
    """Persist evaluation results to disk as JSON."""
    os.makedirs(os.path.dirname(EVAL_RESULTS_PATH), exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.success(f"Evaluation results saved to {EVAL_RESULTS_PATH}")


def load_results() -> Optional[Dict[str, Any]]:
    """Load previously saved evaluation results from disk."""
    if not os.path.exists(EVAL_RESULTS_PATH):
        return None
    with open(EVAL_RESULTS_PATH) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Public entry points
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_single_response(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: str,
) -> Dict[str, float]:
    """
    Score a single QA response using LLM-as-a-Judge.
    Useful for real-time feedback in the UI.
    """
    item = {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth,
    }
    scores = _fallback_llm_judge_scores([item])
    return scores


def run_ragas_evaluation(
    dataset: Optional[List[Dict[str, str]]] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """
    Run the full evaluation pipeline.
    Main function — called from CLI or admin API.

    Returns a results dict with per-question scores and aggregate metrics.
    """
    if dataset is None:
        dataset = EVAL_DATASET

    logger.info(f"Starting evaluation on {len(dataset)} questions…")

    # 1. Generate answers via RAG pipeline
    enriched = build_rag_responses(dataset)

    # 2. Score with RAGAS (or LLM-as-a-Judge fallback)
    aggregate_scores = score_with_ragas(enriched)

    results = {
        "num_questions": len(dataset),
        "aggregate_scores": aggregate_scores,
        "per_question_results": [
            {
                "question": item["question"],
                "answer": item["answer"][:300],
                "context_count": len(item.get("contexts", [])),
                "ground_truth": item["ground_truth"][:200],
            }
            for item in enriched
        ],
    }

    if save:
        save_results(results)

    return results


# ─── CLI runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json as _json

    results = run_ragas_evaluation()
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(_json.dumps(results["aggregate_scores"], indent=2))
