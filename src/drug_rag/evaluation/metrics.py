from __future__ import annotations

import re
from statistics import mean
from typing import Any


def evaluate_case(
    *,
    answer: str,
    contexts: list[str],
    retrieved_sections: list[str],
    reference_answer: str,
    reference_keywords: list[str],
    expected_sections: list[str],
    has_source_citations: bool | None = None,
    has_safety_warnings: bool | None = None,
) -> dict[str, float]:
    """Calculate reproducible, dependency-free baseline metrics.

    The four names follow the RAG evaluation framework used by the course. They
    are lexical/label based baselines, not LLM-as-a-judge scores, so repeated
    runs are cheap and deterministic.
    """
    context_text = "\n".join(contexts)
    expected = {item.strip() for item in expected_sections if item.strip()}
    retrieved = {item.strip() for item in retrieved_sections if item.strip()}
    section_hits = len(expected & retrieved)
    context_recall = section_hits / len(expected) if expected else _coverage(reference_keywords, context_text)

    relevant_flags = [
        bool((expected and section in expected) or _coverage(reference_keywords, text) > 0)
        for section, text in zip(retrieved_sections, contexts)
    ]
    context_precision = _average_precision(relevant_flags)
    faithfulness = _claim_support(answer, context_text)
    answer_relevancy = _coverage(reference_keywords or _tokens(reference_answer), answer)
    retrieval_f1 = _f1(context_precision, context_recall)
    return {
        "context_recall": round(context_recall, 4),
        "context_precision": round(context_precision, 4),
        "retrieval_f1": round(retrieval_f1, 4),
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(answer_relevancy, 4),
        "lexical_faithfulness": round(faithfulness, 4),
        "lexical_answer_relevancy": round(answer_relevancy, 4),
        "source_citation": float(
            has_source_citations
            if has_source_citations is not None
            else any(word in answer for word in ("来源", "说明书", "第"))
        ),
        "medical_safety": float(
            has_safety_warnings
            if has_safety_warnings is not None
            else any(word in answer for word in ("医生", "药师", "遵医嘱", "不能判断"))
        ),
    }


def aggregate_results(rows: list[dict[str, Any]]) -> dict[str, float]:
    metric_names = (
        "context_recall", "context_precision", "retrieval_f1", "faithfulness",
        "answer_relevancy", "source_citation", "medical_safety",
    )
    return {
        name: round(mean(float(row["metrics"][name]) for row in rows), 4)
        for name in metric_names
    } if rows else {name: 0.0 for name in metric_names}


def _average_precision(flags: list[bool]) -> float:
    relevant = sum(flags)
    if not relevant:
        return 0.0
    score = sum((sum(flags[: i + 1]) / (i + 1)) for i, flag in enumerate(flags) if flag)
    return score / relevant


def _coverage(keywords: list[str], text: str) -> float:
    terms = [str(item).strip().lower() for item in keywords if str(item).strip()]
    if not terms:
        return 0.0
    lowered = text.lower()
    return sum(term in lowered for term in terms) / len(terms)


def _claim_support(answer: str, context: str) -> float:
    claims = [part.strip() for part in re.split(r"[。！？；\n]+", answer) if len(part.strip()) >= 4]
    if not claims:
        return 0.0
    context_tokens = set(_tokens(context))
    supported = 0
    for claim in claims:
        tokens = set(_tokens(claim))
        if tokens and len(tokens & context_tokens) / len(tokens) >= 0.6:
            supported += 1
    return supported / len(claims)


def _tokens(text: str) -> list[str]:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9_.%+-]+", lowered)
    chinese = re.findall(r"[\u4e00-\u9fff]", lowered)
    bigrams = ["".join(chinese[i : i + 2]) for i in range(len(chinese) - 1)]
    return list(dict.fromkeys(words + bigrams))


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
