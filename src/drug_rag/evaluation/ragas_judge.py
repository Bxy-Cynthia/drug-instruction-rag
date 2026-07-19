from __future__ import annotations

import os
import math
import sys
import types
from typing import Any


def evaluate_generation_with_ragas(
    samples: list[dict[str, Any]],
    *,
    llm_model: str,
    llm_base_url: str,
    api_key_env: str,
    embedding_model: str,
    embedding_base_url: str,
    embedding_dimensions: int | None = None,
) -> list[dict[str, float]]:
    """Run Ragas Faithfulness and Answer Relevancy using configured models."""
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing environment variable: {api_key_env}")

    _install_ragas_langchain_compatibility_shim()
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig

    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=llm_model,
            base_url=llm_base_url,
            api_key=api_key,
            temperature=0,
            # Qwen3.5 enables thinking by default. Ragas ResponseRelevancy asks
            # for three candidate generations, while DashScope only permits
            # n=1 in thinking mode, so the judge must use non-thinking mode.
            extra_body={"enable_thinking": False},
            max_retries=2,
            timeout=120,
        )
    )
    embedding_kwargs: dict[str, Any] = {
        "model": embedding_model,
        "base_url": embedding_base_url,
        "api_key": api_key,
        "max_retries": 2,
        "request_timeout": 120,
        # DashScope's OpenAI-compatible endpoint accepts strings, not the token
        # ID arrays produced by langchain-openai's length-safe preprocessing.
        "check_embedding_ctx_length": False,
    }
    if embedding_dimensions:
        embedding_kwargs["dimensions"] = embedding_dimensions
    evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(**embedding_kwargs))
    metrics = [
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    ]
    dataset_rows = [
            {
                "user_input": sample["question"],
                "response": sample["answer"],
                "retrieved_contexts": sample["contexts"],
            }
            for sample in samples
        ]
    # Large evaluations are deliberately split into small judge batches. This
    # limits provider concurrency and prevents one slow request from cancelling
    # dozens of otherwise completed scores.
    scored: list[dict[str, float]] = []
    run_config = RunConfig(timeout=300, max_retries=3, max_wait=30, max_workers=2, seed=42)
    for start in range(0, len(dataset_rows), 5):
        dataset = EvaluationDataset.from_list(dataset_rows[start : start + 5])
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=True,
            batch_size=5,
        )
        rows = result.to_pandas().to_dict(orient="records")
        for offset, row in enumerate(rows):
            faithfulness = float(row["faithfulness"])
            relevancy = float(row["answer_relevancy"])
            if not math.isfinite(faithfulness) or not math.isfinite(relevancy):
                case_index = start + offset
                raise RuntimeError(f"Ragas returned an invalid score for case index {case_index}")
            scored.append({
                "faithfulness": round(faithfulness, 4),
                "answer_relevancy": round(relevancy, 4),
            })
    return scored


def _install_ragas_langchain_compatibility_shim() -> None:
    """Bridge a removed optional VertexAI import in LangChain Community 0.4.x.

    Ragas imports this legacy class while initialising its generic LangChain
    wrapper even when the active provider is OpenAI-compatible. The placeholder
    is never instantiated; it only keeps the optional-provider import lazy.
    """
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return
    try:
        __import__(module_name)
        return
    except ModuleNotFoundError:
        module = types.ModuleType(module_name)
        module.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[module_name] = module
