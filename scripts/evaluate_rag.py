from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from drug_rag.chains.qa_chain import answer_question_with_trace
from drug_rag.config import deep_get, load_yaml
from drug_rag.evaluation.metrics import aggregate_results, evaluate_case
from drug_rag.evaluation.ragas_judge import evaluate_generation_with_ragas
from drug_rag.indexing.vector_index import load_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers on a labeled JSONL set.")
    parser.add_argument("--dataset", default="data/evaluation/drug_rag_eval.jsonl")
    parser.add_argument("--config", default="configs/app.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--mode", default="auto", choices=("auto", "vector", "metadata", "summary", "hybrid"))
    parser.add_argument("--rerank", default="auto", choices=("auto", "none", "keyword", "model"))
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--start", type=int, default=0, help="Zero-based dataset row to start from.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of rows to evaluate.")
    parser.add_argument(
        "--ids",
        default=None,
        help="Comma-separated case IDs to evaluate; applied before start/limit.",
    )
    parser.add_argument("--no-llm", action="store_true", help="Use the local answer template and avoid generation API calls.")
    parser.add_argument("--no-ragas", action="store_true", help="Skip the Ragas LLM judge and retain lexical proxy scores.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    embedding = config.get("embedding", {})
    llm = config.get("llm", {})
    rerank = config.get("rerank", {})
    store_args = dict(
        persist_dir=deep_get(config, "paths.chroma_dir", "data/chroma"),
        embedding_provider=embedding.get("provider", "hash"),
        embedding_model=embedding.get("model"),
        dimensions=embedding.get("dimensions", 512),
        embedding_base_url=embedding.get("base_url"),
        embedding_api_key_env=embedding.get("api_key_env", "DASHSCOPE_API_KEY"),
    )
    vector_store = load_vector_store(collection=deep_get(config, "index.chunk_collection", "drug_chunks"), **store_args)
    summary_store = load_vector_store(collection=deep_get(config, "index.summary_collection", "drug_summaries"), **store_args)

    cases = [json.loads(line) for line in Path(args.dataset).open(encoding="utf-8-sig") if line.strip()]
    if args.ids:
        requested_ids = [item.strip() for item in args.ids.split(",") if item.strip()]
        requested_set = set(requested_ids)
        cases = [case for case in cases if str(case.get("id", "")) in requested_set]
        found_ids = {str(case.get("id", "")) for case in cases}
        missing_ids = [case_id for case_id in requested_ids if case_id not in found_ids]
        if missing_ids:
            parser.error(f"Unknown case IDs: {', '.join(missing_ids)}")
    if args.start < 0:
        parser.error("--start must be >= 0")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be > 0")
    cases = cases[args.start : args.start + args.limit if args.limit is not None else None]
    rows = []
    ragas_samples = []
    for index, case in enumerate(cases, 1):
        result = answer_question_with_trace(
            question=case["question"], vector_store=vector_store, summary_store=summary_store,
            top_k=args.top_k, mode=args.mode, rerank=args.rerank,
            use_llm=not args.no_llm and llm.get("provider", "none") not in {"none", "off", "false"},
            llm_provider=llm.get("provider", "none"), llm_model=llm.get("model"),
            llm_base_url=llm.get("base_url"), llm_api_key_env=llm.get("api_key_env", "DASHSCOPE_API_KEY"),
            llm_temperature=float(llm.get("temperature", 0.1)),
            rerank_model_provider=rerank.get("provider", "none"), rerank_model_name=rerank.get("model", "gte-rerank-v2"),
            rerank_model_endpoint=rerank.get("endpoint"), rerank_model_api_key_env=rerank.get("api_key_env", "DASHSCOPE_API_KEY"),
            rerank_model_timeout=int(rerank.get("timeout", 30)), rerank_model_strategies=rerank.get("use_for_strategies"),
            preserve_preferred_sections=bool(rerank.get("preserve_preferred_sections", True)),
            drug_name=case.get("drug_name"), generic_name=case.get("generic_name"), category=case.get("category"),
        )
        contexts = [getattr(doc, "page_content", "") for doc in result.trace.docs]
        sections = [str(getattr(doc, "metadata", {}).get("section", "")) for doc in result.trace.docs]
        metrics = evaluate_case(
            answer=result.answer, contexts=contexts, retrieved_sections=sections,
            reference_answer=case["reference_answer"], reference_keywords=case.get("reference_keywords", []),
            expected_sections=case.get("expected_sections", []),
            has_source_citations=bool(result.trace.results),
            has_safety_warnings=bool(result.safety.warnings),
        )
        result_payload = result.to_dict()
        rows.append({"id": case.get("id", str(index)), "question": case["question"], "answer": result.answer,
                     "reference_answer": case["reference_answer"], "retrieved_sections": sections,
                     "retrieved_chunk_ids": [item.chunk_id for item in result.trace.results],
                     "safety_warnings": result_payload["safety_warnings"], "sources": result_payload["sources"],
                     "metrics": metrics})
        ragas_samples.append({"question": case["question"], "answer": result.answer, "contexts": contexts})
        print(f"[{index}/{len(cases)}] {case['question']} -> F1={metrics['retrieval_f1']:.4f}")

    judge_method = "lexical_proxy"
    if not args.no_ragas and not args.no_llm:
        print("Running Ragas LLM-as-a-Judge: Faithfulness + Answer Relevancy ...")
        judge_scores = evaluate_generation_with_ragas(
            ragas_samples,
            llm_model=llm.get("model"), llm_base_url=llm.get("base_url"),
            api_key_env=llm.get("api_key_env", "DASHSCOPE_API_KEY"),
            embedding_model=embedding.get("model", "text-embedding-v3"),
            embedding_base_url=embedding.get("base_url"),
            embedding_dimensions=embedding.get("dimensions"),
        )
        for row, scores in zip(rows, judge_scores):
            row["metrics"].update(scores)
        judge_method = "ragas_llm_as_a_judge"

    thresholds = deep_get(config, "evaluation.thresholds", {})
    summary = aggregate_results(rows)
    gates = {name: {"score": summary.get(name, 0.0), "threshold": float(value),
                    "passed": summary.get(name, 0.0) >= float(value)} for name, value in thresholds.items()}
    report = {"created_at": datetime.now().astimezone().isoformat(), "settings": vars(args),
              "generation_judge": {"method": judge_method, "llm_model": llm.get("model") if judge_method.startswith("ragas") else None,
                                   "embedding_model": embedding.get("model") if judge_method.startswith("ragas") else None},
              "summary": summary, "quality_gates": gates, "passed": all(item["passed"] for item in gates.values()), "cases": rows}
    out = Path(args.out or f"data/evaluation/results/eval_{datetime.now():%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "quality_gates": gates, "passed": report["passed"], "report": str(out)}, ensure_ascii=False, indent=2))
    if gates and not report["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
