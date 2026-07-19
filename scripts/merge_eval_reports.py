from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

from drug_rag.config import load_yaml


METRICS = (
    "context_recall", "context_precision", "retrieval_f1", "faithfulness",
    "answer_relevancy", "source_citation", "medical_safety",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge completed RAG evaluation shard reports.")
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--dataset", default="data/evaluation/drug_rag_eval.jsonl")
    parser.add_argument("--config", default="configs/app.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-count", type=int, default=100)
    args = parser.parse_args()
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.reports]
    cases = [case for report in reports for case in report["cases"]]
    if len(cases) != args.expected_count or len({case["id"] for case in cases}) != args.expected_count:
        raise ValueError(
            f"Merged reports must contain exactly {args.expected_count} unique cases"
        )
    labels = {
        row["id"]: row.get("case_type", "unknown")
        for row in (json.loads(line) for line in Path(args.dataset).open(encoding="utf-8") if line.strip())
    }
    for case in cases:
        case["case_type"] = labels.get(case["id"], "unknown")
    summary = _summary(cases)
    by_case_type = {
        case_type: _summary([case for case in cases if case["case_type"] == case_type])
        for case_type in sorted(set(labels.values()))
    }
    thresholds = load_yaml(args.config)["evaluation"]["thresholds"]
    gates = {
        name: {"score": summary[name], "threshold": float(value), "passed": summary[name] >= float(value)}
        for name, value in thresholds.items()
    }
    output = {
        "created_at": datetime.now().astimezone().isoformat(),
        "case_count": len(cases),
        "shard_count": len(reports),
        "generation_judge": reports[0].get("generation_judge"),
        "summary": summary,
        "summary_by_case_type": by_case_type,
        "quality_gates": gates,
        "passed": all(gate["passed"] for gate in gates.values()),
        "cases": cases,
    }
    Path(args.out).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("case_count", "summary", "summary_by_case_type", "quality_gates", "passed")}, ensure_ascii=False, indent=2))


def _summary(cases: list[dict]) -> dict[str, float]:
    return {
        metric: round(mean(float(case["metrics"][metric]) for case in cases), 4)
        for metric in METRICS
    }


if __name__ == "__main__":
    main()
