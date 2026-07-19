import json
from collections import Counter
from pathlib import Path


def test_evaluation_dataset_has_expected_size_and_distribution() -> None:
    path = Path("data/evaluation/drug_rag_eval.jsonl")
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    assert len(rows) == 100
    assert Counter(row["case_type"] for row in rows) == {"normal": 80, "boundary": 20}
    assert sorted(Counter(row["generic_name"] for row in rows).values()) == [25, 25, 25, 25]
    assert len({row["id"] for row in rows}) == 100
    assert len({row["question"] for row in rows}) == 100


def test_evaluation_dataset_required_fields_are_populated() -> None:
    rows = [json.loads(line) for line in Path("data/evaluation/drug_rag_eval.jsonl").open(encoding="utf-8") if line.strip()]
    required = {"id", "case_type", "question", "generic_name", "expected_sections", "reference_keywords", "reference_answer"}
    for row in rows:
        assert required <= row.keys()
        assert row["question"].strip()
        assert row["expected_sections"]
        assert row["reference_keywords"]
        assert row["reference_answer"].strip()
