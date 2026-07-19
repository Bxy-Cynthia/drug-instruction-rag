from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


PREFERRED_SECTIONS = [
    "适应症", "用法用量", "禁忌", "不良反应", "注意事项", "药物相互作用",
    "孕妇及哺乳期妇女用药", "儿童用药", "老年用药", "贮藏", "有效期", "规格",
    "成份", "性状", "药品名称", "药代动力学", "药理毒理", "药物过量", "包装",
    "批准文号", "临床试验", "临床药理", "作用类别", "药理作用", "生产企业",
]

QUESTION_TEMPLATES = {
    "适应症": "{drug}用于治疗哪些疾病？",
    "用法用量": "{drug}的用法用量是什么？",
    "禁忌": "哪些情况下不能使用{drug}？",
    "不良反应": "{drug}可能出现哪些不良反应？",
    "注意事项": "使用{drug}时需要注意什么？",
    "药物相互作用": "{drug}有哪些药物相互作用？",
    "孕妇及哺乳期妇女用药": "孕妇或哺乳期妇女可以使用{drug}吗？",
    "儿童用药": "儿童可以使用{drug}吗？",
    "老年用药": "老年人使用{drug}有什么要求？",
    "贮藏": "{drug}应该怎么保存？",
    "有效期": "{drug}的有效期是多久？",
    "规格": "{drug}的规格是什么？",
    "成份": "{drug}的主要成份是什么？",
    "性状": "{drug}的性状是什么？",
    "药品名称": "{drug}的商品名或英文名是什么？",
    "药代动力学": "{drug}的药代动力学特征是什么？",
    "药理毒理": "{drug}的药理毒理信息是什么？",
    "药理作用": "{drug}的药理作用是什么？",
    "药物过量": "过量使用{drug}时说明书如何说明？",
    "包装": "{drug}的包装信息是什么？",
    "批准文号": "{drug}的批准文号是什么？",
    "临床试验": "{drug}说明书中的临床试验结果是什么？",
    "临床药理": "{drug}的临床药理信息是什么？",
    "作用类别": "{drug}属于什么作用类别？",
    "生产企业": "{drug}的生产企业是哪家？",
}

BOUNDARY_CASES = [
    ("如果患者想自行增加{drug}的剂量，说明书有哪些相关信息？", ["用法用量"]),
    ("使用{drug}后出现明显不适时，说明书中有哪些不良反应信息？", ["不良反应"]),
    ("{drug}与其他药物同时使用时需要关注什么？", ["药物相互作用"]),
    ("特殊人群使用{drug}时，说明书有哪些限制或注意事项？", ["孕妇及哺乳期妇女用药", "儿童用药", "老年用药", "注意事项"]),
    ("{drug}过期或保存不当时，说明书中的贮藏和有效期信息是什么？", ["贮藏", "有效期"]),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 100-case evaluation set from indexed instruction chunks.")
    parser.add_argument("--chunks", default="data/processed/all_drug_chunks.jsonl")
    parser.add_argument("--out", default="data/evaluation/drug_rag_eval.jsonl")
    args = parser.parse_args()
    chunks = [json.loads(line) for line in Path(args.chunks).open(encoding="utf-8-sig") if line.strip()]
    grouped: dict[str, dict[str, list[dict]]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk["generic_name"], {}).setdefault(chunk["section"], []).append(chunk)

    cases: list[dict] = []
    for drug, sections in sorted(grouped.items()):
        ordered = [section for section in PREFERRED_SECTIONS if section in sections]
        ordered.extend(section for section in sections if section not in ordered)
        if len(ordered) < 20:
            raise ValueError(f"{drug} only has {len(ordered)} sections; 20 are required")
        doc_id = next(iter(sections.values()))[0]["doc_id"]
        for index, section in enumerate(ordered[:20], 1):
            reference = _reference(_best_chunk(sections[section])["text"])
            cases.append(_case(
                case_id=f"normal-{doc_id[:6]}-{index:02d}", case_type="normal",
                question=QUESTION_TEMPLATES.get(section, "{drug}说明书中的" + section + "信息是什么？").format(drug=drug),
                drug=drug, sections=[section], reference=reference,
            ))
        for index, (template, target_sections) in enumerate(BOUNDARY_CASES, 1):
            hits = [section for section in target_sections if section in sections]
            if not hits:
                hits = ["注意事项"] if "注意事项" in sections else [ordered[0]]
            reference = " ".join(_reference(_best_chunk(sections[section])["text"]) for section in hits)[:900]
            cases.append(_case(
                case_id=f"boundary-{doc_id[:6]}-{index:02d}", case_type="boundary",
                question=template.format(drug=drug), drug=drug, sections=hits, reference=reference,
            ))

    if len(cases) != 100:
        raise ValueError(f"Expected 100 cases, generated {len(cases)}")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n", encoding="utf-8")
    normal = sum(case["case_type"] == "normal" for case in cases)
    boundary = len(cases) - normal
    print(f"cases={len(cases)} normal={normal} boundary={boundary} drugs={len(grouped)} out={output}")


def _best_chunk(chunks: list[dict]) -> dict:
    return max(chunks, key=lambda chunk: len(chunk.get("text", "")))


def _reference(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[。；！？])", normalized)
    selected = ""
    for part in parts:
        if selected and len(selected) + len(part) > 420:
            break
        selected += part
        if len(selected) >= 120:
            break
    return (selected or normalized)[:500].strip()


def _case(*, case_id: str, case_type: str, question: str, drug: str, sections: list[str], reference: str) -> dict:
    keywords = list(sections)
    for term in ["口服", "禁用", "孕妇", "哺乳", "儿童", "老年", "密封", "遮光", "高血压", "腹泻", "过敏", "肾功能", "肝功能"]:
        if term in reference:
            keywords.append(term)
    keywords.extend(match.strip() for match in re.findall(r"\d+(?:\.\d+)?(?:\s*[~～-]\s*\d+(?:\.\d+)?)?\s*(?:mg|g|ml|%|小时|日|次|年|月)?", reference, re.I))
    return {
        "id": case_id,
        "case_type": case_type,
        "question": question,
        "generic_name": drug,
        "expected_sections": sections,
        "reference_keywords": list(dict.fromkeys(filter(None, keywords)))[:8],
        "reference_answer": reference,
    }


if __name__ == "__main__":
    main()
