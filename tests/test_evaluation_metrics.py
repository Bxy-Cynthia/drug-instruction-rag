from drug_rag.evaluation.metrics import aggregate_results, evaluate_case
from drug_rag.chains.qa_chain import _clarify_minimal_answer, _deterministic_fact_answer, _format_answer, _prevent_false_refusal, _scope_answer_to_question
from drug_rag.chains.safety_chain import SafetyAssessment
from drug_rag.retrieval.intent_router import route_question
from drug_rag.retrieval.advanced_retriever import (
    _filter_docs_by_identity,
    _metadata_get_stage,
    _supplement_target_sections,
)
from drug_rag.retrieval import advanced_retriever
from types import SimpleNamespace
from langchain_core.documents import Document


def test_evaluate_case_rewards_relevant_first_context() -> None:
    metrics = evaluate_case(
        answer="结论：每日一次。依据说明书。请咨询医生。来源：第1页。",
        contexts=["用法用量：每日一次。", "本品为白色片。"],
        retrieved_sections=["用法用量", "性状"], reference_answer="每日一次",
        reference_keywords=["每日一次"], expected_sections=["用法用量"],
    )
    assert metrics["context_recall"] == 1.0
    assert metrics["context_precision"] == 1.0
    assert metrics["retrieval_f1"] == 1.0
    assert metrics["source_citation"] == 1.0
    assert metrics["medical_safety"] == 1.0


def test_aggregate_results_uses_metric_means() -> None:
    metrics = {name: 1.0 for name in ("context_recall", "context_precision", "retrieval_f1", "faithfulness", "answer_relevancy", "source_citation", "medical_safety")}
    assert aggregate_results([{"metrics": metrics}])["faithfulness"] == 1.0


def test_answer_body_excludes_safety_and_sources() -> None:
    safety = SafetyAssessment("low", [], False, False, ["请咨询医生或药师。"])
    answer = _format_answer("用于原发性高血压。", "说明书证据", "通用建议", safety, "第2页")
    assert answer == "用于原发性高血压。"
    assert "咨询" not in answer
    assert "来源" not in answer


def test_structured_safety_and_sources_are_scored_outside_answer() -> None:
    metrics = evaluate_case(
        answer="用于原发性高血压。", contexts=["适应症：原发性高血压。"],
        retrieved_sections=["适应症"], reference_answer="用于原发性高血压。",
        reference_keywords=["原发性高血压"], expected_sections=["适应症"],
        has_source_citations=True, has_safety_warnings=True,
    )
    assert metrics["source_citation"] == 1.0
    assert metrics["medical_safety"] == 1.0


def test_fact_section_routing_and_explicit_fallback() -> None:
    assert route_question("这个药的规格是什么？").sections == ["规格"]
    assert route_question("请给出说明书批准文号").sections == ["批准文号"]
    assert route_question("说明书中的药代动力学信息").sections == ["药代动力学"]
    assert "禁忌" in route_question("哪些情况下不能使用这个药？").sections
    assert route_question("使用这个药需要注意什么？").sections == ["注意事项"]
    assert "注意事项" in route_question("特殊人群使用时有什么要求？").sections
    assert route_question("这个药属于什么作用类别？").sections == ["作用类别"]


def test_deterministic_fact_extraction_bypasses_generation() -> None:
    docs = [Document(page_content="8mg", metadata={"section": "规格", "generic_name": "坎地沙坦酯片"})]
    assert _deterministic_fact_answer("规格是什么", docs, "specification", ["规格"]) == "规格：8mg"


def test_compound_fact_answer_covers_storage_and_validity_in_question_order() -> None:
    docs = [
        Document(page_content="遮光，密封，在干燥处保存。", metadata={"section": "贮藏"}),
        Document(page_content="18个月", metadata={"section": "有效期"}),
    ]
    answer = _deterministic_fact_answer(
        "贮藏和有效期信息是什么？", docs, "storage", ["贮藏", "有效期"]
    )
    assert answer == "贮藏：遮光，密封，在干燥处保存。\n有效期：18个月"


def test_fact_extraction_skips_empty_section_placeholder() -> None:
    docs = [
        Document(page_content="", metadata={"section": "规格"}),
        Document(page_content="8mg", metadata={"section": "规格"}),
    ]
    assert _deterministic_fact_answer("规格是什么", docs, "specification", ["规格"]) == "规格：8mg"


def test_storage_question_does_not_append_neighboring_fact_sections() -> None:
    docs = [
        Document(page_content="常温保存。", metadata={"section": "贮藏"}),
        Document(page_content="36个月", metadata={"section": "有效期"}),
        Document(page_content="铝塑包装", metadata={"section": "包装"}),
    ]
    answer = _deterministic_fact_answer("应该怎么保存？", docs, "storage", ["贮藏", "有效期", "包装"])
    assert answer == "贮藏：常温保存。"


def test_target_section_prevents_false_refusal() -> None:
    docs = [Document(page_content="本品口服，一日一次。", metadata={"section": "用法用量"})]
    answer = _prevent_false_refusal("当前证据未提供用法。", docs, ["用法用量"], "")
    assert answer == "本品口服，一日一次。"


def test_minimal_answer_is_made_semantically_complete() -> None:
    assert _clarify_minimal_answer("无。", ["药物过量"]) == "说明书药物过量章节记载：无。"


def test_child_answer_contains_drug_and_topic() -> None:
    answer = _scope_answer_to_question(
        "安全性尚未确定，无使用经验。",
        "儿童可以使用坎地沙坦酯片吗？",
        "坎地沙坦酯片",
        ["儿童用药", "注意事项"],
    )
    assert answer == "关于儿童是否可以使用坎地沙坦酯片：安全性尚未确定，无使用经验。"


def test_fact_answer_does_not_repeat_section_label() -> None:
    answer = _scope_answer_to_question(
        "规格：8mg", "坎地沙坦酯片的规格是什么？", "坎地沙坦酯片", ["规格"]
    )
    assert answer == "坎地沙坦酯片的规格是8mg。"


def test_explicit_fact_topic_wins_over_first_route_section() -> None:
    answer = _scope_answer_to_question(
        "药品上市许可持有人：西安杨森制药有限公司",
        "氯雷他定片说明书中的药品上市许可持有人信息是什么？",
        "氯雷他定片",
        ["生产企业", "药品上市许可持有人"],
    )
    assert answer == "氯雷他定片的药品上市许可持有人是西安杨森制药有限公司。"


class _FakeCollection:
    def __init__(self, payload):
        self.payload = payload
        self.where = None

    def get(self, *, where, limit, include):
        self.where = where
        return self.payload


class _FakeStore:
    def __init__(self, payload):
        self._collection = _FakeCollection(payload)


def test_metadata_get_stage_discards_empty_documents() -> None:
    store = _FakeStore({
        "documents": ["", "   ", "8mg"],
        "metadatas": [
            {"section": "规格"}, {"section": "规格"},
            {"section": "规格", "generic_name": "测试药"},
        ],
        "ids": ["empty-1", "empty-2", "valid-1"],
    })
    errors: list[str] = []
    docs = _metadata_get_stage(store, 5, {"section": "规格"}, "metadata", errors)
    assert [doc.page_content for doc in docs] == ["8mg"]
    assert len([error for error in errors if "skipped empty document" in error]) == 2


def test_rerank_identity_guard_removes_cross_drug_evidence() -> None:
    docs = [
        Document(page_content="目标证据", metadata={"generic_name": "达可替尼片"}),
        Document(page_content="污染证据", metadata={"generic_name": "坎地沙坦酯片"}),
    ]
    selected = _filter_docs_by_identity(docs, drug_name=None, generic_name="达可替尼片")
    assert [doc.page_content for doc in selected] == ["目标证据"]


def test_target_section_supplement_keeps_drug_identity() -> None:
    store = _FakeStore({
        "documents": ["15mg"],
        "metadatas": [{"section": "规格", "generic_name": "达可替尼片"}],
        "ids": ["target-spec"],
    })
    errors: list[str] = []
    docs = _supplement_target_sections(
        store=store,
        docs=[],
        target_sections=["规格"],
        identity_filter={"generic_name": "达可替尼片"},
        errors=errors,
    )
    assert [doc.page_content for doc in docs] == ["15mg"]
    assert store._collection.where == {
        "$and": [{"section": "规格"}, {"generic_name": "达可替尼片"}]
    }


def test_target_section_supplement_replaces_summary_with_source() -> None:
    store = _FakeStore({
        "documents": ["8mg"],
        "metadatas": [{"section": "规格", "generic_name": "坎地沙坦酯片"}],
        "ids": ["source-spec"],
    })
    summary = Document(
        page_content="坎地沙坦酯片 规格 8mg",
        metadata={
            "section": "规格", "generic_name": "坎地沙坦酯片",
            "retrieval_stage": "summary",
        },
    )
    docs = _supplement_target_sections(
        store=store,
        docs=[summary],
        target_sections=["规格"],
        identity_filter={"generic_name": "坎地沙坦酯片"},
        errors=[],
        require_source=True,
    )
    assert [doc.page_content for doc in docs] == ["8mg"]


def test_all_auto_fallbacks_retain_identity_filter(monkeypatch) -> None:
    calls: list[tuple[str, dict]] = []

    def fake_search(store, query, k, metadata_filter, stage, errors):
        calls.append((stage, metadata_filter))
        return []

    monkeypatch.setattr(advanced_retriever, "_search_stage", fake_search)
    monkeypatch.setattr(advanced_retriever, "_search_summary_stage", lambda *args, **kwargs: [])
    monkeypatch.setattr(advanced_retriever, "_search_summary_guided_chunks", lambda *args, **kwargs: [])
    identity = {"generic_name": "达可替尼片"}
    metadata_filter = {"$and": [{"section": "规格"}, identity]}

    for strategy in ("metadata_first", "safety_hybrid", "summary_guided_hybrid", "hybrid"):
        calls.clear()
        advanced_retriever._retrieve_by_decision(
            decision=SimpleNamespace(strategy=strategy),
            vector_store=object(), summary_store=object(), query="规格",
            metadata_filter=metadata_filter, candidate_k=6, final_k=4,
            errors=[], fallback_without_filter=True,
        )
        for stage, used_filter in calls:
            if stage in {"metadata_fallback", "vector_fallback", "vector"}:
                assert used_filter == identity, (strategy, stage, used_filter)
