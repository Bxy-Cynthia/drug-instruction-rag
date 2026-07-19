# 评估报告说明

本目录保存不同阶段的 RAG 评估报告。报告内的 `generation_judge`、`settings`、`case_count` 和 `created_at` 用于追溯模型、数据集与运行参数。

## 正式与专题报告

| 文件 | 样本数 | 模型 | 用途 |
|---|---:|---|---|
| `eval_100_ragas.json` | 100 | `qwen3-max-2026-01-23` | 早期 100 条基线 |
| `eval_100_qwen35_ragas.json` | 100 | `qwen3.5-plus` | 路由与检索优化后的 100 条评估 |
| `retest_zero_relevancy_11_qwen3next.json` | 11 | `qwen3-next-80b-a3b-instruct` | 历史相关性为 0 的典型问题专题回归 |
| `retest_zero_relevancy_11_local.json` | 11 | 本地模板 | 不调用 Ragas 的检索回归，不作为正式 LLM 指标 |

## 小规模历史实验

- `latest.json`
- `latest_llm.json`
- `latest_ragas.json`
- `after_answer_split_ragas.json`

这些文件用于记录早期 8 条样本实验，不应与 100 条正式报告直接比较或合并。

## 使用原则

1. 只有相同数据集、相同模型、相同提示词和相同指标实现的报告才适合直接比较。
2. `--no-llm` 或 `--no-ragas` 产生的是本地代理指标，不等同于正式 Ragas LLM-as-a-Judge。
3. 分片报告合并后应删除临时分片，只保留最终报告。
4. 报告未完整落盘、包含空值或模型请求失败时，不应作为验收结果。
5. 正式对外结论应能够追溯到本目录中的原始 JSON 报告。
