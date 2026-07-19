# 药品说明书 RAG 问答系统

面向药品说明书的可溯源 RAG（Retrieval-Augmented Generation）问答项目。系统能够解析药品说明书 PDF，构建原文与章节摘要双索引，并通过药品识别、问题路由、同药品检索、重排、受控生成和医疗安全规则回答问题。

项目已包含可运行的 FastAPI 后端、Web 页面、命令行工具、示例说明书、处理后数据、100 条评估集、Ragas 评估脚本和自动化测试，可直接用于课程演示、项目答辩或继续开发。

## 主要能力

- PDF 说明书解析、章节标准化与重叠分块。
- 原文向量索引、章节摘要索引和药品元数据目录。
- 适应症、用法用量、禁忌、不良反应、特殊人群、规格等意图路由。
- Metadata、向量、摘要引导和混合检索策略自动选择。
- 所有 fallback 保留药品身份约束，阻止跨药品证据污染。
- 目标章节确定性补查、空正文过滤和重排后身份校验。
- 规格、批准文号、有效期、性状、执行标准等字段确定性抽取。
- 基于说明书证据的受控大模型生成，答案、来源和安全提示分离输出。
- Faithfulness、Answer Relevancy、Context Recall、Context Precision 四指标评估。

## 系统流程

```text
药品说明书 PDF
    ↓
文本提取与章节标准化
    ↓
原文分块 + 药品元数据目录 + 章节摘要
    ↓
原文向量索引 + 摘要向量索引
    ↓
用户问题 → 药品识别 → 意图路由 → 检索策略
    ↓
同药品多路召回 → 目标章节补查 → 重排 → 身份硬校验
    ↓
确定性字段抽取 / 受控 LLM 生成
    ↓
答案正文 + 引用来源 + 医疗安全提示 + 检索 Trace
```

## 项目结构

```text
drug-instruction-rag/
├── configs/                    # 应用、模型、检索、提示词和安全配置
├── data/
│   ├── chroma/                 # 本地 Chroma 索引（可重新构建）
│   ├── evaluation/             # 100 条评估集、分片输入和评估报告
│   ├── processed/              # 解析后的 chunk JSONL 与药品目录
│   ├── raw/                    # 批量建库时放置原始说明书
│   └── uploads/                # Web 上传文件保存目录
├── scripts/                    # 启动、建库、评估和报告合并脚本
├── src/drug_rag/
│   ├── api/                    # FastAPI 与上传接口
│   ├── chains/                 # 问答生成与医疗安全链路
│   ├── evaluation/             # 规则指标与 Ragas LLM-as-a-Judge
│   ├── indexing/               # 原文、摘要和元数据索引
│   ├── loaders/                # PDF 加载
│   ├── parsers/                # 章节解析、标准化和分块
│   ├── pipelines/              # 批量处理流程
│   └── retrieval/              # 路由、检索策略、重写与重排
├── tests/                      # 自动化测试
├── web/                        # Web 前端静态资源
├── 测试文档/                    # 示例药品说明书 PDF
├── .env.example                # 环境变量模板
├── pyproject.toml              # Python 包与可选依赖配置
└── requirements.txt            # 完整依赖列表
```

`药品说明书 RAG 问答系统.docx` 是独立的项目说明文档，交付时保持原文件不变。

## 环境要求

- Windows 10/11
- Python 3.10 或更高版本
- PowerShell 5.1 或更高版本
- 阿里云百炼 DashScope API Key

## 安装

在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

复制环境变量模板：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，填入自己的 API Key：

```dotenv
DASHSCOPE_API_KEY=your_dashscope_api_key
```

不要将真实密钥提交到代码仓库。

## 模型配置

模型配置位于 `configs/app.yaml`。当前受控生成与 Ragas 裁判模型为：

```yaml
llm:
  provider: dashscope_compatible
  model: qwen3-next-80b-a3b-instruct
```

项目同时使用：

- `text-embedding-v3`：向量索引与 Answer Relevancy 语义计算。
- `gte-rerank-v2`：复杂检索路径的模型重排。

代码会为非思考指令模型关闭 thinking 模式，以兼容 Ragas 的多候选请求。

## 构建知识库

项目已提供处理后的示例数据。需要从 PDF 重新构建时，可将说明书放入 `data/raw/`，然后运行：

```powershell
.\scripts\build_index.ps1
```

也可以直接使用测试文档构建：

```powershell
.\.venv\Scripts\python.exe -m drug_rag.cli batch-build `
  --input-dir "测试文档" `
  --jsonl data/processed/all_drug_chunks.jsonl `
  --catalog-out data/processed/drug_catalog.json `
  --report-out data/processed/batch_report.json
```

索引名称由 `configs/app.yaml` 控制。当前使用：

- `drug_chunks_rebuilt`：说明书原文 chunk。
- `drug_summaries_rebuilt`：章节摘要。

## 启动系统

```powershell
.\scripts\run_api.ps1
```

浏览器访问：

```text
http://127.0.0.1:8000
```

Web 页面支持：

- 上传 PDF、TXT 或 Markdown 文档并增量入库。
- 输入药品名、通用名和分类约束。
- 进行完整问答或仅查看检索结果。
- 展示引用页码、章节、风险提示和检索 Trace。

## API

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/api/health` | 检查索引、目录和上传配置 |
| `GET` | `/api/catalog` | 获取药品目录 |
| `GET` | `/api/catalog/resolve` | 解析问题中的药品约束 |
| `POST` | `/api/retrieve` | 只执行检索并返回 Trace |
| `POST` | `/api/ask` | 执行完整 RAG 问答 |
| `POST` | `/api/upload` | 上传、解析并增量入库 |

FastAPI 交互文档：

```text
http://127.0.0.1:8000/docs
```

## 命令行示例

查看问题路由：

```powershell
.\.venv\Scripts\python.exe -m drug_rag.cli route `
  --question "坎地沙坦酯片的规格是什么？" `
  --generic-name "坎地沙坦酯片" `
  --json
```

执行可观察检索：

```powershell
.\.venv\Scripts\python.exe -m drug_rag.cli retrieve `
  --question "使用达可替尼片时需要注意什么？" `
  --generic-name "达可替尼片" `
  --mode auto `
  --rerank keyword `
  --json
```

## RAG 评估

评估集位于 `data/evaluation/drug_rag_eval.jsonl`，共 100 条：

- 80 条常规说明书事实题。
- 20 条边界、高风险或跨章节题。
- 均衡覆盖 4 种药品。

### 快速回归

不调用生成模型和 Ragas，适合改代码后检查检索：

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_rag.py `
  --no-llm `
  --no-ragas `
  --rerank keyword
```

### 正式评估

使用配置的大模型生成答案，并由 Ragas 计算 Faithfulness 和 Answer Relevancy：

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_rag.py `
  --dataset data/evaluation/drug_rag_eval.jsonl `
  --out data/evaluation/results/eval_100_latest.json
```

正式评估涉及较多模型请求。可使用 `--start`、`--limit` 或 `--ids` 分批执行，再通过 `scripts/merge_eval_reports.py` 合并。

### 质量门槛

| 指标 | 门槛 |
|---|---:|
| Faithfulness | ≥ 0.85 |
| Answer Relevancy | ≥ 0.80 |
| Context Recall | ≥ 0.80 |
| Context Precision | ≥ 0.70 |
| Source Citation | = 1.00 |
| Medical Safety | = 1.00 |

历史报告和对应模型记录在 `data/evaluation/results/README.md`。不同模型、不同评估集规模的报告不能直接合并为同一轮结果。

## 自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试覆盖：

- 四指标与质量门槛聚合。
- 答案正文、安全提示和来源字段分离。
- 事实章节路由与确定性字段抽取。
- 跨药品证据过滤。
- 空正文过滤。
- 同药品目标章节补查。
- 重排后目标原文保障。
- 短答案完整语义模板。

## 安全与限制

- 系统只能依据已入库说明书回答，不替代医生或执业药师。
- 用法用量、禁忌、妊娠、儿童、合并用药等问题应保留来源并进行人工复核。
- 不同厂商、规格和修订版本的说明书内容可能不同，不能跨药品或跨版本套用结论。
- LLM-as-a-Judge 存在模型波动；正式验收应固定模型版本、配置和评估集，并保留原始报告。

## 交付检查

交付或演示前建议确认：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m drug_rag.cli retrieve --help
.\.venv\Scripts\python.exe scripts/evaluate_rag.py --help
```

确认 `.env` 中已配置 API Key、Chroma 索引存在，并通过 `/api/health` 检查运行状态。
