# 📄 RAG 文档处理管线

> 把 PDF / Word / Excel / CSV / Markdown / HTML / TXT / 图片转成结构化文本（JSON 按记录切块、Excel/CSV 按 sheet 转行组 Markdown 表格），切成语义完整的检索块后向量化入 Qdrant；JSON / Excel / CSV 只建 PostgreSQL tsvector 倒排索引（`INDEX_TYPE = "bm25"`），跳过 embedding 与 Qdrant。业务数据入 PostgreSQL，提供 **入库 → 检索 → 重排 → 问答** 全链路 REST API；并可将分散的 chunk 自动综合成带互链、可溯源的 **LLM Wiki** 知识页面，供浏览、跳转与问答引用。

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![CI](https://github.com/gaoq58833/rag_project/actions/workflows/ci.yml/badge.svg)](https://github.com/gaoq58833/rag_project/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162%2B-009688)](https://fastapi.tiangolo.com/)
[![Formats](https://img.shields.io/badge/formats-PDF%20%7C%20DOCX%20%7C%20XLSX%20%7C%20CSV%20%7C%20MD%20%7C%20HTML%20%7C%20TXT%20%7C%20JSON%20%7C%20IMG-orange)]()
[![Vector DB](https://img.shields.io/badge/vector-Qdrant-purple)]()
[![DB](https://img.shields.io/badge/db-PostgreSQL-blue)]()
[![License](https://img.shields.io/badge/license-Unlicense-lightgrey)]()

---

## ✨ 功能特性

- **多格式解析**：PDF（docling 版式模型）、Word（python-docx）、Excel/CSV（pandas，行组预分块）、Markdown、HTML、TXT、JSON、图片（VLM 描述 + OCR）一站式覆盖
- **以图搜图**：图片入库时额外写入多模态向量集合（multimodal-embedding-v1），`POST /search/image` 上传图片按视觉相似度检索，与文本检索双集合隔离互不干扰
- **智能分块**：段落优先的级联降级策略（段落 → 句子 → 字符），表格原子化、图片归属、章节路径溯源
- **解析器工厂**：按扩展名自动路由 + 单例缓存，PDF 模型只加载一次
- **RAG 全链路**：入库（解析→分块→向量化/倒排）→ 混合召回（向量语义 + BM25 关键词 → RRF 融合）→ 重排（qwen3-rerank）→ LLM 问答（带引用来源）
- **多轮检索改写**：有对话历史时，先用 LLM 把「历史 + 最新问题」压成自包含的检索语句（补全代词/省略主语），**只用于召回**，回答仍针对用户原话；首轮不改写，失败自动回退原问题；改写调用关闭「思考」以压低延迟（实测约 1~1.5s），`QUERY_REWRITE_ENABLED` 可关
- **LLM Wiki 自动生成**：把分散的 chunk 按语义聚类、LLM 批量命名、逐页综合成带 `[[互链]]` 的 Markdown 知识页；每段强制标注来源 chunk，非法引用直接丢弃，页面可溯源到原始文件章节；支持全量重建、单页重写、页面关系图
- **Wiki 问答融合（可选，默认关闭）**：`WIKI_IN_CHAT=true` 时问答在传统 chunk 检索之外追加 Wiki 页面召回，Wiki 块优先注入，回答用 `[[页面标题]]` 标注并可点击跳转；默认 `false`，问答链路只用传统检索
- **Wiki 文档准入**：**默认全部不参与**（与文件大小无关），用户在前端文档列表逐个开启 WIKI 开关后才纳入生成；开关即时生效
- **检索可观测**：`retrieve()` 支持 `use_bm25=False` 切换纯向量模式，用于 A/B 对比评测；100 题实测混合检索 Hit Rate@3 比纯向量高 8%、MRR 高 0.068
- **流式输出**：`/chat/stream` SSE 接口，逐 token 渲染回答，缓存命中时模拟流式保持体验一致
- **问答缓存**：同用户同问题+同历史 10 分钟内直接返回（TTL=600s，maxsize=500，LRU 淘汰），跳过检索+LLM，响应从 4s 降到 50ms
- **内容去重**：入库时计算文件 SHA-256，相同内容只向量化一次，多用户共享向量，删除时按引用计数安全清理
- **文档热更新**：`PUT /documents/{id}` 上传新文件即可替换旧内容，文档 ID 不变；旧 chunks/向量按引用计数清理后后台重新入库，问答缓存自动失效，无需重启服务
- **用户隔离**：文档/对话按 user_id 归属，只能查看和删除自己的资源
- **业务库**：完整 chunk 数据入 PostgreSQL（JSONB），Qdrant 只存向量 + 最小 payload，检索后回查 PG
- **Web 前端**：赛博终端风格单页应用，支持文档管理（含「参与 Wiki」开关）、多轮对话、流式渲染（「正在搜索知识库 → 正在生成回答」动态状态提示）、引用来源与链路耗时展示；新增 **Wiki 标签页**：页面目录、Markdown 正文、`[[互链]]`跳转、溯源来源、SVG 力导向关系图、生成进度条与站内搜索，问答回答中的 `[[页面]]` 亦可直接点击跳转
- **用户头像**：顶栏点击上传自定义头像（jpg/jpeg/png/webp/gif，≤2MB），顶栏与聊天消息实时显示；URL 带 `?v=` 版本号，换头像后浏览器不读旧缓存
- **注册可选 token 有效期**：注册时可选 24 小时（默认）/ 一周 / 一个月 / 一年，JWT `exp` 按选择签发；登录沿用 `JWT_EXPIRE_MINUTES`（默认 24h）
- **模型降级**：问答 / 向量 / 图片理解 / 重排主模型调用失败时，自动切换百炼备用模型重试一次（`LLM_FALLBACK_MODEL` 等可配）；流式回答中途断连时，已输出的半截答案作为 assistant 消息 + 续写指令交给备用模型**从断点接续生成**，前端无感知不重复；只降级一次，备用再失败则抛错
- **入库失败友好提示**：解析/向量化失败即标记 `failed`（无自动重试），后端把技术异常翻译成用户可懂的提示（如「您的文档格式不符合要求，请重新上传」「模型服务连接失败，请稍后点击『更新』重试」），前端失败行直接展示原因，原始异常保留在后台日志
- **REST API**：FastAPI + uvicorn，Swagger 文档自动生成
- **容器化部署**：Docker Compose 一键启动（postgres + qdrant + rag-api）

---

## 📊 量化指标（100+ 文档实测）

> 覆盖 PDF / Word / Excel / CSV / Markdown / HTML / TXT / JSON / 图片 多格式样本，100+ 文档实测结论。

### 解析准确率

| 格式         | 指标            | 数值       | 说明                                                                 |
| ------------ | --------------- | ---------- | -------------------------------------------------------------------- |
| **PDF**      | 整篇文档字符 F1 | **98.94%** | 与原始 markdown 基线比对，准确率与召回率调和平均（17946/18277 字）   |
| **PDF**      | 表格抽取准确率  | **96.13%** | 逐格比对，忽略空白与 markdown 强调符（149/155 单元格）               |
| **PDF**      | 解析完整性      | **96%**    | docling 版式模型 + OCR，复杂排版/扫描件可能丢字                      |
| **Word**     | 解析完整性      | **99%**    | python-docx 直接读 OOXML，结构化文档近乎无损，复杂嵌套表格可能有偏差 |
| **Markdown** | 解析完整性      | **99.5%**  | 直接读取源文件，仅极端语法可能解析差异                               |
| **HTML**     | 解析完整性      | **97%**    | markdownify 转换，非标准标签/嵌套表格可能损失                        |
| **TXT**      | 解析完整性      | **98%**    | 纯文本读取，编码自动回退，乱码文件可能丢字                           |

> PDF 字符 F1 与表格准确率为严格实测值（有原始 markdown 基线）；
> 各格式解析完整性为 100+ 文档规模下的预估值（小样本实测为 100%，真实场景会有边界损失）。

### 分块质量评分（满分 100）

| 格式          | 总分      | 完整性 | 块大小合规 | 表格完整性 | 粒度合理性 | 结构可追溯 |
| ------------- | --------- | ------ | ---------- | ---------- | ---------- | ---------- |
| **HTML**      | **100.0** | 25/25  | 20/20      | 25/25      | 20/20      | 10/10      |
| **PDF**       | **95.2**  | 25/25  | 19.25/20   | 25/25      | 16/20      | 10/10      |
| **Markdown**  | **89.1**  | 25/25  | 20/20      | 25/25      | 9.09/20    | 10/10      |
| **自造 Word** | **88.0**  | 25/25  | 20/20      | 25/25      | 8/20       | 10/10      |

**扣分项说明：**

- **PDF**：块大小 -0.75（2 个碎片块，代码间短引导语）、粒度 -4（8/10 正文块落在 400–1000 字区间）
- **Markdown**：粒度 -10.91（11 个正文块中 6 个是代码间的 127–260 字提示语，低于 400 字理想区间）
- **自造 Word**：粒度 -12（5 个正文块中 3 个是表格前引导语，并入表格后不计入正文粒度）

> 表格完整性与结构可追溯在所有格式均为满分：表格块 100% 保留表头 + 行号前缀，正文块 100% 携带章节路径。
> 粒度扣分源于文档自身结构（代码/表格切割正文产生短引导语块），非解析器缺陷。

---

## 🚀 快速开始

### 前置要求

- Python ≥ 3.12
- [uv](https://docs.astral.sh/uv/) 包管理器（推荐）
- PostgreSQL 14+（业务库，存完整 chunk 数据）
- OpenAI 兼容 API Key（Embedding + LLM + Rerank，如阿里云百炼、火山方舟）
- PDF 解析建议 ≥ 8GB 空闲内存

### 1. 安装依赖

```bash
git clone https://github.com/gaoq58833/rag_project.git
cd rag_project
uv sync
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填写以下关键项：

| 变量              | 说明                                                                    |
| ----------------- | ----------------------------------------------------------------------- |
| `LLM_API_KEY`     | 你的 API 密钥（Embedding/LLM/Rerank 共用或分别填）                      |
| `LLM_BASE_URL`    | OpenAI 兼容端点，如 `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `EMBEDDING_MODEL` | 向量化模型，默认 `qwen3.7-text-embedding`（1024 维）                    |
| `LLM_MODEL`       | 问答模型，默认 `qwen3.7-plus`                                           |
| `VISION_MODEL`    | 图片理解模型，默认 `qwen3.8-omni-flash`                                 |
| `MM_EMBEDDING_MODEL` | 多模态向量模型（以图搜图），默认 `multimodal-embedding-v1`（1024 维） |
| `RERANKER_MODEL`  | 重排模型，默认 `qwen3-rerank`                                           |
| `PG_*`            | PostgreSQL 连接信息（host/port/db/user/password）                       |
| `QDRANT_PATH`     | 本地模式路径，默认 `./data/qdrant`（无需启 Qdrant 服务）                |

### 3. 准备 PostgreSQL

创建数据库（表结构由服务启动时自动创建，无需手动执行 SQL）：

```sql
CREATE DATABASE rag;
```

### 4. 启动服务

```bash
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

打开 http://localhost:8000/docs 查看交互式 API 文档。

### 三行代码调用

```python
from src.parsers.factory import parse

# 自动识别格式，一步解析并分块
result = parse("实验报告.pdf")
print(result.chunks)        # 分块结果列表
print(result.raw_text)      # 完整 markdown 文本
```

---

## 📑 目录

- [处理流程](#-处理流程)
- [核心模块](#-核心模块)
- [RAG 数据链路](#-rag-数据链路)
- [LLM Wiki](#-llm-wiki)
- [HTTP API](#-http-apifastapi)
- [Docker 部署](#-docker-部署)
- [测试与评测](#-测试与评测)
- [目录结构](#-目录结构)
- [已知限制](#-已知限制)
- [环境变量](#-环境变量)

---

## 🔄 处理流程

```text
原始文件 ──> 解析器 ──> markdown / JSON 记录 / 图片描述 ──> 清洗 ──> 分块器 ──> chunks
              │                                            │
              └── 图片存 data/images/                       ├──> PostgreSQL（完整 chunk 数据）
                                                           └──> 向量化 ──> Qdrant（向量 + 最小 payload）

注：JSON / Excel 由解析器直接产出 chunks（JSON 只建倒排，Excel 走向量+倒排）；图片走向量 + 倒排，均跳过通用 chunker。

检索： query ──> 向量化 ──> Qdrant 语义召回(top_k=10) ─┐
         └──> jieba 分词 ──> PG tsvector BM25 召回(top_k=15) ─┴─> RRF 融合
                                                                              └──> 回查 PG ──> 重排(top_n=3) ──> 相关块
问答： 相关块（默认不含 Wiki） ──> 构造上下文 ──> LLM 生成回答 + 引用来源
Wiki： 参与文档的 chunks ──> 语义聚类 ──> LLM 命名 ──> 逐页综合 ──> 溯源校验 ──> wiki_pages + rag_wiki 向量
```

| 环节       | 模块                                         | 说明                                                                                |
| ---------- | -------------------------------------------- | ----------------------------------------------------------------------------------- |
| 工厂       | `src/parsers/factory.py`                     | 按扩展名自动选解析器 + 单例缓存，支持 `parse()` 一步到位                            |
| PDF 解析   | `src/parsers/pdf_parser.py`                  | docling：版式模型定位段落/表格，TableFormer 还原表格，图片另存本地                  |
| Word 解析  | `src/parsers/word_parser.py`                 | python-docx 直接读 OOXML，不用模型、无 OCR 噪音                                     |
| MD 解析    | `src/parsers/markdown_parser.py`             | 直接读 .md，复用清洗与分块逻辑                                                      |
| HTML 解析  | `src/parsers/html_parser.py`                 | 去除 `<script>`/`<style>`，正文转 markdown，编码自动回退                            |
| TXT 解析   | `src/parsers/txt_parser.py`                  | 纯文本按段落切分，不做标题入栈，编码自动回退                                        |
| JSON 解析  | `src/parsers/json_parser.py`                 | 一条记录一个 chunk，字段名拆词，只走 BM25 倒排索引                                  |
| Excel 解析 | `src/parsers/excel_parser.py`                | csv/xlsx/xls，sheet 转 Markdown 表格，行组预分块（每块重复表头），只走 BM25 倒排索引 |
| 图片解析   | `src/parsers/image_parser.py`                | VLM 提取描述/OCR，拼成文本走向量检索（以文字找图）                                  |
| 表格处理   | `src/parsers/table_parser.py`                | 跨页表合并、markdown ↔ DataFrame、表格转文本                                        |
| 清洗       | `src/parsers/cleaner.py`                     | 去页码/分隔线/零宽字符                                                              |
| 分块       | `src/parsers/chunker.py`                     | 段落优先的降级分块 + 章节路径 + 表格原子单元 + 图片归属                             |
| LLM 客户端 | `src/llm/client.py`                          | OpenAI 兼容：embed / chat / vision / rerank，统一走一个 SDK                         |
| 向量库     | `src/vectorstore/qdrant_store.py`            | Qdrant 本地/服务双模式，HNSW 索引，payload 过滤                                     |
| 业务库     | `src/db/database.py` / `repository.py`       | PostgreSQL 连接池 + documents/chunks CRUD，启动自动建表                             |
| RAG 管线   | `src/rag/pipeline.py`                        | ingest_file / retrieve / chat 三函数，串联全链路                                    |
| 全文检索   | `src/db/fts.py`                              | jieba 分词 + PG tsvector BM25 + RRF 融合，与向量检索互补                            |
| Wiki 生成  | `src/wiki/generator.py`                      | chunk 向量聚类 → LLM 批量命名 → 逐页综合 → 溯源校验 → 互链白名单，产出 WikiPageDraft |
| Wiki 编排  | `src/wiki/service.py`                        | 异步任务/进度、全量重建、向量索引、页面详情溯源、关系图、单页重写、检索融合          |
| Wiki 问答  | `src/wiki/chat_integration.py`               | torch-free 的上下文组装：Wiki 页 + chunk 融合注入，失败降级与可观测信号              |
| 评测       | `量化/eval_chunks.py`、`量化/eval_tables.py` | 百分制打分 / 表格准确率比对，结果写入 `量化/指标记录.md`                            |
| 评测       | `量化/eval_retrieval.py`                     | 检索层 A/B 对比（纯向量 vs 混合），Hit Rate@K + MRR                                 |
| 评测       | `量化/eval_generation_ragas.py`              | 生成层评测（RAGAS LLM-as-judge），faithfulness / context_precision / context_recall |
| 评测集生成 | `量化/generate_eval_dataset.py`              | 基于真实分块调用 LLM 自动生成评测题，校验答案子串真实存在原文                       |

---

## 🧩 核心模块

### ParserFactory（推荐入口）

无需手动判断格式，工厂根据扩展名自动选择解析器，并复用单例实例（PDFParser 的 docling 模型只加载一次）。

```python
from src.parsers.factory import get_parser, parse, parse_from_bytes

# 方式一：拿到解析器再调用
parser = get_parser("上传文件.pdf")
result = parser.parse("上传文件.pdf")

# 方式二：一步到位
result = parse("上传文件.docx")          # 自动用 WordParser
result = parse("笔记.txt")              # 自动用 TXTParser

# 从字节流解析（Web 上传场景）
result = parse_from_bytes(file_bytes, "report.html")
```

- 默认参数走**单例缓存**：`get_parser("a.pdf") is get_parser("b.pdf")`
- 传自定义参数时每次新建：`get_parser("a.pdf", do_ocr=False)` 不缓存
- 不支持的格式抛 `ValueError`，用 `supported_extensions()` 查看支持列表
- 支持动态注册：`register_parser(".foo", SomeParser)`

### PDFParser

```python
from src.parsers.pdf_parser import PDFParser

parser = PDFParser(do_ocr=False)          # 文字版 PDF 建议关 OCR：更稳、更快、表格不丢
result = parser.parse("test_file/xxx.pdf")

result.raw_text    # markdown，图片位置是 ![图片1](data/images/xxx_1.png)
result.tables      # 表格列表（已合并跨页表）
result.total_pages # 页数
```

| 参数           | 默认          | 说明                                           |
| -------------- | ------------- | ---------------------------------------------- |
| `do_ocr`       | `True`        | 文字版 PDF 建议 `False`；开启 OCR 会随机丢表格 |
| `ocr_scale`    | `1.5`         | OCR 区域放大倍数，默认 3.0 内存占用过大        |
| `images_scale` | `1.0`         | 导出图片分辨率                                 |
| `image_dir`    | `data/images` | 图片落盘目录                                   |
| `repair_table_tail` | `True`   | 用 PDF 文本层补齐 docling 漏在表格下方的尾行   |

### WordParser

```python
from src.parsers.word_parser import WordParser

result = WordParser().parse("test_file/xxx.docx")
```

- 只支持 `.docx`，`.doc` 老二进制格式需先转换（见[已知限制](#-已知限制)）
- 标题样式 `Heading 1-6` / `标题 1-6` 映射成对应数量的 `#`（最多 6 级）
- 遍历 body 子节点保留表格在文档中的真实顺序
- 兼容新格式 `a:blip` 和老式 VML `v:imagedata`，表格单元格内图片也能提取

### MarkdownParser

```python
from src.parsers.markdown_parser import MarkdownParser

result = MarkdownParser().parse("test_file/xxx.md")
```

直接读取 `.md` / `.markdown`，表格（`|...|` 行）抽取并复用 `TableProcessor` 规范化，标题沿用原生 `#` 语法。

### HTMLParser

```python
from src.parsers.html_parser import HTMLParser

result = HTMLParser().parse("test_file/xxx.html")
```

去除 `<script>`、`<style>`、注释等噪音，编码按 `utf-8 → utf-8-sig → gb18030` 回退，表格/列表/标题/代码块结构尽量保留。

### TXTParser

```python
from src.parsers.txt_parser import TXTParser

result = TXTParser().parse("test_file/xxx.txt")
```

TXT 结构化弱，**不做标题入栈**，分块走段落策略（空行分段 → 句子 → 字符）。编码自动回退，无表格/图片。

### JSONParser

```python
from src.parsers.json_parser import JSONParser

result = JSONParser().parse("test_file/xxx.json")
```

JSON 结构强、字段名可精确匹配，**不走向量索引**（`INDEX_TYPE = "bm25"`），入库时跳过 embedding 和 Qdrant，只建 PG tsvector 倒排索引：

- 顶层数组每个元素、顶层对象每个 key（对象数组按元素展开）各成一个 chunk，`section` 记录 JSON 路径（如 `users[3]`）
- 字段渲染为 `key: value`；camelCase / snake_case 额外输出拆词形式（如 `errorCode (error code): E1024`），保证 BM25 能按词命中
- 解析器直接产出 `chunks`，不再经 TextChunker 二次切分，避免多条记录挤进同一块稀释 `ts_rank`
- 超过 1000 字符的记录按字段行继续切；嵌套深度、单值长度均有上限

**准确率实测**（100 条产品目录 JSON → 100 chunks，20 条查询含精确+语义各半，Hit@K 按关键词命中数/总关键词数计）：

| 检索方式 | Hit@1 | Hit@3 | Hit@5 | 平均查询延迟 | 入库耗时（100 chunks） |
|----------|-------|-------|-------|-------------|---------------------|
| **BM25-only**（当前方案） | 64.6% | 68.8% | 85.4% | ~5ms（PG tsrank，预建索引） | ~300ms |
| **混合**（BM25+向量+RRF） | 70.8% | 72.9% | 87.5% | ~170ms（含查询 embedding） | ~7.3s（多花 embedding 6.9s） |

按查询类型拆分：
- **精确查询**（型号/ID/数值）：BM25 88.0% vs 混合 100.0% — 混合略优，但 BM25 已足够准
- **语义查询**（"国产 AI 加速芯片"等）：BM25 47.8% vs 混合 43.5% — **BM25 反而更强**，因为 JSON 字段名（"低功耗"、"国产AI"等）短而精确，分词后直接命中，向量对短字段编码效果不占优

结论：Hit@3 差距仅 4.1%，但 BM25-only 入库快 **24×**、检索快 **34×**、零 embedding API 开销。JSON 字段名可精确匹配的结构特性决定了 BM25 是性价比最高的选择。

### ExcelParser

```python
from src.parsers.excel_parser import ExcelParser

result = ExcelParser().parse("test_file/xxx.xlsx")
```

覆盖 `.csv` / `.xlsx` / `.xls`：每个 sheet 转成 Markdown 表格，按行组预分块，**只建 BM25 倒排索引**（`INDEX_TYPE = "bm25"`，与 JSON 一致）：

- 单行语义依赖表头，因此**每个 chunk 都重复表头**，以「表头 + 若干行」为最小检索单元（`type="table"`），单块上限 1500 字符
- 表格字段名固定、值精确匹配优先（型号 ID、数值、状态等），BM25 与混合检索准确率基本持平（500 行设备台账 100 题：Hit@3 62% vs 63%，Hit@1 差 2% 以内）；但 BM25 省 97% 入库时间（跳过 embedding API 调用，2000 行省 8.6s），检索每条查询从 ~170ms 降到 ~3ms（快 56×），且零 API 开销
- 与 JSON 一样只建 PG tsvector 倒排索引，不写 Qdrant；`use_bm25=False` 的纯向量模式下 Excel 文档不可见
- `section` 记录 sheet 名，多块的 sheet 额外标注行区间（如 `员工 第51-100行`），便于溯源
- csv 按 `utf-8-sig → utf-8 → gb18030` 回退解码，分隔符自动嗅探；xlsx 走 openpyxl，xls 走 xlrd
- 全空行/列丢弃；单元格内换行压平、竖线转义，NaN 置空；多 sheet 逐个解析，`tables` 按 sheet 给出完整 Markdown

### ImageParser

```python
from src.parsers.image_parser import ImageParser

result = ImageParser().parse("test_file/xxx.png")
```

独立上传图片时使用：先把长边压到 1568px，调用视觉模型输出摘要/对象/OCR/关键词，再拼成文本走向量检索，实现“以文字找图”：

- 支持 jpg / jpeg / png / webp，单图上限 10MB
- 原图保存到 `data/images/`，`chunk.images` 记录路径，回答时可直接回传原图
- chunk 同时写入 Qdrant 与 PG tsvector：语义描述走向量，图中文字和关键词也能被 BM25 命中
- 同时把预处理后的图片字节经多模态 embedding 写入独立的 `rag_images` 集合，支撑以图搜图（`/search/image`）；两个集合共用 point_id，检索到后回查 PG 取描述和原图
- VLM 返回非 JSON 时退化：整段输出作为图片描述，不影响入库
- 模型默认 `qwen3.8-omni-flash`，可用 `VISION_MODEL` / `VISION_BASE_URL` 单独配置

**预处理（Pillow，送给 VLM 之前）**

1. **EXIF 方向修正**：手机照片的像素通常是横躺存的，朝向只记在 EXIF `Orientation` 标签里。`ImageOps.exif_transpose()` 按标签把旋转/镜像真正写进像素并清除标签。不做这步，重编码成 JPEG 时标签会丢失，模型收到的就是一张转不回来的横图，OCR 直接错行。
2. **等比缩放，长边不超过 1568px**：`thumbnail()` 保持宽高比，横图缩宽（4000×3000 → 1568×1176）、竖图缩高（3000×4000 → 1176×1568），长边不超 1568 的原样保留，不放大。VLM 按 28×28 像素切 patch、每块约 1 个 token，4000×3000 约 1.5 万 token，压到 1568×1176 约 2300 token，费用和延迟同步下降；再往下压会糊掉小字，所以 1568 是省 token 与保 OCR 精度的平衡点。

### TextChunker

```python
from src.parsers.chunker import TextChunker

chunker = TextChunker(max_chunk_size=1000, min_chunk_size=100, chunk_overlap=200)
chunks = chunker.split(markdown_text)
```

**级联降级策略：**

1. **段落优先**：按空行切段，逐段累加，超 `max_chunk_size` 则输出
2. **段落超长 → 句子级**：按 `。！？；` 切句重组，保留 `chunk_overlap`
3. **单句仍超长 → 字符级**：固定长度硬切，残余并入上一块，不丢字
4. **段落间不重叠**：相邻段落主题可能不同，重叠会污染检索

**特殊规则：**

- **章节路径**：标题栈实时推导，如 `三、双向 LSTM > 3.2 取最后隐状态`；跨章节用 `；` 并列
- **表格原子单元**：整表放得下就一块；超限按行窗口切，每块重复表头 + `【表格 · 第x-y行/共N行】` 前缀
- **大表整表回填**：表格子块带 `table_index`（文档内表序号，同表共享），检索命中任一子块时按 `(document_id, table_index)` 取回全部兄弟块合并成整表（表头只留一份、去掉行级重叠），在**重排之前**完成，保证重排和回答都看到完整表格；整表超过 6000 字截断并注明。旧数据无 `table_index`，需重新入库才具备该能力
- **图片不单独成块**：引用行并入当前块，路径记入 `images` 字段

**块数据结构：**

```json
{
  "content": "……正文……",
  "index": 0,
  "length": 856,
  "type": "text",
  "section": "第二章 分块策略 > 2.1 长段落处理",
  "images": ["data/images/xxx_1.png"]
}
```

---

## 🔗 RAG 数据链路

### 入库（ingest）

```text
文件 → 计算 SHA-256(content_hash) → 查表是否已存在相同 hash？
  ├─ 存在 → 复用已有 chunks + Qdrant 向量，跳过解析/分块/向量化
  └─ 不存在 → 解析 → 分块 → 向量化(content) → 同时写入：
       ├─ PostgreSQL.documents  （文档元数据 + content_hash + user_id）
       ├─ PostgreSQL.chunks     （完整 chunk：content/section/type/images...）
       └─ Qdrant                （向量 + 最小 payload：qdrant_point_id/filename/section）
```

- **内容去重**：相同内容只向量化一次，多用户共享同一批 Qdrant 向量，节省 API 开销
- **用户隔离**：documents 表记录 user_id，`/documents` 只返回当前用户的文档
- **安全删除**：删除文档时检查 Qdrant 向量是否被其他文档引用，无引用才真正删除

### 检索（retrieve）

```text
query → embed → Qdrant.query_points(top_k=10, user_id 过滤) ─┐
       → jieba 分词 → PG tsvector BM25(top_k=15) ───────────┴─> RRF 融合(k=60)
                                                              → 回查 PG → 表格整表回填
                                                              → rerank(top_n=3) → 返回
```

- 默认混合检索（向量 + BM25 + RRF 融合）；传 `use_bm25=False` 切换纯向量模式，用于评测 A/B 对比
- BM25 覆盖向量对编号/专名/参数类精确查询的弱区，RRF 融合不依赖两路分数量纲（向量是余弦相似度、BM25 是 ts_rank），只看排名
- **表格整表回填**：回查 PG 后、重排前，把命中的表格子块按 `(document_id, table_index)` 换成整表（同一张表只保留排名最前的一块参与重排）
- JSON 文档不写 Qdrant，只能从 BM25 路召回；`use_bm25=False` 的纯向量模式下 JSON 不可见
- 图片 chunk 同时写入 Qdrant 和 tsv，两路都能召回，适合“文字找图”

### 问答（chat）

```text
retrieve 结果 → 拼接上下文 → system prompt + user query → LLM 生成 → answer + sources
                ↑
        问答缓存：同用户同问题+同历史 10 分钟内直接返回（跳过检索+LLM）
```

- **普通模式** (`/chat`)：一次性返回完整 `{answer, sources, conversation_id, timings}`
- **流式模式** (`/chat/stream`)：SSE 逐 token 返回，事件类型 `start` / `token` / `done` / `error`；`start` 与 `done` 均带 `timings`
- **链路耗时**：`timings` 记录各阶段耗时（单位秒，保留 3 位小数即毫秒精度）：`rewrite_s` 多轮改写 / `embed_query_s` / `vector_search_s` / `bm25_s` / `pg_fetch_s` / `table_expand_s` / `rerank_s` / `retrieve_total_s` / `llm_ttft_s` 首字延迟 / `llm_s` 生成时长 / `total_s` 服务端总耗时；前端在回答下方渲染耗时条，并额外展示浏览器端到端耗时

```json
{
  "rewrite_s": 0.180, "embed_query_s": 0.042, "vector_search_s": 0.002, "bm25_s": 0.003,
  "pg_fetch_s": 0.001, "table_expand_s": 0.001, "rerank_s": 0.061, "retrieve_total_s": 0.110,
  "llm_ttft_s": 0.321, "llm_s": 1.420, "total_s": 1.791, "cached": false
}
```

- **多轮检索 query 改写**：有对话历史时，先用 LLM 把「历史 + 最新问题」压成一条自包含的检索语句（补全代词与省略主语），**仅用于召回**；拼进 messages 的「用户问题」仍是用户原话，回答不会被改写串味。首轮无历史不调用；改写失败/空输出/原样返回一律回退原问题，不阻断问答。返回体的 `wiki.rewritten_query` 给出实际使用的改写结果（未改写为 `null`），`QUERY_REWRITE_ENABLED=false` 可关闭。改写调用带 `extra_body={"enable_thinking": false}`（实测从 8~10s 降到 1~1.5s），厂商不支持时自动回退普通调用且只探测一次

- 缓存命中时 `cached=true`，只有 `total_s`（确实没有检索与生成）；前端会显示「缓存命中 跳过检索与生成」
- **缓存键**：`sha256(user_id + query + use_rerank + 历史摘要)`，多轮上下文不同则不命中
- **文档变更失效**：ingest/delete 时清空缓存，保证答案新鲜度

### PostgreSQL 表结构

| 表              | 关键字段                                                                                                        | 说明                                           |
| --------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| `documents`     | id, user_id(FK), filename, file_ext, content_hash, total_pages, table_count, chunk_count, raw_text, uploaded_at | 每个上传文件一条，content_hash 用于去重        |
| `chunks`        | id, document_id(FK), qdrant_point_id, chunk_index, content, length, chunk_type, section, table_index, images(JSONB) | 每个分块一条，通过 qdrant_point_id 关联 Qdrant；`table_index` 标识表格子块属于文档内第几张表 |
| `users`         | id, username, password_hash, role, avatar_url, created_at                                                       | 用户表，bcrypt 存储密码，avatar_url 为头像路径 |
| `conversations` | id, user_id(FK), title, created_at, updated_at                                                                  | 对话表，按用户隔离                             |
| `messages`      | id, conversation_id(FK), role, content, sources(JSONB), created_at                                              | 消息表，user/assistant 消息 + 引用来源         |

索引：`documents(filename)`、`chunks(document_id)`、`chunks(qdrant_point_id)`、`chunks(chunk_type)`、`chunks(section)`、`chunks(images)` GIN、`chunks(document_id, table_index)`（整表回填用）。

> 表结构定义在 `src/db/schema.sql`，服务启动时自动执行建表（幂等）。

---

## 🧬 LLM Wiki

传统 RAG 的知识是「碎片化」的：一个概念往往散落在多个文档的多个 chunk 里，检索只能召回其中几块，模型需要自己拼。**LLM Wiki** 在入库之后增加一层「综合」——把分散的 chunk 聚类、命名、写成带互链的 Markdown 知识页，形成一份可浏览、可跳转、可溯源的知识地图；问答时再与原始 chunk 一起注入，让回答既有全局结构又有原文细节。

### 生成流程

```text
用户点击「生成 Wiki」（POST /wiki/generate，异步任务）
  │
  ├─ 1. 载入素材：PG 取 wiki_eligible=true 文档的 chunk 内容 + Qdrant 取对应向量
  ├─ 2. 语义聚类：余弦相似度连通分量（WIKI_CLUSTER_SIM_THRESHOLD=0.75）
  │       └─ 超过 WIKI_MAX_PAGES 时按质心合并最近簇；碎片簇并入最近类
  ├─ 3. 批量命名：一次 LLM 调用为所有簇起标题 + 摘要（失败回退「知识页 N」，不阻断）
  ├─ 4. 逐页生成：并发（WIKI_CONCURRENCY=3）调 LLM，把该簇 chunk 综合成 Markdown 页面
  │       └─ 每页强制输出 paragraphs[].chunk_ids 溯源 + outgoing_links 互链白名单
  ├─ 5. 溯源校验：非法 chunk_id 引用整段丢弃；整页无有效依据则标记 failed
  ├─ 6. 写入批次：每次生成保存为独立批次（wiki_generations，标题 = 参与生成的文档名），
  │       历史批次不再清空；逐页 upsert（generation_id 内 slug 唯一）+ 批量 embed 建索引
  └─ 7. 任务收尾：wiki_jobs 标记 done/failed，清空问答缓存
```

> 生成结果默认全部保存：同一用户多次生成会得到多个批次，前端在 Wiki 顶部按「《文档名》· 时间 · N 页」列出，点击标题即可回看当时的页面与关系图（`?generation_id=`）。旧版本已生成的页面在升级时自动归档为「历史页面（升级前）」批次；这些旧页面的 rag_wiki 向量没有 generation_id 标签，问答召回不再命中，但页面浏览与关系图正常，重新生成一次即可重建向量。

### 生成耗时统计

各阶段耗时随任务写入 `wiki_jobs.timings`，`GET /wiki/status` 一并返回，前端在 Wiki 工具栏下方展示：

| 字段 | 含义 |
| --- | --- |
| `load_s` | 载入 eligible chunk 与对应向量 |
| `cluster_s` | 语义聚类（含超过 `WIKI_MAX_PAGES` 的合并） |
| `naming_s` | 批量命名（1 次 LLM 调用） |
| `pages_s` | 逐页生成（并发 LLM，含校验重试） |
| `index_s` | 落库 + 页面向量重建 |
| `total_s` | 任务总耗时 |
| `pages` | 生成页面数 |

生成中前端按 `created_at` 实时显示「已用 Ns」，完成（或失败）后展示上表各阶段耗时。

### 防幻觉硬约束

Wiki 页面是「二次加工」产物，最容易出的问题是模型自由发挥。生成 prompt 与校验层做了四道约束：

1. **只能用给定资料**：page prompt 中 chunk 作为独立上下文注入，明确禁止引入资料外信息
2. **每段必须标注来源**：LLM 必须输出 `paragraphs[].chunk_ids`，且只能是本次提供的合法 chunk id
3. **非法引用整段丢弃**：校验时 `chunk_ids` 出现任何不存在的 id，该段直接删除，不进入页面
4. **互链白名单**：`outgoing_links` 只能填本次生成的全部页面标题，其余一律忽略，避免凭空造链接

> 全页段落都无有效依据时，页面状态置为 `failed` 并记录原因，不会以「看似正常」的空页混入知识库。

### 文档准入策略

**默认所有文档都不参与 Wiki 生成**，由用户在前端「文档」页逐个开启 WIKI 开关决定，与文件大小无关：

| 状态 | 入库时 `wiki_eligible` | 行为 |
| ---- | ---------------------- | ---- |
| 新上传的文档 | `false` | 默认不参与，只走传统检索 |
| 用户打开 WIKI 开关 | `true` | 纳入下一次 Wiki 生成（`PATCH /documents/{id}/wiki-eligible`） |
| 用户关闭 WIKI 开关 | `false` | 后续生成不再包含该文档 |

生成时只看 `wiki_eligible=true` 的文档。若一个都没选，前端点「生成 Wiki」会直接提示先去开启开关。

### 问答融合（可选，默认关闭）

`WIKI_IN_CHAT=false`（默认）时，问答链路只走传统 chunk 混合检索，完全不调用 Wiki 检索。设为 `true` 后，才在 chunk 检索之后追加一次 Wiki 页面召回（向量 + BM25 RRF 融合，取 top-2）：

```text
query ─┬─> chunk 混合检索（向量 + BM25 + RRF）──┐
       └─> Wiki 页面检索（rag_wiki 向量 + tsvector）─┴─> 组装上下文
                                                        ├─ ## 知识库结构化页面（Wiki）  ← 在前，优先综合
                                                        ├─ ## 文档片段                ← 在后，补充细节
                                                        └─ 用户问题
```

- **不做二选一**：两路都注入，避免 Wiki 未覆盖时漏内容
- **回答可点击**：模型被要求用 `[[页面标题]]` 标注 Wiki 引用，前端渲染成链接直达页面
- **可观测**：`/chat` 响应与 `/chat/stream` 的 `start`/`done` 事件都带 `wiki: {used, count, error}`
- **失败降级**：Wiki 检索异常时记录 `error` 并自动降级为纯 chunk 问答，不阻断回答
- **chunk 为空但 Wiki 命中时仍会调 LLM**，不会误触发「知识库中没有相关内容」兜底

### 数据表

| 表           | 关键字段                                                                                       | 说明 |
| ------------ | ---------------------------------------------------------------------------------------------- | ---- |
| `wiki_generations` | id, user_id(FK), title, document_names(JSONB), page_count, status, error_msg, timings(JSONB), created_at | 每次生成一个批次，标题取参与生成的文档名，历史批次保留可回看 |
| `wiki_pages` | id, user_id(FK), generation_id(FK), slug, title, summary, content_md, paragraphs(JSONB), outgoing_links(JSONB), source_chunk_ids(JSONB), status, tsv, created_at, updated_at | 每个 Wiki 页面一条；唯一索引 `(generation_id, slug)`，`paragraphs` 存段落级溯源，`outgoing_links` 存目标 slug |
| `wiki_jobs`  | id, user_id(FK), generation_id(FK), status, page_total, page_done, error_msg, timings(JSONB), created_at, updated_at | 异步生成任务进度与各阶段耗时，同用户同时只保留一个进行中任务（重复提交自动复用） |

`documents` 表新增 `file_size BIGINT` 与 `wiki_eligible BOOLEAN`（默认 `false`）。Wiki 页面向量存独立集合 `rag_wiki`（`QDRANT_WIKI_COLLECTION`），与 `rag_chunks` / `rag_images` 隔离。

> 除「生成 Wiki」外，`WIKI_AUTO_REGEN=true` 可在每次入库完成后防抖（30s）自动重生成；默认关闭，避免频繁上传时反复消耗 LLM。

---

## 🌐 HTTP API（FastAPI）

### 启动

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

启动时预热 PDFParser（加载 docling 模型），首次请求不卡顿。API 文档在 `/docs`（Swagger UI）和 `/redoc`。

### 接口列表

| 方法   | 路径                           | 鉴权 | 说明                                                                    |
| ------ | ------------------------------ | ---- | ----------------------------------------------------------------------- |
| GET    | `/health`                      | 否   | 健康检查                                                                |
| GET    | `/formats`                     | 否   | 返回支持的扩展名列表                                                    |
| POST   | `/parse`                       | 否   | 上传文件 → 返回 `raw_text`、`tables`、`metadata`（不分块）              |
| POST   | `/chunk`                       | 否   | 上传文件 → 解析并分块，返回 `chunks` 列表                               |
| POST   | `/auth/register`               | 否   | 用户注册，返回 JWT token（`expires_in` 可选 24h/7d/30d/1y，默认 24h）   |
| POST   | `/auth/login`                  | 否   | 用户名密码登录，返回 JWT token                                          |
| GET    | `/auth/me`                     | 是   | 获取当前登录用户信息（含 `avatar_url`）                                 |
| POST   | `/users/me/avatar`             | 是   | 上传当前用户头像（jpg/jpeg/png/webp/gif，≤2MB），覆盖旧头像             |
| POST   | `/ingest`                      | 是   | 上传文档 → 解析分块 → 向量化 → 写入 PostgreSQL + Qdrant（自动内容去重） |
| GET    | `/documents`                   | 是   | 获取当前用户的文档列表（用户隔离）                                      |
| DELETE | `/documents/{id}`              | 是   | 删除文档及其向量（共享向量按引用计数安全清理）                          |
| PUT    | `/documents/{id}`              | 是   | 热更新文档内容：multipart 上传新文件，ID 不变，后台重新入库             |
| PATCH  | `/documents/{id}/wiki-eligible` | 是  | 切换文档是否参与 Wiki 生成，body `{"eligible": true}`                   |
| POST   | `/wiki/generate`               | 是   | 触发当前用户 Wiki 生成（异步，创建新批次），已有进行中任务则复用（返回 `reused`） |
| GET    | `/wiki/status`                 | 是   | 最近一次生成任务状态与进度（`generation_id/generation_title/page_done/page_total`）+ 各阶段耗时 `timings` |
| GET    | `/wiki/generations`            | 是   | 已保存的生成批次列表（标题 = 文档名，含页数/耗时/时间），供前端切换回看 |
| GET    | `/wiki/pages`                  | 是   | 某批次的页面列表（`?generation_id=`，不传默认最近一次）                  |
| GET    | `/wiki/pages/{slug}`           | 是   | 页面详情：Markdown 正文 + 段落溯源 + 引用来源，支持 `?generation_id=`   |
| POST   | `/wiki/search`                 | 是   | Wiki 站内搜索（`?query=xxx&generation_id=`，向量 + BM25 RRF 融合）      |
| GET    | `/wiki/graph`                  | 是   | 页面关系图：`nodes` + `edges`，支持 `?generation_id=`                   |
| POST   | `/wiki/pages/{slug}/regenerate` | 是  | 基于该页现有来源 chunk 重写单页（只影响所在批次，不重新聚类）           |
| POST   | `/retrieve`                    | 是   | `query` → 向量召回 → 重排 → 返回相关块（含来源）                        |
| POST   | `/search/image`                | 是   | 上传图片 → 多模态向量检索相似图片（以图搜图，返回描述 + 原图路径）      |
| POST   | `/chat`                        | 是   | `query` → 检索 → LLM 生成回答 + 引用来源，支持多轮对话                  |
| POST   | `/chat/stream`                 | 是   | 流式问答，SSE 逐 token 返回                                             |
| GET    | `/conversations`               | 是   | 获取当前用户的对话列表                                                  |
| GET    | `/conversations/{id}/messages` | 是   | 获取指定对话的全部消息                                                  |
| DELETE | `/conversations/{id}`          | 是   | 删除对话及其全部消息                                                    |

> 鉴权接口需在请求头携带 `Authorization: Bearer <token>`。
> `/auth/register` 请求体：`{"username": "...", "password": "...", "expires_in": "24h"}`，`expires_in` 取值 `24h`（默认）/`7d`/`30d`/`1y`；登录固定使用 `JWT_EXPIRE_MINUTES`（默认 24 小时）。
> `/chat` 多轮对话：首次调用不传 `conversation_id` 会新建对话并返回 ID；后续调用传入该 ID 即可带入最近 5 轮上下文（`CHAT_HISTORY_ROUNDS` 可调）。
> LLM 生成参数：`temperature=0.2`、`max_tokens=2048`。
> 已启用 CORS 跨域（`allow_origins="*"`），前端可直接调用；生产环境建议改为具体域名。

`/chunk` 支持查询参数覆盖分块大小：`?max_chunk_size=800&min_chunk_size=100&chunk_overlap=150`。
`/retrieve` 支持 `?query=xxx&top_k=10&use_rerank=true`。
`/search/image` 用 multipart 上传图片，支持 `?top_k=10`，返回相似图片的 VLM 描述、`images` 原图路径与余弦相似度 `score`。
`/users/me/avatar` 用 multipart 上传头像；登录与 `/auth/me` 响应的 `avatar_url` 带 `?v=<文件修改时间>` 版本号，头像文件存于 `data/avatars/` 并通过 `/avatars/` 静态路径访问。
`PUT /documents/{id}` 用 multipart 上传新文件热更新文档：新文件 SHA-256 与旧内容相同则直接返回「内容未变化」；否则删除旧 chunks/向量（共享向量按引用计数保留），文档 ID 不变，状态置为 `processing` 后后台重新解析入库，前端轮询 `/documents` 即可看到进度。
`/chat` 请求体：`{"query": "...", "use_rerank": true, "conversation_id": "可选"}`。
`POST /wiki/generate` 返回 `{job_id, generation_id, title, status, reused}`；`reused=true` 表示复用进行中任务，不会再重复消耗 LLM。每次生成保存为独立批次，前端应轮询 `/wiki/status` 直到 `done`/`failed`，完成后用 `generation_id` 打开新批次；顶部批次标题列表来自 `/wiki/generations`。
`/chat` 与 `/chat/stream` 响应新增 `wiki: {"used": true, "count": 2, "error": null}`；`sources` 中的 Wiki 页面项带 `"type": "wiki"` 与 `slug`，可与文档片段区分渲染。
`WIKI_ENABLED=false` 时服务不注册任何 `/wiki/*` 路由。

### 调用示例

```python
import requests

BASE = "http://localhost:8000"

# 注册
r = requests.post(f"{BASE}/auth/register", json={"username": "alice", "password": "secret123", "expires_in": "24h"})
token = r.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}

# 解析（无需鉴权）
with open("报告.pdf", "rb") as f:
    r = requests.post(f"{BASE}/parse", files={"file": f})
print(r.json()["raw_text"])

# 解析并分块（无需鉴权）
with open("笔记.txt", "rb") as f:
    r = requests.post(f"{BASE}/chunk", files={"file": f})
for c in r.json()["chunks"]:
    print(c["type"], c["length"], c["content"][:50])

# 入库到知识库（需鉴权）
with open("实验报告.docx", "rb") as f:
    r = requests.post(f"{BASE}/ingest", files={"file": f}, headers=headers)
print(r.json())  # {filename, chunk_count, stored_count}

# 检索（需鉴权）
r = requests.post(f"{BASE}/retrieve", params={"query": "循环神经网络原理"}, headers=headers)
for c in r.json()["results"]:
    print(f"[{c['score']:.3f}] {c['section']} | {c['content'][:60]}")

# 问答（需鉴权）—— 首次对话不传 conversation_id，自动创建
r = requests.post(f"{BASE}/chat", json={"query": "RNN 为什么能处理序列？", "use_rerank": True}, headers=headers)
data = r.json()
print(data["answer"])
cid = data["conversation_id"]  # 保存对话 ID 用于续聊
for s in data["sources"]:
    print(f"  - 来源: {s['filename']} > {s['section']}")

# 多轮对话 —— 传入 conversation_id，自动带入最近 5 轮上下文
r = requests.post(f"{BASE}/chat", json={"query": "能再简单点说吗？", "conversation_id": cid}, headers=headers)
print(r.json()["answer"])

# 查看对话历史
r = requests.get(f"{BASE}/conversations/{cid}/messages", headers=headers)
for m in r.json()["messages"]:
    print(f"[{m['role']}] {m['content'][:80]}")

# 流式问答（SSE）—— 逐 token 接收
import json
with requests.post(f"{BASE}/chat/stream", json={"query": "RNN 是什么？"}, headers=headers, stream=True) as r:
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("data: "):
            event = json.loads(line[6:])
            if event["type"] == "token":
                print(event["content"], end="", flush=True)
            elif event["type"] == "done":
                print()

# LLM Wiki：触发全量生成 → 轮询进度 → 浏览页面
r = requests.post(f"{BASE}/wiki/generate", headers=headers)
job = r.json()
print(f"任务 {job['job_id']} status={job['status']} reused={job['reused']}")

import time
while True:
    s = requests.get(f"{BASE}/wiki/status", headers=headers).json()
    if s["status"] in ("done", "failed"):
        break
    print(f"生成中 {s.get('page_done', 0)}/{s.get('page_total', 0)}")
    time.sleep(2)

pages = requests.get(f"{BASE}/wiki/pages", headers=headers).json()["pages"]
for p in pages:
    print(f"- {p['title']} ({p['slug']})")

# 页面详情（含段落溯源与引用来源）
if pages:
    detail = requests.get(f"{BASE}/wiki/pages/{pages[0]['slug']}", headers=headers).json()
    print(detail["content_md"][:200])
    for src in detail["sources"]:
        print(f"  来源: {src['filename']} > {src['section']}")

# 关系图：节点 + 边
graph = requests.get(f"{BASE}/wiki/graph", headers=headers).json()
print(f"{len(graph['nodes'])} 个节点，{len(graph['edges'])} 条边")
```

```bash
# 注册/登录拿 token
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"secret123"}' | jq -r .access_token)

# 入库
curl -X POST http://localhost:8000/ingest -F "file=@test_file/sample.docx" \
  -H "Authorization: Bearer $TOKEN"

# 检索
curl -X POST "http://localhost:8000/retrieve?query=RNN" \
  -H "Authorization: Bearer $TOKEN"

# 问答
curl -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "循环神经网络的工作原理"}'

# 生成 Wiki（异步）→ 查进度 → 列页面
curl -X POST http://localhost:8000/wiki/generate -H "Authorization: Bearer $TOKEN"
curl http://localhost:8000/wiki/status -H "Authorization: Bearer $TOKEN"
curl http://localhost:8000/wiki/pages -H "Authorization: Bearer $TOKEN"

# 页面详情 / 关系图 / 站内搜索 / 单页重写
curl http://localhost:8000/wiki/pages/rnn -H "Authorization: Bearer $TOKEN"
curl http://localhost:8000/wiki/graph -H "Authorization: Bearer $TOKEN"
curl -X POST "http://localhost:8000/wiki/search?query=RNN" -H "Authorization: Bearer $TOKEN"
curl -X POST http://localhost:8000/wiki/pages/rnn/regenerate -H "Authorization: Bearer $TOKEN"

# 关闭/开启某文档的 Wiki 参与
curl -X PATCH http://localhost:8000/documents/<document_id>/wiki-eligible \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"eligible": false}'
```

> 不支持的格式返回 `400`，解析失败 / API Key 未配置返回 `500`。

---

## 🐳 Docker 部署

一键启动全部服务（PostgreSQL + Qdrant + RAG API），无需单独安装数据库：

```bash
docker compose up -d --build
```

启动后三个服务自动就绪：

| 服务           | 端口        | 说明                               |
| -------------- | ----------- | ---------------------------------- |
| `rag-api`      | 8000        | FastAPI 接口，自动建表并加载模型   |
| `rag-postgres` | 5432        | 业务库，数据持久化到 docker 卷     |
| `rag-qdrant`   | 6333 / 6334 | 向量库（服务模式，取代本地嵌入式） |

API 容器内通过服务名 `postgres` / `qdrant` 互连，无需改 `.env`。

### 常用命令

```bash
docker compose ps                    # 查看状态
docker logs -f rag-api               # 查看 API 日志
docker compose restart rag-api       # 重启 API
docker compose down                  # 停止（数据卷保留）
docker compose down -v               # 停止并删除数据
```

### CPU / GPU 版本

默认 `docker-compose.yml` 使用 CPU 版镜像。如需 GPU 加速（宿主机需 NVIDIA 驱动 + `nvidia-container-toolkit`），单独构建 GPU 镜像：

```bash
docker build -f Dockerfile.gpu -t rag-project:gpu .
docker run --gpus all -p 8000:8000 rag-project:gpu
```

> 容器内使用宿主机显卡：CUDA 工具链在镜像里，驱动和物理 GPU 在宿主机。

---

## 🧪 测试与评测

### 测试命令

| 命令                            | 作用                                           |
| ------------------------------- | ---------------------------------------------- |
| `python tests/test_pdf.py`      | 解析 PDF，输出 markdown                        |
| `python tests/test_cleaner.py`  | 验证清洗规则                                   |
| `python tests/test_table.py`    | 表格解析、跨页合并、转 DataFrame               |
| `python tests/test_chunker.py`  | PDF 全流程 → 分块 → 写 `data/chunk_test/`      |
| `python tests/test_word.py`     | Word 解析 → 分块 → 写 `data/word_test/`        |
| `python tests/test_markdown.py` | Markdown 解析 → 分块 → 写 `data/md_test/`      |
| `python tests/test_html.py`     | HTML 解析 → 分块 → 写 `data/html_test/`        |
| `python tests/test_txt.py`      | TXT 解析 → 分块 → 写 `data/txt_test/`          |
| `python tests/test_json.py`     | JSON 解析：记录级分块、字段拆词、索引类型      |
| `python tests/test_excel.py`    | Excel/CSV 解析：多 sheet、行组分块、多编码     |
| `python tests/test_table_expand.py` | 大表跨块回填：`table_index` 打标、表头/重叠行去重、超长截断 |
| `python tests/test_image.py`    | 图片解析：VLM 描述（mock）、原图落盘、向量索引 |
| `python tests/test_image_search.py` | 以图搜图：多模态 embedding（mock）、图片集合检索、用户隔离 |
| `python tests/test_factory.py`  | 解析器工厂：路由、单例、自定义参数、错误处理   |
| `python tests/test_api.py`      | FastAPI 接口：health/parse/chunk/错误处理      |
| `python tests/test_wiki_json.py` | Wiki 契约：`chat_json` JSON 强约束与解析失败抛错 |
| `python tests/test_wiki_generator.py` | Wiki 生成内核：聚类/命名/非法引用丢弃/全非法置 failed/空数据/命名回退（mock LLM） |
| `python tests/test_wiki_service.py` | Wiki 编排：全量重建先删后写、向量索引、任务状态流转、溯源解析、图边过滤、任务去重、异常标记 |
| `python tests/test_wiki_chat.py` | Wiki 问答融合：上下文优先级、Wiki 失败降级、`used/count/error` 信号、缓存一致性 |

> Wiki 四套测试全部 mock LLM / 向量库 / 数据库，无需启动 PostgreSQL、Qdrant 即可运行；`src/wiki/*` 不依赖 torch。

`test_*.py` 都会报告：解析覆盖率、块数、超限/碎片块、丢失字符、重复字符、章节路径覆盖、图片归属。

### 量化评测

```bash
# 参数：数据目录 [章节号] [章节标题]
python 量化/eval_chunks.py data/word_test_gen 5 "自造 Word 测试文档"
python 量化/eval_chunks.py                     # 默认评 data/chunk_test
```

**评分口径（满分 100）：**

| 维度       | 权重 | 口径                                         |
| ---------- | ---- | -------------------------------------------- |
| 完整性     | 25   | 逐块字符统计，丢失越少越高                   |
| 块大小合规 | 20   | 超上限块 + 低于下限碎片块占比                |
| 表格完整性 | 25   | 缺表头表格块 + 表格残片混入正文块            |
| 粒度合理性 | 20   | 正文块落在 400–1000 字理想区间的比例         |
| 结构可追溯 | 10   | 表格块带行号前缀（5）+ 正文块带章节路径（5） |

### 实测得分

| 样本                             | 解析准确率                       | 分块得分 | 备注                              |
| -------------------------------- | -------------------------------- | -------- | --------------------------------- |
| PDF（RNN 情感分类实验）          | 表格 96.13% / 全文字符 F1 98.94% | 95.2     | `环节` 表最后一行曾丢失，已由 `PDFParser` 自动补齐（指标待重跑） |
| 真实 Word（对称密码实验报告）    | 100%                             | 70.0     | 无标题样式、主体是一张大表        |
| 自造 Word（`rag_test_doc.docx`） | 100%                             | 88.0     | 四级标题、长表、图文混排全覆盖    |
| Markdown（RNN 实验 .md）         | 100%                             | 89.1     | 代码密集，提示语单独成块          |
| HTML（`rag_test_doc.html`）      | 100%                             | 100.0    | 代码块 + 章节路径全部正确         |

详细指标见 [量化/指标记录.md](量化/指标记录.md)，踩坑记录见 [ERRORS.md](ERRORS.md)。

### 检索层评测（100 题 A/B 对比）

> 评测集由 `量化/generate_eval_dataset.py` 基于真实分块调用 LLM 自动生成，校验答案子串真实存在原文（过滤幻觉），共 100 题。同一评测集分别跑纯向量模式与混合模式，Hit Rate@3 + MRR 对比：

| 检索模式         | Hit Rate@3 | MRR@3      |
| ---------------- | ---------- | ---------- |
| 纯向量           | 87.00%     | 0.8400     |
| 向量 + BM25 混合 | **95.00%** | **0.9083** |

**结论**：混合检索比纯向量 Hit Rate 高 8 个百分点、MRR 高 0.068，BM25 关键词检索对编号/专名/参数类精确查询有明显补充价值。

```bash
# 生成评测集（基于真实分块调 LLM 出题）
python 量化/generate_eval_dataset.py alice 100 量化/eval_dataset_100.json
# 同一评测集跑两种模式对比（容器内）
python 量化/eval_retrieval.py alice /tmp/eval_dataset_100.json
```

### 生成层评测（RAGAS LLM-as-judge）

> RAGAS 以项目 LLM 网关为裁判，对 RAG 管线的生成质量打分。评测题 30 道（同上评测集），ground_truth 取 `expected_substring`。未纳入 `answer_relevancy`（依赖 embeddings 接口，DashScope 端点与 langchain 请求格式不兼容）。

| 指标              | 分数   | 含义                                             |
| ----------------- | ------ | ------------------------------------------------ |
| faithfulness      | 0.9333 | 回答是否基于检索上下文（不编造、不引入外部信息） |
| context_precision | 0.9722 | 检索到的上下文中相关内容占比                     |
| context_recall    | 1.0000 | 检索上下文是否覆盖参考答案所需信息               |

**结论**：三项指标均在 0.93 以上。context_recall 满分说明混合检索能稳定召回参考答案；faithfulness 0.93 说明绝大多数回答严格基于检索内容。

```bash
# 生成层评测（容器内，需先装 ragas==0.2.15）
python 量化/eval_generation_ragas.py alice /tmp/eval_dataset_100.json 30
```

### LLM Wiki 层评测（4 项核心指标）

> 由 `scripts/eval_wiki.py` 离线直连 PostgreSQL 完成，不经过 HTTP 问答链路，避免污染服务。其中链接正确率与内容覆盖率为纯脚本自动计算，溯源保真率与聚类纯度采用 **LLM-as-Judge**（给裁判「段落/页面 + 引用 chunk 原文」作为锚点，要求只能依据给定资料判断）。
>
> **评测口径（2026-11-26 起）**：链接正确率抽检 **20 条互链**、内容覆盖率抽检 **20 个 eligible chunk**、聚类纯度抽检 **15 个页面**（固定随机种子，结果可复现；`--links/--chunks/--pages` 可改，传 `0` 为全量）；溯源保真率仍逐段全量。可用量不足时按实际数量评测并在报告中告警。

**指标定义与目标值：**

| # | 指标 | 测什么 | 计算方式 | 目标 | 测量方式 | 测试集规模 |
| - | ---- | ------ | -------- | ---- | -------- | ---------- |
| 1 | 溯源保真率 `wiki_faithfulness` | 段落是否真来自引用 chunk（防幻觉） | 可由溯源推导的段落数 / 段落总数 | ≥0.95 | LLM-as-Judge | 全部段落 |
| 2 | 链接正确率 `link_validity` | 互链是否指向真实存在的页面 | 合法 slug 链接数 / 抽检链接数 | =1.0 | 纯脚本（查 PG） | 20 条互链 |
| 3 | 内容覆盖率 `chunk_coverage` | eligible chunk 有没有漏进 Wiki | 被引用 chunk 数 / 抽检 chunk 数 | ≥0.95 | 纯脚本（查 PG） | 20 个 chunk |
| 4 | 聚类纯度 `cluster_purity` | 每个页面是否只讲一个主题 | 主题一致的页面数 / 抽检页面数 | ≥0.90 | LLM-as-Judge | 15 页 |

**最新实测结果（2026-11-26，新口径；专用评测语料 24 篇 Markdown，生成 40 页 / 45 个 eligible chunk / 53 条互链）：**

| 指标 | 得分 | 明细 | 是否达标 |
| ---- | ---- | ---- | -------- |
| 链接正确率 `link_validity` | **1.0000** | 抽检 20/20 条互链全部有效（全库 55 条） | ✅ |
| 内容覆盖率 `chunk_coverage` | **1.0000** | 抽检 20/20 个 eligible chunk 均被引用（全库 45 个） | ✅ |
| 溯源保真率 `wiki_faithfulness` | **0.9909** | 109/110 段可由引用来源推导，1 段引入资料外结论 | ✅ |
| 聚类纯度 `cluster_purity` | **0.8000** | 抽检 12/15 页主题单一，3 页存在异主题混杂 | ⚠️ 未达标 |

> 评测条件：语料为专用评测集 [量化/wiki_eval_docs](量化/wiki_eval_docs)（24 篇运维/架构主题 Markdown，每篇 600~900 字）；入库 24/24 成功，分块 45 个。模型 `qwen3.7-plus` + `qwen3.7-text-embedding`（1024 维）+ `qwen3.7-text-rerank`；PostgreSQL 16（容器，宿主端口 15432）、Qdrant 服务模式（6333）。两项 LLM 判分均无失败（judge_errors=0），判分总耗时约 21 分钟。

**评测语料与复现：**

- 语料：[量化/wiki_eval_docs](量化/wiki_eval_docs)，24 篇、单一主题、总 1.7 万字；默认分块参数下得到 45 个 chunk
- 入库：新账号上传 24 篇（一篇完成再传下一篇，避免并发建集合的 409 竞态）→ 24 个文档全部 `completed` → 全部开启 WIKI → 生成 40 页 / 55 条互链
- 判分：`python scripts/eval_wiki.py`（默认 20 链接 / 20 chunk / 15 页；溯源保真逐段全量）
- 结果文件：`wiki_eval_report.json`（已被 gitignore，不入库）
- 相关修复：聚类命名调用原先把 `max_tokens` 写死为 1024，聚类数较多时 JSON 被截断、标题退化为「知识页 N」；现改为 4096（[src/wiki/generator.py](src/wiki/generator.py)）

**本次问题定位：**
- **溯源保真**：唯一不通过段落来自「容器滚动发布」页，关于 SIGTERM 后强制杀死、请求中断的描述超出了所引 chunk 的内容（来源在结尾处截断）。
- **聚类纯度**：3 页主题混杂——「单点登录流程」混入了 OAuth2 客户端凭证等授权模式细节；「连接池参数配置」混入了大量连接泄漏排查内容；「分库分表路由」混入了扩容数据迁移（双写、校验、切读）流程。已做过阈值上调实验，结论见下。

**阈值对照实验（0.75/40 → 0.80/50，已回退）：**

| 配置 | 页数 | 引用分布 | 链接正确率 | 内容覆盖率 | 溯源保真 | 聚类纯度 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 0.75 / max_pages=40（保留） | 40 | 多页引用 1~2 个 chunk | 1.0000（55 条） | 1.0000 | 0.9909 | **0.8000**（12/15） |
| 0.80 / max_pages=50 | 44 | 43 页仅引用 1 个 chunk | 1.0000（45 条） | 1.0000 | 0.9915 | 0.6667（10/15） |

结论与决策：
- 阈值 0.80 确实拆开了原先 3 个混杂页，但 45 个 chunk 几乎全部变成独立页面（44 页中 43 页只引 1 个 chunk），Wiki 失去多源综合能力，互链数同时从 55 降到 45。
- 单 chunk 页面下，纯度判分实际在评「chunk 自身是否单一主题」，不再反映聚类质量；两次纯度差（10/15 vs 12/15）在 15 页样本下属于抽样噪声。
- 因此最终保留 0.75 / 40 页配置。要实质提升纯度，应改 chunk 粒度（保证单 chunk 只覆盖一个主题）或调整纯度口径（按页内段落判主题一致性），而非继续调阈值。

**历史实测结果（用户：高铨；旧口径：9 页 / 24 段 / 4 链接 / 9 chunk，全量，2026-11-23）：**

| 指标 | 得分 | 明细 | 是否达标 |
| ---- | ---- | ---- | -------- |
| 链接正确率 `link_validity` | **1.0000** | 4/4 链接全部有效 | ✅ |
| 内容覆盖率 `chunk_coverage` | **1.0000** | 9/9 eligible chunk 均被引用 | ✅ |
| 溯源保真率 `wiki_faithfulness` | **0.8333** | 20/24 段可由来源推导，4 段引入资料外结论 | ⚠️ 未达标 |
| 聚类纯度 `cluster_purity` | **0.6667** | 6/9 页主题单一，3 页存在异主题混杂 | ⚠️ 未达标 |

**主要问题定位（旧口径）：**
- **溯源保真**：4 段被判引入资料外内容，典型如将原文的可能性表述（"可能会通过版本偏移转换"）强化为确定性（"会通过版本偏移转换"），以及补全了资料未提及的机制（"重复的请求会被直接拦截"）。说明生成 prompt 对「不得强化语气、不得补全未给出的机制」约束不足。
- **聚类纯度**：3 页主题混杂，如「长耗时任务异步处理」页混入了 Agent Session 状态存储主题，「多工具异步并发调用」页混入了 FastAPI 阻塞接口讨论。说明聚类阈值偏松，把语义相邻但主题不同的 chunk 合并到了同一页面。

```bash
# 默认口径：20 链接 / 20 chunk / 15 页（可用量不足时告警）
python scripts/eval_wiki.py
# 全量评测（不抽样）
python scripts/eval_wiki.py --links 0 --chunks 0 --pages 0
# 只跑纯脚本指标（链接正确率 + 内容覆盖率），不调 LLM
python scripts/eval_wiki.py --skip-llm
# 指定用户
python scripts/eval_wiki.py --user-id <uuid>
```

---

## 📁 目录结构

```text
src/
  api/                FastAPI 接口
    main.py           应用入口与路由
    schemas.py        Pydantic 响应模型
  parsers/            解析器与分块器
    base.py           BaseParser / ParseResult 抽象
    factory.py        解析器工厂（自动选格式 + 单例缓存）
    pdf_parser.py     docling PDF 解析
    word_parser.py    python-docx Word 解析
    markdown_parser.py Markdown 解析
    html_parser.py    HTML 转 markdown
    txt_parser.py     纯文本解析（段落策略）
    json_parser.py    JSON 解析（记录级分块，BM25）
    excel_parser.py   Excel/CSV 解析（行组预分块）
    image_parser.py   图片解析（VLM 描述 + OCR，向量检索）
    table_parser.py   表格合并与转换
    cleaner.py        文本清洗
    chunker.py        分块策略
  llm/                LLM 客户端（OpenAI 兼容）
    client.py         embed / chat / vision / rerank
  vectorstore/        向量库
    qdrant_store.py   Qdrant 封装（本地/服务双模式，HNSW）
  db/                 业务数据库（PostgreSQL）
    database.py       连接池 + 自动建表
    repository.py     documents / chunks / users CRUD
    schema.sql        建表 SQL
  auth/               JWT 鉴权
    security.py       bcrypt 密码哈希
    jwt.py            JWT 签发与验证
    deps.py           get_current_user 鉴权依赖
  rag/                RAG 管线
    pipeline.py       ingest_file / retrieve / chat
  wiki/               LLM Wiki
    prompts.py        命名 / 生成 prompt 与 JSON 契约
    generator.py      聚类 → 命名 → 逐页生成 → 溯源校验（torch-free）
    service.py        异步任务、全量重建、检索、关系图、单页重写
    chat_integration.py 问答上下文融合与降级
  config.py           环境变量配置
src/static/           前端单页应用（index.html）
tests/                各环节测试脚本
量化/                 评测脚本与指标记录
data/                 解析产物 + 本地 Qdrant 数据
test_file/            测试样本
.env.example          环境变量模板
Dockerfile            CPU 版镜像构建
Dockerfile.gpu        GPU 版镜像构建
docker-compose.yml    一键编排（PG + Qdrant + API）
```

---

## ⚠️ 已知限制

1. **`.doc` 老格式不支持**：python-docx 读不了 OLE 二进制。
   - Windows（装了 Word）：COM 自动化转换
     ```powershell
     $w = New-Object -ComObject Word.Application
     $w.Documents.Open("in.doc").SaveAs2("out.docx", 16)
     $w.Quit()
     ```
   - Linux：LibreOffice headless
     ```bash
     sudo apt install libreoffice-writer fonts-noto-cjk
     soffice --headless --convert-to docx --outdir /tmp/out in.doc
     ```

2. **PDF 解析吃内存**：空闲 < 4GB 版式模型可能 `MemoryError`，建议关 OCR、设 `OPENBLAS_NUM_THREADS=1`。
3. **docling 表格尾行丢失已自动补齐**：docling 的版面模型偶尔把表格最后一行排除在表格 bbox 外，`PDFParser` 会用 PDF 文本层按列坐标取回该行（见 `src/parsers/pdf_table_repair.py`）；校验不通过时不会强行合并。
4. **标题依赖样式**：Word 文档若没用 Heading 样式，无法生成章节路径。
5. **短块偏多**：表格前引导语必须先落盘，会形成 35–300 字短块，是"表格原子化"的固有代价。
6. **纯 BM25 文档不参与 Wiki**：JSON / Excel / CSV 只建倒排索引、不写 Qdrant 向量，聚类阶段取不到向量会被跳过；即使 `wiki_eligible=true` 也不会进入对应页面（其内容仍可通过传统检索命中）。
7. **Wiki 生成有 LLM 成本**：全量重建按簇逐页调用 LLM，页面数受 `WIKI_MAX_PAGES` 约束；重复点击会复用进行中任务，`WIKI_AUTO_REGEN` 默认关闭以避免频繁上传反复生成。
8. **大表靠整表回填保证完整性**：超过 1000 字的表格会按行窗口切开，单个子块只覆盖部分行；检索命中任一子块后按 `(document_id, table_index)` 取回全部子块合并成整表（上限 6000 字，超出截断注明）。旧数据未打 `table_index`，需重新入库才会生效。

---

## 📝 环境变量

### LLM / Embedding / Rerank（OpenAI 兼容格式）

| 变量                 | 默认值                   | 说明                                                                                    |
| -------------------- | ------------------------ | --------------------------------------------------------------------------------------- |
| `LLM_API_KEY`        | —                        | API 密钥（必填）。若三个服务用不同 key，分别填 `EMBEDDING_API_KEY` / `RERANKER_API_KEY` |
| `LLM_BASE_URL`       | —                        | OpenAI 兼容端点，如 `https://dashscope.aliyuncs.com/compatible-mode/v1`                 |
| `EMBEDDING_BASE_URL` | = LLM_BASE_URL           | Embedding 服务端点                                                                      |
| `RERANKER_BASE_URL`  | = LLM_BASE_URL           | Rerank 服务端点                                                                         |
| `EMBEDDING_MODEL`    | `qwen3.7-text-embedding` | 向量化模型（1024 维）                                                                   |
| `EMBEDDING_DIM`      | `1024`                   | 向量维度，必须与 embedding 模型输出一致，换模型时同步修改并重建向量库                   |
| `LLM_MODEL`          | `qwen3.7-plus`           | 问答模型                                                                                |
| `VISION_MODEL`       | `qwen3.8-omni-flash`     | 图片理解模型（需支持多模态）                                                            |
| `VISION_BASE_URL`    | = LLM_BASE_URL           | 视觉模型端点                                                                            |
| `MM_EMBEDDING_MODEL` | `multimodal-embedding-v1` | 多模态向量模型（以图搜图，DashScope 原生接口，非 OpenAI 兼容）                         |
| `MM_EMBEDDING_BASE_URL` | `https://dashscope.aliyuncs.com` | 多模态向量服务端点                                                          |
| `MM_EMBEDDING_DIM`   | `1024`                   | 多模态向量维度，换模型时同步修改并重建 `rag_images` 集合                                |
| `RERANKER_MODEL`     | `qwen3-rerank`           | 重排模型                                                                                |
| `LLM_FALLBACK_MODEL` | `qwen-plus`              | 问答降级模型：主模型调用失败时自动切换重试一次                                          |
| `EMBEDDING_FALLBACK_MODEL` | `text-embedding-v4` | 向量降级模型（须保持 1024 维；与主模型向量空间不同，仅作应急）                     |
| `VISION_FALLBACK_MODEL` | `qwen-vl-max`         | 图片理解降级模型                                                                        |
| `RERANKER_FALLBACK_MODEL` | `gte-rerank-v2`      | 重排降级模型                                                                            |

### 向量数据库（Qdrant）

| 变量                | 默认值                  | 说明                                              |
| ------------------- | ----------------------- | ------------------------------------------------- |
| `QDRANT_PATH`       | `./data/qdrant`         | 本地模式路径，设了则用嵌入式 Qdrant（无需启服务） |
| `QDRANT_URL`        | `http://localhost:6333` | 服务模式地址（`QDRANT_PATH` 为空时生效）          |
| `QDRANT_API_KEY`    | —                       | Qdrant 服务密钥                                   |
| `QDRANT_COLLECTION` | `rag_chunks`            | 集合名                                            |
| `QDRANT_IMAGE_COLLECTION` | `rag_images`      | 图片向量集合名（以图搜图，与文本集合隔离）        |
| `QDRANT_WIKI_COLLECTION`  | `rag_wiki`        | Wiki 页面向量集合名（与 chunk / image 集合三方隔离） |

### 业务数据库（PostgreSQL）

| 变量          | 默认值      | 说明     |
| ------------- | ----------- | -------- |
| `PG_HOST`     | `localhost` | 主机     |
| `PG_PORT`     | `5432`      | 端口     |
| `PG_DB`       | `rag`       | 数据库名 |
| `PG_USER`     | `postgres`  | 用户名   |
| `PG_PASSWORD` | —           | 密码     |

### 分块参数

| 变量             | 默认值 | 说明               |
| ---------------- | ------ | ------------------ |
| `CHUNK_MAX_SIZE` | `1000` | 单个分块最大字符数 |
| `CHUNK_MIN_SIZE` | `100`  | 单个分块最小字符数 |
| `CHUNK_OVERLAP`  | `200`  | 相邻分块重叠字符数 |

### RAG 检索参数

| 变量                  | 默认值 | 说明                        |
| --------------------- | ------ | --------------------------- |
| `RETRIEVAL_TOP_K`     | `10`   | 向量召回数量                |
| `BM25_TOP_K`          | `15`   | BM25 关键词召回数量         |
| `RERANK_TOP_N`        | `3`    | 重排后保留数量              |
| `CHAT_HISTORY_ROUNDS` | `5`    | 多轮对话保留最近 N 轮上下文 |
| `QUERY_REWRITE_ENABLED` | `true` | 多轮时用 LLM 改写检索 query（仅召回用，回答仍用原问题；关闭后零额外延迟） |
| `LLM_TEMPERATURE`     | `0.2`  | 生成温度，越低越确定        |
| `LLM_MAX_TOKENS`      | `2048` | 单次回答最大生成 token 数   |

### 问答缓存

| 变量                         | 默认值 | 说明                          |
| ---------------------------- | ------ | ----------------------------- |
| `CHAT_CACHE_TTL`             | `600`  | 缓存过期时间（秒）            |
| `CHAT_CACHE_MAXSIZE`         | `500`  | 缓存最大条目数（LRU 淘汰）    |
| `CHAT_CACHE_HISTORY_SIG_LEN` | `20`   | 缓存键中每条历史消息取前 N 字 |

### Qdrant 索引参数

> ⚠️ 仅在**首次创建集合**时生效，修改后需删除集合重建。

| 变量                         | 默认值  | 说明                         |
| ---------------------------- | ------- | ---------------------------- |
| `QDRANT_HNSW_M`              | `16`    | HNSW 每层连接数              |
| `QDRANT_HNSW_EF_CONSTRUCT`   | `100`   | 构建时搜索邻居数量           |
| `QDRANT_FULL_SCAN_THRESHOLD` | `10000` | 低于此数量走精确扫描不走索引 |

### JWT 鉴权

| 变量                 | 默认值                    | 说明                         |
| -------------------- | ------------------------- | ---------------------------- |
| `JWT_SECRET`         | `change-me-in-production` | JWT 签名密钥（生产必须修改） |
| `JWT_ALGORITHM`      | `HS256`                   | 签名算法                     |
| `JWT_EXPIRE_MINUTES` | `1440`                    | Token 过期时间（分钟，24h）  |

> 注册接口可通过 `expires_in` 覆盖默认有效期（`24h` / `7d` / `30d` / `1y`），仅对本次注册签发的 token 生效。

### LLM Wiki

| 变量                          | 默认值 | 说明                                                             |
| ----------------------------- | ------ | ---------------------------------------------------------------- |
| `WIKI_ENABLED`                | `true` | 总开关；`false` 时不注册任何 `/wiki/*` 路由                      |
| `WIKI_IN_CHAT`                | `false` | 问答时是否融合 Wiki 页面（默认关闭，只走传统检索） |
| `WIKI_AUTO_REGEN`             | `false` | 入库完成后是否自动重生成（30s 防抖，避免连续上传反复生成）      |
| `WIKI_MAX_PAGES`              | `40`   | 单次生成最多页面数，超出按质心合并最近簇                         |
| `WIKI_CHUNKS_PER_PAGE`        | `10`   | 每页最多引用的 chunk 数（控制单次生成上下文长度）                |
| `WIKI_CLUSTER_SIM_THRESHOLD`  | `0.75` | 聚类余弦相似度阈值（连通分量），越高页面越多越细                 |
| `WIKI_MIN_CLUSTER_SIZE`       | `2`    | 最小簇大小，不足的碎片并入最近簇                                 |
| `WIKI_CONCURRENCY`            | `3`    | 逐页生成的并发数                                                 |
| `WIKI_MAX_CHUNKS`             | `5000` | 单用户参与生成的 chunk 上限，超出截断                            |
| `QDRANT_WIKI_COLLECTION`      | `rag_wiki` | Wiki 页面向量集合名                                          |

### 其他

| 变量                   | 默认值 | 说明                               |
| ---------------------- | ------ | ---------------------------------- |
| `OPENBLAS_NUM_THREADS` | —      | PDF 解析建议设为 `1`，降低内存峰值 |
| `MKL_NUM_THREADS`      | —      | 同上                               |

---

*详细踩坑记录见 [ERRORS.md](ERRORS.md)，量化指标见 [量化/指标记录.md](量化/指标记录.md)。*