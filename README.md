# NovelRAGProject

一个面向长篇小说场景的知识库构建项目。它将原始小说 `txt` 文本经过清洗、章节拆分、结构化抽取、实体合并、事件整理、摘要聚合和切片索引等步骤，沉淀为适合“小说专家 Agent”使用的检索数据。

## 主要功能

- 从原始小说文本中清洗无关内容，输出规范化正文。
- 自动识别章节并生成 `chapters.jsonl` 及逐章文本文件。
- 基于 LLM 对章节进行结构化抽取，提取摘要、人物、地点、组织、物品、技能、境界、事件、伏笔和关系变化等信息。
- 生成原始实体候选并完成别名归一、实体合并。
- 生成原始事件候选，并进一步做事件合并、时间线整理与因果关系关联。
- 汇总章节摘要、范围摘要和角色成长线摘要，构建更适合问答的高层信息层。
- 将原文按固定长度切成 chunk，为向量检索和全文检索做准备。
- 提供向量索引构建与向量检索脚本，用于验证知识库检索效果。

## 适用场景

这个项目适合用于搭建“小说问答 / 剧情检索 / 角色分析”类 Agent 的底层知识库，例如：

- 查询某个角色的经历、关系变化和成长线。
- 回答某章节或某段剧情发生了什么。
- 检索某个事件的前因后果。
- 回溯某个伏笔的埋设与回收。
- 做人物、组织、物品、事件等维度的结构化检索。

## 当前进度

根据仓库中的现有说明和产物，项目当前主流程已经覆盖到“原文 Chunk 切片”阶段，包含：

- 文本清洗与章节拆分
- 章节结构化抽取
- 实体生成与合并
- 事件生成、合并与时间线整理
- 章节摘要、范围摘要、角色成长线摘要
- 原文 chunk 切片

仓库中也已经提供了后续脚本：

- `scripts/build_vector_index.py`：构建统一向量索引
- `scripts/search_vector.py`：本地向量检索测试

## 处理流程

```text
原始小说 txt
  -> 文本清洗
  -> 章节拆分
  -> 章节结构化抽取
  -> 实体生成与合并
  -> 事件生成与时间线整理
  -> 章节/阶段摘要聚合
  -> 原文切片
  -> 向量索引 / 全文索引 / 元数据库
```

## 目录说明

```text
.
├── scripts/                    # 各阶段处理脚本
├── data/                       # 中间产物、提示词、样例输出
│   ├── txt/                    # 原始文本、清洗文本、章节文件
│   ├── prompts/                # LLM 提示词模板
│   └── sample_outputs/         # 抽取样例与质量报告
├── 项目文件说明.md              # 当前产物与流程说明
└── NovelAIAgent建库执行方案.md  # 完整建库设计方案
```

## 关键脚本

- `scripts/preprocess_novel.py`：清洗小说文本并拆分章节。
- `scripts/sample_chapter_extracts.py`：抽样章节，调用 LLM 生成结构化抽取结果。
- `scripts/generate_entities_raw.py`：从章节抽取结果中生成实体候选。
- `scripts/generate_entity_merge_preview.py` / `scripts/review_entity_merge_candidates.py` / `scripts/apply_entity_merge_decisions.py`：完成实体候选预归并、审核与正式合并。
- `scripts/generate_events_raw.py`：生成原始事件候选。
- `scripts/merge_events_and_timelines.py`：合并事件并生成时间线与因果关系。
- `scripts/generate_chapter_summaries.py`：生成章节摘要表。
- `scripts/generate_range_summaries.py`：生成范围摘要与主要角色成长线摘要。
- `scripts/generate_character_arcs_extra.py`：补充更多角色成长线摘要。
- `scripts/generate_chunks.py`：将原文切成可检索 chunk。
- `scripts/build_vector_index.py`：对 chunk、摘要、实体、事件等统一向量化。
- `scripts/search_vector.py`：进行本地向量检索测试。

## 快速开始

### 1. 准备环境

项目当前为 Python 脚本驱动，建议使用 Python 3.10 及以上版本。

按现有脚本依赖，至少需要安装：

```bash
pip install numpy httpx zhipuai
```

如果需要调用对应 LLM，还需要准备相应平台的 API Key。

### 2. 配置 API Key

项目支持三种读取方式，优先级从高到低为：

- 命令行参数，例如 `--api-key`
- 环境变量，例如 `ZHIPUAI_API_KEY`、`DEEPSEEK_API_KEY`
- 本地配置文件 `config/api_keys.json`

首次使用时可参考：

```text
config/api_keys.example.json
```

将其内容写入本地 `config/api_keys.json`。该文件已加入 `.gitignore`，不会提交到远程仓库。

### 3. 放入原始小说

将原始小说文本放到：

```text
data/txt/novel_raw.txt
```

### 4. 执行基础预处理

```bash
python3 scripts/preprocess_novel.py
```

这一步会输出：

- `data/txt/novel_clean.txt`
- `data/txt/chapters/`
- `data/txt/chapters.jsonl`

### 5. 抽样做章节结构化抽取

```bash
python3 scripts/sample_chapter_extracts.py --chapter-nos 1 2 20 38
```

### 6. 生成 chunk

```bash
python3 scripts/generate_chunks.py
```

### 7. 构建向量索引

```bash
python3 scripts/build_vector_index.py
```

### 8. 测试向量检索

```bash
python3 scripts/search_vector.py "任盈盈是谁"
python3 scripts/search_vector.py "第10章发生了什么" --type chapter_summary
```

## 主要产物

项目会逐步生成以下核心数据文件：

- `data/txt/chapters.jsonl`：章节级原文数据
- `data/entities_raw.jsonl`：原始实体候选
- `data/entities_merged.jsonl`：实体合并结果
- `data/events_raw.jsonl`：原始事件候选
- `data/events_merged.jsonl`：事件合并结果
- `data/timelines/`：主时间线、角色时间线、因果关系
- `data/chapter_summaries.jsonl`：章节摘要
- `data/range_summaries.jsonl`：范围摘要
- `data/character_arc_summaries.jsonl`：角色成长线摘要
- `data/chunks.jsonl`：原文切片结果
- `data/vector_index/`：向量索引

## 技术特点

- 以“代码做确定性处理，LLM 做高价值抽取和归纳”为核心思路。
- 尽量做到每章只调用一次模型，降低长篇小说建库成本。
- 把实体、事件、摘要和原文 chunk 分层组织，兼顾检索召回与答案组织。
- 后续可以继续扩展全文检索、元数据库和评测体系。

## 补充说明

- 更详细的阶段说明可见 `项目文件说明.md`。
- 完整的建库思路和模型分工可见 `NovelAIAgent建库执行方案.md`。

