# 小说专家 Agent 建库执行方案

## 1. 目标

本文档描述如何从一个长篇小说 `txt` 文件出发，构建一个“小说专家 Agent”的知识库。

核心方案是：

- 章节解析、清洗、切片等确定性步骤尽量用代码完成。
- 每章只调用一次 LLM，同时产出章节摘要、实体、事件、伏笔、关系变化等结构化数据。
- 后续实体合并、事件合并、阶段摘要、索引构建基于结构化产物继续处理。
- 检索层使用向量检索、全文检索和元数据查询组合。

输入：

```text
novel.txt
```

最终输出：

```text
chapters.jsonl
chapter_extracts.jsonl
entities_raw.jsonl
entities_merged.jsonl
events_raw.jsonl
events_merged.jsonl
chapter_summaries.jsonl
range_summaries.jsonl
chunks.jsonl
vector_index
fulltext_index
metadata.db
```

## 2. GLM 模型使用原则

当前 token 余额占比：

```text
glm-4.5-air：48%
glm-4.6v：24%
glm-4.7：20%
glm-5.1：8%
```

推荐分工：


| 模型            | 推荐用途                         |
| ------------- | ---------------------------- |
| `glm-4.5-air` | 大批量、低成本、重复性任务主力              |
| `glm-4.6v`    | 中等复杂度抽取、修正、摘要聚合              |
| `glm-4.7`     | 复杂实体合并、事件线整理、关键质量校验          |
| `glm-5.1`     | 少量高价值任务：抽取模板定稿、疑难样本评估、最终规则校准 |


推荐消耗策略：

```text
glm-4.5-air：承担 70%~80% 的章节抽取
glm-4.6v：承担 20%~30% 的章节抽取 + 部分聚合
glm-4.7：承担实体/事件合并、疑难章节复查
glm-5.1：只做 prompt 校准、样本评测、最终质量裁判
```

不要用 `glm-5.1` 跑全量章节。它余额最少，应该只用于制定标准和抽检高难样本。

## 3. 文本清洗

输入：

```text
novel.txt
```

处理方式：

代码完成，不使用 LLM。

处理内容：

- 统一编码为 UTF-8。
- 去除广告、下载站水印、重复空行。
- 统一换行符。
- 保留章节标题。
- 保留正文段落。
- 记录原始字符偏移，方便后续引用原文。

输出：

```text
clean_novel.txt
```

推荐模型：

```text
不使用 LLM
```

## 4. 章节解析

输入：

```text
clean_novel.txt
```

处理方式：

代码完成。

需要识别常见章节标题：

```text
第一章 xxx
第1章 xxx
正文 第三百二十章 xxx
卷一 xxx
Chapter 1
```

输出：

```text
chapters.jsonl
```

单条结构示例：

```json
{
  "chapter_id": "ch_000001",
  "chapter_no": 1,
  "title": "第一章 少年出山",
  "volume": "卷一",
  "text": "本章正文……",
  "char_start": 0,
  "char_end": 5321
}
```

推荐模型：

```text
不使用 LLM
```

说明：

章节解析优先用代码，不建议让模型逐章判断，否则浪费 token 且稳定性差。

## 5. 章节抽样与抽取标准校准

输入：

```text
chapters.jsonl
```

处理方式：

先抽取 30 到 100 个样本章节，覆盖：

- 前期章节。
- 中期章节。
- 后期章节。
- 战斗章节。
- 对话章节。
- 设定密集章节。
- 多人物章节。
- 伏笔密集章节。
- 章节标题异常样本。

目标：

- 确定每章一次性抽取的输出结构。
- 确定实体、事件、伏笔、关系变化等字段边界。
- 确定哪些内容必须抽取，哪些内容可以忽略。
- 评估不同模型的输出质量。

输出：

```text
extract_schema.json
prompt_version_v1.txt
sample_outputs/
quality_report.md
```

推荐模型：

```text
主用 glm-5.1
辅用 glm-4.7
```

原因：

这是决定后续几千章质量的关键步骤，值得使用较强模型校准。但样本量小，整体消耗可控。

## 6. 每章一次性结构化抽取

这是最核心步骤。

输入：

```text
chapters.jsonl
extract_schema.json
prompt_version_v1.txt
```

处理方式：

每章调用一次 LLM。输入当前章节原文，输出结构化 JSON。

每章需要一次性产出：

- 章节摘要。
- 本章一句话概括。
- 出场人物。
- 人物别名 / 称呼。
- 地点。
- 组织。
- 物品 / 法宝。
- 功法 / 技能。
- 境界 / 等级。
- 关键事件。
- 人物关系变化。
- 伏笔。
- 冲突。
- 死亡、受伤、突破、获得物品等状态变化。
- 可用于引用的原文证据。

输出：

```text
chapter_extracts.jsonl
```

单条结构示例：

```json
{
  "chapter_id": "ch_000001",
  "chapter_no": 1,
  "title": "第一章 少年出山",
  "summary": "本章讲述林寒离开山村，获得老村长赠予的玉佩。",
  "one_sentence": "林寒告别山村，正式踏上修行之路。",
  "characters": [],
  "locations": [],
  "organizations": [],
  "items": [],
  "skills": [],
  "realms": [],
  "events": [],
  "relationship_changes": [],
  "foreshadowing": [],
  "evidence": []
}
```

推荐模型：

```text
主力：glm-4.5-air
补充：glm-4.6v
疑难章节：glm-4.7
```

建议分配：

```text
普通章节：glm-4.5-air，约 70%~80%
设定密集 / 多人物 / 长章节：glm-4.6v，约 20%~30%
抽取失败 / JSON 不合法 / 明显漏抽：glm-4.7 复跑
```

不建议：

```text
不要用 glm-5.1 跑全量章节
```

## 7. 抽取结果格式校验

输入：

```text
chapter_extracts.jsonl
extract_schema.json
```

处理方式：

代码完成第一轮校验。

校验内容：

- JSON 是否合法。
- 必填字段是否存在。
- 字段类型是否正确。
- `chapter_id` 是否匹配。
- evidence 是否能对应原文。
- 是否出现空输出。
- 是否出现模型废话。
- 是否出现超长字段。

输出：

```text
chapter_extracts_valid.jsonl
chapter_extracts_invalid.jsonl
```

推荐模型：

```text
第一轮不使用 LLM
失败重跑使用 glm-4.5-air 或 glm-4.6v
多次失败再用 glm-4.7
```

## 8. 原始实体候选生成

输入：

```text
chapter_extracts_valid.jsonl
```

处理方式：

代码为主，把每章抽取出的实体平铺出来：

```text
characters
locations
organizations
items
skills
realms
```

输出：

```text
entities_raw.jsonl
```

示例：

```json
{
  "raw_entity_id": "raw_ch_000001_001",
  "name": "林寒",
  "type": "character",
  "aliases": ["林小子"],
  "chapter_id": "ch_000001",
  "chapter_no": 1,
  "description": "山村少年，本章离开山村。",
  "evidence": []
}
```

推荐模型：

```text
不使用 LLM
```

## 9. 实体合并与别名归一

输入：

```text
entities_raw.jsonl
chapters.jsonl
chapter_extracts_valid.jsonl
```

目标：

把同一实体的不同叫法合并，例如：

```text
林寒
林小子
少主
青衣少年
```

注意：

“他”“她”“那人”“众人”“黑衣人”这类泛称一般不要直接作为别名，除非上下文非常明确。

处理方式建议分三层：

第一层，代码规则：

- 完全同名合并。
- 同类型同名合并。
- 明确 aliases 合并。
- 去掉无效实体，如“众人”“黑衣人”这类不稳定泛称。

第二层，轻量 LLM 批处理：

- 按类型分组。
- 按名称相似度分桶。
- 每 100 到 300 个候选一批。
- 让模型判断是否同一实体。

第三层，高价值实体复核：

- 主角。
- 高频角色。
- 高频组织。
- 高频物品。
- 关键地点。
- 境界体系。

输出：

```text
entities_merged.jsonl
entity_alias_map.json
```

推荐模型：

```text
普通合并：glm-4.6v
复杂合并：glm-4.7
少量争议样本裁判：glm-5.1
```

不建议用 `glm-4.5-air` 做复杂实体合并，因为别名归一会影响后面所有问答质量。

## 10. 原始事件候选生成

输入：

```text
chapter_extracts_valid.jsonl
entities_merged.jsonl
entity_alias_map.json
```

处理方式：

代码为主。

把每章的 events 平铺成事件候选，并把事件中的人物、地点、物品映射到标准实体 ID。

输出：

```text
events_raw.jsonl
```

示例：

```json
{
  "raw_event_id": "event_ch_000001_001",
  "chapter_id": "ch_000001",
  "chapter_no": 1,
  "title": "林寒离开山村",
  "participants": ["char_linhang", "char_old_village_head"],
  "location": "loc_mountain_village",
  "summary": "林寒告别老村长，离开山村前往青云城。",
  "event_type": "departure",
  "impact": "开启主角修行之路。",
  "evidence": []
}
```

推荐模型：

```text
不使用 LLM
```

## 11. 事件合并与时间线整理

输入：

```text
events_raw.jsonl
entities_merged.jsonl
chapters.jsonl
```

目标：

- 合并重复事件。
- 建立事件时间线。
- 标记事件类型。
- 标记事件影响。
- 连接前后因果。
- 关联人物成长线、组织冲突线、物品线。

输出：

```text
events_merged.jsonl
timelines/
  main_timeline.jsonl
  character_timelines.jsonl
  item_timelines.jsonl
  organization_timelines.jsonl
```

推荐模型：

```text
普通事件整理：glm-4.6v
复杂剧情线 / 跨章节因果：glm-4.7
关键主线最终校验：glm-5.1 少量使用
```

说明：

事件合并比章节抽取更需要推理。尤其是“同一事件被多个章节持续描写”的情况，建议用 `glm-4.7` 处理高频事件和主线事件。

## 12. 章节摘要表生成

输入：

```text
chapter_extracts_valid.jsonl
```

处理方式：

代码提取即可。

从每章抽取结果中拿出：

```text
summary
one_sentence
major_events
characters
locations
foreshadowing
```

输出：

```text
chapter_summaries.jsonl
```

推荐模型：

```text
不额外使用 LLM
```

因为章节摘要已经在第 6 步生成过，不要重复消耗 token。

## 13. 阶段摘要 / 卷摘要生成

输入：

```text
chapter_summaries.jsonl
events_merged.jsonl
entities_merged.jsonl
```

处理方式：

按范围聚合：

```text
每 10 章摘要
每 50 章摘要
每 100 章摘要
每卷摘要
全书主线摘要
人物成长线摘要
物品线摘要
组织冲突线摘要
```

输出：

```text
range_summaries.jsonl
volume_summaries.jsonl
character_arc_summaries.jsonl
item_arc_summaries.jsonl
organization_arc_summaries.jsonl
```

推荐模型：

```text
10章/50章摘要：glm-4.5-air 或 glm-4.6v
100章/卷摘要：glm-4.6v
人物成长线/主线剧情：glm-4.7
最终全书总览：glm-5.1 少量使用
```

建议：

阶段摘要不要直接喂原文，应该喂前面已经生成的章节摘要和事件表。这样成本低很多。

## 14. 原文 Chunk 切片

输入：

```text
chapters.jsonl
```

处理方式：

代码完成。

切片策略：

```text
每个 chunk 500~1000 中文字
chunk 重叠 100~200 字
不跨章节
保留章节号、标题、段落位置
```

输出：

```text
chunks.jsonl
```

推荐模型：

```text
不使用 LLM
```

## 15. 向量索引构建

输入：

```text
chunks.jsonl
chapter_summaries.jsonl
range_summaries.jsonl
entities_merged.jsonl
events_merged.jsonl
```

处理方式：

分别向量化：

```text
原文 chunk
章节摘要
阶段摘要
实体描述
事件描述
```

输出：

```text
vector_index
```

推荐模型：

```text
不使用 GLM 生成模型
使用 embedding 模型
```

## 16. 全文检索索引构建

输入：

```text
chunks.jsonl
chapters.jsonl
entities_merged.jsonl
events_merged.jsonl
```

处理方式：

建立关键词索引，支持：

```text
人名
别名
地点
法宝
功法
台词
章节号
事件标题
```

输出：

```text
fulltext_index
```

推荐模型：

```text
不使用 LLM
```

## 17. 元数据库入库

输入：

```text
chapters.jsonl
chunks.jsonl
chapter_extracts_valid.jsonl
entities_merged.jsonl
events_merged.jsonl
range_summaries.jsonl
```

处理方式：

导入 SQLite / Postgres。

核心表：

```text
chapters
chunks
chapter_summaries
range_summaries
entities
entity_aliases
events
event_entities
timelines
```

输出：

```text
metadata.db
```

推荐模型：

```text
不使用 LLM
```

## 18. 测试问题集评测

输入：

```text
metadata.db
vector_index
fulltext_index
test_questions.jsonl
```

测试问题应覆盖：

- 精确原文检索。
- 人物首次出场。
- 物品首次出现。
- 角色经历总结。
- 组织关系。
- 跨章节剧情因果。
- 伏笔埋下和回收。
- 某章节发生了什么。
- 某 100 章范围内主线总结。

输出：

```text
eval_report.md
bad_cases.jsonl
retrieval_debug.jsonl
```

推荐模型：

```text
普通自动评测：glm-4.6v
复杂 bad case 分析：glm-4.7
少量最终裁判：glm-5.1
```

## 19. 推荐执行顺序

最稳妥的顺序：

```text
1. 清洗 novel.txt
2. 解析 chapters.jsonl
3. 抽样 30~100 章，用 glm-5.1/glm-4.7 校准输出格式
4. 小批量跑 100 章，用 glm-4.5-air/glm-4.6v 验证质量
5. 修正 schema 和 prompt
6. 全量章节抽取
7. 校验 JSON，失败章节重跑
8. 生成 entities_raw.jsonl
9. 合并实体，生成 entities_merged.jsonl
10. 生成 events_raw.jsonl
11. 合并事件和时间线
12. 生成章节摘要、阶段摘要
13. 原文切 chunk
14. 建向量索引
15. 建全文索引
16. 入 metadata.db
17. 做测试问题集评测
18. 根据 bad case 调整检索策略和抽取策略
```

## 20. 模型分配总览


| 步骤      | 推荐模型                                   |
| ------- | -------------------------------------- |
| 文本清洗    | 不用 LLM                                 |
| 章节解析    | 不用 LLM                                 |
| 抽取标准校准  | `glm-5.1` + `glm-4.7`                  |
| 每章结构化抽取 | 主用 `glm-4.5-air`，辅用 `glm-4.6v`         |
| 抽取失败重跑  | `glm-4.6v`，严重失败用 `glm-4.7`             |
| 原始实体生成  | 不用 LLM                                 |
| 实体合并    | `glm-4.6v` + `glm-4.7`                 |
| 实体争议裁判  | 少量 `glm-5.1`                           |
| 原始事件生成  | 不用 LLM                                 |
| 事件合并    | `glm-4.6v` + `glm-4.7`                 |
| 主线时间线整理 | `glm-4.7`                              |
| 最终主线校验  | 少量 `glm-5.1`                           |
| 章节摘要表   | 不额外用 LLM                               |
| 阶段摘要    | `glm-4.5-air` / `glm-4.6v` / `glm-4.7` |
| 向量索引    | embedding 模型                           |
| 全文索引    | 不用 LLM                                 |
| 元数据库    | 不用 LLM                                 |
| 测试评测    | `glm-4.6v` / `glm-4.7` / 少量 `glm-5.1`  |


## 21. 最终建议

把 `glm-4.5-air` 当作全量章节抽取主力，把 `glm-4.6v` 用在较复杂章节和聚合任务，把 `glm-4.7` 留给实体合并、事件合并、时间线整理等高影响步骤，把 `glm-5.1` 留给少量规则校准和质量裁判。

这套方案的关键不是“让最强模型读完整本书”，而是：

- 先用少量强模型定标准。
- 再用轻量模型稳定跑全量章节。
- 最后把强模型用在会影响全局质量的合并和校验节点。

