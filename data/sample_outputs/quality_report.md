# 章节抽样质量记录

## 抽样范围

- 模型：`glm-5.1`
- Prompt：`data/prompts/prompt_version_v1.md`
- 样本章节：第 1、2、20、38 章
- 输出目录：`sample_outputs/`

## 产物

- `sample_outputs/ch_000001.json`
- `sample_outputs/ch_000002.json`
- `sample_outputs/ch_000020.json`
- `sample_outputs/ch_000038.json`
- `sample_outputs/sample_manifest.json`

同时保留了模型原始响应：

- `sample_outputs/ch_000001.raw.txt`
- `sample_outputs/ch_000002.raw.txt`
- `sample_outputs/ch_000020.raw.txt`
- `sample_outputs/ch_000038.raw.txt`

## 校验结果

4 个样本均已通过基础结构校验：

- 顶层字段完整。
- `chapter_id`、`chapter_no` 与输入章节一致。
- 输出可被 `json.loads` 解析。

字段数量概览：

| 章节 | characters | events | conflicts | foreshadowing | state_changes | evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ch_000001 | 12 | 5 | 2 | 3 | 4 | 10 |
| ch_000002 | 12 | 7 | 3 | 3 | 4 | 10 |
| ch_000020 | 8 | 9 | 6 | 6 | 6 | 8 |
| ch_000038 | 12 | 7 | 3 | 3 | 6 | 10 |

## 过程记录

- 初版 Prompt 下，模型倾向只输出 `summary`、`one_sentence`、`characters` 等前半部分字段。
- 已在 Prompt 中补充硬性约束：顶层字段不可省略、数组数量上限、敏感情节中性概括。
- 第 2 章原始响应存在一个 JSON 小语法错误，已保留 raw，并修复为可解析 JSON。
- 第 20 章首次完整抽取缺少部分字段，已使用 `glm-5.1` 对缺失字段补抽并合并。

## 后续建议

- 将当前字段结构沉淀为 `extract_schema.json`。
- 增加自动校验脚本，覆盖字段完整性、字段类型、章节号一致性和证据非空检查。
- 后续全量跑 `glm-4.5-air` 前，建议再抽 3 到 5 章做低成本模型对比。
