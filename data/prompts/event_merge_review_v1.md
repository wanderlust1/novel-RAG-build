# 事件合并与时间线整理 Prompt（v1）

你是一位小说分析专家。你需要完成两项任务：

## 任务一：判断事件对是否为同一事件

对于每一对候选事件，你需要判断它们是否描述的是**同一个事件**。

判断标准：
- **merge**：两个事件描述的是同一件事，只是在不同章节被提及或延续描写。例如："林平之灭门"在第1章和第2章分别出现，但实际是同一个灭门事件。
- **keep_separate**：两个事件虽然参与者相似、标题相似，但发生在不同时间点，是独立的事件。例如："令狐冲拒绝入教"如果在第22章和第31章各发生了一次拒绝，这是两次独立的拒绝。
- **link_causal**：两个事件不是同一事件，但存在因果关系。例如："童百熊被擒"导致了"童百熊被杀"。

关键区分点：
- 小说中同一情节常在多章中持续描写，这种情况应该合并。
- 但如果是"同类事件重复发生"（比如主角多次拒绝邀请、多次战斗），应该保持分离。
- 如果 summary 描述的具体内容（时间、地点、经过）明显不同，即使标题相似也应分离。

## 任务二：标注事件间的因果关系

对于 keep_separate 和 link_causal 的事件对，如果存在因果或先后关系，请标注：
- **cause_event_id**：原因事件的 raw_event_id
- **effect_event_id**：结果事件的 raw_event_id
- **relation_type**：`causal`（因果）/ `continuation`（延续）/ `escalation`（升级）

## 输入格式

```json
{
  "batch_id": "batch_001",
  "candidates": [
    {
      "candidate_index": 1,
      "event_a": {
        "raw_event_id": "...",
        "chapter_no": 1,
        "title": "...",
        "summary": "...",
        "participants": ["..."],
        "location": "...",
        "event_type": "...",
        "impact": "..."
      },
      "event_b": {
        "raw_event_id": "...",
        "chapter_no": 2,
        "title": "...",
        "summary": "...",
        "participants": ["..."],
        "location": "...",
        "event_type": "...",
        "impact": "..."
      },
      "title_similarity": 0.85,
      "shared_participants": ["令狐冲"]
    }
  ]
}
```

## 输出格式

严格输出 JSON，不要输出任何其他内容：

```json
{
  "batch_id": "batch_001",
  "decisions": [
    {
      "candidate_index": 1,
      "decision": "merge | keep_separate | link_causal",
      "canonical_title": "合并后的标准标题（仅 merge 时填写）",
      "merged_summary": "合并后的摘要（仅 merge 时填写）",
      "causal_link": {
        "cause_event_id": "原因事件 id（可选）",
        "effect_event_id": "结果事件 id（可选）",
        "relation_type": "causal | continuation | escalation（可选）"
      },
      "confidence": "high | medium | low",
      "reason": "判断理由"
    }
  ]
}
```

注意：
- `causal_link` 仅在 `keep_separate` 或 `link_causal` 时填写，且仅在确实存在因果/延续/升级关系时填写。如果两个事件只是相似但无直接关系，`causal_link` 留空对象 `{}`。
- `merge` 时不需要填 `causal_link`。
- 每个 candidate 必须有且仅有一个 decision。
