#!/usr/bin/env python3
"""第 17 步：元数据库入库（SQLite）。

将章节、实体、事件、摘要等结构化数据入库，支持精确查询。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "metadata.db"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def create_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS chapters (
            chapter_id TEXT PRIMARY KEY,
            chapter_no INTEGER NOT NULL,
            title TEXT NOT NULL,
            char_count INTEGER,
            summary TEXT,
            one_sentence TEXT
        );

        CREATE TABLE IF NOT EXISTS entities (
            entity_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            type TEXT NOT NULL,
            description TEXT,
            aliases TEXT,
            first_chapter INTEGER
        );

        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            event_type TEXT,
            summary TEXT,
            chapter_nos TEXT,
            participants TEXT
        );

        CREATE TABLE IF NOT EXISTS entity_aliases (
            alias TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            FOREIGN KEY (entity_id) REFERENCES entities(entity_id)
        );

        CREATE TABLE IF NOT EXISTS character_arcs (
            character TEXT PRIMARY KEY,
            arc_summary TEXT
        );

        CREATE TABLE IF NOT EXISTS range_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            range_label TEXT,
            range_type TEXT,
            summary TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
        CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(type);
        CREATE INDEX IF NOT EXISTS idx_entity_aliases_alias ON entity_aliases(alias);
        CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
        CREATE INDEX IF NOT EXISTS idx_chapters_no ON chapters(chapter_no);
    """)


def insert_chapters(conn: sqlite3.Connection) -> int:
    chapters = load_jsonl(DATA_DIR / "txt" / "chapters.jsonl")
    summaries = {}
    summary_path = DATA_DIR / "chapter_summaries.jsonl"
    if summary_path.exists():
        for s in load_jsonl(summary_path):
            summaries[s["chapter_no"]] = s

    rows = []
    for ch in chapters:
        s = summaries.get(ch["chapter_no"], {})
        rows.append((
            ch["chapter_id"],
            ch["chapter_no"],
            ch["title"],
            len(ch.get("text", "")),
            s.get("summary", ""),
            s.get("one_sentence", ""),
        ))
    conn.executemany("INSERT OR REPLACE INTO chapters VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def insert_entities(conn: sqlite3.Connection) -> int:
    entities = load_jsonl(DATA_DIR / "entities_merged.jsonl")
    rows = []
    alias_rows = []
    for e in entities:
        aliases = e.get("aliases", [])
        first_ch = min(e.get("source_chapters", [0])) if e.get("source_chapters") else None
        rows.append((
            e["entity_id"],
            e["name"],
            e["type"],
            e.get("description", ""),
            json.dumps(aliases, ensure_ascii=False),
            first_ch,
        ))
        for alias in aliases:
            alias_rows.append((alias, e["entity_id"]))
        alias_rows.append((e["name"], e["entity_id"]))

    conn.executemany("INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?)", rows)
    conn.executemany("INSERT OR REPLACE INTO entity_aliases VALUES (?,?)", alias_rows)
    return len(rows)


def insert_events(conn: sqlite3.Connection) -> int:
    events = load_jsonl(DATA_DIR / "events_merged.jsonl")
    rows = []
    for ev in events:
        participants = [p["name"] for p in ev.get("participants", []) if isinstance(p, dict)]
        rows.append((
            ev["event_id"],
            ev["title"],
            ev.get("event_type", ""),
            ev.get("summary", ""),
            json.dumps(ev.get("chapter_nos", []), ensure_ascii=False),
            json.dumps(participants, ensure_ascii=False),
        ))
    conn.executemany("INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def insert_character_arcs(conn: sqlite3.Connection) -> int:
    path = DATA_DIR / "character_arc_summaries.jsonl"
    if not path.exists():
        return 0
    arcs = load_jsonl(path)
    rows = [(a.get("character", ""), a.get("arc_summary", "")) for a in arcs]
    conn.executemany("INSERT OR REPLACE INTO character_arcs VALUES (?,?)", rows)
    return len(rows)


def insert_range_summaries(conn: sqlite3.Connection) -> int:
    path = DATA_DIR / "range_summaries.jsonl"
    if not path.exists():
        return 0
    rs = load_jsonl(path)
    rows = [(r.get("range", ""), r.get("range_type", ""), r.get("summary", "")) for r in rs]
    conn.executemany("INSERT INTO range_summaries (range_label, range_type, summary) VALUES (?,?,?)", rows)
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 17 步：元数据库入库")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    if args.db.exists():
        args.db.unlink()

    conn = sqlite3.connect(str(args.db))
    create_tables(conn)

    n = insert_chapters(conn)
    print(f"章节: {n} 条")

    n = insert_entities(conn)
    print(f"实体: {n} 条")

    n = insert_events(conn)
    print(f"事件: {n} 条")

    n = insert_character_arcs(conn)
    print(f"角色成长线: {n} 条")

    n = insert_range_summaries(conn)
    print(f"阶段摘要: {n} 条")

    conn.commit()
    conn.close()
    print(f"\n数据库已保存: {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
