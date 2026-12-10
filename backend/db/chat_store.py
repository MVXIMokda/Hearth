"""Persistent SQLite storage for Assistant chat sessions and messages."""
from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Optional

from backend import config


def _make_title(text: str, max_len: int = 46) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "Новый чат"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


class ChatStore:
    """Stores Assistant conversation threads with full message metadata payloads."""

    def __init__(self, db_path: Path = config.CHATS_SQLITE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_msgs_session ON chat_messages(session_id, id);"
            )
            conn.commit()

    def list_sessions(self, limit: int = 40) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC, s.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "message_count": int(r["message_count"]),
            }
            for r in rows
        ]

    def create_session(self, title: str = "Новый чат") -> dict:
        sid = uuid.uuid4().hex
        safe_title = _make_title(title) if title and title != "Новый чат" else "Новый чат"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, title) VALUES (?, ?)",
                (sid, safe_title),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM chat_sessions WHERE id = ?",
                (sid,),
            ).fetchone()
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": [],
        }

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM chat_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                return None
            msg_rows = conn.execute(
                """
                SELECT id, role, content, payload_json, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        messages: list[dict] = []
        for mr in msg_rows:
            try:
                payload = json.loads(mr["payload_json"] or "{}")
            except Exception:
                payload = {}
            messages.append(
                {
                    "id": int(mr["id"]),
                    "role": mr["role"],
                    "content": mr["content"],
                    "payload": payload if isinstance(payload, dict) else {},
                    "created_at": mr["created_at"],
                }
            )
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": messages,
        }

    def append_messages(
        self,
        session_id: Optional[str],
        messages: list[dict],
        fallback_title: Optional[str] = None,
    ) -> dict:
        if not messages:
            raise ValueError("messages must not be empty")

        first_user_text = next(
            (str(m.get("content", "")).strip() for m in messages if m.get("role") == "user" and str(m.get("content", "")).strip()),
            "",
        )
        derived_title = _make_title(fallback_title or first_user_text or str(messages[0].get("content", "")))

        with self._connect() as conn:
            sid = session_id if session_id and session_id != "new" else None
            existing = None
            if sid:
                existing = conn.execute(
                    "SELECT id, title FROM chat_sessions WHERE id = ?",
                    (sid,),
                ).fetchone()

            if existing is None:
                sid = sid or uuid.uuid4().hex
                conn.execute(
                    "INSERT INTO chat_sessions (id, title) VALUES (?, ?)",
                    (sid, derived_title),
                )
                current_title = derived_title
            else:
                current_title = existing["title"]
                if current_title == "Новый чат" and first_user_text:
                    current_title = _make_title(first_user_text)
                    conn.execute(
                        "UPDATE chat_sessions SET title = ? WHERE id = ?",
                        (current_title, sid),
                    )

            for m in messages:
                role = str(m.get("role", "user"))
                content = str(m.get("content", ""))
                payload = m.get("payload") if isinstance(m.get("payload"), dict) else {}
                conn.execute(
                    """
                    INSERT INTO chat_messages (session_id, role, content, payload_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sid, role, content, json.dumps(payload, ensure_ascii=False)),
                )

            conn.execute(
                "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (sid,),
            )
            conn.commit()

        return {"id": sid, "title": current_title, "added": len(messages)}

    def rename_session(self, session_id: str, title: str) -> bool:
        clean = _make_title(title)
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (clean, session_id),
            )
            conn.commit()
            return (cur.rowcount or 0) > 0

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
            conn.commit()
            return (cur.rowcount or 0) > 0
