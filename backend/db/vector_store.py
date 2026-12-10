"""Vector storage backend (SQLite cosine similarity + optional PostgreSQL pgvector)."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

from backend import config


class VectorStore:
    """Stores document chunks and L2-normalized embeddings."""

    def __init__(self, db_path: Path = config.RAG_SQLITE_PATH, use_pgvector: bool = config.USE_PGVECTOR):
        self.db_path = Path(db_path)
        self.use_pgvector = use_pgvector
        self._init_schema()

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        if self.use_pgvector:
            import psycopg2
            with psycopg2.connect(**config.PG_CONFIG) as conn, conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id BIGSERIAL PRIMARY KEY,
                        title TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT 'kb',
                        content TEXT NOT NULL,
                        embedding vector(768) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
            return

        with self._connect_sqlite() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'kb',
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_title ON documents(title);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_source ON documents(source);")
            conn.commit()

    def delete_document(self, title: str) -> None:
        if self.use_pgvector:
            import psycopg2
            with psycopg2.connect(**config.PG_CONFIG) as conn, conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE title = %s", (title,))
            return

        with self._connect_sqlite() as conn:
            conn.execute("DELETE FROM documents WHERE title = ?", (title,))
            conn.commit()

    def clear(self, source: Optional[str] = None) -> int:
        if self.use_pgvector:
            import psycopg2
            with psycopg2.connect(**config.PG_CONFIG) as conn, conn.cursor() as cur:
                if source:
                    cur.execute("DELETE FROM documents WHERE source = %s", (source,))
                else:
                    cur.execute("DELETE FROM documents")
                return int(cur.rowcount or 0)

        with self._connect_sqlite() as conn:
            if source:
                cur = conn.execute("DELETE FROM documents WHERE source = ?", (source,))
            else:
                cur = conn.execute("DELETE FROM documents")
            conn.commit()
            return int(cur.rowcount or 0)

    def upsert_document(
        self,
        title: str,
        chunks: list[str],
        embeddings: list[list[float]],
        source: str = "kb",
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match")

        if self.use_pgvector:
            import psycopg2
            with psycopg2.connect(**config.PG_CONFIG) as conn, conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE title = %s", (title,))
                for chunk, emb in zip(chunks, embeddings):
                    vec_str = "[" + ",".join(map(str, emb)) + "]"
                    cur.execute(
                        "INSERT INTO documents (title, source, content, embedding) VALUES (%s, %s, %s, %s::vector)",
                        (title, source, chunk, vec_str),
                    )
            return len(chunks)

        with self._connect_sqlite() as conn:
            conn.execute("DELETE FROM documents WHERE title = ?", (title,))
            for chunk, emb in zip(chunks, embeddings):
                arr = np.asarray(emb, dtype=np.float32)
                norm = np.linalg.norm(arr)
                if norm > 0:
                    arr = arr / norm
                conn.execute(
                    "INSERT INTO documents (title, source, content, embedding, dim) VALUES (?, ?, ?, ?, ?)",
                    (title, source, chunk, arr.tobytes(), int(arr.shape[0])),
                )
            conn.commit()
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        source_filter: Optional[str] = None,
    ) -> list[dict]:
        if self.use_pgvector:
            import psycopg2
            vec_str = "[" + ",".join(map(str, query_embedding)) + "]"
            with psycopg2.connect(**config.PG_CONFIG) as conn, conn.cursor() as cur:
                if source_filter:
                    cur.execute(
                        """
                        SELECT title, source, content, 1 - (embedding <=> %s::vector) AS score
                        FROM documents
                        WHERE source = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (vec_str, source_filter, vec_str, top_k),
                    )
                else:
                    cur.execute(
                        """
                        SELECT title, source, content, 1 - (embedding <=> %s::vector) AS score
                        FROM documents
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (vec_str, vec_str, top_k),
                    )
                rows = cur.fetchall()
            return [
                {"title": r[0], "source": r[1], "content": r[2], "score": float(r[3])}
                for r in rows
            ]

        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        with self._connect_sqlite() as conn:
            if source_filter:
                rows = conn.execute(
                    "SELECT title, source, content, embedding, dim FROM documents WHERE source = ?",
                    (source_filter,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT title, source, content, embedding, dim FROM documents"
                ).fetchall()

        scored: list[dict] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] != q.shape[0]:
                continue
            score = float(np.dot(q, vec))
            scored.append(
                {
                    "title": row["title"],
                    "source": row["source"],
                    "content": row["content"],
                    "score": score,
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def list_documents(self) -> list[dict]:
        if self.use_pgvector:
            import psycopg2
            with psycopg2.connect(**config.PG_CONFIG) as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT title, source, COUNT(*) AS chunks, MAX(created_at) AS updated_at
                    FROM documents
                    GROUP BY title, source
                    ORDER BY title
                    """
                )
                return [
                    {"title": r[0], "source": r[1], "chunks": int(r[2]), "updated_at": str(r[3])}
                    for r in cur.fetchall()
                ]

        with self._connect_sqlite() as conn:
            rows = conn.execute(
                """
                SELECT title, source, COUNT(*) AS chunks, MAX(created_at) AS updated_at
                FROM documents
                GROUP BY title, source
                ORDER BY source, title
                """
            ).fetchall()
        return [
            {"title": r["title"], "source": r["source"], "chunks": int(r["chunks"]), "updated_at": r["updated_at"]}
            for r in rows
        ]

    def count_chunks(self) -> int:
        if self.use_pgvector:
            import psycopg2
            with psycopg2.connect(**config.PG_CONFIG) as conn, conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM documents")
                return int(cur.fetchone()[0])

        with self._connect_sqlite() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
        return int(row["cnt"]) if row else 0
