"""SQLite + ChromaDB storage backend."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from cogmem.core.config import StorageConfig
from cogmem.core.memory import MemoryItem
from cogmem.storage.base import StorageBackend


class SQLiteBackend(StorageBackend):
    """Default storage backend using SQLite for metadata + FTS5,
    with optional ChromaDB for vector search.

    Falls back to keyword-based similarity when ChromaDB is not available.
    """

    def __init__(self, config: StorageConfig) -> None:
        self._config = config
        self._db_path = Path(config.sqlite_path).expanduser()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._chroma = None
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database with schema."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    importance REAL DEFAULT 0.5,
                    strength REAL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed TEXT NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    is_pinned INTEGER DEFAULT 0,
                    tags TEXT DEFAULT '[]',
                    source TEXT DEFAULT 'encode',
                    parent_id TEXT,
                    is_archived INTEGER DEFAULT 0,
                    conflict_ids TEXT DEFAULT '[]',
                    resolution_history TEXT DEFAULT '[]'
                )
            """)
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    id, content, tags,
                    content='memories',
                    content_rowid='rowid'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conflict_log (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    old_memory_id TEXT NOT NULL,
                    old_content TEXT NOT NULL,
                    new_content TEXT NOT NULL,
                    conflict_type TEXT NOT NULL,
                    resolution_strategy TEXT NOT NULL,
                    reasoning TEXT
                )
            """)
            conn.commit()

        # Try to initialize ChromaDB
        try:
            import chromadb
            chroma_path = Path(self._config.chroma_path).expanduser()
            chroma_path.mkdir(parents=True, exist_ok=True)
            self._chroma = chromadb.PersistentClient(path=str(chroma_path))
            self._collection = self._chroma.get_or_create_collection(
                name="cogmem_memories",
                metadata={"hnsw:space": "cosine"},
            )
        except ImportError:
            self._chroma = None

    async def write(self, item: MemoryItem) -> str:
        """Write a memory item to SQLite and optionally ChromaDB."""
        now = datetime.now().isoformat()

        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO memories
                (id, content, memory_type, importance, strength,
                 created_at, updated_at, last_accessed, access_count,
                 is_pinned, tags, source, parent_id, is_archived,
                 conflict_ids, resolution_history)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item.id,
                item.content,
                item.memory_type.value,
                item.importance,
                item.strength,
                item.created_at.isoformat(),
                now,
                item.last_accessed.isoformat(),
                item.access_count,
                int(item.is_pinned),
                json.dumps(item.tags),
                item.source,
                item.parent_id,
                int(item.is_archived),
                json.dumps(item.conflict_ids),
                json.dumps([r.to_dict() for r in item.resolution_history]),
            ))
            # FTS5 insert
            conn.execute("""
                INSERT OR REPLACE INTO memories_fts (id, content, tags)
                VALUES (?, ?, ?)
            """, (item.id, item.content, " ".join(item.tags)))
            conn.commit()

        # ChromaDB upsert
        if self._chroma and item.embedding:
            self._collection.upsert(
                ids=[item.id],
                documents=[item.content],
                metadatas=[{
                    "memory_type": item.memory_type.value,
                    "importance": item.importance,
                    "strength": item.strength,
                    "is_pinned": item.is_pinned,
                    "is_archived": item.is_archived,
                }],
            )
        elif self._chroma and not item.embedding:
            # ChromaDB can embed automatically
            self._collection.upsert(
                ids=[item.id],
                documents=[item.content],
                metadatas=[{
                    "memory_type": item.memory_type.value,
                    "importance": item.importance,
                    "strength": item.strength,
                    "is_pinned": item.is_pinned,
                    "is_archived": item.is_archived,
                }],
            )

        return item.id

    async def read(self, memory_id: str) -> MemoryItem | None:
        """Read a memory item by ID."""
        with sqlite3.connect(self._db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_item(row)

    async def update(self, memory_id: str, **fields: Any) -> bool:
        """Update specific fields of a memory item."""
        if not fields:
            return False

        # Always update updated_at
        fields["updated_at"] = datetime.now().isoformat()

        set_clauses = []
        values = []
        for key, value in fields.items():
            if key in ("tags", "conflict_ids", "resolution_history") and isinstance(value, (list, dict)):
                value = json.dumps(value)
            set_clauses.append(f"{key} = ?")
            values.append(value)

        values.append(memory_id)

        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                f"UPDATE memories SET {', '.join(set_clauses)} WHERE id = ?",
                values,
            )
            conn.commit()

        # Update ChromaDB metadata if relevant
        if self._chroma and any(k in fields for k in ("importance", "strength", "is_pinned", "is_archived")):
            item = await self.read(memory_id)
            if item:
                self._collection.update(
                    ids=[memory_id],
                    metadatas=[{
                        "memory_type": item.memory_type.value,
                        "importance": item.importance,
                        "strength": item.strength,
                        "is_pinned": item.is_pinned,
                        "is_archived": item.is_archived,
                    }],
                )

        return True

    async def delete(self, memory_id: str) -> bool:
        """Delete a memory item."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.execute("DELETE FROM memories_fts WHERE id = ?", (memory_id,))
            conn.commit()

        if self._chroma:
            try:
                self._collection.delete(ids=[memory_id])
            except Exception:
                pass

        return True

    async def search_vector(
        self,
        query_text: str = "",
        query_embedding: list[float] | None = None,
        top_k: int = 10,
    ) -> list[MemoryItem]:
        """Search by vector similarity using ChromaDB, or fallback to keyword."""
        if self._chroma and query_text:
            try:
                results = self._collection.query(
                    query_texts=[query_text],
                    n_results=min(top_k, self._collection.count()),
                    where={"is_archived": False},
                )
                if results["ids"] and results["ids"][0]:
                    ids = results["ids"][0]
                    items = []
                    for mid in ids:
                        item = await self.read(mid)
                        if item and not item.is_archived:
                            items.append(item)
                    return items
            except Exception:
                pass

        # Fallback: use FTS search
        return await self.search_fts(query_text, top_k)

    async def search_fts(self, query: str, top_k: int = 10) -> list[MemoryItem]:
        """Full-text search using SQLite FTS5."""
        with sqlite3.connect(self._db_path) as conn:
            conn.row_factory = sqlite3.Row
            try:
                cursor = conn.execute("""
                    SELECT m.* FROM memories m
                    JOIN memories_fts f ON m.id = f.id
                    WHERE memories_fts MATCH ?
                    AND m.is_archived = 0
                    ORDER BY rank
                    LIMIT ?
                """, (query, top_k))
                rows = cursor.fetchall()
            except sqlite3.OperationalError:
                # FTS5 might fail on special characters, fallback to LIKE
                cursor = conn.execute("""
                    SELECT * FROM memories
                    WHERE content LIKE ? AND is_archived = 0
                    LIMIT ?
                """, (f"%{query}%", top_k))
                rows = cursor.fetchall()

        return [self._row_to_item(row) for row in rows]

    async def search_by_metadata(self, filters: dict[str, Any]) -> list[MemoryItem]:
        """Search by metadata filters."""
        conditions = []
        values = []
        for key, value in filters.items():
            if isinstance(value, bool):
                conditions.append(f"{key} = {int(value)}")
            else:
                conditions.append(f"{key} = ?")
                values.append(value)

        where = " AND ".join(conditions) if conditions else "1=1"

        with sqlite3.connect(self._db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                f"SELECT * FROM memories WHERE {where}", values
            )
            rows = cursor.fetchall()

        return [self._row_to_item(row) for row in rows]

    async def stats(self) -> dict[str, Any]:
        """Get storage statistics."""
        with sqlite3.connect(self._db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            active = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE strength > 0.5 AND is_archived = 0"
            ).fetchone()[0]
            archived = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE is_archived = 1"
            ).fetchone()[0]
            pinned = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE is_pinned = 1"
            ).fetchone()[0]

        return {
            "total": total,
            "active": active,
            "archived": archived,
            "pinned": pinned,
            "chroma_available": self._chroma is not None,
        }

    def _row_to_item(self, row: sqlite3.Row) -> MemoryItem:
        """Convert a SQLite row to a MemoryItem."""
        from cogmem.core.memory import ConflictResolution

        tags = json.loads(row["tags"]) if row["tags"] else []
        conflict_ids = json.loads(row["conflict_ids"]) if row["conflict_ids"] else []
        resolution_raw = json.loads(row["resolution_history"]) if row["resolution_history"] else []
        resolution_history = [ConflictResolution.from_dict(r) for r in resolution_raw]

        return MemoryItem(
            id=row["id"],
            content=row["content"],
            memory_type=MemoryType(row["memory_type"]),
            importance=row["importance"],
            strength=row["strength"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            access_count=row["access_count"],
            is_pinned=bool(row["is_pinned"]),
            tags=tags,
            source=row["source"],
            parent_id=row["parent_id"],
            is_archived=bool(row["is_archived"]),
            conflict_ids=conflict_ids,
            resolution_history=resolution_history,
        )


# Need to import MemoryType at module level for _row_to_item
from cogmem.core.memory import MemoryType
