"""CogMem Engine — main entry point."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Callable

from cogmem.core.config import CogMemConfig
from cogmem.core.memory import (
    CogMemConfig as _Cfg,
    EncodeResult,
    MemoryHealthReport,
    MemoryItem,
    MemoryType,
    RecallResult,
)
from cogmem.operations.encode import EncodeOperation
from cogmem.operations.recall import RecallOperation
from cogmem.operations.consolidate import ConsolidateOperation
from cogmem.operations.forget import ForgetOperation
from cogmem.operations.reflect import ReflectOperation
from cogmem.storage.sqlite_backend import SQLiteBackend


class CogMem:
    """Cognitive Memory Operations Framework for LLM Agents.

    Transforms agent memory from passive read/write storage into an active
    cognitive system with contradiction detection, strategic forgetting,
    and self-improvement.

    Usage:
        mem = CogMem()
        mem.encode("User prefers Python for scripting")
        results = mem.recall("What language does user prefer?")
    """

    def __init__(
        self,
        config: CogMemConfig | None = None,
        storage_path: str | None = None,
        llm_client: Any = None,
    ) -> None:
        self.config = config or CogMemConfig()
        if storage_path:
            self.config.storage.sqlite_path = storage_path

        # Initialize storage backend
        self._storage = SQLiteBackend(self.config.storage)

        # Initialize operations
        self._encode_op = EncodeOperation(self._storage, self.config, llm_client)
        self._recall_op = RecallOperation(self._storage, self.config, llm_client)
        self._consolidate_op = ConsolidateOperation(self._storage, self.config, llm_client)
        self._forget_op = ForgetOperation(self._storage, self.config)
        self._reflect_op = ReflectOperation(self._storage, self.config, llm_client)

        # Event hooks
        self._hooks: dict[str, list[Callable]] = {}

        # Background task tracking
        self._consolidation_count = 0
        self._skills_extracted = 0

    # ── Core Operations ──────────────────────────────────────

    def encode(self, content: str, **kwargs) -> EncodeResult:
        """Encode a new memory with contradiction detection.

        Args:
            content: The memory content to store.
            **kwargs: Override memory_type, importance, tags, etc.

        Returns:
            EncodeResult with status, conflicts detected, and metadata.
        """
        result = asyncio.run(self._encode_op.execute(content, **kwargs))
        if result.conflicts:
            self._emit("encode.conflict_detected", {"conflicts": result.conflicts})
        return result

    def recall(
        self,
        query: str,
        top_k: int | None = None,
        context: str | None = None,
    ) -> list[RecallResult]:
        """Recall memories with confidence-aware retrieval.

        Args:
            query: Natural language query.
            top_k: Number of results (default from config).
            context: Current conversation context for reconsolidation check.

        Returns:
            List of RecallResult sorted by score.
        """
        return asyncio.run(self._recall_op.execute(query, top_k=top_k, context=context))

    def consolidate(self) -> dict[str, int]:
        """Run memory consolidation: merge, promote, compress.

        Returns:
            Stats dict with counts of merged, promoted, compressed items.
        """
        result = asyncio.run(self._consolidate_op.execute())
        self._consolidation_count += 1
        self._emit("consolidate.completed", result)
        return result

    def forget(self) -> dict[str, int]:
        """Apply strategic forgetting: decay, compress, archive.

        Returns:
            Stats dict with counts of decayed, compressed, archived items.
        """
        result = asyncio.run(self._forget_op.execute())
        self._emit("forget.completed", result)
        return result

    def reflect(self) -> MemoryHealthReport:
        """Run self-reflection: gap detection, skill extraction, health report.

        Returns:
            MemoryHealthReport with comprehensive memory system analysis.
        """
        result = asyncio.run(self._reflect_op.execute())
        self._emit("reflect.completed", {"report": result})
        return result

    # ── Utility Operations ───────────────────────────────────

    def pin(self, memory_id: str) -> bool:
        """Pin a memory to exempt it from forgetting."""
        item = asyncio.run(self._storage.read(memory_id))
        if item is None:
            return False
        # Check max pinned
        pinned = asyncio.run(
            self._storage.search_by_metadata({"is_pinned": True})
        )
        if len(pinned) >= self.config.forget.max_pinned:
            return False
        item.is_pinned = True
        item.strength = 1.0
        asyncio.run(self._storage.update(memory_id, is_pinned=True, strength=1.0))
        return True

    def unpin(self, memory_id: str) -> bool:
        """Unpin a memory, allowing it to decay normally."""
        asyncio.run(self._storage.update(memory_id, is_pinned=False))
        return True

    def get(self, memory_id: str) -> MemoryItem | None:
        """Retrieve a specific memory by ID."""
        return asyncio.run(self._storage.read(memory_id))

    def search(
        self,
        query: str,
        top_k: int = 10,
        memory_type: MemoryType | None = None,
    ) -> list[MemoryItem]:
        """Simple search without cognitive operations. For debugging."""
        return asyncio.run(self._storage.search_fts(query, top_k))

    def stats(self) -> dict[str, Any]:
        """Get basic memory statistics."""
        return asyncio.run(self._storage.stats())

    # ── Event System ─────────────────────────────────────────

    def on(self, event: str, handler: Callable) -> None:
        """Register an event handler."""
        self._hooks.setdefault(event, []).append(handler)

    def _emit(self, event: str, data: Any) -> None:
        """Emit an event to all registered handlers."""
        for handler in self._hooks.get(event, []):
            try:
                handler(data)
            except Exception:
                pass  # Don't let event handlers break operations
