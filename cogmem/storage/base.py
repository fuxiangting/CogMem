"""Abstract storage backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from cogmem.core.memory import MemoryItem


class StorageBackend(ABC):
    """Abstract base class for CogMem storage backends.

    All backends must implement these methods to support the full
    cognitive memory pipeline.
    """

    @abstractmethod
    async def write(self, item: MemoryItem) -> str:
        """Write a new memory item. Returns the item ID."""
        ...

    @abstractmethod
    async def read(self, memory_id: str) -> MemoryItem | None:
        """Read a memory item by ID. Returns None if not found."""
        ...

    @abstractmethod
    async def update(self, memory_id: str, **fields: Any) -> bool:
        """Update specific fields of a memory item. Returns success."""
        ...

    @abstractmethod
    async def delete(self, memory_id: str) -> bool:
        """Delete a memory item. Returns success."""
        ...

    @abstractmethod
    async def search_vector(
        self,
        query_text: str = "",
        query_embedding: list[float] | None = None,
        top_k: int = 10,
    ) -> list[MemoryItem]:
        """Search memories by vector similarity.

        Args:
            query_text: Text to embed and search (if no embedding provided).
            query_embedding: Pre-computed embedding to search with.
            top_k: Maximum number of results.

        Returns:
            List of MemoryItems sorted by similarity.
        """
        ...

    @abstractmethod
    async def search_fts(self, query: str, top_k: int = 10) -> list[MemoryItem]:
        """Search memories by full-text search (FTS5).

        Args:
            query: Search query string.
            top_k: Maximum number of results.

        Returns:
            List of MemoryItems sorted by relevance.
        """
        ...

    @abstractmethod
    async def search_by_metadata(self, filters: dict[str, Any]) -> list[MemoryItem]:
        """Search memories by metadata filters.

        Args:
            filters: Key-value pairs to filter by (e.g., {"is_archived": False}).

        Returns:
            List of matching MemoryItems.
        """
        ...

    @abstractmethod
    async def stats(self) -> dict[str, Any]:
        """Get storage statistics."""
        ...
