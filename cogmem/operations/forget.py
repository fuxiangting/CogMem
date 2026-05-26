"""Forget operation — strategic decay and compression."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from cogmem.core.config import CogMemConfig, ForgetConfig
from cogmem.core.memory import MemoryItem, MemoryType
from cogmem.storage.base import StorageBackend


def compute_decay(
    memory: MemoryItem,
    elapsed_days: float,
    config: ForgetConfig,
) -> float:
    """Compute new strength after decay.

    Adaptive exponential decay:
    - Base half-life from memory type
    - Adjusted by importance (high importance decays slower)
    - Reinforced by recent access (spacing effect with diminishing returns)

    Args:
        memory: The memory item to decay.
        elapsed_days: Days since last strength update.
        config: Forgetting configuration.

    Returns:
        New strength value in [0, 1].
    """
    if memory.is_pinned:
        return 1.0

    # Base half-life from type
    type_key = memory.memory_type.value
    base_half_life = config.type_half_lives.get(type_key, 15.0)

    # Adjust by importance: high importance = slower decay
    adjusted_half_life = base_half_life * (0.5 + memory.importance)

    # Exponential decay
    decay_factor = 2 ** (-elapsed_days / adjusted_half_life)
    new_strength = memory.strength * decay_factor

    # Spacing effect: recent access reinforces
    if memory.access_count > 0 and elapsed_days < 1.0:
        reinforcement = 0.2 * (1.0 / (1.0 + memory.access_count))
        new_strength = min(1.0, new_strength + reinforcement)

    return max(0.0, min(1.0, new_strength))


class ForgetOperation:
    """Strategic forgetting: decay, compress, archive."""

    def __init__(
        self,
        storage: StorageBackend,
        config: CogMemConfig,
    ) -> None:
        self._storage = storage
        self._config = config.forget

    async def execute(self) -> dict[str, int]:
        """Run the full forgetting pipeline."""
        stats = {
            "decayed": 0,
            "compressed": 0,
            "archived": 0,
            "protected": 0,
        }

        all_memories = await self._storage.search_by_metadata({"is_archived": False})
        now = datetime.now()

        # Phase 1: Apply decay to all non-pinned memories
        for memory in all_memories:
            if memory.is_pinned:
                stats["protected"] += 1
                continue

            elapsed_days = (now - memory.updated_at).total_seconds() / 86400
            new_strength = compute_decay(memory, elapsed_days, self._config)

            if abs(new_strength - memory.strength) > 0.01:
                await self._storage.update(memory.id, strength=new_strength)
                memory.strength = new_strength
                stats["decayed"] += 1

        # Phase 2: Compress low-strength memories
        low_strength = [
            m for m in all_memories
            if 0 < m.strength < self._config.compression_threshold and not m.is_pinned
        ]
        compressed = await self._compress_group(low_strength)
        stats["compressed"] = compressed

        # Phase 3: Archive very low strength
        to_archive = [
            m for m in all_memories
            if m.strength < self._config.archive_threshold and not m.is_pinned
        ]
        for memory in to_archive:
            await self._storage.update(memory.id, is_archived=True)
            stats["archived"] += 1

        return stats

    async def _compress_group(self, memories: list[MemoryItem]) -> int:
        """Compress a group of low-strength memories into summaries."""
        if not memories:
            return 0

        # Group by type and tags
        groups: dict[str, list[MemoryItem]] = {}
        for mem in memories:
            key = f"{mem.memory_type.value}:{','.join(sorted(mem.tags))}"
            groups.setdefault(key, []).append(mem)

        compressed = 0
        for key, group in groups.items():
            if len(group) < 2:
                continue

            # Create compressed summary
            contents = [m.content[:100] for m in group]
            summary = (
                f"[Compressed from {len(group)} memories] "
                + "; ".join(contents)
            )
            if len(summary) > 500:
                summary = summary[:500] + "..."

            summary_item = MemoryItem(
                content=summary,
                memory_type=group[0].memory_type,
                importance=max(m.importance for m in group),
                strength=0.5,  # Reset for compressed summary
                tags=group[0].tags,
                source="forget",
            )

            await self._storage.write(summary_item)

            # Archive originals
            for m in group:
                await self._storage.update(m.id, is_archived=True)

            compressed += 1

        return compressed
