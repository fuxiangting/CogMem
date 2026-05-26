"""Consolidate operation — automatic memory integration."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from cogmem.core.config import CogMemConfig
from cogmem.core.memory import MemoryItem, MemoryType
from cogmem.storage.base import StorageBackend
from cogmem.utils.llm import LLMClient, get_llm_client


MERGE_PROMPT = """Merge these two related memories into a single, comprehensive memory.
Preserve ALL unique information from both. Do not lose any details.

Memory A: {content_a}
Memory B: {content_b}

Merged memory:"""

VERIFY_PROMPT = """Verify that this merged memory preserves all critical information from the originals.

Original A: {content_a}
Original B: {content_b}
Merged: {merged}

Does the merged version lose any critical information? Answer yes or no with explanation.
Respond in JSON: {{"preserves_info": true/false, "missing": "what's missing, if anything"}}"""


class ConsolidateOperation:
    """Automatic memory consolidation: merge, promote, compress."""

    def __init__(
        self,
        storage: StorageBackend,
        config: CogMemConfig,
        llm_client: Any = None,
    ) -> None:
        self._storage = storage
        self._config = config.consolidate
        self._llm = llm_client or get_llm_client(config.llm)

    async def execute(self) -> dict[str, int]:
        """Run full consolidation pipeline."""
        stats = {
            "merged": 0,
            "promoted": 0,
            "compressed": 0,
            "verified": 0,
            "failed": 0,
        }

        # 1. Semantic merge
        merged = await self._semantic_merge()
        stats["merged"] = merged

        # 2. Short-term → long-term promotion
        promoted = await self._promote_frequently_accessed()
        stats["promoted"] = promoted

        # 3. Episode → procedure compression
        compressed = await self._compress_procedures()
        stats["compressed"] = compressed

        return stats

    async def _semantic_merge(self) -> int:
        """Find and merge semantically close entries."""
        all_memories = await self._storage.search_by_metadata({"is_archived": False})
        if len(all_memories) < 2:
            return 0

        merged_count = 0
        processed: set[str] = set()

        for i, mem_a in enumerate(all_memories):
            if mem_a.id in processed:
                continue

            # Find close matches
            candidates = await self._storage.search_vector(
                query_text=mem_a.content, top_k=5
            )

            for mem_b in candidates:
                if mem_b.id == mem_a.id or mem_b.id in processed or mem_b.is_archived:
                    continue
                if mem_b.memory_type != mem_a.memory_type:
                    continue

                # Check similarity threshold
                similarity = self._estimate_similarity(mem_a, mem_b)
                if similarity < self._config.merge_similarity_threshold:
                    continue

                # Merge via LLM
                merged_content = await self._llm_merge(mem_a.content, mem_b.content)
                if merged_content is None:
                    continue

                # Verify
                is_valid = await self._llm_verify(
                    mem_a.content, mem_b.content, merged_content
                )
                if not is_valid:
                    stats_inc = 1  # Count as failed
                    continue

                # Create merged memory
                merged_item = MemoryItem(
                    content=merged_content,
                    memory_type=mem_a.memory_type,
                    importance=max(mem_a.importance, mem_b.importance),
                    strength=max(mem_a.strength, mem_b.strength),
                    tags=list(set(mem_a.tags + mem_b.tags)),
                    source="consolidate",
                    parent_id=mem_a.id,
                )

                await self._storage.write(merged_item)

                # Archive originals
                await self._storage.update(mem_a.id, is_archived=True)
                await self._storage.update(mem_b.id, is_archived=True)

                processed.add(mem_a.id)
                processed.add(mem_b.id)
                merged_count += 1
                break  # Move to next unprocessed memory

        return merged_count

    async def _promote_frequently_accessed(self) -> int:
        """Promote frequently accessed short-term memories to long-term."""
        all_memories = await self._storage.search_by_metadata({"is_archived": False})
        promoted = 0

        for mem in all_memories:
            if (
                mem.access_count >= self._config.promotion_min_access_count
                and mem.strength >= self._config.promotion_min_strength
                and mem.importance >= self._config.promotion_min_importance
                and mem.importance < 0.9  # Not already high-importance
            ):
                new_importance = min(1.0, mem.importance + 0.1)
                await self._storage.update(
                    mem.id,
                    importance=new_importance,
                    strength=1.0,
                )
                promoted += 1

        return promoted

    async def _compress_procedures(self) -> int:
        """Compress low-strength procedure memories into summaries."""
        procedures = [
            m for m in await self._storage.search_by_metadata({"is_archived": False})
            if m.memory_type == MemoryType.PROCEDURE and m.strength < 0.3
        ]

        if len(procedures) < 2:
            return 0

        # Group by tags
        tag_groups: dict[str, list[MemoryItem]] = {}
        for proc in procedures:
            key = ",".join(sorted(proc.tags))
            tag_groups.setdefault(key, []).append(proc)

        compressed = 0
        for key, group in tag_groups.items():
            if len(group) < 2:
                continue

            # Compress group into summary
            contents = [m.content for m in group]
            summary = f"Summary of {len(group)} procedure memories: " + "; ".join(contents[:3])
            if len(contents) > 3:
                summary += f" ... and {len(contents) - 3} more"

            summary_item = MemoryItem(
                content=summary,
                memory_type=MemoryType.PROCEDURE,
                importance=max(m.importance for m in group),
                strength=0.5,
                tags=group[0].tags,
                source="consolidate",
            )

            await self._storage.write(summary_item)

            # Archive originals
            for m in group:
                await self._storage.update(m.id, is_archived=True)

            compressed += 1

        return compressed

    async def _llm_merge(self, content_a: str, content_b: str) -> str | None:
        """Use LLM to merge two memories."""
        prompt = MERGE_PROMPT.format(content_a=content_a, content_b=content_b)
        try:
            merged = await self._llm.generate(prompt, model="fast")
            return merged.strip()
        except Exception:
            return None

    async def _llm_verify(
        self, content_a: str, content_b: str, merged: str
    ) -> bool:
        """Verify merged content preserves original information."""
        prompt = VERIFY_PROMPT.format(
            content_a=content_a, content_b=content_b, merged=merged
        )
        try:
            response = await self._llm.generate(prompt, model="fast")
            result = json.loads(response)
            return result.get("preserves_info", False)
        except (json.JSONDecodeError, Exception):
            return False

    @staticmethod
    def _estimate_similarity(a: MemoryItem, b: MemoryItem) -> float:
        """Quick similarity estimate. Production uses vector similarity."""
        words_a = set(a.content.lower().split())
        words_b = set(b.content.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)
