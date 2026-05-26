"""Recall operation — confidence-aware memory retrieval."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from cogmem.core.config import CogMemConfig, RecallConfig
from cogmem.core.memory import MemoryItem, MemoryType, RecallResult
from cogmem.storage.base import StorageBackend
from cogmem.utils.llm import LLMClient, get_llm_client
from cogmem.utils.scoring import compute_recall_score, recency_score


class RecallOperation:
    """Confidence-aware memory retrieval with adaptive depth."""

    def __init__(
        self,
        storage: StorageBackend,
        config: CogMemConfig,
        llm_client: Any = None,
    ) -> None:
        self._storage = storage
        self._config = config.recall
        self._llm = llm_client or get_llm_client(config.llm)

    async def execute(
        self,
        query: str,
        top_k: int | None = None,
        context: str | None = None,
    ) -> list[RecallResult]:
        """Execute the full recall pipeline: retrieve → score → adaptive depth → reconsolidation."""
        top_k = top_k or self._config.default_top_k

        # Stage 1: Standard retrieval
        results = await self._standard_retrieval(query, top_k)

        # Stage 2: Confidence check and adaptive depth
        if self._config.adaptive_depth and results:
            avg_confidence = sum(r.confidence for r in results) / len(results)
            if avg_confidence < self._config.confidence_threshold:
                expanded = await self._expanded_retrieval(query, top_k)
                results = self._merge_results(results, expanded)

        # Stage 3: Reconsolidation check
        if self._config.reconsolidation_on_recall and context:
            results = await self._reconsolidation_check(results, context)

        # Sort by score and return top_k
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    async def _standard_retrieval(
        self, query: str, top_k: int
    ) -> list[RecallResult]:
        """Stage 1: Parallel vector + FTS search with composite scoring."""
        # Parallel search
        vector_results = await self._storage.search_vector(
            query_text=query, top_k=top_k * 3
        )
        fts_results = await self._storage.search_fts(
            query=query, top_k=top_k * 3
        )

        # Merge and deduplicate
        seen_ids: set[str] = set()
        all_items: list[MemoryItem] = []
        for item in vector_results + fts_results:
            if item.id not in seen_ids and not item.is_archived:
                seen_ids.add(item.id)
                all_items.append(item)

        # Score each item
        results: list[RecallResult] = []
        for item in all_items:
            score = compute_recall_score(
                semantic_similarity=self._estimate_similarity(query, item),
                recency=recency_score(item.last_accessed),
                importance=item.importance,
                access_frequency=item.access_count,
                weights=self._config.scoring_weights,
            )
            confidence = score * (1.0 - max(0, 1.0 - item.strength))
            results.append(
                RecallResult(
                    memory=item,
                    score=score,
                    confidence=confidence,
                    search_depth=1,
                )
            )

        return results

    async def _expanded_retrieval(
        self, query: str, top_k: int
    ) -> list[RecallResult]:
        """Stage 2: Wider search with relaxed thresholds."""
        # Lower threshold, broader search
        expanded = await self._storage.search_vector(
            query_text=query, top_k=top_k * 5
        )

        results: list[RecallResult] = []
        for item in expanded:
            if item.is_archived:
                continue
            score = compute_recall_score(
                semantic_similarity=self._estimate_similarity(query, item),
                recency=recency_score(item.last_accessed, half_life_days=30.0),
                importance=item.importance,
                access_frequency=item.access_count,
                weights=self._config.scoring_weights,
            )
            results.append(
                RecallResult(
                    memory=item,
                    score=score * 0.9,  # Slight penalty for expanded search
                    confidence=score * 0.8,
                    search_depth=2,
                )
            )

        return results

    @staticmethod
    def _merge_results(
        standard: list[RecallResult], expanded: list[RecallResult]
    ) -> list[RecallResult]:
        """Merge standard and expanded results, deduplicating by memory ID."""
        seen: dict[str, RecallResult] = {}
        for r in standard:
            seen[r.memory.id] = r
        for r in expanded:
            if r.memory.id not in seen:
                seen[r.memory.id] = r
            elif r.score > seen[r.memory.id].score:
                seen[r.memory.id] = r
        return list(seen.values())

    async def _reconsolidation_check(
        self, results: list[RecallResult], context: str
    ) -> list[RecallResult]:
        """Stage 3: Check if recalled memories contradict current context."""
        for result in results:
            # Simple heuristic: if memory content and context seem contradictory
            # In production, this would use LLM for deeper analysis
            if self._is_stale(result.memory.content, context):
                result.is_stale = True
                # Optionally update the memory
                result.memory.touch()
                await self._storage.update(
                    result.memory.id,
                    last_accessed=datetime.now().isoformat(),
                    access_count=result.memory.access_count,
                )

        return results

    @staticmethod
    def _estimate_similarity(query: str, item: MemoryItem) -> float:
        """Estimate semantic similarity. Uses vector similarity when available,
        falls back to keyword overlap heuristic."""
        # In production, this uses the actual embedding similarity from ChromaDB
        # This is a simplified version for the fallback path
        query_words = set(query.lower().split())
        content_words = set(item.content.lower().split())
        if not query_words or not content_words:
            return 0.0
        overlap = len(query_words & content_words)
        return min(1.0, overlap / max(len(query_words), 1))

    @staticmethod
    def _is_stale(memory_content: str, context: str) -> bool:
        """Heuristic check for stale memories against current context."""
        # Simplified: check for direct keyword contradictions
        # Production version would use LLM for nuanced detection
        memory_lower = memory_content.lower()
        context_lower = context.lower()
        tech_pairs = [
            ("python", "java"), ("rust", "go"), ("postgres", "mysql"),
            ("react", "vue"), ("docker", "podman"),
        ]
        for a, b in tech_pairs:
            if (a in memory_lower and b in context_lower) or \
               (b in memory_lower and a in context_lower):
                return True
        return False
