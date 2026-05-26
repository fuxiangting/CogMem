"""Encode operation — contradiction-aware memory writing."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from cogmem.core.config import CogMemConfig, EncodeConfig
from cogmem.core.memory import (
    ConflictResolution,
    EncodeResult,
    MemoryItem,
    MemoryType,
)
from cogmem.storage.base import StorageBackend
from cogmem.utils.llm import LLMClient, get_llm_client
from cogmem.utils.scoring import compute_importance


CLASSIFY_PROMPT = """Classify this memory content into exactly one type:
- fact: Objective statement about the world, project, or environment
- preference: User's likes, dislikes, or choices
- procedure: Steps, workflow, or how-to knowledge
- context: Current situation, task, or temporary state

Also extract 1-5 short tags describing the topic.

Content: {content}

Respond in JSON: {{"type": "fact|preference|procedure|context", "tags": ["tag1", "tag2"], "importance_hint": 0.0-1.0}}"""

CONFLICT_DETECT_PROMPT = """You are a memory conflict detector. Given a new memory and an existing memory, determine if they contradict each other.

New memory: {new_content}
Existing memory: {existing_content}

A conflict exists when:
- Explicit: Direct logical contradiction (e.g., "uses PostgreSQL" vs "uses MySQL" for the same project)
- Implicit: Contextual inconsistency requiring inference (e.g., "Rust project" vs "Go backend service" suggests different tech stacks for what could be the same project)
- No conflict: Compatible, unrelated, or supplementary information

Respond in JSON: {{"conflict_type": "explicit|implicit|none", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}"""

RESOLVE_PROMPT = """Two memories conflict. Resolve the conflict.

Old memory: {old_content} (stored at {old_time})
New memory: {new_content}

Resolution strategies:
- newer_wins: New information supersedes old (most common)
- merge: Both contain partial truth, combine them
- ambiguous: Cannot determine, flag for user

Respond in JSON: {{"strategy": "newer_wins|merge|ambiguous", "resolved_content": "the final memory content", "reasoning": "why this resolution"}}"""


class EncodeOperation:
    """Contradiction-aware memory encoding."""

    def __init__(
        self,
        storage: StorageBackend,
        config: CogMemConfig,
        llm_client: Any = None,
    ) -> None:
        self._storage = storage
        self._config = config.encode
        self._llm = llm_client or get_llm_client(config.llm)

    async def execute(self, content: str, **kwargs) -> EncodeResult:
        """Execute the full encode pipeline: classify → detect → resolve → write."""
        # Step 1: Classify
        memory_type, tags, importance_hint = await self._classify(content)
        if "memory_type" in kwargs:
            memory_type = kwargs["memory_type"]
        if "tags" in kwargs:
            tags = kwargs["tags"]

        # Step 2: Detect conflicts
        conflicts: list[dict] = []
        if self._config.conflict_detection:
            conflicts = await self._detect_conflicts(content, tags)

        # Step 3: Resolve conflicts
        resolved_content = content
        for conflict in conflicts:
            if self._config.auto_resolve and conflict["conflict_type"] != "none":
                resolution = await self._resolve_conflict(
                    old_content=conflict["existing_content"],
                    new_content=content,
                    old_time=conflict.get("existing_time", ""),
                )
                conflict["resolution"] = resolution
                if resolution["strategy"] == "merge":
                    resolved_content = resolution["resolved_content"]
                elif resolution["strategy"] == "newer_wins":
                    # Archive the old memory
                    await self._archive_conflicting(conflict["existing_id"], resolution)

        # Step 4: Write
        importance = kwargs.get("importance", importance_hint)
        item = MemoryItem(
            content=resolved_content,
            memory_type=memory_type,
            importance=importance,
            strength=1.0,
            tags=tags,
            source="encode",
            conflict_ids=[c.get("existing_id", "") for c in conflicts if c.get("conflict_type") != "none"],
        )

        await self._storage.write(item)

        return EncodeResult(
            memory_id=item.id,
            status="updated" if conflicts else "created",
            conflicts=conflicts,
            memory_type=memory_type,
            importance=importance,
        )

    async def _classify(self, content: str) -> tuple[MemoryType, list[str], float]:
        """Use LLM to classify memory content."""
        prompt = CLASSIFY_PROMPT.format(content=content)
        response = await self._llm.generate(prompt, model=self._config.classify_model)

        try:
            result = json.loads(response)
            mem_type = MemoryType(result.get("type", "context"))
            tags = result.get("tags", [])
            importance_hint = float(result.get("importance_hint", 0.5))
        except (json.JSONDecodeError, ValueError):
            mem_type = MemoryType.CONTEXT
            tags = []
            importance_hint = 0.5

        return mem_type, tags, importance_hint

    async def _detect_conflicts(
        self, content: str, tags: list[str]
    ) -> list[dict]:
        """Search for potentially conflicting existing memories."""
        # Retrieve candidates via vector + FTS search
        candidates = await self._storage.search_vector(
            query_text=content,
            top_k=5,
        )
        fts_results = await self._storage.search_fts(
            query=" ".join(tags) if tags else content,
            top_k=5,
        )

        # Deduplicate
        seen_ids: set[str] = set()
        all_candidates: list[MemoryItem] = []
        for item in candidates + fts_results:
            if item.id not in seen_ids and not item.is_archived:
                seen_ids.add(item.id)
                all_candidates.append(item)

        # Check each candidate for conflict
        conflicts: list[dict] = []
        for candidate in all_candidates:
            prompt = CONFLICT_DETECT_PROMPT.format(
                new_content=content,
                existing_content=candidate.content,
            )
            response = await self._llm.generate(
                prompt, model=self._config.classify_model
            )

            try:
                result = json.loads(response)
                if result.get("conflict_type") != "none" and result.get("confidence", 0) >= 0.5:
                    conflicts.append({
                        "existing_id": candidate.id,
                        "existing_content": candidate.content,
                        "existing_time": candidate.created_at.isoformat(),
                        "conflict_type": result["conflict_type"],
                        "confidence": result["confidence"],
                        "reasoning": result.get("reasoning", ""),
                    })
            except (json.JSONDecodeError, ValueError):
                continue

        return conflicts

    async def _resolve_conflict(
        self, old_content: str, new_content: str, old_time: str
    ) -> dict:
        """Use LLM to resolve a detected conflict."""
        prompt = RESOLVE_PROMPT.format(
            old_content=old_content,
            new_content=new_content,
            old_time=old_time,
        )
        response = await self._llm.generate(prompt, model=self._config.classify_model)

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            return {
                "strategy": "newer_wins",
                "resolved_content": new_content,
                "reasoning": "Default: newer information takes precedence",
            }

    async def _archive_conflicting(
        self, memory_id: str, resolution: dict
    ) -> None:
        """Archive a conflicting old memory with resolution record."""
        item = await self._storage.read(memory_id)
        if item is None:
            return

        conflict_record = ConflictResolution(
            timestamp=datetime.now(),
            old_memory_id=memory_id,
            old_content=item.content,
            new_content=resolution.get("resolved_content", ""),
            conflict_type="resolved",
            resolution_strategy=resolution.get("strategy", "newer_wins"),
            reasoning=resolution.get("reasoning", ""),
        )
        item.is_archived = True
        item.resolution_history.append(conflict_record)
        await self._storage.update(
            memory_id,
            is_archived=True,
            resolution_history=[r.to_dict() for r in item.resolution_history],
        )
