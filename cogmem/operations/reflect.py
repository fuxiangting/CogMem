"""Reflect operation — memory-driven self-improvement."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from cogmem.core.config import CogMemConfig
from cogmem.core.memory import (
    KnowledgeGap,
    MemoryHealthReport,
    MemoryItem,
    MemoryType,
)
from cogmem.storage.base import StorageBackend
from cogmem.utils.llm import LLMClient, get_llm_client


SKILL_EXTRACT_PROMPT = """Extract a reusable skill from this successful task trajectory.

Task goal: {goal}
Steps taken: {steps}
Tools used: {tools}
Outcome: {outcome}
Pitfalls encountered: {pitfalls}

Generate a skill document with:
1. Trigger: When should this skill be activated
2. Steps: Numbered procedure
3. Pitfalls: What to avoid
4. Verification: How to confirm success

Format as Markdown."""

GAP_ANALYSIS_PROMPT = """Analyze these low-confidence recall patterns and identify knowledge gaps.

Recent low-confidence recalls:
{low_confidence_recalls}

Identify topics where the agent lacks sufficient knowledge.
For each gap, suggest how to fill it: ask_user, observe_more, or search_external.

Respond in JSON array: [{{"topic": "...", "urgency": 0.0-1.0, "suggested_action": "ask_user|observe_more|search_external"}}]"""


class ReflectOperation:
    """Memory-driven self-improvement: gap detection, skill extraction, health reports."""

    def __init__(
        self,
        storage: StorageBackend,
        config: CogMemConfig,
        llm_client: Any = None,
    ) -> None:
        self._storage = storage
        self._config = config.reflect
        self._llm = llm_client or get_llm_client(config.llm)

    async def execute(self) -> MemoryHealthReport:
        """Run full reflection pipeline and generate health report."""
        all_memories = await self._storage.search_by_metadata({"is_archived": False})

        # Compute basic stats
        active = [m for m in all_memories if m.strength > 0.5]
        dimmed = [m for m in all_memories if 0.2 <= m.strength <= 0.5]
        compressed = [m for m in all_memories if m.strength < 0.2]
        pinned = [m for m in all_memories if m.is_pinned]

        # Count unresolved conflicts
        unresolved_conflicts = sum(
            1 for m in all_memories if m.conflict_ids and not m.resolution_history
        )

        # Gap detection
        knowledge_gaps: list[KnowledgeGap] = []
        if self._config.gap_detection:
            knowledge_gaps = await self._detect_gaps()

        # Skill extraction
        skills_extracted = 0
        if self._config.skill_extraction:
            skills_extracted = await self._extract_skills()

        # Generate recommendations
        recommendations = self._generate_recommendations(
            active_count=len(active),
            dimmed_count=len(dimmed),
            conflict_count=unresolved_conflicts,
            gaps=knowledge_gaps,
        )

        # Compute aggregate metrics
        avg_strength = (
            sum(m.strength for m in all_memories) / len(all_memories)
            if all_memories else 0.0
        )
        avg_importance = (
            sum(m.importance for m in all_memories) / len(all_memories)
            if all_memories else 0.0
        )

        return MemoryHealthReport(
            total_memories=len(all_memories) + len(compressed),
            active_memories=len(active),
            dimmed_memories=len(dimmed),
            compressed_memories=len(compressed),
            pinned_memories=len(pinned),
            unresolved_conflicts=unresolved_conflicts,
            knowledge_gaps=knowledge_gaps,
            avg_strength=avg_strength,
            avg_importance=avg_importance,
            consolidation_runs=0,  # Tracked by engine
            skills_extracted=skills_extracted,
            decay_rate_7d=self._estimate_decay_rate(all_memories),
            recommendations=recommendations,
        )

    async def _detect_gaps(self) -> list[KnowledgeGap]:
        """Identify knowledge gaps from low-confidence recall patterns."""
        # Find memories with low strength that have been accessed
        # (indicating recall attempts that returned low-quality results)
        low_strength_accessed = [
            m for m in await self._storage.search_by_metadata({"is_archived": False})
            if m.strength < 0.3 and m.access_count > 0
        ]

        if not low_strength_accessed:
            return []

        # Group by tags to find topic areas
        topic_groups: dict[str, list[MemoryItem]] = {}
        for mem in low_strength_accessed:
            key = ",".join(sorted(mem.tags)) if mem.tags else "untagged"
            topic_groups.setdefault(key, []).append(mem)

        gaps: list[KnowledgeGap] = []
        for topic, memories in topic_groups.items():
            total_low_conf = sum(m.access_count for m in memories)
            urgency = min(1.0, total_low_conf / 20.0)

            # Determine suggested action
            if urgency > 0.7:
                action = "ask_user"
            elif urgency > 0.4:
                action = "observe_more"
            else:
                action = "search_external"

            gaps.append(
                KnowledgeGap(
                    topic=topic,
                    low_confidence_recall_count=total_low_conf,
                    urgency=urgency,
                    suggested_action=action,
                )
            )

        # Sort by urgency
        gaps.sort(key=lambda g: g.urgency, reverse=True)
        return gaps[:10]  # Top 10 gaps

    async def _extract_skills(self) -> int:
        """Extract procedural patterns from successful task trajectories.

        In a full implementation, this would analyze session logs for
        successful multi-step task completions. This simplified version
        looks for procedure-type memories with high access counts.
        """
        procedures = [
            m for m in await self._storage.search_by_metadata({"is_archived": False})
            if m.memory_type == MemoryType.PROCEDURE
            and m.access_count >= 3
            and m.strength >= 0.5
        ]

        if not procedures:
            return 0

        skills_extracted = 0
        for proc in procedures:
            # Generate skill document
            skill_content = f"""# Skill: {proc.tags[0] if proc.tags else 'Unnamed Procedure'}

## Trigger
{proc.content}

## Steps
(Extracted from repeated successful execution)

## Pitfalls
(To be populated from execution history)

## Verification
(Based on observed success pattern)
"""
            skill_path = (
                f"~/.cogmem/skills/{proc.tags[0].replace(' ', '-') if proc.tags else proc.id}.md"
            )

            # In production, write to filesystem
            # For now, update the memory source
            await self._storage.update(
                proc.id,
                source="reflect_skill",
            )
            skills_extracted += 1

        return skills_extracted

    @staticmethod
    def _estimate_decay_rate(memories: list[MemoryItem]) -> float:
        """Estimate average strength loss over 7 days."""
        if not memories:
            return 0.0
        now = datetime.now()
        rates = []
        for m in memories:
            if m.is_pinned:
                continue
            age_days = (now - m.created_at).total_seconds() / 86400
            if age_days < 1:
                continue
            expected_7d = m.strength * (2 ** (-7 / 30))  # Rough estimate
            rates.append(1.0 - expected_7d)
        return sum(rates) / len(rates) if rates else 0.0

    @staticmethod
    def _generate_recommendations(
        active_count: int,
        dimmed_count: int,
        conflict_count: int,
        gaps: list[KnowledgeGap],
    ) -> list[str]:
        """Generate actionable recommendations based on memory health."""
        recs: list[str] = []

        if conflict_count > 5:
            recs.append(
                f"{conflict_count} unresolved conflicts detected. "
                "Run consolidation or manually review contradictions."
            )

        if dimmed_count > active_count:
            recs.append(
                "More dimmed than active memories. Consider running forget "
                "to compress stale entries and free up retrieval capacity."
            )

        high_urgency_gaps = [g for g in gaps if g.urgency > 0.7]
        if high_urgency_gaps:
            topics = ", ".join(g.topic for g in high_urgency_gaps[:3])
            recs.append(
                f"Critical knowledge gaps in: {topics}. "
                "Ask user for clarification on these topics."
            )

        if not recs:
            recs.append("Memory system is healthy. No immediate action needed.")

        return recs
