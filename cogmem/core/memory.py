"""Core data models for CogMem."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class MemoryType(Enum):
    """Memory classification types with different lifecycle policies."""
    FACT = "fact"
    PREFERENCE = "preference"
    PROCEDURE = "procedure"
    CONTEXT = "context"

    @property
    def default_importance(self) -> float:
        return {
            MemoryType.FACT: 0.7,
            MemoryType.PREFERENCE: 0.8,
            MemoryType.PROCEDURE: 0.6,
            MemoryType.CONTEXT: 0.3,
        }[self]

    @property
    def default_half_life_days(self) -> float:
        return {
            MemoryType.FACT: 30.0,
            MemoryType.PREFERENCE: 60.0,
            MemoryType.PROCEDURE: 15.0,
            MemoryType.CONTEXT: 3.0,
        }[self]


@dataclass
class ConflictResolution:
    """Audit trail for how a memory conflict was resolved."""
    timestamp: datetime
    old_memory_id: str
    old_content: str
    new_content: str
    conflict_type: str        # "explicit" | "implicit"
    resolution_strategy: str  # "newer_wins" | "merge" | "user_confirm"
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "old_memory_id": self.old_memory_id,
            "old_content": self.old_content,
            "new_content": self.new_content,
            "conflict_type": self.conflict_type,
            "resolution_strategy": self.resolution_strategy,
            "reasoning": self.reasoning,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConflictResolution:
        return cls(
            timestamp=datetime.fromisoformat(data["timestamp"]),
            old_memory_id=data["old_memory_id"],
            old_content=data["old_content"],
            new_content=data["new_content"],
            conflict_type=data["conflict_type"],
            resolution_strategy=data["resolution_strategy"],
            reasoning=data["reasoning"],
        )


@dataclass
class MemoryItem:
    """A single memory entry with full metadata and lifecycle tracking."""
    content: str
    memory_type: MemoryType
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    importance: float = 0.5
    strength: float = 1.0
    embedding: list[float] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    conflict_ids: list[str] = field(default_factory=list)
    resolution_history: list[ConflictResolution] = field(default_factory=list)
    source: str = "encode"
    is_pinned: bool = False
    tags: list[str] = field(default_factory=list)
    parent_id: str | None = None
    is_archived: bool = False

    def touch(self) -> None:
        """Mark this memory as accessed."""
        self.last_accessed = datetime.now()
        self.access_count += 1
        self.updated_at = datetime.now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type.value,
            "importance": self.importance,
            "strength": self.strength,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "access_count": self.access_count,
            "conflict_ids": self.conflict_ids,
            "resolution_history": [r.to_dict() for r in self.resolution_history],
            "source": self.source,
            "is_pinned": self.is_pinned,
            "tags": self.tags,
            "parent_id": self.parent_id,
            "is_archived": self.is_archived,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryItem:
        resolution_history = [
            ConflictResolution.from_dict(r) for r in data.get("resolution_history", [])
        ]
        return cls(
            id=data["id"],
            content=data["content"],
            memory_type=MemoryType(data["memory_type"]),
            importance=data.get("importance", 0.5),
            strength=data.get("strength", 1.0),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            last_accessed=datetime.fromisoformat(data["last_accessed"]),
            access_count=data.get("access_count", 0),
            conflict_ids=data.get("conflict_ids", []),
            resolution_history=resolution_history,
            source=data.get("source", "encode"),
            is_pinned=data.get("is_pinned", False),
            tags=data.get("tags", []),
            parent_id=data.get("parent_id"),
            is_archived=data.get("is_archived", False),
        )


@dataclass
class EncodeResult:
    """Result of an encode operation."""
    memory_id: str
    status: str              # "created" | "updated" | "merged"
    conflicts: list[dict]    # conflicts detected and resolved
    memory_type: MemoryType
    importance: float


@dataclass
class RecallResult:
    """Result of a recall operation."""
    memory: MemoryItem
    score: float
    confidence: float
    is_stale: bool = False
    search_depth: int = 1    # 1=standard, 2=expanded


@dataclass
class KnowledgeGap:
    """Identified gap in the agent's knowledge."""
    topic: str
    low_confidence_recall_count: int
    urgency: float
    suggested_action: str    # "ask_user" | "observe_more" | "search_external"


@dataclass
class MemoryHealthReport:
    """Comprehensive health report of the memory system."""
    total_memories: int
    active_memories: int
    dimmed_memories: int
    compressed_memories: int
    pinned_memories: int
    unresolved_conflicts: int
    knowledge_gaps: list[KnowledgeGap]
    avg_strength: float
    avg_importance: float
    consolidation_runs: int
    skills_extracted: int
    decay_rate_7d: float
    recommendations: list[str]
