"""Scoring utilities for CogMem operations."""

from __future__ import annotations

from datetime import datetime
import math


def compute_recall_score(
    semantic_similarity: float,
    recency: float,
    importance: float,
    access_frequency: float,
    weights: tuple[float, ...] = (0.4, 0.2, 0.2, 0.2),
) -> float:
    """Compute composite recall score for a memory item.

    Args:
        semantic_similarity: Vector similarity score [0, 1].
        recency: Time-based recency score [0, 1].
        importance: Stored importance score [0, 1].
        access_frequency: Normalized access count [0, 1].
        weights: Scoring weights (semantic, recency, importance, access).

    Returns:
        Weighted composite score [0, 1].
    """
    normalized_access = min(access_frequency / 10.0, 1.0)  # Cap at 10 accesses
    scores = [semantic_similarity, recency, importance, normalized_access]

    total = sum(w * s for w, s in zip(weights, scores))
    return max(0.0, min(1.0, total))


def recency_score(
    last_accessed: datetime,
    half_life_days: float = 7.0,
) -> float:
    """Compute recency score with exponential decay.

    Score is 1.0 at access time, 0.5 at half_life_days.

    Args:
        last_accessed: When the memory was last accessed.
        half_life_days: Days for score to halve.

    Returns:
        Recency score [0, 1].
    """
    elapsed_days = (datetime.now() - last_accessed).total_seconds() / 86400.0
    if elapsed_days < 0:
        elapsed_days = 0
    return 2.0 ** (-elapsed_days / half_life_days)


def compute_importance(
    content: str,
    memory_type: str = "context",
) -> float:
    """Heuristic importance estimation without LLM.

    Used as a fast fallback when LLM classification is unavailable.
    Considers content length, specificity indicators, and type defaults.

    Args:
        content: Memory content text.
        memory_type: Type of memory.

    Returns:
        Estimated importance [0, 1].
    """
    base = {
        "fact": 0.7,
        "preference": 0.8,
        "procedure": 0.6,
        "context": 0.3,
    }.get(memory_type, 0.5)

    # Boost for longer, more specific content
    length_bonus = min(0.15, len(content) / 1000.0 * 0.15)

    # Boost for specificity indicators
    specificity_keywords = [
        "always", "never", "must", "critical", "important",
        "required", "mandatory", "essential",
    ]
    specificity_bonus = 0.05 if any(kw in content.lower() for kw in specificity_keywords) else 0.0

    return min(1.0, base + length_bonus + specificity_bonus)


def strength_decay(
    current_strength: float,
    elapsed_days: float,
    half_life_days: float,
    importance: float,
) -> float:
    """Compute strength after exponential decay adjusted by importance.

    High-importance memories decay slower.

    Args:
        current_strength: Current strength [0, 1].
        elapsed_days: Days since last update.
        half_life_days: Base half-life for the memory type.
        importance: Importance score [0, 1].

    Returns:
        New strength [0, 1].
    """
    adjusted_half_life = half_life_days * (0.5 + importance)
    decay_factor = 2.0 ** (-elapsed_days / adjusted_half_life)
    new_strength = current_strength * decay_factor
    return max(0.0, min(1.0, new_strength))


def spacing_reinforcement(
    access_count: int,
    max_reinforcement: float = 0.2,
) -> float:
    """Compute reinforcement from access (spacing effect with diminishing returns).

    First access gives the most reinforcement, subsequent accesses give less.
    This models the spacing effect from cognitive science.

    Args:
        access_count: Number of times the memory has been accessed.
        max_reinforcement: Maximum reinforcement from a single access.

    Returns:
        Reinforcement amount [0, max_reinforcement].
    """
    if access_count <= 0:
        return 0.0
    return max_reinforcement / (1.0 + access_count)
