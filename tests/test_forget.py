"""Tests for forget operation."""

import pytest
from datetime import datetime, timedelta
from cogmem.core.config import CogMemConfig, ForgetConfig
from cogmem.core.memory import MemoryItem, MemoryType
from cogmem.operations.forget import compute_decay


class TestDecayComputation:
    """Tests for the decay computation function."""

    def test_pinned_never_decays(self):
        config = ForgetConfig()
        memory = MemoryItem(
            content="pinned item",
            memory_type=MemoryType.FACT,
            is_pinned=True,
            strength=1.0,
        )
        new_strength = compute_decay(memory, 365.0, config)
        assert new_strength == 1.0

    def test_fact_decays_slowly(self):
        config = ForgetConfig()
        memory = MemoryItem(
            content="fact item",
            memory_type=MemoryType.FACT,
            importance=0.7,
            strength=1.0,
        )
        # After 1 day, fact should barely decay
        new_strength = compute_decay(memory, 1.0, config)
        assert new_strength > 0.95

    def test_context_decays_fast(self):
        config = ForgetConfig()
        memory = MemoryItem(
            content="context item",
            memory_type=MemoryType.CONTEXT,
            importance=0.3,
            strength=1.0,
        )
        # After 10 days, context should be significantly decayed
        new_strength = compute_decay(memory, 10.0, config)
        assert new_strength < 0.3

    def test_importance_slows_decay(self):
        config = ForgetConfig()
        low_imp = MemoryItem(
            content="low importance",
            memory_type=MemoryType.FACT,
            importance=0.2,
            strength=1.0,
        )
        high_imp = MemoryItem(
            content="high importance",
            memory_type=MemoryType.FACT,
            importance=0.9,
            strength=1.0,
        )
        low_strength = compute_decay(low_imp, 30.0, config)
        high_strength = compute_decay(high_imp, 30.0, config)
        assert high_strength > low_strength

    def test_spacing_reinforcement_on_recent_access(self):
        config = ForgetConfig()
        memory = MemoryItem(
            content="recently accessed",
            memory_type=MemoryType.FACT,
            importance=0.5,
            strength=0.5,
            access_count=2,
        )
        # Less than 1 day since access → reinforcement applied
        with_recent = compute_decay(memory, 0.5, config)
        without_recent_strength = memory.strength * 2 ** (-0.5 / (30.0 * 0.75))
        assert with_recent >= without_recent_strength

    def test_strength_always_bounded(self):
        config = ForgetConfig()
        for mem_type in MemoryType:
            for importance in [0.1, 0.5, 0.9]:
                for elapsed in [0, 1, 30, 365]:
                    memory = MemoryItem(
                        content="test",
                        memory_type=mem_type,
                        importance=importance,
                        strength=1.0,
                    )
                    new_strength = compute_decay(memory, float(elapsed), config)
                    assert 0.0 <= new_strength <= 1.0
