"""Tests for consolidate operation."""

import pytest
from datetime import datetime
from cogmem.core.memory import MemoryItem, MemoryType


class TestConsolidationLogic:
    """Tests for consolidation merge and promotion logic."""

    def test_similarity_estimation(self):
        """Test keyword-based similarity estimation."""
        from cogmem.operations.consolidate import ConsolidateOperation
        a = MemoryItem(content="User prefers Python for scripting", memory_type=MemoryType.PREFERENCE, tags=["python"])
        b = MemoryItem(content="User prefers Python for data analysis", memory_type=MemoryType.PREFERENCE, tags=["python"])
        c = MemoryItem(content="Project uses Docker for deployment", memory_type=MemoryType.FACT, tags=["docker"])

        sim_ab = ConsolidateOperation._estimate_similarity(a, b)
        sim_ac = ConsolidateOperation._estimate_similarity(a, c)
        assert sim_ab > sim_ac

    def test_promotion_criteria(self):
        """Test that promotion criteria are correctly applied."""
        from cogmem.core.config import ConsolidateConfig
        config = ConsolidateConfig()

        # Should be promoted: high access, strength, importance
        assert config.promotion_min_access_count == 5
        assert config.promotion_min_strength == 0.5
        assert config.promotion_min_importance == 0.5

    def test_merge_threshold(self):
        """Test merge similarity threshold."""
        from cogmem.core.config import ConsolidateConfig
        config = ConsolidateConfig()
        assert config.merge_similarity_threshold == 0.85
