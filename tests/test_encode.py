"""Tests for encode operation."""

import pytest
from datetime import datetime
from cogmem.core.memory import MemoryItem, MemoryType, EncodeResult


class TestMemoryItem:
    """Tests for MemoryItem data model."""

    def test_create_default(self):
        item = MemoryItem(content="test", memory_type=MemoryType.FACT)
        assert item.content == "test"
        assert item.strength == 1.0
        assert item.is_pinned is False
        assert item.is_archived is False
        assert item.source == "encode"

    def test_touch_updates_access(self):
        item = MemoryItem(content="test", memory_type=MemoryType.FACT)
        initial_count = item.access_count
        item.touch()
        assert item.access_count == initial_count + 1
        assert item.last_accessed > item.created_at

    def test_to_dict_roundtrip(self):
        item = MemoryItem(
            content="test content",
            memory_type=MemoryType.PREFERENCE,
            importance=0.8,
            tags=["python", "coding"],
        )
        d = item.to_dict()
        restored = MemoryItem.from_dict(d)
        assert restored.content == item.content
        assert restored.memory_type == item.memory_type
        assert restored.importance == item.importance
        assert restored.tags == item.tags

    def test_memory_type_defaults(self):
        assert MemoryType.FACT.default_importance == 0.7
        assert MemoryType.PREFERENCE.default_importance == 0.8
        assert MemoryType.PROCEDURE.default_importance == 0.6
        assert MemoryType.CONTEXT.default_importance == 0.3

    def test_memory_type_half_lives(self):
        assert MemoryType.FACT.default_half_life_days == 30.0
        assert MemoryType.PREFERENCE.default_half_life_days == 60.0
        assert MemoryType.CONTEXT.default_half_life_days == 3.0


class TestConflictResolution:
    """Tests for ConflictResolution model."""

    def test_create_and_serialize(self):
        cr = ConflictResolution(
            timestamp=datetime.now(),
            old_memory_id="old-123",
            old_content="Uses PostgreSQL",
            new_content="Uses MySQL",
            conflict_type="explicit",
            resolution_strategy="newer_wins",
            reasoning="User confirmed migration",
        )
        d = cr.to_dict()
        restored = ConflictResolution.from_dict(d)
        assert restored.old_memory_id == cr.old_memory_id
        assert restored.conflict_type == cr.conflict_type
