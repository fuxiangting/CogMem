"""Tests for recall operation and scoring."""

import pytest
from datetime import datetime, timedelta
from cogmem.core.memory import MemoryItem, MemoryType
from cogmem.utils.scoring import (
    compute_recall_score,
    recency_score,
    compute_importance,
    strength_decay,
    spacing_reinforcement,
)


class TestRecallScoring:
    """Tests for recall scoring functions."""

    def test_perfect_match(self):
        score = compute_recall_score(
            semantic_similarity=1.0,
            recency=1.0,
            importance=1.0,
            access_frequency=10,
        )
        assert score == pytest.approx(1.0, abs=0.01)

    def test_zero_similarity(self):
        score = compute_recall_score(
            semantic_similarity=0.0,
            recency=1.0,
            importance=1.0,
            access_frequency=10,
        )
        # With 0.4 weight on similarity, score should be 0.6
        assert score == pytest.approx(0.6, abs=0.01)

    def test_recency_decay(self):
        now = datetime.now()
        one_hour_ago = now - timedelta(hours=1)
        one_week_ago = now - timedelta(days=7)
        one_month_ago = now - timedelta(days=30)

        score_now = recency_score(one_hour_ago)
        score_week = recency_score(one_week_ago)
        score_month = recency_score(one_month_ago)

        assert score_now > score_week > score_month

    def test_recency_half_life(self):
        now = datetime.now()
        half_life_ago = now - timedelta(days=7.0)
        score = recency_score(half_life_ago, half_life_days=7.0)
        assert score == pytest.approx(0.5, abs=0.05)

    def test_custom_weights(self):
        score_semantic = compute_recall_score(
            semantic_similarity=1.0,
            recency=0.0,
            importance=0.0,
            access_frequency=0,
            weights=(1.0, 0.0, 0.0, 0.0),
        )
        assert score_semantic == pytest.approx(1.0, abs=0.01)


class TestImportanceEstimation:
    """Tests for heuristic importance scoring."""

    def test_type_defaults(self):
        assert compute_importance("test", "fact") == pytest.approx(0.7, abs=0.05)
        assert compute_importance("test", "preference") == pytest.approx(0.8, abs=0.05)
        assert compute_importance("test", "context") == pytest.approx(0.3, abs=0.05)

    def test_specificity_boost(self):
        normal = compute_importance("Project uses Python", "fact")
        specific = compute_importance("Project MUST use Python always", "fact")
        assert specific >= normal


class TestStrengthDecay:
    """Tests for memory strength decay."""

    def test_no_decay_at_zero(self):
        strength = strength_decay(1.0, 0.0, 30.0, 0.7)
        assert strength == pytest.approx(1.0, abs=0.01)

    def test_decay_over_time(self):
        strength_1d = strength_decay(1.0, 1.0, 30.0, 0.7)
        strength_30d = strength_decay(1.0, 30.0, 30.0, 0.7)
        strength_60d = strength_decay(1.0, 60.0, 30.0, 0.7)
        assert strength_1d > strength_30d > strength_60d

    def test_importance_slows_decay(self):
        low_imp = strength_decay(1.0, 30.0, 30.0, 0.3)
        high_imp = strength_decay(1.0, 30.0, 30.0, 0.9)
        assert high_imp > low_imp

    def test_strength_bounded(self):
        strength = strength_decay(0.5, 1000.0, 3.0, 0.1)
        assert 0.0 <= strength <= 1.0


class TestSpacingReinforcement:
    """Tests for spacing effect reinforcement."""

    def test_diminishing_returns(self):
        r1 = spacing_reinforcement(1)
        r5 = spacing_reinforcement(5)
        r10 = spacing_reinforcement(10)
        assert r1 > r5 > r10

    def test_zero_access(self):
        assert spacing_reinforcement(0) == 0.0

    def test_always_positive(self):
        for count in range(1, 100):
            assert spacing_reinforcement(count) > 0
