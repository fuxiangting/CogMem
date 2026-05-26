"""Configuration for CogMem."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StorageConfig:
    backend: str = "sqlite_chromadb"
    sqlite_path: str = "~/.cogmem/state.db"
    chroma_path: str = "~/.cogmem/chroma"
    skill_path: str = "~/.cogmem/skills"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536


@dataclass
class EncodeConfig:
    conflict_detection: bool = True
    conflict_similarity_threshold: float = 0.7
    auto_resolve: bool = True
    classify_model: str = "gpt-4o-mini"


@dataclass
class RecallConfig:
    default_top_k: int = 5
    confidence_threshold: float = 0.6
    adaptive_depth: bool = True
    reconsolidation_on_recall: bool = True
    scoring_weights: tuple[float, ...] = (0.4, 0.2, 0.2, 0.2)


@dataclass
class ForgetConfig:
    enabled: bool = True
    check_interval_hours: int = 24
    compression_threshold: float = 0.2
    archive_threshold: float = 0.1
    max_pinned: int = 20
    type_half_lives: dict[str, float] = field(default_factory=lambda: {
        "fact": 30.0,
        "preference": 60.0,
        "procedure": 15.0,
        "context": 3.0,
    })


@dataclass
class ConsolidateConfig:
    enabled: bool = True
    interval_hours: int = 12
    merge_similarity_threshold: float = 0.85
    promotion_min_access_count: int = 5
    promotion_min_strength: float = 0.5
    promotion_min_importance: float = 0.5


@dataclass
class ReflectConfig:
    enabled: bool = True
    interval_hours: int = 48
    skill_extraction: bool = True
    gap_detection: bool = True
    health_report: bool = True


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    fast_model: str = "gpt-4o-mini"
    reasoning_model: str = "gpt-4o"
    api_key: str | None = None
    base_url: str | None = None


@dataclass
class CogMemConfig:
    storage: StorageConfig = field(default_factory=StorageConfig)
    encode: EncodeConfig = field(default_factory=EncodeConfig)
    recall: RecallConfig = field(default_factory=RecallConfig)
    forget: ForgetConfig = field(default_factory=ForgetConfig)
    consolidate: ConsolidateConfig = field(default_factory=ConsolidateConfig)
    reflect: ReflectConfig = field(default_factory=ReflectConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CogMemConfig:
        config = cls()
        if "storage" in data:
            config.storage = StorageConfig(**data["storage"])
        if "encode" in data:
            config.encode = EncodeConfig(**data["encode"])
        if "recall" in data:
            config.recall = RecallConfig(**data["recall"])
        if "forget" in data:
            config.forget = ForgetConfig(**data["forget"])
        if "consolidate" in data:
            config.consolidate = ConsolidateConfig(**data["consolidate"])
        if "reflect" in data:
            config.reflect = ReflectConfig(**data["reflect"])
        if "llm" in data:
            config.llm = LLMConfig(**data["llm"])
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> CogMemConfig:
        """Load config from YAML file."""
        import yaml  # type: ignore
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {})
