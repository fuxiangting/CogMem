"""Skill extraction and management for CogMem."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Skill:
    """A reusable procedure extracted from successful task trajectories."""
    name: str
    trigger: str
    steps: list[str]
    pitfalls: list[str]
    verification: str
    created_at: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    source_trajectory_id: str | None = None

    def to_markdown(self) -> str:
        """Convert skill to Markdown format for storage."""
        steps_md = "\n".join(f"{i+1}. {s}" for i, s in enumerate(self.steps))
        pitfalls_md = "\n".join(f"- {p}" for p in self.pitfalls)
        return f"""# Skill: {self.name}
## Trigger
{self.trigger}
## Steps
{steps_md}
## Pitfalls
{pitfalls_md}
## Verification
{self.verification}
"""


class SkillStore:
    """Filesystem-based skill storage with on-demand loading."""

    def __init__(self, skill_path: str = "~/.cogmem/skills") -> None:
        self._path = Path(skill_path).expanduser()
        self._path.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, str] = {}  # name -> filename
        self._build_index()

    def _build_index(self) -> None:
        """Build skill index from filesystem."""
        for f in self._path.glob("*.md"):
            self._index[f.stem] = str(f)

    def save(self, skill: Skill) -> str:
        """Save a skill to the filesystem."""
        filename = skill.name.lower().replace(" ", "-") + ".md"
        filepath = self._path / filename
        filepath.write_text(skill.to_markdown(), encoding="utf-8")
        self._index[skill.name] = str(filepath)
        return str(filepath)

    def load(self, name: str) -> Skill | None:
        """Load a skill by name (on-demand, progressive disclosure)."""
        if name not in self._index:
            return None

        filepath = Path(self._index[name])
        if not filepath.exists():
            return None

        content = filepath.read_text(encoding="utf-8")
        return self._parse_markdown(content, name)

    def list_skills(self) -> list[str]:
        """List all available skill names."""
        return list(self._index.keys())

    @staticmethod
    def _parse_markdown(content: str, name: str) -> Skill:
        """Parse a Markdown skill file back into a Skill object.

        Simplified parser — production version would use proper MD parsing.
        """
        sections: dict[str, str] = {}
        current_section = ""
        current_lines: list[str] = []

        for line in content.split("\n"):
            if line.startswith("## "):
                if current_section:
                    sections[current_section] = "\n".join(current_lines).strip()
                current_section = line[3:].strip().lower()
                current_lines = []
            else:
                current_lines.append(line)

        if current_section:
            sections[current_section] = "\n".join(current_lines).strip()

        steps = [
            l.lstrip("0123456789. ").strip()
            for l in sections.get("steps", "").split("\n")
            if l.strip()
        ]
        pitfalls = [
            l.lstrip("- ").strip()
            for l in sections.get("pitfalls", "").split("\n")
            if l.strip()
        ]

        return Skill(
            name=name,
            trigger=sections.get("trigger", ""),
            steps=steps,
            pitfalls=pitfalls,
            verification=sections.get("verification", ""),
        )
