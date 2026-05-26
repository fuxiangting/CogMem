"""Basic usage example for CogMem."""

from cogmem import CogMem, MemoryType

# Initialize CogMem with default configuration
# Uses SQLite + ChromaDB for storage, OpenAI for LLM operations
mem = CogMem()

# ── Encode: Contradiction-aware writing ────────────────────

# Simple encode — auto-classifies as preference
result = mem.encode("User prefers Python for scripting tasks")
print(f"Encoded: {result.status}, type: {result.memory_type.value}")

# Encode a fact
result = mem.encode("Project uses PostgreSQL for database")
print(f"Encoded: {result.status}, type: {result.memory_type.value}")

# Encode a conflicting fact — triggers contradiction detection
result = mem.encode("Project uses MySQL for database")
print(f"Encoded: {result.status}, conflicts: {result.conflicts}")
# Output: conflicts detected with "PostgreSQL" memory, auto-resolved

# Encode with explicit type override
result = mem.encode(
    "Deploy steps: run tests, build docker, push to registry",
    memory_type=MemoryType.PROCEDURE,
)
print(f"Encoded: {result.status}, type: {result.memory_type.value}")

# ── Recall: Confidence-aware retrieval ─────────────────────

# Simple recall
results = mem.recall("What database does the project use?")
for r in results:
    print(f"  [{r.score:.2f}] {r.memory.content} (confidence: {r.confidence:.2f})")

# Recall with context for reconsolidation check
results = mem.recall(
    "What tech stack?",
    context="We just migrated from Python to Go",
)
for r in results:
    stale_mark = " [STALE]" if r.is_stale else ""
    print(f"  [{r.score:.2f}] {r.memory.content}{stale_mark}")

# ── Pin: Protect important memories ────────────────────────

# Pin a critical memory so it never decays
mem.pin(result.memory.id)

# ── Consolidate: Background integration ────────────────────

stats = mem.consolidate()
print(f"Consolidation: merged={stats['merged']}, promoted={stats['promoted']}")

# ── Forget: Strategic decay ───────────────────────────────

stats = mem.forget()
print(f"Forgetting: decayed={stats['decayed']}, compressed={stats['compressed']}, archived={stats['archived']}")

# ── Reflect: Self-improvement ─────────────────────────────

report = mem.reflect()
print(f"Memory health: {report.active_memories} active, {report.unresolved_conflicts} conflicts")
print(f"Recommendations: {report.recommendations}")
