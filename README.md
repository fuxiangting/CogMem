# CogMem: Cognitive Memory Operations Framework for LLM Agents

<p align="center">
  <strong>From Storage to Cognition — Making Agent Memory Think</strong>
</p>

<p align="center">
  📖 <a href="./README_CN.md">中文文档</a>
</p>

---

**CogMem** transforms agent memory from passive read/write storage into an active cognitive system. Every memory operation — encoding, consolidation, recall, forgetting, and reflection — is powered by LLM-driven reasoning, producing a self-maintaining knowledge base that compounds over time rather than accumulating contradictions.

## Why CogMem?

Current agent memory systems have a fundamental flaw: **they only accumulate, never curate.**

| Problem | Example | CogMem's Solution |
|---------|---------|-------------------|
| **Silent contradictions** | "Uses PostgreSQL" and "Uses MySQL" coexist forever | Encode detects conflicts on write |
| **Context bloat** | Thousands of memories, most irrelevant | Forget decays noise, compresses to summaries |
| **Shallow retrieval** | Vector similarity returns semantically close but factually wrong | Recall uses confidence-aware multi-cue search |
| **No self-improvement** | Agent repeats the same mistakes | Reflect identifies gaps and extracts skills |
| **Manual maintenance** | Human must prune and consolidate | Consolidate runs automatically in background |

## Five Cognitive Operations

### 1. Encode — Contradiction-Aware Writing
Not `memory.add()`, but `memory.encode()`:
- Auto-classifies memory type (fact / preference / procedure / context)
- Detects both **explicit** conflicts ("uses PostgreSQL" vs "uses MySQL") and **implicit** conflicts ("project is in Rust" vs "Go backend service")
- Resolves contradictions automatically — newer/reliable info wins, with audit trail

### 2. Recall — Confidence-Aware Retrieval
Not `memory.search(query)`, but `memory.recall(query, context)`:
- Composite scoring: semantic similarity × recency × importance × access frequency
- Low confidence → auto-widens search (broader time window, looser threshold, cross-type)
- Retrieval-triggered reconsolidation: if recalled memory contradicts current context, updates in-place

### 3. Consolidate — Automatic Memory Integration
Background operation that runs periodically:
- Semantic merge: "likes Python" + "prefers Python over Java" → single enriched entry
- Short-term → long-term promotion for frequently accessed memories
- Episode → procedure compression: extracts reusable patterns from task trajectories

### 4. Forget — Strategic Decay, Not Deletion
Biologically-inspired forgetting (inspired by [FadeMem](https://arxiv.org/abs/2601.18642)):
- Each memory has a `strength` ∈ [0, 1] with adaptive exponential decay
- Decay rate depends on importance and type (core preferences: ~30d half-life; temp context: ~3d)
- Access reinforces strength (spacing effect, diminishing returns)
- Below threshold → compressed to summary, not deleted
- Never-forget whitelist for user-pinned entries

### 5. Reflect — Memory-Driven Self-Improvement
Periodic or triggered self-analysis:
- Identifies knowledge gaps (frequent low-score recalls → needs more info)
- Clusters contradictions and proposes resolutions
- Extracts procedural patterns from successful trajectories → auto-generates Skills
- Produces memory health reports

## Quick Start

```python
from cogmem import CogMem

# Initialize with default storage (SQLite + ChromaDB)
mem = CogMem()

# Encode — contradiction-aware write
mem.encode("User prefers Python for scripting tasks")
# → classified: preference | no conflicts | importance: 0.7

mem.encode("User prefers Java for scripting tasks")
# → classified: preference | CONFLICT DETECTED with existing entry
# → auto-resolve: newer entry wins, old entry archived with conflict record

# Recall — confidence-aware retrieval
results = mem.recall("What language does the user prefer?")
# → [MemoryItem(content="User prefers Java for scripting tasks",
#               score=0.89, confidence=0.92, source="preference")]

# Consolidate — background integration
mem.consolidate()
# → merges related entries, promotes frequently accessed, compresses stale

# Reflect — self-improvement
report = mem.reflect()
# → MemoryHealthReport(gaps=["No info on user's deployment preferences"],
#                      contradictions=0, avg_strength=0.73)
```

## Architecture

```
┌─────────────────────────────────────────────┐
│                  Agent / App                 │
├─────────────────────────────────────────────┤
│              CogMem Engine                   │
│  ┌─────────┬──────────┬──────────┬────────┐ │
│  │ Encode  │  Recall  │Consolidate│Forget │ │
│  └────┬────┴────┬─────┴─────┬────┴───┬────┘ │
│       │         │           │        │       │
│  ┌────▼─────────▼───────────▼────────▼────┐ │
│  │              Reflect                    │ │
│  └────────────────┬───────────────────────┘ │
├───────────────────┼─────────────────────────┤
│           Storage Layer                     │
│  ┌────────────┬──────────┬──────────────┐   │
│  │  SQLite    │ ChromaDB │  File System │   │
│  │ (meta+FTS5)│ (vector) │   (skills)   │   │
│  └────────────┴──────────┴──────────────┘   │
└─────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](./ARCHITECTURE.md) for full design details.

## Comparison with Existing Solutions

| Feature | Hermes | CrewAI | Mem0 | **CogMem** |
|---------|--------|--------|------|------------|
| Contradiction detection | ❌ | ❌ | ❌ | ✅ explicit + implicit |
| Forgetting mechanism | Manual replace | ❌ | ❌ | ✅ adaptive decay + compression |
| Confidence-aware retrieval | ❌ | Weighted scoring | Vector only | ✅ adaptive depth search |
| Memory consolidation | Manual | ❌ | ❌ | ✅ auto merge + promote + compress |
| Procedure extraction | Manual skill writing | ❌ | ❌ | ✅ auto from trajectories |
| Embedding method | Tied to framework | Tied to CrewAI | External API | ✅ pluggable, any framework |

## Installation

```bash
pip install cogmem
```

Or from source:

```bash
git clone https://github.com/fuxiangting/CogMem.git
cd CogMem
pip install -e .
```

## Integration Examples

### With LangChain / LangGraph

```python
from cogmem import CogMem
from langchain_core.tools import tool

mem = CogMem()

@tool
def memory_encode(content: str) -> str:
    """Store information with contradiction detection."""
    result = mem.encode(content)
    return f"Encoded: {result.status}, conflicts: {result.conflicts}"

@tool
def memory_recall(query: str) -> str:
    """Retrieve relevant memories with confidence scoring."""
    results = mem.recall(query)
    return "\n".join(f"- {r.content} (confidence: {r.confidence:.2f})" for r in results)
```

### With Custom Agent

```python
from cogmem import CogMem

mem = CogMem(storage_path="./my_agent_memory")

# On agent startup — restore context
profile = mem.recall("user profile and preferences", top_k=5)
context = "\n".join(r.content for r in profile)

# During conversation — encode new info
mem.encode("User is working on a Rust web service using Axum")

# Periodically — maintain memory health
mem.consolidate()
mem.reflect()
```

## Benchmarks

CogMem is evaluated on:
- **STALE** — Implicit conflict detection in agent memory
- **MemoryAgentBench** — Comprehensive memory capability evaluation
- **LoCoMo** — Long-term conversational memory

See [benchmarks/README.md](./benchmarks/README.md) for results.

## Citation

If you use CogMem in your research, please cite:

```bibtex
@software{cogmem2026,
  title={CogMem: Cognitive Memory Operations Framework for LLM Agents},
  author={Xiangting Fu},
  year={2026},
  url={https://github.com/fuxiangting/CogMem}
}
```

## License

MIT License — see [LICENSE](./LICENSE) for details.

## Acknowledgments

Inspired by:
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) — Three-layer memory architecture
- [FadeMem](https://arxiv.org/abs/2601.18642) — Biologically-inspired forgetting
- [STALE Benchmark](https://arxiv.org/abs/2605.06527) — Implicit conflict detection
- [Human-Inspired Memory Architecture](https://arxiv.org/abs/2605.08538) — Cognitive memory mechanisms
- [CrewAI](https://github.com/crewAIInc/crewAI) — Cognitive memory operations concept
