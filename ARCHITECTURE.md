# CogMem Architecture & Design Document

## 1. Design Philosophy

CogMem's design follows one principle: **memory as cognition, not storage**. Every operation on memory should be an act of reasoning — detecting what conflicts, inferring what matters, deciding what to forget, and learning what to repeat.

The architecture is grounded in three observations from cognitive science and recent research:

1. **Memory without forgetting is noise** — Unbounded accumulation degrades retrieval quality ([FadeMem](https://arxiv.org/abs/2601.18642))
2. **Conflicts compound silently** — Contradictory beliefs coexist because no one checks on write ([STALE](https://arxiv.org/abs/2605.06527))
3. **Retrieval should know when it doesn't know** — Low-confidence results should trigger deeper search, not be returned as-is

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Application Layer                    │
│          (LangChain Agent / Custom Agent / CLI)          │
├─────────────────────────────────────────────────────────┤
│                    CogMem Engine                         │
│                                                          │
│   ┌──────────┐ ┌──────────┐ ┌────────────┐ ┌─────────┐ │
│   │  Encode  │ │  Recall  │ │ Consolidate│ │  Forget │ │
│   │          │ │          │ │            │ │         │ │
│   │• classify│ │• multi-  │ │• merge     │ │• decay  │ │
│   │• detect  │ │  cue     │ │• promote   │ │• compress│ │
│   │  conflict│ │  score   │ │• compress  │ │• protect│ │
│   │• resolve │ │• adaptive│ │• verify    │ │  pinned │ │
│   │• score   │ │  depth   │ │• extract   │ │• archive│ │
│   └────┬─────┘ └────┬─────┘ └─────┬──────┘ └────┬────┘ │
│        │             │             │              │      │
│        └─────────┬───┴──────┬──────┴──────────────┘     │
│                  │          │                            │
│           ┌──────▼──────────▼──────┐                    │
│           │       Reflect          │                    │
│           │ • gap detection        │                    │
│           │ • conflict clustering  │                    │
│           │ • skill extraction     │                    │
│           │ • health report        │                    │
│           └───────────┬────────────┘                    │
├───────────────────────┼─────────────────────────────────┤
│              Storage Abstraction Layer                   │
│       (Pluggable backends via StorageBackend)            │
│  ┌────────────────┬──────────────┬────────────────┐     │
│  │  Metadata Store│  Vector Store│   Skill Store  │     │
│  │  (SQLite)      │  (ChromaDB)  │  (Filesystem)  │     │
│  │                │              │                │     │
│  │ • memory items │ • embeddings │ • skill docs   │     │
│  │ • FTS5 index   │ • similarity │ • procedures   │     │
│  │ • conflict log │ • metadata   │ • patterns     │     │
│  └────────────────┴──────────────┴────────────────┘     │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Core Data Model

### 3.1 MemoryItem

Every memory is a structured record, not a blob of text:

```python
@dataclass
class MemoryItem:
    id: str                          # UUID
    content: str                     # The actual memory text
    memory_type: MemoryType          # fact | preference | procedure | context
    importance: float                # [0, 1] — set at encode, updated by access
    strength: float                  # [0, 1] — decays over time, reinforced by access
    embedding: list[float]           # Vector representation
    created_at: datetime             # When first encoded
    updated_at: datetime             # Last modification
    last_accessed: datetime          # Last recall
    access_count: int                # Total recalls
    conflict_ids: list[str]          # IDs of memories this one conflicted with
    resolution_history: list[ConflictResolution]  # How conflicts were resolved
    source: str                      # "encode" | "consolidate" | "reflect"
    is_pinned: bool                  # User-pinned, exempt from forgetting
    tags: list[str]                  # Auto-generated semantic tags
    parent_id: str | None            # If created by consolidation, points to originals
```

### 3.2 MemoryType

Four types with different lifecycle policies:

| Type | Example | Default Importance | Decay Half-life | Auto-Consolidate |
|------|---------|--------------------|-----------------|------------------|
| `fact` | "Project uses PostgreSQL" | 0.7 | 30d | Merge on conflict |
| `preference` | "Prefers concise answers" | 0.8 | 60d | Merge semantically close |
| `procedure` | "Deploy steps: build→test→push" | 0.6 | 15d | Compress to skill |
| `context` | "Currently debugging auth module" | 0.3 | 3d | Archive when stale |

### 3.3 ConflictResolution

Recorded for auditability:

```python
@dataclass
class ConflictResolution:
    timestamp: datetime
    old_memory_id: str
    old_content: str
    new_content: str
    conflict_type: str       # "explicit" | "implicit"
    resolution_strategy: str # "newer_wins" | "merge" | "user_confirm"
    reasoning: str           # LLM's explanation
```

---

## 4. Operation Details

### 4.1 Encode — Contradiction-Aware Writing

**Pipeline (5 steps):**

```
Input: content string
  │
  ▼
Step 1: Classify
  LLM classifies content into memory_type
  Extracts tags (project, tech, domain, ...)
  │
  ▼
Step 2: Candidate Retrieval
  Vector similarity search for top-K semantically related existing memories
  FTS5 keyword search for exact term overlaps
  Union of both result sets
  │
  ▼
Step 3: Conflict Detection
  For each candidate:
    - Explicit conflict: direct logical contradiction
      ("uses X" vs "uses Y" where X≠Y for same attribute)
    - Implicit conflict: contextual inconsistency
      ("Rust project" vs "Go backend" — requires domain knowledge)
  LLM judges: is there a conflict? (binary + confidence + reasoning)
  │
  ▼
Step 4: Resolution
  If conflict found:
    - Same type, different value → newer_wins (archive old with reason)
    - Partially overlapping → merge (LLM generates combined content)
    - Ambiguous → flag for user confirmation
  Log resolution to ConflictResolution audit trail
  │
  ▼
Step 5: Write
  Compute importance score (LLM rates 0-1 based on content significance)
  Generate embedding
  Set initial strength = 1.0
  Write to metadata store + vector store
  Return EncodeResult with status + any conflicts detected
```

**Conflict Detection Prompt (internal):**

```
You are a memory conflict detector. Given a new memory and existing memories,
determine if there are contradictions.

New memory: {new_content}
Existing memory: {existing_content}

Is there a conflict? Answer:
- explicit_conflict: Direct logical contradiction (e.g., "uses X" vs "uses Y")
- implicit_conflict: Contextual inconsistency requiring inference (e.g., "Rust project" vs "Go backend")
- no_conflict: Compatible or unrelated

Respond in JSON: {"conflict_type": "...", "confidence": 0.0-1.0, "reasoning": "..."}
```

### 4.2 Recall — Confidence-Aware Retrieval

**Three-stage adaptive search:**

```
Stage 1: Standard Retrieval
  Query: user input + current context
  Parallel search:
    - Vector similarity (ChromaDB, top-20)
    - FTS5 full-text (SQLite, top-20)
  Union + deduplicate
  Score each result:
    score = semantic_sim × 0.4 + recency × 0.2 + importance × 0.2 + access_freq × 0.2
  Filter: score ≥ threshold (default 0.3)
  Compute confidence = mean(score) × (1 - score_variance)
  │
  ▼
Stage 2: Confidence Check
  If confidence < 0.6:
    Widen search parameters:
      - Reduce similarity threshold by 0.1
      - Expand time window to full history
      - Include all memory types (not just matched type)
    Re-search and merge with Stage 1 results
    Re-score and re-rank
  │
  ▼
Stage 3: Reconsolidation Check
  For each top result:
    If recalled content contradicts current conversation context:
      Flag as stale
      Optionally trigger encode with updated info
      (This is "retrieval-triggered reconsolidation")
  │
  ▼
Return: List[RecallResult] with content, score, confidence, memory_type, is_stale
```

**Scoring detail:**

```python
def compute_recall_score(
    semantic_similarity: float,  # [0, 1]
    recency: float,              # exponential decay from now
    importance: float,           # stored in MemoryItem
    access_frequency: float,     # normalized access_count
    weights: tuple = (0.4, 0.2, 0.2, 0.2)
) -> float:
    """Composite recall score with configurable weights."""
    return (
        weights[0] * semantic_similarity +
        weights[1] * recency +
        weights[2] * importance +
        weights[3] * min(access_frequency / 10, 1.0)  # cap at 10 accesses
    )
```

**Recency decay function:**

```python
def recency_score(last_accessed: datetime, half_life_days: float = 7.0) -> float:
    """Exponential recency decay. 1.0 at access, 0.5 at half_life."""
    elapsed_days = (datetime.now() - last_accessed).total_seconds() / 86400
    return 2 ** (-elapsed_days / half_life_days)
```

### 4.3 Consolidate — Automatic Memory Integration

**Runs periodically or on-demand. Four sub-operations:**

#### 4.3.1 Semantic Merge

Find semantically close entries (similarity > 0.85) of same type:
- LLM generates merged content preserving all unique information
- Verify: merged content doesn't lose critical info from either source
- Replace both originals with single merged entry
- Originals archived with `parent_id` pointing to merged

Example:
```
A: "User prefers Python for data analysis"
B: "User likes Python more than R for scripting"
→ Merged: "User prefers Python over R for both data analysis and scripting"
```

#### 4.3.2 Short-term → Long-term Promotion

Memories meeting promotion criteria:
- `access_count ≥ 5` AND `strength > 0.5` AND `importance > 0.5`
- Promotion: increase importance by 0.1, reset strength to 1.0
- This prevents frequently useful memories from decaying away

#### 4.3.3 Episode → Procedure Compression

When a task trajectory (sequence of tool calls + outcomes) is available:
- Extract the successful path: what was tried → what worked → what was skipped
- Compress into a procedural pattern document
- Store in Skill Store as reusable procedure

#### 4.3.4 Verification

After any merge or compression:
- LLM verifies: "Does the consolidated content preserve all critical information from the originals?"
- If no → revert, log failure, skip this consolidation round
- If yes → commit, archive originals

### 4.4 Forget — Strategic Decay

**Decay function (per memory item, evaluated on each `forget()` call):**

```python
def compute_decay(
    memory: MemoryItem,
    elapsed_days: float,
    config: ForgetConfig
) -> float:
    """
    Adaptive exponential decay.
    Rate depends on importance, type, and access pattern.
    """
    # Base half-life from type
    type_half_lives = {
        MemoryType.FACT: 30.0,
        MemoryType.PREFERENCE: 60.0,
        MemoryType.PROCEDURE: 15.0,
        MemoryType.CONTEXT: 3.0,
    }
    base_half_life = type_half_lives[memory.memory_type]

    # Adjust by importance: high-importance decays slower
    adjusted_half_life = base_half_life * (0.5 + memory.importance)

    # Compute new strength
    decay_factor = 2 ** (-elapsed_days / adjusted_half_life)
    new_strength = memory.strength * decay_factor

    # Spacing effect: recent access reinforces
    if memory.access_count > 0:
        days_since_access = elapsed_days
        reinforcement = 0.2 * (1.0 / (1 + memory.access_count))  # diminishing returns
        if days_since_access < 1.0:  # accessed within last day
            new_strength = min(1.0, new_strength + reinforcement)

    return max(0.0, min(1.0, new_strength))
```

**Lifecycle thresholds:**

| Strength | Action |
|----------|--------|
| > 0.5 | Active — available for recall |
| 0.2 – 0.5 | Dimmed — returned in recall but flagged as "low confidence" |
| 0.1 – 0.2 | Compression candidate — summarize with related entries |
| < 0.1 | Archive — move to cold storage, not in active recall pool |

**Compression (not deletion):**

When strength drops below 0.2:
- Group with other low-strength memories of same type and topic
- LLM generates a summary replacing the group
- Summary has higher initial strength (0.5) and importance
- Originals archived with reference to summary

**Pinned memories:**

- User can `mem.pin(memory_id)` to exempt from decay
- Pinned memories always have strength = 1.0
- Max 20 pinned items (enforced, prevents pin-everything abuse)

### 4.5 Reflect — Memory-Driven Self-Improvement

**Runs periodically. Four analysis tasks:**

#### 4.5.1 Gap Detection

Analyze recall patterns:
- Find queries that consistently return low-confidence results
- These indicate knowledge gaps — the agent doesn't know enough about this topic
- Output: `List[KnowledgeGap]` with topic, frequency, urgency

```python
@dataclass
class KnowledgeGap:
    topic: str
    low_confidence_recall_count: int  # how many times recall failed here
    urgency: float                     # based on frequency and recency
    suggested_action: str              # "ask user" | "observe more" | "search external"
```

#### 4.5.2 Contradiction Clustering

Find unresolved or partially-resolved conflicts:
- Cluster memories with non-empty `conflict_ids`
- If a cluster has > 2 conflicting entries, flag as "needs resolution"
- Suggest: "These memories about [topic] have multiple versions. Please confirm."

#### 4.5.3 Skill Extraction

From task trajectories stored in the session log:
- Identify successful multi-step task completions
- Extract: goal → steps → tools used → pitfalls → verification
- Generate Skill document in Markdown
- Store in Skill Store

Skill format:
```markdown
# Skill: Deploy to Production
## Trigger
User asks to deploy the project
## Steps
1. Run test suite: `pytest tests/`
2. Build: `docker build -t myapp .`
3. Push: `docker push registry/myapp:latest`
4. Deploy: `kubectl rollout restart deployment/myapp`
## Pitfalls
- Always run tests first — skipping caused rollback on 2026-03-15
- Check disk space before build
## Verification
`kubectl get pods` should show new image version
```

#### 4.5.4 Health Report

```python
@dataclass
class MemoryHealthReport:
    total_memories: int
    active_memories: int          # strength > 0.5
    dimmed_memories: int          # 0.2-0.5
    compressed_memories: int      # < 0.2, summarized
    pinned_memories: int
    unresolved_conflicts: int
    knowledge_gaps: list[KnowledgeGap]
    avg_strength: float
    avg_importance: float
    consolidation_runs: int
    skills_extracted: int
    decay_rate_7d: float          # average strength loss over 7 days
    recommendations: list[str]    # actionable suggestions
```

---

## 5. Storage Layer

### 5.1 Pluggable Backend Architecture

```python
class StorageBackend(ABC):
    @abstractmethod
    async def write(self, item: MemoryItem) -> str: ...

    @abstractmethod
    async def read(self, memory_id: str) -> MemoryItem | None: ...

    @abstractmethod
    async def update(self, memory_id: str, **fields) -> bool: ...

    @abstractmethod
    async def delete(self, memory_id: str) -> bool: ...

    @abstractmethod
    async def search_vector(self, query_embedding: list[float], top_k: int) -> list[MemoryItem]: ...

    @abstractmethod
    async def search_fts(self, query: str, top_k: int) -> list[MemoryItem]: ...

    @abstractmethod
    async def search_by_metadata(self, filters: dict) -> list[MemoryItem]: ...
```

### 5.2 Default Backend: SQLite + ChromaDB

**SQLite (metadata + FTS5):**

```sql
CREATE TABLE memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    importance REAL DEFAULT 0.5,
    strength REAL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed TEXT NOT NULL,
    access_count INTEGER DEFAULT 0,
    is_pinned INTEGER DEFAULT 0,
    tags TEXT,           -- JSON array
    source TEXT DEFAULT 'encode',
    parent_id TEXT,
    is_archived INTEGER DEFAULT 0
);

CREATE VIRTUAL TABLE memories_fts USING fts5(
    id, content, tags,
    content='memories',
    content_rowid='rowid'
);

CREATE TABLE conflict_log (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    old_memory_id TEXT NOT NULL,
    old_content TEXT NOT NULL,
    new_content TEXT NOT NULL,
    conflict_type TEXT NOT NULL,
    resolution_strategy TEXT NOT NULL,
    reasoning TEXT
);
```

**ChromaDB (vector store):**

- Collection: `cogmem_memories`
- Each document = `MemoryItem.content`
- Metadata: `memory_type`, `importance`, `strength`, `is_pinned`, `tags`
- Default embedding: `text-embedding-3-small` (OpenAI) or `BGE-large-zh` (local)

### 5.3 Skill Store (Filesystem)

```
~/.cogmem/skills/
├── deploy-to-production.md
├── debug-auth-errors.md
└── write-test-cases.md
```

Skills are loaded on-demand — not injected into every prompt. Progressive disclosure: the skill index is always available, full skill content loaded only when matched.

---

## 6. Configuration

```yaml
# ~/.cogmem/config.yaml
storage:
  backend: "sqlite_chromadb"      # or "postgres_pgvector", "memory"
  sqlite_path: "~/.cogmem/state.db"
  chroma_path: "~/.cogmem/chroma"
  embedding_model: "text-embedding-3-small"  # or "BGE-large-zh"

encode:
  conflict_detection: true
  conflict_similarity_threshold: 0.7  # search radius for conflict candidates
  auto_resolve: true                  # auto-resolve or flag for user
  classify_model: "gpt-4o-mini"      # lightweight model for classification

recall:
  default_top_k: 5
  confidence_threshold: 0.6
  adaptive_depth: true               # widen search on low confidence
  reconsolidation_on_recall: true    # update stale memories on recall
  scoring_weights: [0.4, 0.2, 0.2, 0.2]  # semantic, recency, importance, access

forget:
  enabled: true
  check_interval_hours: 24
  compression_threshold: 0.2
  archive_threshold: 0.1
  max_pinned: 20
  type_half_lives:          # days
    fact: 30
    preference: 60
    procedure: 15
    context: 3

consolidate:
  enabled: true
  interval_hours: 12
  merge_similarity_threshold: 0.85
  promotion_criteria:
    min_access_count: 5
    min_strength: 0.5
    min_importance: 0.5

reflect:
  enabled: true
  interval_hours: 48
  skill_extraction: true
  gap_detection: true
  health_report: true

llm:
  provider: "openai"        # or "anthropic", "local"
  model: "gpt-4o-mini"     # for memory operations
  fast_model: "gpt-4o-mini"  # for classification/scoring
  reasoning_model: "gpt-4o"  # for conflict detection/resolution
```

---

## 7. Thread Safety & Concurrency

- All storage operations are async with `asyncio.Lock` per memory ID
- Encode acquires write lock on affected memory IDs
- Recall is read-only, no lock needed
- Consolidate and Forget run in background with batched writes
- Reflect is read-heavy, writes only to Skill Store

---

## 8. Performance Considerations

| Operation | Typical Latency | Bottleneck |
|-----------|----------------|------------|
| Encode (no conflict) | ~200ms | embedding generation |
| Encode (with conflict) | ~1-2s | LLM conflict detection |
| Recall (standard) | ~50ms | vector search |
| Recall (adaptive depth) | ~200ms | second-pass search |
| Consolidate (batch) | ~5-10s | LLM merge verification |
| Forget (batch) | ~100ms | strength computation (no LLM) |
| Reflect | ~10-30s | multiple LLM calls |

Optimizations:
- Embedding batch generation for consolidate/forget batches
- LLM calls use fast model (gpt-4o-mini) for scoring, reasoning model only for conflict resolution
- ChromaDB collection cached in memory between calls
- SQLite WAL mode for concurrent read/write

---

## 9. Extensibility

### Custom Storage Backend

```python
from cogmem.storage import StorageBackend

class MyPostgresBackend(StorageBackend):
    async def write(self, item: MemoryItem) -> str:
        # Your implementation
        ...
```

### Custom Scoring

```python
from cogmem import CogMem

mem = CogMem()
mem.recall_scorer = my_custom_scorer  # Replace default scoring
```

### Event Hooks

```python
mem.on("encode.conflict_detected", lambda event: print(f"Conflict: {event}"))
mem.on("forget.compressed", lambda event: log_compression(event))
mem.on("reflect.skill_extracted", lambda event: notify_user(event))
```

---

## 10. Design Decisions & Trade-offs

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| LLM for conflict detection | Implicit conflicts require reasoning, not string matching | Cost: ~0.5-2s per encode with conflict |
| Compression over deletion | Preserves information for potential future use | More storage than hard delete |
| Frozen snapshot at session start | Preserves LLM prefix cache (cost saving) | Changes within session not visible until next session |
| Adaptive depth in recall | Better recall quality at cost of latency | Second-pass search adds ~150ms |
| Separate fast/reasoning models | 90% of operations need only classification, not deep reasoning | Two models to configure |
| SQLite as default | Zero-config, local, FTS5 built-in | Not suitable for distributed deployment |
