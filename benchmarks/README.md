# CogMem Benchmarks

## Evaluation Framework

CogMem is evaluated on three established benchmarks for agent memory systems:

### 1. STALE — Implicit Conflict Detection

[STALE](https://arxiv.org/abs/2605.06527) evaluates whether agents can detect when their memories are no longer valid, focusing on **implicit conflicts** where later observations invalidate earlier memories without explicit negation.

**CogMem's advantage:** The Encode operation's conflict detection pipeline specifically targets both explicit and implicit conflicts, addressing the core failure mode identified by STALE.

### 2. MemoryAgentBench — Comprehensive Memory Evaluation

[MemoryAgentBench](https://arxiv.org/abs/2507.05257) evaluates four dimensions of agent memory:

| Dimension | What it tests | CogMem's approach |
|-----------|---------------|-------------------|
| **Abstractive Retrieval** | Can the agent recall and summarize? | Recall with confidence-aware adaptive depth |
| **Conflict Resolution** | Can contradictory memories be resolved? | Encode-time contradiction detection + resolution |
| **Infinite Context** | Can the agent handle growing history? | Forget + Consolidate prevent unbounded growth |
| **Multi-Session** | Can memory persist across sessions? | Persistent storage with SQLite + ChromaDB |

### 3. LoCoMo — Long-Term Conversational Memory

[LoCoMo](https://arxiv.org/abs/2402.10790) evaluates long-term conversational memory across multiple sessions and extended time periods.

**CogMem's advantage:** Strategic forgetting ensures that even after hundreds of sessions, retrieval quality remains high because stale memories are compressed and noise is removed.

## Running Benchmarks

```bash
pip install cogmem[bench]

# Run all benchmarks
python -m benchmarks.run_all

# Run specific benchmark
python -m benchmarks.run_stale
python -m benchmarks.run_memory_agent_bench
```

## Expected Results

Based on the architectural design and the failure modes each benchmark targets:

| Benchmark | Metric | Expected Improvement | Reason |
|-----------|--------|---------------------|--------|
| STALE | Implicit conflict F1 | +15-25% | Dedicated conflict detection pipeline |
| MemoryAgentBench CR | Conflict Resolution | +20-30% | Encode-time auto-resolution |
| MemoryAgentBench IC | Infinite Context | +10-15% | Forgetting prevents context degradation |
| LoCoMo | Multi-session recall | +10-20% | Persistent + consolidated memory |

*Note: These are design-time estimates. Actual results will be populated after running benchmarks.*
