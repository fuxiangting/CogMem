# CogMem：LLM Agent 认知记忆操作框架

<p align="center">
  <strong>从存储到认知 —— 让 Agent 记忆学会思考</strong>
</p>

---

**CogMem** 将 Agent 记忆从被动的读写存储转变为主动认知系统。每一次记忆操作——编码、整合、召回、遗忘与反思——都由 LLM 推理驱动，构建一个随时间自我增强而非矛盾累积的知识库。

## 为什么需要 CogMem？

当前 Agent 记忆系统有一个根本缺陷：**只累积，不治理。**

| 问题 | 示例 | CogMem 的解决方案 |
|------|------|-------------------|
| **矛盾无声共存** | "使用PostgreSQL"和"使用MySQL"永远同时存在 | Encode 写入时自动检测冲突 |
| **上下文膨胀** | 成千上万条记忆，大部分无关 | Forget 衰减噪声，压缩为摘要 |
| **浅层检索** | 向量相似度返回语义相近但事实错误的结果 | Recall 使用置信度感知的多线索搜索 |
| **无法自我改进** | Agent 重复犯同样的错误 | Reflect 识别知识空白并提取 Skill |
| **手动维护** | 人工裁剪和整合 | Consolidate 自动后台运行 |

## 五个认知操作

### 1. Encode — 矛盾感知写入

不是 `memory.add()`，而是 `memory.encode()`：
- 自动分类记忆类型（事实 / 偏好 / 流程 / 上下文）
- 检测**显式**冲突（"使用PostgreSQL" vs "使用MySQL"）和**隐式**冲突（"Rust项目" vs "Go后端服务"）
- 自动解决矛盾——更新/更可靠的信息优先，保留完整审计记录

### 2. Recall — 置信度感知检索

不是 `memory.search(query)`，而是 `memory.recall(query, context)`：
- 复合评分：语义相似度 × 时效性 × 重要性 × 访问频率
- 低置信度 → 自动扩大搜索范围（更宽时间窗口、更宽松阈值、跨类型搜索）
- 检索触发的重整合：如果召回的记忆与当前上下文矛盾，原地更新

### 3. Consolidate — 自动记忆整合

后台定期运行：
- 语义合并："喜欢Python" + "偏好Python胜过Java" → 单条富化记忆
- 短期 → 长期晋升：被频繁访问的记忆自动提升为长期记忆
- 经验 → 流程压缩：从任务轨迹中提取可复用模式

### 4. Forget — 战略性遗忘

生物学启发的遗忘机制（参考 [FadeMem](https://arxiv.org/abs/2601.18642)）：
- 每条记忆有 `strength` ∈ [0, 1]，自适应指数衰减
- 衰减速率由重要性和类型决定（核心偏好：~30天半衰期；临时上下文：~3天）
- 访问即强化（间隔效应，边际递减）
- 低于阈值 → 压缩为摘要，而非删除
- 白名单机制：用户置顶的记忆永不衰减

### 5. Reflect — 记忆驱动的自我改进

定期或触发式运行：
- 识别知识空白（频繁低分召回 → 说明该领域记忆不足）
- 聚类矛盾记忆，主动提议解决方案
- 从成功任务轨迹提取流程模式 → 自动生成 Skill
- 输出记忆健康报告

## 快速开始

```python
from cogmem import CogMem

# 使用默认存储初始化（SQLite + ChromaDB）
mem = CogMem()

# Encode — 矛盾感知写入
mem.encode("用户偏好 Python 做脚本任务")
# → 分类: preference | 无冲突 | 重要性: 0.7

mem.encode("用户偏好 Java 做脚本任务")
# → 分类: preference | 检测到冲突！
# → 自动解决: 新信息优先，旧记忆归档并记录冲突解决历史

# Recall — 置信度感知检索
results = mem.recall("用户偏好什么编程语言？")
# → [MemoryItem(content="用户偏好 Java 做脚本任务",
#               score=0.89, confidence=0.92, source="preference")]

# Consolidate — 后台整合
mem.consolidate()
# → 合并相关条目，晋升频繁访问的记忆，压缩过时条目

# Reflect — 自我改进
report = mem.reflect()
# → MemoryHealthReport(gaps=["缺少用户部署偏好信息"],
#                      contradictions=0, avg_strength=0.73)
```

## 系统架构

```
┌─────────────────────────────────────────────┐
│              应用层（Agent / CLI）             │
├─────────────────────────────────────────────┤
│              CogMem 引擎                     │
│  ┌─────────┬──────────┬──────────┬────────┐ │
│  │ Encode  │  Recall  │Consolidate│Forget │ │
│  └────┬────┴────┬─────┴─────┬────┴───┬────┘ │
│       │         │           │        │       │
│  ┌────▼─────────▼───────────▼────────▼────┐ │
│  │              Reflect                    │ │
│  └────────────────┬───────────────────────┘ │
├───────────────────┼─────────────────────────┤
│           存储抽象层                         │
│  ┌────────────┬──────────┬──────────────┐   │
│  │  SQLite    │ ChromaDB │   文件系统    │   │
│  │ (元数据+FTS5)│ (向量检索) │  (Skill存储)  │   │
│  └────────────┴──────────┴──────────────┘   │
└─────────────────────────────────────────────┘
```

详细设计见 [ARCHITECTURE.md](./ARCHITECTURE.md)。

## 与现有方案对比

| 特性 | Hermes | CrewAI | Mem0 | **CogMem** |
|------|--------|--------|------|------------|
| 矛盾检测 | ❌ | ❌ | ❌ | ✅ 显式+隐式 |
| 遗忘机制 | 手动replace | ❌ | ❌ | ✅ 自适应衰减+压缩 |
| 置信度感知检索 | ❌ | 加权打分 | 仅向量 | ✅ 自适应深度搜索 |
| 记忆整合 | 手动 | ❌ | ❌ | ✅ 自动合并+晋升+压缩 |
| 流程提取 | 手动写Skill | ❌ | ❌ | ✅ 从轨迹自动提取 |
| 嵌入方式 | 绑定框架 | 绑定CrewAI | 外部API | ✅ 可插拔，适配任意框架 |

## 安装

```bash
pip install cogmem
```

或从源码安装：

```bash
git clone https://github.com/fuxiangting/CogMem.git
cd CogMem
pip install -e .
```

## 集成示例

### 与 LangChain / LangGraph 集成

```python
from cogmem import CogMem
from langchain_core.tools import tool

mem = CogMem()

@tool
def memory_encode(content: str) -> str:
    """存储信息，自动检测矛盾。"""
    result = mem.encode(content)
    return f"已编码: {result.status}, 冲突: {result.conflicts}"

@tool
def memory_recall(query: str) -> str:
    """检索相关记忆，返回置信度评分。"""
    results = mem.recall(query)
    return "\n".join(f"- {r.memory.content} (置信度: {r.confidence:.2f})" for r in results)
```

### 与自定义 Agent 集成

```python
from cogmem import CogMem

mem = CogMem(storage_path="./my_agent_memory")

# Agent 启动时 — 恢复上下文
profile = mem.recall("用户画像和偏好", top_k=5)
context = "\n".join(r.memory.content for r in profile)

# 对话过程中 — 编码新信息
mem.encode("用户正在用 Rust + Axum 开发 Web 服务")

# 定期 — 维护记忆健康
mem.consolidate()
mem.reflect()
```

## 记忆类型与生命周期

| 类型 | 示例 | 默认重要性 | 衰减半衰期 | 自动整合策略 |
|------|------|-----------|-----------|-------------|
| `fact` | "项目使用PostgreSQL" | 0.7 | 30天 | 检测到冲突时合并 |
| `preference` | "偏好简洁回答" | 0.8 | 60天 | 语义相近时合并 |
| `procedure` | "部署流程：构建→测试→推送" | 0.6 | 15天 | 压缩为Skill |
| `context` | "正在调试认证模块" | 0.3 | 3天 | 过期后归档 |

## 遗忘衰减机制

每条记忆的 `strength` 随时间指数衰减：

```
adjusted_half_life = base_half_life × (0.5 + importance)
strength(t) = strength₀ × 2^(-elapsed_days / adjusted_half_life)
```

| Strength 范围 | 状态 | 处理方式 |
|--------------|------|---------|
| > 0.5 | 活跃 | 正常参与召回 |
| 0.2 – 0.5 | 衰减 | 可召回但标记"低置信度" |
| 0.1 – 0.2 | 压缩候选 | 与同类记忆合并为摘要 |
| < 0.1 | 归档 | 移入冷存储，不参与日常召回 |

## 评测

CogMem 在以下基准上评测：
- **STALE** — Agent 记忆隐式冲突检测
- **MemoryAgentBench** — 综合记忆能力评估
- **LoCoMo** — 长期对话记忆

详见 [benchmarks/README.md](./benchmarks/README.md)。

## 引用

```bibtex
@software{cogmem2026,
  title={CogMem: Cognitive Memory Operations Framework for LLM Agents},
  author={Xiangting Fu},
  year={2026},
  url={https://github.com/fuxiangting/CogMem}
}
```

## 许可证

MIT License — 详见 [LICENSE](./LICENSE)。

## 致谢

灵感来源：
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) — 三层记忆架构
- [FadeMem](https://arxiv.org/abs/2601.18642) — 生物学启发的遗忘机制
- [STALE Benchmark](https://arxiv.org/abs/2605.06527) — 隐式冲突检测
- [Human-Inspired Memory Architecture](https://arxiv.org/abs/2605.08538) — 认知记忆机制
- [CrewAI](https://github.com/crewAIInc/crewAI) — 认知记忆操作概念
