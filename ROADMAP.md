# FundPilot 架构蓝图、演进路线与工程禁令（Single Source of Truth）

> 本文档用于统一 **FundPilot** 的整体框架、演进路线（v2.0 M1–M4 已完成，v3.0 M5 工业级自主 Agent 重构规划）及硬性禁止事宜。
> 后续任何功能开发、重构、算法实验或新会话协作，均须先阅读并严格遵循本文档。

---

## 1. 项目定位与目标基线

- **核心定位**：面向个人多资产投研场景的 **本地私有化 AI 监控与三层 Agent 系统**，技术定位为 **「后端 / AI 系统开发为主 + 算法、Hybrid RAG 与 CUDA 加速真实进阶」**，用于高质量工程实践与简历展示。
- **硬件与运行基线**：
  - 本机 GPU：**NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**（所有本地模型推理与 CUDA 算子必须考虑 8 GB 显存预算，并支持无 GPU 环境自动降级 CPU）。
  - 运行时：**Python 3.13 (`>=3.10`)** + **`uv`** + 本地 **Ollama**（默认 `qwen2.5:14b` / 可通过 `OLLAMA_MODEL` 切换 `7b` 以腾出显存）。
  - 代码分支：`refactor/clean-architecture`（已具备 v2.0 架构重构与 M1 底座）。

---

## 2. 整体系统架构与分层规范

```mermaid
flowchart TB
    subgraph Client["前端与入口层 (Zero-Build UI & CLI)"]
        UI["frontend/ (index.html + styles.css + app.js)<br/>TradingView K线 · SSE轨迹 · 指标徽章"]
        CLI["src/fundpilot/cli.py & 根兼容脚本"]
    end

    subgraph API["服务接口层 (FastAPI)"]
        REST["REST API (/api/ask, /api/history, /api/metrics, /api/runs)"]
        SSE["SSE 流式端点 (/api/ask/stream)"]
        WS["WebSocket 推送 (/ws)"]
    end

    subgraph Agent["AI 编排与算法层"]
        Router["ml/router.py<br/>PyTorch 意图路由 + 正则/OOD 降级"]
        Orch["agent/orchestrator.py<br/>Planner → 并行 DAG Executor → 双层 Critic"]
        RAG["[M2] rag/<br/>BM25 + CUDA Dense Embedding + RRF + Reranker"]
        Quant["[M3] quant/<br/>CUDA 蒙特卡洛 VaR / 相关性矩阵 / 有效前沿"]
    end

    subgraph Core["基础能力与存储层"]
        Data["data/ (yfinance 符号解析 + 并发拉取 + 静态档案)"]
        Rules["rules/ (触发规则 + 技术评分)"]
        LLM["llm/ (Ollama Pooled HTTP + SSE Streaming + 双语 Prompt)"]
        DB["db/ (Async SQLAlchemy 2.0: SQLite / PostgreSQL)"]
        Cache["[M4] Redis Cache + Pub/Sub (可降级本地)"]
    end

    UI <--> REST & SSE & WS
    CLI --> Agent & Rules & Data
    REST & SSE --> Router & Orch & DB
    Orch --> RAG & Quant & Rules & Data & LLM
    Router --> Data & RAG
    WS --> Cache & DB
```

### 目录职责硬边界（严禁越层）

| 目录 | 唯一职责 | 允许依赖 |
|---|---|---|
| `src/fundpilot/config.py`, `schemas.py`, `utils/` | 路径、Settings、UTC 时间、原子 JSON、日志、通用解析 | 仅标准库 + Pydantic |
| `src/fundpilot/db/` | Async SQLAlchemy ORM 模型、Session、Repository、聚合指标 | `config` |
| `src/fundpilot/data/` | 外部行情/新闻采集、符号解析、静态 ETF 标准化 | `config`, `schemas` |
| `src/fundpilot/rules/` | 纯函数式触发规则与技术评分引擎（无网络、无 LLM） | `config`, `schemas` |
| `src/fundpilot/analytics/` | ETF 重叠、对比、组合分析、K 线绘图 | `config`, `schemas`, `data` |
| `src/fundpilot/quant/` *(M3)* | 真实收益率相关性、风控指标、CPU/CUDA 蒙特卡洛模拟 | `config`, `data`, `numpy`, `torch` |
| `src/fundpilot/rag/` *(M2)* | 文档切分、BM25、CUDA 向量索引、RRF、Reranker、引用校验 | `config`, `data`, `db` |
| `src/fundpilot/ml/` | 意图模型结构（单一事实来源）、训练、推理、路由 | `config`, `analytics`, `rag` |
| `src/fundpilot/llm/` | Ollama 阻塞/流式客户端、元话术清理、双语 Prompt | `config` |
| `src/fundpilot/agent/` | EventAgent、Planner、并行 DAG Executor、Critic、Orchestrator | `llm`, `ml`, `rules`, `analytics`, `rag`, `quant`, `monitor` |
| `src/fundpilot/monitor/` | 并发轮询、TTL 缓存、通知、后台监控循环 | `config`, `data`, `rules`, `agent`, `db` |
| `src/fundpilot/api/` | FastAPI 路由、SSE/WS 适配、Pydantic 请求体、进程生命周期 | 仅做协议编排，不写重业务逻辑 |
| `evals/` *(M2–M4)* | 离线基准集、消融实验脚本、自动生成 Benchmark 报告 | 任意模块（只读评估） |

---

## 3. 已完成基线（v2.0：M1 – M4 + 实盘风控升级）

- **v2.0 架构重构（`a103c84`）**：`src/` 规范化包结构、`pyproject.toml`、移除被追踪的 9,700+ 旧 `.venv/` 文件、修复 K 线符号解析/时区混用/字段别名/基线评估 Bug、拆分模块化前端 `index.html + styles.css + app.js`。
- **M1 开发底座（`b2c691c`）**：Async SQLAlchemy 2.0（SQLite/PostgreSQL）、Kahn 算法 `topological_layers()` 并行 DAG、Ollama SSE 流式吐字与前端实时轨迹芯片。
- **M2 金融多源 Hybrid RAG（`b716cfb`, `408cdcb`）**：中英金融 BM25 + CUDA FP16 BGE Dense + FAISS `IndexFlatIP` + RRF 时间衰减 + Cross-Encoder 精排 + `SemanticCache` + Critic 引用核查；RTX 4060 实测 `hybrid_rerank` 达到 **100.0% P@1 / 100.0% Recall@5 / 1.0000 MRR@5 / 100.0% OOD 拒答**；新增 PDF 导入与重点关注标的（Focus Tickers）。
- **M3 CUDA 量化与路由演进（`9ad6340`）**：相关性热力图、RSI/MACD/Sharpe/MDD、CUDA Cholesky GBM 蒙特卡洛（100k 路径 **65.7x FP16 加速**）、`torch.profiler` 剖析，以及 v1→v2→v3 语义意图路由器（**95.2% 准确率 / 70% OOD 拒识**）。
- **M4 工程交付与评测闭环（`ce680a2`）**：Redis/Memory 双实现 `EventBus`、退避轮询、Critic 对抗评测（100% 拦截方向矛盾与伪造引用）、多阶段 `Dockerfile`、`docker-compose.yml` 与 GitHub Actions CI。
- **实盘与机构级风控扩展（`bbd96a8`, `e571d26`, `eadde0f`）**：新增 `XNAQ`、严格只读 Trading 212 持仓同步与热重载配置栏、升级至 **CUDA Multivariate Student-t + GARCH(1,1) 动态波动率模拟**（100k 路径 2D 状态递推仅占 `216.7 MB` 显存，**16.4x 加速**）、**Euler 波动率/尾部 CVaR 风险归因**与 **4 组金融危机压力测试**。
- **当前质量水位**：**88 passed (`pytest`)**、**0 lint errors (`ruff`)**。

---

## 4. v2.0 阶段归档（M2 – M4 已全部完成）

### 阶段 M2：金融多源 Hybrid RAG 与引用校验（算法进阶 I）

**核心目标**：解决“只看涨跌数字、不知异动原因与基金细则”的痛点，落地完整两阶段检索增强 + 幻觉防线。

1. **多源数据接入与切分（`src/fundpilot/rag/ingest.py` & `chunker.py`）**
   - 接入 `yfinance.Ticker.news` / 财经 RSS，支持本地 ETF Factsheet / Markdown / PDF 文本导入；
   - 实现语义段落 + 滑动窗口切分（带元数据：`doc_id`, `ticker`, `source`, `published_at`, `url`），文档元数据持久化至数据库 `rag_documents` 表，去重幂等入库。
2. **两阶段混合检索管线（`src/fundpilot/rag/retriever.py` & `reranker.py`）**
   - **稀疏召回**：BM25（中英文分词：英文保留代码/缩写如 `VUAG`/`TER`，中文支持字符/词切分），精准匹配代码与专有名词；
   - **稠密召回**：本地轻量嵌入模型（如 `BAAI/bge-small-zh-v1.5` 或 `bge-m3`），**支持 RTX 4060 CUDA FP16 批量推理 + CPU 自动降级**，FAISS / NumPy 持久化向量索引；
   - **融合与时间衰减**：Reciprocal Rank Fusion（RRF）融合稀疏与稠密排序，并对金融新闻引入指数时间衰减加权；
   - **Cross-Encoder 精排**：使用 `bge-reranker-base`（CUDA FP16 加速，显存按需加载/释放）对 Top-20 候选精排取 Top-5；
   - **语义缓存（Semantic Cache）**：基于同一 Embedder 在 TTL 内缓存高相似度问答（余弦相似度 ≥ 0.92），高频重复提问毫秒级命中，降低大模型延迟与算力消耗。
3. **Agent 集成与 Critic 引用核查**
   - 在 Planner / Executor 中注册新工具 `news_rag`；
   - Prompt 要求引用来源标号 `[1][2]`；Critic 规则层新增 **Citation Grounding Check**（校验回答引用的 `[n]` 是否真实存在、禁止无依据编造新闻事件）；
   - 前端 SSE 轨迹支持渲染 RAG 命中证据折叠卡片（来源、时间、重排分数）。
4. **M2 交付验收标准（写入 `evals/rag_eval.py`）**
   - 构建 ≥ 40 条金融检索评测样本（含代码精确查询、中文语义转述、时效性问题）；
   - 产出真实消融对比表：`BM25` vs `Dense` vs `Hybrid (RRF)` vs `Hybrid + Reranker` 的 **Recall@5 / MRR@5 / 检索延迟 (CPU vs CUDA)**。

---

### 阶段 M3：PyTorch + CUDA 加速量化风控引擎与路由演进（算法进阶 II）

**核心目标**：围绕 RTX 4060 (8 GB) 打造真正需要高算力、加速比可观的 GPU 算法模块与模型迭代闭环。

1. **真实金融统计与相关性分析（`src/fundpilot/quant/metrics.py`）**
   - 基于历史 OHLCV 收盘价向量化计算：对数收益率、**真实资产相关性矩阵（Pearson）**、年化波动率、夏普比率、最大回撤（Max Drawdown）、RSI(14)、MACD；
   - 新增 API `/api/quant/correlation` 与 `/api/quant/risk`，前端新增相关性热力图与风险指标展示。
2. **CUDA 加速蒙特卡洛组合风险模拟（`src/fundpilot/quant/monte_carlo.py`）**
   - 基于历史均值向量与协方差矩阵的 **Cholesky 分解**，运行 **100,000 条路径 × 252 交易日** 的相关几何布朗运动（GBM）模拟，输出组合未来 1 年收益分布、**VaR(95%/99%)**、**CVaR (Expected Shortfall)**、**最大回撤分布**，以及万组随机权重的**有效前沿（Efficient Frontier）**搜索；
   - 同时提供 **NumPy CPU 基线** 与 **PyTorch CUDA 实现（FP32/FP16 + `torch.compile` / 批量向量化）**，可选扩展 **Triton / PyTorch C++ CUDA 融合算子**（Fused Pathwise Max-Drawdown Kernel）用于显存合并访问与归约优化；
   - 在 Planner / Executor 中注册新工具 `risk_sim`，支持自然语言问“如果把 VUAG 换成 VWRP，组合 95% VaR 和最大回撤怎么变化？”。
3. **意图路由器算法演进与低延迟推理（`src/fundpilot/ml/`）**
   - 完整记录 3 代路由演进并跑通对照实验：
     - `v1`: Regex 正则规则基线；
     - `v2`: PyTorch Char n-gram MLP；
     - `v3`: **语义向量特征 + PyTorch AMP 混合精度分类头 + OOD 未知意图拒识（熵/置信度校准）**；
   - 支持导出 **ONNX Runtime** 推理，产出 CPU / CUDA / ONNX 的准确率、Macro-F1 与 P99 延迟（ms）对比表。
4. **M3 交付验收标准（写入 `evals/cuda_benchmark.py` & `evals/router_benchmark.py`）**
   - 实测并记录 RTX 4060 上 10k / 50k / 100k 路径模拟的 CPU vs CUDA 耗时、加速比与峰值显存占用（必须含 Warm-up 预热、多轮统计显著性与 CPU/GPU 数值一致性断言）；
   - 使用 `torch.profiler` 剖析 CPU 调度、CUDA Kernel 与 H2D/D2H 拷贝占比，写入 `docs/BENCHMARKS.md`；
   - 无 GPU 环境自动无缝降级到 CPU 且全部单元测试通过。

---

### 阶段 M4：自动化评测体系与生产级工程交付

**核心目标**：让简历上的每一个数字都可一键复现，并补齐生产部署形态。

1. **统一离线评测框架（`evals/agent_eval.py`）**
   - 构建 60–100 条端到端黄金问题集（行情数值、多 ETF 对比、新闻归因、风险模拟、**10–15 条显式越界拒答题**）；
   - 对比 `单轮 LLM` vs `Planner+Executor` vs `完整三层 (+Critic)` 的**数值/方向幻觉率、引用合规率、正确拒答率、P50/P95 延迟**，自动生成 `docs/BENCHMARKS.md`；
   - 维护 `docs/DESIGN_TRADEOFFS.md`（真实架构取舍与踩坑复盘日志）。
2. **事件驱动通信与缓存解耦（`src/fundpilot/infra/`）**
   - 引入可选 **Redis**（行情快照 TTL 缓存 + Pub/Sub 推送行情与告警事件给 WebSocket，替代磁盘文件轮询），在无 Redis 时优雅回退内存/本地模式；
   - 监控采集增加指数退避重试与告警冷却去重。
3. **容器化与 CI/CD**
   - 编写多阶段 `Dockerfile` 与 `docker-compose.yml`（编排 `api`、`worker`、`postgres`、`redis`，支持挂载宿主机 Ollama）；
   - 配置 `.github/workflows/ci.yml`：自动执行 `ruff check` + `pytest --cov` + Docker 镜像构建校验。

---

## 5. v3.0 颠覆式演进路线图（M5：工业级自主 Agent Runtime）

> **架构诊断**：v2.0 的 `Planner → 静态 DAG Executor → Critic` 严格来说属于高质量的 **Plan-and-Execute Workflow**（一次性静态规划、无 Observation 驱动的动态再规划、Critic 打回仅重写文案不补调工具、无多轮/长期记忆、无状态机持久化与人工审批挂起）。
> **v3.0 核心目标**：在不引入重型黑盒框架的前提下，自研工业级 **StateGraph + Tool Calling + Checkpointer + HITL + Memory** 自主 Agent 运行时，使系统真正具备「观察 → 反思 → 动态再规划 → 受控行动 → 断点审批恢复」闭环，并通过端到端轨迹评测量化对比 v2 vs v3。

```mermaid
flowchart TB
    Input["User Query / Market Trigger Event"] --> MemLoad["Load Short-Term Thread & Long-Term Profile Memory"]
    MemLoad --> Reason["Reasoning / Replan Node (Native Tool Calling)"]
    Reason -->|"Read Tools (1..N)"| Exec["Parallel Typed Tool Sandbox (Pydantic Schema + Timeout)"]
    Reason -->|"Mutating Action"| HITL["HITL Approval Gate (Persist Checkpoint & Interrupt)"]
    HITL -->|"User Approve / Edit / Reject"| Exec
    Exec -->|"Structured Observation / Error"| Reason
    Reason -->|"Draft Answer"| Critic["Evidence & Grounding Critic Gate"]
    Critic -->|"Missing Evidence / Contradiction -> Inject Defect into State"| Reason
    Critic -->|"Passed"| Final["Stream Answer + Persist Checkpoint & Update Memory"]
```

### M5 分步实施计划（逐项推进，每步独立验收与提交）

#### M5.1 — 统一 LLM Provider 抽象与声明式 Typed Tool Registry
- **目标**：摆脱对本地 Ollama 私有接口和 `if tool == ...` 硬编码的绑定，建立工业级工具契约层。
- **核心交付**：
  1. `src/fundpilot/llm/provider.py`：抽象 `BaseLLMProvider`（统一支持 **Ollama** 与 **OpenAI-compatible / DeepSeek / vLLM**），原生支持 `tools`（Function Calling）、`tool_choice`、流式输出与 **Token 用量统计**（`prompt_tokens` / `completion_tokens`），并对不支持原生 tool-calling 的小模型提供严格 JSON Schema 降级适配；
  2. `src/fundpilot/agent/tools/registry.py`：基于 Pydantic `BaseModel` 的强类型 `ToolSpec` 与 `ToolRegistry`，自动导出标准 OpenAI JSON Schema、执行入参校验、超时保护、异常结构化回传（供 Agent 自主纠错），并标注工具权限等级：`READ_ONLY` vs `REQUIRES_APPROVAL`；
  3. 将现有 11 个分析/RAG/风控工具全部迁移注册至 `ToolRegistry`，并补充 Prompt Injection 基础护栏（隔离外部 RAG 文本中的指令注入）。
- **验收标准**：所有工具具备严格 Pydantic Schema 与单测；Provider 切换与 Token 核算全覆盖；0 回归。

#### M5.2 — 动态 StateGraph Agent Runtime（ReAct / Plan-Replan + 证据回流 Critic）
- **目标**：把静态一次性 DAG 彻底升级为「观察驱动的动态自主循环」。
- **核心交付**：
  1. `src/fundpilot/agent/state.py` & `runtime.py`：实现自研轻量 `StateGraph` 执行引擎，核心循环为 `Reasoning → Parallel Tool Execution → Observation → Replan/Converge`；
  2. **自主纠错与多跳探索**：
     - 当工具参数报错或返回数据不足时，将结构化错误回传给推理节点由 Agent 自主修正重试；
     - 当 `news_rag` 命中 `low_confidence=True` 时，Agent 可自主改写检索词重检或切换其他工具；
     - 内置硬步数上限（`max_steps=8`）、Token 预算上限与重复调用循环检测（防死循环）；
  3. **Critic 升级为回流门禁**：当规则层/LLM 层 Critic 检测到证据缺失、方向矛盾或引用越界时，将结构化缺陷写回 `AgentState`，交由 Reasoning 节点自主决定**补调哪个工具**，而非原地重写文案；
  4. 保留 v2 `Orchestrator` 作为基准对照（供 `evals/` 做 v2 vs v3 AB 评测）。
- **验收标准**：离线测试验证“工具报错自愈”“低置信度 RAG 改写重检”“Critic 触发补调工具”“防死循环熔断”。

#### M5.3 — 持久化 Checkpointer、Human-in-the-Loop (HITL) 审批流与金融行动工具
- **目标**：让 Agent 具备可中断恢复的状态机，以及安全可控的“分析 → 提案 → 审批 → 落地”行动闭环。
- **核心交付**：
  1. **状态机持久化（`db/models.py` 扩展）**：新增 `agent_threads`、`agent_checkpoints`、`agent_spans` 三张表，每一步步进自动落盘状态快照与 Span 树（Thought / Tool / Observation / Critic / Token / Latency）；
  2. **HITL 中断与恢复协议**：
     - 新增两个高价值量化/行动工具：`backtest_portfolio`（历史 1~5 年真实回测 + 基准对比 + 滚动指标）与 `plan_rebalance`（结合 Trading 212 实时持仓与风险平价/目标权重，计算本月新增资金买单方案）；
     - 新增受控写工具（`update_focus_tickers`、`update_alert_threshold`、`save_rebalance_plan`），权限均标记为 `REQUIRES_APPROVAL`；
     - 当 Agent 决定调用写工具时，状态机自动置为 `waiting_approval` 并挂起；新增 `POST /api/agent/threads/{thread_id}/resume` 接口，接收用户 `approve` / `edit_args` / `reject` 指令后从数据库 Checkpoint 恢复执行；
  3. 交易安全红线不变：Trading 212 仍保持严格只读，任何再平衡方案仅生成可执行计划清单，严禁自动下单。
- **验收标准**：测试覆盖“挂起 → 重启服务/新请求 → 读取 Checkpoint → 批准或拒绝 → 恢复完成”全生命周期。

#### M5.4 — 双层记忆系统（多轮会话记忆 + 长期用户画像记忆）
- **目标**：终结“单轮失忆”，让 Agent 能连续追问并记住用户投资约束。
- **核心交付**：
  1. **短期工作记忆（Thread Session Memory）**：支持多会话管理（`/api/agent/threads` 列表/新建/切换/删除），上下文超长时自动触发滚动摘要压缩（Sliding Window + Summary）；
  2. **长期情景/画像记忆（`agent_memories` 表 + 向量检索）**：自动从会话中提取并结构化持久化用户约束（如账户类型 ISA/GIA、风险承受度、目标配置偏好、历史关键决策），在每次任务启动前检索注入；提供透明的记忆管理 API 供用户查看、编辑或遗忘。
- **验收标准**：支持跨轮指代追问（如“把刚才查出的最大风险资产换掉再测一次”）与跨会话偏好记忆召回单测。

#### M5.5 — 事件驱动自主监控 Agent + 前端推理瀑布图与审批 UI
- **目标**：把主动式监控与前端交互全部升级为真正的 Agent 体验。
- **核心交付**：
  1. **主动监控升级**：后台监控触发异动事件（跌幅超阈值/成交量异常/重大风险告警）时，异步派发自主 `AgentRuntime` 任务进行多步调查（行情 → RAG 新闻 → CUDA 持仓风险冲击 → 带引用研报），并写入告警历史与 EventBus；
  2. **前端 Agent 工作台**：
     - 侧边/顶部支持多会话 `Thread` 切换与历史恢复；
     - 将单行 Trace Chip 升级为 **Step-by-Step 推理轨迹瀑布图**（展开查看 Thought、Tool 入参/返回、Critic 诊断、每步耗时与 Token）；
     - 新增 **HITL 人工审批卡片**（展示待执行动作与参数，一键批准/拒绝并实时续流）；
     - 新增记忆管理抽屉（查看/删除 Agent 记住的用户画像）及基础 API 写接口安全保护（可选本地访问令牌 + 速率限制）。
- **验收标准**：前后端完整联调通过，SSE 断线/审批恢复/轨迹回放可用。

#### M5.6 — 端到端 Agent Trajectory 评测与 v2 vs v3 实测对比
- **目标**：用严格可复现的数据证明“动态 Agent 确实优于静态工作流”。
- **核心交付**：
  1. `evals/agent_trajectory_eval.py`：构建 ≥ 25 条多跳复杂金融任务评测集（覆盖工具报错自愈、低置信度 RAG 二次检索、多资产风控归因+再平衡提案、越界拒答、Prompt Injection 防御）；
  2. 量化评测指标：**Task Completion Rate**、**Tool Selection F1**、**Argument Schema Accuracy**、**Self-Correction Recovery Rate**、**Hallucination / Citation Error Rate**、**Avg Steps & Token Cost**；
  3. 产出 **v2 Static DAG vs v3 Autonomous StateGraph Agent** 真实对照表写入 `docs/BENCHMARKS.md`，并在 `docs/DESIGN_TRADEOFFS.md` 复盘架构取舍与失败案例；
  4. 可选加分项：针对 GARCH-t 的 252 步时间递推探索 `torch.compile` / Triton Fused Kernel 进一步压低 GPU Launch 开销。

---

## 6. 简历价值映射表（成果追踪）

| 阶段 | 状态 | 核心产出模块 | 展示技术栈 | 简历可量化指标（由 `evals/` 实测产出） |
|---|---|---|---|---|
| **M1** | ✅ 已完成 | 异步 DB + DAG 并行 + SSE 流式 | FastAPI SSE, SQLAlchemy 2.0 Async, Kahn DAG | 4 任务 DAG 并行 **3.99x** 加速、P50/P95 延迟监控 |
| **M2** | ✅ 已完成 | 金融多源 Hybrid RAG + Rerank | BM25, FAISS, BGE CUDA FP16, RRF, Cross-Encoder | **100% P@1 / Recall@5**、**100% OOD 拒答**、FAISS **2.61x** |
| **M3** | ✅ 已完成 | CUDA 机构级风控（GARCH-t + 归因）+ 路由 v3 | PyTorch CUDA, Student-t GARCH(1,1), Euler 归因, AMP | GBM **65.7x** / GARCH-t **16.4x** 加速、显存降 **7.8x**、路由 **95.2%** |
| **M4** | ✅ 已完成 | 评测闭环 + Redis + Docker + CI + T212 | Redis Pub/Sub, Docker Compose, GitHub Actions, T212 | Critic **100%** 方向/引用幻觉拦截、88 tests / 0 lint |
| **M5** | ✅ 已完成 | **v3.0 自主 StateGraph Agent Runtime (M5.1–M5.6)** | Native Tool Calling, Pydantic Registry, Checkpointer, HITL, Dual Memory, CCD Risk Parity, Trajectory Eval | 25 项多跳轨迹评测 v3 **100.0%** vs v2 **12.0%**（**+88.0 pp**）、平均 `2.96` 步、110 tests / 0 lint |

---

## 7. 核心设计原则与禁止事宜（Hard Guardrails）

后续开发必须严格遵守以下红线，**任何违反项均视为不合格实现，不得合入主分支**：

### 6.1 架构与代码规范禁令
1. **禁止在项目根目录新增业务代码目录**：所有核心代码必须归属 `src/fundpilot/<layer>/`；根目录仅保留薄壳兼容入口脚本与配置文档。
2. **禁止破坏分层单向依赖**：低层模块（`config` / `db` / `data` / `rules`）禁止反向导入高层模块（`agent` / `api` / `cli`）。
3. **禁止重复造轮子（DRY）**：配置加载、UTC 时间解析、JSON 提取、模型结构、指数分类表、符号解析均保持单一事实来源；不得在脚本与业务代码间复制粘贴。
4. **禁止混用时区**：内部一切时间戳统一使用 `config.utc_now()` / `utc_now_iso()`（timezone-aware UTC），时间差统一经由 `minutes_between()` 计算。
5. **禁止裸 `print()` 替代日志**：除 `cli.py` 与 `evals/` 终端报表输出外，所有服务端/引擎/Agent 代码统一使用 `logging.getLogger(__name__)`。
6. **禁止非原子写入共享状态文件**：任何 JSON 状态写入必须走 `config.save_json()` 临时文件 + `os.replace()`。

### 6.2 算法、RAG 与 CUDA 禁令
7. **禁止“伪 CUDA / 玩具加速”**：禁止对极小矩阵或无算力瓶颈的操作硬套 `.cuda()`；所有 GPU 模块必须提供**可复现的 CPU vs CUDA 数值一致性校验与真实耗时对比脚本**，且必须在无 GPU 环境下自动无缝降级到 CPU。
8. **禁止忽视 8 GB 显存预算（RTX 4060 防 OOM）**：本地 Embedding / Reranker / 路由模型须支持 FP16、懒加载与按需显存回收（`torch.cuda.empty_cache()`），避免与本地 Ollama 大模型争抢显存导致 OOM 崩溃。
9. **禁止“无依据 RAG”与无来源引用**：金融新闻/文档 chunk 必须携带 `source` 与 `published_at` 元数据；禁止将未做长度控制和去重的原始网页全文直接塞进 Prompt。
10. **禁止编造任何评测数字**：README 与简历中出现的所有准确率、Recall@K、加速比、延迟、幻觉率数据，必须由 `evals/` 脚本实际运行产出并记录运行环境与日期。
11. **禁止引入重型黑盒 Agent 框架替代自研编排**：保留并演进自研轻量化 Agent Runtime（v2 DAG → v3 自研 StateGraph + Checkpointer + HITL + Typed Tool Registry），便于面试深度剖析状态机、并发调度、中断恢复与容错机制，禁止无故引入多层黑盒封装（如重型 LangChain Chain 嵌套）。
12. **禁止无约束自主写操作与无限循环**：v3.0 自主 Agent 必须强制施加 `max_steps`、Token 预算、重复调用死循环检测，且一切状态修改类工具必须经由 `REQUIRES_APPROVAL` HITL 人工审批门禁；券商接口（Trading 212）永久保持严格只读。

### 6.3 工程质量、安全与仓库规范禁令
13. **禁止提交环境产物与运行数据**：严禁将 `.venv/`、`__pycache__/`、`data/*.db`、`data/intent_model/`、大模型权重文件、`.env` 密钥或个人硬编码路径（如 `D:\...`）提交到 Git。
14. **禁止脆弱测试**：`tests/` 中的单元测试与集成测试必须通过 Mock/内存库隔离公网（Yahoo Finance / Trading 212）与本地 Ollama 服务，保证离线环境也能秒级全绿。
15. **禁止跳过质量门禁提交**：每次阶段提交前必须确保：
    - `ruff check` **0 errors**；
    - `pytest` **全部通过**；
    - 不破坏既有 CLI、Web API 及前端交互的向后兼容性。
16. **禁止在 Commit / PR / 文档中混入任何第三方助手署名或 Co-authored-by 尾巴**：所有 Git 提交与 PR 仅保留仓库作者本人身份。

---

## 8. 新阶段开工与验收 Checklist（Definition of Done）

每次启动一个新阶段（M5.1 – M5.6）时按以下流程执行：
1. 读取本 `ROADMAP.md` 确认目标模块边界与禁令；
2. 先设计数据模型/接口契约，再实现核心逻辑（带完整类型注解与 CPU/GPU 降级）；
3. 补齐离线单元测试与集成测试（隔离外网与 Ollama）；
4. 运行对应 `evals/` 基准脚本，将实测数据更新至文档；
5. 运行 `ruff check` 与全量 `pytest`，全部通过后做清晰语义化 Git Commit。
