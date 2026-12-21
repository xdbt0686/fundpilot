# FundPilot 架构蓝图、演进路线与工程禁令（Single Source of Truth）

> 本文档用于统一 **FundPilot** 的整体框架、后续里程碑（M2–M4）落地规范及硬性禁止事宜。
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

## 3. 已完成基线（截至 M1）

- **v2.0 架构重构（commit `a103c84`）**：`src/` 规范化包结构、`pyproject.toml`、移除被追踪的 9,700+ 旧 `.venv/` 文件、修复 K 线符号解析/时区混用/字段别名/基线评估 Bug、拆分模块化前端 `index.html + styles.css + app.js`。
- **M1 开发底座（commit `b2c691c`）**：
  - Async SQLAlchemy 2.0 + `aiosqlite`（支持 `FUNDPILOT_DATABASE_URL` 切换 PostgreSQL），落地 4 张核心表与 `/api/runs`、`/api/metrics`、`/api/alerts/history`、`/api/snapshots/history/{ticker}`；
  - Kahn 算法 `topological_layers()` 实现 DAG 同层子任务真正并发；
  - Ollama `stream_llm()` + `POST /api/ask/stream` SSE 实时吐字 + 前端实时轨迹芯片与可观测性徽章；
  - 当前质量水位：**59 passed (`pytest`)**、**0 lint errors (`ruff`)**。

---

## 4. 后续分阶段开发路线图（M2 – M4）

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

## 5. 简历价值映射表（目标成果追踪）

| 阶段 | 核心产出模块 | 展示技术栈 | 简历可量化指标（必须由 `evals/` 实测产出） |
|---|---|---|---|
| **M1** *(已完成)* | 异步 DB + DAG 并行 + SSE 流式 Agent | FastAPI SSE, SQLAlchemy 2.0 Async, Kahn DAG 并行, 可观测性指标 | 多工具 DAG 并行延迟下降比例、P50/P95 延迟、Critic 通过率 |
| **M2** | 金融多源 Hybrid RAG + Rerank | BM25, FAISS/BGE CUDA FP16 Embedding, RRF, Cross-Encoder, Citation Critic | Recall@5 / MRR@5 提升幅度、RAG 检索延迟、引用合规率 |
| **M3** | CUDA 蒙特卡洛风控 + 路由 v3/ONNX | PyTorch CUDA, Cholesky GBM, VaR/CVaR, AMP, ONNX Runtime | 100k 路径 GPU 相对 CPU 加速比（如 `Nx`）、路由准确率与 P99 延迟 |
| **M4** | 自动化 Eval + Redis + Docker + CI | Redis Pub/Sub, PostgreSQL, Docker Compose, GitHub Actions, Eval Pipeline | 三层 Agent 相对单轮幻觉率降幅、测试覆盖率、一键容器化部署 |

---

## 6. 核心设计原则与禁止事宜（Hard Guardrails）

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
11. **禁止引入重型黑盒 Agent 框架替代自研编排**：保留自研轻量化 `Planner → DAG Executor → Critic` 架构（便于面试深度剖析状态机、并发调度与容错），禁止无故引入多层黑盒封装（如重型 LangChain Chain 嵌套）。

### 6.3 工程质量与安全禁令
12. **禁止提交环境产物与运行数据**：严禁将 `.venv/`、`__pycache__/`、`data/*.db`、`data/intent_model/`、大模型权重文件或个人硬编码路径（如 `D:\...`）提交到 Git。
13. **禁止脆弱测试**：`tests/` 中的单元测试与集成测试必须通过 Mock/内存库隔离公网（Yahoo Finance）与本地 Ollama 服务，保证离线环境也能秒级全绿。
14. **禁止跳过质量门禁提交**：每次阶段提交前必须确保：
    - `ruff check` **0 errors**；
    - `pytest` **全部通过**；
    - 不破坏既有 CLI、Web API 及前端交互的向后兼容性。

---

## 7. 新阶段开工与验收 Checklist（Definition of Done）

每次启动一个新阶段（M2 / M3 / M4）时按以下流程执行：
1. 读取本 `ROADMAP.md` 确认目标模块边界与禁令；
2. 先设计数据模型/接口契约，再实现核心逻辑（带完整类型注解与 CPU/GPU 降级）；
3. 补齐离线单元测试与集成测试（隔离外网与 Ollama）；
4. 运行对应 `evals/` 基准脚本，将实测数据更新至文档；
5. 运行 `ruff check` 与全量 `pytest`，全部通过后做清晰语义化 Git Commit。
