(() => {
  "use strict";

  /* ── i18n Dictionary ─────────────────────────────────────────────────── */
  const STRINGS = {
    zh: {
      brand_sub: "AI 基金监控",
      frame_ai: "AI 分析",
      frame_control: "提问 / 控制",
      frame_chart: "K 线图",
      frame_data: "实时数据",
      mode_fast: "快速路由",
      mode_agent: "DAG v2",
      mode_v3: "自主 Agent v3",
      btn_new_thread: "新会话",
      btn_memories: "记忆",
      mem_title: "Agent 长期记忆管理",
      mem_add: "添加",
      hitl_approve: "批准并继续执行",
      hitl_reject: "拒绝动作",
      ai_status_ready: "就绪",
      ai_initial: "FundPilot 已就绪。\n\n这里会显示主动问答结果（支持快速路由与三层 Agent）或巡检分析。",
      monitor_label: "监控",
      refresh_label: "刷新",
      monitor_not_started: "未启动",
      monitor_running: "运行中  PID {pid}",
      monitor_stopped: "已停止",
      monitor_exited: "已退出",
      question_label: "向 AI 提问",
      question_placeholder: "今天这组ETF有没有明显风格分化？（Ctrl+Enter 发送）",
      filter_placeholder: "过滤代码...",
      btn_ask: "提问",
      btn_inspect: "巡检",
      btn_refresh: "刷新行情",
      btn_start: "启动监控",
      btn_stop: "停止",
      btn_q1: "谁最值得盯",
      btn_q2: "差异对比",
      btn_recommend: "智能评分",
      btn_risk_sim: "组合风控",
      btn_t212: "T212 持仓",
      t212_title: "Trading 212 真实持仓同步（只读）",
      t212_sync_now: "立即同步",
      t212_save_sync: "保存并同步",
      t212_run_risk: "真实权重 CUDA 风控",
      t212_syncing: "正在从 Trading 212 只读同步持仓…",
      t212_sync_done: "T212 持仓同步完成",
      t212_sync_fail: "T212 同步失败",
      risk_title: "CUDA 蒙特卡洛组合风控 & 相关性热力图",
      risk_running: "正在运行 100,000 路径蒙特卡洛风控模拟…",
      risk_done: "组合风控模拟完成",
      risk_fail: "组合风控模拟失败",
      btn_focus_ask: "分析重点关注",
      btn_deep_scan: "持仓新闻风险深扫",
      btn_upload_filing: "上传财报 PDF 浏览",
      deep_scan_prompt: "请以自主研究模式对我当前持仓/重点关注标的（{tickers}）执行一次深度风险扫描：1）调用 fetch_live_news 检索最新新闻并排查监管、诉讼、盈利预警、关税或供应链等潜在风险；2）调用 list_filings / read_filing_section 浏览可用财报或 SEC 10-K/10-Q 的 Risk Factors 与核心财务章节；3）结合当前风险敞口给出带 [1][2] 引用编号的风险雷达与具体应对建议。",
      filing_prompt: "请浏览我刚刚上传的财报/文档 {filename}（调用 read_filing_section 分别查阅核心财务指标、管理层讨论与主要风险因素 Risk Factors），结合我的当前持仓与投资偏好给出带引用的专业解读与操作建议。",
      focus_only: "★ 仅看重点",
      focus_empty_hint: "请先在右下角表格中点击 ☆ 标星选择重点关注标的",
      focus_ask_template: "请重点分析我标星关注的标的：{tickers}，总结它们的今日表现、技术强弱、持仓重叠及需要警惕的风险。",
      btn_rag_ingest: "更新知识库",
      rag_ingesting: "正在抓取新闻并重建 Hybrid RAG 索引…",
      rag_ingest_done: "知识库已更新",
      rag_ingest_fail: "知识库更新失败",
      obs_title: "系统可观测性与历史记录",
      obs_tab_runs: "Agent 运行记录",
      obs_tab_alerts: "告警历史",
      obs_tab_rag: "RAG & 缓存统计",
      snapshot_none: "暂无快照",
      snapshot_label: "快照：{t}",
      col_ticker: "代码",
      col_latest: "最新价",
      col_prev: "前收盘",
      col_change: "涨跌幅",
      col_time: "时间",
      chart_hint: "点击右侧表格中任意一行加载 K 线图",
      chart_loading: "加载中…",
      chart_done: "图表已加载",
      chart_fail: "图表加载失败",
      asking: "正在调用 AI，请稍候…",
      ask_done: "问答完成",
      ask_fail: "问答失败",
      inspecting: "正在巡检，请稍候…",
      inspect_done: "巡检完成",
      inspect_fail: "巡检失败",
      recommending: "正在生成评分，请稍候…",
      recommend_done: "评分完成",
      recommend_fail: "评分失败",
      refreshing: "正在并发刷新行情…",
      refresh_done: "行情已更新",
      refresh_fail: "行情刷新失败",
      monitor_already: "监控进程已在运行",
      start_ok: "监控已启动",
      stop_ok: "监控已停止",
      q1_text: "现在谁最值得重点盯？",
      q2_text: "VUAG 和 CSP1 当前差异主要在哪？",
      statusbar_ready: "就绪",
      lang_btn: "EN",
      ratings_header: "── 评分排行 ──────────────────────────────",
      ratings_score: "分",
      ratings_daily: "日",
    },
    en: {
      brand_sub: "AI Fund Monitor",
      frame_ai: "AI Analysis",
      frame_control: "Ask / Control",
      frame_chart: "K-Line Chart",
      frame_data: "Live Data",
      mode_fast: "Fast Router",
      mode_agent: "DAG v2",
      mode_v3: "Autonomous v3",
      btn_new_thread: "New",
      btn_memories: "Memory",
      mem_title: "Agent Long-Term Memory",
      mem_add: "Add",
      hitl_approve: "Approve & Execute",
      hitl_reject: "Reject",
      ai_status_ready: "Ready",
      ai_initial: "FundPilot is ready.\n\nAI responses (Fast Router or 3-Layer Agent) and inspection results will appear here.",
      monitor_label: "Monitor",
      refresh_label: "Refreshed",
      monitor_not_started: "Not started",
      monitor_running: "Running  PID {pid}",
      monitor_stopped: "Stopped",
      monitor_exited: "Exited",
      question_label: "Ask AI",
      question_placeholder: "Any style divergence in today's ETFs? (Ctrl+Enter to send)",
      filter_placeholder: "Filter ticker...",
      btn_ask: "Ask",
      btn_inspect: "Inspect",
      btn_refresh: "Refresh Live",
      btn_start: "Start Monitor",
      btn_stop: "Stop",
      btn_q1: "Who to Watch",
      btn_q2: "Compare ETFs",
      btn_recommend: "Recommend",
      btn_risk_sim: "Risk Sim",
      btn_t212: "T212 Portfolio",
      t212_title: "Trading 212 Read-Only Portfolio Sync",
      t212_sync_now: "Sync Now",
      t212_save_sync: "Save & Sync",
      t212_run_risk: "Run CUDA Risk (Real Weights)",
      t212_syncing: "Syncing read-only positions from Trading 212…",
      t212_sync_done: "T212 portfolio synced",
      t212_sync_fail: "T212 sync failed",
      risk_title: "CUDA Monte Carlo Risk & Correlation Heatmap",
      risk_running: "Running 100,000-path Monte Carlo simulation…",
      risk_done: "Risk simulation complete",
      risk_fail: "Risk simulation failed",
      btn_focus_ask: "Analyze Focused",
      btn_deep_scan: "Deep News & Filing Scan",
      btn_upload_filing: "Upload Filing PDF",
      deep_scan_prompt: "Run an autonomous deep risk & filing scan on my active holdings/focus tickers ({tickers}): 1) call fetch_live_news to detect emerging corporate/regulatory/guidance risks; 2) call list_filings and read_filing_section to inspect available PDFs or SEC 10-K/10-Q Risk Factors & financials; 3) synthesize a citation-grounded risk radar with actionable portfolio recommendations.",
      filing_prompt: "Browse the newly uploaded filing {filename} using read_filing_section (inspect key financial metrics, MD&A, and Risk Factors), then provide a citation-grounded summary and recommendation tailored to my holdings and profile.",
      focus_only: "★ Focus Only",
      focus_empty_hint: "Click ☆ next to any ticker in the table to star your focus list first",
      focus_ask_template: "Focus on my starred assets: {tickers}. Summarize their latest price moves, technical momentum, overlap, and key risks.",
      btn_rag_ingest: "Sync RAG KB",
      rag_ingesting: "Ingesting news & rebuilding Hybrid RAG index…",
      rag_ingest_done: "Knowledge base synced",
      rag_ingest_fail: "RAG ingest failed",
      obs_title: "Observability & History",
      obs_tab_runs: "Agent Runs",
      obs_tab_alerts: "Alert History",
      obs_tab_rag: "RAG & Cache Stats",
      snapshot_none: "No snapshot",
      snapshot_label: "Snapshot: {t}",
      col_ticker: "Ticker",
      col_latest: "Latest",
      col_prev: "Prev Close",
      col_change: "Change %",
      col_time: "Time",
      chart_hint: "Click any row in the table to load chart",
      chart_loading: "Loading…",
      chart_done: "Chart loaded",
      chart_fail: "Chart failed",
      asking: "Calling AI, please wait…",
      ask_done: "Ask complete",
      ask_fail: "Ask failed",
      inspecting: "Inspecting, please wait…",
      inspect_done: "Inspection complete",
      inspect_fail: "Inspection failed",
      recommending: "Generating recommendations…",
      recommend_done: "Recommend complete",
      recommend_fail: "Recommend failed",
      refreshing: "Refreshing live quotes…",
      refresh_done: "Quotes refreshed",
      refresh_fail: "Refresh failed",
      monitor_already: "Monitor is already running",
      start_ok: "Monitor started",
      stop_ok: "Monitor stopped",
      q1_text: "Which asset deserves the most attention right now?",
      q2_text: "What are the main differences between VUAG and CSP1?",
      statusbar_ready: "Ready",
      lang_btn: "中文",
      ratings_header: "── Signal Rankings ───────────────────────",
      ratings_score: "Score",
      ratings_daily: "Daily",
    },
  };

  /* ── App State ───────────────────────────────────────────────────────── */
  const state = {
    lang: "zh",
    askMode: "agent_v3",
    activeThreadId: null,
    pendingApproval: null,
    aiHasContent: false,
    selectedTicker: null,
    currentPeriod: "3mo",
    filterText: "",
    focusOnly: false,
    focusSet: new Set(),
    lastSnapshot: null,
    lastMonitor: { running: false, pid: null, status: "not_started" },
    alertsByTicker: {},
    wsRetryMs: 1500,
  };

  /* ── DOM Elements ────────────────────────────────────────────────────── */
  const $ = (id) => document.getElementById(id);
  const el = {
    aiOutput: $("ai-output"),
    aiDot: $("ai-dot"),
    aiStatus: $("ai-status"),
    aiBadge: $("ai-badge"),
    agentTrace: $("agent-trace"),
    threadSelect: $("thread-select"),
    hitlCard: $("hitl-card"),
    hitlToolBadge: $("hitl-tool-badge"),
    hitlReason: $("hitl-reason"),
    hitlArgs: $("hitl-args"),
    spanWaterfall: $("span-waterfall"),
    spanWaterfallSummary: $("span-waterfall-summary"),
    spanWaterfallList: $("span-waterfall-list"),
    memoryModal: $("memory-modal"),
    memoryContent: $("memory-content"),
    ragSources: $("rag-sources"),
    ragSourcesSummary: $("rag-sources-summary"),
    ragSourcesList: $("rag-sources-list"),
    metricsPill: $("metrics-pill"),
    obsModal: $("obs-modal"),
    obsSummary: $("obs-summary"),
    obsContent: $("obs-content"),
    riskModal: $("risk-modal"),
    riskSummary: $("risk-summary"),
    riskContent: $("risk-content"),
    t212Modal: $("t212-modal"),
    t212Summary: $("t212-summary"),
    t212Content: $("t212-content"),
    tableBody: $("table-body"),
    snapshotMeta: $("snapshot-meta"),
    monitorDot: $("monitor-dot"),
    monitorText: $("monitor-status-text"),
    monitorCtrl: $("monitor-status-ctrl"),
    refreshTime: $("refresh-time"),
    statusMsg: $("status-msg"),
    questionInput: $("question-input"),
    tickerFilter: $("ticker-filter"),
    chartContainer: $("chart-container"),
    chartTickerLabel: $("chart-ticker-label"),
    chartPlaceholder: $("chart-placeholder"),
    chartLoading: $("chart-loading"),
    langBtn: $("lang-btn"),
    clock: $("clock"),
  };

  /* ── Helpers ─────────────────────────────────────────────────────────── */
  function t(key, vars = {}) {
    let text = STRINGS[state.lang][key] || key;
    for (const [k, v] of Object.entries(vars)) {
      text = text.replaceAll(`{${k}}`, String(v));
    }
    return text;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function setStatus(msg) {
    el.statusMsg.textContent = msg;
  }

  function setAiBadge(text) {
    if (!text) {
      el.aiBadge.classList.add("hidden");
      el.aiBadge.textContent = "";
      return;
    }
    el.aiBadge.textContent = text;
    el.aiBadge.classList.remove("hidden");
  }

  function clearTrace() {
    el.agentTrace.innerHTML = "";
    el.agentTrace.classList.add("hidden");
    el.ragSourcesList.innerHTML = "";
    el.ragSources.classList.add("hidden");
    el.spanWaterfallList.innerHTML = "";
    el.spanWaterfall.classList.add("hidden");
    hideHitlCard();
  }

  function showHitlCard(approval) {
    if (!approval) {
      hideHitlCard();
      return;
    }
    state.pendingApproval = approval;
    el.hitlToolBadge.textContent = approval.tool_name || "action";
    el.hitlReason.textContent = approval.reason || "State-mutating action requires explicit human approval.";
    el.hitlArgs.value = JSON.stringify(approval.arguments || {}, null, 2);
    el.hitlCard.classList.remove("hidden");
  }

  function hideHitlCard() {
    state.pendingApproval = null;
    if (el.hitlCard) el.hitlCard.classList.add("hidden");
  }

  function renderSpanWaterfall(spans, usage) {
    if (!Array.isArray(spans) || !spans.length) {
      el.spanWaterfall.classList.add("hidden");
      return;
    }
    el.spanWaterfall.classList.remove("hidden");
    const totalTok = usage && usage.total_tokens ? ` · ${usage.total_tokens} tok` : "";
    el.spanWaterfallSummary.textContent =
      state.lang === "en"
        ? `Reasoning Waterfall (${spans.length} spans${totalTok})`
        : `Agent 推理轨迹瀑布图（${spans.length} 步${totalTok}）`;
    el.spanWaterfallList.innerHTML = spans
      .map((s) => {
        const tok = s.prompt_tokens || s.completion_tokens ? ` · ${s.prompt_tokens}/${s.completion_tokens} tok` : "";
        const inStr = s.input_data && Object.keys(s.input_data).length ? `in: ${JSON.stringify(s.input_data)}` : "";
        const outStr = s.output_summary && Object.keys(s.output_summary).length ? `out: ${JSON.stringify(s.output_summary)}` : "";
        const meta = [inStr, outStr].filter(Boolean).join(" | ").slice(0, 260);
        return `
          <div class="span-row kind-${escapeHtml(s.kind)} status-${escapeHtml(s.status)}">
            <div class="span-row-head">
              <span>Step ${s.step} · [${escapeHtml(s.kind)}] ${escapeHtml(s.name)}</span>
              <span>${escapeHtml(s.status)} · ${s.duration_ms || 0}ms${tok}</span>
            </div>
            ${meta ? `<div class="span-row-meta">${escapeHtml(meta)}</div>` : ""}
          </div>`;
      })
      .join("");
  }

  async function refreshThreads() {
    try {
      const data = await apiJson("/api/agent/threads?limit=30");
      const threads = data.threads || [];
      const cur = state.activeThreadId || "";
      const opts = [`<option value="">${state.lang === "en" ? "+ New Thread" : "+ 新建会话"}</option>`];
      for (const th of threads) {
        const icon = th.status === "waiting_approval" ? "⏸" : th.status === "completed" ? "✓" : "…";
        const label = `${icon} ${String(th.title || th.thread_id).slice(0, 30)} (${th.total_steps}s)`;
        opts.push(`<option value="${escapeHtml(th.thread_id)}"${th.thread_id === cur ? " selected" : ""}>${escapeHtml(label)}</option>`);
      }
      el.threadSelect.innerHTML = opts.join("");
    } catch {
      /* ignore transient thread list errors */
    }
  }

  async function loadThread(threadId) {
    if (!threadId) {
      state.activeThreadId = null;
      clearTrace();
      setAi(t("ai_initial"), "ai_status_ready", "done", "");
      state.aiHasContent = false;
      return;
    }
    try {
      const detail = await apiJson(`/api/agent/threads/${encodeURIComponent(threadId)}`);
      state.activeThreadId = detail.thread_id;
      clearTrace();
      const badge = `v3 · ${detail.total_steps}s · ${detail.usage ? detail.usage.total_tokens : 0} tok`;
      const transcript = (detail.messages || [])
        .filter((m) => m.content)
        .map((m) => `${m.role === "user" ? "🧑 " : "🤖 "}${m.content}`)
        .join("\n\n");
      setAi(transcript || detail.final_answer || "(empty thread)", "ask_done", detail.status === "waiting_approval" ? "busy" : "done", badge);
      renderSpanWaterfall(detail.spans, detail.usage);
      if (detail.rag_hits && detail.rag_hits.length) renderRagSources(detail.rag_hits);
      if (detail.status === "waiting_approval" && detail.pending_approval) {
        showHitlCard(detail.pending_approval);
      }
    } catch (err) {
      setStatus(`Load thread failed: ${err.message}`);
    }
  }

  async function resolveHitlApproval(decision) {
    if (!state.activeThreadId) return;
    let editedArgs = null;
    if (decision === "approve") {
      try {
        editedArgs = JSON.parse(el.hitlArgs.value || "{}");
      } catch (err) {
        setStatus(`Invalid JSON arguments: ${err.message}`);
        return;
      }
    }
    setBusy(true);
    setStatus(decision === "approve" ? "Resuming approved action…" : "Sending rejection…");
    try {
      const data = await apiJson(`/api/agent/threads/${encodeURIComponent(state.activeThreadId)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          edited_args: editedArgs,
          rejection_reason: decision === "reject" ? "User rejected via dashboard UI" : "",
        }),
      });
      hideHitlCard();
      const badge = `v3 · ${data.steps || 1}s · ${data.usage ? data.usage.total_tokens : 0} tok · ${data.latency_ms}ms`;
      setAi(data.final_answer || `[${data.status}]`, "ask_done", "done", badge);
      renderSpanWaterfall(data.spans, data.usage);
      if (data.status === "waiting_approval" && data.pending_approval) {
        showHitlCard(data.pending_approval);
      }
      await refreshThreads();
      await fetchFocusTickers();
      setStatus(decision === "approve" ? "Approved action completed" : "Action rejected");
    } catch (err) {
      setStatus(`Resume failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function loadMemoryModal() {
    el.memoryModal.classList.remove("hidden");
    el.memoryContent.innerHTML = `<div class="obs-row">Loading…</div>`;
    try {
      const data = await apiJson("/api/agent/memories");
      const mems = data.memories || [];
      el.memoryContent.innerHTML = mems.length
        ? mems
            .map(
              (m) => `
            <div class="obs-row">
              <div class="obs-row-top">
                <span>[${escapeHtml(m.category)}] <strong>${escapeHtml(m.memory_key)}</strong></span>
                <span><button type="button" class="btn btn-danger btn-xs" data-del-mem="${m.id}">✕</button></span>
              </div>
              <div class="obs-row-body">${escapeHtml(m.content)}</div>
            </div>`
            )
            .join("")
        : `<div class="obs-row">No long-term memories yet. Mention your account type (e.g. ISA), risk tolerance, or monthly DCA budget in Autonomous v3 mode, or add one above.</div>`;
    } catch (err) {
      el.memoryContent.innerHTML = `<div class="obs-row">Failed to load memories: ${escapeHtml(err.message)}</div>`;
    }
  }

  async function addMemory() {
    const category = $("mem-category").value || "preference";
    const memoryKey = $("mem-key").value.trim() || `pref_${Date.now()}`;
    const content = $("mem-content").value.trim();
    if (!content) return;
    try {
      await apiJson("/api/agent/memories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ memory_key: memoryKey, category, content }),
      });
      $("mem-key").value = "";
      $("mem-content").value = "";
      await loadMemoryModal();
      setStatus("Memory saved");
    } catch (err) {
      setStatus(`Save memory failed: ${err.message}`);
    }
  }

  async function deleteMemory(id) {
    try {
      await apiJson(`/api/agent/memories/${encodeURIComponent(id)}`, { method: "DELETE" });
      await loadMemoryModal();
    } catch (err) {
      setStatus(`Delete memory failed: ${err.message}`);
    }
  }

  function renderRagSources(hits) {
    if (!Array.isArray(hits) || !hits.length) return;
    el.ragSources.classList.remove("hidden");
    el.ragSourcesSummary.textContent =
      state.lang === "en"
        ? `Retrieved Evidence (${hits.length} passages)`
        : `检索证据来源（共 ${hits.length} 条）`;
    el.ragSourcesList.innerHTML = hits
      .map((h) => {
        const cite = escapeHtml(h.citation || "");
        const ticker = h.ticker ? `[${escapeHtml(h.ticker)}] ` : "";
        const title = escapeHtml(h.title || "Untitled");
        const titleHtml = h.url && /^https?:\/\//i.test(h.url)
          ? `<a href="${escapeHtml(h.url)}" target="_blank" rel="noopener noreferrer">${title}</a>`
          : title;
        const score = h.rerank_score != null ? `rerank:${Number(h.rerank_score).toFixed(3)}` : `score:${Number(h.score || 0).toFixed(3)}`;
        const pub = h.published_at ? ` · ${formatShortTime(h.published_at)}` : "";
        const snippet = escapeHtml(String(h.text || "").slice(0, 220));
        return `
          <div class="rag-card">
            <div class="rag-card-head">
              <span class="rag-card-title">${cite} ${ticker}${titleHtml}</span>
              <span class="rag-card-meta">${escapeHtml(h.source || "")}${pub} · ${score}</span>
            </div>
            ${snippet ? `<div class="rag-card-snippet">${snippet}</div>` : ""}
          </div>`;
      })
      .join("");
  }

  function upsertTraceChip(key, label, status = "running") {
    el.agentTrace.classList.remove("hidden");
    let chip = el.agentTrace.querySelector(`[data-trace-key="${CSS.escape(key)}"]`);
    if (!chip) {
      chip = document.createElement("span");
      chip.dataset.traceKey = key;
      el.agentTrace.appendChild(chip);
    }
    chip.className = `trace-chip ${status}`;
    chip.textContent = label;
  }

  async function refreshMetrics() {
    try {
      const m = await apiJson("/api/metrics");
      if (!m) return;
      const parts = [`Runs ${m.total_runs || 0}`];
      if (m.p95_latency_ms) parts.push(`P95 ${m.p95_latency_ms}ms`);
      if (m.critic_pass_rate != null) {
        parts.push(`Critic ${Math.round(m.critic_pass_rate * 100)}%`);
      }
      el.metricsPill.textContent = parts.join(" · ");
    } catch {
      /* ignore transient metrics fetch failures */
    }
  }

  let obsActiveTab = "runs";
  async function loadObservabilityTab(tab) {
    obsActiveTab = tab || obsActiveTab;
    document.querySelectorAll(".obs-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === obsActiveTab);
    });
    el.obsContent.innerHTML = `<div class="obs-row">Loading…</div>`;
    try {
      const [metrics, ragStats] = await Promise.all([
        apiJson("/api/metrics"),
        apiJson("/api/rag/stats"),
      ]);
      el.obsSummary.innerHTML = [
        `<span>Runs: ${metrics.total_runs}</span>`,
        `<span>Avg: ${metrics.avg_latency_ms}ms</span>`,
        `<span>P95: ${metrics.p95_latency_ms}ms</span>`,
        `<span>Snapshots: ${metrics.persisted_snapshots}</span>`,
        `<span>RAG Chunks: ${ragStats.retriever.chunk_count} (${ragStats.retriever.vector_backend}/${ragStats.retriever.embedder_device})</span>`,
        `<span>Cache Hit: ${Math.round((ragStats.semantic_cache.hit_rate || 0) * 100)}%</span>`,
      ].join("");

      if (obsActiveTab === "runs") {
        const data = await apiJson("/api/runs?limit=30");
        const runs = data.runs || [];
        el.obsContent.innerHTML = runs.length
          ? runs
              .map(
                (r) => `
              <div class="obs-row">
                <div class="obs-row-top">
                  <span>#${r.id} · ${escapeHtml(r.mode)}${r.intent ? "/" + escapeHtml(r.intent) : ""} · ${r.latency_ms}ms${r.critic_passed != null ? " · Critic:" + (r.critic_passed ? "PASS" : "WARN") : ""}</span>
                  <span>${escapeHtml(formatShortTime(r.created_at))}</span>
                </div>
                <div class="obs-row-body"><strong>Q:</strong> ${escapeHtml(r.question)}\n${escapeHtml(String(r.final_answer || r.error || "").slice(0, 260))}</div>
              </div>`
              )
              .join("")
          : `<div class="obs-row">No runs recorded yet.</div>`;
      } else if (obsActiveTab === "alerts") {
        const data = await apiJson("/api/alerts/history?limit=50");
        const alerts = data.alerts || [];
        el.obsContent.innerHTML = alerts.length
          ? alerts
              .map(
                (a) => `
              <div class="obs-row">
                <div class="obs-row-top">
                  <span>[${escapeHtml(a.severity)}] ${escapeHtml(a.ticker || "GLOBAL")} · ${escapeHtml(a.event_type)}</span>
                  <span>${escapeHtml(formatShortTime(a.created_at))}</span>
                </div>
                <div class="obs-row-body"><strong>${escapeHtml(a.title)}</strong> — ${escapeHtml(a.message)}</div>
              </div>`
              )
              .join("")
          : `<div class="obs-row">No alert history recorded yet.</div>`;
      } else {
        el.obsContent.innerHTML = `
          <div class="obs-row">
            <div class="obs-row-top"><span>Hybrid Retriever</span><span>${escapeHtml(ragStats.retriever.vector_backend)}</span></div>
            <div class="obs-row-body">${escapeHtml(JSON.stringify(ragStats.retriever, null, 2))}</div>
          </div>
          <div class="obs-row">
            <div class="obs-row-top"><span>Semantic Cache</span><span>TTL ${ragStats.semantic_cache.ttl_seconds}s</span></div>
            <div class="obs-row-body">${escapeHtml(JSON.stringify(ragStats.semantic_cache, null, 2))}</div>
          </div>`;
      }
    } catch (err) {
      el.obsContent.innerHTML = `<div class="obs-row">Failed to load: ${escapeHtml(err.message)}</div>`;
    }
  }

  function corrBgColor(v) {
    const n = Number(v);
    if (Number.isNaN(n)) return "transparent";
    const alpha = Math.min(0.65, Math.abs(n) * 0.65);
    return n >= 0 ? `rgba(248, 81, 73, ${alpha.toFixed(2)})` : `rgba(56, 139, 253, ${alpha.toFixed(2)})`;
  }

  async function runRiskSimulation(useBrokerWeights = false) {
    setBusy(true);
    setStatus(t("risk_running"));
    el.riskModal.classList.remove("hidden");
    el.riskSummary.innerHTML = `<span>${escapeHtml(t("risk_running"))}</span>`;
    el.riskContent.innerHTML = `<div class="obs-row"><span class="spinner"></span> ${escapeHtml(t("risk_running"))}</div>`;

    try {
      const focusList = Array.from(state.focusSet);
      const body = useBrokerWeights
        ? {
            use_broker_weights: true,
            model: "garch_t",
            period: "1y",
            n_paths: 100000,
            horizon_days: 252,
            backend: "auto",
          }
        : {
            tickers: focusList.length >= 2 ? focusList : null,
            model: "garch_t",
            period: "1y",
            n_paths: 100000,
            horizon_days: 252,
            backend: "auto",
          };
      const data = await apiJson("/api/quant/risk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      const mc = data.monte_carlo;
      const ef = data.efficient_frontier;
      const corr = data.correlation;
      const assets = data.asset_metrics || {};
      const nb = data.normal_baseline || {};
      const garch = data.garch_calibration || {};
      const rcRows = data.risk_contributions || [];
      const stressRows = data.stress_tests || [];

      el.riskSummary.innerHTML = [
        `<span>Model: GARCH(1,1)+Student-t (ν=${garch.student_df ?? "--"})</span>`,
        `<span>Weights: ${escapeHtml(data.weight_source || "equal")}</span>`,
        `<span>Backend: ${escapeHtml(mc.backend_used)} (${escapeHtml(mc.device_name)})</span>`,
        `<span>Paths: ${mc.n_paths.toLocaleString()} × ${mc.horizon_days}d</span>`,
        `<span>MC: ${mc.elapsed_ms}ms</span>`,
        mc.peak_vram_mb ? `<span>Peak VRAM: ${mc.peak_vram_mb}MB</span>` : "",
      ]
        .filter(Boolean)
        .join("");

      const tailGapHtml = nb.cvar_95_pct != null
        ? `<div class="obs-row">
            <div class="obs-row-top"><span>Fat-Tail & Dynamic Volatility Diagnostics (GARCH-t vs Normal GBM)</span><span>Persistence α+β = ${garch.persistence ?? "--"} · Kurtosis = ${garch.avg_excess_kurtosis ?? "--"}</span></div>
            <div class="obs-row-body">Normal GBM VaR(95%) <strong>-${nb.var_95_pct}%</strong> / CVaR(95%) <strong>-${nb.cvar_95_pct}%</strong> / VaR(99%) <strong>-${nb.var_99_pct}%</strong>
→ Student-t GARCH(1,1) captures <strong>${nb.cvar_gap_pp >= 0 ? "+" : ""}${nb.cvar_gap_pp} pp</strong> additional tail CVaR(95%) and <strong>${nb.var99_gap_pp >= 0 ? "+" : ""}${nb.var99_gap_pp} pp</strong> VaR(99%) risk vs naive normal assumption.</div>
          </div>`
        : "";

      const rcHtml = rcRows.length
        ? `<div class="obs-row">
            <div class="obs-row-top"><span>Euler Risk Attribution (Capital Weight % vs Volatility & Tail CVaR Risk Contribution %)</span><span>Σ Risk Contrib = 100%</span></div>
            <div class="heatmap-wrap"><table class="heatmap-table"><thead><tr><th>Ticker</th><th>Capital Wt</th><th>Vol Risk Contrib</th><th>Risk/Wt Ratio</th><th>Tail CVaR Contrib</th><th>Standalone Vol</th></tr></thead><tbody>${rcRows
              .map(
                (r) =>
                  `<tr><th>${escapeHtml(r.ticker)}</th><td>${r.weight_pct}%</td><td class="${r.risk_over_weight_ratio >= 1.3 ? "down" : ""}">${r.risk_contrib_pct}%</td><td>${r.risk_over_weight_ratio}x</td><td>${r.cvar_contrib_pct != null ? r.cvar_contrib_pct + "%" : "--"}</td><td>${r.standalone_vol_pct}%</td></tr>`
              )
              .join("")}</tbody></table></div>
          </div>`
        : "";

      const stressHtml = stressRows.length
        ? `<div class="obs-row">
            <div class="obs-row-top"><span>Historical & Regime Crisis Stress Testing</span><span>Applied to Current Portfolio Weights</span></div>
            <div class="risk-grid">${stressRows
              .map(
                (s) =>
                  `<div class="risk-kpi"><div class="risk-kpi-label">${escapeHtml(state.lang === "en" ? s.name_en : s.name)} (${escapeHtml(s.horizon)})</div><div class="risk-kpi-val neg">${s.portfolio_impact_pct}%</div></div>`
              )
              .join("")}</div>
          </div>`
        : "";

      const kpisHtml = `
        <div class="risk-grid">
          <div class="risk-kpi"><div class="risk-kpi-label">Expected 1Y Return</div><div class="risk-kpi-val ${mc.expected_return_pct >= 0 ? "pos" : "neg"}">${mc.expected_return_pct >= 0 ? "+" : ""}${mc.expected_return_pct}%</div></div>
          <div class="risk-kpi"><div class="risk-kpi-label">VaR (95%)</div><div class="risk-kpi-val neg">-${mc.var_95_pct}%</div></div>
          <div class="risk-kpi"><div class="risk-kpi-label">CVaR / ES (95%)</div><div class="risk-kpi-val neg">-${mc.cvar_95_pct}%</div></div>
          <div class="risk-kpi"><div class="risk-kpi-label">VaR (99%)</div><div class="risk-kpi-val neg">-${mc.var_99_pct}%</div></div>
          <div class="risk-kpi"><div class="risk-kpi-label">P95 Max Drawdown</div><div class="risk-kpi-val neg">${mc.p95_max_drawdown_pct}%</div></div>
          <div class="risk-kpi"><div class="risk-kpi-label">Loss Probability</div><div class="risk-kpi-val">${mc.prob_loss_pct}%</div></div>
        </div>`;

      const fmtWeights = (obj) =>
        Object.entries(obj || {})
          .sort((a, b) => b[1] - a[1])
          .map(([k, v]) => `${escapeHtml(k)} ${(Number(v) * 100).toFixed(1)}%`)
          .join(" · ");

      const fmtDelta = (obj) =>
        Object.entries(obj || {})
          .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
          .map(([k, v]) => `${escapeHtml(k)} ${v >= 0 ? "+" : ""}${(Number(v) * 100).toFixed(1)}%`)
          .join(" · ");

      const efHtml = `
        <div class="obs-row">
          <div class="obs-row-top"><span>Efficient Frontier (50,000 random portfolios)</span><span>${escapeHtml(ef.backend_used)}</span></div>
          <div class="obs-row-body"><strong>Current (${escapeHtml(data.weight_source || "equal")})</strong>: ${fmtWeights(data.current_weights)}
<strong>Max Sharpe (${ef.max_sharpe.sharpe_ratio})</strong> — Ret ${ef.max_sharpe.annual_return_pct}% / Vol ${ef.max_sharpe.annual_volatility_pct}%
  Target: ${fmtWeights(ef.max_sharpe.weights)}
  Rebalance Δ: ${fmtDelta(data.rebalance_delta_to_max_sharpe)}
<strong>Min Volatility (${ef.min_volatility.annual_volatility_pct}%)</strong> — Ret ${ef.min_volatility.annual_return_pct}% / Sharpe ${ef.min_volatility.sharpe_ratio}
  Target: ${fmtWeights(ef.min_volatility.weights)}</div>
        </div>`;

      const corrHead = `<tr><th>Corr</th>${(corr.tickers || []).map((tk) => `<th>${escapeHtml(tk)}</th>`).join("")}</tr>`;
      const corrBody = (corr.tickers || [])
        .map((tk, i) => {
          const row = (corr.matrix[i] || [])
            .map((val) => `<td style="background:${corrBgColor(val)}">${Number(val).toFixed(2)}</td>`)
            .join("");
          return `<tr><th>${escapeHtml(tk)}</th>${row}</tr>`;
        })
        .join("");
      const heatmapHtml = `
        <div class="obs-row">
          <div class="obs-row-top"><span>Empirical Log-Return Correlation Matrix (${corr.trading_days} trading days)</span><span>Red = High Corr / Blue = Hedge</span></div>
          <div class="heatmap-wrap"><table class="heatmap-table"><thead>${corrHead}</thead><tbody>${corrBody}</tbody></table></div>
        </div>`;

      const assetRows = Object.entries(assets)
        .map(
          ([tk, m]) =>
            `<tr><th>${escapeHtml(tk)}</th><td>${m.annual_return_pct}%</td><td>${m.annual_volatility_pct}%</td><td>${m.sharpe_ratio}</td><td>${m.max_drawdown_pct}%</td><td>${m.rsi_14 ?? "--"}</td></tr>`
        )
        .join("");
      const metricsHtml = `
        <div class="obs-row">
          <div class="obs-row-top"><span>Asset Risk & Momentum Metrics</span><span>Period: ${escapeHtml(data.period)}</span></div>
          <div class="heatmap-wrap"><table class="heatmap-table"><thead><tr><th>Ticker</th><th>Ann Ret</th><th>Ann Vol</th><th>Sharpe</th><th>Max DD</th><th>RSI(14)</th></tr></thead><tbody>${assetRows}</tbody></table></div>
        </div>`;

      el.riskContent.innerHTML = kpisHtml + tailGapHtml + rcHtml + stressHtml + efHtml + heatmapHtml + metricsHtml;
      setStatus(`${t("risk_done")} (${mc.backend_used} · ${mc.elapsed_ms}ms)`);
    } catch (err) {
      el.riskContent.innerHTML = `<div class="obs-row">${escapeHtml(t("risk_fail"))}: ${escapeHtml(err.message)}</div>`;
      setStatus(`${t("risk_fail")}: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function loadT212Modal() {
    el.t212Modal.classList.remove("hidden");
    el.t212Content.innerHTML = `<div class="obs-row">Loading…</div>`;
    try {
      const data = await apiJson("/api/broker/t212/portfolio");
      const acct = data.account;
      const positions = data.positions || [];
      const envSel = $("t212-env");
      if (envSel && data.env) envSel.value = data.env;

      el.t212Summary.innerHTML = [
        `<span>Env: ${escapeHtml(data.env || "demo").toUpperCase()}</span>`,
        `<span>API Key: ${data.configured ? "Configured ✓" : "Not configured"}</span>`,
        `<span>Positions: ${positions.length}</span>`,
        data.synced_at ? `<span>Synced: ${escapeHtml(formatShortTime(data.synced_at))}</span>` : "",
      ]
        .filter(Boolean)
        .join("");

      if (!data.configured && !positions.length) {
        el.t212Content.innerHTML = `
          <div class="obs-row">
            <div class="obs-row-top"><span>Setup Guide (Read-Only)</span><span>.env</span></div>
            <div class="obs-row-body">1. Copy <strong>F:\\fundpilot\\.env.example</strong> → <strong>F:\\fundpilot\\.env</strong>
2. In Trading 212 App: Settings → API (Beta) → Generate key (grant <strong>Read-Only</strong>: Account/Portfolio/History; do NOT enable Orders).
3. Set <strong>TRADING212_ENV=demo</strong> (or <strong>live</strong>), <strong>TRADING212_API_KEY</strong>, and <strong>TRADING212_API_SECRET</strong>, then restart FundPilot and click Sync Now.</div>
          </div>`;
        return;
      }

      const acctHtml = acct
        ? `<div class="risk-grid">
            <div class="risk-kpi"><div class="risk-kpi-label">Total Equity (${escapeHtml(acct.currency)})</div><div class="risk-kpi-val">${acct.total}</div></div>
            <div class="risk-kpi"><div class="risk-kpi-label">Invested</div><div class="risk-kpi-val">${acct.invested}</div></div>
            <div class="risk-kpi"><div class="risk-kpi-label">Free Cash</div><div class="risk-kpi-val">${acct.free}</div></div>
            <div class="risk-kpi"><div class="risk-kpi-label">Unrealized P/L</div><div class="risk-kpi-val ${acct.ppl >= 0 ? "pos" : "neg"}">${acct.ppl >= 0 ? "+" : ""}${acct.ppl}</div></div>
          </div>`
        : "";

      const posRows = positions
        .map(
          (p) =>
            `<tr><th>${escapeHtml(p.ticker)}</th><td>${escapeHtml(p.t212_ticker)}</td><td>${p.quantity}</td><td>${p.avg_price}</td><td>${p.current_price}</td><td>${p.market_value}</td><td>${(p.weight * 100).toFixed(1)}%</td><td class="${p.ppl >= 0 ? "up" : "down"}">${p.ppl >= 0 ? "+" : ""}${p.ppl} (${p.pnl_pct >= 0 ? "+" : ""}${p.pnl_pct}%)</td></tr>`
        )
        .join("");

      el.t212Content.innerHTML =
        acctHtml +
        (positions.length
          ? `<div class="obs-row"><div class="heatmap-wrap"><table class="heatmap-table"><thead><tr><th>Ticker</th><th>T212 ID</th><th>Qty</th><th>Avg</th><th>Price</th><th>Value</th><th>Weight</th><th>P/L</th></tr></thead><tbody>${posRows}</tbody></table></div></div>`
          : `<div class="obs-row">API Key configured. Click <strong>Sync Now</strong> to pull your Trading 212 positions.</div>`);
    } catch (err) {
      el.t212Content.innerHTML = `<div class="obs-row">Error: ${escapeHtml(err.message)}</div>`;
    }
  }

  async function saveAndSyncT212() {
    const env = $("t212-env").value || "demo";
    const apiKey = $("t212-key").value.trim();
    const apiSecret = $("t212-secret").value.trim();
    if (!apiKey) {
      setStatus("Please paste your Trading 212 API Key first");
      return;
    }
    setBusy(true);
    try {
      await apiJson("/api/broker/t212/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ env, api_key: apiKey, api_secret: apiSecret }),
      });
      // Clear password inputs immediately after saving to local .env
      $("t212-key").value = "";
      $("t212-secret").value = "";
      await syncT212Now();
    } catch (err) {
      setStatus(`${t("t212_sync_fail")}: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function syncT212Now() {
    setBusy(true);
    setStatus(t("t212_syncing"));
    try {
      const data = await apiJson("/api/broker/t212/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sync_watchlist: true, pin_to_focus: true }),
      });
      setStatus(`${t("t212_sync_done")}: ${data.saved_positions} positions (${data.env})`);
      await fetchFocusTickers();
      await loadT212Modal();
    } catch (err) {
      setStatus(`${t("t212_sync_fail")}: ${err.message}`);
      el.t212Content.innerHTML = `<div class="obs-row">${escapeHtml(t("t212_sync_fail"))}: ${escapeHtml(err.message)}</div>`;
    } finally {
      setBusy(false);
    }
  }

  async function runDeepRiskScan() {
    // Switch to Autonomous v3 mode automatically
    state.askMode = "agent_v3";
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === "agent_v3");
    });
    const tickers = state.focusSet.size
      ? Array.from(state.focusSet).join(", ")
      : "synced Trading 212 holdings / watchlist";
    el.questionInput.value = t("deep_scan_prompt", { tickers });
    await askAI();
  }

  async function handleFilingFileUpload(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    event.target.value = "";

    setBusy(true);
    setStatus(`Uploading ${file.name}…`);
    try {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let binary = "";
      for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
      const contentB64 = btoa(binary);

      const data = await apiJson("/api/filings/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: file.name,
          content_b64: contentB64,
          ticker: state.selectedTicker || null,
          index_to_rag: true,
        }),
      });
      setStatus(`Uploaded ${data.filename} (${data.page_count}p, ${data.chunks_indexed} chunks indexed)`);

      // Pre-fill autonomous v3 filing analysis prompt & trigger immediately
      state.askMode = "agent_v3";
      document.querySelectorAll(".mode-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.mode === "agent_v3");
      });
      el.questionInput.value = t("filing_prompt", { filename: data.filename });
      setBusy(false);
      await askAI();
    } catch (err) {
      setStatus(`Upload failed: ${err.message}`);
      setBusy(false);
    }
  }

  async function ingestRag() {
    setBusy(true);
    setStatus(t("rag_ingesting"));
    try {
      const data = await apiJson("/api/rag/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_news: true, per_ticker: 3, save_index: true }),
      });
      setStatus(
        `${t("rag_ingest_done")}: ${data.documents_indexed} docs / ${data.chunks_indexed} chunks (${data.stats.vector_backend})`
      );
      refreshMetrics();
    } catch (err) {
      setStatus(`${t("rag_ingest_fail")}: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  function setAi(text, statusKey, dotClass = "done", badgeText = "") {
    el.aiOutput.textContent = text;
    el.aiStatus.textContent = t(statusKey);
    el.aiDot.className = `ai-dot ${dotClass}`;
    setAiBadge(badgeText);
    state.aiHasContent = true;
  }

  function setBusy(busy) {
    ["btn-ask", "btn-inspect", "btn-refresh", "btn-recommend", "btn-risk-sim", "btn-t212", "btn-focus-ask", "btn-rag-ingest", "btn-q1", "btn-q2"].forEach((id) => {
      const btn = $(id);
      if (btn) btn.disabled = busy;
    });
  }

  function fmtPrice(v) {
    const n = Number.parseFloat(v);
    return Number.isNaN(n) ? "--" : n.toFixed(4);
  }

  function fmtChange(v) {
    const n = Number.parseFloat(v);
    if (Number.isNaN(n)) return "--";
    return `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`;
  }

  function changeClass(v) {
    const n = Number.parseFloat(v);
    if (Number.isNaN(n) || Math.abs(n) < 0.05) return "flat";
    return n > 0 ? "up" : "down";
  }

  function formatShortTime(ts) {
    if (!ts) return "--";
    return String(ts).replace("T", " ").replace("+00:00", "Z");
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  /* ── i18n Rendering ──────────────────────────────────────────────────── */
  function applyLang() {
    el.btnFocusOnly = $("btn-focus-only");
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      node.textContent = t(node.getAttribute("data-i18n"));
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
      node.placeholder = t(node.getAttribute("data-i18n-placeholder"));
    });
    el.langBtn.textContent = t("lang_btn");
    if (!state.aiHasContent) {
      el.aiOutput.textContent = t("ai_initial");
    }
    updateMonitorUI(state.lastMonitor);
    if (state.lastSnapshot && state.lastSnapshot.polled_at) {
      el.snapshotMeta.textContent = t("snapshot_label", {
        t: formatShortTime(state.lastSnapshot.polled_at),
      });
    }
  }

  function updateMonitorUI(mon) {
    state.lastMonitor = mon || state.lastMonitor;
    const txt = state.lastMonitor.running
      ? t("monitor_running", { pid: state.lastMonitor.pid })
      : state.lastMonitor.status === "not_started"
        ? t("monitor_not_started")
        : state.lastMonitor.status === "stopped"
          ? t("monitor_stopped")
          : t("monitor_exited");
    el.monitorText.textContent = txt;
    el.monitorCtrl.textContent = txt;
    el.monitorDot.className = "dot" + (state.lastMonitor.running ? " running" : "");
  }

  /* ── TradingView Chart ───────────────────────────────────────────────── */
  let chart = null;
  let candleSeries = null;

  function initChart() {
    if (typeof LightweightCharts === "undefined") return;
    if (chart) {
      chart.remove();
      chart = null;
    }

    chart = LightweightCharts.createChart(el.chartContainer, {
      layout: {
        background: { type: "solid", color: "#161b22" },
        textColor: "#8b949e",
      },
      grid: {
        vertLines: { color: "#21262d" },
        horzLines: { color: "#21262d" },
      },
      crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
      rightPriceScale: { borderColor: "#30363d" },
      timeScale: {
        borderColor: "#30363d",
        timeVisible: true,
        secondsVisible: false,
      },
      width: el.chartContainer.clientWidth,
      height: el.chartContainer.clientHeight,
    });

    candleSeries = chart.addCandlestickSeries({
      upColor: "#3fb950",
      downColor: "#f85149",
      borderUpColor: "#3fb950",
      borderDownColor: "#f85149",
      wickUpColor: "#3fb950",
      wickDownColor: "#f85149",
    });

    new ResizeObserver(() => {
      if (chart) {
        chart.applyOptions({
          width: el.chartContainer.clientWidth,
          height: el.chartContainer.clientHeight,
        });
      }
    }).observe(el.chartContainer);
  }

  async function loadInlineChart(ticker, period) {
    if (!ticker) return;
    const chosenPeriod = period || state.currentPeriod;

    el.chartTickerLabel.textContent = `${ticker}  ${chosenPeriod.toUpperCase()}`;
    el.chartPlaceholder.style.display = "none";
    el.chartLoading.classList.add("active");
    setStatus(t("chart_loading"));

    try {
      const data = await apiJson(
        `/api/history/${encodeURIComponent(ticker)}?period=${encodeURIComponent(chosenPeriod)}`
      );
      const bars = data.bars || [];
      if (!bars.length) throw new Error("no data");

      if (!chart) initChart();
      if (candleSeries) {
        candleSeries.setData(bars);
        chart.timeScale().fitContent();
      }
      const label = data.symbol && data.symbol !== ticker ? `${ticker} (${data.symbol})` : ticker;
      el.chartTickerLabel.textContent = `${label}  ${chosenPeriod.toUpperCase()}`;
      setStatus(`${t("chart_done")}: ${ticker} ${chosenPeriod}`);
    } catch (err) {
      el.chartPlaceholder.style.display = "flex";
      setStatus(`${t("chart_fail")}: ${err.message}`);
    } finally {
      el.chartLoading.classList.remove("active");
    }
  }

  /* ── Market Data Table & Alerts ──────────────────────────────────────── */
  function alertRowClass(level) {
    if (level === "critical") return "row-critical";
    if (level === "warning") return "row-warning";
    if (level === "info") return "row-info";
    if (level === "up") return "row-up";
    return "";
  }

  function applyRowHighlights() {
    el.tableBody.querySelectorAll("tr[data-ticker]").forEach((tr) => {
      const ticker = tr.dataset.ticker;
      const alert = state.alertsByTicker[ticker];
      tr.className = [
        state.selectedTicker === ticker ? "selected" : "",
        state.focusSet.has(ticker) ? "row-focused" : "",
        alertRowClass(alert),
      ]
        .filter(Boolean)
        .join(" ");
    });
  }

  async function fetchFocusTickers() {
    try {
      const data = await apiJson("/api/focus");
      state.focusSet = new Set((data.tickers || []).map((x) => String(x).toUpperCase()));
      updateFocusChipLabel();
      if (state.lastSnapshot) renderTable(state.lastSnapshot);
    } catch {
      /* ignore transient focus fetch failures */
    }
  }

  function updateFocusChipLabel() {
    const btn = $("btn-focus-only");
    if (!btn) return;
    const n = state.focusSet.size;
    btn.textContent = n > 0 ? `${t("focus_only")} (${n})` : t("focus_only");
    btn.classList.toggle("active", state.focusOnly);
  }

  async function toggleFocus(ticker) {
    try {
      const data = await apiJson(`/api/focus/${encodeURIComponent(ticker)}/toggle`, {
        method: "POST",
      });
      state.focusSet = new Set((data.tickers || []).map((x) => String(x).toUpperCase()));
      updateFocusChipLabel();
      if (state.lastSnapshot) renderTable(state.lastSnapshot);
      setStatus(
        data.focused ? `★ ${ticker} added to focus list` : `☆ ${ticker} removed from focus list`
      );
    } catch (err) {
      setStatus(`Focus update failed: ${err.message}`);
    }
  }

  function renderTable(snapshot) {
    if (!snapshot || !snapshot.data) return;
    state.lastSnapshot = snapshot;

    const polledAt = formatShortTime(snapshot.polled_at);
    el.snapshotMeta.textContent = t("snapshot_label", { t: polledAt });
    el.refreshTime.textContent = polledAt;

    const filter = state.filterText.trim().toUpperCase();
    const rows = Object.entries(snapshot.data)
      .filter(([ticker]) => {
        if (state.focusOnly && !state.focusSet.has(ticker.toUpperCase())) return false;
        return !filter || ticker.toUpperCase().includes(filter);
      })
      .map(([ticker, item]) => ({
        ticker,
        focused: state.focusSet.has(ticker.toUpperCase()),
        latest: item.latest_price,
        prev: item.previous_close,
        change: item.daily_change_pct,
        ts: formatShortTime(item.timestamp),
        cls: changeClass(item.daily_change_pct),
      }))
      .sort((a, b) => {
        if (a.focused !== b.focused) return a.focused ? -1 : 1;
        return a.ticker.localeCompare(b.ticker);
      });

    el.tableBody.innerHTML = rows
      .map((row) => {
        const alert = state.alertsByTicker[row.ticker];
        const dot = alert ? `<span class="alert-dot ${escapeHtml(alert)}"></span>` : "";
        const rowCls = [
          state.selectedTicker === row.ticker ? "selected" : "",
          row.focused ? "row-focused" : "",
          alertRowClass(alert),
        ]
          .filter(Boolean)
          .join(" ");
        const safeTicker = escapeHtml(row.ticker);
        const starCls = row.focused ? "star-btn active" : "star-btn";
        const starChar = row.focused ? "★" : "☆";
        return `
          <tr data-ticker="${safeTicker}" class="${rowCls}">
            <td class="col-star"><button type="button" class="${starCls}" data-star="${safeTicker}" title="Toggle focus">${starChar}</button></td>
            <td>${safeTicker}${dot}</td>
            <td class="${row.cls}">${fmtPrice(row.latest)}</td>
            <td class="flat">${fmtPrice(row.prev)}</td>
            <td><span class="change-chip ${row.cls}">${fmtChange(row.change)}</span></td>
            <td class="flat ts-cell">${escapeHtml(row.ts)}</td>
          </tr>`;
      })
      .join("");
  }

  async function fetchAlerts() {
    try {
      const data = await apiJson("/api/alerts");
      const events = data.events || [];
      const nextAlerts = {};
      const sevOrder = { critical: 0, warning: 1, info: 2 };

      for (const ev of events) {
        const ticker = ev.ticker;
        if (!ticker || ticker === "WATCHLIST") continue;
        const sev = String(ev.severity || "info").toLowerCase();
        const normalized = ["critical", "danger", "strong"].includes(sev)
          ? "critical"
          : ["high", "warning", "medium"].includes(sev)
            ? "warning"
            : "info";
        const existing = nextAlerts[ticker];
        if (!existing || sevOrder[normalized] < sevOrder[existing]) {
          nextAlerts[ticker] = normalized;
        }
      }

      state.alertsByTicker = nextAlerts;
      applyRowHighlights();
    } catch {
      /* ignore transient alert polling errors */
    }
  }

  /* ── WebSocket (Incremental Tick + Heartbeat + Backoff) ──────────────── */
  function connectWS() {
    const protocol = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${protocol}://${location.host}/ws`);

    ws.onopen = () => {
      state.wsRetryMs = 1500;
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "tick") {
          if (msg.snapshot && msg.snapshot.data) {
            renderTable(msg.snapshot);
          }
          if (msg.monitor) {
            updateMonitorUI(msg.monitor);
          }
        }
      } catch {
        /* ignore malformed messages */
      }
    };

    ws.onclose = () => {
      setTimeout(connectWS, state.wsRetryMs);
      state.wsRetryMs = Math.min(state.wsRetryMs * 1.5, 10000);
    };
  }

  /* ── AI & Monitor Actions (SSE Streaming) ────────────────────────────── */
  async function askAI() {
    const question = el.questionInput.value.trim();
    if (!question) return;

    if (state.askMode === "agent_v3") {
      await askAutonomousV3(question);
      return;
    }

    setBusy(true);
    clearTrace();
    el.aiDot.className = "ai-dot busy";
    el.aiStatus.textContent = t("asking");
    el.aiOutput.textContent = "";
    setAiBadge(state.askMode === "agent" ? "3-Layer SSE" : "Router SSE");
    setStatus(t("asking"));

    let streamedText = "";
    let currentAttempt = 1;
    let finalPayload = null;

    try {
      const res = await fetch("/api/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, lang: state.lang, mode: state.askMode }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const line = frame.trim();
          if (!line.startsWith("data:")) continue;
          let ev;
          try {
            ev = JSON.parse(line.slice(5).trim());
          } catch {
            continue;
          }

          if (ev.type === "cache_hit") {
            upsertTraceChip("cache", `Cache HIT (${Math.round((ev.similarity || 1) * 100)}%)`, "done");
          } else if (ev.type === "route") {
            upsertTraceChip("route", `intent:${ev.intent}`, "done");
          } else if (ev.type === "rag_hits") {
            upsertTraceChip(`rag-${ev.id}`, `RAG ${ev.count} hits`, "done");
            renderRagSources(ev.hits);
          } else if (ev.type === "plan_start") {
            upsertTraceChip("plan", "Planner…", "running");
          } else if (ev.type === "plan") {
            const layers = Array.isArray(ev.layers) ? ev.layers.length : 1;
            upsertTraceChip("plan", `Plan ${(ev.plan || []).length}t/${layers}L`, "done");
          } else if (ev.type === "subtask_start") {
            upsertTraceChip(`sub-${ev.id}`, `[${ev.id}] ${ev.tool}…`, "running");
          } else if (ev.type === "subtask_done") {
            upsertTraceChip(`sub-${ev.id}`, `[${ev.id}] ${ev.tool} ${ev.duration_ms}ms`, "done");
          } else if (ev.type === "synth_start") {
            if (ev.attempt && ev.attempt !== currentAttempt) {
              currentAttempt = ev.attempt;
              streamedText = "";
              el.aiOutput.textContent = "";
            }
            upsertTraceChip("synth", `Synthesize #${ev.attempt || 1}…`, "running");
          } else if (ev.type === "synth_done") {
            upsertTraceChip("synth", `Synthesize ${ev.duration_ms}ms`, "done");
          } else if (ev.type === "token") {
            streamedText += ev.delta || "";
            el.aiOutput.textContent = streamedText;
            state.aiHasContent = true;
          } else if (ev.type === "critic") {
            upsertTraceChip(
              `critic-${ev.attempt}`,
              ev.valid ? `Critic #${ev.attempt} PASS` : `Critic #${ev.attempt} RETRY`,
              ev.valid ? "done" : "warn"
            );
          } else if (ev.type === "error") {
            throw new Error(ev.message || "stream error");
          } else if (ev.type === "done") {
            finalPayload = ev;
          }
        }
      }

      if (finalPayload) {
        let badge = "";
        let output = finalPayload.ai_text || streamedText || "(no response)";
        if (finalPayload.mode === "agent") {
          const passed = finalPayload.critic_passed ? "PASS" : "WARN";
          badge = `Agent · ${finalPayload.attempts || 1}r · ${passed} · ${finalPayload.latency_ms}ms`;
        } else {
          badge = `intent:${finalPayload.intent || "ask"} · ${finalPayload.latency_ms}ms`;
        }
        setAi(output, "ask_done", "done", badge);
        if (finalPayload.rag_hits) renderRagSources(finalPayload.rag_hits);
        if (finalPayload.snapshot) renderTable(finalPayload.snapshot);
      } else {
        setAi(streamedText || "(no response)", "ask_done", "done");
      }

      setStatus(t("ask_done"));
      refreshMetrics();
    } catch (err) {
      setAi(`${t("ask_fail")}: ${err.message}`, "ask_fail", "error");
      setStatus(t("ask_fail"));
    } finally {
      setBusy(false);
    }
  }

  async function askAutonomousV3(question) {
    setBusy(true);
    clearTrace();
    el.aiDot.className = "ai-dot busy";
    el.aiStatus.textContent = t("asking");
    el.aiOutput.textContent = "";
    setAiBadge("Autonomous v3 SSE");
    setStatus(t("asking"));

    let finalPayload = null;
    try {
      const res = await fetch("/api/agent/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          lang: state.lang,
          thread_id: state.activeThreadId,
        }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const line = frame.trim();
          if (!line.startsWith("data:")) continue;
          let ev;
          try {
            ev = JSON.parse(line.slice(5).trim());
          } catch {
            continue;
          }

          if (ev.type === "memory_sync") {
            upsertTraceChip("mem", `Mem ${ev.recalled}↑/${ev.saved}+`, "done");
          } else if (ev.type === "agent_start" && ev.thread_id) {
            state.activeThreadId = ev.thread_id;
          } else if (ev.type === "reasoning_start") {
            upsertTraceChip(`r-${ev.step}`, `Step ${ev.step} Think…`, "running");
          } else if (ev.type === "reasoning_done") {
            const nCalls = (ev.tool_calls || []).length;
            upsertTraceChip(
              `r-${ev.step}`,
              nCalls ? `Step ${ev.step} → ${nCalls} tool(s)` : `Step ${ev.step} Draft`,
              "done"
            );
          } else if (ev.type === "tool_start") {
            upsertTraceChip(`t-${ev.step}-${ev.id}`, `${ev.tool}…`, "running");
          } else if (ev.type === "tool_done") {
            upsertTraceChip(
              `t-${ev.step}-${ev.id}`,
              `${ev.tool} ${ev.ok ? ev.duration_ms + "ms" : ev.error_type || "ERR"}`,
              ev.ok ? "done" : "warn"
            );
          } else if (ev.type === "rag_hits") {
            renderRagSources(ev.hits);
          } else if (ev.type === "critic") {
            upsertTraceChip(
              `c-${ev.step}`,
              ev.valid ? "Critic PASS" : "Critic REPLAN",
              ev.valid ? "done" : "warn"
            );
          } else if (ev.type === "approval_required") {
            upsertTraceChip("hitl", `⏸ HITL ${ev.approval.tool_name}`, "running");
            showHitlCard(ev.approval);
          } else if (ev.type === "error") {
            throw new Error(ev.message || "stream error");
          } else if (ev.type === "done") {
            finalPayload = ev;
          }
        }
      }

      if (finalPayload) {
        if (finalPayload.thread_id) state.activeThreadId = finalPayload.thread_id;
        const tok = finalPayload.usage ? finalPayload.usage.total_tokens : 0;
        const badge = `v3 · ${finalPayload.steps || 1}s · ${tok} tok · ${finalPayload.latency_ms}ms`;
        if (finalPayload.status === "waiting_approval") {
          setAi(
            state.lang === "en"
              ? "Paused for your approval before executing a state-mutating action."
              : "已暂停执行：该动作会修改系统状态，请在上方审批卡片确认参数后点击批准或拒绝。",
            "asking",
            "busy",
            badge
          );
          showHitlCard(finalPayload.pending_approval);
        } else {
          setAi(finalPayload.final_answer || "(no response)", "ask_done", "done", badge);
        }
        renderSpanWaterfall(finalPayload.spans, finalPayload.usage);
        if (finalPayload.rag_hits && finalPayload.rag_hits.length) {
          renderRagSources(finalPayload.rag_hits);
        }
      }

      await refreshThreads();
      setStatus(t("ask_done"));
      refreshMetrics();
    } catch (err) {
      setAi(`${t("ask_fail")}: ${err.message}`, "ask_fail", "error");
      setStatus(t("ask_fail"));
    } finally {
      setBusy(false);
    }
  }

  async function inspectAI() {
    setBusy(true);
    el.aiDot.className = "ai-dot busy";
    el.aiStatus.textContent = t("inspecting");
    el.aiOutput.textContent = t("inspecting");
    setAiBadge("");
    setStatus(t("inspecting"));

    try {
      const data = await apiJson("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lang: state.lang }),
      });
      setAi(data.ai_text, "inspect_done", "done", "inspect");
      if (data.snapshot) renderTable(data.snapshot);
      await fetchAlerts();
      setStatus(t("inspect_done"));
    } catch (err) {
      setAi(`${t("inspect_fail")}: ${err.message}`, "inspect_fail", "error");
      setStatus(t("inspect_fail"));
    } finally {
      setBusy(false);
    }
  }

  async function recommendAI() {
    setBusy(true);
    el.aiDot.className = "ai-dot busy";
    el.aiStatus.textContent = t("recommending");
    el.aiOutput.textContent = t("recommending");
    setAiBadge("");
    setStatus(t("recommending"));

    try {
      const data = await apiJson("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lang: state.lang }),
      });

      let out = "";
      if (data.ratings) {
        const sorted = Object.entries(data.ratings).sort((a, b) => b[1].score - a[1].score);
        out += `${t("ratings_header")}\n`;
        for (const [ticker, r] of sorted) {
          const snap = r.price_snapshot || {};
          const daily =
            snap.daily_change_pct != null
              ? `${snap.daily_change_pct >= 0 ? "+" : ""}${Number(snap.daily_change_pct).toFixed(2)}%`
              : "--";
          out += `  ${ticker.padEnd(8)} ${r.signal_label.padEnd(12)} ${t("ratings_score")}: ${String(r.score).padStart(3)}   ${t("ratings_daily")}: ${daily}\n`;
        }
        out += "\n";
      }
      out += data.ai_text || "(no response)";
      setAi(out, "recommend_done", "done", "signals");
      if (data.snapshot) renderTable(data.snapshot);
      setStatus(t("recommend_done"));
    } catch (err) {
      setAi(`${t("recommend_fail")}: ${err.message}`, "recommend_fail", "error");
      setStatus(t("recommend_fail"));
    } finally {
      setBusy(false);
    }
  }

  async function refreshData() {
    setBusy(true);
    setStatus(t("refreshing"));
    try {
      const snapshot = await apiJson("/api/refresh", { method: "POST" });
      renderTable(snapshot);
      await fetchAlerts();
      setStatus(`${t("refresh_done")} (${new Date().toLocaleTimeString()})`);
    } catch (err) {
      setStatus(`${t("refresh_fail")}: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function startMonitor() {
    try {
      const data = await apiJson("/api/monitor/start", { method: "POST" });
      updateMonitorUI(data);
      setStatus(data.ok ? t("start_ok") : t("monitor_already"));
    } catch (err) {
      setStatus(err.message);
    }
  }

  async function stopMonitor() {
    try {
      const data = await apiJson("/api/monitor/stop", { method: "POST" });
      if (data.ok) updateMonitorUI({ running: false, pid: null, status: "stopped" });
      setStatus(t("stop_ok"));
    } catch (err) {
      setStatus(err.message);
    }
  }

  /* ── Clock & Event Wiring ────────────────────────────────────────────── */
  function tickClock() {
    el.clock.textContent = new Date().toLocaleString("zh-CN", { hour12: false });
  }

  function wireEvents() {
    el.tableBody.addEventListener("click", (event) => {
      const starBtn = event.target.closest("button[data-star]");
      if (starBtn) {
        event.stopPropagation();
        toggleFocus(starBtn.dataset.star);
        return;
      }
      const row = event.target.closest("tr[data-ticker]");
      if (!row) return;
      state.selectedTicker = row.dataset.ticker;
      applyRowHighlights();
      loadInlineChart(state.selectedTicker, state.currentPeriod);
    });

    $("btn-focus-only").addEventListener("click", () => {
      state.focusOnly = !state.focusOnly;
      updateFocusChipLabel();
      if (state.lastSnapshot) renderTable(state.lastSnapshot);
    });

    $("btn-focus-ask").addEventListener("click", () => {
      if (!state.focusSet.size) {
        setStatus(t("focus_empty_hint"));
        return;
      }
      const tickers = Array.from(state.focusSet).join(", ");
      el.questionInput.value = t("focus_ask_template", { tickers });
      askAI();
    });

    el.tickerFilter.addEventListener("input", () => {
      state.filterText = el.tickerFilter.value;
      if (state.lastSnapshot) renderTable(state.lastSnapshot);
    });

    document.querySelectorAll(".btn-period").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".btn-period").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.currentPeriod = btn.dataset.period;
        if (state.selectedTicker) loadInlineChart(state.selectedTicker, state.currentPeriod);
      });
    });

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.askMode = btn.dataset.mode;
      });
    });

    $("btn-ask").addEventListener("click", askAI);
    el.threadSelect.addEventListener("change", () => loadThread(el.threadSelect.value));
    $("btn-new-thread").addEventListener("click", () => {
      el.threadSelect.value = "";
      loadThread("");
    });
    $("btn-hitl-approve").addEventListener("click", () => resolveHitlApproval("approve"));
    $("btn-hitl-reject").addEventListener("click", () => resolveHitlApproval("reject"));
    $("btn-memories").addEventListener("click", loadMemoryModal);
    $("memory-close").addEventListener("click", () => el.memoryModal.classList.add("hidden"));
    el.memoryModal.addEventListener("click", (event) => {
      if (event.target === el.memoryModal) el.memoryModal.classList.add("hidden");
    });
    $("btn-mem-add").addEventListener("click", addMemory);
    el.memoryContent.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-del-mem]");
      if (btn) deleteMemory(btn.dataset.delMem);
    });
    $("btn-inspect").addEventListener("click", inspectAI);
    $("btn-refresh").addEventListener("click", refreshData);
    $("btn-start").addEventListener("click", startMonitor);
    $("btn-stop").addEventListener("click", stopMonitor);
    $("btn-recommend").addEventListener("click", recommendAI);
    $("btn-risk-sim").addEventListener("click", () => runRiskSimulation(false));
    $("btn-t212").addEventListener("click", loadT212Modal);
    $("btn-t212-save").addEventListener("click", saveAndSyncT212);
    $("btn-t212-sync").addEventListener("click", syncT212Now);
    $("btn-t212-risk").addEventListener("click", () => {
      el.t212Modal.classList.add("hidden");
      runRiskSimulation(true);
    });
    $("t212-close").addEventListener("click", () => {
      el.t212Modal.classList.add("hidden");
    });
    el.t212Modal.addEventListener("click", (event) => {
      if (event.target === el.t212Modal) el.t212Modal.classList.add("hidden");
    });
    $("risk-close").addEventListener("click", () => {
      el.riskModal.classList.add("hidden");
    });
    el.riskModal.addEventListener("click", (event) => {
      if (event.target === el.riskModal) el.riskModal.classList.add("hidden");
    });
    $("btn-rag-ingest").addEventListener("click", ingestRag);
    $("btn-deep-scan").addEventListener("click", runDeepRiskScan);
    $("btn-upload-filing").addEventListener("click", () => $("filing-file-input").click());
    $("filing-file-input").addEventListener("change", handleFilingFileUpload);
    el.metricsPill.addEventListener("click", () => {
      el.obsModal.classList.remove("hidden");
      loadObservabilityTab(obsActiveTab);
    });
    $("obs-close").addEventListener("click", () => {
      el.obsModal.classList.add("hidden");
    });
    el.obsModal.addEventListener("click", (event) => {
      if (event.target === el.obsModal) el.obsModal.classList.add("hidden");
    });
    document.querySelectorAll(".obs-tab").forEach((btn) => {
      btn.addEventListener("click", () => loadObservabilityTab(btn.dataset.tab));
    });
    $("btn-q1").addEventListener("click", () => {
      el.questionInput.value = t("q1_text");
      askAI();
    });
    $("btn-q2").addEventListener("click", () => {
      el.questionInput.value = t("q2_text");
      askAI();
    });

    el.questionInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && event.ctrlKey) {
        event.preventDefault();
        askAI();
      }
    });

    el.langBtn.addEventListener("click", () => {
      state.lang = state.lang === "zh" ? "en" : "zh";
      applyLang();
      updateFocusChipLabel();
    });
  }

  /* ── Bootstrap ───────────────────────────────────────────────────────── */
  window.addEventListener("load", () => {
    initChart();
  });

  wireEvents();
  applyLang();
  tickClock();
  setInterval(tickClock, 1000);
  connectWS();
  fetchFocusTickers();
  refreshThreads();
  fetchAlerts();
  refreshMetrics();
  setInterval(fetchAlerts, 10000);
})();
