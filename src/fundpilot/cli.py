"""Unified FundPilot CLI powered by argparse."""

from __future__ import annotations

import argparse
import sys

from fundpilot.config import load_watchlist, setup_logging


def _cmd_ask(args: argparse.Namespace) -> None:
    question = " ".join(args.question).strip()
    if not question:
        question = input("请输入问题：").strip()
    if not question:
        print("问题不能为空。")
        return

    from fundpilot.agent.event_agent import EventAgent
    from fundpilot.ml.router import Router
    from fundpilot.monitor.poller import get_fresh_or_poll

    watchlist = load_watchlist()
    current_poll = get_fresh_or_poll(watchlist, force=args.refresh)
    route = Router(watchlist).route(question, current_poll)
    result = EventAgent().answer_user_question(
        user_question=question,
        current_poll=current_poll,
        extra_context=route.get("extra_context"),
        lang=args.lang,
    )
    print(f"\n[Intent: {route['intent']}]\n")
    print(result.get("ai_text", "（无回答）"))


def _cmd_agent(args: argparse.Namespace) -> None:
    question = " ".join(args.question).strip()
    if not question:
        question = input("请输入问题：").strip()
    if not question:
        print("问题不能为空。")
        return

    from fundpilot.agent.orchestrator import Orchestrator

    result = Orchestrator(max_retries=args.retries).run(question, lang=args.lang)
    print("\n" + "=" * 60)
    print(result["final_answer"])
    print("=" * 60)
    status = "通过" if result["critic_passed"] else "未通过"
    print(f"\n共执行 {result['attempts']} 轮  |  Critic 校验：{status}")
    print(f"计划拆解：{len(result['plan'])} 个子任务")
    for step in result["plan"]:
        print(f"  {step}")


def _cmd_recommend(args: argparse.Namespace) -> None:
    from fundpilot.llm.client import ask_llm
    from fundpilot.llm.prompts import build_recommend_prompt, get_recommend_system
    from fundpilot.monitor.poller import get_fresh_or_poll
    from fundpilot.rules.recommendation_rules import NO_DATA, evaluate_all

    print("正在拉取全 watchlist 数据...")
    current_poll = get_fresh_or_poll(load_watchlist(), force=args.refresh)
    if not current_poll.get("data"):
        print("未能获取到任何价格数据，请检查网络。")
        return

    evaluation = evaluate_all(current_poll, lang=args.lang)
    line = "─" * 60
    print(f"\n{line}")
    print(f"  {'资产':<12} {'信号':<10} {'评分':>5}  {'日涨跌':>8}  {'周涨跌':>8}  {'月涨跌':>8}")
    print(line)
    for ticker, rating in sorted(
        evaluation["ratings"].items(), key=lambda x: x[1]["score"], reverse=True
    ):
        if rating["signal"] == NO_DATA:
            continue
        snap = rating["price_snapshot"]
        d = f"{snap['daily_change_pct']:+.2f}%" if snap.get("daily_change_pct") is not None else "  --"
        w = f"{snap['week_change_pct']:+.2f}%" if snap.get("week_change_pct") is not None else "  --"
        m = f"{snap['month_change_pct']:+.2f}%" if snap.get("month_change_pct") is not None else "  --"
        print(f"  {ticker:<12} {rating['signal_label']:<10} {rating['score']:>5}  {d:>8}  {w:>8}  {m:>8}")
    print(line)

    print("\n正在生成 AI 购买建议...")
    try:
        ai_text = ask_llm(
            get_recommend_system(args.lang),
            build_recommend_prompt(evaluation, current_poll, lang=args.lang),
        )
    except Exception as exc:
        ai_text = f"AI 建议生成失败：{exc}"

    print(f"\n{'=' * 60}\n{ai_text}\n{'=' * 60}")


def _cmd_overlap(_args: argparse.Namespace) -> None:
    from fundpilot.analytics.overlap import analyze_watchlist_overlap

    report = analyze_watchlist_overlap(load_watchlist())
    print(f"\n{report['summary']}")
    high = report.get("high_overlap_pairs", [])
    if high:
        print()
        for pair in high:
            pct = (pair.get("overlap_pct") or 0.0) * 100
            print(
                f"  {pair['ticker_a']} vs {pair['ticker_b']}: "
                f"{pct:.0f}%（{pair['overlap_label']}） — {pair.get('reason', '')}"
            )
    else:
        print("  无高重叠对。")


def _cmd_compare(args: argparse.Namespace) -> None:
    from fundpilot.analytics.compare import compare_etfs
    from fundpilot.monitor.poller import get_fresh_or_poll

    ta, tb = args.ticker_a.upper(), args.ticker_b.upper()
    poll = get_fresh_or_poll([ta, tb], force=args.refresh)
    result = compare_etfs(ta, tb, poll)
    print(f"\n{ta} vs {tb}\n")
    for point in result.get("summary_points", []):
        print(f"  • {point}")


def _cmd_portfolio(args: argparse.Namespace) -> None:
    from fundpilot.analytics.portfolio import analyze_portfolio
    from fundpilot.monitor.poller import get_fresh_or_poll

    watchlist = load_watchlist()
    poll = get_fresh_or_poll(watchlist, force=args.refresh)
    report = analyze_portfolio(watchlist, poll)

    print(f"\n组合：{', '.join(report['tickers'])}  |  共 {len(report['tickers'])} 只")
    print(
        f"平均 TER：{report['avg_ter']}%  |  "
        f"累积型 {report['accumulating_count']}  分红型 {report['distributing_count']}"
    )
    print("\n地域分布：")
    for region, members in report["region_exposure"].items():
        print(f"  {region}：{', '.join(members)}")
    if report["em_exposure_tickers"]:
        print(f"\n含新兴市场：{', '.join(report['em_exposure_tickers'])}")
    print(f"\n{report['overlap_summary']}")
    for warning in report.get("concentration_warnings", []):
        print(f"\n  警告：{warning}")


def _cmd_chart(args: argparse.Namespace) -> None:
    from fundpilot.analytics.chart import plot_kline

    ticker = args.ticker.upper()
    print(f"正在拉取 {ticker} {args.period} 历史数据...")
    try:
        path = plot_kline(ticker, period=args.period, show=not args.no_show, save=True)
        print(f"图表已保存至 {path}")
    except (ValueError, RuntimeError) as exc:
        print(f"错误：{exc}")


def _cmd_monitor(args: argparse.Namespace) -> None:
    from fundpilot.monitor.loop import run_monitor_once

    run_monitor_once(lang=args.lang)


def _cmd_loop(args: argparse.Namespace) -> None:
    from fundpilot.monitor.loop import run_monitor_loop

    run_monitor_loop(lang=args.lang)


def _cmd_dashboard(args: argparse.Namespace) -> None:
    from fundpilot.api.runner import run_server

    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)


def _cmd_train_intent(args: argparse.Namespace) -> None:
    from fundpilot.ml.train import train_intent_model

    train_intent_model(epochs=args.epochs, regenerate_data=not args.keep_data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fundpilot",
        description="FundPilot — Local AI Agent & Web Dashboard for Multi-Asset Monitoring",
    )
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Output language")
    sub = parser.add_subparsers(dest="command")

    p_ask = sub.add_parser("ask", help="Router-enriched single-turn AI Q&A")
    p_ask.add_argument("question", nargs="*", help="Question to ask")
    p_ask.add_argument("--refresh", action="store_true", help="Force fresh market poll")
    p_ask.set_defaults(func=_cmd_ask)

    p_agent = sub.add_parser("agent", help="3-layer AI Agent (Planner -> Executor -> Critic)")
    p_agent.add_argument("question", nargs="*", help="Question to ask")
    p_agent.add_argument("--retries", type=int, default=2, help="Max critic retry rounds")
    p_agent.set_defaults(func=_cmd_agent)

    p_rec = sub.add_parser("recommend", help="Technical scoring + AI recommendations")
    p_rec.add_argument("--refresh", action="store_true", help="Force fresh market poll")
    p_rec.set_defaults(func=_cmd_recommend)

    p_ov = sub.add_parser("overlap", help="Analyze ETF holdings overlap across watchlist")
    p_ov.set_defaults(func=_cmd_overlap)

    p_cmp = sub.add_parser("compare", help="Compare two ETFs side by side")
    p_cmp.add_argument("ticker_a")
    p_cmp.add_argument("ticker_b")
    p_cmp.add_argument("--refresh", action="store_true", help="Force fresh market poll")
    p_cmp.set_defaults(func=_cmd_compare)

    p_port = sub.add_parser("portfolio", help="Analyze overall portfolio composition")
    p_port.add_argument("--refresh", action="store_true", help="Force fresh market poll")
    p_port.set_defaults(func=_cmd_portfolio)

    p_chart = sub.add_parser("chart", help="Plot candlestick K-line chart for a ticker")
    p_chart.add_argument("ticker")
    p_chart.add_argument("period", nargs="?", default="3mo")
    p_chart.add_argument("--no-show", action="store_true", help="Save PNG without opening window")
    p_chart.set_defaults(func=_cmd_chart)

    p_mon = sub.add_parser("monitor", help="Run a single monitoring inspection cycle")
    p_mon.set_defaults(func=_cmd_monitor)

    p_loop = sub.add_parser("loop", help="Start continuous background monitoring loop")
    p_loop.set_defaults(func=_cmd_loop)

    p_dash = sub.add_parser("dashboard", help="Launch FastAPI web dashboard")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)
    p_dash.add_argument("--no-browser", action="store_true")
    p_dash.set_defaults(func=_cmd_dashboard)

    p_train = sub.add_parser("train-intent", help="Generate dataset and train PyTorch intent model")
    p_train.add_argument("--epochs", type=int, default=40)
    p_train.add_argument("--keep-data", action="store_true", help="Keep existing JSONL files")
    p_train.set_defaults(func=_cmd_train_intent)

    return parser


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
