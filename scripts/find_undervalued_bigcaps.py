#!/usr/bin/env python3
"""Screen big-cap stocks, then optionally validate finalists with TradingAgents.

This is a one-off research helper: it uses Yahoo Finance for a broad quantitative
valuation screen and, for the top candidates, runs the local TradingAgents graph
with fundamentals + market analysts.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import math
import os
import sys
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

# Load .env before importing DEFAULT_CONFIG so TRADINGAGENTS_* overrides apply.
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from tradingagents.default_config import DEFAULT_CONFIG  # noqa: E402
from tradingagents.graph.trading_graph import TradingAgentsGraph  # noqa: E402


BIG_CAP_UNIVERSE = sorted(set("""
AAPL MSFT NVDA AMZN GOOGL GOOG META AVGO TSLA BRK-B LLY JPM V UNH XOM MA COST NFLX WMT
ORCL HD PG JNJ ABBV BAC KO PLTR PM CRM CVX CSCO IBM WFC GE ABT MCD LIN DIS MRK NOW T TMO
ISRG PEP INTU QCOM AMD GS VZ TXN RTX BKNG AMGN SPGI CAT NEE PGR LOW HON SYK BA TJX UNP DHR
BLK DE GILD ADP C LMT MDT COP ADI UPS MMC CB VRTX SCHW MO FI SBUX BMY SO AMAT ELV CVS CI PFE
MU REGN CMCSA NKE USB TGT PYPL MDT EQIX APD PANW SNPS KLAC CDNS ADBE
TSM ASML NVO SAP TM SHEL AZN HSBC BABA NVS TMUS RY SONY UL BHP BP
""".split()))


@dataclass
class Candidate:
    ticker: str
    name: str | None
    sector: str | None
    market_cap: float
    price: float | None
    forward_pe: float | None
    trailing_pe: float | None
    peg: float | None
    price_to_book: float | None
    ev_to_ebitda: float | None
    fcf_yield: float | None
    target_upside: float | None
    revenue_growth: float | None
    earnings_growth: float | None
    roe: float | None
    profit_margin: float | None
    debt_to_equity: float | None
    score: float
    reasons: list[str]


def clean_num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def scale(value: float | None, lo: float, hi: float, points: float, invert: bool = False) -> float:
    if value is None:
        return 0.0
    if hi == lo:
        return 0.0
    z = (value - lo) / (hi - lo)
    if invert:
        z = 1 - z
    return points * clamp(z, 0, 1)


def score_candidate(
    info: dict[str, Any],
    fast_info: dict[str, Any],
    ticker: str,
    include_foreign: bool = False,
) -> Candidate | None:
    # Default to US-headquartered/common stocks. ADRs often report cash-flow
    # figures in local currency while market cap is USD, distorting FCF yield.
    if not include_foreign and info.get("country") not in (None, "United States"):
        return None

    market_cap = clean_num(info.get("marketCap")) or clean_num(fast_info.get("marketCap"))
    if not market_cap or market_cap < 100_000_000_000:
        return None

    price = clean_num(info.get("currentPrice")) or clean_num(info.get("regularMarketPrice")) or clean_num(fast_info.get("lastPrice"))
    target = clean_num(info.get("targetMeanPrice"))
    target_upside = (target / price - 1) if target and price and price > 0 else None

    fcf = clean_num(info.get("freeCashflow"))
    fcf_yield = (fcf / market_cap) if fcf and market_cap else None
    # Treat extreme FCF yields as vendor/currency glitches rather than alpha.
    if fcf_yield is not None and (fcf_yield > 0.25 or fcf_yield < -0.20):
        fcf_yield = None

    forward_pe = clean_num(info.get("forwardPE"))
    trailing_pe = clean_num(info.get("trailingPE"))
    peg = clean_num(info.get("pegRatio"))
    price_to_book = clean_num(info.get("priceToBook"))
    ev_to_ebitda = clean_num(info.get("enterpriseToEbitda"))
    revenue_growth = clean_num(info.get("revenueGrowth"))
    earnings_growth = clean_num(info.get("earningsGrowth"))
    roe = clean_num(info.get("returnOnEquity"))
    profit_margin = clean_num(info.get("profitMargins"))
    debt_to_equity = clean_num(info.get("debtToEquity"))

    usable_value_metrics = [forward_pe, trailing_pe, peg, ev_to_ebitda, fcf_yield, target_upside]
    if sum(x is not None for x in usable_value_metrics) < 3:
        return None

    score = 0.0
    # Valuation, 65 pts.
    score += scale(forward_pe, 8, 26, 15, invert=True)
    score += scale(trailing_pe, 8, 30, 8, invert=True)
    score += scale(peg, 0.5, 3.0, 14, invert=True)
    score += scale(ev_to_ebitda, 6, 20, 8, invert=True)
    score += scale(fcf_yield, 0.015, 0.08, 12)
    score += scale(target_upside, -0.05, 0.25, 8)
    # Quality/growth, 35 pts.
    score += scale(roe, 0.05, 0.30, 8)
    score += scale(profit_margin, 0.05, 0.30, 7)
    score += scale(revenue_growth, -0.03, 0.15, 7)
    score += scale(earnings_growth, -0.05, 0.20, 7)
    # Mild balance-sheet sanity check.
    if debt_to_equity is not None:
        if debt_to_equity < 80:
            score += 6
        elif debt_to_equity > 250:
            score -= 6

    reasons: list[str] = []
    if forward_pe is not None and forward_pe < 18:
        reasons.append(f"forward P/E {forward_pe:.1f}")
    if peg is not None and peg < 1.6:
        reasons.append(f"PEG {peg:.2f}")
    if ev_to_ebitda is not None and ev_to_ebitda < 13:
        reasons.append(f"EV/EBITDA {ev_to_ebitda:.1f}")
    if fcf_yield is not None and fcf_yield > 0.035:
        reasons.append(f"FCF yield {fcf_yield:.1%}")
    if target_upside is not None and target_upside > 0.08:
        reasons.append(f"analyst target upside {target_upside:.1%}")
    if revenue_growth is not None and revenue_growth > 0:
        reasons.append(f"revenue growth {revenue_growth:.1%}")
    if roe is not None and roe > 0.12:
        reasons.append(f"ROE {roe:.1%}")
    if not reasons:
        reasons.append("relative valuation/quality composite")

    return Candidate(
        ticker=ticker,
        name=info.get("shortName") or info.get("longName"),
        sector=info.get("sector"),
        market_cap=market_cap,
        price=price,
        forward_pe=forward_pe,
        trailing_pe=trailing_pe,
        peg=peg,
        price_to_book=price_to_book,
        ev_to_ebitda=ev_to_ebitda,
        fcf_yield=fcf_yield,
        target_upside=target_upside,
        revenue_growth=revenue_growth,
        earnings_growth=earnings_growth,
        roe=roe,
        profit_margin=profit_margin,
        debt_to_equity=debt_to_equity,
        score=round(score, 2),
        reasons=reasons[:5],
    )


def fetch_candidate(ticker: str, include_foreign: bool = False) -> Candidate | None:
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        try:
            fast_info = dict(t.fast_info or {})
        except Exception:
            fast_info = {}
        return score_candidate(info, fast_info, ticker, include_foreign=include_foreign)
    except Exception as exc:
        print(f"WARN: {ticker}: {exc}", file=sys.stderr)
        return None


def get_latest_trade_date() -> str:
    hist = yf.Ticker("SPY").history(period="14d")
    if hist.empty:
        return datetime.now().strftime("%Y-%m-%d")
    return hist.index[-1].strftime("%Y-%m-%d")


def fmt_money(x: float | None) -> str:
    if x is None:
        return "n/a"
    if abs(x) >= 1e12:
        return f"${x/1e12:.2f}T"
    return f"${x/1e9:.0f}B"


def fmt_pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def fmt_num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1f}"


def make_markdown(candidates: list[Candidate], agent_results: list[dict[str, Any]], trade_date: str) -> str:
    lines = []
    lines.append(f"# Undervalued big-cap screen — {trade_date}")
    lines.append("")
    lines.append("Big cap = market cap >= $100B. Quant screen uses yfinance fundamentals; finalists optionally run through TradingAgents (fundamentals + market analysts).")
    lines.append("")
    lines.append("| Rank | Ticker | Company | Sector | Mkt cap | Score | Fwd P/E | PEG | EV/EBITDA | FCF yield | Target upside | Why it screened well |")
    lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for i, c in enumerate(candidates, 1):
        lines.append(
            f"| {i} | {c.ticker} | {c.name or ''} | {c.sector or ''} | {fmt_money(c.market_cap)} | {c.score:.1f} | "
            f"{fmt_num(c.forward_pe)} | {fmt_num(c.peg)} | {fmt_num(c.ev_to_ebitda)} | {fmt_pct(c.fcf_yield)} | {fmt_pct(c.target_upside)} | "
            f"{'; '.join(c.reasons)} |"
        )
    if agent_results:
        lines.append("")
        lines.append("## TradingAgents validation")
        for r in agent_results:
            lines.append("")
            lines.append(f"### {r['ticker']}")
            if r.get("error"):
                lines.append(f"TradingAgents error: `{r['error']}`")
                continue
            lines.append(f"Core signal: **{r.get('signal', 'n/a')}**")
            decision = (r.get("final_trade_decision") or "").strip()
            if len(decision) > 2200:
                decision = decision[:2200].rstrip() + "…"
            lines.append("")
            lines.append(decision)
    lines.append("")
    lines.append("_Research only, not financial advice. Re-check live filings/prices before acting._")
    return "\n".join(lines) + "\n"


def run_tradingagents(tickers: list[str], trade_date: str, out_dir: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    provider = DEFAULT_CONFIG.get("llm_provider")
    print(f"Running TradingAgents for {tickers} using provider={provider} on {trade_date}")

    config = DEFAULT_CONFIG.copy()
    config.update({
        "results_dir": str(out_dir / "tradingagents_logs"),
        "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 1,
        "news_article_limit": 5,
        "global_news_article_limit": 3,
        "global_news_lookback_days": 5,
        "analyst_concurrency_limit": 1,
        "checkpoint_enabled": False,
    })

    for ticker in tickers:
        print(f"\n=== TradingAgents: {ticker} ===", flush=True)
        try:
            graph = TradingAgentsGraph(
                selected_analysts=["fundamentals", "market"],
                debug=False,
                config=config,
            )
            final_state, signal = graph.propagate(ticker, trade_date)
            results.append({
                "ticker": ticker,
                "signal": signal,
                "final_trade_decision": final_state.get("final_trade_decision", ""),
                "investment_plan": final_state.get("investment_plan", ""),
                "trader_investment_plan": final_state.get("trader_investment_plan", ""),
            })
        except Exception as exc:
            traceback.print_exc()
            results.append({"ticker": ticker, "error": str(exc)})
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=10, help="number of screened names to include")
    parser.add_argument("--max-agent", type=int, default=3, help="number of top names to run through TradingAgents; 0 disables")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--include-foreign", action="store_true", help="include non-US ADRs/listings; off by default to avoid cross-currency FCF distortions")
    parser.add_argument("--out-dir", default="reports/undervalued_bigcaps")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Screening {len(BIG_CAP_UNIVERSE)} big-cap tickers...")
    candidates: list[Candidate] = []
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        fetch = lambda ticker: fetch_candidate(ticker, include_foreign=args.include_foreign)
        for candidate in pool.map(fetch, BIG_CAP_UNIVERSE):
            if candidate is not None:
                candidates.append(candidate)

    candidates.sort(key=lambda c: c.score, reverse=True)
    top_candidates = candidates[: args.top]
    trade_date = get_latest_trade_date()

    agent_results: list[dict[str, Any]] = []
    if args.max_agent > 0 and top_candidates:
        agent_results = run_tradingagents([c.ticker for c in top_candidates[: args.max_agent]], trade_date, out_dir)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"undervalued_bigcaps_{stamp}.json"
    md_path = out_dir / f"undervalued_bigcaps_{stamp}.md"
    latest_path = out_dir / "latest.md"

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "trade_date": trade_date,
        "screened_count": len(candidates),
        "top_candidates": [asdict(c) for c in top_candidates],
        "tradingagents_results": agent_results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = make_markdown(top_candidates, agent_results, trade_date)
    md_path.write_text(md, encoding="utf-8")
    latest_path.write_text(md, encoding="utf-8")

    print("\nTop screened candidates:")
    for i, c in enumerate(top_candidates, 1):
        print(f"{i:2d}. {c.ticker:6s} score={c.score:5.1f} cap={fmt_money(c.market_cap):>7s} fwdPE={fmt_num(c.forward_pe):>5s} PEG={fmt_num(c.peg):>5s} FCFy={fmt_pct(c.fcf_yield):>6s} upside={fmt_pct(c.target_upside):>6s} — {', '.join(c.reasons)}")

    print(f"\nWrote:\n- {md_path}\n- {json_path}\n- {latest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
