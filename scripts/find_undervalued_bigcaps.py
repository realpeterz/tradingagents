#!/usr/bin/env python3
"""Screen large-cap stocks, then optionally validate finalists with TradingAgents.

The quantitative screen uses Yahoo Finance fundamentals and writes Markdown + JSON
reports. By default it screens a built-in big-cap universe, but you can pass your
own tickers or a universe file for repeated/reusable screens.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIN_MARKET_CAP = 100_000_000_000.0
DEFAULT_CACHE_TTL_HOURS = 12.0
CACHE_VERSION = 1


DEFAULT_BIG_CAP_UNIVERSE = sorted(set("""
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


@dataclass(frozen=True)
class FetchOptions:
    include_foreign: bool
    min_market_cap: float
    cache_dir: Path | None
    cache_ttl_hours: float
    retries: int
    retry_delay: float


def load_project_env() -> None:
    """Load the repository .env if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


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


def parse_money_arg(raw: str) -> float:
    """Parse values like 100B, 250m, $1.5T, or 100000000000."""
    text = raw.strip().lower().replace("$", "").replace(",", "").replace("_", "")
    match = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*(k|m|b|t|thousand|million|billion|trillion)?", text)
    if not match:
        raise argparse.ArgumentTypeError(f"invalid money value: {raw!r}")
    value = float(match.group(1))
    suffix = match.group(2) or ""
    multipliers = {
        "": 1.0,
        "k": 1e3,
        "thousand": 1e3,
        "m": 1e6,
        "million": 1e6,
        "b": 1e9,
        "billion": 1e9,
        "t": 1e12,
        "trillion": 1e12,
    }
    return value * multipliers[suffix]


def parse_ticker_tokens(tokens: list[str] | None) -> list[str]:
    if not tokens:
        return []
    tickers: list[str] = []
    for token in tokens:
        for piece in re.split(r"[,\s]+", token):
            ticker = piece.strip().upper()
            if ticker:
                tickers.append(ticker)
    return tickers


def load_universe_file(path: Path) -> list[str]:
    """Load newline, whitespace, or comma-separated tickers. # comments allowed."""
    tokens: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            tokens.append(line)
    return parse_ticker_tokens(tokens)


def build_universe(args: argparse.Namespace) -> list[str]:
    tickers: list[str] = []
    if args.universe_file:
        tickers.extend(load_universe_file(Path(args.universe_file)))
    tickers.extend(parse_ticker_tokens(args.tickers))

    if not tickers or args.append_default_universe:
        tickers.extend(DEFAULT_BIG_CAP_UNIVERSE)

    return sorted(set(tickers))


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def cache_path(cache_dir: Path, ticker: str) -> Path:
    return cache_dir / f"{safe_filename(ticker)}.json"


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    return str(value)


def read_cached_payload(cache_dir: Path | None, ticker: str, ttl_hours: float) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if cache_dir is None or ttl_hours <= 0:
        return None
    path = cache_path(cache_dir, ticker)
    if not path.exists():
        return None
    age_seconds = time.time() - path.stat().st_mtime
    if age_seconds > ttl_hours * 3600:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("cache_version") != CACHE_VERSION:
        return None
    return payload.get("info") or {}, payload.get("fast_info") or {}


def write_cached_payload(cache_dir: Path | None, ticker: str, info: dict[str, Any], fast_info: dict[str, Any]) -> None:
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(cache_dir, ticker)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "cache_version": CACHE_VERSION,
        "ticker": ticker,
        "cached_at": datetime.now().isoformat(timespec="seconds"),
        "info": json_safe(info),
        "fast_info": json_safe(fast_info),
    }
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def fetch_yfinance_payload(ticker: str, opts: FetchOptions) -> tuple[dict[str, Any], dict[str, Any]] | None:
    cached = read_cached_payload(opts.cache_dir, ticker, opts.cache_ttl_hours)
    if cached is not None:
        return cached

    last_exc: Exception | None = None
    for attempt in range(opts.retries + 1):
        try:
            yf_ticker = yf.Ticker(ticker)
            info = yf_ticker.info or {}
            try:
                fast_info = dict(yf_ticker.fast_info or {})
            except Exception:
                fast_info = {}
            if not info and not fast_info:
                raise RuntimeError("empty yfinance response")
            write_cached_payload(opts.cache_dir, ticker, info, fast_info)
            return info, fast_info
        except Exception as exc:
            last_exc = exc
            if attempt < opts.retries:
                time.sleep(opts.retry_delay * (2 ** attempt))

    print(f"WARN: {ticker}: {last_exc}", file=sys.stderr)
    return None


def score_candidate(
    info: dict[str, Any],
    fast_info: dict[str, Any],
    ticker: str,
    include_foreign: bool = False,
    min_market_cap: float = DEFAULT_MIN_MARKET_CAP,
) -> Candidate | None:
    # Default to US-headquartered/common stocks. ADRs often report cash-flow
    # figures in local currency while market cap is USD, distorting FCF yield.
    if not include_foreign and info.get("country") not in (None, "United States"):
        return None

    market_cap = clean_num(info.get("marketCap")) or clean_num(fast_info.get("marketCap"))
    if not market_cap or market_cap < min_market_cap:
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


def fetch_candidate(ticker: str, opts: FetchOptions) -> Candidate | None:
    payload = fetch_yfinance_payload(ticker, opts)
    if payload is None:
        return None
    info, fast_info = payload
    return score_candidate(
        info,
        fast_info,
        ticker,
        include_foreign=opts.include_foreign,
        min_market_cap=opts.min_market_cap,
    )


def get_latest_trade_date() -> str:
    hist = yf.Ticker("SPY").history(period="14d")
    if hist.empty:
        return datetime.now().strftime("%Y-%m-%d")
    latest_trade_date = cast(datetime, hist.index[-1])
    return latest_trade_date.strftime("%Y-%m-%d")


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


def make_markdown(
    candidates: list[Candidate],
    agent_results: list[dict[str, Any]],
    trade_date: str,
    min_market_cap: float,
) -> str:
    lines = []
    lines.append(f"# Undervalued large-cap screen — {trade_date}")
    lines.append("")
    lines.append(
        f"Large cap = market cap >= {fmt_money(min_market_cap)}. Quant screen uses yfinance fundamentals; "
        "finalists optionally run through TradingAgents (fundamentals + market analysts)."
    )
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
    load_project_env()
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph.trading_graph import TradingAgentsGraph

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


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Screen large-cap stocks for relative undervaluation.")
    parser.add_argument("--top", type=int, default=10, help="number of screened names to include")
    parser.add_argument("--max-agent", type=int, default=3, help="number of top names to run through TradingAgents; 0 disables")
    parser.add_argument("--workers", type=int, default=8, help="parallel Yahoo Finance fetches")
    parser.add_argument("--tickers", nargs="+", help="tickers to screen, space or comma separated; replaces default universe unless --append-default-universe is set")
    parser.add_argument("--universe-file", help="file containing newline/space/comma-separated tickers; # comments allowed")
    parser.add_argument("--append-default-universe", action="store_true", help="append built-in big-cap universe to --tickers/--universe-file")
    parser.add_argument("--min-market-cap", type=parse_money_arg, default=DEFAULT_MIN_MARKET_CAP, help="minimum market cap, e.g. 100B, 250B, 100000000000")
    parser.add_argument("--include-foreign", action="store_true", help="include non-US ADRs/listings; off by default to avoid cross-currency FCF distortions")
    parser.add_argument("--out-dir", default="reports/undervalued_bigcaps")
    parser.add_argument("--cache-dir", help="Yahoo Finance cache dir; default: <out-dir>/.yfinance_cache")
    parser.add_argument("--no-cache", action="store_true", help="disable Yahoo Finance response cache")
    parser.add_argument("--cache-ttl-hours", type=float, default=DEFAULT_CACHE_TTL_HOURS, help="cache freshness window; <=0 disables reads")
    parser.add_argument("--retries", type=int, default=2, help="Yahoo Finance retry attempts per ticker")
    parser.add_argument("--retry-delay", type=float, default=1.0, help="initial retry delay in seconds; doubles each retry")
    return parser


def main() -> int:
    load_project_env()
    parser = make_parser()
    args = parser.parse_args()

    if args.top < 1:
        parser.error("--top must be >= 1")
    if args.max_agent < 0:
        parser.error("--max-agent must be >= 0")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.min_market_cap <= 0:
        parser.error("--min-market-cap must be > 0")
    if args.retries < 0:
        parser.error("--retries must be >= 0")
    if args.retry_delay < 0:
        parser.error("--retry-delay must be >= 0")

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = None if args.no_cache else Path(args.cache_dir) if args.cache_dir else out_dir / ".yfinance_cache"
    universe = build_universe(args)
    opts = FetchOptions(
        include_foreign=args.include_foreign,
        min_market_cap=args.min_market_cap,
        cache_dir=cache_dir,
        cache_ttl_hours=args.cache_ttl_hours,
        retries=args.retries,
        retry_delay=args.retry_delay,
    )

    print(f"Screening {len(universe)} tickers with min market cap {fmt_money(args.min_market_cap)}...")
    if cache_dir is not None:
        print(f"Yahoo cache: {cache_dir} (ttl={args.cache_ttl_hours:g}h)")

    candidates: list[Candidate] = []
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = (pool.submit(fetch_candidate, ticker, opts) for ticker in universe)
        for job in futures.as_completed(jobs):
            candidate = job.result()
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
        "universe_count": len(universe),
        "screened_count": len(candidates),
        "min_market_cap": args.min_market_cap,
        "include_foreign": args.include_foreign,
        "top_candidates": [asdict(c) for c in top_candidates],
        "tradingagents_results": agent_results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = make_markdown(top_candidates, agent_results, trade_date, args.min_market_cap)
    md_path.write_text(md, encoding="utf-8")
    latest_path.write_text(md, encoding="utf-8")

    print("\nTop screened candidates:")
    for i, c in enumerate(top_candidates, 1):
        print(
            f"{i:2d}. {c.ticker:6s} score={c.score:5.1f} cap={fmt_money(c.market_cap):>7s} "
            f"fwdPE={fmt_num(c.forward_pe):>5s} PEG={fmt_num(c.peg):>5s} FCFy={fmt_pct(c.fcf_yield):>6s} "
            f"upside={fmt_pct(c.target_upside):>6s} — {', '.join(c.reasons)}"
        )

    print(f"\nWrote:\n- {md_path}\n- {json_path}\n- {latest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
