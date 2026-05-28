import argparse
import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "find_undervalued_bigcaps.py"
spec = importlib.util.spec_from_file_location("find_undervalued_bigcaps", MODULE_PATH)
screen = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = screen
spec.loader.exec_module(screen)


def _base_info(**overrides):
    info = {
        "country": "United States",
        "marketCap": 150_000_000_000,
        "currentPrice": 100,
        "targetMeanPrice": 120,
        "freeCashflow": 8_000_000_000,
        "forwardPE": 12,
        "trailingPE": 14,
        "pegRatio": 1.1,
        "priceToBook": 3,
        "enterpriseToEbitda": 10,
        "revenueGrowth": 0.08,
        "earningsGrowth": 0.10,
        "returnOnEquity": 0.20,
        "profitMargins": 0.18,
        "debtToEquity": 50,
        "shortName": "Test Co",
        "sector": "Technology",
    }
    info.update(overrides)
    return info


def test_parse_money_arg_supports_suffixes():
    assert screen.parse_money_arg("100B") == 100_000_000_000
    assert screen.parse_money_arg("$1.5T") == 1_500_000_000_000
    assert screen.parse_money_arg("250 million") == 250_000_000
    assert screen.parse_money_arg("100_000_000") == 100_000_000


def test_load_universe_file_allows_comments_and_commas(tmp_path):
    universe_file = tmp_path / "universe.txt"
    universe_file.write_text("AAPL, MSFT\n# comment\nnvda goog\n", encoding="utf-8")

    assert screen.load_universe_file(universe_file) == ["AAPL", "MSFT", "NVDA", "GOOG"]


def test_build_universe_uses_custom_tickers_without_default_universe():
    args = argparse.Namespace(universe_file=None, tickers=["AAPL,MSFT"], append_default_universe=False)

    assert screen.build_universe(args) == ["AAPL", "MSFT"]


def test_score_candidate_respects_min_market_cap():
    candidate = screen.score_candidate(_base_info(), {}, "TST", min_market_cap=100_000_000_000)
    assert candidate is not None
    assert candidate.ticker == "TST"
    assert "forward P/E 12.0" in candidate.reasons

    too_small = screen.score_candidate(_base_info(), {}, "TST", min_market_cap=200_000_000_000)
    assert too_small is None


def test_score_candidate_filters_foreign_names_by_default():
    foreign_info = _base_info(country="Japan")

    assert screen.score_candidate(foreign_info, {}, "JP") is None
    assert screen.score_candidate(foreign_info, {}, "JP", include_foreign=True) is not None
