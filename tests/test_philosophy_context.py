from tradingagents.agents.utils.philosophy import load_investment_philosophy_context


def test_load_investment_philosophy_context_from_file(tmp_path):
    path = tmp_path / "stan.md"
    path.write_text("Sizing over accuracy.", encoding="utf-8")

    context = load_investment_philosophy_context(
        {"investment_philosophy_paths": str(path)}
    )

    assert "Source: stan.md" in context
    assert "Sizing over accuracy." in context


def test_load_investment_philosophy_context_multiple_paths(tmp_path):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("Invest, then investigate.", encoding="utf-8")
    second.write_text("Follow the talent flow.", encoding="utf-8")

    context = load_investment_philosophy_context(
        {"investment_philosophy_paths": [first, second]}
    )

    assert "Invest, then investigate." in context
    assert "Follow the talent flow." in context
    assert "---" in context


def test_load_investment_philosophy_context_skips_missing(tmp_path):
    context = load_investment_philosophy_context(
        {"investment_philosophy_paths": str(tmp_path / "missing.md")}
    )

    assert context == ""


def test_load_investment_philosophy_context_truncates(tmp_path):
    path = tmp_path / "long.md"
    path.write_text("abcdef", encoding="utf-8")

    context = load_investment_philosophy_context(
        {
            "investment_philosophy_paths": str(path),
            "investment_philosophy_max_chars": 3,
        }
    )

    assert "abc" in context
    assert "[Truncated]" in context
