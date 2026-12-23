import io
import json
from unittest.mock import patch

import pytest

from price_checker.clients.prices_client import fetch_prices, fetch_quote, price_summary, search_symbols

CHART = {
    "chart": {
        "result": [
            {
                "timestamp": [1789047000, 1789133400, 1789392600],
                "indicators": {"quote": [{"close": [326.5700073, None, 333.0799865]}]},
            }
        ]
    }
}


def test_fetch_prices_parses_closes():
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(CHART).encode())):
        prices = fetch_prices("AAPL")
    assert [(p.date, p.close) for p in prices] == [("2026-09-10", 326.57), ("2026-09-14", 333.08)]


def _evening(market_time):
    # After the close Yahoo leaves the day's row empty for a while, but already gives its price in "meta".
    meta = {"regularMarketPrice": 196.4512, "regularMarketTime": market_time}
    closes = {"quote": [{"close": [204.14, None]}]}
    return {"chart": {"result": [{"meta": meta, "timestamp": [1797863400, 1797949800], "indicators": closes}]}}


def test_fetch_prices_fills_in_the_latest_day():
    chart = _evening(1797973201)
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(chart).encode())):
        prices = fetch_prices("DDOG")
    assert [(p.date, p.close) for p in prices] == [("2026-12-21", 204.14), ("2026-12-22", 196.45)]


def test_fetch_prices_does_not_use_an_older_price_for_the_latest_day():
    chart = _evening(1797886801)
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(chart).encode())):
        prices = fetch_prices("DDOG")
    assert [p.date for p in prices] == ["2026-12-21"]


def test_fetch_prices_adds_caret_for_indexes():
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(CHART).encode())) as urlopen:
        fetch_prices("IXIC")
    assert "/chart/%5EIXIC?" in urlopen.call_args.args[0].full_url


def test_fetch_prices_uses_dash_for_share_classes():
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(CHART).encode())) as urlopen:
        fetch_prices("BRK.B")
    assert "/chart/BRK-B?" in urlopen.call_args.args[0].full_url


def test_fetch_prices_failure_returns_empty():
    with patch("urllib.request.urlopen", side_effect=OSError("down")):
        assert fetch_prices("AAPL") == []


def test_fetch_quote_reads_price_and_previous_close():
    meta = {"regularMarketPrice": 27366.17, "chartPreviousClose": 27193.34, "instrumentType": "INDEX"}
    chart = {"chart": {"result": [{"meta": meta}]}}
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(chart).encode())) as urlopen:
        quote = fetch_quote("IXIC")
    assert (quote.price, quote.previousClose, quote.index) == (27366.17, 27193.34, True)
    assert "/chart/%5EIXIC?range=1d" in urlopen.call_args.args[0].full_url


def _search(quotes, query="figma"):
    body = io.BytesIO(json.dumps({"quotes": quotes}).encode())
    with patch("urllib.request.urlopen", return_value=body) as urlopen:
        return search_symbols(query), urlopen


def test_search_symbols_maps_yahoo_symbols_to_ours():
    matches, _ = _search(
        [
            {"symbol": "BRK-B", "longname": "Berkshire Hathaway Inc.", "quoteType": "EQUITY"},
            {"symbol": "^GSPC", "shortname": "S&P 500", "quoteType": "INDEX"},
        ]
    )
    assert [(m.symbol, m.name, m.type) for m in matches] == [
        ("BRK.B", "Berkshire Hathaway Inc.", "EQUITY"),
        ("GSPC", "S&P 500", "INDEX"),
    ]


def test_search_symbols_drops_what_we_cannot_price():
    matches, _ = _search(
        [
            {"symbol": "DDOG.TO", "longname": "Datadog, Inc.", "quoteType": "ETF"},  # foreign listing
            {"symbol": "DDOG261224C00255000", "shortname": "DDOG call", "quoteType": "OPTION"},
            {"symbol": "ES=F", "shortname": "E-Mini S&P 500", "quoteType": "FUTURE"},
            {"symbol": "^SPX", "shortname": "S&P 500 INDEX", "quoteType": "INDEX"},  # not in INDEXES
            {"symbol": "NONAME", "quoteType": "EQUITY"},
        ]
    )
    assert matches == []


def test_search_symbols_encodes_the_query():
    _, urlopen = _search([], query="S&P 500")
    assert "q=S%26P+500&" in urlopen.call_args.args[0].full_url
    assert urlopen.call_args.kwargs["timeout"] == 3


@pytest.mark.parametrize("failure", [OSError("down"), io.BytesIO(b"<html>"), io.BytesIO(b"{}")])
def test_search_symbols_failure_returns_empty(failure):
    with patch("urllib.request.urlopen", side_effect=[failure]):
        assert search_symbols("figma") == []


def test_search_symbols_skips_entries_without_a_symbol():
    matches, _ = _search([{"name": "Private Co"}, {"symbol": "FIG", "longname": "Figma, Inc.", "quoteType": "EQUITY"}])
    assert [m.symbol for m in matches] == ["FIG"]


@pytest.mark.parametrize(
    "query, sent", [("BRK.B", "q=BRK-B&"), ("brk.b", "q=brk-b&"), ("Yum. Brands", "q=Yum.+Brands&")]
)
def test_search_symbols_spells_share_classes_like_yahoo(query, sent):
    _, urlopen = _search([], query=query)
    assert sent in urlopen.call_args.args[0].full_url


def test_price_summary_covers_the_week_and_month():
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(CHART).encode())):
        summary = price_summary("AAPL")
    assert "Mon 2026-09-14: close 333.08 (+1.99%)" in summary
    assert summary.endswith("Since 2026-09-10 (close 326.57): +1.99%.")


def test_price_summary_missing():
    with patch("urllib.request.urlopen", side_effect=OSError("down")):
        assert price_summary("ZZZZ") is None
