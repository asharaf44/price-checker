import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from aws_lambda_powertools import Logger

from price_checker.models import INDEXES, Price, Quote, SymbolMatch

logger = Logger(child=True)

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?range={}&interval=1d"
SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search?q={}&quotesCount=8&newsCount=0"


def _chart(ticker: str, period: str) -> dict:
    # Yahoo spells share classes with a dash (BRK-B) and indexes with a caret (^IXIC).
    symbol = f"%5E{ticker}" if ticker in INDEXES else ticker.replace(".", "-")
    req = urllib.request.Request(URL.format(symbol, period), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as res:
        return json.load(res)["chart"]["result"][0]


def search_symbols(query: str) -> list[SymbolMatch]:
    # Best-effort: without matches, Claude resolves the ticker from memory.
    try:
        # Yahoo's search only knows share classes with a dash (BRK-B).
        text = query.replace(".", "-") if re.fullmatch(r"[A-Za-z]{1,5}\.[A-Za-z]", query) else query
        url = SEARCH_URL.format(urllib.parse.quote_plus(text))
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as res:
            quotes = json.load(res)["quotes"]
        return [match for quote in quotes if (match := _to_match(quote))]
    except Exception:
        logger.exception("symbol search failed", extra={"query": query})
        return []


def _to_match(quote: dict) -> SymbolMatch | None:
    symbol, name, kind = quote.get("symbol"), quote.get("longname") or quote.get("shortname"), quote.get("quoteType")
    # Yahoo marks foreign listings with a dot (DDOG.TO), which we can't price.
    if not symbol or not name or kind not in ("EQUITY", "ETF", "INDEX") or "." in symbol:
        return None
    if symbol.startswith("^"):
        symbol = symbol[1:]
        if symbol not in INDEXES:
            return None
    return SymbolMatch(symbol=symbol.replace("-", "."), name=name, type=kind)


def fetch_quote(ticker: str) -> Quote:
    result = _chart(ticker, "1mo")
    meta, price = result["meta"], result["meta"]["regularMarketPrice"]
    # The latest day is left out, because its row may be empty or a little behind the price.
    latest = _day(meta["regularMarketTime"])
    closes = result["indicators"]["quote"][0].get("close", [])
    earlier = [round(c, 2) for ts, c in zip(result.get("timestamp", []), closes) if c is not None and _day(ts) < latest]
    return Quote(
        price=price,
        # A new listing has no earlier day, so Yahoo's own value (the close before the whole chart) is all there is.
        previousClose=earlier[-1] if earlier else meta["chartPreviousClose"],
        index=meta["instrumentType"] == "INDEX",
        name=meta.get("longName") or meta.get("shortName"),
        closes=[*earlier, price],
    )


def _day(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d")


def fetch_prices(ticker: str) -> list[Price]:
    # Best-effort: a missing chart shouldn't fail the report.
    try:
        result = _chart(ticker, "1mo")
        closes = result["indicators"]["quote"][0]["close"]
        # For a while after the close, Yahoo gives the day's price only in "meta".
        meta, latest = result.get("meta", {}), result["timestamp"][-1]
        if closes[-1] is None and _day(meta.get("regularMarketTime", 0)) == _day(latest):
            closes[-1] = meta["regularMarketPrice"]
        return [
            Price(date=_day(ts), close=round(close, 2))
            for ts, close in zip(result["timestamp"], closes)
            if close is not None
        ]
    except Exception:
        logger.exception("price fetch failed", extra={"ticker": ticker})
        return []


def recent_moves(prices: list[Price]) -> tuple[str, float, list[tuple[str, float]]]:
    """A table of the last 5 trading days, the total % move over them, and each day's (date, % move)."""
    p = prices[-6:]
    days = [(b.date, (b.close / a.close - 1) * 100) for a, b in zip(p, p[1:])]
    total = (p[-1].close / p[0].close - 1) * 100
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = "\n".join(
        f"{datetime.strptime(d, '%Y-%m-%d').strftime('%a')} {d}: close {b.close} ({c:+.2f}%)"
        + (" (today, may still be trading)" if d == today else "")
        for (d, c), b in zip(days, p[1:])
    )
    table = (
        f"Daily closes (Yahoo Finance), from {p[0].date} at {p[0].close}:\n{rows}\n"
        f"Total over these {len(days)} trading days: {total:+.2f}%."
    )
    return table, total, days


def price_summary(ticker: str) -> str | None:
    """The last 5 trading days and the past month, in words, or None if there are no prices."""
    prices = fetch_prices(ticker)
    if len(prices) < 2:
        return None
    first, last = prices[0], prices[-1]
    month = (last.close / first.close - 1) * 100
    return f"{recent_moves(prices)[0]}\nSince {first.date} (close {first.close}): {month:+.2f}%."
