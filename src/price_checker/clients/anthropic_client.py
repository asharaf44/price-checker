import json
import re
from collections.abc import Callable
from datetime import datetime, timezone
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import anthropic
import boto3
from aws_lambda_powertools import Logger
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from price_checker.clients.prices_client import price_summary, recent_moves
from price_checker.config import settings
from price_checker.models import INDEXES, About, Explanation, Level, Price, SymbolMatch, Ticker, Turn

logger = Logger(child=True)

MODEL = "claude-sonnet-5-5"
AUDIENCE = {
    Level.KID: "a curious 10-year-old",
    Level.BEGINNER: "a beginner investor who knows the basics",
    Level.PRO: "an experienced investor",
}

STYLE = {
    Level.KID: "Use short sentences and everyday words; keep the whole report under about 150 words. "
    "Define any finance word simply in terms.",
    Level.BEGINNER: "Use plain language, under about 200 words. Define finance terms in terms.",
    Level.PRO: "Be concise and specific: include figures from the news (other companies' % moves, guidance, "
    "data). Standard market terms need no definitions, so leave terms empty.",
}
# What each index contains, so the model can tell which companies may be named as its drivers.
MEMBERS = {
    "IXIC": "It contains only stocks listed on the Nasdaq exchange; NYSE-listed companies such as Oracle or "
    "Crown Castle are not in it.",
    "NDX": "It holds the ~100 largest non-financial companies listed on Nasdaq; NYSE-listed companies are not in it.",
    "GSPC": "It holds ~500 large US companies listed on the NYSE or Nasdaq.",
    "DJI": "It holds just 30 large US companies.",
    "RUT": "It holds ~2,000 small US companies, not large ones like Nvidia or Apple.",
}

# A strict client tool rather than output_config.format, which rejects web search's citations.
# The final answer arrives as this tool's input (stop_reason "tool_use").
SUBMIT_TOOL = {
    "name": "submit_report",
    "description": "Submit your final explanation. Call it exactly once, after searching.",
    "strict": True,
    "input_schema": anthropic.transform_schema(Explanation),
}
# Required for the model only; stored reports from before these existed still load with the defaults.
SUBMIT_TOOL["input_schema"]["required"].append("headline")
SUBMIT_TOOL["input_schema"]["$defs"]["Reason"]["required"].append("tickers")


class _AboutDraft(BaseModel):
    name: str | None = Field(description="Full name, e.g. 'Datadog, Inc.', or null if you can't identify it")
    summary: str | None = Field(description="2-3 plain-English sentences, or null if you can't identify it")
    sources: list[str] = Field(description="URLs copied exactly from your web_search results")


ABOUT_TOOL = {
    "name": "submit_about",
    "description": "Submit your description. Call it exactly once, after searching.",
    "strict": True,
    "input_schema": anthropic.transform_schema(_AboutDraft),
}

PRICES_TOOL = {
    "name": "get_prices",
    "description": "Daily closing prices from Yahoo Finance: the last 5 trading days and the change over a month.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "ticker": {
                "type": "string",
                "description": f"A US ticker such as AMD or BRK.B, or an index: {', '.join(INDEXES)}",
            }
        },
        "required": ["ticker"],
        "additionalProperties": False,
    },
}
CHAT_TOOLS = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}, PRICES_TOOL]
# Requests one answer may take. Each batch of price lookups or paused search needs another.
MAX_CHAT_REQUESTS = 8


def _today() -> str:
    # The US market's date, which an evening in New York still shares.
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def _chat_system(level: Level, has_report: bool) -> str:
    if has_report:
        job = (
            "You answer follow-up questions about an explanation of why a stock moved, which comes with a price "
            "table and a company description. Answer from those when they cover the question. When they don't, "
            "or the user asks about something newer, search the web."
        )
        length = "Reply in one short paragraph of at most 3 sentences."
    else:
        job = (
            "You answer questions about stocks, companies and markets. Search the web for anything that may have "
            "changed since your training, such as news, results or why something moved. Explain general ideas "
            "without searching."
        )
        length = "Reply in under about 120 words. Lead with the answer. Use short paragraphs, not tables or headings."
    return (
        f"{job} You're writing for {AUDIENCE[level]}. {length}\n\n"
        "Take every price or % move from the price table or get_prices, not from articles or memory. Search only as "
        "much as the question needs. Prefer news from reputable outlets over reposts, forums and quote pages. "
        "If you can't find the answer, say so plainly instead of guessing, and never "
        "invent numbers, news, or reasons. Use friendly markdown and briefly define any jargon. Sources are linked for "
        "you, so don't list them. Never tell anyone to buy or sell, and don't add a not-financial-advice disclaimer."
    )


def _source_links(block) -> str:
    urls = dict.fromkeys(c.url for c in getattr(block, "citations", None) or [])
    links = []
    for url in urls:
        parts = urlparse(url)
        if parts.scheme in ("http", "https"):
            # A bare parenthesis would end the markdown link early.
            safe = url.replace("(", "%28").replace(")", "%29")
            links.append(f"[{parts.netloc.removeprefix('www.')}]({safe})")
    return f" ({', '.join(links)})" if links else ""


def _final_text(content: list) -> str:
    """The answer, without anything said before the last search, and with links to the sources it cites."""
    thinking = ("thinking", "redacted_thinking")
    last_tool = max((i for i, b in enumerate(content) if b.type not in ("text", *thinking)), default=-1)
    texts = [b for b in content[last_tool + 1 :] if b.type == "text"]
    links = [_source_links(b) for b in texts]
    parts = []
    for i, block in enumerate(texts):
        # Several claims in a row from one source share a link after the last of them.
        following = next((link for link in links[i + 1 :] if link), None)
        body = block.text.rstrip()
        parts.append(body + (links[i] if links[i] != following else "") + block.text[len(body) :])
    return "".join(parts).strip()


def _look_up_prices(call, on_step: Callable[[str], None]) -> dict:
    summary = None
    try:
        ticker = TypeAdapter(Ticker).validate_python(call.input["ticker"].removeprefix("^"))
        on_step(f"Checking {ticker} prices")
        summary = price_summary(ticker)
    except ValidationError:
        pass
    return {
        "type": "tool_result",
        "tool_use_id": call.id,
        "content": summary or "No prices found for that ticker.",
        "is_error": summary is None,
    }


def _system() -> str:
    return (
        f"You explain why a stock or market index moved, for {AUDIENCE[Level.PRO]}. {STYLE[Level.PRO]}\n\n"
        "The user message gives recent daily closing prices from Yahoo Finance. They are the facts about how "
        "much it moved and when: explain the move over the trading days shown, focusing on the days it names. "
        "Don't state a price or % move for it that the table doesn't support; if an article's numbers disagree "
        "with the table, go with the table. If no prices are given, find the recent move in the news.\n\n"
        "Your job is the why. Search for news about each day named (put the name and the date in your "
        "queries), until you've found its cause or are confident there isn't a specific one (for example, the "
        "whole market moved). Base every reason on an article from your search results, preferring news "
        "articles from reputable outlets over quote pages. If you can't find a cause, say so plainly instead "
        "of guessing, and never invent numbers, news, or reasons.\n\n"
        "When done, call submit_report with a short headline, a one-sentence summary, 2-4 short reasons, "
        "and a one-sentence bottom line. Never tell anyone to buy or sell, and don't add a not-financial-advice "
        "disclaimer."
    )


class AnthropicClient:
    def __init__(self) -> None:
        self._client: anthropic.Anthropic | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            param = boto3.client("ssm").get_parameter(Name=settings.anthropic_param_name, WithDecryption=True)
            self._client = anthropic.Anthropic(api_key=param["Parameter"]["Value"])
        return self._client

    def resolve_ticker(self, query: str, matches: list[SymbolMatch] = []) -> str | None:
        # No-search lookup: map a ticker / company name / index / typo to one US ticker symbol.
        # Yahoo's matches cover companies listed after the model's training data.
        content = query
        if matches:
            content += "\n\nYahoo Finance matches:\n" + "\n".join(f"{m.symbol}: {m.name} ({m.type})" for m in matches)
        # Thinking counts toward max_tokens, so leave headroom even at low effort.
        msg = self.client.messages.create(
            model=MODEL,
            max_tokens=2000,
            output_config={
                "effort": "low",
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"symbol": {"type": ["string", "null"]}},
                        "required": ["symbol"],
                        "additionalProperties": False,
                    },
                },
            },
            cache_control={"type": "ephemeral"},
            system=(
                "Map the user's input to one US ticker symbol. The input may be a ticker, a company name, a "
                "misspelling, or a market index / exchange. For an index or exchange, use one of these index "
                f"symbols: {', '.join(f'{s} ({n})' for s, n in INDEXES.items())}; a bare 'Nasdaq' means the "
                "Composite. Use an ETF such as QQQ, SPY, or DIA only when the input names the ETF. For a "
                "company with several share classes, use the most traded one (e.g. BRK.B). The message may list "
                "current Yahoo Finance matches. They can include companies listed after your training data, so "
                "trust them over your memory about what exists, and pick the one the user most likely means. If "
                "none fits, for example because the input is misspelled, use your own knowledge. Give the uppercase "
                "symbol, or null if nothing listed in the US matches (e.g. a cryptocurrency)."
            ),
            messages=[{"role": "user", "content": content}],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        symbol = (json.loads(text)["symbol"] or "").strip().upper() if text else ""
        resolved = symbol if re.fullmatch(r"[A-Z0-9.]{1,10}", symbol) else None
        logger.info(
            "ticker resolved",
            extra={
                "query": query,
                "reply": text,
                "resolved": resolved,
                "model": MODEL,
                "input_tokens": msg.usage.input_tokens,
                "output_tokens": msg.usage.output_tokens,
            },
        )
        return resolved

    def describe(self, ticker: str) -> About | None:
        # Searches the web because people look up names they just heard, which may be newer than the model.
        what = f"the {INDEXES[ticker]} index ({ticker})" if ticker in INDEXES else ticker
        messages: list[dict] = [{"role": "user", "content": f"What is {what}?"}]
        in_tok = out_tok = 0
        for _ in range(3):
            msg = self.client.messages.create(
                model=MODEL,
                max_tokens=4000,
                output_config={"effort": "low"},
                system=(
                    "You say what a stock, fund or market index is, for someone who just heard its name and has "
                    "never looked it up. The input is a US ticker symbol or an index: search the web to confirm "
                    "what currently uses it. Then call submit_about with its full name and 2-3 plain-English "
                    "sentences: what the company does and how it makes money, or what the index or fund tracks. "
                    "Leave out price moves, opinions and recommendations. Copy source URLs exactly from your "
                    "search results. If you can't identify it with confidence, submit null for the name and "
                    "summary instead of guessing."
                ),
                tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}, ABOUT_TOOL],
                messages=messages,
            )
            in_tok += msg.usage.input_tokens
            out_tok += msg.usage.output_tokens
            if msg.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": msg.content})
        logger.info(
            "about generated",
            extra={"ticker": ticker, "model": MODEL, "input_tokens": in_tok, "output_tokens": out_tok},
        )
        submitted = next((b for b in msg.content if b.type == "tool_use"), None)
        if submitted is None:
            return None
        draft = _AboutDraft.model_validate(submitted.input)
        name, summary = (draft.name or "").strip(), (draft.summary or "").strip()
        return About(name=name, summary=summary, sources=draft.sources) if name and summary else None

    def answer(
        self,
        level: Level,
        context: str | None,
        turns: list[Turn],
        question: str,
        on_step: Callable[[str], None],
    ) -> str:
        """Answers in markdown. `context` is the report the chat is about, if it's about one."""
        today = _today()
        messages: list[dict] = []
        for turn in turns:
            messages.append({"role": "user", "content": f"Question: {turn.question}"})
            messages.append({"role": "assistant", "content": turn.answer})
        messages.append({"role": "user", "content": f"Today is {today}.\n\nQuestion: {question}"})
        if context:
            messages[0]["content"] = f"<explanation>\n{context}\n</explanation>\n\n{messages[0]['content']}"

        in_tok = out_tok = searches = 0
        for _ in range(MAX_CHAT_REQUESTS):
            with self.client.messages.stream(
                model=MODEL,
                max_tokens=8000,
                output_config={"effort": "low"},
                system=_chat_system(level, context is not None),
                tools=CHAT_TOOLS,
                messages=messages,
                cache_control={"type": "ephemeral"},
            ) as stream:
                for event in stream:
                    if (
                        event.type == "content_block_stop"
                        and event.content_block.type == "server_tool_use"
                        and event.content_block.name == "web_search"
                    ):
                        on_step(f"Searching: {event.content_block.input['query']}")
                response = stream.get_final_message()
            in_tok += sum(
                getattr(response.usage, name, 0) or 0
                for name in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            )
            out_tok += response.usage.output_tokens
            searches += getattr(getattr(response.usage, "server_tool_use", None), "web_search_requests", 0) or 0
            if response.stop_reason not in ("pause_turn", "tool_use"):
                break
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "tool_use":
                calls = [b for b in response.content if b.type == "tool_use"]
                messages.append({"role": "user", "content": [_look_up_prices(call, on_step) for call in calls]})
        else:
            raise RuntimeError("The answer took too many steps")

        logger.info(
            "question answered",
            extra={
                "about_report": context is not None,
                "model": MODEL,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "web_search_requests": searches,
            },
        )
        if response.stop_reason == "refusal":
            return "Sorry, I can't help with that question."
        text = _final_text(response.content)
        if not text:
            raise RuntimeError(f"Claude finished without an answer (stop_reason: {response.stop_reason})")
        return text

    def simplify(self, explanation: Explanation, level: Level) -> Explanation:
        # No search: rewrite the researched explanation for a simpler audience, same JSON shape.
        msg = self.client.messages.create(
            model=MODEL,
            max_tokens=8000,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SUBMIT_TOOL["input_schema"]}},
            system=(
                f"Rewrite this stock-move explanation for {AUDIENCE[level]}. {STYLE[level]} Keep every fact, number, "
                "date, ticker and source index the same; change only the wording, the length, and the terms. Never "
                "tell anyone to buy or sell, and don't add a not-financial-advice disclaimer."
            ),
            messages=[{"role": "user", "content": explanation.model_dump_json()}],
        )
        logger.info(
            "report simplified",
            extra={
                "level": level,
                "model": MODEL,
                "input_tokens": msg.usage.input_tokens,
                "output_tokens": msg.usage.output_tokens,
            },
        )
        simple = Explanation.model_validate_json("".join(b.text for b in msg.content if b.type == "text"))
        # The move and sources come from the researched version, not the rewrite.
        return simple.model_copy(
            update={"direction": explanation.direction, "pctMove": explanation.pctMove, "sources": explanation.sources}
        )

    def generate_report(
        self,
        ticker: str,
        prior: tuple[str, int] | None,
        on_search: Callable[[str], None],
        prices: list[Price],
    ) -> Explanation:
        name = f"the {INDEXES[ticker]} index" if ticker in INDEXES else f"{ticker} stock"
        focus = (
            f" It's a market index. {MEMBERS[ticker]} Its move is the sum of its members' moves: search for its "
            "biggest gainers and losers on those days, and name the member companies whose moves pushed it most "
            "(with their rough % moves), plus any sector or market-wide news."
            if ticker in INDEXES
            else ""
        )
        # Real prices pin down how much it moved and when, so the model only has to explain why.
        moves = recent_moves(prices) if len(prices) > 1 else None
        facts = ""
        if moves:
            table, _, days = moves
            big = sorted(days, key=lambda d: -abs(d[1]))[:2]
            facts = f"\n\n{table}\nExplain this move, especially {' and '.join(f'{d} ({c:+.2f}%)' for d, c in big)}."
        today = _today()
        # With a prior report, do a leaner "what's changed" search; from scratch, search wider.
        if prior:
            since = datetime.fromtimestamp(prior[1], timezone.utc).strftime("%Y-%m-%d")
            user = (
                f"Today is {today}. Previous explanation for {ticker}:\n\n{prior[0]}\n\nThis may be outdated. "
                f"Search the latest news, confirm what's still true, find anything new, and give an updated "
                f"explanation of why {name} moved. In changes, say in 1-2 sentences what's new since {since}, or "
                f"'Nothing major is new.'{focus}{facts}"
            )
            max_uses = 5
        else:
            user = f"Today is {today}. Why did {name} move?{focus}{facts}"
            max_uses = 8

        system = _system()
        # The basic search tool: in live tests the dynamic-filtering web_search_20260209 often sent malformed
        # searches that failed and used up max_uses, leaving reports without causes.
        tools = [{"type": "web_search_20250305", "name": "web_search", "max_uses": max_uses}, SUBMIT_TOOL]
        messages = [{"role": "user", "content": user}]

        in_tok = out_tok = searches = 0
        for _ in range(4):
            # Streamed so each web search can be reported as it happens, not only once the turn ends.
            with self.client.messages.stream(
                model=MODEL,
                max_tokens=16000,
                output_config={"effort": "medium"},
                system=system,
                tools=tools,
                messages=messages,
                cache_control={"type": "ephemeral"},
            ) as stream:
                for event in stream:
                    if (
                        event.type == "content_block_stop"
                        and event.content_block.type == "server_tool_use"
                        and event.content_block.name == "web_search"
                    ):
                        on_search(event.content_block.input["query"])
                response = stream.get_final_message()
            in_tok += response.usage.input_tokens
            out_tok += response.usage.output_tokens
            stu = getattr(response.usage, "server_tool_use", None)
            searches += getattr(stu, "web_search_requests", 0) or 0
            if response.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": response.content})

        # Logged on every run so incremental vs full token cost can be compared/analyzed in CloudWatch.
        logger.info(
            "report generated",
            extra={
                "ticker": ticker,
                "model": MODEL,
                "incremental": prior is not None,
                "max_uses": max_uses,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "web_search_requests": searches,
            },
        )

        submitted = next((b for b in response.content if b.type == "tool_use"), None)
        if submitted is None:
            raise RuntimeError(f"Claude finished without submitting a report (stop_reason: {response.stop_reason})")
        explanation = Explanation.model_validate(submitted.input)
        if moves:
            total = moves[1]
            explanation.pctMove = round(total, 2)
            explanation.direction = "up" if total > 0.1 else "down" if total < -0.1 else "flat"
        return explanation
