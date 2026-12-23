import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from price_checker.clients import anthropic_client
from price_checker.clients.anthropic_client import SUBMIT_TOOL, AnthropicClient
from price_checker.models import About, Explanation, Level, Price, SymbolMatch, Turn

EXPLANATION = {
    "direction": "down",
    "pctMove": -4.2,
    "summary": "Shares fell after weak earnings.",
    "reasons": [{"title": "Earnings miss", "detail": "Profit was lower.", "date": "2026-10-01", "sources": [0]}],
    "bottomLine": "Investors wanted more.",
    "terms": [{"term": "Earnings", "definition": "Money a company makes."}],
    "sources": ["https://example.com/news"],
}


def _response(stop_reason, content):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, server_tool_use=None)
    return SimpleNamespace(stop_reason=stop_reason, content=content, usage=usage)


def _stream(response):
    stream = MagicMock()
    stream.__enter__.return_value.__iter__.return_value = iter([])
    stream.__enter__.return_value.get_final_message.return_value = response
    return stream


def _client(*responses):
    client = AnthropicClient()
    client._client = MagicMock()
    client._client.messages.stream.side_effect = [_stream(r) for r in responses]
    return client


def test_generate_report_resumes_pause_turn_and_parses_submitted_report():
    paused = [SimpleNamespace(type="server_tool_use")]
    client = _client(
        _response("pause_turn", paused),
        _response("tool_use", [SimpleNamespace(type="tool_use", input=EXPLANATION)]),
    )

    explanation = client.generate_report("BA", ('{"summary": "old"}', 0), lambda q: None, [])

    assert explanation.direction == "down"
    assert explanation.reasons[0].sources == [0]
    calls = client._client.messages.stream.call_args_list
    assert len(calls) == 2
    messages = calls[1].kwargs["messages"]
    assert '{"summary": "old"}' in messages[0]["content"]
    assert messages[1] == {"role": "assistant", "content": paused}


def test_generate_report_fails_without_submission():
    client = _client(_response("end_turn", [SimpleNamespace(type="text", text="no tool call")]))

    with pytest.raises(RuntimeError):
        client.generate_report("BA", None, lambda q: None, [])


def test_generate_report_uses_real_prices_for_the_move():
    client = _client(_response("tool_use", [SimpleNamespace(type="tool_use", input=EXPLANATION)]))
    closes = [(2, 100), (5, 102), (6, 101), (7, 103), (8, 99), (9, 104)]
    prices = [Price(date=f"2026-10-0{d}", close=c) for d, c in closes]

    explanation = client.generate_report("BA", None, lambda q: None, prices)

    assert (explanation.direction, explanation.pctMove) == ("up", 4.0)
    user = client._client.messages.stream.call_args.kwargs["messages"][0]["content"]
    assert "Thu 2026-10-08: close 99.0 (-3.88%)" in user
    assert "especially 2026-10-09 (+5.05%) and 2026-10-08 (-3.88%)" in user


@pytest.mark.parametrize("reply, expected", [('{"symbol": "brk.b"}', "BRK.B"), ('{"symbol": null}', None)])
def test_resolve_ticker_reads_structured_symbol(reply, expected):
    client = AnthropicClient()
    client._client = MagicMock()
    client._client.messages.create.return_value = _response("end_turn", [SimpleNamespace(type="text", text=reply)])
    assert client.resolve_ticker("berkshire") == expected


def test_simplify_rewrites_wording_but_keeps_the_move_and_sources():
    rewrite = {**EXPLANATION, "direction": "up", "pctMove": 9.9, "sources": [], "summary": "Shares went down."}
    client = AnthropicClient()
    client._client = MagicMock()
    client._client.messages.create.return_value = _response(
        "end_turn", [SimpleNamespace(type="text", text=json.dumps(rewrite))]
    )

    simple = client.simplify(Explanation.model_validate(EXPLANATION), Level.KID)

    assert simple.summary == "Shares went down."
    assert (simple.direction, simple.pctMove, simple.sources) == ("down", -4.2, EXPLANATION["sources"])
    assert "a curious 10-year-old" in client._client.messages.create.call_args.kwargs["system"]


def test_resolve_ticker_offers_yahoo_matches():
    client = AnthropicClient()
    client._client = MagicMock()
    client._client.messages.create.return_value = _response(
        "end_turn", [SimpleNamespace(type="text", text='{"symbol": "FIG"}')]
    )
    matches = [SymbolMatch(symbol="FIG", name="Figma, Inc.", type="EQUITY")]

    assert client.resolve_ticker("figma", matches) == "FIG"

    user = client._client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert user.startswith("figma")
    assert "FIG: Figma, Inc. (EQUITY)" in user


ABOUT = {"name": "Figma, Inc.", "summary": "Makes design software.", "sources": ["https://example.com/figma"]}


def _describer(*responses):
    client = AnthropicClient()
    client._client = MagicMock()
    client._client.messages.create.side_effect = list(responses)
    return client


def test_describe_resumes_pause_turn_and_reads_submission():
    paused = [SimpleNamespace(type="server_tool_use")]
    client = _describer(
        _response("pause_turn", paused),
        _response("tool_use", [SimpleNamespace(type="tool_use", input=ABOUT)]),
    )

    assert client.describe("FIG") == About(**ABOUT)

    calls = client._client.messages.create.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["tools"][0]["max_uses"] == 2
    assert "FIG" in calls[0].kwargs["messages"][0]["content"]
    assert calls[1].kwargs["messages"][1] == {"role": "assistant", "content": paused}


def test_describe_names_indexes():
    client = _describer(_response("tool_use", [SimpleNamespace(type="tool_use", input=ABOUT)]))
    client.describe("GSPC")
    assert "S&P 500" in client._client.messages.create.call_args.kwargs["messages"][0]["content"]


@pytest.mark.parametrize(
    "content",
    [
        [SimpleNamespace(type="text", text="no tool call")],
        [SimpleNamespace(type="tool_use", input={"name": None, "summary": None, "sources": []})],
        [SimpleNamespace(type="tool_use", input={"name": "X", "summary": " ", "sources": []})],
    ],
)
def test_describe_returns_nothing_when_unidentified(content):
    assert _describer(_response("end_turn", content)).describe("ZZZZ") is None


def _text(text, *urls):
    return SimpleNamespace(type="text", text=text, citations=[SimpleNamespace(url=u) for u in urls] or None)


def _prices_call(id, ticker):
    return SimpleNamespace(type="tool_use", id=id, name="get_prices", input={"ticker": ticker})


SEARCH = SimpleNamespace(type="server_tool_use", name="web_search")
RESULT = SimpleNamespace(type="web_search_tool_result")


def _answer(client, context="REPORT", turns=(), on_step=lambda step: None):
    return client.answer(Level.KID, context, list(turns), "Q2", on_step)


def _sent(client, call=0):
    return client._client.messages.stream.call_args_list[call].kwargs


def test_answer_sends_the_report_and_earlier_turns():
    client = _client(_response("end_turn", [_text("A2")]))

    assert _answer(client, turns=[Turn(question="Q1", answer="A1")]) == "A2"

    sent = _sent(client)
    messages = sent["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "REPORT" in messages[0]["content"] and messages[0]["content"].endswith("Question: Q1")
    assert messages[1]["content"] == "A1"
    assert "REPORT" not in messages[2]["content"] and messages[2]["content"].endswith("Question: Q2")
    assert "a curious 10-year-old" in sent["system"]
    assert sent["tools"][0]["max_uses"] == 3


def test_today_is_the_date_in_new_york(monkeypatch):
    class Evening(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 23, 2, 46, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(anthropic_client, "datetime", Evening)
    client = _client(_response("end_turn", [_text("A")]))
    _answer(client)
    assert "Today is 2026-12-22." in _sent(client)["messages"][0]["content"]


def test_answer_works_without_a_report():
    client = _client(_response("end_turn", [_text("A")]))
    assert _answer(client, context=None) == "A"
    assert "<explanation" not in _sent(client)["messages"][0]["content"]
    assert "explanation" not in _sent(client)["system"]


def test_answer_resumes_pause_turn():
    client = _client(_response("pause_turn", [SEARCH]), _response("end_turn", [RESULT, _text("A")]))
    assert _answer(client) == "A"
    assert _sent(client, 1)["messages"][-1] == {"role": "assistant", "content": [SEARCH]}


def test_answer_looks_up_prices(monkeypatch):
    monkeypatch.setattr(anthropic_client, "price_summary", {"AMD": "AMD TABLE"}.get)
    calls = [_prices_call("1", "amd"), _prices_call("2", "ZZZZ"), _prices_call("3", "../x")]
    client = _client(_response("tool_use", calls), _response("end_turn", [_text("A")]))
    steps = []

    assert _answer(client, on_step=steps.append) == "A"

    assert steps == ["Checking AMD prices", "Checking ZZZZ prices"]
    assistant, results = _sent(client, 1)["messages"][-2:]
    assert assistant == {"role": "assistant", "content": calls}
    assert [(r["tool_use_id"], r["is_error"]) for r in results["content"]] == [("1", False), ("2", True), ("3", True)]
    assert results["content"][0]["content"] == "AMD TABLE"


def test_answer_reports_searches_as_they_happen():
    search = SimpleNamespace(type="server_tool_use", name="web_search", input={"query": "AMD news"})
    client = _client(_response("end_turn", [_text("A")]))
    stream = _stream(_response("end_turn", [_text("A")]))
    stream.__enter__.return_value.__iter__.return_value = iter(
        [SimpleNamespace(type="content_block_stop", content_block=search)]
    )
    client._client.messages.stream.side_effect = [stream]
    steps = []
    _answer(client, on_step=steps.append)
    assert steps == ["Searching: AMD news"]


def test_answer_leaves_out_what_was_said_before_searching():
    client = _client(_response("end_turn", [_text("Let me look."), SEARCH, RESULT, _text("It "), _text("rose.")]))
    assert _answer(client) == "It rose."


def test_answer_links_each_source_once_per_run():
    a, b = "https://www.reuters.com/amd_(chips)", "https://cnbc.com/x"
    client = _client(
        _response(
            "end_turn", [_text("AMD fell", a), _text(" and "), _text("NVDA fell", a), _text(". Rates rose.\n", b)]
        )
    )
    assert _answer(client) == (
        "AMD fell and NVDA fell ([reuters.com](https://www.reuters.com/amd_%28chips%29)). "
        "Rates rose. ([cnbc.com](https://cnbc.com/x))"
    )


def test_answer_apologizes_when_refused():
    assert _answer(_client(_response("refusal", []))) == "Sorry, I can't help with that question."


@pytest.mark.parametrize("responses", [[_response("end_turn", [])], [_response("pause_turn", [SEARCH])] * 20])
def test_answer_fails_without_text(responses):
    with pytest.raises(RuntimeError):
        _answer(_client(*responses))


def test_every_new_report_must_have_a_headline():
    # Older saved reports don't, so only the model's schema requires it.
    assert "headline" in SUBMIT_TOOL["input_schema"]["required"]
    assert Explanation(
        direction="up", pctMove=1, summary="s", reasons=[], bottomLine="b", terms=[], sources=[]
    ).headline is None
