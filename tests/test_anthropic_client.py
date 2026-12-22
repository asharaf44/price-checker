import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from price_checker.clients.anthropic_client import AnthropicClient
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


def test_follow_up_sends_prior_turns_as_history():
    client = AnthropicClient()
    client._client = MagicMock()
    client._client.messages.create.return_value = _response("end_turn", [SimpleNamespace(type="text", text="A2")])

    answer = client.answer_follow_up("BA", Level.KID, "REPORT", [Turn(question="Q1", answer="A1")], "Q2")

    assert answer == "A2"
    messages = client._client.messages.create.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "REPORT" in messages[0]["content"] and messages[0]["content"].endswith("Question: Q1")
    assert messages[1]["content"] == "A1"
    assert messages[2]["content"] == "Question: Q2"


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
