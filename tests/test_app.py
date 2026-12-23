import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from price_checker import app as app_module
from price_checker.app import app, worker_handler
from price_checker.clients.anthropic_client import _system
from price_checker.models import About, Asking, Chat, ChatItem, Explanation, Level, Quote, Report, Turn


def _event(method="POST", path="/api", body=None):
    return {
        "version": "2.0",
        "rawPath": path,
        "rawQueryString": "",
        "requestContext": {"stage": "$default", "http": {"method": method, "path": path}},
        "headers": {},
        "queryStringParameters": {},
        "body": body,
        "isBase64Encoded": False,
    }


def test_rejects_blank_ticker():
    response = app.resolve(_event(body='{"ticker": "!!!"}'), None)
    assert response["statusCode"] == 400


def test_unknown_route_404():
    response = app.resolve(_event(method="GET", path="/nope"), None)
    assert response["statusCode"] == 404


def test_rejects_unknown_level():
    body = '{"path": "/reports/AAPL__abc.json", "question": "Why?", "level": "expert"}'
    response = app.resolve(_event(body=body), None)
    assert response["statusCode"] == 400


def test_research_is_written_for_pros():
    assert "for an experienced investor." in _system()


ABOUT = About(name="Figma, Inc.", summary="Makes design software.", sources=[])
JOB = {"ticker": "DDOG", "key": "reports/DDOG__abc.json", "force": False}
CONTEXT = SimpleNamespace(get_remaining_time_in_millis=lambda: 300_000)


@pytest.fixture
def worker(monkeypatch):
    """The worker with Claude, Yahoo and S3 faked; `puts` records each version of the report's file."""

    def generate_report(ticker, prior, on_search, prices):
        on_search("DDOG earnings")
        on_search("DDOG earnings")
        return Explanation(
            direction="up", pctMove=None, summary="s", reasons=[], bottomLine="b", terms=[], sources=[]
        )

    puts = []
    claude, reports = app_module.anthropic_client, app_module.reports
    monkeypatch.setattr(claude, "generate_report", generate_report)
    monkeypatch.setattr(claude, "simplify", lambda explanation, level: explanation)
    monkeypatch.setattr(claude, "describe", MagicMock(return_value=None))
    monkeypatch.setattr(app_module, "fetch_prices", lambda ticker: [])
    monkeypatch.setattr(reports, "put", lambda key, report: puts.append(report.model_copy(deep=True)))
    monkeypatch.setattr(reports, "latest_completed", lambda ticker: None)
    monkeypatch.setattr(reports, "get_about", MagicMock(return_value=None))
    monkeypatch.setattr(reports, "put_about", MagicMock())
    return SimpleNamespace(puts=puts, claude=claude, reports=reports)


def test_worker_records_search_progress(worker):
    worker_handler(JOB, CONTEXT)

    assert [(r.status, r.progress) for r in worker.puts] == [
        ("PENDING", ["Searching: DDOG earnings"]),
        ("PENDING", ["Searching: DDOG earnings", "Writing the Beginner and Kid versions"]),
        ("COMPLETED", []),
    ]
    assert list(worker.puts[-1].versions) == [Level.BEGINNER, Level.KID]


def test_worker_adds_about(worker):
    worker.claude.describe.return_value = ABOUT
    worker_handler(JOB, CONTEXT)
    assert (worker.puts[-1].status, worker.puts[-1].about) == ("COMPLETED", ABOUT)
    worker.reports.put_about.assert_called_once_with("DDOG", ABOUT)


def test_worker_reuses_cached_about(worker):
    worker.reports.get_about.return_value = ABOUT
    worker_handler(JOB, CONTEXT)
    assert worker.puts[-1].about == ABOUT
    worker.claude.describe.assert_not_called()


def test_regenerate_replaces_the_cached_about(worker):
    worker.reports.get_about.return_value = About(name="Wrong Co", summary="Wrong.", sources=[])
    worker.claude.describe.return_value = ABOUT
    worker_handler({**JOB, "force": True}, CONTEXT)
    assert worker.puts[-1].about == ABOUT
    worker.reports.put_about.assert_called_once_with("DDOG", ABOUT)


def test_about_failure_does_not_fail_the_report(worker):
    worker.claude.describe.side_effect = RuntimeError("overloaded")
    worker_handler(JOB, CONTEXT)
    assert (worker.puts[-1].status, worker.puts[-1].about) == ("COMPLETED", None)


def test_cache_failure_keeps_about(worker):
    worker.claude.describe.return_value = ABOUT
    worker.reports.put_about.side_effect = RuntimeError("S3 down")
    worker_handler(JOB, CONTEXT)
    assert (worker.puts[-1].status, worker.puts[-1].about) == ("COMPLETED", ABOUT)


def test_failed_report_keeps_about(worker, monkeypatch):
    worker.claude.describe.return_value = ABOUT
    monkeypatch.setattr(worker.claude, "generate_report", MagicMock(side_effect=RuntimeError("no news")))
    worker_handler(JOB, CONTEXT)
    last = worker.puts[-1]
    assert (last.status, last.error, last.about) == ("FAILED", "no news", ABOUT)


def test_worker_does_not_wait_forever_for_about(worker, monkeypatch):
    release, saved = threading.Event(), threading.Event()

    def stuck(ticker):
        release.wait(5)
        return ABOUT

    monkeypatch.setattr(app_module, "ABOUT_WAIT_SECONDS", 0.05)
    worker.claude.describe.side_effect = stuck
    worker.reports.put_about.side_effect = lambda *args: saved.set()

    worker_handler(JOB, CONTEXT)
    assert (worker.puts[-1].status, worker.puts[-1].about) == ("COMPLETED", None)

    writes = len(worker.puts)
    release.set()
    assert saved.wait(5)  # the late description is still cached for next time
    assert len(worker.puts) == writes


def test_worker_saves_the_report_before_lambda_runs_out_of_time(worker):
    release = threading.Event()
    worker.claude.describe.side_effect = lambda ticker: release.wait(3) and None
    started = time.monotonic()
    worker_handler(JOB, SimpleNamespace(get_remaining_time_in_millis=lambda: 4_000))
    elapsed = time.monotonic() - started
    release.set()
    assert worker.puts[-1].status == "COMPLETED"
    assert elapsed < 2


@pytest.mark.parametrize("known", [True, False])
def test_known_ticker_skips_resolve(monkeypatch, known):
    reports, anthropic, search = MagicMock(), MagicMock(), MagicMock(return_value=["match"])
    reports.exists.return_value = known
    reports.key_for.return_value = "reports/DDOG__abc.json"
    anthropic.resolve_ticker.return_value = "DDOG"
    monkeypatch.setattr(app_module, "reports", reports)
    monkeypatch.setattr(app_module, "anthropic_client", anthropic)
    monkeypatch.setattr(app_module, "lambda_client", MagicMock())
    monkeypatch.setattr(app_module, "search_symbols", search)

    response = app.resolve(_event(body='{"ticker": "ddog"}'), SimpleNamespace(invoked_function_arn="arn"))

    assert response["statusCode"] == 202
    reports.exists.assert_called_once_with("DDOG")
    if known:
        search.assert_not_called()
        anthropic.resolve_ticker.assert_not_called()
    else:
        anthropic.resolve_ticker.assert_called_once_with("ddog", ["match"])


REPORT_PATH = "/reports/DDOG__abc123.json"
CHAT_PATH = "/reports/chats/0123456789abcdef0123456789abcdef.json"
LAMBDA = SimpleNamespace(invoked_function_arn="arn")
NOW = 1_800_000_000
OLD = Turn(question="Old?", answer="Old.")


@pytest.fixture
def chats(monkeypatch):
    """Chat files kept in memory; `events` records saves, worker starts and answers in order."""
    files, events = {}, []
    reports, claude, lambda_client = MagicMock(), MagicMock(), MagicMock()

    def put_chat(key, chat):
        files[key] = chat.model_copy(deep=True)
        events.append(files[key])

    reports.get.return_value = Report(status="COMPLETED", ticker="DDOG", createdAt=1, report="It went up.")
    reports.get_chat.side_effect = lambda key: files.get(key, Chat()).model_copy(deep=True)
    reports.put_chat.side_effect = put_chat
    lambda_client.invoke.side_effect = lambda **kwargs: events.append(json.loads(kwargs["Payload"]))
    claude.answer.return_value = "Because of earnings."
    monkeypatch.setattr(app_module, "reports", reports)
    monkeypatch.setattr(app_module, "anthropic_client", claude)
    monkeypatch.setattr(app_module, "lambda_client", lambda_client)
    monkeypatch.setattr(app_module.time, "time", lambda: NOW)
    return SimpleNamespace(files=files, events=events, reports=reports, claude=claude, lambda_client=lambda_client)


def _ask(path=REPORT_PATH, question="Why?"):
    return app.resolve(_event(body=json.dumps({"path": path, "question": question, "level": "kid"})), LAMBDA)


def test_question_is_saved_then_handed_to_the_worker(chats):
    chats.files["reports/DDOG__abc123.json"] = Chat(turns=[OLD])
    response = _ask()
    assert response["statusCode"] == 202
    assert json.loads(response["body"]) == {"path": "/reports/DDOG__abc123.chat.json"}
    assert chats.events == [
        Chat(turns=[OLD], asking=Asking(question="Why?", askedAt=NOW)),
        {"path": REPORT_PATH, "level": "kid"},
    ]


def test_general_question_needs_no_report(chats):
    response = _ask(CHAT_PATH)
    assert json.loads(response["body"]) == {"path": CHAT_PATH}
    chats.reports.get.assert_not_called()
    assert len(chats.events) == 2


@pytest.mark.parametrize(
    "path", ["/index.html", "/reports/chats/ABC.json", "/reports/chats/../DDOG__a.json", "/reports/DDOG__a.chat.json"]
)
def test_question_rejects_other_paths(chats, path):
    assert _ask(path)["statusCode"] == 400
    assert chats.events == []


def test_question_waits_for_the_report_even_with_a_description(chats):
    chats.reports.get.return_value = Report(status="PENDING", ticker="FIG", createdAt=1, about=ABOUT)
    assert _ask()["statusCode"] == 400
    assert chats.events == []


def test_asking_the_same_thing_again_does_not_answer_twice(chats):
    _ask()
    assert _ask()["statusCode"] == 202
    assert len(chats.events) == 2


def test_a_different_question_waits_its_turn(chats):
    _ask()
    response = _ask(question="And then?")
    assert response["statusCode"] == 400
    assert "last question" in json.loads(response["body"])["message"]
    assert len(chats.events) == 2


@pytest.mark.parametrize(
    "stuck",
    [
        Asking(question="Why?", askedAt=NOW - 6 * 60 - 1),
        Asking(question="Why?", askedAt=NOW, error="Couldn't answer that."),
    ],
)
def test_dead_or_failed_questions_can_be_asked_again(chats, stuck):
    chats.files["reports/DDOG__abc123.json"] = Chat(turns=[OLD], asking=stuck)
    assert _ask()["statusCode"] == 202
    assert chats.events[0] == Chat(turns=[OLD], asking=Asking(question="Why?", askedAt=NOW))


def test_failing_to_start_leaves_the_question_free_to_retry(chats):
    chats.lambda_client.invoke.side_effect = RuntimeError("throttled")
    with pytest.raises(RuntimeError):
        _ask()
    assert chats.files["reports/DDOG__abc123.json"].asking.error


def test_worker_answers_and_shows_progress(chats):
    def answer(level, context, turns, question, on_step):
        on_step("Searching: DDOG news")
        on_step("Searching: DDOG news")
        assert (level, context, turns, question) == (Level.KID, "It went up.", [OLD], "Why?")
        return "Because of earnings."

    chats.claude.answer.side_effect = answer
    key = "reports/DDOG__abc123.json"
    chats.files[key] = Chat(turns=[OLD], asking=Asking(question="Why?", askedAt=NOW))
    app_module.answer_handler({"path": REPORT_PATH, "level": "kid"})
    assert chats.events == [
        Chat(turns=[OLD], asking=Asking(question="Why?", askedAt=NOW, progress=["Searching: DDOG news"])),
        Chat(turns=[OLD, Turn(question="Why?", answer="Because of earnings.")]),
    ]


def test_worker_answers_general_questions_without_a_report(chats):
    chats.files[CHAT_PATH[1:]] = Chat(asking=Asking(question="Why?", askedAt=NOW))
    app_module.answer_handler({"path": CHAT_PATH, "level": "pro"})
    assert chats.claude.answer.call_args.args[:4] == (Level.PRO, None, [], "Why?")
    chats.reports.get.assert_not_called()


def test_worker_failure_keeps_the_chat(chats):
    chats.claude.answer.side_effect = RuntimeError("secret detail")
    key = "reports/DDOG__abc123.json"
    chats.files[key] = Chat(turns=[OLD], asking=Asking(question="Why?", askedAt=NOW))
    app_module.answer_handler({"path": REPORT_PATH, "level": "kid"})
    saved = chats.files[key]
    assert saved.turns == [OLD]
    assert saved.asking.question == "Why?"
    assert saved.asking.error == "Couldn't answer that. Please try again."


def test_answers_know_the_prices_and_the_company(chats):
    prices = [{"date": "2026-10-01", "close": 100}, {"date": "2026-10-02", "close": 110}]
    chats.reports.get.return_value = Report(
        status="COMPLETED", ticker="FIG", createdAt=1, report="It went up.", about=ABOUT, prices=prices
    )
    chats.files["reports/DDOG__abc123.json"] = Chat(asking=Asking(question="Why?", askedAt=NOW))
    app_module.answer_handler({"path": REPORT_PATH, "level": "kid"})
    context = chats.claude.answer.call_args.args[1]
    assert context.startswith("It went up.\n\nDaily closes")
    assert context.endswith("\n\nAbout Figma, Inc.: Makes design software.")


def test_handler_routes_each_event(monkeypatch):
    answer, worker = MagicMock(), MagicMock()
    monkeypatch.setattr(app_module, "answer_handler", answer)
    monkeypatch.setattr(app_module, "worker_handler", worker)
    context = SimpleNamespace(
        function_name="f", memory_limit_in_mb=1, invoked_function_arn="arn", aws_request_id="1"
    )
    app_module.handler({"path": CHAT_PATH, "level": "pro"}, context)
    app_module.handler(JOB, context)
    answer.assert_called_once()
    worker.assert_called_once()


def test_feedback_logged(caplog):
    body = '{"ticker": "aapl", "path": "/reports/AAPL__abc.json", "rating": "up", "incremental": true}'
    response = app.resolve(_event(body=body), None)
    assert response["statusCode"] == 204
    assert "report feedback" in caplog.text


def test_invalid_feedback_rejected():
    body = '{"ticker": "AAPL", "path": "/reports/AAPL__abc.json", "rating": "meh"}'
    response = app.resolve(_event(body=body), None)
    assert response["statusCode"] == 400


def test_quote(monkeypatch):
    monkeypatch.setattr(app_module, "fetch_quote", lambda t: Quote(price=2.5, previousClose=2, index=False, closes=[2, 2.5]))
    response = app.resolve(_event(body='{"quote": "ddog"}'), None)
    assert response["statusCode"] == 200
    quote = {"price": 2.5, "previousClose": 2, "index": False, "name": None, "closes": [2, 2.5]}
    assert json.loads(response["body"]) == quote


def test_pins_saved_and_listed(monkeypatch):
    reports = MagicMock()
    reports.list_history.return_value = []
    reports.get_pins.return_value = ["DDOG"]
    reports.list_chats.return_value = [ChatItem(path=CHAT_PATH, title="Why?", date="2026-12-22T00:00:00+00:00")]
    monkeypatch.setattr(app_module, "reports", reports)

    response = app.resolve(_event(body='{"pins": ["ddog", "tsla"]}'), None)
    assert response["statusCode"] == 204
    reports.put_pins.assert_called_once_with(["DDOG", "TSLA"])

    response = app.resolve(_event(method="GET"), None)
    assert json.loads(response["body"]) == {
        "reports": [],
        "pins": ["DDOG"],
        "chats": [{"path": CHAT_PATH, "title": "Why?", "date": "2026-12-22T00:00:00+00:00"}],
    }
