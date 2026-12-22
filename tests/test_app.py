import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from price_checker import app as app_module
from price_checker.app import app, worker_handler
from price_checker.clients.anthropic_client import _system
from price_checker.models import About, Chat, Explanation, Level, Quote, Report, Turn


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


def test_follow_up_answers_from_report(monkeypatch):
    reports = MagicMock()
    reports.get.return_value = Report(status="COMPLETED", ticker="DDOG", createdAt=1, report="It went up.")
    reports.get_chat.return_value = Chat()
    client = MagicMock()
    client.answer_follow_up.return_value = "Because of earnings."
    monkeypatch.setattr(app_module, "reports", reports)
    monkeypatch.setattr(app_module, "anthropic_client", client)

    body = json.dumps({"path": "/reports/DDOG__abc123.json", "question": "What's guidance?"})
    response = app.resolve(_event(body=body), None)

    assert response["statusCode"] == 200
    assert json.loads(response["body"]) == {"answer": "Because of earnings."}
    reports.get.assert_called_once_with("reports/DDOG__abc123.json")
    client.answer_follow_up.assert_called_once_with("DDOG", Level.PRO, "It went up.", [], "What's guidance?")
    reports.put_chat.assert_called_once_with(
        "reports/DDOG__abc123.json", Chat(turns=[Turn(question="What's guidance?", answer="Because of earnings.")])
    )


def test_follow_up_knows_what_the_company_is(monkeypatch):
    reports, client = MagicMock(), MagicMock()
    reports.get.return_value = Report(
        status="COMPLETED", ticker="FIG", createdAt=1, report="It went up.", about=ABOUT
    )
    reports.get_chat.return_value = Chat()
    client.answer_follow_up.return_value = "They make design software."
    monkeypatch.setattr(app_module, "reports", reports)
    monkeypatch.setattr(app_module, "anthropic_client", client)

    body = json.dumps({"path": "/reports/FIG__abc123.json", "question": "What do they do?"})
    response = app.resolve(_event(body=body), None)

    assert response["statusCode"] == 200
    text = client.answer_follow_up.call_args.args[2]
    assert text == "It went up.\n\nAbout Figma, Inc.: Makes design software."


def test_follow_up_waits_for_the_report_even_with_a_description(monkeypatch):
    reports = MagicMock()
    reports.get.return_value = Report(status="PENDING", ticker="FIG", createdAt=1, about=ABOUT)
    monkeypatch.setattr(app_module, "reports", reports)

    body = json.dumps({"path": "/reports/FIG__abc123.json", "question": "What do they do?"})
    assert app.resolve(_event(body=body), None)["statusCode"] == 400


def test_follow_up_rejects_non_report_path():
    body = json.dumps({"path": "/index.html", "question": "Why?"})
    response = app.resolve(_event(body=body), None)
    assert response["statusCode"] == 400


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
    monkeypatch.setattr(app_module, "fetch_quote", lambda t: Quote(price=293.26, previousClose=273.8, index=False))
    response = app.resolve(_event(body='{"quote": "ddog"}'), None)
    assert response["statusCode"] == 200
    assert json.loads(response["body"]) == {"price": 293.26, "previousClose": 273.8, "index": False}


def test_pins_saved_and_listed(monkeypatch):
    reports = MagicMock()
    reports.list_history.return_value = []
    reports.get_pins.return_value = ["DDOG"]
    monkeypatch.setattr(app_module, "reports", reports)

    response = app.resolve(_event(body='{"pins": ["ddog", "tsla"]}'), None)
    assert response["statusCode"] == 204
    reports.put_pins.assert_called_once_with(["DDOG", "TSLA"])

    response = app.resolve(_event(method="GET"), None)
    assert json.loads(response["body"]) == {"reports": [], "pins": ["DDOG"]}
