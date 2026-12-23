import io
import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from price_checker.clients import reports_client
from price_checker.clients.reports_client import ReportsClient
from price_checker.models import About, Asking, CachedAbout, Chat, Turn

NOW = 1_800_000_000
DAY = 86400
ABOUT = About(name="Figma, Inc.", summary="Makes design software.", sources=["https://example.com/figma"])


class NoSuchKey(Exception):
    pass


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(reports_client.time, "time", lambda: NOW)
    client = ReportsClient()
    client._s3 = MagicMock()
    client._s3.exceptions.NoSuchKey = NoSuchKey
    return client


def _store(client, body):
    client._s3.get_object.return_value = {"Body": io.BytesIO(body)}


def _cached(age_days):
    return CachedAbout(createdAt=NOW - age_days * DAY, about=ABOUT).model_dump_json().encode()


def test_about_reused_within_30_days(client):
    _store(client, _cached(29))
    assert client.get_about("FIG") == ABOUT
    assert client._s3.get_object.call_args.kwargs["Key"] == "about/FIG.json"


def test_about_expires_after_30_days(client):
    _store(client, _cached(31))
    assert client.get_about("FIG") is None


def test_about_missing(client):
    client._s3.get_object.side_effect = NoSuchKey
    assert client.get_about("FIG") is None


@pytest.mark.parametrize("body", [b"{", b'{"createdAt": 1}'])
def test_about_unreadable_counts_as_missing(client, body):
    _store(client, body)
    assert client.get_about("FIG") is None


def test_put_about_saves_outside_reports(client):
    client.put_about("FIG", ABOUT)
    saved = client._s3.put_object.call_args.kwargs
    assert saved["Key"] == "about/FIG.json"
    assert CachedAbout.model_validate_json(saved["Body"]) == CachedAbout(createdAt=NOW, about=ABOUT)


def test_chats_are_saved_beside_their_report_or_on_their_own(client):
    client.put_chat("reports/FIG__a1.json", Chat())
    client.put_chat("reports/chats/ab12.json", Chat())
    keys = [call.kwargs["Key"] for call in client._s3.put_object.call_args_list]
    assert keys == ["reports/FIG__a1.chat.json", "reports/chats/ab12.json"]


def _files(client, chats):
    client._s3.list_objects_v2.return_value = {
        "Contents": [
            {"Key": key, "LastModified": datetime(2026, 12, day, tzinfo=timezone.utc)} for key, day, _ in chats
        ]
    }
    bodies = {key: body for key, _, body in chats}
    client._s3.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(bodies[Key])}


def test_lists_chats_newest_first_by_their_first_question(client):
    answered = Chat(turns=[Turn(question="Why?", answer="A"), Turn(question="And?", answer="B")])
    waiting = Chat(asking=Asking(question="What now?", askedAt=NOW))
    _files(
        client,
        [
            ("reports/chats/a1.json", 1, answered.model_dump_json().encode()),
            ("reports/chats/b2.json", 3, waiting.model_dump_json().encode()),
            ("reports/chats/c3.json", 2, b"{broken"),
        ],
    )
    assert [(c.path, c.title, c.date[:10]) for c in client.list_chats()] == [
        ("/reports/chats/b2.json", "What now?", "2026-12-03"),
        ("/reports/chats/a1.json", "Why?", "2026-12-01"),
    ]
    assert client._s3.list_objects_v2.call_args.kwargs["Prefix"] == "reports/chats/"


def test_lists_at_most_20_chats(client):
    body = Chat(turns=[Turn(question="Q", answer="A")]).model_dump_json().encode()
    _files(client, [(f"reports/chats/{day:02}.json", day, body) for day in range(1, 29)])
    chats = client.list_chats()
    assert (len(chats), chats[0].path) == (20, "/reports/chats/28.json")


def test_history_leaves_chats_out(client):
    report = b'{"status": "COMPLETED"}'
    _files(client, [("reports/chats/a1.json", 2, b"{}"), ("reports/FIG__a1.json", 1, report)])
    assert [item.path for item in client.list_history()] == ["/reports/FIG__a1.json"]


def _report(**explanation):
    fields = {"direction": "up", "pctMove": 8.75, "summary": "AMZN rose 8.75%.", "reasons": [], "bottomLine": "b"}
    return json.dumps({"status": "COMPLETED", "explanation": fields | {"terms": [], "sources": []} | explanation})


@pytest.mark.parametrize(
    "body, why, move",
    [
        (_report(headline="Tech stocks rebounded"), "Tech stocks rebounded", 8.75),
        (_report(headline=None), "AMZN rose 8.75%.", 8.75),
        (_report(), "AMZN rose 8.75%.", 8.75),  # written before headlines
        ('{"status": "PENDING", "explanation": null}', None, None),
        ('{"status": "COMPLETED", "report": "Old text report"}', None, None),
        ("{broken", None, None),
    ],
)
def test_history_says_why_each_stock_moved(client, body, why, move):
    _files(client, [("reports/AMZN__a1.json", 1, body.encode())])
    [item] = client.list_history()
    assert (item.why, item.pctMove) == (why, move)
