import io
from unittest.mock import MagicMock

import pytest

from price_checker.clients import reports_client
from price_checker.clients.reports_client import ReportsClient
from price_checker.models import About, CachedAbout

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
