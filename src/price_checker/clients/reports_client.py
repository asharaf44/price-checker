import json
import re
import time
import uuid

import boto3
from pydantic import ValidationError

from price_checker.config import settings
from price_checker.models import About, CachedAbout, Chat, ChatItem, HistoryItem, Report

PREFIX = "reports/"
CHATS_PREFIX = "reports/chats/"  # chats that aren't about one report
MAX_CHATS_LISTED = 20
PINS_KEY = "watchlist.json"  # outside reports/, so the 90-day lifecycle rule doesn't expire it
ABOUT_MAX_AGE = 30 * 24 * 60 * 60
_KEY_RE = re.compile(rf"{PREFIX}([A-Za-z0-9.]+)__[0-9a-f]+\.json")


def chat_key(key: str) -> str:
    """Where the chat about a report is saved, or the same key for a chat of its own."""
    return key if key.startswith(CHATS_PREFIX) else key.removesuffix(".json") + ".chat.json"


class ReportsClient:
    def __init__(self) -> None:
        self._s3 = boto3.client("s3")

    def key_for(self, ticker: str) -> str:
        return f"{PREFIX}{ticker}__{uuid.uuid4().hex}.json"

    def put(self, key: str, report: Report) -> None:
        self._s3.put_object(
            Bucket=settings.reports_bucket,
            Key=key,
            Body=report.model_dump_json().encode(),
            ContentType="application/json",
        )

    def exists(self, ticker: str) -> bool:
        res = self._s3.list_objects_v2(Bucket=settings.reports_bucket, Prefix=f"{PREFIX}{ticker}__", MaxKeys=1)
        return res["KeyCount"] > 0

    def get(self, key: str) -> Report:
        return Report.model_validate_json(self._s3.get_object(Bucket=settings.reports_bucket, Key=key)["Body"].read())

    def get_pins(self) -> list[str]:
        try:
            return json.loads(self._s3.get_object(Bucket=settings.reports_bucket, Key=PINS_KEY)["Body"].read())
        except self._s3.exceptions.NoSuchKey:
            return []

    def put_pins(self, pins: list[str]) -> None:
        self._s3.put_object(
            Bucket=settings.reports_bucket, Key=PINS_KEY, Body=json.dumps(pins).encode(), ContentType="application/json"
        )

    # Descriptions rarely change, so they're reused across reports (and live outside reports/, like pins).
    def get_about(self, ticker: str) -> About | None:
        try:
            body = self._s3.get_object(Bucket=settings.reports_bucket, Key=f"about/{ticker}.json")["Body"].read()
            cached = CachedAbout.model_validate_json(body)
        except (self._s3.exceptions.NoSuchKey, ValidationError):
            return None
        return cached.about if time.time() - cached.createdAt < ABOUT_MAX_AGE else None

    def put_about(self, ticker: str, about: About) -> None:
        self._s3.put_object(
            Bucket=settings.reports_bucket,
            Key=f"about/{ticker}.json",
            Body=CachedAbout(createdAt=int(time.time()), about=about).model_dump_json().encode(),
            ContentType="application/json",
        )

    # A report's follow-up chat lives beside it (chats aren't matched by _KEY_RE, so they stay out of history).
    def get_chat(self, key: str) -> Chat:
        try:
            body = self._s3.get_object(Bucket=settings.reports_bucket, Key=chat_key(key))["Body"].read()
        except self._s3.exceptions.NoSuchKey:
            return Chat()
        return Chat.model_validate_json(body)

    def put_chat(self, key: str, chat: Chat) -> None:
        self._s3.put_object(
            Bucket=settings.reports_bucket,
            Key=chat_key(key),
            Body=chat.model_dump_json().encode(),
            ContentType="application/json",
        )

    def list_chats(self) -> list[ChatItem]:
        objects = self._s3.list_objects_v2(Bucket=settings.reports_bucket, Prefix=CHATS_PREFIX).get("Contents", [])
        items = []
        for obj in sorted(objects, key=lambda o: o["LastModified"], reverse=True)[:MAX_CHATS_LISTED]:
            try:
                chat = self.get_chat(obj["Key"])
            except ValidationError:
                continue
            first = chat.turns[0].question if chat.turns else chat.asking.question if chat.asking else None
            if first:
                items.append(ChatItem(path="/" + obj["Key"], title=first, date=obj["LastModified"].isoformat()))
        return items

    def latest_completed(self, ticker: str) -> tuple[str, int] | None:
        objects = self._s3.list_objects_v2(Bucket=settings.reports_bucket, Prefix=f"{PREFIX}{ticker}__").get(
            "Contents", []
        )
        for obj in sorted(objects, key=lambda o: o["LastModified"], reverse=True):
            try:
                data = json.loads(self._s3.get_object(Bucket=settings.reports_bucket, Key=obj["Key"])["Body"].read())
            except Exception:
                continue
            if data.get("status") == "COMPLETED" and data.get("explanation"):
                return json.dumps(data["explanation"]), data.get("createdAt", 0)
        return None

    def _meta(self, key: str) -> dict:
        try:
            data = json.loads(self._s3.get_object(Bucket=settings.reports_bucket, Key=key)["Body"].read())
            explanation = data.get("explanation") or {}
            return {
                "status": data.get("status", "COMPLETED"),
                "error": data.get("error"),
                "why": explanation.get("headline") or explanation.get("summary"),
                "pctMove": explanation.get("pctMove"),
            }
        except Exception:
            return {"status": "COMPLETED"}

    def list_history(self) -> list[HistoryItem]:
        objects = self._s3.list_objects_v2(Bucket=settings.reports_bucket, Prefix=PREFIX).get("Contents", [])
        matched = [
            (obj["Key"], match.group(1), obj["LastModified"].isoformat())
            for obj in objects
            if (match := _KEY_RE.fullmatch(obj["Key"]))
        ]
        matched.sort(key=lambda x: x[2], reverse=True)
        items = []
        for key, ticker, date in matched[:200]:
            items.append(HistoryItem(ticker=ticker, path="/" + key, date=date, **self._meta(key)))
        return items
