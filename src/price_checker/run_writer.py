import time
from threading import Lock

from price_checker.clients.reports_client import ReportsClient
from price_checker.models import About, Report


class RunWriter:
    """Owns every write to one run's file, so the threads working on it can't overwrite each other."""

    def __init__(self, reports: ReportsClient, key: str, ticker: str) -> None:
        self._reports = reports
        self._key = key
        self._ticker = ticker
        self._progress: list[str] = []
        self._about: About | None = None
        self._finished = False
        # Held during the S3 write too, so writes land in order.
        self._lock = Lock()

    def add_step(self, step: str) -> None:
        with self._lock:
            if self._finished or step in self._progress:
                return
            self._progress.append(step)
            self._put_pending()

    def set_about(self, about: About) -> None:
        with self._lock:
            if self._finished:
                return
            self._about = about
            self._put_pending()

    def finish(self, report: Report) -> None:
        with self._lock:
            self._finished = True
            self._reports.put(self._key, report.model_copy(update={"about": self._about}))

    def _put_pending(self) -> None:
        self._reports.put(
            self._key,
            Report(
                status="PENDING",
                ticker=self._ticker,
                createdAt=int(time.time()),
                progress=self._progress,
                about=self._about,
            ),
        )
