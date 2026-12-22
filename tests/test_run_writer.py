import threading

import pytest

from price_checker.models import About, Report
from price_checker.run_writer import RunWriter

KEY = "reports/FIG__abc.json"
ABOUT = About(name="Figma, Inc.", summary="Makes design software.", sources=[])


class FakeReports:
    def __init__(self):
        self.puts = []

    def put(self, key, report):
        assert key == KEY
        self.puts.append(report.model_copy(deep=True))


@pytest.fixture
def reports():
    return FakeReports()


@pytest.fixture
def run(reports):
    return RunWriter(reports, KEY, "FIG")


def _finished(status="COMPLETED"):
    return Report(status=status, ticker="FIG", createdAt=1)


def test_steps_and_about_are_both_kept(run, reports):
    run.add_step("Searching: a")
    run.set_about(ABOUT)
    run.add_step("Searching: a")  # repeat: no write
    run.add_step("Searching: b")
    assert [(r.status, r.progress, r.about) for r in reports.puts] == [
        ("PENDING", ["Searching: a"], None),
        ("PENDING", ["Searching: a"], ABOUT),
        ("PENDING", ["Searching: a", "Searching: b"], ABOUT),
    ]


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED"])
def test_finish_keeps_about(run, reports, status):
    run.set_about(ABOUT)
    run.finish(_finished(status))
    assert (reports.puts[-1].status, reports.puts[-1].about) == (status, ABOUT)


def test_nothing_is_written_after_finish(run, reports):
    run.finish(_finished())
    run.set_about(ABOUT)
    run.add_step("late")
    assert len(reports.puts) == 1


def test_finish_waits_for_a_write_in_progress(run, reports):
    writing, release = threading.Event(), threading.Event()
    save = reports.put

    def slow_put(key, report):
        if report.status == "PENDING":
            writing.set()
            assert release.wait(5)
        save(key, report)

    reports.put = slow_put
    about = threading.Thread(target=run.set_about, args=(ABOUT,))
    finish = threading.Thread(target=run.finish, args=(_finished(),))
    about.start()
    assert writing.wait(5)
    finish.start()
    finish.join(0.1)  # gives an unlocked finish time to overtake the slow write
    release.set()
    about.join(5)
    finish.join(5)

    assert [r.status for r in reports.puts] == ["PENDING", "COMPLETED"]
