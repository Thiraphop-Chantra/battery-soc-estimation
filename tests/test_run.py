"""The S2 run step: background SVR jobs beside the foreground jobs, and failure handling."""

import threading
import time

import pytest

from soc_estimation.models.run import run_side_by_side


def test_side_by_side_returns_both_sides_in_order():
    background, foreground = run_side_by_side([lambda: 1, lambda: 2], [lambda: "a", lambda: "b"])
    assert background == [1, 2]
    assert foreground == ["a", "b"]


def test_a_failed_background_job_stops_the_foreground_jobs_still_to_come():
    ran = []

    def fail():
        raise RuntimeError("svr failed")

    def job(name):
        def run():
            time.sleep(0.3)
            ran.append(name)
            return name

        return run

    with pytest.raises(RuntimeError, match="svr failed"):
        run_side_by_side([fail], [job("a"), job("b"), job("c")])
    assert "b" not in ran and "c" not in ran


def test_a_failed_foreground_job_cancels_the_queued_background_jobs():
    started = []

    def job(name):
        def run():
            started.append(name)
            time.sleep(0.3)
            return name

        return run

    def fail():
        raise ValueError("ann failed")

    with pytest.raises(ValueError, match="ann failed"):
        run_side_by_side([job("1"), job("2"), job("3")], [fail])
    assert "2" not in started and "3" not in started


def test_background_jobs_can_run_at_the_same_time_and_keep_their_order():
    barrier = threading.Barrier(2, timeout=5)

    def job(name):
        def run():
            barrier.wait()  # passes only when both jobs are running at once
            return name

        return run

    background, _ = run_side_by_side([job("1"), job("2")], [], background_workers=2)
    assert background == ["1", "2"]


def test_the_hook_runs_after_the_last_foreground_job_and_before_the_wait():
    events = []

    def job(name):
        def run():
            events.append(name)
            return name

        return run

    def slow_background():
        time.sleep(0.3)
        events.append("bg")
        return "bg"

    run_side_by_side(
        [slow_background], [job("a"), job("b")], after_foreground=lambda: events.append("hook")
    )
    assert events.index("hook") == events.index("b") + 1
    assert events.index("hook") < events.index("bg")


def test_a_failed_foreground_job_skips_the_hook_and_cancels_queued_background_jobs():
    started, hooked = [], []

    def job(name):
        def run():
            started.append(name)
            time.sleep(0.3)
            return name

        return run

    def fail():
        raise ValueError("ann failed")

    with pytest.raises(ValueError, match="ann failed"):
        run_side_by_side(
            [job("1"), job("2"), job("3")],
            [fail],
            background_workers=2,
            after_foreground=lambda: hooked.append(True),
        )
    assert "3" not in started and hooked == []


def test_a_failed_background_job_stops_the_queue_and_skips_the_hook():
    # B fails while the foreground job runs; a free worker must not start the queued jobs,
    # and the hook (which raises the CPU cap) must not run after the failure
    started: list[str] = []
    release, foreground_running, b_failed = threading.Event(), threading.Event(), threading.Event()
    hook: list[int] = []

    def slow():
        started.append("A")
        release.wait(5)
        return "A"

    def boom():
        foreground_running.wait(5)
        started.append("B")
        b_failed.set()
        raise RuntimeError("B failed")

    def later(name):
        def job():
            started.append(name)
            return name

        return job

    def foreground():
        foreground_running.set()
        b_failed.wait(5)
        time.sleep(0.2)  # time for a free worker to pick up the queued jobs
        release.set()
        return "F"

    with pytest.raises(RuntimeError, match="B failed"):
        run_side_by_side(
            [slow, boom, later("C"), later("D")],
            [foreground],
            background_workers=2,
            after_foreground=lambda: hook.append(1),
        )
    assert "C" not in started and "D" not in started
    assert hook == []
