import logging

import pytest

from vdbench import config as C
from vdbench import latency

torch = pytest.importorskip("torch")
LOG = logging.getLogger("lat")


@pytest.fixture
def cuda_stub(monkeypatch):
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3e9)


class Clock:
    """Each call advances by the next duration; the timed region is clock() before and after one generate call."""

    def __init__(self, durations):
        self.t, self.durations, self.calls = 0.0, iter(durations), 0

    def __call__(self):
        self.calls += 1
        if self.calls % 2 == 0:
            self.t += next(self.durations)
        return self.t


def test_warmups_are_run_but_not_recorded_and_durations_come_from_the_clock(cuda_stub):
    events = []
    cfg = C.Config("c", "wan_base", 4, 1.0)
    rows = latency.measure(
        lambda c, p: events.append("gen"),
        cfg,
        {"id": "h01"},
        LOG,
        warmup=3,
        reps=4,
        clock=Clock([1.0, 2.0, 3.0, 4.0]),
        sync=lambda: events.append("sync"),
    )
    assert events.count("gen") == 7  # 3 warm-ups + 4 timed
    assert [r["rep"] for r in rows] == [1, 2, 3, 4]
    assert [r["latency_s"] for r in rows] == [1.0, 2.0, 3.0, 4.0]
    assert all(r["peak_mem_gb"] == pytest.approx(3.0) for r in rows)


def test_synchronize_surrounds_every_timed_call(cuda_stub):
    events = []
    cfg = C.Config("c", "wan_base", 1, 1.0)
    latency.measure(lambda c, p: events.append("gen"), cfg, {}, LOG, warmup=0, reps=2, clock=Clock([1, 1]), sync=lambda: events.append("sync"))
    gens = [i for i, e in enumerate(events) if e == "gen"]
    assert all(events[i - 1] == "sync" and events[i + 1] == "sync" for i in gens)


def test_defaults_follow_the_protocol_in_config(cuda_stub):
    n = []
    latency.measure(lambda c, p: n.append(1), C.Config("c", "wan_base", 1, 1.0), {}, LOG, clock=Clock([1.0] * C.LATENCY_REPS), sync=lambda: None)
    assert len(n) == C.LATENCY_WARMUP + C.LATENCY_REPS == 13
