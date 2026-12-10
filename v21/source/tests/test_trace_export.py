"""Unit checks for trace integrity using mocks; NOT scientific simulation evidence."""
from types import SimpleNamespace
import pandas as pd

from simshift_q.simulation.trace_export import TraceProbe, validate_trace


class Clock:
    time = 0
    def now(self):
        return self.time


def router(states):
    memory_manager = [SimpleNamespace(state=s) for s in states]
    return SimpleNamespace(resource_manager=SimpleNamespace(memory_manager=memory_manager))


def test_samples_and_delivery_deltas():
    clock = Clock()
    routers = {"r1": router(["RAW", "OCCUPIED"]), "r2": router(["RAW", "RAW"]), "r3": router(["ENTANGLED", "RAW"])}
    app = SimpleNamespace(memory_counter=0, reservation_result=False)
    probe = TraceProbe(clock, routers, app, "test", 31)
    clock.time = 999
    probe.capture(1, 1000)
    app.memory_counter = 2
    app.reservation_result = True
    clock.time = 1999
    probe.capture(2, 2000)
    df = pd.DataFrame(probe.rows)
    validate_trace(df, 2)
    assert df["new_delivered_pairs"].tolist() == [0, 2]
    assert df["r1_nonraw_fraction"].tolist() == [0.5, 0.5]
    assert df["r3_entangled_memories"].tolist() == [1, 1]


def test_invalid_delta_is_rejected():
    clock = Clock()
    routers = {n: router(["RAW"]) for n in ("r1", "r2", "r3")}
    app = SimpleNamespace(memory_counter=1, reservation_result=True)
    probe = TraceProbe(clock, routers, app, "test", 31)
    clock.time = 9
    probe.capture(1, 10)
    app.memory_counter = 0
    clock.time = 19
    import pytest
    with pytest.raises(AssertionError, match="decreased"):
        probe.capture(2, 20)
