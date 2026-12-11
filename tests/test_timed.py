"""hepsimbench.bench.timed: one synchronised timed call that keeps its result."""
from hepsimbench import bench


def test_timed_returns_result_and_syncs():
    ticks = iter([1.0, 3.5])
    seen = []
    out, dt = bench.timed(lambda a, b=0: a + b, 2, b=3, sync=seen.append, clock=lambda: next(ticks))
    assert out == 5 and dt == 2.5 and seen == [5]
    ticks = iter([0.0, 1.0])
    out, dt = bench.timed(lambda: "x", sync=None, clock=lambda: next(ticks))
    assert out == "x" and dt == 1.0
