import math

FLOOR = 1e-2


def norm(d: dict) -> float:
    return math.sqrt(sum(float(v.pow(2).sum()) for v in d.values()))


def assert_grads_close(got: dict, want: dict, whole: float, each: float) -> None:
    assert got.keys() == want.keys()
    total = norm(want)
    gap = {k: float((got[k] - v).norm()) for k, v in want.items()}
    assert math.sqrt(sum(x * x for x in gap.values())) <= whole * total
    bad = {k: x / max(float(want[k].norm()), FLOOR * total) for k, x in gap.items()}
    worst = max(bad, key=bad.get)
    assert bad[worst] <= each, (worst, bad[worst])
