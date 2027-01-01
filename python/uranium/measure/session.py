from uranium.measure.ops import WINDOW_END, OpsTracker, obs_from_msg
from uranium.measure.scout import ScoutTracker


class SessionMetrics:
    def __init__(self, scout: ScoutTracker, ops: OpsTracker):
        self.scout, self.ops = scout, ops
        self.error: str | None = None

    @classmethod
    def for_game(cls, info: bytes, pre=None) -> "SessionMetrics":
        return cls(ScoutTracker.for_game(info), OpsTracker.for_game(info, pre))

    def step(self, msg: bytes) -> None:
        if self.error is None:
            try:
                self._step(msg)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"

    def _step(self, msg: bytes) -> None:
        self.scout.step(msg)
        if self.ops.last is None or self.ops.last < self.ops.play_until(WINDOW_END):
            self.ops.step(obs_from_msg(msg))

    def record(self, final: bytes | None = None) -> dict:
        if final:
            self.step(final)
        err = {} if self.error is None else {"metrics_error": self.error}
        return {**err, **self.scout.record(), **self.ops.record()}
