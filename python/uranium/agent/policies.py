import numpy as np

from uranium import proto
from uranium.agent.server import Frame, Game, Result

CMD_UNIT = 0
ORDERS = (0, 1, 3, 4)
ORD_HOLD, ORD_STOP = 3, 4


def act_msg(advance_frames: int, cmds: np.ndarray | None = None, pool: np.ndarray | None = None) -> bytes:
    body = np.zeros(1, proto.ACT)
    body[0]["advance_frames"] = advance_frames
    return proto.encode(proto.MSG_ACT, body, {"cmds": cmds, "unit_pool": pool})


class RandomPolicy:
    def __init__(self, seed: int = 0, advance_frames: int = 8, p_cmd: float = 0.5):
        self.seed = seed
        self.advance_frames = advance_frames
        self.p_cmd = p_cmd
        self.rng: dict[int, np.random.Generator] = {}
        self.me: dict[int, int] = {}

    def start(self, game: Game) -> None:
        _, info, _ = proto.decode(game.info)
        self.me[game.session] = int(info["self_player"])
        self.rng[game.session] = np.random.default_rng([self.seed, game.game_id, game.slot])

    def end(self, game: Game, result: Result) -> None:
        self.rng.pop(game.session, None)
        self.me.pop(game.session, None)

    def _one(self, f: Frame) -> bytes:
        rng = self.rng[f.game.session]
        _, body, a = proto.decode(f.msg)
        units = a["units"]
        own = units[units["owner"] == self.me[f.game.session]]
        if len(own) == 0 or rng.random() >= self.p_cmd:
            return act_msg(self.advance_frames)
        k = int(rng.integers(1, min(12, len(own)) + 1))
        ids = np.sort(rng.choice(own["id"].astype(np.int32), size=k, replace=False))
        cmd = np.zeros(1, proto.CMD)
        order = int(rng.choice(ORDERS))
        cmd[0]["kind"], cmd[0]["order"], cmd[0]["n_units"], cmd[0]["units_offset"] = CMD_UNIT, order, k, 0
        cmd[0]["unit"], cmd[0]["target_unit"] = -1, -1
        if order not in (ORD_HOLD, ORD_STOP):
            cmd[0]["x"] = int(rng.integers(0, int(body["width_tiles"]) * 32))
            cmd[0]["y"] = int(rng.integers(0, int(body["height_tiles"]) * 32))
        return act_msg(self.advance_frames, cmd, ids)

    def act(self, batch: list[Frame]) -> list[bytes]:
        return [self._one(f) for f in batch]
