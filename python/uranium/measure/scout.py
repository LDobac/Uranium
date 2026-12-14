from functools import cache

import numpy as np

from uranium import proto, tables
from uranium.measure.ops import is_army_type, type_id

FPS = 24
MAIN_TILES = 10
AT_4M, AT_6M, AT_1M, AT_8M = 5_760, 8_640, 1_440, 11_520
COMPLETED = 1
KEYS = ("scout_main_s", "scout_types_4m", "scout_types_6m", "barracks_s", "bunker_s", "scv_4m", "scv_min_1m", "army_s", "scv_8m")


@cache
def _kinds() -> tuple[frozenset, frozenset]:
    us = tables.units().values()
    buildings = frozenset(int(u["id"]) for u in us if "Building" in u["flags"])
    army = frozenset(int(u["id"]) for u in us if is_army_type(int(u["id"])))
    return buildings, army


def secs(frame: int) -> float:
    return frame / FPS


def opt_secs(frame: int | None) -> float | None:
    return None if frame is None else secs(frame)


class ScoutTracker:
    def __init__(self, me: int, enemies: list[int], own_start: tuple[int, int] | None, starts: list[tuple[int, int]]):
        self.me, self.enemies = me, np.array(sorted(enemies), np.int64)
        self.mains = [s for s in starts if own_start is None or tuple(s) != tuple(own_start)]
        self.scv, self.barracks, self.bunker = type_id("Terran_SCV"), type_id("Terran_Barracks"), type_id("Terran_Bunker")
        self.buildings, self.army = _kinds()
        self.main_frame: int | None = None
        self.types_4m: set[int] = set()
        self.types_6m: set[int] = set()
        self.barracks_frame: int | None = None
        self.bunker_frame: int | None = None
        self.scv_4m: int | None = None
        self.scv_8m: int | None = None
        self.scv_min: int | None = None
        self.army_frame: int | None = None
        self.last: int | None = None

    @classmethod
    def for_game(cls, info: bytes) -> "ScoutTracker":
        _, body, a = proto.decode(info)
        ps = a["players"]
        me = [p for p in ps if p["is_self"]]
        own = (int(me[0]["start_x"]), int(me[0]["start_y"])) if me and int(me[0]["start_x"]) >= 0 else None
        starts = [(int(t["x"]), int(t["y"])) for t in a["start_locations"]]
        return cls(int(me[0]["id"]) if me else int(body["self_player"]), [int(p["id"]) for p in ps if p["is_enemy"]], own, starts)

    def step(self, msg: bytes) -> None:
        _, body, a = proto.decode(msg)
        fr = int(body["frame"])
        if self.last is not None and fr < self.last:
            return
        self.last = fr
        u = a["units"]
        owner, ty = u["owner"].astype(np.int64), u["type"].astype(np.int64)
        mine = owner == self.me
        enemy = np.isin(owner, self.enemies)
        scvs = int(np.count_nonzero(mine & (ty == self.scv) & ((u["flags"] & COMPLETED) != 0)))
        if self.barracks_frame is None and np.any(mine & (ty == self.barracks)):
            self.barracks_frame = fr
        if self.bunker_frame is None and np.any(mine & (ty == self.bunker)):
            self.bunker_frame = fr
        if fr >= AT_1M:
            self.scv_min = scvs if self.scv_min is None else min(self.scv_min, scvs)
        if self.scv_4m is None and fr >= AT_4M:
            self.scv_4m = scvs
        if self.scv_8m is None and fr >= AT_8M:
            self.scv_8m = scvs
        if not enemy.any():
            return
        ety = ty[enemy]
        eb = np.array([t in self.buildings for t in ety.tolist()], bool)
        if eb.any():
            kinds = set(ety[eb].tolist())
            if fr <= AT_4M:
                self.types_4m |= kinds
            if fr <= AT_6M:
                self.types_6m |= kinds
            if self.main_frame is None and self.mains:
                tx = u["x"][enemy][eb].astype(np.int64) // 32
                tyy = u["y"][enemy][eb].astype(np.int64) // 32
                for sx, sy in self.mains:
                    if np.any((tx - sx) ** 2 + (tyy - sy) ** 2 <= MAIN_TILES * MAIN_TILES):
                        self.main_frame = fr
                        break
        if self.army_frame is None and any(t in self.army for t in ety.tolist()):
            self.army_frame = fr

    def record(self, final: bytes | None = None) -> dict:
        if final:
            self.step(final)
        s = opt_secs
        return {"scout_main_s": s(self.main_frame), "scout_types_4m": len(self.types_4m), "scout_types_6m": len(self.types_6m),
                "barracks_s": s(self.barracks_frame), "bunker_s": s(self.bunker_frame), "scv_4m": self.scv_4m, "scv_min_1m": self.scv_min,
                "army_s": s(self.army_frame), "scv_8m": self.scv_8m}


def held(metrics: dict, won: bool | None, end_frame: int | None) -> tuple[bool, bool]:
    held_s = (metrics.get("scv_min_1m") or 0) > 4
    if end_frame is not None and end_frame < AT_8M and won is not None:
        return held_s, bool(won)
    return held_s, (metrics.get("scv_8m") or 0) >= 8
