from functools import cache

import numpy as np

from uranium import proto, tables

W, H = 96, 96
SELF, ENEMY, NEUTRAL = 0, 1, 11
COMPLETED, CONSTRUCTING, LIFTED, CLOAKED, CARRYING, LOADED = 1, 1 << 1, 1 << 6, 1 << 4, 1 << 8, 1 << 9


@cache
def _names() -> dict:
    return {u["name"]: u for u in tables.units().values()}


def ty(name: str) -> int:
    return int(_names()[name]["id"])


def utype(name: str) -> dict:
    return _names()[name]


@cache
def order(name: str) -> int:
    return next(int(r["id"]) for r in tables.rows("order_types") if r["name"] == name)


@cache
def action(name: str) -> int:
    return next(int(r["id"]) for r in tables.rows("actions") if r["name"] == name)


def actions() -> list:
    return tables.rows("actions")


def is_building(name: str) -> bool:
    return "Building" in utype(name)["flags"]


def is_resource(name: str) -> bool:
    return "ResourceContainer" in utype(name)["flags"]


def game_info(size=(W, H), starts=((10, 10), (80, 80)), enemy_race=0, heights=True) -> bytes:
    w, h = size
    n = w * h
    players = np.zeros(2, proto.PLAYER)
    players[0] = (SELF, 1, 1, 0, starts[0][0], starts[0][1], b"a")
    players[1] = (ENEMY, enemy_race, 0, 1, starts[1][0], starts[1][1], b"b")
    body = np.zeros(1, proto.GAME_INFO)
    body[0]["map_name"] = b"synthetic"
    body[0]["width_tiles"], body[0]["height_tiles"], body[0]["self_player"] = w, h, SELF
    height = (np.arange(n) % 6).astype(np.uint8) if heights else np.zeros(n, np.uint8)
    arrays = {"players": players, "walkable": proto.pack_bits(np.ones(n * 16, np.uint8)), "buildable": proto.pack_bits(np.ones(n, np.uint8)),
              "ground_height": height, "start_locations": np.array(list(starts), proto.TILE)}
    return proto.encode(proto.MSG_GAME_INFO, body, arrays)


class Builder:
    def __init__(self):
        self.units = []
        self.next = 1

    def add(self, owner: int, name: str, tile, **kw) -> int:
        t = utype(name)
        if is_building(name) or is_resource(name):
            x, y = tile[0] * 32 + t["tile_width"] * 16, tile[1] * 32 + t["tile_height"] * 16
        else:
            x, y = tile[0] * 32 + 16, tile[1] * 32 + 16
        u = np.zeros(1, proto.UNIT)[0]
        uid = self.next
        self.next += 1
        u["id"], u["owner"], u["type"], u["x"], u["y"] = uid, owner, t["id"], x, y
        u["hp"], u["shield"] = min(t["max_hp"], 65535), t["max_shields"]
        u["energy"] = 200 if t["max_energy"] > 0 else 0
        u["order"] = order("None")
        for k in proto.UNIT_ID_FIELDS:
            u[k] = -1
        u["order_x"] = u["order_y"] = -1
        u["flags"] = COMPLETED
        u["build_queue"] = ty("None")
        u["resources"] = 1500 if is_resource(name) else 0
        for k, v in kw.items():
            u[k] = v
        self.units.append(u)
        return uid

    def get(self, uid: int):
        return next(u for u in self.units if u["id"] == uid)

    def array(self) -> np.ndarray:
        return np.array(self.units, proto.UNIT) if self.units else np.zeros(0, proto.UNIT)


def bits(w: int, h: int, fn=None) -> np.ndarray:
    if fn is None:
        return proto.pack_bits(np.ones(w * h, np.uint8))
    yy, xx = np.mgrid[0:h, 0:w]
    return proto.pack_bits(fn(xx, yy).astype(np.uint8).reshape(-1))


def frame(n: int, units, techs: bool = False, size=(W, H), visible=None, explored=None, creep=None, effects=None, events=None,
          minerals=10_000, gas=10_000, supply=(40, 200)) -> bytes:
    w, h = size
    body = np.zeros(1, proto.RAW_FRAME)
    body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = n, w, h
    s = body[0]["self_state"]
    s["minerals"], s["gas"], s["supply_used"], s["supply_total"] = minerals, gas, supply[0], supply[1]
    s["tech"] = (2**64 - 1) >> 17 if techs else 0
    arr = units.array() if isinstance(units, Builder) else (np.array(units, proto.UNIT) if len(units) else np.zeros(0, proto.UNIT))
    arrays = {"units": arr, "visibility": bits(w, h, visible), "explored": bits(w, h, explored),
              "creep": bits(w, h, creep if creep is not None else (lambda x, y: np.zeros_like(x)))}
    if effects is not None:
        arrays["effects"] = effects
    if events is not None:
        arrays["events"] = events
    return proto.encode(proto.MSG_RAW_FRAME, body, arrays)


def rich_units() -> Builder:
    b = Builder()
    b.add(SELF, "Terran_Command_Center", (10, 10), has_addon=1)
    b.add(SELF, "Terran_Comsat_Station", (14, 11))
    b.add(SELF, "Terran_Command_Center", (10, 20))
    b.add(SELF, "Terran_Command_Center", (60, 60), flags=COMPLETED | LIFTED)
    rax = b.add(SELF, "Terran_Barracks", (20, 10), remaining_train=100)
    b.get(rax)["build_queue"][0] = ty("Terran_Marine")
    b.add(SELF, "Terran_Barracks", (20, 40))
    b.add(SELF, "Terran_Barracks", (60, 70), flags=COMPLETED | LIFTED)
    b.add(SELF, "Terran_Academy", (20, 15))
    b.add(SELF, "Terran_Academy", (20, 50), remaining_research=100, order=order("ResearchTech"))
    b.add(SELF, "Terran_Engineering_Bay", (20, 20))
    b.add(SELF, "Terran_Engineering_Bay", (20, 55), remaining_research=100, order=order("Upgrade"))
    b.add(SELF, "Terran_Armory", (26, 20))
    b.add(SELF, "Terran_Factory", (26, 10), has_addon=1)
    b.add(SELF, "Terran_Machine_Shop", (30, 11))
    b.add(SELF, "Terran_Factory", (26, 30))
    b.add(SELF, "Terran_Starport", (36, 10), has_addon=1)
    b.add(SELF, "Terran_Control_Tower", (40, 11))
    b.add(SELF, "Terran_Starport", (36, 20))
    b.add(SELF, "Terran_Starport", (46, 10), has_addon=1)
    b.add(SELF, "Terran_Control_Tower", (50, 11), flags=0)
    b.add(SELF, "Terran_Science_Facility", (36, 30), has_addon=1)
    b.add(SELF, "Terran_Physics_Lab", (40, 31))
    b.add(SELF, "Terran_Science_Facility", (46, 30))
    b.add(SELF, "Terran_Science_Facility", (36, 40), has_addon=1)
    b.add(SELF, "Terran_Covert_Ops", (40, 41))
    b.add(SELF, "Terran_Command_Center", (46, 40), has_addon=1)
    b.add(SELF, "Terran_Nuclear_Silo", (50, 41), nuke_armed=1)
    b.add(SELF, "Terran_Command_Center", (46, 50), has_addon=1)
    b.add(SELF, "Terran_Nuclear_Silo", (50, 51))
    b.add(SELF, "Terran_Bunker", (20, 25))
    b.add(SELF, "Terran_Refinery", (2, 30))
    b.add(SELF, "Terran_Supply_Depot", (26, 40), flags=0, remaining_build=200)
    b.add(SELF, "Terran_SCV", (16, 16))
    b.add(SELF, "Terran_SCV", (17, 16), flags=COMPLETED | CARRYING)
    b.add(SELF, "Terran_Marine", (18, 18))
    b.add(SELF, "Terran_Marine", (18, 19), hp=20)
    locked = b.add(SELF, "Terran_Marine", (18, 20))
    b.get(locked)["timers"][0] = 50
    b.add(SELF, "Terran_Firebat", (19, 18))
    b.add(SELF, "Terran_Medic", (19, 19))
    b.add(SELF, "Terran_Ghost", (19, 20))
    b.add(SELF, "Terran_Vulture", (19, 21), spider_mines=3)
    b.add(SELF, "Terran_Siege_Tank_Tank_Mode", (19, 22))
    b.add(SELF, "Terran_Siege_Tank_Siege_Mode", (19, 23))
    b.add(SELF, "Terran_Goliath", (19, 24), hp=50)
    b.add(SELF, "Terran_Wraith", (22, 18))
    b.add(SELF, "Terran_Wraith", (22, 19), flags=COMPLETED | CLOAKED)
    ship = b.add(SELF, "Terran_Dropship", (22, 20))
    b.add(SELF, "Terran_Marine", (22, 20), loaded_in=ship, flags=COMPLETED | LOADED)
    b.add(SELF, "Terran_Science_Vessel", (22, 21))
    b.add(SELF, "Terran_Battlecruiser", (22, 22))
    b.add(SELF, "Terran_Valkyrie", (22, 23))
    b.add(NEUTRAL, "Resource_Mineral_Field", (4, 4))
    b.add(NEUTRAL, "Resource_Vespene_Geyser", (2, 40))
    b.add(ENEMY, "Zerg_Zergling", (70, 70))
    b.add(ENEMY, "Protoss_Dragoon", (71, 70))
    b.add(ENEMY, "Zerg_Hatchery", (80, 80))
    return b
