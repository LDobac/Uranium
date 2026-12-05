"""T0 feedback simulator for 062-AC2 digests. Rebuild the fixture after an intended T0 change: --write."""

import argparse
import json
from pathlib import Path

import numpy as np

from uranium import proto

OURS, THEIRS = (10, 10), (110, 110)
COMPLETED, CARRYING, IDLE, TRAINING, BEING_CONSTRUCTED = 1, 1 << 8, 1 << 10, 1 << 13, 1 << 14
DONE = COMPLETED | IDLE
MARINE, SCV, DROPSHIP, CC, DEPOT, REFINERY, BARRACKS, FACTORY, STARPORT, CONTROL_TOWER = 0, 7, 11, 106, 109, 110, 111, 113, 114, 115
BUNKER, SIEGE_TANK, MACHINE_SHOP = 125, 5, 120
ZERGLING, MUTALISK, LARVA, DRONE, OVERLORD, HATCHERY, LAIR, HIVE, SPIRE, SPAWNING_POOL, EXTRACTOR = 37, 43, 35, 41, 42, 131, 132, 133, 141, 142, 149
DARK_TEMPLAR, PROBE, ZEALOT, NEXUS, PYLON, ASSIMILATOR, GATEWAY, CITADEL, CYBERNETICS_CORE, TEMPLAR_ARCHIVES = 61, 64, 65, 154, 156, 157, 160, 163, 164, 165
MINERALS, GEYSER = (176, 177, 178), 188
CMD_BUILD, CMD_ADDON, CMD_TRAIN, CMD_MORPH, CMD_RESEARCH = 1, 2, 3, 4, 5
TYPES = {
    "terran": (CC, SCV, BARRACKS, MARINE),
    "protoss": (NEXUS, PROBE, GATEWAY, ZEALOT),
    "zerg": (HATCHERY, DRONE, SPAWNING_POOL, ZERGLING),
}
ONES = proto.pack_bits(np.ones(128 * 128, np.uint8))
ZEROS = proto.pack_bits(np.zeros(128 * 128, np.uint8))


def is_building(t):
    return 106 <= t <= 175 and t != 153


def is_worker(t):
    return t in (SCV, PROBE, DRONE)


def is_refinery(t):
    return t in (REFINERY, EXTRACTOR, ASSIMILATOR)


def is_depot(t):
    return t in (CC, NEXUS, HATCHERY, LAIR, HIVE)


def cost(t):
    if t in (DEPOT, PYLON, OVERLORD):
        return 100
    if t in (BARRACKS, GATEWAY):
        return 150
    if t == SPAWNING_POOL:
        return 200
    if t in (CC, NEXUS):
        return 400
    if t == HATCHERY:
        return 300
    if t in (REFINERY, ASSIMILATOR, BUNKER, ZEALOT, DROPSHIP, MUTALISK):
        return 100
    if t in (FACTORY, SPIRE, CYBERNETICS_CORE):
        return 200
    if t in (STARPORT, LAIR, CITADEL, TEMPLAR_ARCHIVES, SIEGE_TANK):
        return 150
    if t in (CONTROL_TOWER, MACHINE_SHOP):
        return 50
    if t == DARK_TEMPLAR:
        return 125
    return 50


def gas_cost(t):
    if t in (FACTORY, STARPORT, DROPSHIP, LAIR, MUTALISK, CITADEL, DARK_TEMPLAR, SIEGE_TANK):
        return 100
    if t == SPIRE:
        return 150
    if t == TEMPLAR_ARCHIVES:
        return 200
    if t in (CONTROL_TOWER, MACHINE_SHOP):
        return 50
    return 0


def supply_cost(t):
    return 4 if t in (ZEALOT, DARK_TEMPLAR, MUTALISK, DROPSHIP, SIEGE_TANK) else 2


def tile_size(t):
    if t in (CC, BARRACKS, NEXUS, GATEWAY, HATCHERY, LAIR, HIVE):
        return 4, 3
    if t in (DEPOT, BUNKER, SPAWNING_POOL, CYBERNETICS_CORE, CITADEL, TEMPLAR_ARCHIVES):
        return 3, 2
    if t in (PYLON, SPIRE, CONTROL_TOWER):
        return 2, 2
    if t in (REFINERY, EXTRACTOR, ASSIMILATOR, GEYSER):
        return 4, 2
    if t in MINERALS:
        return 2, 1
    if is_building(t):
        return 4, 3
    return 1, 1


def building_tile(u):
    w, h = tile_size(u["type"])
    return max(u["x"] - w * 16, 0) // 32, max(u["y"] - h * 16, 0) // 32


def depot_center(t):
    return t[0] * 32 + 64, t[1] * 32 + 48


def unit(uid, owner, ty, pos, hp, fl, addon=False):
    return {"id": uid, "owner": owner, "type": ty, "x": pos[0], "y": pos[1], "hp": hp, "flags": fl, "has_addon": addon}


def within(a, b):
    dx, dy = a[0] - b[0], a[1] - b[1]
    return dx * dx + dy * dy <= 160 * 160


class Sim:
    def __init__(self, me: str, enemy: str, horizon: int = 14400, waves=((4000, 5000, 4), (9000, 9800, 8)),
                 enemy_main=(2800, 3100), pool_hp: int | None = None, extra_supply: int = 0, addon_tiles: tuple | None = None, income: tuple = (4, 10)):
        self.me, self.enemy, self.horizon, self.waves, self.enemy_main, self.pool_hp = me, enemy, horizon, waves, enemy_main, pool_hp
        self.extra_supply = extra_supply
        self.addon_tiles = addon_tiles
        self.income = income
        main, worker, _, _ = TYPES[me]
        h = depot_center(OURS)
        self.units = [unit(1, 0, main, h, 1500, DONE)]
        self.units += [unit(3 + k, 11, 176, (h[0] - 200, h[1] - 48 + k * 32), 0, DONE) for k in range(4)]
        self.units.append(unit(9, 11, GEYSER, (h[0] + 200, h[1] - 100), 0, DONE))
        self.units += [unit(100 + i, 0, worker, (h[0] - 100, h[1] + 10 * i), 40, DONE) for i in range(4)]
        if me == "zerg":
            self.units.append(unit(20, 0, OVERLORD, (h[0], h[1] - 120), 200, DONE))
        self.pending, self.techs, self.addons = [], [], []
        self.minerals, self.gas, self.tech, self.next_id = 50, 0, 0, 1000

    def mine(self):
        return [u for u in self.units if u["owner"] == 0]

    def spend(self, ty):
        m, g = cost(ty), gas_cost(ty)
        if self.minerals >= m and self.gas >= g:
            self.minerals -= m
            self.gas -= g
            return True
        return False

    def add(self, ty, pos, ready, building):
        uid = self.next_id
        self.next_id += 1
        self.units.append(unit(uid, 0, ty, pos, 30, BEING_CONSTRUCTED if building else 0))
        self.pending.append((ready, uid, ty))

    def find(self, uid):
        return next((u for u in self.units if u["id"] == uid and u["owner"] == 0), None)

    def apply(self, n, act_msg: bytes):
        _, _, a = proto.decode(act_msg)
        for c in a["cmds"]:
            k, u, ty = int(c["kind"]), int(c["unit"]), int(c["type"])
            if k == CMD_BUILD:
                if self.find(u) is None or not self.spend(ty):
                    continue
                w, h = tile_size(ty)
                self.add(ty, (int(c["x"]) * 32 + w * 16, int(c["y"]) * 32 + h * 16), n + 320, True)
                if self.me == "zerg":
                    self.units = [x for x in self.units if x["id"] != u]
            elif k == CMD_ADDON:
                b = self.find(u)
                if b is None or not self.spend(ty):
                    continue
                bt = building_tile(b)
                t = (bt[0] + 4, bt[1] + 1)
                w, h = self.addon_tiles or tile_size(ty)
                self.add(ty, (t[0] * 32 + w * 16, t[1] * 32 + h * 16), n + 240, True)
                self.addons.append((n + 240, u))
            elif k == CMD_TRAIN:
                b = self.find(u)
                if b is None or not self.spend(ty):
                    continue
                j = self.next_id % 16
                self.add(ty, (b["x"] + 40 + (j % 8) * 8, b["y"] + 60 + (j // 8) * 8), n + 160, False)
            elif k == CMD_MORPH:
                x = self.find(u)
                if x is None or not self.spend(ty):
                    continue
                x["flags"] = 0
                self.pending.append((n + 200, u, ty))
            elif k == CMD_RESEARCH:
                if self.minerals >= 100 and self.gas >= 100:
                    self.minerals -= 100
                    self.gas -= 100
                    self.techs.append((n + 480, ty))

    def tick(self, n):
        rest = []
        for ready, uid, ty in self.pending:
            if ready <= n:
                x = next((u for u in self.units if u["id"] == uid), None)
                if x is not None:
                    x["type"], x["flags"], x["hp"] = ty, DONE, 500 if is_building(ty) else 40
            else:
                rest.append((ready, uid, ty))
        self.pending = rest
        for ready, t in self.techs:
            if ready <= n:
                self.tech |= 1 << (t % 64)
        self.techs = [t for t in self.techs if t[0] > n]
        for ready, parent in self.addons:
            if ready <= n:
                x = next((u for u in self.units if u["id"] == parent), None)
                if x is not None:
                    x["has_addon"] = True
        self.addons = [a for a in self.addons if a[0] > n]
        workers = sum(1 for u in self.mine() if is_worker(u["type"]) and u["flags"] & COMPLETED)
        refineries = sum(1 for u in self.mine() if is_refinery(u["type"]) and u["flags"] & COMPLETED)
        self.minerals += self.income[0] * workers + self.income[1]
        self.gas += 16 * min(refineries, 2)
        if self.me == "zerg":
            for h in [(u["x"], u["y"]) for u in self.mine() if is_depot(u["type"]) and u["flags"] & COMPLETED]:
                larvae = sum(1 for u in self.units if u["owner"] == 0 and u["type"] == LARVA and within((u["x"], u["y"]), h))
                if larvae < 3 and n % 96 == 0:
                    uid = self.next_id
                    self.next_id += 1
                    self.units.append(unit(uid, 0, LARVA, (h[0] - 20 + 8 * larvae, h[1] + 40), 25, DONE))

    def supply(self):
        total = used = 0
        for u in self.mine():
            t, done = u["type"], u["flags"] & COMPLETED
            if is_depot(t) and done:
                total += 20
            elif t in (DEPOT, PYLON, OVERLORD) and done:
                total += 16
            elif not is_building(t) and t not in (LARVA, OVERLORD):
                used += supply_cost(t)
        return used, min(total + self.extra_supply, 400)

    def frame(self, n) -> tuple[bytes, list[dict]]:
        units = [dict(u) for u in self.units]
        if n % 96 == 0:
            for u in [u for u in units if u["owner"] == 0 and is_worker(u["type"])][:2]:
                u["flags"] |= CARRYING
        main, worker, production, army = TYPES[self.enemy]
        m, h = depot_center(THEIRS), depot_center(OURS)
        if self.enemy_main[0] <= n < self.enemy_main[1]:
            units.append(unit(80, 1, main, m, 1000, DONE))
            pool = self.pool_hp is not None and production == SPAWNING_POOL
            units.append(unit(81, 1, production, (m[0] + 160, m[1]), self.pool_hp if pool else 600, BEING_CONSTRUCTED if pool else DONE))
            units += [unit(85 + i, 1, worker, (m[0] - 80, m[1] + 10 * i), 40, DONE) for i in range(5)]
        for k, (a, b, cnt) in enumerate(self.waves):
            if a <= n < b:
                base = 90 if k == 0 else 60
                off = (160, 128) if k == 0 else (300, 200)
                hp = 40 if k == 0 else 60
                units += [unit(base + i, 1, army, (h[0] + off[0] + 10 * i, h[1] + off[1]), hp, DONE) for i in range(cnt)]
        used, total = self.supply()
        recs = np.zeros(len(units), proto.UNIT)
        for name in proto.UNIT_ID_FIELDS + ("order_x", "order_y"):
            recs[name] = proto.ID_NONE
        recs["build_queue"] = proto.UNIT_TYPE_NONE
        recs["build_type"] = proto.UNIT_TYPE_NONE
        recs["rally_x"] = recs["rally_y"] = proto.POS_NONE
        for i, u in enumerate(units):
            for k in ("id", "owner", "type", "x", "y", "hp", "flags", "has_addon"):
                recs[i][k] = u[k]
        body = np.zeros(1, proto.RAW_FRAME)
        body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = n, 128, 128
        st = body[0]["self_state"]
        st["minerals"], st["gas"], st["supply_used"], st["supply_total"], st["tech"] = self.minerals, self.gas, used, total, self.tech
        msg = proto.encode(proto.MSG_RAW_FRAME, body, {"units": recs, "visibility": ONES, "explored": ZEROS, "creep": ONES})
        return msg, units


def run(bot, sim: Sim, on_frame=None):
    n = 8
    while n <= sim.horizon:
        sim.tick(n)
        msg, units = sim.frame(n)
        act = bot.act(msg)
        if on_frame is not None:
            on_frame(n, sim, units, act)
        sim.apply(n, act)
        n += 8


BUILDS = ("standard", "zerg_rush", "terran_drop", "protoss_dt", "zerg_muta", "terran_react", "terran_tp")
RACES = ("terran", "protoss", "zerg")
SCENARIOS = {f"{b}/{m}/{e}": (b, m, e, {}) for b in BUILDS for m in RACES for e in RACES}
SCENARIOS["tank/terran_tp/terran/protoss"] = ("terran_tp", "terran", "protoss", {"addon_tiles": (2, 2)})
SCENARIOS["rushdef/terran_react/terran/zerg"] = ("terran_react", "terran", "zerg", {"income": (0, 3)})

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "t0_sim_062_ac2.json"
REGENERATE = "PYTHONPATH=python:tests/python python tests/python/t0_sim.py --write"


def digest(key: str) -> tuple[str, int]:
    from uranium import t0
    import test_t0 as tt

    build, me, enemy, kw = SCENARIOS[key]
    lines = []
    surrenders = 0

    def on(n, sim, units, act):
        nonlocal surrenders
        _, body, _ = proto.decode(act)
        surrenders += int(body["surrender"])
        lines.append(f"{n} {tt.act_debug(act)}")

    with t0.T0Bot(tt.game_info(enemy, me), build, **tt.HINTS) as bot:
        run(bot, Sim(me, enemy, **kw), on)
    return f"{tt.fnv1a64(chr(10).join(lines).encode()):016x}", surrenders


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help=f"write {FIXTURE.name}")
    a = p.parse_args()
    out = {}
    for key in SCENARIOS:
        h, surrenders = digest(key)
        if surrenders:
            raise SystemExit(f"{key}: T0 surrendered")
        out[key] = h
    doc = {"regenerate": REGENERATE, "digests": dict(sorted(out.items()))}
    if a.write:
        FIXTURE.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"scenarios": len(out), "distinct": len(set(out.values()))}))


if __name__ == "__main__":
    main()
