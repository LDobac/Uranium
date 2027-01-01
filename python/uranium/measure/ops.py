import math
from dataclasses import asdict, dataclass, field
from functools import cache

from uranium import proto, tables

FPS = 24.0
WINDOW_END = 14_400
RUSH_BEFORE = 7_200
RUSH_WINDOW = 2_160
INC_AT = (5_760, 8_640, 11_520, 14_400)
MINUTE = 1_440
TILE = 32
BASE_RADIUS = 12 * TILE
RUSH_RADIUS = 12 * TILE
MLINE_WIDTH = 32.0
SPOT_RADIUS = 3 * TILE
SAT_PER_FIELD = 3
PULL_MIN = 3
SUPPLY_CAP = 400
TRIP = 8
FIELD_MATCH = 32
NO_TYPE = proto.UNIT_TYPE_NONE
NEUTRAL = 11

COMPLETED, CONSTRUCTING, LIFTED, CARRYING, LOADED, IDLE, TRAINING = 1 << 0, 1 << 1, 1 << 6, 1 << 8, 1 << 9, 1 << 10, 1 << 13
EV_DESTROY = 1
GAS_TYPES = ("Terran_Refinery", "Protoss_Assimilator", "Zerg_Extractor", "Resource_Vespene_Geyser")
NOT_ARMY = ("Zerg_Larva", "Zerg_Egg", "Zerg_Lurker_Egg", "Zerg_Cocoon", "Zerg_Overlord")


@dataclass
class OpsMetrics:
    end_s: float = 0.0
    mined: int = 0
    gas: int = 0
    inc_4m: float | None = None
    inc_6m: float | None = None
    inc_8m: float | None = None
    inc_10m: float | None = None
    inc_scv_4m: float | None = None
    inc_scv_6m: float | None = None
    inc_scv_8m: float | None = None
    inc_scv_10m: float | None = None
    mline_bldg_n: int = 0
    mline_bldg_s: float = 0.0
    cc_lift_s: float = 0.0
    stranded_scv_s: float = 0.0
    idle_scv_s: float = 0.0
    oversat_scv_s: float = 0.0
    sblock_s: float = 0.0
    sblock_n: int = 0
    sblock_first_s: float | None = None
    float_min_rs: float = 0.0
    float_gas_rs: float = 0.0


@dataclass
class FieldCheck:
    depleted: int = 0
    fields: int = 0
    unknown_fields: int = 0
    scvs: int = 0
    scvs_max: int = 0
    carrying: int = 0
    lost_cargo: int = 0


@dataclass
class RushCombat:
    in_s: float = 0.0
    enemy_max: int = 0
    pull_s: float | None = None
    pull_max: int = 0
    scv_move_max: int = 0
    scv_lost: int = 0
    kills: int = 0
    bunker_marines_max: int = 0
    bunker_load_s: float | None = None
    bunker_empty_s: float = 0.0
    focus_hhi: float | None = None
    focus_obs: int = 0


@dataclass
class Unit:
    id: int
    owner: int
    type: int
    pos: tuple[int, int]
    flags: int = 0
    order: int = 0xFFFF
    order_target: int | None = None
    order_pos: tuple[int, int] | None = None
    resources: int = 0
    loaded_in: int | None = None
    build_queue: tuple = (NO_TYPE,) * 5

    def has(self, f: int) -> bool:
        return self.flags & f != 0


@dataclass
class Obs:
    frame: int
    units: list
    destroyed: list = field(default_factory=list)
    minerals: int = 0
    gas: int = 0
    supply_used: int = 0
    supply_total: int = 0


_UNIT_COLS = ("id", "owner", "type", "x", "y", "flags", "order", "order_target", "order_x", "order_y", "resources", "loaded_in", "build_queue")


def obs_from_msg(raw: bytes) -> Obs:
    _, body, a = proto.decode(raw)
    u = a["units"]
    us = [Unit(i, own, ty, (x, y), fl, o, None if tgt == proto.ID_NONE else tgt, None if ox < 0 or oy < 0 else (ox, oy), res,
               None if ld == proto.ID_NONE else ld, tuple(q))
          for i, own, ty, x, y, fl, o, tgt, ox, oy, res, ld, q in zip(*(u[k].tolist() for k in _UNIT_COLS))]
    ev = a["events"]
    dead = ev["unit"][ev["kind"] == EV_DESTROY].tolist()
    st = body["self_state"]
    return Obs(int(body["frame"]), us, dead, int(st["minerals"]), int(st["gas"]), int(st["supply_used"]), int(st["supply_total"]))


@cache
def _by_name() -> dict:
    return {u["name"]: u for u in tables.units().values()}


def type_id(name: str) -> int:
    u = _by_name().get(name)
    return 0xFFFF if u is None else int(u["id"])


def order(name: str) -> int:
    try:
        return tables.order_id(name)
    except StopIteration:
        return 0xFFFF


def _t(ty: int) -> dict | None:
    return tables.units().get(ty)


def _flag(ty: int, f: str) -> bool:
    t = _t(ty)
    return t is not None and f in t["flags"]


@cache
def is_mineral_type(ty: int) -> bool:
    t = _t(ty)
    return t is not None and t["name"].startswith("Resource_Mineral_Field")


@cache
def is_gas_type(ty: int) -> bool:
    t = _t(ty)
    return t is not None and t["name"] in GAS_TYPES


@cache
def is_army_type(ty: int) -> bool:
    t = _t(ty)
    if t is None:
        return False
    return not ("Worker" in t["flags"] or "Building" in t["flags"] or t["name"].startswith("Spell_") or t["name"] in NOT_ARMY)


@cache
def is_ground_army_type(ty: int) -> bool:
    return is_army_type(ty) and not _flag(ty, "Flyer")


def d2(a, b) -> int:
    dx, dy = a[0] - b[0], a[1] - b[1]
    return dx * dx + dy * dy


def within(a, b, r: int) -> bool:
    return d2(a, b) <= r * r


def footprint(ty: int, pos) -> tuple[int, int, int, int]:
    t = _t(ty)
    w, h = (max(int(t["tile_width"]), 1), max(int(t["tile_height"]), 1)) if t is not None else (1, 1)
    return (pos[0] - w * 16) // 32, (pos[1] - h * 16) // 32, w, h


def overlap(lo: int, hi: int, a: int, b: int) -> int:
    return max(min(hi, b) - max(lo, a), 0)


def secs(frames: int) -> float:
    return frames / FPS


def seg_dist(p, a, b) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    t = min(max(((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / l2, 0.0), 1.0) if l2 > 0 else 0.0
    qx, qy = a[0] + t * vx, a[1] + t * vy
    return math.sqrt((p[0] - qx) ** 2 + (p[1] - qy) ** 2)


@dataclass
class _Field:
    pos: tuple[int, int]
    amount: int
    id: int | None = None
    init: int | None = None


@dataclass
class _Rush:
    entry: int
    enemy_max: int = 0
    pull_frame: int | None = None
    pull_max: int = 0
    move_max: int = 0
    scv_lost: int = 0
    kills: int = 0
    marines_max: int = 0
    load_frame: int | None = None
    empty: int = 0
    hhi_sum: float = 0.0
    hhi_n: int = 0

    def end(self) -> int:
        return self.entry + RUSH_WINDOW


MINERAL, GAS = "m", "g"


class OpsTracker:
    def __init__(self, me: int, enemies: list[int], own_start: tuple[int, int] | None, pre=None):
        cc = type_id("Terran_Command_Center")
        t = _t(cc)
        cw, ch = (int(t["tile_width"]), int(t["tile_height"])) if t else (4, 3)
        self.me, self.enemies = me, list(enemies)
        self.start = None if own_start is None else (own_start[0] * 32 + 16, own_start[1] * 32 + 16)
        self.spots = [(x * 32 + cw * 16, y * 32 + ch * 16) for x, y in (pre.base_locs if pre is not None else [])]
        self.fields = [_Field((int(x), int(y)), int(a), None, int(a)) for ty, x, y, a in (pre.resources if pre is not None else []) if is_mineral_type(int(ty))]
        self.field_of: dict[int, int] = {}
        self.carry: dict[int, bool] = {}
        self.harvest: dict[int, tuple] = {}
        self.last_seen: dict[int, tuple[int, int]] = {}
        self.mline_seen: set[int] = set()
        self.mined_fields: set[int] = set()
        self.last_scvs = (0, 0)
        self.scvs_max = self.lost_cargo = self.prev = 0
        self.last: int | None = None
        self.mined = self.gas = 0
        self.inc_mined = [0] * 4
        self.inc_scv = [0] * 4
        self.mline_bldg_n = self.mline = self.lift = self.stranded = self.idle = self.oversat = 0
        self.sblock = self.sblock_n = 0
        self.sblock_first: int | None = None
        self.blocked = False
        self.float_min = self.float_gas = 0
        self.rush: _Rush | None = None
        self.line_key: tuple | None = None
        self.line: set = set()

        def cost(producer: str, unit: str):
            u = _by_name()[unit]
            return type_id(producer), int(u["minerals"]), int(u["gas"]), int(u["supply_required"])

        self.scv, self.cc = type_id("Terran_SCV"), cc
        self.barracks, self.factory, self.starport = type_id("Terran_Barracks"), type_id("Terran_Factory"), type_id("Terran_Starport")
        self.marine, self.bunker, self.refinery = type_id("Terran_Marine"), type_id("Terran_Bunker"), type_id("Terran_Refinery")
        self.mineral = type_id("Resource_Mineral_Field")
        self.cheapest = [cost("Terran_Command_Center", "Terran_SCV"), cost("Terran_Barracks", "Terran_Marine"),
                         cost("Terran_Factory", "Terran_Vulture"), cost("Terran_Starport", "Terran_Wraith")]
        self.o_to_minerals = {order(n) for n in ("MoveToMinerals", "WaitForMinerals", "MiningMinerals")}
        self.o_return_minerals = order("ReturnMinerals")
        self.o_to_gas = {order(n) for n in ("MoveToGas", "WaitForGas", "HarvestGas")}
        self.o_harvest = {order(n) for n in ("Harvest1", "Harvest2", "Harvest3", "Harvest4")}
        self.o_attack = {order(n) for n in ("Attack1", "Attack2", "AttackUnit", "AttackFixedRange", "AttackMove")}
        self.o_attack_unit, self.o_move, self.o_place = order("AttackUnit"), order("Move"), order("PlaceBuilding")

    @classmethod
    def for_game(cls, info: bytes, pre=None) -> "OpsTracker":
        _, body, a = proto.decode(info)
        ps = a["players"]
        me = [p for p in ps if p["is_self"]]
        self_player = int(me[0]["id"]) if me else int(body["self_player"])
        own = None
        if me and int(me[0]["start_x"]) >= 0 and int(me[0]["start_y"]) >= 0:
            own = (int(me[0]["start_x"]), int(me[0]["start_y"]))
        return cls(self_player, [int(p["id"]) for p in ps if p["is_enemy"]], own, pre)

    def play_until(self, until: int) -> int:
        return until if self.rush is None else max(until, self.rush.end())

    def _field_for(self, uid: int, pos) -> int:
        if uid in self.field_of:
            return self.field_of[uid]
        near = [i for i, f in enumerate(self.fields) if f.id is None and within(f.pos, pos, FIELD_MATCH)]
        if near:
            i = min(near, key=lambda i: d2(self.fields[i].pos, pos))
        else:
            self.fields.append(_Field(pos, 0))
            i = len(self.fields) - 1
        self.fields[i].id = uid
        self.field_of[uid] = i
        return i

    def _mline(self, bases: tuple, left: tuple) -> set:
        key = (bases, left, len(self.fields))
        if key == self.line_key:
            return self.line

        def tiles(ty: int, pos, out: set) -> None:
            x0, y0, w, h = footprint(ty, pos)
            out.update((x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w))

        excluded: set = set()
        for b in bases:
            tiles(self.cc, b, excluded)
        for fl in self.fields:
            tiles(self.mineral, fl.pos, excluded)
        mline: set = set()
        for b in bases:
            for i in left:
                if not within(b, self.fields[i].pos, BASE_RADIUS):
                    continue
                a, c = (float(b[0]), float(b[1])), (float(self.fields[i].pos[0]), float(self.fields[i].pos[1]))
                x0, x1 = math.floor((min(a[0], c[0]) - MLINE_WIDTH) / 32.0), math.floor((max(a[0], c[0]) + MLINE_WIDTH) / 32.0)
                y0, y1 = math.floor((min(a[1], c[1]) - MLINE_WIDTH) / 32.0), math.floor((max(a[1], c[1]) + MLINE_WIDTH) / 32.0)
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        if (x, y) not in excluded and seg_dist((x * 32.0 + 16.0, y * 32.0 + 16.0), a, c) <= MLINE_WIDTH:
                            mline.add((x, y))
        self.line_key, self.line = key, mline
        return mline

    def step(self, f: Obs) -> None:
        fr = f.frame
        lo, hi = self.prev, max(fr, self.prev)
        if lo >= WINDOW_END and (self.rush is None or lo >= self.rush.end()):
            self.prev = self.last = hi
            return
        repeat = self.last == fr
        dt = overlap(lo, hi, 0, WINDOW_END)
        in_window = fr <= WINDOW_END
        by_id = {u.id: u for u in f.units}

        def rush_open(r: _Rush) -> bool:
            return r.entry < fr <= r.end()

        for uid in f.destroyed:
            if uid in self.field_of:
                self.fields[self.field_of[uid]].amount = 0
            minerals = (self.harvest.get(uid) or ("",))[0] == MINERAL
            seen = self.last_seen.get(uid)
            if in_window and minerals and self.carry.get(uid) is True and seen is not None and seen == (self.me, self.scv):
                self.lost_cargo += TRIP
            if self.rush is not None and rush_open(self.rush) and seen is not None:
                owner, ty = seen
                if owner == self.me and ty == self.scv:
                    self.rush.scv_lost += 1
                elif owner in self.enemies and is_army_type(ty):
                    self.rush.kills += 1
            self.carry.pop(uid, None)
            self.harvest.pop(uid, None)
        for u in f.units:
            if is_mineral_type(u.type):
                self.fields[self._field_for(u.id, u.pos)].amount = u.resources
        mine = [u for u in f.units if u.owner == self.me]
        bases = [u for u in mine if u.type == self.cc and u.has(COMPLETED) and not u.has(LIFTED)]
        lifted = sum(1 for u in mine if u.type == self.cc and u.has(LIFTED))
        scvs = [u for u in mine if u.type == self.scv and u.has(COMPLETED)]
        n_scv = len(scvs)
        idle, attacking, moving = 0, 0, 0
        mining: list[int] = []
        placing_cc = False
        for u in scvs:
            carrying = u.has(CARRYING)
            was = self.carry.get(u.id)
            self.carry[u.id] = carrying
            if was is True and not carrying and in_window:
                h = self.harvest.get(u.id)
                if h is not None and h[0] == GAS:
                    self.gas += TRIP
                else:
                    self.mined += TRIP
                    if h is not None and h[1] is not None:
                        self.mined_fields.add(h[1])
                    for k, x in enumerate(INC_AT):
                        if x - MINUTE < fr <= x:
                            self.inc_mined[k] += TRIP
            target = by_id.get(u.order_target) if u.order_target is not None else None
            if u.order in self.o_to_minerals or u.order in self.o_to_gas or u.order in self.o_harvest:
                kind = None
                if target is not None and is_mineral_type(target.type):
                    kind = (MINERAL, self._field_for(target.id, target.pos))
                elif target is not None and is_gas_type(target.type):
                    kind = (GAS, None)
                elif u.order in self.o_to_gas:
                    kind = (GAS, None)
                elif u.order in self.o_to_minerals:
                    kind = (MINERAL, self.field_of.get(u.order_target) if u.order_target is not None else None)
                if kind is not None:
                    self.harvest[u.id] = kind
            if u.has(IDLE) and not u.has(LOADED) and u.loaded_in is None:
                idle += 1
            if u.order in self.o_to_minerals or u.order == self.o_return_minerals:
                fi = self.field_of.get(u.order_target) if u.order in self.o_to_minerals and u.order_target is not None else None
                if fi is None:
                    h = self.harvest.get(u.id)
                    fi = h[1] if h is not None and h[0] == MINERAL else None
                if fi is not None:
                    mining.append(fi)
            if u.order in self.o_attack:
                attacking += 1
            if u.order == self.o_move:
                moving += 1
            if u.order == self.o_place and u.order_pos is not None:
                p = u.order_pos
                placing_cc |= any(within(p, s, SPOT_RADIUS) and not any(c.type == self.cc and not c.has(LIFTED) and within(c.pos, s, SPOT_RADIUS) for c in mine)
                                  for s in self.spots)
        left = [i for i, fl in enumerate(self.fields) if fl.amount > 0]

        def owner_base(pos) -> int | None:
            near = [(d2(b.pos, pos), k) for k, b in enumerate(bases) if within(b.pos, pos, BASE_RADIUS)]
            return min(near)[1] if near else None

        stranded = sum(1 for i in mining if not any(within(b.pos, self.fields[i].pos, BASE_RADIUS) for b in bases))
        per_base = [[0, 0] for _ in bases]
        for i in left:
            k = owner_base(self.fields[i].pos)
            if k is not None:
                per_base[k][1] += 1
        for i in mining:
            k = owner_base(self.fields[i].pos)
            if k is not None:
                per_base[k][0] += 1
        if in_window and mine:
            carrying = sum(1 for u in scvs if u.has(CARRYING) and (self.harvest.get(u.id) or ("",))[0] == MINERAL)
            self.last_scvs = (n_scv, carrying)
            self.scvs_max = max(self.scvs_max, n_scv)
        oversat = sum(max(n - SAT_PER_FIELD * k, 0) for n, k in per_base)

        mline = self._mline(tuple(b.pos for b in bases), tuple(left))
        in_line = 0
        if mline:
            for u in mine:
                t = _t(u.type)
                if t is None or "Building" not in t["flags"] or "Addon" in t["flags"] or u.type == self.refinery or u.has(LIFTED):
                    continue
                x0, y0, w, h = footprint(u.type, u.pos)
                if any((x, y) in mline for y in range(y0, y0 + h) for x in range(x0, x0 + w)):
                    in_line += 1
                    if in_window and u.id not in self.mline_seen:
                        self.mline_seen.add(u.id)
                        self.mline_bldg_n += 1
        producers = (self.cc, self.barracks, self.factory, self.starport)
        cheapest = {c[0]: c for c in self.cheapest}

        def can_block(u: Unit) -> bool:
            c = cheapest.get(u.type)
            return (u.type in producers and u.has(COMPLETED) and not u.has(LIFTED) and not u.has(TRAINING) and not u.has(CONSTRUCTING)
                    and all(q >= NO_TYPE for q in u.build_queue) and c is not None and f.minerals >= c[1] and f.gas >= c[2]
                    and f.supply_used + c[3] > f.supply_total)

        blocked = f.supply_total < SUPPLY_CAP and any(can_block(u) for u in mine)
        if blocked and not self.blocked and in_window:
            self.sblock_n += 1
        if blocked and in_window and self.sblock_first is None:
            self.sblock_first = fr
        self.blocked = blocked
        p = sum(1 for u in mine if u.type in producers and u.has(COMPLETED))
        fs = sum(1 for u in mine if u.type in (self.factory, self.starport) and u.has(COMPLETED))
        float_min = 0 if placing_cc else max(f.minerals - (400 + 50 * p), 0)
        float_gas = max(f.gas - (200 + 50 * fs), 0)
        self.mline += in_line * dt
        self.lift += lifted * dt
        self.stranded += stranded * dt
        self.idle += idle * dt
        self.oversat += oversat * dt
        self.sblock += int(blocked) * dt
        self.float_min += float_min * dt
        self.float_gas += float_gas * dt
        for k, x in enumerate(INC_AT):
            self.inc_scv[k] += n_scv * overlap(lo, hi, x - MINUTE, x)
        enemy_in = 0
        if self.start is not None:
            enemy_in = sum(1 for u in f.units if u.owner in self.enemies and is_ground_army_type(u.type) and within(u.pos, self.start, RUSH_RADIUS))
        if self.rush is None and fr < RUSH_BEFORE and enemy_in > 0:
            self.rush = _Rush(fr)
        bunkers = {u.id for u in mine if u.type == self.bunker}
        marines = [u for u in mine if u.type == self.marine and u.has(COMPLETED)]
        loaded = sum(1 for u in marines if u.loaded_in is not None and u.loaded_in in bunkers)
        done_bunker = any(u.type == self.bunker and u.has(COMPLETED) for u in mine)
        empty = done_bunker and loaded == 0 and bool(marines)
        aimed: dict[int, int] = {}
        for u in mine:
            if u.order == self.o_attack_unit and u.order_target is not None:
                t = by_id.get(u.order_target)
                if t is not None and t.owner in self.enemies:
                    aimed[u.order_target] = aimed.get(u.order_target, 0) + 1
        r = self.rush
        if r is not None:
            r.empty += int(empty) * overlap(lo, hi, r.entry, r.end())
            if r.entry <= fr <= r.end():
                r.enemy_max = max(r.enemy_max, enemy_in)
                if attacking >= PULL_MIN and r.pull_frame is None:
                    r.pull_frame = fr
                r.pull_max = max(r.pull_max, attacking)
                r.move_max = max(r.move_max, moving)
                r.marines_max = max(r.marines_max, loaded)
                if loaded > 0 and r.load_frame is None:
                    r.load_frame = fr
                n = sum(aimed.values())
                if n >= 2 and not repeat:
                    r.hhi_sum += sum((k / n) ** 2 for k in aimed.values())
                    r.hhi_n += 1
        for u in f.units:
            self.last_seen[u.id] = (u.owner, u.type)
        self.prev = self.last = hi

    def ops(self) -> OpsMetrics:
        last = self.last or 0

        def inc(k: int):
            return float(self.inc_mined[k]) if last >= INC_AT[k] else None

        def inc_scv(k: int):
            avg = self.inc_scv[k] / MINUTE
            return self.inc_mined[k] / avg if last >= INC_AT[k] and avg > 0 else None

        return OpsMetrics(secs(min(last, WINDOW_END)), self.mined, self.gas, inc(0), inc(1), inc(2), inc(3), inc_scv(0), inc_scv(1), inc_scv(2), inc_scv(3),
                          self.mline_bldg_n, secs(self.mline), secs(self.lift), secs(self.stranded), secs(self.idle), secs(self.oversat),
                          secs(self.sblock), self.sblock_n, None if self.sblock_first is None else secs(self.sblock_first), secs(self.float_min),
                          secs(self.float_gas))

    def field_check(self) -> FieldCheck:
        depleted = unknown = 0
        for i in self.mined_fields:
            fl = self.fields[i]
            if fl.init is None:
                unknown += 1
            else:
                depleted += max(fl.init - fl.amount, 0)
        scvs, carrying = self.last_scvs
        return FieldCheck(depleted, len(self.mined_fields), unknown, scvs, self.scvs_max, carrying, self.lost_cargo)

    def rush_combat(self) -> RushCombat | None:
        r = self.rush
        if r is None:
            return None

        def since(f: int | None):
            return None if f is None else secs(f - r.entry)

        return RushCombat(secs(r.entry), r.enemy_max, since(r.pull_frame), r.pull_max, r.move_max, r.scv_lost, r.kills, r.marines_max,
                          since(r.load_frame), secs(r.empty), r.hhi_sum / r.hhi_n if r.hhi_n else None, r.hhi_n)

    def record(self) -> dict:
        rc = self.rush_combat()
        return {"ops": asdict(self.ops()), "rush_combat": None if rc is None else asdict(rc)}
