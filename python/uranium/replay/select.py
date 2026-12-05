import functools
import struct
import tomllib
from dataclasses import dataclass, field

from uranium import tables

from . import cmd as op

MAX_SELECT = 12
GROUPS = 10
UNKNOWN_ACTION = 65535
FLAG_LOADED = 1 << 9
FLAG_LIFTED = 1 << 6
TIMER_LOCKDOWN, TIMER_STASIS, TIMER_MAELSTROM = 0, 3, 6
IGNORED = {0x05, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x48, *range(0x37, 0x46), *range(0x54, 0x59), 0x5C}
SIMPLE = {0x1A: ("Stop", 1), 0x2B: ("Hold", 1), 0x1E: ("ReturnCargo", 1), 0x28: ("UnloadAll", 1), 0x26: ("SiegeMode", 0),
          0x25: ("TankMode", 0), 0x21: ("Cloak", 0), 0x22: ("Decloak", 0), 0x36: ("Stim", 0), 0x2F: ("Lift", 0),
          op.CANCEL_TRAIN: ("Cancel_Train", 0), 0x18: ("Cancel_Construction", 0), 0x31: ("Cancel_Research", 0),
          0x33: ("Cancel_Upgrade", 0), 0x34: ("Cancel_Addon", 0)}


@dataclass(frozen=True)
class Own:
    unit_type: int
    multi_select: bool
    hidden: bool
    loaded: bool
    lifted: bool


@dataclass
class Raw:
    frame: int
    op: int
    action: int
    queued: bool
    selected: list[int]
    target: int
    x: int
    y: int
    data: bytes


@dataclass
class Coverage:
    commands: int = 0
    unknown: int = 0
    select_cmds: int = 0
    invalid_select_cmds: int = 0
    unknown_ops: dict = field(default_factory=dict)
    unknown_orders: dict = field(default_factory=dict)


@functools.cache
def _tables():
    actions = tables.rows("actions")
    by_name = {a["name"]: a for a in actions}
    f = tomllib.loads((tables.TABLES / "replay_orders.toml").read_text(encoding="utf-8"))
    orders = {}
    for row in f["order"]:
        for n in (row["unit"], row["pos"]):
            if n and n not in by_name:
                raise ValueError(f"replay_orders.toml: unknown action {n}")
        for i in row["ids"]:
            orders[i] = (row["unit"], row["pos"])
    buildings = {u["id"] for u in tables.units().values() if "Building" in u["flags"]}
    ids = {"mine": tables.unit_id("Terran_Vulture_Spider_Mine"), "nuke": tables.unit_id("Terran_Nuclear_Missile"),
           "cc": tables.unit_id("Terran_Command_Center"), "harvest_gas": tables.order_id("HarvestGas")}
    return by_name, orders, f["build"], buildings, ids


def own_of(u) -> Own:
    _, _, _, buildings, ids = _tables()
    t = int(u["type"])
    timers = u["timers"]
    disabled = timers[TIMER_LOCKDOWN] > 0 or timers[TIMER_STASIS] > 0 or timers[TIMER_MAELSTROM] > 0
    loaded = bool(int(u["flags"]) & FLAG_LOADED) or int(u["loaded_in"]) >= 0
    hidden = loaded or int(u["order"]) == ids["harvest_gas"]
    multi = t not in buildings and not disabled and t != ids["mine"] and t != ids["nuke"]
    return Own(t, multi, hidden, loaded, bool(int(u["flags"]) & FLAG_LIFTED))


def _u16(d: bytes, a: int) -> int:
    return struct.unpack_from("<H", d, a)[0]


def _tag(t: int) -> int | None:
    return t if t not in (0, 0xFFFF) else None


def _tags(d: bytes) -> list[int]:
    return [t for t in (_tag(_u16(d, 1 + 2 * i)) for i in range(d[0])) if t is not None]


class Tracker:
    def __init__(self):
        self.by_name, self.orders, self.build, self.buildings, self.ids = _tables()
        self.selection: list[int] = []
        self.groups: dict[int, list[int]] = {}
        self.raws: list[Raw] = []
        self.cov = Coverage()

    def _id(self, name: str) -> int | None:
        a = self.by_name.get(name)
        return a["id"] if a else None

    def _by_arg(self, command: str, key: str, value: int) -> int | None:
        for a in self.by_name.values():
            if a["command"] == command and a.get(key) == value:
                return a["id"]
        return None

    def _admit(self, tag: int, own: Own | None) -> None:
        if own is None or own.unit_type == self.ids["nuke"] or own.hidden or tag in self.selection or len(self.selection) >= MAX_SELECT:
            return
        if not self.selection or own.multi_select:
            self.selection.append(tag)

    def _push(self, c, action: int | None, queued: bool, sel: bool, target: int | None, x: int, y: int) -> None:
        self.cov.commands += 1
        if action is None:
            self.cov.unknown += 1
            self.cov.unknown_ops[c.op] = self.cov.unknown_ops.get(c.op, 0) + 1
            self.raws.append(Raw(c.frame, c.op, UNKNOWN_ACTION, False, [], -1, 0xFFFF, 0xFFFF, c.data))
            return
        a = next(v for v in self.by_name.values() if v["id"] == action)
        selected = list(self.selection) if sel and a["uses_select"] else []
        self.raws.append(Raw(c.frame, c.op, action, queued, selected, -1 if target is None else target, x, y, c.data))

    def _hotkey_add(self, n: int, own) -> None:
        g = self.groups.setdefault(n, [])
        if g and (o := own(g[0])) is not None and not o.multi_select:
            return
        overflow = None
        for t in self.selection:
            o = own(t)
            if o is None or not (not g or o.multi_select) or t in g:
                continue
            if len(g) == MAX_SELECT:
                overflow = t
                break
            g.append(t)
            if len(g) == MAX_SELECT:
                break
        if overflow is not None and n + 1 < GROUPS:
            nxt = self.groups.setdefault(n + 1, [])
            if nxt:
                nxt[0] = overflow
            else:
                nxt.append(overflow)

    def feed(self, c, units: dict[int, Own], seen: set[int] | frozenset = frozenset()) -> None:
        own = units.get
        d = c.data
        self.selection = [t for t in self.selection if (o := own(t)) is not None and not o.loaded]
        if c.op in (op.SELECT, op.SELECT_ADD):
            self.cov.select_cmds += 1
            if any(_u16(d, 1 + 2 * i) not in seen for i in range(d[0])):
                self.cov.invalid_select_cmds += 1
        if c.op == op.SELECT:
            self.selection = []
            for t in _tags(d):
                self._admit(t, own(t))
        elif c.op == op.SELECT_ADD:
            if len(self.selection) + d[0] <= MAX_SELECT:
                for t in _tags(d):
                    self._admit(t, own(t))
        elif c.op == op.SELECT_REMOVE:
            rm = set(_tags(d))
            self.selection = [t for t in self.selection if t not in rm]
        elif c.op == op.HOTKEY:
            if d[1] >= GROUPS:
                return
            if d[0] == 0:
                self.groups[d[1]] = list(self.selection)
            elif d[0] == 2:
                self._hotkey_add(d[1], own)
            else:
                g = self.groups.get(d[1])
                if g:
                    self.selection = []
                    i = 0
                    while i < len(g):
                        o = own(g[i])
                        if o is not None and not o.hidden and (len(g) == 1 or o.multi_select):
                            self.selection.append(g[i])
                            i += 1
                        else:
                            g[i] = g[-1]
                            g.pop()
        elif c.op == op.RIGHT_CLICK:
            x, y, tag, q = _u16(d, 0), _u16(d, 2), _tag(_u16(d, 4)), d[8] != 0
            sel = self.selection
            buildings = bool(sel) and all((o := own(t)) is not None and o.unit_type in self.buildings and not o.lifted for t in sel)
            name = ("SetRally_Unit" if tag is not None else "SetRally_Pos") if buildings else ("Smart_Unit" if tag is not None else "Smart_Pos")
            self._push(c, self._id(name), q, True, tag, x, y)
        elif c.op == op.TARGETED_ORDER:
            x, y, tag, order, q = _u16(d, 0), _u16(d, 2), _tag(_u16(d, 4)), d[8], d[9] != 0
            row = self.orders.get(order)
            name = None
            if row:
                name = row[0] if tag is not None and row[0] else row[1]
                name = name or None
            if name is None:
                self.cov.unknown_orders[order] = self.cov.unknown_orders.get(order, 0) + 1
            self._push(c, self._id(name) if name else None, q, True, tag, x, y)
        elif c.op == op.BUILD:
            order, x, y, ty = d[0], _u16(d, 1), _u16(d, 3), _u16(d, 5)
            if order == self.build["place_building"]:
                action = self._by_arg("Build", "unit_type", ty)
            elif order in self.build["place_addon"]:
                action = self._by_arg("BuildAddon", "unit_type", ty)
            elif order == self.build["building_land"]:
                action = self._id("Land_CommandCenter_Pos" if ty == self.ids["cc"] else "Land_Pos")
            else:
                action = None
            self._push(c, action, False, True, None, x, y)
        elif c.op == op.TRAIN:
            self._push(c, self._by_arg("Train", "unit_type", _u16(d, 0)), False, False, None, 0xFFFF, 0xFFFF)
        elif c.op == 0x30:
            self._push(c, self._by_arg("Research", "tech", d[0]), False, False, None, 0xFFFF, 0xFFFF)
        elif c.op == 0x32:
            self._push(c, self._by_arg("Upgrade", "upgrade", d[0]), False, False, None, 0xFFFF, 0xFFFF)
        elif c.op == op.UNLOAD:
            self._push(c, self._id("Unload_Unit"), False, True, _tag(_u16(d, 0)), 0xFFFF, 0xFFFF)
        elif c.op in SIMPLE:
            name, qb = SIMPLE[c.op]
            self._push(c, self._id(name), bool(qb and d[0] != 0), True, None, 0xFFFF, 0xFFFF)
        elif c.op in IGNORED:
            return
        else:
            self._push(c, None, False, False, None, 0xFFFF, 0xFFFF)
