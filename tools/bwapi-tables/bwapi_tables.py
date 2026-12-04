"""BWAPI 4.2 source -> unit / tech / upgrade / weapon / order TOML tables (013-R1).

Usage: python tools/bwapi-tables/bwapi_tables.py <out dir> [--bwapi <BWAPI source root>]
Source root default: URANIUM_BWAPI_SRC (process env or .env).
"""

import argparse
import os
import re
import sys
from pathlib import Path

SOURCE = "BWAPI 4.2 BWAPILIB/Source"
ENV_KEY = "URANIUM_BWAPI_SRC"
INT_RE = re.compile(r"[+-]?[0-9]+")
FLOAT_RE = re.compile(r"[+-]?(inf|infinity|nan|([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?)", re.IGNORECASE)
I32 = (-(1 << 31), (1 << 31) - 1)


class TableError(ValueError):
    pass


def strip_comments(src: str) -> str:
    out, i, n, in_str = [], 0, len(src), False
    while i < n:
        c = src[i]
        i += 1
        if in_str:
            out.append(c)
            if c == "\\" and i < n:
                out.append(src[i])
                i += 1
            elif c == '"':
                in_str = False
            continue
        nxt = src[i] if i < n else None
        if c == '"':
            in_str = True
            out.append(c)
        elif c == "/" and nxt == "/":
            j = src.find("\n", i)
            if j < 0:
                i = n
            else:
                out.append("\n")
                i = j + 1
        elif c == "/" and nxt == "*":
            i += 1
            prev = " "
            while i < n:
                ch = src[i]
                i += 1
                if prev == "*" and ch == "/":
                    break
                prev = ch
        else:
            out.append(c)
    return "".join(out)


def _find(s: str, key: str, start: int, what: str) -> int:
    p = s.find(key, start)
    if p < 0:
        raise TableError(what)
    return p


def parse_int(s: str, what: str, lo: int = I32[0], hi: int = I32[1]) -> int:
    if not INT_RE.fullmatch(s):
        raise TableError(f"{what}: `{s}`")
    v = int(s)
    if not lo <= v <= hi:
        raise TableError(f"{what}: `{s}`")
    return v


def enum_names(header: str, namespace: str) -> list[str]:
    src = strip_comments(header)
    ns = _find(src, f"namespace {namespace}", 0, f"namespace {namespace}")
    start = _find(src, "enum Enum", ns, "enum Enum")
    open_ = _find(src, "{", start, "enum {")
    close = _find(src, "}", open_, "enum }")
    names: list[str | None] = []
    nxt = 0
    for item in src[open_ + 1:close].split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, value = item.split("=", 1)
            name, value = name.strip(), parse_int(value.strip(), "enum value", 0, (1 << 64) - 1)
        else:
            name, value = item, None
        if name == "MAX":
            break
        idx = nxt if value is None else value
        if len(names) <= idx:
            names.extend([None] * (idx + 1 - len(names)))
        names[idx] = name
        nxt = idx + 1
    return [n if n is not None else f"Unused_{i}" for i, n in enumerate(names)]


def balanced(src: str, open_: int) -> str:
    depth = 0
    for i in range(open_, len(src)):
        c = src[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[open_ + 1:i]
    raise TableError("unbalanced braces")


def split_top(block: str) -> list[str]:
    items, depth, cur = [], 0, []
    for c in block:
        if c in "{(":
            depth += 1
        elif c in "})":
            depth -= 1
        if c == "," and depth == 0:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
    if "".join(cur).strip():
        items.append("".join(cur).strip())
    return items


def array(src: str, name: str) -> list[str]:
    key = f"{name}["
    frm = 0
    while True:
        p = _find(src, key, frm, f"array {name}")
        before = src[p - 1] if p > 0 else " "
        end = src.find(";", p)
        end = len(src) if end < 0 else end
        if not (before.isalnum() or before == "_") and "{" in src[p:end]:
            break
        frm = p + len(key)
    return split_top(balanced(src, src.index("{", p)))


def fit(v: list[str], n: int, fill: str, what: str) -> list[str]:
    if len(v) > n:
        raise TableError(f"{what}: {len(v)} items > {n}")
    return v + [fill] * (n - len(v))


def ints(v: list[str], what: str) -> list[int]:
    return [parse_int(s, what) for s in v]


def ident(s: str) -> str:
    return s.rsplit("::", 1)[-1].strip()


def trim_start(s: str, prefix: str) -> str:
    while prefix and s.startswith(prefix):
        s = s[len(prefix):]
    return s


def trim_end(s: str, suffix: str) -> str:
    while suffix and s.endswith(suffix):
        s = s[:-len(suffix)]
    return s


def braces(s: str) -> str:
    return trim_end(trim_start(s.strip(), "{"), "}")


def to_f64(s: str) -> float:
    s = trim_end(s, "f")
    return float(s) if FLOAT_RE.fullmatch(s) else 0.0


class Ids:
    def __init__(self, names: list[str]):
        self.ids = {n: i for i, n in enumerate(names)}

    def get(self, s: str, what: str) -> int:
        s = ident(s)
        if s == "None":
            return -1
        if s not in self.ids:
            raise TableError(f"{what}: unknown `{s}`")
        return self.ids[s]


def read(p: Path) -> str:
    return strip_comments(p.read_text(encoding="utf-8"))


def unit_rows(inc: Path, srcd: Path, unit_names, tech_names, wpn_names) -> list[dict]:
    units, techs, weapons = Ids(unit_names), Ids(tech_names), Ids(wpn_names)
    nu = len(unit_names)
    src = read(srcd / "UnitType.cpp")
    p = _find(src, "namespace UnitPrototypeFlags", 0, "UnitPrototypeFlags")
    inner = src[src.index("{", p) + 1:]
    e = _find(inner, "enum Enum", 0, "flags enum")
    flag_block = balanced(inner, inner.index("{", e))
    flag_values = {}
    for item in split_top(flag_block):
        if "=" not in item:
            continue
        n, v = item.split("=", 1)
        hexv = trim_start(v.strip(), "0x")
        if not re.fullmatch(r"\+?[0-9a-fA-F]+", hexv) or int(hexv, 16) > 0xFFFFFFFF:
            raise TableError(f"flag value `{v.strip()}`")
        flag_values[n.strip()] = int(hexv, 16)

    def a(name: str, fill: str) -> list[str]:
        return fit(array(src, name), nu, fill, name)

    race = a("unitRace", "None")
    hp, sp, armor = ints(a("defaultMaxHP", "0"), "hp"), ints(a("defaultMaxSP", "0"), "sp"), ints(a("defaultArmorAmount", "0"), "armor")
    ore, gas, time = ints(a("defaultOreCost", "0"), "ore"), ints(a("defaultGasCost", "0"), "gas"), ints(a("defaultTimeCost", "0"), "time")
    sup_p, sup_r = ints(a("unitSupplyProvided", "0"), "supply"), ints(a("unitSupplyRequired", "0"), "supply")
    spc_r, spc_p = ints(a("unitSpaceRequired", "0"), "space"), ints(a("unitSpaceProvided", "0"), "space")
    sight = ints(a("sightRangeTiles", "0"), "sight")
    dims = a("unitDimensions", "{0,0,0,0,0,0}")
    flags = a("unitFlags", "0")
    wb = a("whatBuilds", "None")
    gw = a("groundWeapon", "None")
    aw = a("airWeapon", "None")
    size = a("unitSize", "None")
    speed = a("unitTopSpeeds", "0")

    required: list[dict[int, int]] = [{} for _ in range(nu)]
    for i, w in enumerate(wb):
        uid = units.get(w, "whatBuilds")
        if uid >= 0 and ident(w) != "Unknown":
            required[i][uid] = 2 if unit_names[i] in ("Protoss_Archon", "Protoss_Dark_Archon") else 1
    init = src[_find(src, "reqUnitsInit", 0, "reqUnitsInit"):]
    init = init[:_find(init, "return req;", 0, "return req")]
    for line in (ln.strip() for ln in init.splitlines()):
        if not (line.startswith("req[") and "][" in line and "=" in line):
            continue
        parts = [s.strip() for s in re.split(r"[\[\]=]", trim_end(line, ";")) if s.strip()]
        if len(parts) != 4:
            raise TableError(f"req line `{line}`")
        t, r, n = units.get(parts[1], "req"), units.get(parts[2], "req"), parse_int(parts[3], "req")
        required[t][r] = n

    rows = []
    for i in range(nu):
        fl, bits = [], 0
        for part in (s.strip() for s in flags[i].split("|")):
            if not part or part == "0":
                continue
            if part not in flag_values:
                raise TableError(f"unit flag `{part}`")
            bits |= flag_values[part]
            fl.append(part)
        d = ints(split_top(braces(dims[i])), "dims")
        if len(d) != 6:
            raise TableError(f"unit {i} dimensions")
        spellcaster = bits & flag_values["Spellcaster"] != 0
        rows.append({
            "id": i,
            "name": unit_names[i],
            "race": ident(race[i]),
            "flags": fl,
            "max_hp": hp[i],
            "max_shields": sp[i],
            "max_energy": 200 if spellcaster else 0,
            "armor": armor[i],
            "minerals": ore[i],
            "gas": gas[i],
            "build_time": time[i],
            "supply_provided": sup_p[i],
            "supply_required": sup_r[i],
            "space_required": spc_r[i],
            "space_provided": spc_p[i],
            "tile_width": d[0],
            "tile_height": d[1],
            "dimensions": d[2:6],
            "what_builds": -1 if ident(wb[i]) == "Unknown" else units.get(wb[i], "whatBuilds"),
            "required_units": [[k, v] for k, v in sorted(required[i].items())],
            "required_tech": techs.get("Lurker_Aspect", "tech") if unit_names[i] in ("Zerg_Lurker", "Zerg_Lurker_Egg") else -1,
            "sight_range": sight[i] * 32,
            "ground_weapon": -1 if ident(gw[i]) == "Unknown" else weapons.get(gw[i], "groundWeapon"),
            "air_weapon": -1 if ident(aw[i]) == "Unknown" else weapons.get(aw[i], "airWeapon"),
            "size": ident(size[i]),
            "top_speed": to_f64(speed[i]),
        })
    return rows


def tech_rows(srcd: Path, unit_names, tech_names) -> list[dict]:
    units = Ids(unit_names)
    src = read(srcd / "TechType.cpp")
    nt = len(tech_names)

    def a(name: str, fill: str) -> list[str]:
        return fit(array(src, name), nt, fill, name)

    ore, time, energy = ints(a("defaultOreCost", "0"), "ore"), ints(a("defaultTimeCost", "0"), "time"), ints(a("defaultEnergyCost", "0"), "energy")
    what, races = a("whatResearches", "None"), a("techRaces", "None")
    named = {"TARG_UNIT": 1, "TARG_POS": 2, "TARG_BOTH": 3}
    tflags = [named[s] if s in named else (int(s) if INT_RE.fullmatch(s) and I32[0] <= int(s) <= I32[1] else 0) for s in a("techTypeFlags", "0")]
    return [{
        "id": i,
        "name": tech_names[i],
        "race": ident(races[i]),
        "minerals": ore[i],
        "gas": ore[i],
        "research_time": time[i],
        "energy": energy[i],
        "what_researches": -1 if ident(what[i]) == "Unknown" else units.get(what[i], "whatResearches"),
        "required_unit": units.get("Zerg_Lair", "tech req") if tech_names[i] == "Lurker_Aspect" else -1,
        "targets_unit": tflags[i] & 1 != 0,
        "targets_position": tflags[i] & 2 != 0,
    } for i in range(nt)]


def upgrade_rows(srcd: Path, unit_names, upg_names) -> list[dict]:
    units = Ids(unit_names)
    src = read(srcd / "UpgradeType.cpp")
    ng = len(upg_names)

    def a(name: str, fill: str) -> list[str]:
        return fit(array(src, name), ng, fill, name)

    ob, of = ints(a("defaultOreCostBase", "0"), "ore"), ints(a("defaultOreCostFactor", "0"), "ore")
    tb, tf = ints(a("defaultTimeCostBase", "0"), "time"), ints(a("defaultTimeCostFactor", "0"), "time")
    reps = ints(a("defaultMaxRepeats", "0"), "repeats")
    what, races = a("whatUpgrades", "None"), a("upgradeRaces", "None")
    levels = array(src, "requirements")
    if len(levels) != 3:
        raise TableError("upgrade requirements levels")
    levels = [fit(split_top(braces(lv)), ng, "None", "requirements") for lv in levels]

    def req(lv: int, i: int) -> int:
        return -1 if ident(levels[lv][i]) == "Unknown" else units.get(levels[lv][i], "upgrade req")

    return [{
        "id": i,
        "name": upg_names[i],
        "race": ident(races[i]),
        "minerals_base": ob[i],
        "minerals_factor": of[i],
        "gas_base": ob[i],
        "gas_factor": of[i],
        "time_base": tb[i],
        "time_factor": tf[i],
        "max_repeats": reps[i],
        "what_upgrades": -1 if ident(what[i]) == "Unknown" else units.get(what[i], "whatUpgrades"),
        "required_units": [req(0, i), req(1, i), req(2, i)],
    } for i in range(ng)]


def weapon_rows(srcd: Path, wpn_names) -> list[dict]:
    src = read(srcd / "WeaponType.cpp")
    nw = len(wpn_names)

    def a(name: str) -> list[int]:
        return ints(fit(array(src, name), nw, "0", name), name)

    dmg, bonus, cd, minr, maxr = a("defaultWpnDamageAmt"), a("defaultWpnDamageBonus"), a("wpnDamageCooldowns"), a("wpnMinRange"), a("wpnMaxRange")
    return [{"id": i, "name": wpn_names[i], "damage": dmg[i], "damage_bonus": bonus[i], "cooldown": cd[i], "min_range": minr[i], "max_range": maxr[i]}
            for i in range(nw)]


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v in (float("inf"), float("-inf")):
            return "inf" if v > 0 else "-inf"
        r = repr(v)
        return r if any(c in r for c in ".eE") else r + ".0"
    if isinstance(v, str):
        return toml_string(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    raise TableError(f"no TOML form for {type(v).__name__}")


def toml_string(s: str) -> str:
    esc = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}
    out = []
    for c in s:
        if c in esc:
            out.append(esc[c])
        elif ord(c) < 0x20 or ord(c) == 0x7F:
            out.append(f"\\u{ord(c):04X}")
        else:
            out.append(c)
    return '"' + "".join(out) + '"'


def table_toml(rows: list[dict]) -> str:
    parts = [f"source = {toml_string(SOURCE)}\n"]
    for r in rows:
        parts.append("\n[[rows]]\n" + "".join(f"{k} = {toml_value(v)}\n" for k, v in r.items()))
    return "".join(parts)


def generate(bwapi: Path) -> dict[str, str]:
    inc, srcd = bwapi / "include" / "BWAPI", bwapi / "BWAPILIB" / "Source"
    unit_names = enum_names((inc / "UnitType.h").read_text(encoding="utf-8"), "UnitTypes")
    tech_names = enum_names((inc / "TechType.h").read_text(encoding="utf-8"), "TechTypes")
    upg_names = enum_names((inc / "UpgradeType.h").read_text(encoding="utf-8"), "UpgradeTypes")
    wpn_names = enum_names((inc / "WeaponType.h").read_text(encoding="utf-8"), "WeaponTypes")
    order_names = enum_names((inc / "Order.h").read_text(encoding="utf-8"), "Orders")
    return {
        "unit_types.toml": table_toml(unit_rows(inc, srcd, unit_names, tech_names, wpn_names)),
        "tech_types.toml": table_toml(tech_rows(srcd, unit_names, tech_names)),
        "upgrade_types.toml": table_toml(upgrade_rows(srcd, unit_names, upg_names)),
        "weapon_types.toml": table_toml(weapon_rows(srcd, wpn_names)),
        "order_types.toml": table_toml([{"id": i, "name": n} for i, n in enumerate(order_names)]),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="output folder for the TOML tables")
    p.add_argument("--bwapi", type=Path, help="BWAPI source root (include/BWAPI, BWAPILIB/Source), default URANIUM_BWAPI_SRC")
    a = p.parse_args(argv)
    try:
        from uranium import env

        env.load()
    except ImportError:
        pass
    if a.bwapi is None:
        if not os.environ.get(ENV_KEY):
            print(f"Error: no --bwapi and no {ENV_KEY}", file=sys.stderr)
            return 2
        a.bwapi = Path(os.environ[ENV_KEY])
    try:
        tables = generate(a.bwapi)
    except (TableError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (a.out / name).write_bytes(text.encode("utf-8"))
        print(f"wrote {a.out / name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
