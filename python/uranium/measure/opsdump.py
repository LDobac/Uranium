"""Count 052 ops metrics again from 048 shards (052-R7): `python -m uranium opsdump <rep>... --shards <folder>`, per-game cache (052-R10)."""

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from uranium import cpp, feat
from uranium.fsutil import write_durable
from uranium.measure.ops import EV_DESTROY, WINDOW_END, Obs, OpsTracker, Unit
from uranium.shard import Reader, parse_obs_stream

UNTIL_FRAME = WINDOW_END
STRIDE = 8
RACE_TERRAN = 1
SELF_VIEW = 0
GAME_REP = re.compile(r"^g(\d+)\.rep$")


class OpsDumpError(RuntimeError):
    pass


def units_of(arr) -> list[Unit]:
    out = []
    for u in arr:
        tgt, ld, ox, oy = int(u["order_target"]), int(u["loaded_in"]), int(u["order_x"]), int(u["order_y"])
        out.append(Unit(int(u["id"]), int(u["owner"]), int(u["type"]), (int(u["x"]), int(u["y"])), int(u["flags"]), int(u["order"]),
                        None if tgt < 0 else tgt, None if ox < 0 or oy < 0 else (ox, oy), int(u["resources"]), None if ld < 0 else ld,
                        tuple(int(q) for q in u["build_queue"])))
    return out


def destroyed_by_frame(blob: bytes) -> list[tuple[int, int]]:
    c = cpp.shard_unpack(blob)
    if not c.get("e.frame"):
        return []
    frame = np.frombuffer(c["e.frame"], "<u4")
    view = np.frombuffer(c["e.view"], "u1")
    kind = np.frombuffer(c["e.kind"], "u1")
    unit = np.frombuffer(c["e.unit"], "<i4")
    keep = (view == SELF_VIEW) & (kind == EV_DESTROY)
    return list(zip(frame[keep].tolist(), unit[keep].tolist()))


def perspective_players(meta: dict) -> tuple[int, list[int], tuple[int, int] | None]:
    ps = meta["game_info"]["players"]
    me = next((p for p in ps if p["is_self"]), None)
    if me is None:
        raise OpsDumpError("game_info has no self player")
    start = tuple(me["start"]) if min(me["start"]) >= 0 else None
    return me["id"], [p["id"] for p in ps if p["is_enemy"]], start


def map_pre(meta: dict, maps_dir: Path | None):
    if maps_dir is None:
        raise OpsDumpError("URANIUM_MAPS_DIR is not set: the count needs the map precompute (052-R1)")
    pre = feat.read_precompute(maps_dir / f"{meta.get('map_hash', '')}.toml")
    if pre is None:
        raise OpsDumpError(f"no map precompute {meta.get('map_hash')}.toml in {maps_dir} (052-R1)")
    return pre


def count(t: OpsTracker, observations, dead: list[tuple[int, int]], until: int = UNTIL_FRAME, stride: int = STRIDE) -> int:
    di, frames, prev = 0, 0, 0
    for o in observations:
        if (o.frame - 1) % stride:
            continue
        gone = []
        while di < len(dead) and dead[di][0] <= o.frame:
            if dead[di][0] > prev:
                gone.append(dead[di][1])
            di += 1
        o.destroyed = gone
        t.step(o)
        prev = o.frame
        frames += 1
        if o.frame >= t.play_until(until):
            break
    return frames


def shard_obs(reader: Reader, entry):
    for i in range(len(entry.bundles)):
        grid, mid = reader.bundle(entry, i)
        view, _ = cpp.shard_decode(grid, mid, SELF_VIEW)
        for o in parse_obs_stream(view):
            st = o.state[0]
            yield Obs(o.frame, units_of(o.units), [], int(st["minerals"]), int(st["gas"]), int(st["supply_used"]), int(st["supply_total"]))


def measure(reader: Reader, entry, until: int = UNTIL_FRAME, stride: int = STRIDE, maps_dir: Path | None = None, field_check: bool = False) -> dict:
    meta = reader.meta(entry)
    me, enemies, start = perspective_players(meta)
    pre = map_pre(meta, maps_dir)
    t = OpsTracker(me, enemies, start, pre)
    frames = count(t, shard_obs(reader, entry), destroyed_by_frame(reader.event(entry)), until, stride)
    rc = t.rush_combat()
    out = {"perspective": entry.perspective, "frames": frames, "ops": asdict(t.ops()), "rush_combat": None if rc is None else asdict(rc)}
    if field_check:
        out["field_check"] = asdict(t.field_check())
    return out


def is_terran(reader: Reader, e) -> bool:
    return any(p["is_self"] and p["race"] == RACE_TERRAN for p in reader.meta(e)["game_info"]["players"])


def perspectives(reader: Reader, sha: str, slot: int | None) -> list:
    cands = sorted((e for e in reader.entries if e.rep_sha256.hex() == sha), key=lambda e: e.perspective)
    if slot is not None:
        cands = [e for e in cands if e.perspective == slot]
        if cands and not is_terran(reader, cands[0]):
            raise OpsDumpError(f"slot {slot} is not a Terran perspective")
        return cands
    return [e for e in cands if is_terran(reader, e)]


def cache_path(cache: Path, rep: Path, sha: str) -> Path:
    m = GAME_REP.match(rep.name)
    if m and rep.parent.name == "replays":
        stage, job = rep.parent.parent, rep.parent.parent.parent
        return cache / job.name / stage.name / f"g{m.group(1)}.ops.json"
    return cache / f"{sha}.ops.json"


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium opsdump", description=__doc__)
    p.add_argument("reps", nargs="+", type=Path)
    p.add_argument("--shards", required=True, type=Path, action="append", help="048 shard folder holding these games; repeat for more")
    p.add_argument("--cache", required=True, type=Path, help="per-game result cache, the completion record (052-R10)")
    p.add_argument("--perspective", type=int, help="our slot, a Terran one (default: every Terran perspective in the shard)")
    p.add_argument("--until-frame", type=int, default=UNTIL_FRAME)
    p.add_argument("--stride", type=int, default=STRIDE)
    p.add_argument("--field-check", action="store_true", help="052-AC2 return count check")
    a = p.parse_args(argv)
    if a.stride <= 0 or a.stride % 2:
        p.error("--stride must be a positive even number (shard observations are on odd frames)")
    maps = os.environ.get("URANIUM_MAPS_DIR", "").strip()
    maps_dir = Path(maps) if maps else None
    readers = [Reader(s) for s in a.shards]
    bad = 0
    for rep in a.reps:
        try:
            sha = hashlib.sha256(rep.read_bytes()).hexdigest()
            hit = next(((r, es) for r in readers if (es := perspectives(r, sha, a.perspective))), None)
            if hit is None:
                raise OpsDumpError("no Terran shard perspective for this replay")
            reader, entries = hit
            cp = cache_path(a.cache, rep, sha)
            done = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
            for entry in entries:
                key = str(entry.perspective)
                want = {"until_frame": a.until_frame, "stride": a.stride, "field_check": a.field_check, "perspective": entry.perspective,
                        "map_hash": reader.meta(entry).get("map_hash")}
                rec = done.get(key)
                if rec is not None and rec.get("settings") != want:
                    raise OpsDumpError(f"{cp} perspective {key} was counted with other settings {rec.get('settings')}")
                if rec is None:
                    rec = {"rep": str(rep), "rep_sha256": sha, **measure(reader, entry, a.until_frame, a.stride, maps_dir, a.field_check), "settings": want}
                    done[key] = rec
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    write_durable(cp, json.dumps(done, ensure_ascii=False).encode("utf-8"))
                print(json.dumps({k: v for k, v in rec.items() if k != "settings"}, ensure_ascii=False), flush=True)
        except (OSError, ValueError, KeyError, OpsDumpError) as e:
            bad += 1
            print(json.dumps({"rep": str(rep), "error": f"{type(e).__name__}: {e}"}), flush=True)
    return 1 if bad else 0
