import base64
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uranium import cpp, feat, label, maps, proto
from uranium import step as step_len
from uranium.step import STEP_FRAMES

from . import GRID_FRAMES, Obs, Reader, ShardError, needs_mid, parse_obs, parse_obs_stream
from .loader import ROW_VALID, Batch, Item

SELF, ENEMY = 0, 1
UR_EV_EVADE, UR_EV_NUKE, UR_EV_CMD_FAILED, UR_EV_UNIT_REJECTED = 4, 5, 6, 7


def _z(gi: dict, key: str, size: int) -> np.ndarray:
    return np.frombuffer(cpp.zstd_decompress(base64.b64decode(gi[key]), size), np.uint8)


def game_info_msg(meta: dict, view: int = SELF) -> bytes:
    gi = meta.get("game_info")
    if not isinstance(gi, dict):
        raise ShardError(f"{meta.get('rep_sha256')}: no game_info in meta (048-R13)")
    w, h = int(gi["width"]), int(gi["height"])
    players = np.zeros(len(gi["players"]), proto.PLAYER)
    for i, p in enumerate(gi["players"]):
        is_self, is_enemy = bool(p["is_self"]), bool(p["is_enemy"])
        if view == ENEMY:
            is_self, is_enemy = is_enemy, is_self
        players[i] = (int(p["id"]), int(p["race"]), is_self, is_enemy, int(p["start"][0]), int(p["start"][1]),
                      p["name"].encode("utf-8")[:31])
    me = players[players["is_self"] == 1]
    if len(me) != 1 or int(players["is_enemy"].sum()) != 1:
        raise ShardError(f"{meta.get('rep_sha256')}: game_info needs one self and one enemy player")
    body = np.zeros(1, proto.GAME_INFO)
    mh = bytes.fromhex(str(meta.get("map_hash", "")))
    if len(mh) != 32:
        raise ShardError(f"{meta.get('rep_sha256')}: map_hash is not a sha256 hex")
    body[0]["map_hash"] = np.frombuffer(mh, np.uint8)
    body[0]["map_name"] = str(gi["map_name"]).encode("utf-8")[:63]
    body[0]["width_tiles"], body[0]["height_tiles"], body[0]["self_player"] = w, h, int(me[0]["id"])
    starts = np.array([tuple(s) for s in gi["start_locations"]], proto.TILE) if gi["start_locations"] else np.zeros(0, proto.TILE)
    players.sort(order="id")
    arrays = {"players": players, "walkable": proto.pack_bits(_z(gi, "walkable_zstd_b64", w * h * 16)),
              "buildable": proto.pack_bits(_z(gi, "buildable_zstd_b64", w * h)),
              "ground_height": _z(gi, "ground_height_zstd_b64", w * h), "start_locations": starts}
    return proto.encode(proto.MSG_GAME_INFO, body, arrays)


def raw_frame_msg(o: Obs, events: np.ndarray, width: int, height: int) -> bytes:
    body = np.zeros(1, proto.RAW_FRAME)
    body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = o.frame, width, height
    body[0]["self_state"] = o.state[0]
    body[0]["self_score"] = o.score[0]
    arrays = {"units": o.units, "events": events, "effects": o.effects, "visibility": np.frombuffer(o.vis, np.uint8),
              "explored": np.frombuffer(o.explored, np.uint8), "creep": np.frombuffer(o.creep, np.uint8),
              "killed_counts": o.killed, "dead_counts": o.dead}
    return proto.encode(proto.MSG_RAW_FRAME, body, arrays)


def privileged_msg(o: Obs) -> bytes:
    body = np.zeros(1, proto.PRIVILEGED)
    body[0]["frame"] = o.frame
    body[0]["enemy"] = o.priv[0]
    return proto.encode(proto.MSG_PRIVILEGED, body, {"completed": o.completed, "in_production": o.producing})


def _event_key(e) -> tuple:
    k = int(e["kind"])
    if k == UR_EV_NUKE:
        return (k, int(e["x"]), int(e["y"]))
    if k == UR_EV_CMD_FAILED:
        return (k, int(e["unit"]), int(e["x"]))
    if k == UR_EV_UNIT_REJECTED:
        return (k, int(e["x"]), int(e["unit"]) & 0xFFFFFFFF)
    return (k, int(e["unit"]) & 0xFFFFFFFF, 0)


class Events:
    def __init__(self, blob: bytes):
        c = cpp.shard_unpack(blob)
        frame = np.frombuffer(c["e.frame"], "<u4")
        view = np.frombuffer(c["e.view"], np.uint8)
        rec = np.zeros(frame.size, proto.EVENT)
        for k, dt in (("kind", np.uint8), ("command", np.uint8), ("unit_type", "<u2"), ("unit", "<i4"), ("x", "<i4"), ("y", "<i4")):
            rec[k] = np.frombuffer(c[f"e.{k}"], dt)
        self._by_view = []
        for v in (SELF, ENEMY):
            m = view == v
            f = frame[m]
            if f.size and np.any(np.diff(f.astype(np.int64)) < 0):
                raise ShardError("event column frames out of order (048-R4)")
            self._by_view.append((f, rec[m]))

    def window(self, view: int, lo: int, hi: int) -> np.ndarray:
        f, rec = self._by_view[view]
        a, b = np.searchsorted(f, lo, "right"), np.searchsorted(f, hi, "right")
        ev = [e for e in rec[a:b] if not (int(e["kind"]) <= UR_EV_EVADE and int(e["unit"]) < 0)]
        ev.sort(key=_event_key)
        return np.array(ev, proto.EVENT) if ev else np.zeros(0, proto.EVENT)


@dataclass
class Row:
    item: Item
    step: int
    frame: int
    obs: feat.Obs
    label: np.ndarray
    enemy: feat.Obs | None
    privileged: np.ndarray | None


class ViewFeed:
    def __init__(self, item: Item, pre_of, enemy: bool = False, privileged: bool = False, cutoff_frame: int = 0, teacher_drop=None,
                 step_frames: int = STEP_FRAMES):
        self.item = item
        self.step_frames = step_len.check(step_frames)
        self.n_steps = item.steps(self.step_frames)
        self.reader = Reader(item.folder)
        meta = item.meta
        gi = meta.get("game_info") or {}
        self.w, self.h = int(gi.get("width", 0)), int(gi.get("height", 0))
        self.events = Events(self.reader.event(item.entry))
        family = maps.family_index(str(meta.get("map_family", "")))
        pre = pre_of(meta) if pre_of is not None else None
        self.fe = feat.Features()
        self.fe.begin(game_info_msg(meta, SELF), pre, family, replay_labels=True)
        cmds = label.Commands.from_blob(self.reader.cmd(item.entry))
        labels, self.counts = label.steps(self.fe, cmds, self.n_steps, cutoff_frame, teacher_drop, self.step_frames)
        self.validity = label.Validity()
        self.labeler = label.Labeler(self.fe, labels, self.validity, self.step_frames)
        self.fe_enemy = None
        if enemy:
            self.fe_enemy = feat.Features()
            self.fe_enemy.begin(game_info_msg(meta, ENEMY), pre, family, replay_labels=True)
            self.enemy_obs = self.fe_enemy.obs()
        self.privileged = privileged
        self.next_step = 0

    def close(self) -> None:
        self.fe.close()
        if self.fe_enemy is not None:
            self.fe_enemy.close()

    def push(self, step: int, own: Obs, opp: Obs) -> Row:
        if step != self.next_step:
            raise ShardError(f"{self.item.key}: step {step} after {self.next_step - 1}")
        frame = step_len.frame_of(step, self.step_frames)
        if own.frame != frame or opp.frame != frame:
            raise ShardError(f"{self.item.key}: step {step} observation frames {own.frame}, {opp.frame}")
        lo = frame - self.step_frames if step else -1
        o, h = self.labeler.push(raw_frame_msg(own, self.events.window(SELF, lo, frame), self.w, self.h))
        e = None
        if self.fe_enemy is not None:
            e = self.fe_enemy.step(raw_frame_msg(opp, self.events.window(ENEMY, lo, frame), self.w, self.h), self.enemy_obs)
        p = self.fe.privileged(privileged_msg(own)) if self.privileged else None
        self.next_step = step + 1
        return Row(self.item, step, frame, o, h, e, p)

    def catch_up(self, step: int) -> None:
        e = self.item.entry
        mid = needs_mid(self.step_frames)
        first = step_len.frame_of(self.next_step, self.step_frames)
        for i, b in enumerate(e.bundles):
            if self.next_step >= step:
                return
            if step_len.frame_of(b.first_step + b.n_steps, GRID_FRAMES) <= first:
                continue
            views = [parse_obs_stream(x) for x, _ in cpp.shard_decode_both(*self.reader.bundle(e, i, mid))]
            for own, opp in zip(*views):
                if (own.frame - 1) % self.step_frames:
                    continue
                s = step_len.step_of(own.frame, self.step_frames)
                if self.next_step <= s < step:
                    self.push(s, own, opp)
        if self.next_step < step:
            raise ShardError(f"{self.item.key}: cannot reach step {step}")


class BatchFeed:
    def __init__(self, pre_of=None, enemy: bool = False, privileged: bool = False, step_frames: int = STEP_FRAMES):
        self.step_frames = step_len.check(step_frames)
        self.pre_of = pre_of
        self.enemy = enemy
        self.privileged = privileged
        self.lanes: dict[int, ViewFeed] = {}

    def close(self) -> None:
        for f in self.lanes.values():
            f.close()
        self.lanes.clear()

    def _lane(self, lane: int, item: Item, step: int) -> ViewFeed:
        f = self.lanes.get(lane)
        if f is not None and (f.item.key != item.key or f.next_step > step):
            f.close()
            f = None
        if f is None:
            f = ViewFeed(item, self.pre_of, self.enemy, self.privileged, step_frames=self.step_frames)
            self.lanes[lane] = f
        if f.next_step < step:
            f.catch_up(step)
        return f

    def rows(self, batch: Batch):
        if batch._loader.step_frames != self.step_frames:
            raise ShardError(f"loader step length {batch._loader.step_frames} frames, feed {self.step_frames}")
        for lane in range(batch.rows.shape[0]):
            for t in range(batch.rows.shape[1]):
                r = batch.rows[lane, t]
                if not int(r["flags"]) & ROW_VALID:
                    continue
                item = batch.item(lane, t)
                step = int(r["step"])
                own, _ = parse_obs(batch.obs(lane, t, SELF))
                opp, _ = parse_obs(batch.obs(lane, t, ENEMY))
                yield lane, t, self._lane(lane, item, step).push(step, own, opp)


def replay_precompute(root: Path, rel_of) -> "callable":
    from uranium import replay as rp

    cache: dict[str, feat.Precompute] = {}
    fe = feat.Features()

    def pre_of(meta: dict) -> feat.Precompute:
        h = str(meta["map_hash"])
        if h not in cache:
            r = rp.parse((root / rel_of(meta)).read_bytes())
            cache[h] = fe.map_precompute(game_info_msg(meta, SELF), fe.chk_resources(r.map))
        return cache[h]

    return pre_of

