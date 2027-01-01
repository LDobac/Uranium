import base64
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uranium import cpp, decisions, feat, label, maps, proto
from uranium import step as step_len
from uranium.step import STEP_FRAMES

from . import GRID_FRAMES, Obs, Reader, ShardError, needs_mid, parse_obs, parse_obs_stream
from .loader import ROW_VALID, Batch, Item, bc_cutoff_frame, bc_excluded, branch_first_step

SELF, ENEMY = 0, 1
INVALID_RATIO = "invalid_label_ratio"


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


class Events:
    def __init__(self, blob: bytes):
        c = cpp.shard_unpack(blob)
        frame = np.frombuffer(c["e.frame"], "<u4")
        view = np.frombuffer(c["e.view"], np.uint8)
        if view.size != frame.size or np.any(view > ENEMY):
            raise ShardError("invalid event views (048-R4)")
        rec = np.zeros(frame.size, proto.EVENT)
        for k, dt in (("kind", np.uint8), ("command", np.uint8), ("unit_type", "<u2"), ("unit", "<i4"), ("x", "<i4"), ("y", "<i4")):
            values = np.frombuffer(c[f"e.{k}"], dt)
            if values.size != frame.size:
                raise ShardError(f"event column {k} differs in length (048-R4)")
            rec[k] = values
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
        ev = np.ascontiguousarray(rec[a:b]).copy()
        if not ev.size:
            return ev
        return ev[:cpp.load().ur_events_sort(cpp._ptr(ev), ev.size)]


RACE_MASK_SALT = 0x5241_4345_4D41_534B
M64 = (1 << 64) - 1


def game_unit(replay_sha256: str, seed: int, salt: int) -> float:
    h = 0xCBF2_9CE4_8422_2325
    for b in replay_sha256.encode():
        h = ((h ^ b) * 0x0000_0100_0000_01B3) & M64
    z = h ^ ((seed * 0x9E37_79B9_7F4A_7C15) & M64) ^ salt
    z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & M64
    z ^= z >> 31
    return (z >> 11) / float(1 << 53)


def enemy_race_masked(replay_sha256: str, seed: int, ratio: float) -> bool:
    return ratio > 0 and game_unit(replay_sha256, seed, RACE_MASK_SALT) < ratio


def _copy(fe: feat.Features, o: feat.Obs) -> feat.Obs:
    c = fe.obs()
    c.copy_from(o)
    return c


@dataclass
class Row:
    item: Item
    step: int
    frame: int
    obs: feat.Obs
    obs_step: int
    label_obs: feat.Obs
    label: np.ndarray
    train: bool
    bc_weight: int
    bc_excluded: tuple
    enemy: feat.Obs | None
    privileged: np.ndarray | None
    bc_label: np.ndarray
    bc_obs_step: int
    bc_label_obs: feat.Obs


@dataclass
class Options:
    step_frames: int = STEP_FRAMES
    enemy: bool = False
    privileged: bool = False
    cutoff_of: object = bc_cutoff_frame
    validity_prepass: bool = True
    race_mask: float = 0.0
    race_seed: int = 0


class ViewFeed:
    def __init__(self, item: Item, pre_of, opt: Options | None = None, excluded: tuple | None = None):
        opt = opt or Options()
        self.item = item
        self.opt = opt
        self.step_frames = step_len.check(opt.step_frames)
        self.n_steps = item.steps(self.step_frames)
        self.reader = Reader(item.folder)
        meta = item.meta
        gi = meta.get("game_info") or {}
        self.w, self.h = int(gi.get("width", 0)), int(gi.get("height", 0))
        self.events = Events(self.reader.event(item.entry))
        self.family = maps.family_index(str(meta.get("map_family", "")))
        self.pre = pre_of(meta) if pre_of is not None else None
        self.masked = enemy_race_masked(str(meta["rep_sha256"]), opt.race_seed, opt.race_mask)
        self.cutoff = int(opt.cutoff_of(meta)) if opt.cutoff_of is not None else 0
        self.first_step = branch_first_step(meta, self.step_frames)
        self.fe, self.labeler, self.validity, self.counts = self._start()
        if excluded is None:
            excluded = bc_excluded(item.meta)
            if opt.validity_prepass and self._invalid_excluded():
                excluded += (INVALID_RATIO,)
        self.excluded = excluded
        self.fe_enemy = None
        if opt.enemy:
            self.fe_enemy = feat.Features()
            self.fe_enemy.begin(game_info_msg(meta, ENEMY), self.pre, self.family, replay_labels=True)
            self.enemy_obs = self.fe_enemy.obs()
        self.next_step = 0

    def _start(self):
        fe = feat.Features()
        fe.begin(game_info_msg(self.item.meta, SELF), self.pre, self.family, enemy_race_masked=self.masked, replay_labels=True)
        cmds = label.Commands.from_blob(self.reader.cmd(self.item.entry))
        labels, counts = label.steps(fe, cmds, self.n_steps, self.cutoff, None, self.step_frames)
        blob = self.reader.teacher(self.item.entry)
        bc = None
        if blob is not None:
            bc, _ = label.teacher_steps(fe, blob, self.n_steps, self.cutoff, self.step_frames)
        rec = self.reader.record(self.item.entry)
        if rec is not None:
            bc = labels if bc is None else bc
            labels = decisions.Record(rec).label_steps(self.n_steps, self.step_frames)
        validity = label.Validity()
        return fe, label.Labeler(fe, labels, validity, self.step_frames, bc, rec is not None), validity, counts

    def _invalid_excluded(self) -> bool:
        fe, labeler, validity, _ = self._start()
        try:
            for step, own, _ in self._observations(0, self.n_steps):
                labeler.push(raw_frame_msg(own, self.events.window(SELF, self._lo(step), own.frame), self.w, self.h))
        finally:
            fe.close()
        return validity.bc_excluded

    def close(self) -> None:
        self.fe.close()
        if self.fe_enemy is not None:
            self.fe_enemy.close()

    def _lo(self, step: int) -> int:
        return step_len.frame_of(step, self.step_frames) - self.step_frames if step else -1

    def push(self, step: int, own: Obs, opp: Obs) -> Row:
        if step != self.next_step:
            raise ShardError(f"{self.item.key}: step {step} after {self.next_step - 1}")
        frame = step_len.frame_of(step, self.step_frames)
        if own.frame != frame or opp.frame != frame:
            raise ShardError(f"{self.item.key}: step {step} observation frames {own.frame}, {opp.frame}")
        lo = self._lo(step)
        lab_obs, h = self.labeler.push(raw_frame_msg(own, self.events.window(SELF, lo, frame), self.w, self.h))
        src = int(self.labeler.labels[step]["obs_step"])
        cur = _copy(self.fe, self.labeler.obs_of(step))
        lab = cur if src == step else _copy(self.fe, lab_obs)
        e = None
        if self.fe_enemy is not None:
            e = _copy(self.fe_enemy, self.fe_enemy.step(raw_frame_msg(opp, self.events.window(ENEMY, lo, frame), self.w, self.h),
                                                       self.enemy_obs))
        p = self.fe.privileged(privileged_msg(own)).copy() if self.opt.privileged else None
        self.next_step = step + 1
        h = h.copy()
        bh = self.labeler.bc[1].copy()
        bsrc = int(self.labeler.bc_labels[step]["obs_step"]) if self.labeler.bc_labels is not None else src
        blab = lab if bsrc == src else cur if bsrc == step else _copy(self.fe, self.labeler.bc[0])
        train = step >= self.first_step
        w = 0 if self.excluded or not train else int(bh["weight"])
        return Row(self.item, step, frame, cur, src, lab, h, train, w, self.excluded, e, p, bh, bsrc, blab)

    def _observations(self, start: int, stop: int):
        e = self.item.entry
        mid = needs_mid(self.step_frames)
        first = step_len.frame_of(start, self.step_frames)
        for i, b in enumerate(e.bundles):
            if step_len.frame_of(b.first_step + b.n_steps, GRID_FRAMES) <= first:
                continue
            views = [parse_obs_stream(x) for x, _ in cpp.shard_decode_both(*self.reader.bundle(e, i, mid))]
            for own, opp in zip(*views):
                if (own.frame - 1) % self.step_frames:
                    continue
                s = step_len.step_of(own.frame, self.step_frames)
                if s >= stop:
                    return
                if s >= start:
                    yield s, own, opp

    def catch_up(self, step: int) -> None:
        for s, own, opp in self._observations(self.next_step, step):
            self.push(s, own, opp)
        if self.next_step < step:
            raise ShardError(f"{self.item.key}: cannot reach step {step}")


class BatchFeed:
    def __init__(self, pre_of=None, opt: Options | None = None):
        self.opt = opt or Options()
        self.step_frames = step_len.check(self.opt.step_frames)
        self.pre_of = pre_of
        self.lanes: dict[int, ViewFeed] = {}
        self.excluded: dict[tuple, tuple] = {}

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
            f = ViewFeed(item, self.pre_of, self.opt, self.excluded.get(item.key))
            self.excluded[item.key] = f.excluded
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

