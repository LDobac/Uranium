import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from uranium import tables as ut
from uranium import wmlabel
from uranium.diag.gate import hidden as gh
from uranium.diag.gate import understand as gu
from uranium.shard import loader as ld
from uranium.shard import trainfeed as tf
from uranium.shard import wmtargets as wt

VERSION = 7
STATE = "gate.json"
TRAIN_STAGE_KEYS = ("stage", "phase", "cell", "stage2", "sources", "init_from", "fingerprint", "exclude")
LANES = "lanes"
ACC = "acc"
PARTS = ("rows", "starts", "branch", "probe", "timeline")
TERMS = ("priv", "self", "event", "outcome")
J = 32
S1_STEPS = (1, 8, 16, 32)
CONDS = ("sample", "truth")
GROUPS = ("trigger", "interval")
SETS = ("all", "human", "public_bot")
SAMPLES = 33
M_BIG, M_SMALL, ROLL = 32, 4, 4
HEAD_K = (8, 32)
ROLL_SHAPES = (("e_self", (2, J)), ("e_priv", (2, J)), ("lat", (2, J)), ("pers_self", (J,)), ("pers_priv", (J,)), ("pers_priv_sample", (J,)),
               ("lat_den", (J,)), ("k_self", (2, 2)), ("k_priv", (2, 2)), ("k_lat", (2, 2)))
ENGAGE, ARRIVE = 0, 1
ENC_ROWS = 32
PACK_ROWS = 128
SAMPLE_STARTS = 32
ENTITY_FIELDS = ("entity_cat", "entity_cont", "entity_mask", "entity_cell", "entity_pos", "unit_cap", "is_building")



def _yb(idx, frac, li, ti):
    return idx[li, ti].float() + frac[li, ti].float()

@dataclass
class GateCfg:
    lanes: int = 4
    steps: int = 1024
    segment: int = 16
    save_every: int = 8
    seed: int = 1
    label_threads: int = 4
    game_workers: int = 4
    buffers: int = 3
    probe_rows: int = 0
    probe_seed: int = gu.PROBE_SEED
    probe_max_frame: int = gu.PROBE_MAX_FRAME
    policy: bool = False
    cond: str = "truth"
    latent: bool = False


@dataclass
class Start:
    unit: int
    step: int
    group: int


@dataclass
class Buffers:
    rows: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    branch: dict = field(default_factory=dict)
    probe: dict = field(default_factory=dict)
    timeline: dict = field(default_factory=dict)

    def add(self, name: str, rec: dict) -> None:
        d = getattr(self, name)
        for k, v in rec.items():
            d.setdefault(k, []).append(np.asarray(v))

    def take(self, name: str) -> dict | None:
        d = getattr(self, name)
        if not d:
            return None
        out = {k: np.concatenate(v) for k, v in d.items()}
        setattr(self, name, {})
        return out


def items_fingerprint(items: list) -> str:
    h = hashlib.sha256()
    for it in sorted(items, key=lambda it: it.key):
        h.update(f"{it.key[0]}:{it.key[1]}:{it.entry.n_steps};".encode())
    return h.hexdigest()


def start_seed(seed: int, key: tuple, step: int) -> int:
    d = hashlib.sha256(f"{seed}:{key[0]}:{key[1]}:{step}".encode()).digest()
    return int.from_bytes(d[:8], "little") & ((1 << 63) - 1)


def cond_seed(seed: int, window: int, s0: int) -> int:
    d = hashlib.sha256(f"cond:{seed}:{window}:{s0}".encode()).digest()
    return int.from_bytes(d[:8], "little") & ((1 << 63) - 1)


def start_class(regions: dict) -> str:
    w, h = int(regions["map_w"]) * 16, int(regions["map_h"]) * 16
    if not (regions["has_main"][0] and regions["has_main"][1]):
        return "unknown"
    sx = [int(regions["main_x"][k]) >= w for k in (0, 1)]
    sy = [int(regions["main_y"][k]) >= h for k in (0, 1)]
    dx, dy = sx[0] != sx[1], sy[0] != sy[1]
    return "diagonal" if dx and dy else "adjacent" if dx or dy else "same"


def enemy_name(meta: dict) -> str:
    for p in (meta.get("game_info") or {}).get("players", []):
        if p.get("is_enemy"):
            return str(p.get("name", ""))
    return ""


def _atomic(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _save_npz(path: Path, arrays: dict) -> None:
    def w(p):
        with open(p, "wb") as f:
            np.savez(f, **arrays)

    _atomic(path, w)


def snap_path(out: Path, kind: str, snap: int) -> Path:
    return Path(out) / f"{kind}_{int(snap):05d}.{'npz' if kind == ACC else 'pt'}"


def read_acc(out: Path, meta: dict) -> dict:
    with np.load(snap_path(out, ACC, meta["snap"])) as z:
        return {k: z[k].copy() for k in z.files}


def starts_hash(starts: dict) -> str:
    h = hashlib.sha256()
    for (u, s), g in sorted(starts.items()):
        h.update(f"{u}:{s}:{g};".encode())
    return h.hexdigest()


def load_parts(out: Path, name: str, parts: int) -> dict:
    got: dict = {}
    for i in range(parts):
        p = Path(out) / name / f"{name}_{i:05d}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            for k in z.files:
                got.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in got.items()}


def starts_data_of(starts: list) -> str:
    tags = {str(s.get("data", "")) for s in starts}
    if len(tags) > 1:
        raise ValueError(f"start points drawn on several data sets {sorted(tags)}: draw them again with gate starts")
    return tags.pop() if tags else ""


def check_starts_data(data_tag: str, starts_data: str) -> None:
    from uranium.diag.gate.round_eval import VAL_LIST

    if (data_tag.startswith(VAL_LIST) or starts_data.startswith(VAL_LIST)) and starts_data != data_tag:
        raise ValueError(f"start points drawn on {starts_data or 'no recorded list'}, the pass measures {data_tag or 'no list'}: "
                         "draw them with gate starts --val-list on the same list, start points off the list are not dropped silently (K521)")


class GatePass:
    def __init__(self, loaded, items: list, device, out: Path, cfg: GateCfg | None = None, starts: list | None = None, pre_of=None,
                 feed_opt: dict | None = None, data_tag: str = "", missing_maps: dict | None = None):
        import torch

        self.starts_data = starts_data_of(starts or [])
        if starts:
            check_starts_data(data_tag, self.starts_data)

        self.cfg = cfg or GateCfg()
        self.loaded = loaded
        self.model = loaded.model
        self.bins = loaded.bins
        self.device = torch.device(device)
        self.out = Path(out)
        self.items = sorted(items, key=lambda it: it.key)
        self.unit_of_key = {it.key: i for i, it in enumerate(self.items)}
        self.feed_opt = dict(feed_opt or {})
        self.pre_of = pre_of
        self.map_input: bool | None = pre_of is not None
        self.missing_maps = missing_maps
        self.data_tag = data_tag
        m = self.model
        self.reach = m.wm.cfg.reach()
        if self.reach < J:
            raise ValueError(f"world model reach {self.reach} < open-loop depth {J}")
        if self.cfg.cond not in CONDS:
            raise ValueError(f"cond {self.cfg.cond!r}: expected one of {list(CONDS)}")
        if self.cfg.steps < self.reach:
            raise ValueError(f"T {self.cfg.steps} < world model reach {self.reach}: the next window must hold the reach rows")
        if self.cfg.segment % m.net.core.every or self.cfg.steps % self.cfg.segment:
            raise ValueError(f"segment {self.cfg.segment} must divide T {self.cfg.steps} and be a multiple of the memory write period {m.net.core.every}")
        self.ctx = wt.context()
        self.seen_pairs = gh.seen_pairs(self.bins, self.ctx.dims["self_scalar"])
        gu.check_dims(self.ctx.dims)
        self.bunker_id = ut.action_id("Build_Bunker")
        self.cache = wt.GameCache(self.ctx, pre_of, workers=self.cfg.game_workers)
        self.feed = None
        self.held = None
        self.ended = False
        self.pos_before = None
        self.lanes_of = None
        self.buf = None
        from uranium import kernels
        from uranium.device import FEED_HOST, GATE_FAST, feed_host, gate_fast
        from uranium.kernels import belief as belief_kernel, core as core_kernel, pack, spatial

        net = self.model.net
        self.used = {**core_kernel.applied(net.core, self.device), **pack.applied(net.encoder.entity, self.device), **spatial.applied(net, self.device, "f32")} if gate_fast() else {}
        self.host = feed_host(self.device)
        self.impl = kernels.meta(self.model.net, self.device, extra={FEED_HOST: "on" if self.host else "off", GATE_FAST: "on" if gate_fast() else "off",
                                                                       **kernels.act_only(), **self.used, **belief_kernel.applied(self.model.belief, self.device)})
        self.hosted = None
        self.starts = self._start_keys(starts or [])
        self.branch = self._branch_keys()
        self.probe = self._probe_keys()
        self.zerg = np.array([gu.is_zerg(it.meta.get("enemy_race")) for it in self.items] + [False], bool)
        self.tl_unit = self.zerg.copy()
        for u, _ in self.probe:
            self.tl_unit[u] = True
        self.n_units = len(self.items)
        self.unit_class: dict = {}
        self.labels: dict = {}
        self.windows = 0
        self.parts = 0
        self.snap = 0
        self.done = False
        self.acc = self._zero_acc()
        self.bufs = Buffers()
        self.state = self._zero_state()
        self.carry = (np.zeros((self.cfg.lanes, 4), bool), np.zeros(self.cfg.lanes, np.int64) - 1)
        self.policy_tail = None
        self.started_at = time.time()

    def _start_keys(self, starts: list) -> dict:
        out = {}
        for s in starts:
            u = self.unit_of_key.get((s["rep"], int(s["persp"])))
            if u is None:
                continue
            sets = s.get("sets") or {"all": s["group"]}
            sg = tuple(GROUPS.index(sets[n]) if n in sets else -1 for n in SETS)
            out[(u, int(s["step"]))] = (sg[0], sg)
        if out and all(v[0] < 0 for v in out.values()):
            raise ValueError("no start point is in the 'all' set: ①-1·①-2·①-3 and ①-S1 would be empty (make the starts with --sets all ...)")
        return out

    def _branch_keys(self) -> dict:
        out = {}
        for u, it in enumerate(self.items):
            if it.meta.get("branch_frame") is not None:
                out[(u, ld.branch_first_step(it.meta, self._step_frames()))] = 1
        return out

    def _probe_keys(self) -> dict:
        if self.cfg.probe_rows <= 0:
            return {}
        sf = self._step_frames()
        out = {}
        for u, it in enumerate(self.items):
            for s in gu.probe_steps(it.key, ld.branch_first_step(it.meta, sf), it.steps(sf), sf, self.cfg.probe_rows, self.cfg.probe_seed,
                                    self.cfg.probe_max_frame):
                out[(u, int(s))] = 0
        return out

    def _step_frames(self) -> int:
        from uranium.step import STEP_FRAMES

        return int(self.feed_opt.get("step_frames", STEP_FRAMES))

    def _zero_acc(self) -> dict:
        u, nk = len(self.items), len(self.model.wm.cfg.distances)
        dx = self.model.wm.widths[0]
        return {"exp_sum": np.zeros((u, nk, len(TERMS))), "exp_cnt": np.zeros((u, nk, len(TERMS))), "exp_all_sum": np.zeros((u, nk, len(TERMS))),
                "exp_all_cnt": np.zeros((u, nk, len(TERMS))), "lat_sum": np.zeros((u, nk)), "lat_cnt": np.zeros((u, nk)), "bel_sum": np.zeros(u), "bel_cnt": np.zeros(u),
                "rec_sum": np.zeros(u), "rec_cnt": np.zeros(u), "s1_sum": np.zeros((3, len(S1_STEPS), dx)), "s1_sq": np.zeros((3, len(S1_STEPS), dx)),
                "s1_n": np.zeros((3, len(S1_STEPS))), "s1_ent": np.zeros((3, len(S1_STEPS))), "bc_sum": np.zeros(u), "bc_cnt": np.zeros(u),
                "agree_sum": np.zeros(u), "agree_full_sum": np.zeros(u), "bc_bad": np.zeros(u), "bc_deferred": np.zeros(u), "bc_no_obs": np.zeros(u)}

    def _zero_state(self):
        z = self.model.net.zero_state(self.cfg.lanes, self.device)
        return (z.g.float(), z.h.float(), z.n)

    def _opt(self) -> tf.Options:
        o = tf.Options(compact=True, enemy=False, privileged=False, race_mask=0.0, augment=False, unknown_ratio=0.0,
                       pinned=self.device.type == "cuda", buffers=self.cfg.buffers)
        for k, v in self.feed_opt.items():
            setattr(o, k, v)
        return o

    def _open(self, pos: list | None) -> None:
        import torch

        self.feed = tf.TrainFeed.fixed(self.items, self.cfg.lanes, self.cfg.steps, pre_of=self.pre_of, opt=self._opt(), pos=pos)
        self.lanes_of = ld.lanes_of([it.steps(self.feed.step_frames) for it in self.feed.items], self.cfg.lanes)
        if not self.host and (self.buf is None or self.buf.numel() < self.feed.layout.bytes):
            self.buf = torch.empty(self.feed.layout.bytes, dtype=torch.uint8, device=self.device)

    def _main(self):
        from uranium.train import Data

        if self.feed is None:
            self._open(None)
        if self.held is not None:
            c, self.held = self.held, None
            return self._data(c)
        if self.ended:
            return None
        c = self.feed.next()
        if c is None:
            self.ended = True
            return None
        return self._data(c)

    def _data(self, c):
        from uranium.train import Data

        d = Data(c, self.device, self.buf, host=self.host)
        if self.host:
            self.hosted = d
        return d

    def _release(self) -> None:
        if self.hosted is not None:
            self.hosted.release()
            self.hosted = None

    def _lookahead(self):
        from uranium.train import Data

        self.pos_before = self.feed.position()
        if self.ended:
            return None
        c = self.feed.next()
        if c is None:
            self.ended = True
            return None
        self.held = c
        return Data(c, self.device, prefix=self.reach)

    def _window(self):
        from uranium.train import make_window

        main = self._main()
        if main is None:
            return None
        la = self._lookahead()
        r = self.reach
        extra = la.rows[:, :r] if la is not None else np.zeros((main.lanes, r), tf.ROW)
        rows = np.concatenate([main.rows, extra], 1)
        if ((rows["flags"] & tf.ROW_VALID != 0) & (rows["sym"] != 0)).any():
            raise RuntimeError("gate measurement feed must not augment (sym != 0)")
        items = self.feed.items
        ahead = self.held.rows if self.held is not None else main.rows
        nxt = wt.upcoming(items, self.lanes_of, ahead, 1)
        if self.held is not None:
            lok = (ahead["flags"] & tf.ROW_VALID) != 0
            nxt = [items[int(i)] for i in np.unique(ahead["item"][lok])] + nxt
        self.cache.want(nxt)
        raw = wt.window_targets(self.cache, self.bins, items, rows, threads=self.cfg.label_threads)
        ok = (rows["flags"] & tf.ROW_VALID) != 0
        for i in np.unique(rows["item"][ok]):
            it = items[int(i)]
            if it.key not in self.unit_class:
                self.unit_class[it.key] = start_class(self.cache.get(it).regions())
        self.cache.keep({items[int(i)].key for i in np.unique(rows["item"][ok])} | {it.key for it in nxt})
        tf.tally_rows(self.labels, self.feed, main.rows, main.bc_label, self.feed.sources)
        return make_window(main, la, raw, rows, r, self.device), rows, raw

    def run(self, max_windows: int | None = None, stop=None) -> bool:
        done_here = 0
        while not self.done:
            if max_windows is not None and done_here >= max_windows:
                self.save()
                return False
            if stop is not None and stop():
                self.save()
                return False
            got = self._window()
            if got is None:
                self.done = True
                self.save()
                break
            try:
                self.measure(*got)
            finally:
                self._release()
            self.windows += 1
            done_here += 1
            if self.windows % self.cfg.save_every == 0:
                self.save()
        return True

    def _units(self, rows: np.ndarray) -> np.ndarray:
        return rows["item"].astype(np.int64)

    def measure(self, win, rows: np.ndarray, raw: dict) -> None:
        import torch

        from uranium.kernels import core as core_kernel, spatial
        from uranium.model.core import State
        from uranium.model.stage1 import ema_targets
        from uranium.model.world import target_masks

        m = self.model
        net, wm = m.net, m.wm
        L, T, seg = self.cfg.lanes, self.cfg.steps, self.cfg.segment
        g, h, n = self.state
        st = State(g, h, h.new_empty(0), h.new_empty(0), n)
        masks = target_masks(win.tgt, T, wm.cfg)
        masks_all = target_masks(replace(win.tgt, iron=torch.zeros_like(win.tgt.iron)), T, wm.cfg)
        valid_np = ((rows["flags"] & tf.ROW_VALID) != 0) & ((rows["flags"] & tf.ROW_TRAIN) != 0)
        units = self._units(rows)
        first_np = (rows["flags"] & tf.ROW_START) != 0
        game_np = np.cumsum(first_np, 1)
        ev1 = raw["event"][:, :T, 0].astype(bool)
        prev = np.concatenate([self.carry[0][:, None], ev1[:, :-1]], 1)
        prev_unit = np.concatenate([self.carry[1][:, None], units[:, :T - 1]], 1)
        pers = prev & ~first_np[:, :T, None] & (prev_unit == units[:, :T])[..., None]
        last_ok = (rows["flags"][:, T - 1] & tf.ROW_VALID) != 0
        self.carry = (np.where(last_ok[:, None], ev1[:, T - 1], False), np.where(last_ok, units[:, T - 1], -1))
        tl, tl_want = self._timeline(rows, raw, valid_np, units)
        tail = self.policy_tail
        self.ema_cache = {}
        maps = [net.encoder.spatial, *([] if wm.ema is None else [wm.ema.enc.spatial])] if self.used.get(spatial.SPATIAL_FUSE) == "fused" else []
        with torch.no_grad(), spatial.encoders(*maps):
            x_target = ema_targets(wm, win, T + self.reach, seg) if self.cfg.latent else None
            for s0 in range(0, T, seg):
                s1 = s0 + seg
                obs = win.obs_of(s0, s1)
                enc = self._encode(obs)
                x = enc.x.view(L, seg, -1)
                base = net.core.refresh(st)
                if self.used.get(core_kernel.CORE_LOOP) == "fused":
                    gr, uu, st = core_kernel.seq(net.core, x, base, win.first[:, s0:s1])
                else:
                    gr, uu, st, _ = net.core.seq_bank(x, st, win.first[:, s0:s1])
                ctx = {"s0": s0, "s1": s1, "enc": enc, "obs": obs, "gr": gr, "u": uu, "base": base, "x": x, "masks": masks, "masks_all": masks_all, "units": units, "valid": valid_np,
                       "game": game_np, "pers": pers, "rows": rows, "raw": raw, "tail": tail, "x_target": x_target}
                self._rows(win, ctx)
                self._specials(win, ctx)
                self._probe(ctx)
                self._bunker(ctx, tl, tl_want)
                if self.cfg.policy:
                    self._policy(win, ctx)
                    tail = self._policy_tail(ctx, min(tf.BC_OBS_LEAD, seg))
        self.policy_tail = tail
        self.state = (st.g.float(), st.h.float(), st.n)
        if tl_want.any():
            self.bufs.add("timeline", {k: tl[k][tl_want] for k in gu.TIMELINE.names})

    def _timeline(self, rows, raw, valid_np, units):
        T = self.cfg.steps
        u = units[:, :T]
        want = valid_np[:, :T] & self.tl_unit[np.where(u >= 0, u, len(self.items))]
        tl = np.zeros(want.shape, gu.TIMELINE)
        tl["p_bunker"] = np.nan
        if not want.any():
            return tl, want
        r = rows[:, :T][want]
        uniq, inv = np.unique(r["item"].astype(np.int64), return_inverse=True)
        games = [self.cache.get(self.feed.items[int(i)]) for i in uniq]
        got = wmlabel.targets(self.ctx, games, inv.astype(np.uint32), r["step"].astype(np.uint32), want={"priv", "self_scalar", "self_visible"},
                              threads=self.cfg.label_threads)
        for k, v in gu.timeline_values(got["priv"], got["self_scalar"], got["self_visible"]).items():
            tl[k][want] = v
        ev = raw["event"][:, :T, 0, ARRIVE]
        ok = raw["valid"][:, :T, 0] != 0
        tl["arrive"][want] = np.where(ok[want], ev[want] != 0, gu.UNKNOWN)
        tl["unit"][want] = u[want]
        tl["step"][want] = r["step"]
        return tl, want

    def _probe(self, c) -> None:
        import torch

        pr = self._special_rows(c, self.probe)
        if not pr:
            return
        lanes = torch.tensor([r[0] for r in pr], device=c["gr"].device)
        ts = torch.tensor([r[1] - c["s0"] for r in pr], device=c["gr"].device)
        self.bufs.add("probe", {"unit": np.array([int(c["units"][r[0], r[1]]) for r in pr], np.int32),
                                "step": np.array([int(c["rows"]["step"][r[0], r[1]]) for r in pr], np.uint32),
                                "x": c["gr"][lanes, ts].float().cpu().numpy().astype(np.float16)})

    def _policy_tail(self, c, k: int) -> dict:
        import torch

        L, seg = self.cfg.lanes, self.cfg.segment
        ti = torch.from_numpy((np.arange(L)[:, None] * seg + np.arange(seg - k, seg)).reshape(-1)).to(c["gr"].device)
        return {"rows": c["rows"][:, c["s1"] - k:c["s1"]].copy(), "gr": c["gr"].reshape(L * seg, -1)[ti], "u": c["u"].reshape(L * seg, -1)[ti],
                "enc": self._enc_rows(c["enc"], ti), "obs": c["obs"].index(ti)}

    def _bc_score(self, sp, enc, obs, labels):
        net = self.model.net
        nll = (-net.heads(sp, enc, obs, labels, 1.0, None)["joint"]).double().cpu().numpy()
        greedy = net.heads(sp, enc, obs, None, 0.0, None)["chosen"]
        la = labels.action.long()
        info = net.table.info(la)
        same = greedy["action"] == la
        full = same & (~info["target_unit"] | (greedy["target_unit"] == labels.target_unit.long())) & (~info["target_loc"] | (greedy["target_loc"] == labels.target_loc.long()))
        return nll, same.cpu().numpy(), full.cpu().numpy()

    def _policy(self, win, c) -> None:
        import torch

        if win.bc_labels_of is None:
            raise RuntimeError("gate BC NLL needs the window BC labels (bc_labels_of, 048-R7): the model record is not the BC label")
        s0, s1 = c["s0"], c["s1"]
        rows = c["rows"][:, s0:s1]
        tail = c.get("tail")
        k = 0 if tail is None else tail["rows"].shape[1]
        w = rows["bc_weight"].astype(np.float64) * c["valid"][:, s0:s1]
        col, hit = tf.bc_obs_cols(np.concatenate([tail["rows"], rows], 1) if k else rows, k)
        units = c["units"][:, s0:s1].reshape(-1)
        a = self.acc
        np.add.at(a["bc_deferred"], units, ((w > 0) & (rows["bc_obs_step"] != rows["step"])).reshape(-1).astype(np.float64))
        np.add.at(a["bc_no_obs"], units, np.where(hit, 0.0, w).reshape(-1))
        w = np.where(hit, w, 0.0)
        if not (w > 0).any():
            return
        net = self.model.net
        L, S = w.shape
        R = w.size
        sp = net.skip(c["gr"].reshape(R, -1), c["u"].reshape(R, -1))
        enc, obs = c["enc"], c["obs"]
        own = np.where(col >= k, col - k, np.arange(S))
        if (own != np.arange(S)).any():
            idx = torch.from_numpy((np.arange(L)[:, None] * S + own).reshape(R)).to(sp.device)
            sp, enc, obs = sp[idx], self._enc_rows(enc, idx), obs.index(idx)
        labels = win.bc_labels_of(s0, s1)
        nll, agree, agree_full = self._bc_score(sp, enc, obs, labels)
        back = np.flatnonzero((hit & (col < k) & (w > 0)).reshape(R))
        if back.size:
            dev = sp.device
            rr = torch.from_numpy(back).to(dev)
            ti = torch.from_numpy((np.arange(L)[:, None] * k + np.minimum(col, k - 1)).reshape(R)[back]).to(dev)
            got = self._bc_score(net.skip(tail["gr"][ti], tail["u"][ti]), self._enc_rows(tail["enc"], ti), tail["obs"].index(ti), labels.index(rr))
            for arr, v in zip((nll, agree, agree_full), got):
                arr[back] = v
        wf = w.reshape(R)
        ok = np.isfinite(nll)
        np.add.at(a["bc_sum"], units, np.where(ok, wf * np.where(ok, nll, 0.0), 0.0))
        np.add.at(a["bc_cnt"], units, np.where(ok, wf, 0.0))
        np.add.at(a["agree_sum"], units, np.where(ok, wf * agree, 0.0))
        np.add.at(a["agree_full_sum"], units, np.where(ok, wf * agree_full, 0.0))
        np.add.at(a["bc_bad"], units, np.where(ok, 0.0, wf))

    def _bunker(self, c, tl, want) -> None:
        import torch

        s0, s1 = c["s0"], c["s1"]
        u = c["units"][:, s0:s1]
        m = want[:, s0:s1] & self.zerg[np.where(u >= 0, u, len(self.items))]
        if not m.any():
            return
        net = self.model.net
        dev = c["gr"].device
        rr = torch.from_numpy(np.flatnonzero(m.reshape(-1))).to(dev)
        R = m.size
        sp = net.skip(c["gr"].reshape(R, -1)[rr], c["u"].reshape(R, -1)[rr])
        enc = self._enc_rows(c["enc"], rr)
        obs = c["obs"]
        tm = obs.type_mask[rr]
        ub = net.heads.bypass(sp, enc, obs.entity_mask[rr])
        lp = net.heads.action_logp(sp, enc.c, tm, ub)
        lane, t = np.nonzero(m)
        tl["p_bunker"][lane, t + s0] = lp[:, self.bunker_id].float().exp().cpu().numpy()
        tl["open"][lane, t + s0] = tm[:, self.bunker_id].bool().cpu().numpy()

    def _rows(self, win, c) -> None:
        import torch
        import torch.nn.functional as F

        from uranium.model.belief import BeliefTarget
        from uranium.device import gate_fast
        from uranium.model.world import bce

        m = self.model
        wm, bel = m.wm, m.belief
        L, seg = self.cfg.lanes, self.cfg.segment
        s0, s1 = c["s0"], c["s1"]
        R = L * seg
        gr_f = c["gr"].reshape(R, -1)
        tg = win.tgt
        y = BeliefTarget(win.belief.idx[:, s0:s1].reshape(R, -1), win.belief.frac[:, s0:s1].reshape(R, -1), win.belief.mask[:, s0:s1].reshape(R))
        b_f = self._cond_b(gr_f, y, c)
        xt = c.get("x_target")
        labels = win.labels_of(s0, s1)
        iron = tg.iron.bool()[:, s0:s1]
        unknown = (win.unknown[:, s0:s1].bool() | iron).reshape(R)
        a1 = wm.unknown(wm.action_full(c["enc"], labels, win.acts.cell[:, s0:s1].reshape(R), torch.zeros(R, dtype=torch.bool, device=gr_f.device)),
                        unknown)
        a_unk = wm.unknown_action.to(gr_f.dtype).expand(R, -1)
        units = c["units"][:, s0:s1].reshape(R)
        masks = c["masks"]
        exp_v = torch.zeros(R, len(wm.cfg.distances), len(TERMS), dtype=torch.float64, device=gr_f.device)
        exp_m = torch.zeros_like(exp_v)
        exp_va = torch.zeros_like(exp_v)
        exp_ma = torch.zeros_like(exp_v)
        lat_v = torch.zeros(R, len(wm.cfg.distances), dtype=torch.float64, device=gr_f.device)
        lat_m = torch.zeros_like(lat_v)
        ev_mask_all = torch.zeros(R, len(wm.cfg.distances), dtype=torch.bool, device=gr_f.device)
        ev_score = torch.zeros(R, 2, len(wm.cfg.distances), 4, dtype=torch.float32, device=gr_f.device)
        ev_mask = torch.zeros(R, len(wm.cfg.distances), dtype=torch.bool, device=gr_f.device)
        vals = torch.zeros(R, len(wm.cfg.distances), dtype=torch.float32, device=gr_f.device)
        for di, k in enumerate(wm.cfg.distances):
            if k == 1:
                a = a1
            else:
                a = wm.unknown(wm.action_summary(win.acts.sum_kind[:, s0:s1, di - 1].reshape(R, -1), win.acts.sum_cell[:, s0:s1, di - 1].reshape(R, -1)),
                               unknown)
            o = wm.heads(gr_f, a, b_f, k)
            ou_ev = wm.head_event(gr_f, a_unk, b_f, k) if gate_fast() else wm.heads(gr_f, a_unk, b_f, k).event
            mk = {p: v[:, s0:s1].reshape(R) for p, v in masks[f"d{k}"].items()}
            mka = {p: v[:, s0:s1].reshape(R) for p, v in c["masks_all"][f"d{k}"].items()}
            pi = tg.priv_idx[:, s0 + k:s1 + k].reshape(R, -1)
            pf = tg.priv_frac[:, s0 + k:s1 + k].reshape(R, -1)
            si = tg.self_idx[:, s0 + k:s1 + k].reshape(R, -1)
            sf = tg.self_frac[:, s0 + k:s1 + k].reshape(R, -1)
            ev = tg.event[:, s0:s1, di].reshape(R, -1)
            oc = tg.outcome[:, s0:s1].reshape(R).long().clamp(0, wm.cfg.outcomes - 1)
            terms = (wm.priv_layout.ce(o.priv_logits, pi, pf).mean(-1), wm.self_layout.ce(o.self_logits, si, sf).mean(-1), bce(o.event, ev).mean(-1),
                     F.cross_entropy(o.outcome.float(), oc, reduction="none"))
            tm = (mk["state"], mk["state"], mk["interval"], mk["outcome"])
            tma = (mka["state"], mka["state"], mka["interval"], mka["outcome"])
            for ti, (v, mm, ma) in enumerate(zip(terms, tm, tma)):
                exp_v[:, di, ti] = torch.where(mm, v.double(), 0.0)
                exp_m[:, di, ti] = mm.double()
                exp_va[:, di, ti] = torch.where(ma, v.double(), 0.0)
                exp_ma[:, di, ti] = ma.double()
            if xt is not None:
                lv = (o.x.float() - xt[:, s0 + k:s1 + k].reshape(R, -1).float()).pow(2).mean(-1)
                lat_v[:, di] = torch.where(mk["state"], lv.double(), 0.0)
                lat_m[:, di] = mk["state"].double()
            ev_mask_all[:, di] = mka["interval"]
            ev_score[:, 0, di] = torch.sigmoid(o.event.float())
            ev_score[:, 1, di] = torch.sigmoid(ou_ev.float())
            ev_mask[:, di] = mk["interval"]
            vals[:, di] = o.value()
        rec = wm.self_layout.ce(wm.recon(c["enc"].x), tg.self_idx[:, s0:s1].reshape(R, -1), tg.self_frac[:, s0:s1].reshape(R, -1)).mean(-1)
        rec_m = masks["start"][:, s0:s1].reshape(R)
        bnll = bel.value_nll(gr_f, y).sum(-1)
        bm = y.mask.bool()
        a = self.acc
        np.add.at(a["exp_sum"], units, exp_v.cpu().numpy())
        np.add.at(a["exp_cnt"], units, exp_m.cpu().numpy())
        np.add.at(a["exp_all_sum"], units, exp_va.cpu().numpy())
        np.add.at(a["exp_all_cnt"], units, exp_ma.cpu().numpy())
        if xt is not None:
            np.add.at(a["lat_sum"], units, lat_v.cpu().numpy())
            np.add.at(a["lat_cnt"], units, lat_m.cpu().numpy())
        np.add.at(a["bel_sum"], units, torch.where(bm, bnll.double(), 0.0).cpu().numpy())
        np.add.at(a["bel_cnt"], units, bm.double().cpu().numpy())
        np.add.at(a["rec_sum"], units, torch.where(rec_m, rec.double(), 0.0).cpu().numpy())
        np.add.at(a["rec_cnt"], units, rec_m.double().cpu().numpy())
        keep = rec_m.cpu().numpy()
        if keep.any():
            ev_lab = tg.event[:, s0:s1].reshape(R, len(wm.cfg.distances), -1).cpu().numpy()
            outc = tg.outcome[:, s0:s1].reshape(R).cpu().numpy().astype(np.int16)
            ook = tg.outcome_ok[:, s0:s1].reshape(R).cpu().numpy()
            pers = c["pers"][:, s0:s1].reshape(R, -1)
            self.bufs.add("rows", {"unit": units[keep].astype(np.int32), "step": c["rows"]["step"][:, s0:s1].reshape(R)[keep].astype(np.uint32),
                                   "ev_score": ev_score.cpu().numpy()[keep].astype(np.float16), "ev_label": ev_lab[keep].astype(bool),
                                   "ev_mask": ev_mask.cpu().numpy()[keep], "ev_mask_all": ev_mask_all.cpu().numpy()[keep], "ev_pers": pers[keep].astype(bool),
                                   "outcome": np.where(ook, outc, -1)[keep].astype(np.int8), "value": vals.cpu().numpy()[keep].astype(np.float16)})

    def _cond_b(self, gr_f, y, c):
        import torch

        bel = self.model.belief
        if self.cfg.cond == "truth":
            return bel.condition(gr_f, y, 0.0)
        gen = torch.Generator().manual_seed(cond_seed(self.cfg.seed, self.windows, c["s0"]))
        return bel.vector(bel.normalize_bins(bel.sample(gr_f, 1, 1.0, gen)[:, 0]))

    def _special_rows(self, c, keys: dict):
        L, seg = self.cfg.lanes, self.cfg.segment
        s0, s1 = c["s0"], c["s1"]
        out = []
        if not keys:
            return out
        units, steps = c["units"], c["rows"]["step"]
        for lane in range(L):
            for t in range(s0, s1):
                if not (c["rows"]["flags"][lane, t] & tf.ROW_VALID):
                    continue
                g = keys.get((int(units[lane, t]), int(steps[lane, t])))
                if g is not None:
                    out.append((lane, t, g))
        return out

    def _specials(self, win, c) -> None:
        sp = self._special_rows(c, self.starts)
        br = self._special_rows(c, self.branch)
        if br:
            self._branch_rows(win, c, br)
        if sp:
            self._open_loop(win, c, sp)

    def _row_of(self, c, lane: int, t: int) -> int:
        return lane * self.cfg.segment + (t - c["s0"])

    @staticmethod
    def _tail_to(tail: dict | None, device) -> dict | None:
        from uranium.model.encoder import Encoded

        if tail is None:
            return None
        e = tail["enc"]
        enc = Encoded(e.x.to(device), e.e.to(device), e.s8.to(device), [s.to(device) for s in e.skips], e.c.to(device), e.s_raw.to(device))
        return {"rows": tail["rows"].copy(), "gr": tail["gr"].to(device), "u": tail["u"].to(device), "enc": enc, "obs": tail["obs"].to(device)}

    def _encode(self, obs, encoder=None, x_only=False):
        import torch

        from uranium.device import gate_fast
        from uranium.kernels import pack
        from uranium.model.encoder import Encoded

        net = self.model.net
        m = obs.entity_mask
        rows, n = m.shape
        packed = self.used.get(pack.ENTITY_PACK) == "on"
        if not packed and (not gate_fast() or rows <= ENC_ROWS):
            got = net.encode(obs) if encoder is None else encoder(obs)
            return got.x if x_only else got
        last = (m.long() * torch.arange(1, n + 1, device=m.device)).amax(1)
        order = torch.argsort(last, stable=True)
        tops = last[order].cpu().numpy()
        out = None
        step = PACK_ROWS if packed else ENC_ROWS
        for a in range(0, rows, step):
            b = min(rows, a + step)
            idx = order[a:b]
            k = max(1, int(tops[b - 1]))
            sub = obs.index(idx)
            sub = replace(sub, **{f: getattr(sub, f)[:, :k] for f in ENTITY_FIELDS})
            got = (net.encoder if encoder is None else encoder)(sub, tops[a:b] if packed else None)
            if x_only:
                if out is None:
                    out = got.x.new_empty((rows,) + tuple(got.x.shape[1:]))
                out[idx] = got.x
                continue
            if out is None:
                def blank(t):
                    return t.new_empty((rows,) + tuple(t.shape[1:]))

                out = Encoded(blank(got.x), got.e.new_zeros((rows, n) + tuple(got.e.shape[2:])), blank(got.s8), [blank(s) for s in got.skips],
                              blank(got.c), blank(got.s_raw))
            out.x[idx] = got.x
            out.e[idx, :k] = got.e
            out.s8[idx] = got.s8
            for s, g in zip(out.skips, got.skips):
                s[idx] = g
            out.c[idx] = got.c
            out.s_raw[idx] = got.s_raw
        return out

    def _enc_rows(self, enc, rows):
        from uranium.model.encoder import Encoded

        return Encoded(enc.x[rows], enc.e[rows], enc.s8[rows], [s[rows] for s in enc.skips], enc.c[rows], enc.s_raw[rows])

    def _truth_b(self, win, gr, lanes, ts):
        from uranium.model.belief import BeliefTarget

        y = BeliefTarget(win.belief.idx[lanes, ts], win.belief.frac[lanes, ts], win.belief.mask[lanes, ts])
        return self.model.belief.condition(gr, y, 0.0)

    def _branch_rows(self, win, c, rows_list) -> None:
        import torch

        m = self.model
        wm = m.wm
        dev = c["gr"].device
        lanes = torch.tensor([r[0] for r in rows_list], device=dev)
        ts = torch.tensor([r[1] for r in rows_list], device=dev)
        gr = c["gr"][lanes, ts - c["s0"]]
        b = self._truth_b(win, gr, lanes, ts)
        unknown = win.unknown.bool()[lanes, ts] | win.tgt.iron.bool()[lanes, ts]
        rec = {"unit": [], "step": [], "value": [], "event": []}
        vals, evs = [], []
        for di, k in enumerate(wm.cfg.distances):
            if k == 1:
                rr = torch.tensor([self._row_of(c, r[0], r[1]) for r in rows_list], device=dev)
                labels = win.labels_of(c["s0"], c["s1"]).index(rr)
                a = wm.unknown(wm.action_full(self._enc_rows(c["enc"], rr), labels, win.acts.cell[lanes, ts], torch.zeros_like(unknown)), unknown)
            else:
                a = wm.unknown(wm.action_summary(win.acts.sum_kind[lanes, ts, di - 1], win.acts.sum_cell[lanes, ts, di - 1]), unknown)
            o = wm.heads(gr, a, b, k)
            p = torch.sigmoid(o.event.float())
            vals.append(o.value().float())
            evs.append(p[:, ARRIVE] + p[:, ENGAGE])
        rec["unit"] = np.array([int(c["units"][r[0], r[1]]) for r in rows_list], np.int32)
        rec["step"] = np.array([int(c["rows"]["step"][r[0], r[1]]) for r in rows_list], np.uint32)
        rec["value"] = torch.stack(vals, 1).cpu().numpy().astype(np.float32)
        rec["event"] = torch.stack(evs, 1).cpu().numpy().astype(np.float32)
        self.bufs.add("branch", rec)

    def _state_at(self, c, lanes, ts):
        import torch

        from uranium.model.core import State

        from uranium.device import gate_fast

        core = self.model.net.core
        base = c["base"]
        cur = base.index(lanes)
        x = c["x"]
        s0 = c["s0"]
        hi = int(ts.max())
        gr = None
        fast = gate_fast()
        for i in range(s0, hi + 1):
            fi = self._first[lanes, i]
            if fast:
                out, _, cur = self._bank_step(x[lanes, i - s0], cur, fi, ts >= i)
                gr = out if gr is None else torch.where((ts >= i)[:, None], out.to(gr.dtype), gr)
                continue
            out, _, nxt = core.step(x[lanes, i - s0], cur, fi)
            live = ts >= i
            merged = []
            for name in ("g", "h", "k", "v", "n"):
                a, b = getattr(cur, name), getattr(nxt, name)
                mm = live.view(-1, *([1] * (a.dim() - 1)))
                merged.append(torch.where(mm, b.to(a.dtype), a))
            cur = State(*merged)
            gr = out if gr is None else torch.where((ts >= i)[:, None], out.to(gr.dtype), gr)
        return cur, gr

    def _bank_step(self, x, st, first=None, live=None):
        import torch

        from uranium.model.core import Ext, State

        core = self.model.net.core
        pk, pv = core.pos_kv_cached()
        alive = torch.ones_like(st.n, dtype=torch.bool)
        out, u, g, n, _, ext = core.step_in_block(x, first, st.g, st.n, alive, core.empty_ext(st), st, pk, pv)
        w = ext.ok if live is None else ext.ok & live
        idx = w.nonzero().squeeze(1)
        if idx.numel():
            sub = core.merge(st.index(idx), g[idx], n[idx], Ext(ext.h[idx], ext.k[idx], ext.v[idx], ext.slot[idx], ext.ok[idx]))
            st.h[idx], st.k[idx], st.v[idx] = sub.h, sub.k, sub.v
        if live is not None:
            g = torch.where(live[:, None], g.to(st.g.dtype), st.g)
            n = torch.where(live, n, st.n)
        return out, u, State(g, st.h, st.k, st.v, n)

    def _open_loop(self, win, c, starts) -> None:
        import torch

        from uranium.device import gate_fast

        bel = self.model.belief
        dev = c["gr"].device
        s0 = c["s0"]
        n = len(starts)
        lanes = torch.tensor([s[0] for s in starts], device=dev)
        ts = torch.tensor([s[1] for s in starts], device=dev)
        self._first = win.first.bool()
        state, gr_t = self._state_at(c, lanes, ts)
        gr_seq = c["gr"][lanes, ts - s0]
        y_t = (win.belief.idx[lanes, ts], win.belief.frac[lanes, ts])
        gens = [torch.Generator().manual_seed(start_seed(self.cfg.seed, self.items[int(c["units"][s[0], s[1]])].key, int(c["rows"]["step"][s[0], s[1]])))
                for s in starts]
        if gate_fast():
            z = torch.cat([bel.sample(gr_t[i:i + SAMPLE_STARTS], SAMPLES, 1.0, generators=gens[i:i + SAMPLE_STARTS]) for i in range(0, n, SAMPLE_STARTS)])
        else:
            z = torch.stack([bel.sample(gr_t[i:i + 1], SAMPLES, 1.0, gens[i])[0] for i in range(n)])
        tg = win.tgt
        rec = {k: np.zeros((n,) + shp, np.float32) for k, shp in ROLL_SHAPES}
        ok = np.zeros((n, J), bool)
        ok_k = np.zeros((n, 2), bool)
        roll = [i for i, s in enumerate(starts) if s[2][0] >= 0]
        if roll:
            ri = torch.tensor(roll, device=dev)
            sub, sub_ok, sub_ok_k = self._roll(win, c, [starts[i] for i in roll], lanes[ri], ts[ri], state.index(ri), gr_t[ri], z[ri])
            for k in rec:
                rec[k][roll] = sub[k]
            ok[roll], ok_k[roll] = sub_ok, sub_ok_k
        u_np = np.array([int(c["units"][s[0], s[1]]) for s in starts], np.int32)
        rec.update({"unit": u_np, "step": np.array([int(c["rows"]["step"][s[0], s[1]]) for s in starts], np.uint32),
                    "frame": np.array([int(c["rows"]["frame"][s[0], s[1]]) for s in starts], np.uint32),
                    "group": np.array([s[2][0] for s in starts], np.int8), "set_group": np.array([s[2][1] for s in starts], np.int8).reshape(-1, len(SETS)), "ok": ok, "ok_k": ok_k,
                    "iron": (win.tgt.iron.bool()[lanes, ts]).cpu().numpy(), "z": z.cpu().numpy().astype(np.uint16),
                    "y_idx": y_t[0].cpu().numpy().astype(np.uint16), "y_frac": y_t[1].float().cpu().numpy(),
                    "self_idx": tg.self_idx[lanes, ts].cpu().numpy().astype(np.uint16), "self_frac": tg.self_frac[lanes, ts].float().cpu().numpy(),
                    "gr_gap": (gr_t.float() - gr_seq.float()).abs().amax(-1).cpu().numpy()})
        rec["hidden"] = gh.hidden_mask(rec["y_idx"], rec["self_idx"], self.seen_pairs, rec["y_idx"].shape[1])
        fut_s, fut_p = [], []
        for j in S1_STEPS:
            fut_s.append(_yb(tg.self_idx, tg.self_frac, lanes, ts + j))
            fut_p.append(_yb(tg.priv_idx, tg.priv_frac, lanes, ts + j))
        rec["fut_self"] = torch.stack(fut_s, 1).cpu().numpy().astype(np.float16)
        rec["fut_priv"] = torch.stack(fut_p, 1).cpu().numpy().astype(np.float16)
        self.bufs.add("starts", rec)

    def _roll(self, win, c, starts, lanes, ts, state, gr_t, z):
        import torch

        from uranium.device import gate_fast

        fast = gate_fast()
        m = self.model
        net, wm, bel = m.net, m.wm, m.belief
        dev = c["gr"].device
        s0 = c["s0"]
        n = len(starts)
        b_samp = bel.vector(bel.normalize_bins(z[:, :ROLL].reshape(n * ROLL, -1))).view(n, ROLL, -1)
        b_true = self._truth_b(win, gr_t, lanes, ts)
        b_rows = torch.cat([b_samp, b_true[:, None].to(b_samp.dtype)], 1).reshape(n * (ROLL + 1), -1)
        rep = torch.arange(n, device=dev).repeat_interleave(ROLL + 1)
        st = state.index(rep)
        gr = gr_t[rep]
        unknown = (win.unknown.bool()[lanes, ts] | win.tgt.iron.bool()[lanes, ts])[rep]
        rr = torch.tensor([self._row_of(c, s[0], s[1]) for s in starts], device=dev)
        labels = win.labels_of(s0, c["s1"]).index(rr)
        a1 = wm.unknown(wm.action_full(self._enc_rows(c["enc"], rr), labels, win.acts.cell[lanes, ts], torch.zeros(n, dtype=torch.bool, device=dev)),
                        unknown[::ROLL + 1])[rep]
        tg = win.tgt
        L = self.cfg.lanes
        game = torch.as_tensor(c["game"], device=dev)
        valid = torch.as_tensor(c["valid"], device=dev)
        ema = self._ema_span(win, s0, c["s1"] + self.reach)
        x_true = ema[lanes]

        y_self0 = _yb(tg.self_idx, tg.self_frac, lanes, ts)
        y_priv0 = _yb(tg.priv_idx, tg.priv_frac, lanes, ts)
        x0 = x_true[torch.arange(n, device=dev), ts - s0]
        zp = z[:, :ROLL, :y_priv0.shape[1]].float()
        rec = {k: np.zeros((n,) + shp, np.float32) for k, shp in ROLL_SHAPES}
        ok = np.zeros((n, J), bool)
        ok_k = np.zeros((n, 2), bool)

        def err(out, j_idx):
            tt = ts + j_idx
            ys = _yb(tg.self_idx, tg.self_frac, lanes, tt)
            yp = _yb(tg.priv_idx, tg.priv_frac, lanes, tt)
            es = (wm.self_layout.expected(out.self_logits) - ys[rep]).abs().mean(-1).view(n, ROLL + 1)
            ep = (wm.priv_layout.expected(out.priv_logits) - yp[rep]).abs().mean(-1).view(n, ROLL + 1)
            xt = x_true[torch.arange(n, device=dev), tt - s0]
            el = (out.x.float() - xt[rep].float()).pow(2).sum(-1).view(n, ROLL + 1)
            live = valid[lanes, tt] & (game[lanes, tt] == game[lanes, ts])
            pair = lambda e: torch.stack([e[:, :ROLL].mean(1), e[:, ROLL]], 1)
            return pair(es), pair(ep), pair(el), ys, yp, xt, live

        out = wm.heads(gr, a1, b_rows, 1)
        x_hat = out.x
        for j in range(1, J + 1):
            if j > 1:
                gr, _, st = self._bank_step(x_hat.to(gr.dtype), st) if fast else net.core_step(x_hat.to(gr.dtype), st)
                kind = win.acts.kind[lanes, ts + j - 1][rep]
                cell = win.acts.cell[lanes, ts + j - 1][rep]
                out = wm.heads(gr, wm.unknown(wm.action_coarse(kind, cell), unknown), b_rows, 1)
                x_hat = out.x
            es, ep, el, ys, yp, xt, live = err(out, j)
            rec["e_self"][:, :, j - 1] = es.cpu().numpy()
            rec["e_priv"][:, :, j - 1] = ep.cpu().numpy()
            rec["lat"][:, :, j - 1] = el.cpu().numpy()
            rec["pers_self"][:, j - 1] = (y_self0 - ys).abs().mean(-1).cpu().numpy()
            rec["pers_priv"][:, j - 1] = (y_priv0 - yp).abs().mean(-1).cpu().numpy()
            rec["pers_priv_sample"][:, j - 1] = (zp - yp[:, None]).abs().mean(-1).mean(1).cpu().numpy()
            rec["lat_den"][:, j - 1] = (x0.float() - xt.float()).pow(2).sum(-1).cpu().numpy()
            ok[:, j - 1] = live.cpu().numpy()
            if j in S1_STEPS:
                self._s1(S1_STEPS.index(j), x_hat.view(n, ROLL + 1, -1), xt, live)
        for ki, k in enumerate(HEAD_K):
            di = wm.cfg.distances.index(k)
            a = wm.unknown(wm.action_summary(win.acts.sum_kind[lanes, ts, di - 1], win.acts.sum_cell[lanes, ts, di - 1])[rep], unknown)
            o = wm.heads(gr_t[rep], a, b_rows, k)
            es, ep, el, _, _, _, live = err(o, k)
            rec["k_self"][:, :, ki] = es.cpu().numpy()
            rec["k_priv"][:, :, ki] = ep.cpu().numpy()
            rec["k_lat"][:, :, ki] = el.cpu().numpy()
            ok_k[:, ki] = live.cpu().numpy()
        return rec, ok, ok_k

    def _ema_span(self, win, a: int, b: int):
        import torch

        from uranium.device import gate_fast

        T = self.cfg.steps
        L = self.cfg.lanes
        parts = []
        if gate_fast():
            seg = self.cfg.segment
            a0 = a - a % seg
            for c0 in range(a0, b, seg):
                x = self.ema_cache.get(c0)
                if x is None:
                    c1 = min(c0 + seg, T if c0 < T else T + self.reach)
                    x = self._encode(win.obs_of(c0, c1), self.model.wm.ema.enc, x_only=True).view(L, c1 - c0, -1)
                    self.ema_cache[c0] = x
                parts.append(x)
            return torch.cat(parts, 1)[:, a - a0:b - a0]
        if a < T:
            e = min(b, T)
            parts.append(self.model.wm.ema(win.obs_of(a, e)).view(L, e - a, -1))
        if b > T:
            e0 = max(a, T)
            parts.append(self.model.wm.ema(win.obs_of(e0, b)).view(L, b - e0, -1))
        return torch.cat(parts, 1)

    def _s1(self, si: int, x_hat, x_true, live) -> None:
        import torch

        sim = self.model.wm.simnorm
        live_f = live.float()

        def ent(x):
            p = x.float().view(*x.shape[:-1], -1, sim).clamp_min(1e-12)
            return -(p * p.log()).sum(-1).mean(-1)

        a = self.acc
        for ci, xx in enumerate((x_hat[:, :ROLL].reshape(-1, x_hat.shape[-1]), x_hat[:, ROLL], x_true)):
            w = live_f.repeat_interleave(ROLL) if ci == 0 else live_f
            xx = xx.float()
            a["s1_sum"][ci, si] += (xx * w[:, None]).sum(0).double().cpu().numpy()
            a["s1_sq"][ci, si] += (xx.pow(2) * w[:, None]).sum(0).double().cpu().numpy()
            a["s1_n"][ci, si] += float(w.sum())
            a["s1_ent"][ci, si] += float((ent(xx) * w).sum())

    def units_info(self) -> list[dict]:
        out = []
        for it in self.items:
            m = it.meta
            out.append({"rep": it.key[0], "persp": int(it.key[1]), "player_id": m.get("perspective_player_id"), "src": str(m.get("src", "")), "trunk": m.get("trunk"), "race": m.get("race"),
                        "enemy_race": m.get("enemy_race"), "enemy_name": enemy_name(m), "result": wmlabel.outcome(m)[0], "iron": not (tf.loss_mask(m) & tf.LOSS_ACTION_EFFECT), "map": m.get("map_family"), "branch_frame": m.get("branch_frame"),
                        "start_class": self.unit_class.get(it.key)})
        return out

    def save(self) -> None:
        import torch

        self.out.mkdir(parents=True, exist_ok=True)
        wrote = False
        for name in PARTS:
            d = self.bufs.take(name)
            (self.out / name).mkdir(exist_ok=True)
            if d is not None:
                _save_npz(self.out / name / f"{name}_{self.parts:05d}.npz", d)
                wrote = True
        if wrote:
            self.parts += 1
        self.snap += 1
        _save_npz(snap_path(self.out, ACC, self.snap), self.acc)
        g, h, n = self.state
        blob = {"g": g.cpu(), "h": h.cpu(), "n": n.cpu(), "carry_ev": torch.from_numpy(self.carry[0].copy()), "carry_unit": torch.from_numpy(self.carry[1].copy()),
                "policy_tail": self._tail_to(self.policy_tail, "cpu")}
        _atomic(snap_path(self.out, LANES, self.snap), lambda p: torch.save(blob, p))
        fs = self.feed.state() if self.feed is not None else None
        if fs is not None and self.pos_before is not None:
            fs["pos"] = list(self.pos_before)
        meta = {"version": VERSION, "checkpoint": str(self.loaded.path), "checkpoint_sha256": self.loaded.sha256, "train_step": self.loaded.meta.get("step"),
                "train_config": self.loaded.meta.get("train"), "train_net": self.loaded.meta.get("net"), "data": self.data_tag,
                "train_stage": {k: self.loaded.meta.get(k) for k in TRAIN_STAGE_KEYS},
                "items": items_fingerprint(self.items), "n_units": self.n_units, "windows": self.windows, "parts": self.parts, "snap": self.snap, "done": self.done,
                "ended": self.ended and self.held is None, "feed": fs, "cfg": asdict(self.cfg), "starts": len(self.starts), "starts_sha256": starts_hash(self.starts), "starts_data": self.starts_data, "probe": len(self.probe), "step_frames": self._step_frames(),
                "device": str(self.device), "precision": "f32", "impl": self.impl, "map_input": self.map_input, "missing_maps": self.missing_maps, "distances": [int(k) for k in self.model.wm.cfg.distances], "units": self.units_info(), "unit_class": [[k[0], int(k[1]), v] for k, v in self.unit_class.items()],
                "labels": self.labels, "wall_s": time.time() - self.started_at}
        _atomic(self.out / STATE, lambda p: p.write_text(json.dumps(meta), encoding="utf-8"))
        self._drop_snaps()

    def _drop_snaps(self) -> None:
        for kind in (ACC, LANES):
            keep = snap_path(self.out, kind, self.snap)
            for f in self.out.glob(f"{kind}_*.*"):
                if f != keep:
                    f.unlink()

    def resume(self) -> bool:
        import torch

        p = self.out / STATE
        if not p.exists():
            return False
        meta = json.loads(p.read_text(encoding="utf-8"))
        if meta["version"] != VERSION:
            raise RuntimeError(f"{p}: version {meta['version']}")
        if meta["checkpoint_sha256"] != self.loaded.sha256 or meta["items"] != items_fingerprint(self.items) or {**asdict(GateCfg()), **meta["cfg"]} != asdict(self.cfg):
            raise RuntimeError(f"{p}: checkpoint, data or settings differ from the saved run, resume refused")
        if meta["starts"] != len(self.starts) or meta["starts_sha256"] != starts_hash(self.starts) or meta.get("starts_data", "") != self.starts_data:
            raise RuntimeError(f"{p}: start list differs from the saved run, resume refused")
        if "impl" in meta and list(meta["impl"]) != list(self.impl):
            raise RuntimeError(f"{p}: implementation switches {meta['impl']} differ from this run's {self.impl}, resume refused (032-R19)")
        if meta.get("map_input") is None:
            from uranium.storage.config import elog

            self.map_input = None
            elog(f"[gate] {p}: the saved run does not say whether it was scored with map precompute; resumed {'with' if self.pre_of is not None else 'without'} it, not compared")
        elif meta["map_input"] != self.map_input:
            raise RuntimeError(f"{p}: the saved run was scored {'with' if meta['map_input'] else 'without'} map precompute (--no-maps), resume refused (031)")
        if meta.get("missing_maps") is None:
            if self.missing_maps is not None and self.map_input is not None:
                from uranium.storage.config import elog

                elog(f"[gate] {p}: the saved run does not say how many games had no map precompute, now {self.missing_maps['games']}; not compared")
            self.missing_maps = None
        elif meta["missing_maps"] != self.missing_maps:
            raise RuntimeError(f"{p}: the saved run had {meta['missing_maps']['games']} games without map precompute, now {(self.missing_maps or {}).get('games')} or other maps, resume refused (031)")
        self.windows, self.parts, self.snap, self.done = int(meta["windows"]), int(meta["parts"]), int(meta["snap"]), bool(meta["done"])
        for name in PARTS:
            for f in sorted((self.out / name).glob(f"{name}_*.npz")) if (self.out / name).exists() else ():
                if int(f.stem.split("_")[-1]) >= self.parts:
                    f.unlink()
        self._drop_snaps()
        self.acc = {**self._zero_acc(), **read_acc(self.out, meta)}
        blob = torch.load(snap_path(self.out, LANES, self.snap), map_location="cpu", weights_only=False)
        self.state = (blob["g"].to(self.device), blob["h"].to(self.device), blob["n"].to(self.device))
        self.carry = (blob["carry_ev"].numpy().copy(), blob["carry_unit"].numpy().copy())
        self.policy_tail = self._tail_to(blob["policy_tail"], self.device)
        self.unit_class = {(r[0], int(r[1])): r[2] for r in meta["unit_class"]}
        self.labels = meta.get("labels", {})
        if not self.done and meta["feed"] is not None:
            self._open(list(meta["feed"]["pos"]))
            self.ended = bool(meta.get("ended", False))
        return True

    def close(self) -> None:
        self._release()
        self.held = None
        if self.feed is not None:
            self.feed.close()
            self.feed = None
        self.cache.close()
        self.ctx.close()
