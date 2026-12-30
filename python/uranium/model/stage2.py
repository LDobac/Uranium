from dataclasses import dataclass, field

import numpy as np
import torch

from uranium.env import env_choice
from uranium.model.batch import ActionBatch, PrivBatch
from uranium.model.encoder import Encoded
from uranium.model.heads import HEAD_NAMES, TARGET_LOC, coarse_label
from uranium.model.stage1 import TRAIN_GRAPH, Stage1, train_graph

HEAD_WEIGHTS = {"action": 1.0, "queued": 0.2, "selected": 1.0, "target_unit": 1.0, "target_loc": 1.0}
IMAGINE_WEIGHTS = {"type": 1.0, "loc": 1.0}
CRITIC_WEIGHT = 0.5
RESULT_VALUE = {0: 1.0, 1: -1.0, 2: 0.0}
LOC_ROWS = "URANIUM_LOC_ROWS"
LOC_ROW_MODES = ("off", "exact", "pow2")
LOC_FLOOR = 4
ROLLOUT_LOSS = ("off", "cut")


@dataclass
class Stage2Weights:
    heads: dict
    imagine: dict
    critic: float
    rollout: str = "off"


@dataclass
class Stage2Window:
    lanes: int
    steps: int
    labels: ActionBatch
    bc_row: torch.Tensor
    bc_src: torch.Tensor
    bc_w: torch.Tensor
    bc_col: np.ndarray
    bc_count: torch.Tensor
    critic_y: torch.Tensor
    critic_w: torch.Tensor
    critic_count: torch.Tensor
    priv_of: object
    weights: Stage2Weights
    bc_loc: np.ndarray
    bc_n: int = 0
    segs: dict = field(default_factory=dict)


def bc_rows(rows: np.ndarray, bc_weight: np.ndarray, valid: np.ndarray):
    from uranium.shard import trainfeed as tf

    lanes, t = valid.shape
    col, hit = tf.bc_obs_cols(rows, 0)
    w = np.where(hit & valid, bc_weight.astype(np.float32), np.float32(0.0))
    lane, step = np.nonzero(w > 0)
    src = col[lane, step]
    order = np.lexsort((step, lane, src))
    lane, step, src = lane[order], step[order], src[order]
    return lane * t + step, lane * t + src, w[lane, step], src


def critic_targets(result: np.ndarray, loss_mask: np.ndarray, valid: np.ndarray):
    from uranium import wmlabel
    from uranium.shard import trainfeed as tf

    known = (result != wmlabel.RESULT_NONE) & ((loss_mask & tf.LOSS_CRITIC) != 0) & valid
    y = np.zeros(result.shape, np.float32)
    for k, v in RESULT_VALUE.items():
        y[result == k] = v
    return np.where(known, y, np.float32(0.0)), known.astype(np.float32)


def make_stage2_window(labels: ActionBatch, rows: np.ndarray, valid: np.ndarray, result: np.ndarray, priv_of, weights: Stage2Weights,
                       device, uses_loc: np.ndarray) -> Stage2Window:
    lanes, steps = valid.shape
    row, src, w, col = bc_rows(rows, rows["bc_weight"], valid)
    y, cw = critic_targets(result, rows["loss_mask"], valid)

    def T(a, dtype):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dtype).to(device)

    return Stage2Window(lanes, steps, labels, T(row, torch.long), T(src, torch.long), T(w, torch.float32), col,
                        torch.tensor(float(w.sum()), device=device), T(y, torch.float32), T(cw, torch.float32),
                        torch.tensor(float(cw.sum()), device=device), priv_of, weights, uses_loc.reshape(-1)[row], int(row.size))


def enc_rows(enc: Encoded, rows) -> Encoded:
    return Encoded(enc.x[rows], enc.e[rows], enc.s8[rows], [s[rows] for s in enc.skips], enc.c[rows], enc.s_raw[rows])


def bc_cap(n: int, rows: int) -> int:
    if n <= 0:
        return 0
    if n <= rows // 2:
        return max(1, rows // 2)
    if n <= rows:
        return rows
    step = max(1, rows // 8)
    return -(-n // step) * step


def pad_cap(n: int, rows: int) -> int:
    return n if train_graph() == "off" else bc_cap(n, rows)


def loc_rows_mode() -> str:
    mode = env_choice(LOC_ROWS, LOC_ROW_MODES, "off")
    if mode == "exact" and train_graph() != "off":
        raise ValueError(f"{LOC_ROWS}=exact needs {TRAIN_GRAPH}=off: its row count changes every segment, use pow2 (032-R19)")
    return mode


def location_uses(action: np.ndarray, target_kind: np.ndarray) -> np.ndarray:
    return target_kind[np.clip(action.astype(np.int64), 0, target_kind.size - 1)] == TARGET_LOC


def _pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def location_rows(used: np.ndarray, cap: int, mode: str, fixed: bool) -> np.ndarray | None:
    if mode == "off" or cap == 0:
        return None
    at = np.flatnonzero(used)
    n = max(1, at.size)
    if mode == "pow2":
        n = _pow2(max(n, -(-cap // LOC_FLOOR)) if fixed else n)
    if n >= cap:
        return None
    rest = np.setdiff1d(np.arange(n), at, assume_unique=True)[:n - at.size]
    return np.concatenate([at, rest])


def _padded(t: torch.Tensor, cap: int) -> torch.Tensor:
    return torch.cat([t, t[:1].expand(cap - t.shape[0])])


def segment_inputs(sw: Stage2Window, s0: int, s1: int) -> dict:
    got = sw.segs.get((s0, s1))
    if got is not None:
        return got
    seg = s1 - s0
    a, b = (int(x) for x in np.searchsorted(sw.bc_col, [s0, s1], "left"))
    cap = pad_cap(b - a, sw.lanes * seg)
    src = sw.bc_src[a:b]
    w = sw.bc_w[a:b]
    rows = _padded((src // sw.steps) * seg + (src % sw.steps - s0), cap)
    loc = location_rows(sw.bc_loc[a:b], cap, loc_rows_mode(), train_graph() != "off")
    out = {"rows": rows, "loc_rows": None if loc is None else torch.from_numpy(loc).to(rows.device),
           "w": torch.cat([w, w.new_zeros(cap - w.shape[0])]), "labels": sw.labels.index(_padded(sw.bc_row[a:b], cap)),
           "bc_count": sw.bc_count, "critic_y": sw.critic_y[:, s0:s1].reshape(-1), "critic_w": sw.critic_w[:, s0:s1].reshape(-1),
           "critic_count": sw.critic_count, "priv": sw.priv_of(s0, s1), "weights": sw.weights}
    sw.segs[(s0, s1)] = out
    return out


def rollout_rows(lane, i, j: int, live):
    p = i - (j - 1)
    pc = p.clamp_min(0)
    return pc, (p >= 0) & live[lane, pc].bool()


def rollout_loss(head, rolled: dict, r, seg: int, w, den, type_mask, labels: dict, wt: dict):
    if not rolled:
        raise ValueError("no rolled-out states: the rolled-out imagine loss needs a world model rollout of 2 steps or more (041-R35)")
    lane, i = r // seg, r % seg
    per = []
    for key, (g_j, live) in rolled.items():
        pc, ok = rollout_rows(lane, i, int(key[1:]), live)
        lp = head(g_j[lane, pc].detach(), type_mask, labels)["logp"].float()
        per.append(((wt["type"] * -lp[:, 0] + wt["loc"] * -lp[:, 1]) * (w * ok.to(w.dtype))).sum() / den)
    return torch.stack(per).mean()


def segment_loss(model: Stage1, inp: dict, obs, enc, gr, u, wm_out=None):
    net = model.net
    wt = inp["weights"]
    rows = gr.shape[0] * gr.shape[1]
    gr_f = gr.reshape(rows, -1)
    sp = net.skip(gr_f, u.reshape(rows, -1))
    zero = sp.new_zeros((), dtype=torch.float32)
    r, w, lab = inp["rows"], inp["w"], inp["labels"]
    heads = {h: zero for h in HEAD_NAMES}
    im = {"type": zero, "loc": zero}
    bc_total, im_total, rolled = zero, zero, zero
    if r.shape[0] > 0:
        den = inp["bc_count"].clamp_min(1.0)
        e = enc_rows(enc, r)
        o = obs.index(r)
        logp = net.heads(sp[r], e, o, lab, 1.0, None, inp["loc_rows"])["logp"].float()
        for j, h in enumerate(HEAD_NAMES):
            heads[h] = (-logp[:, j] * w).sum() / den
            bc_total = bc_total + wt.heads[h] * heads[h]
        cell = coarse_label(lab, net.table, o.entity_cell, net.cfg.input.map_size, net.cfg.heads.imagine_grid, o.entity_mask)
        want = {"action": lab.action, "loc": cell}
        ilp = net.imagine(gr_f[r], o.type_mask, want)["logp"].float()
        im = {"type": (-ilp[:, 0] * w).sum() / den, "loc": (-ilp[:, 1] * w).sum() / den}
        im_total = wt.imagine["type"] * im["type"] + wt.imagine["loc"] * im["loc"]
        if wt.rollout != "off":
            rolled = rollout_loss(net.imagine, {} if wm_out is None else wm_out["g"], r, gr.shape[1], w, den, o.type_mask, want, wt.imagine)
            im_total = im_total + rolled
    v = net.critic(sp, PrivBatch(inp["priv"]))
    critic = (((v.float() - inp["critic_y"]) ** 2) * inp["critic_w"]).sum() / inp["critic_count"].clamp_min(1.0)
    loss = bc_total + im_total + wt.critic * critic
    parts = {"bc": bc_total.detach(), "imagine": im_total.detach(), "critic": critic.detach(), "imagine.type": im["type"].detach(),
             "imagine.loc": im["loc"].detach()}
    if wt.rollout != "off":
        parts["imagine.rollout"] = rolled.detach()
    for h in HEAD_NAMES:
        parts[f"bc.{h}"] = heads[h].detach()
    terms = {"bc": bc_total, "imagine": im_total, "critic": wt.critic * critic}
    return loss, parts, terms


class StaticExtra:
    def __init__(self, inp: dict):
        self.inp = inp

    def __call__(self, model, s0, s1, obs, enc, gr, u, wm_out=None):
        return segment_loss(model, self.inp, obs, enc, gr, u, wm_out)


class SegmentExtra:
    static = StaticExtra

    def __init__(self, sw: Stage2Window):
        self.sw = sw

    def params(self, model) -> list:
        return bc_params(model)

    def inputs(self, s0: int, s1: int) -> dict:
        return segment_inputs(self.sw, s0, s1)

    def forget(self) -> None:
        self.sw.segs.clear()

    def __call__(self, model, s0, s1, obs, enc, gr, u, wm_out=None):
        return segment_loss(model, self.inputs(s0, s1), obs, enc, gr, u, wm_out)


def bind(sw: Stage2Window) -> SegmentExtra:
    return SegmentExtra(sw)


def bc_params(model: Stage1) -> list:
    return [p for p in (*model.net.heads.parameters(), *model.net.imagine.parameters()) if p.requires_grad]
