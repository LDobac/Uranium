from dataclasses import dataclass

import numpy as np
import torch

from uranium.model.batch import ActionBatch, PrivBatch
from uranium.model.encoder import Encoded
from uranium.model.heads import HEAD_NAMES, coarse_label
from uranium.model.stage1 import Stage1

HEAD_WEIGHTS = {"action": 1.0, "queued": 0.2, "selected": 1.0, "target_unit": 1.0, "target_loc": 1.0}
IMAGINE_WEIGHTS = {"type": 1.0, "loc": 1.0}
CRITIC_WEIGHT = 0.5
RESULT_VALUE = {0: 1.0, 1: -1.0, 2: 0.0}


@dataclass
class Stage2Weights:
    heads: dict
    imagine: dict
    critic: float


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
                       device) -> Stage2Window:
    lanes, steps = valid.shape
    row, src, w, col = bc_rows(rows, rows["bc_weight"], valid)
    y, cw = critic_targets(result, rows["loss_mask"], valid)

    def T(a, dtype):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dtype).to(device)

    return Stage2Window(lanes, steps, labels, T(row, torch.long), T(src, torch.long), T(w, torch.float32), col,
                        torch.tensor(float(w.sum()), device=device), T(y, torch.float32), T(cw, torch.float32),
                        torch.tensor(float(cw.sum()), device=device), priv_of, weights)


def enc_rows(enc: Encoded, rows) -> Encoded:
    return Encoded(enc.x[rows], enc.e[rows], enc.s8[rows], [s[rows] for s in enc.skips], enc.c[rows], enc.s_raw[rows])


def segment_loss(sw: Stage2Window, model: Stage1, s0: int, s1: int, obs, enc, gr, u):
    net = model.net
    lanes, seg = sw.lanes, s1 - s0
    R = lanes * seg
    gr_f = gr.reshape(R, -1)
    sp = net.skip(gr_f, u.reshape(R, -1))
    zero = sp.new_zeros((), dtype=torch.float32)
    a, b = np.searchsorted(sw.bc_col, [s0, s1], "left")
    heads = {h: zero for h in HEAD_NAMES}
    im = {"type": zero, "loc": zero}
    bc_total, im_total = zero, zero
    if b > a:
        src = sw.bc_src[a:b]
        r = (src // sw.steps) * seg + (src % sw.steps - s0)
        w = sw.bc_w[a:b]
        lab = sw.labels.index(sw.bc_row[a:b])
        e = enc_rows(enc, r)
        o = obs.index(r)
        logp = net.heads(sp[r], e, o, lab, 1.0, None)["logp"].float()
        den = sw.bc_count.clamp_min(1.0)
        for j, h in enumerate(HEAD_NAMES):
            heads[h] = (-logp[:, j] * w).sum() / den
            bc_total = bc_total + sw.weights.heads[h] * heads[h]
        cell = coarse_label(lab, net.table, o.entity_cell, net.cfg.input.map_size, net.cfg.heads.imagine_grid, o.entity_mask)
        ilp = net.imagine(gr_f[r], o.type_mask, {"action": lab.action, "loc": cell})["logp"].float()
        im["type"] = (-ilp[:, 0] * w).sum() / den
        im["loc"] = (-ilp[:, 1] * w).sum() / den
        im_total = sw.weights.imagine["type"] * im["type"] + sw.weights.imagine["loc"] * im["loc"]
    cy = sw.critic_y[:, s0:s1].reshape(R)
    cw = sw.critic_w[:, s0:s1].reshape(R)
    v = net.critic(sp, PrivBatch(sw.priv_of(s0, s1)))
    critic = (((v.float() - cy) ** 2) * cw).sum() / sw.critic_count.clamp_min(1.0)
    loss = bc_total + im_total + sw.weights.critic * critic
    parts = {"bc": bc_total.detach(), "imagine": im_total.detach(), "critic": critic.detach(), "imagine.type": im["type"].detach(),
             "imagine.loc": im["loc"].detach()}
    for h in HEAD_NAMES:
        parts[f"bc.{h}"] = heads[h].detach()
    terms = {"bc": bc_total, "imagine": im_total, "critic": sw.weights.critic * critic}
    return loss, parts, terms


def bind(sw: Stage2Window):
    def extra(model, s0, s1, obs, enc, gr, u, wm_out=None):
        return segment_loss(sw, model, s0, s1, obs, enc, gr, u)

    return extra
