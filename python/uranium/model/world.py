import copy
from dataclasses import dataclass, field, fields
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.device import train_compiled
from uranium.model.batch import ActionBatch, ObsBatch
from uranium.model.bins import BinLayout
from uranium.model.config import UraniumNetConfig
from uranium.model.core import Bank, State
from uranium.model.encoder import Encoded, Encoder, ema_front, ema_out, ema_rows, spanned_x
from uranium.model.heads import ActionTable, coarse_cells, threshold_mask
from uranium.model.layers import Mlp, call_linear, simnorm
from uranium.model.rollout import Imaginer, chunk_call
from uranium.model.wgrad import grad_store, sink_linear
from uranium.model.widths import NewWidths

WIN, LOSS, DRAW = 0, 1, 2
PARTS = ("latent", "self", "priv", "event", "outcome", "terminal", "mask")


@dataclass
class WMConfig:
    action: int = 512
    sample: int = 512
    distances: list = field(default_factory=lambda: [1, 8, 32])
    rollout: int = 5
    detail_drop: float = 0.5
    ema_tau: float = 0.05
    events: int = 4
    outcomes: int = 3
    loss_chunk: int = 512

    def check(self) -> "WMConfig":
        if self.distances[0] != 1 or sorted(set(self.distances)) != list(self.distances):
            raise ValueError(f"world model distances {self.distances}: must start at 1 and increase (035 §1)")
        if self.rollout < 1:
            raise ValueError("rollout K must be at least 1 (035 §5)")
        if self.loss_chunk < 0:
            raise ValueError(f"world model loss_chunk = {self.loss_chunk}: expected >= 0 (0 = no chunking)")
        for name in ("detail_drop", "ema_tau"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"world model {name} = {v}: expected [0, 1]")
        return self

    def reach(self) -> int:
        return max(max(self.distances), self.rollout)


@dataclass
class WMOut:
    x: torch.Tensor
    self_logits: torch.Tensor
    priv_logits: torch.Tensor
    event: torch.Tensor
    outcome: torch.Tensor
    terminal: torch.Tensor
    mask: torch.Tensor

    def allowed(self) -> torch.Tensor:
        return threshold_mask(torch.sigmoid(self.mask.float()))

    def value(self) -> torch.Tensor:
        p = F.softmax(self.outcome.float(), -1)
        return p[..., WIN] - p[..., LOSS]


@dataclass
class WMTarget:
    self_idx: torch.Tensor
    self_frac: torch.Tensor
    priv_idx: torch.Tensor
    priv_frac: torch.Tensor
    event: torch.Tensor
    terminal: torch.Tensor
    amask: torch.Tensor
    outcome: torch.Tensor
    outcome_ok: torch.Tensor
    cut: torch.Tensor
    valid: torch.Tensor
    first: torch.Tensor
    iron: torch.Tensor


@dataclass
class WMActions:
    kind: torch.Tensor
    cell: torch.Tensor
    sum_kind: torch.Tensor
    sum_cell: torch.Tensor


def location_features(enc: Encoded, loc, side: int):
    loc = loc.long().clamp(0, side * side - 1)
    y, x = loc // side, loc % side
    out = []
    for f in [enc.s8, *enc.skips]:
        r, c, h, w = f.shape
        idx = (y * h // side) * w + x * w // side
        out.append(f.reshape(r, c, h * w).gather(2, idx.view(r, 1, 1).expand(r, c, 1)).squeeze(2))
    return torch.cat(out, 1)


class ActionEmbed(nn.Module):
    def __init__(self, cfg: UraniumNetConfig, d: int):
        super().__init__()
        acts = cfg.input.actions
        self.cells = coarse_cells(cfg) + 1
        self.kind = nn.Embedding(acts, d)
        self.queued = nn.Embedding(2, d)
        self.cell = nn.Embedding(self.cells, d)
        self.sel = nn.Linear(cfg.entity.d_model, d)
        self.tgt = nn.Linear(cfg.entity.d_model, d)
        self.loc = nn.Linear(sum(cfg.spatial.stages), d)
        self.summary = nn.Linear(acts + self.cells, d)
        self.side = cfg.input.map_size

    def full(self, enc: Encoded, act: ActionBatch, cell, keep, table: ActionTable):
        e = enc.e
        r, n, _ = e.shape
        a = act.action.long()
        info = table.info(a)
        sel = act.selected.long()
        picked = (sel[:, :, None] == torch.arange(n, device=e.device)[None, None]).any(1) & info["uses_select"][:, None]
        count = picked.sum(1)
        mean_e = torch.einsum("rn,rnd->rd", picked.to(e.dtype), e) / count.clamp_min(1)[:, None].to(e.dtype)
        tgt_e = e.gather(1, act.target_unit.long().clamp(0, n - 1).view(r, 1, 1).expand(r, 1, e.shape[2])).squeeze(1)
        loc_f = location_features(enc, act.target_loc, self.side)

        def gate(v, on):
            return v * on.to(v.dtype)[:, None]

        detail = gate(self.sel(mean_e), count > 0) + gate(self.tgt(tgt_e), info["target_unit"]) + gate(self.loc(loc_f.to(e.dtype)), info["target_loc"])
        queued = act.queued.long().clamp(0, 1) * info["uses_queued"].long()
        return self.kind(a) + self.queued(queued) + self.cell(cell.long()) + gate(detail, keep)

    def coarse(self, kind, cell):
        return self.kind(kind.long()) + self.cell(cell.long())

    def summarize(self, counts, cells):
        z = torch.cat([torch.log1p(counts.float()), torch.log1p(cells.float())], -1)
        return self.summary(z.to(self.summary.weight.dtype))


class WMHead(nn.Module):
    def __init__(self, d_in: int, d: int, widths: list[int]):
        super().__init__()
        self.l1 = nn.Linear(d_in, d)
        self.l2 = nn.Linear(d, d)
        self.out = nn.Linear(d, sum(widths))
        self.widths = widths
        self.x_norm = nn.LayerNorm(widths[0])

    def forward(self, z, lin=call_linear):
        x, *rest = lin(self.out, F.relu(lin(self.l2, F.relu(lin(self.l1, z))))).split(self.widths, -1)
        return (self.x_norm(x), *rest)


class EmaEncoder(nn.Module):
    def __init__(self, encoder: Encoder):
        super().__init__()
        self.enc = copy.deepcopy(encoder)
        self.widths = NewWidths()
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.enc.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.enc.eval()
        return self

    @torch.no_grad()
    def update(self, encoder: Encoder, tau: float):
        mine = [p for p in self.enc.parameters()]
        theirs = [p.detach() for p in encoder.parameters()]
        torch._foreach_lerp_(mine, theirs, tau)
        for b, s in zip(self.enc.buffers(), encoder.buffers()):
            b.copy_(s)

    @torch.no_grad()
    def forward(self, obs: ObsBatch):
        self.enc.eval()
        return self.enc(obs).x

    @torch.no_grad()
    def grouped(self, obs: ObsBatch, n, group: int, fns=None):
        self.enc.eval()
        return self.enc.grouped_x(obs, n, group) if fns is None else self.enc.grouped_static(obs, n, group, fns)

    @torch.no_grad()
    def spanned(self, parts: list, group: int, fns=None) -> list:
        self.enc.eval()
        return spanned_x(self.enc, parts, group, fns or (ema_front, ema_rows, ema_out))


class WorldModel(nn.Module):
    def __init__(self, net_cfg: UraniumNetConfig, table: ActionTable, self_bins: list[int], priv_bins: list[int], cfg: WMConfig | None = None):
        super().__init__()
        self.cfg = (cfg or WMConfig()).check()
        c = self.cfg
        if len(priv_bins) != net_cfg.input.privileged:
            raise ValueError(f"privileged bins: {len(priv_bins)} values, privileged summary has {net_cfg.input.privileged} (035 §2.1)")
        self.self_layout = BinLayout(self_bins)
        self.priv_layout = BinLayout(priv_bins)
        dx = net_cfg.summary.x
        self.simnorm = net_cfg.summary.simnorm
        acts = net_cfg.input.actions
        self.widths = [dx, self.self_layout.width, self.priv_layout.width, c.events, c.outcomes, 1, acts]
        d_in = net_cfg.state_width() + c.action + c.sample
        self.heads_k = nn.ModuleList(WMHead(d_in, net_cfg.world.hidden, self.widths) for _ in c.distances)
        self.act = ActionEmbed(net_cfg, c.action)
        self.unknown_action = nn.Parameter(torch.randn(c.action) * 0.02)
        self.recon_head = Mlp(dx, net_cfg.world.recon_hidden, self.self_layout.width)
        self.table = table
        self.state_width = net_cfg.state_width()
        self.ema = None

    def make_ema(self, encoder: Encoder) -> "WorldModel":
        self.ema = EmaEncoder(encoder)
        return self

    def action_full(self, enc: Encoded, act: ActionBatch, cell, drop_detail):
        return self.act.full(enc, act, cell, ~drop_detail.bool(), self.table)

    def action_coarse(self, kind, cell):
        return self.act.coarse(kind, cell)

    def action_summary(self, counts, cells):
        return self.act.summarize(counts, cells)

    def unknown(self, a, rows):
        return torch.where(rows.bool()[..., None], self.unknown_action.to(a.dtype).expand_as(a), a)

    def head_linears(self, k: int) -> list:
        head = self.heads_k[self.cfg.distances.index(k)]
        return [head.l1, head.l2, head.out]

    def heads(self, gr, a, b, k: int, lin=call_linear) -> WMOut:
        head = self.heads_k[self.cfg.distances.index(k)]
        z = torch.cat([gr, a.to(gr.dtype), b.to(gr.dtype)], -1)
        x, s, p, ev, oc, te, m = head(z, lin)
        return WMOut(simnorm(x, self.simnorm), s, p, ev, oc, te.squeeze(-1), m)

    def head_event(self, gr, a, b, k: int):
        head = self.heads_k[self.cfg.distances.index(k)]
        z = torch.cat([gr, a.to(gr.dtype), b.to(gr.dtype)], -1)
        lo = sum(head.widths[:3])
        hi = lo + head.widths[3]
        return F.linear(F.relu(head.l2(F.relu(head.l1(z)))), head.out.weight[lo:hi], head.out.bias[lo:hi])

    def leaf_value(self, gr, b):
        a = self.unknown_action.to(gr.dtype).expand(*gr.shape[:-1], -1)
        return self.heads(gr, a, b, 1).value()

    def imagine_step(self, net, state: State, gr, kind, cell, b):
        out = self.heads(gr, self.action_coarse(kind, cell), b, 1)
        s, _, state = net.core_step(out.x.to(gr.dtype), state)
        return out, s, state

    def recon(self, x, lin=call_linear):
        return self.recon_head(x, lin)

    def ema_targets(self, obs: ObsBatch, lanes: int):
        if self.ema is None:
            raise RuntimeError("EMA target encoder not made: call make_ema after the initial weights are loaded (035 §7)")
        return self.ema(obs).view(lanes, -1, self.widths[0])


def bce(logits, target):
    return F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")


TARGET_KEYS = ("self_idx", "self_frac", "priv_idx", "priv_frac", "event", "outcome", "terminal", "amask")
PART_MASK = ("state", "state", "state", "interval", "outcome", "terminal", "state")


def row_parts(wm: WorldModel, out: WMOut, x_t, tg: dict):
    return torch.stack([
        (out.x.float() - x_t.float()).pow(2).mean(-1),
        wm.self_layout.ce(out.self_logits, tg["self_idx"], tg["self_frac"]).mean(-1),
        wm.priv_layout.ce(out.priv_logits, tg["priv_idx"], tg["priv_frac"]).mean(-1),
        bce(out.event, tg["event"]).mean(-1),
        F.cross_entropy(out.outcome.float(), tg["outcome"].long().clamp(0, wm.cfg.outcomes - 1), reduction="none"),
        bce(out.terminal, tg["terminal"]),
        bce(out.mask, tg["amask"]).mean(-1),
    ], 1)


def part_counts(ok: dict):
    return torch.stack([ok[k] for k in PART_MASK], 1).float().sum(0)


def part_weights(ok: dict, count=None):
    m = torch.stack([ok[k] for k in PART_MASK], 1).float()
    return m / (m.sum(0) if count is None else count.to(m.device)).clamp_min(1.0)


def _head_chunk(wm: WorldModel, k: int, gr, a, b, x_t, w, *tg, sinks=None):
    out = wm.heads(gr, a, b, k, sink_linear(wm.head_linears(k), sinks))
    return (row_parts(wm, out, x_t, dict(zip(TARGET_KEYS, tg))) * w).sum(0), out.x


def _recon_chunk(wm: WorldModel, x, idx, frac, w, sinks=None):
    return (wm.self_layout.ce(wm.recon(x, sink_linear([wm.recon_head.l1, wm.recon_head.l2], sinks)), idx, frac).mean(-1) * w).sum()


def chunked(fn, chunk: int, rows: int, *args):
    if chunk <= 0 or chunk >= rows:
        return [fn(*args)]
    out = []
    for r0 in range(0, rows, chunk):
        part = [t[r0:r0 + chunk] for t in args]
        out.append(chunk_call(fn, *part))
    return out


def sinked(fn, mods: list, chunk: int, rows: int):
    store = grad_store()
    return fn if store is None or 0 < chunk < rows else partial(fn, sinks=store.take(mods, rows))


def head_loss(wm: WorldModel, k: int, gr, a, b, x_t, tg: dict, ok: dict, count=None):
    rows = gr.shape[0]
    fn = (train_compiled("head", _head_chunk) if gr.is_cuda and torch.is_grad_enabled() else None) or _head_chunk
    res = chunked(sinked(partial(fn, wm, k), wm.head_linears(k), wm.cfg.loss_chunk, rows), wm.cfg.loss_chunk, rows, gr, a, b, x_t, part_weights(ok, count), *[tg[n] for n in TARGET_KEYS])
    parts = torch.stack([r[0] for r in res]).sum(0)
    return dict(zip(PARTS, parts.unbind())), torch.cat([r[1] for r in res])


def recon_loss(wm: WorldModel, x, idx, frac, ok, count=None):
    m = ok.float()
    w = m / (m.sum() if count is None else count.to(m.device)).clamp_min(1.0)
    return torch.stack(chunked(sinked(partial(_recon_chunk, wm), [wm.recon_head.l1, wm.recon_head.l2], wm.cfg.loss_chunk, x.shape[0]), wm.cfg.loss_chunk, x.shape[0], x, idx, frac, w)).sum()


def shifted(t, k: int, steps: int):
    return t[:, k:k + steps]


def target_masks(tgt: WMTarget, steps: int, cfg: WMConfig) -> dict:
    valid = tgt.valid.bool()
    game = tgt.first.long().cumsum(1)
    iron = shifted(tgt.iron.bool(), 0, steps)
    start = shifted(valid, 0, steps)
    cut = tgt.cut.bool()

    def same(k):
        return start & shifted(valid, k, steps) & (shifted(game, k, steps) == shifted(game, 0, steps))

    nxt = same(1)
    outcome_ok = start & shifted(tgt.outcome_ok.bool(), 0, steps)
    out = {}
    for k in cfg.distances:
        keep = torch.ones_like(iron) if k == 1 else ~iron
        out[f"d{k}"] = {"state": same(k) & keep, "interval": nxt & keep, "terminal": nxt & keep & ~shifted(cut, 0, steps), "outcome": outcome_ok & keep}
    for j in range(2, cfg.rollout + 1):
        live = same(j) & ~iron
        out[f"r{j}"] = {"state": live, "interval": live, "terminal": live & ~shifted(cut, j - 1, steps), "outcome": live & outcome_ok}
    out["start"] = start
    return out


def check_lengths(cfg: WMConfig, lanes: int, steps: int, x_target, tgt: WMTarget, acts: WMActions):
    need = steps + cfg.reach()
    long = {"x_target": x_target, "actions.kind": acts.kind, "actions.cell": acts.cell}
    long.update({f"target.{f.name}": getattr(tgt, f.name) for f in fields(tgt)})
    for name, t in long.items():
        if t.shape[0] != lanes or t.shape[1] < need:
            raise ValueError(f"{name} {tuple(t.shape)}: need {lanes} lanes and {steps} + {cfg.reach()} steps (035 §7)")
    far = len(cfg.distances) - 1
    for name, t in (("actions.sum_kind", acts.sum_kind), ("actions.sum_cell", acts.sum_cell)):
        if tuple(t.shape[:3]) != (lanes, steps, far):
            raise ValueError(f"{name} {tuple(t.shape)}: need ({lanes}, {steps}, {far}, ..) (035 §3.3)")


def combine_terms(terms: dict, cfg: WMConfig):
    sums = {k: sum(p.values()) for k, p in terms.items()}
    near = torch.stack([sums["d1"]] + [sums[f"r{j}"] for j in range(2, cfg.rollout + 1)]).mean()
    return torch.stack([near] + [sums[f"d{k}"] for k in cfg.distances[1:]]).mean()


def loss_counts(tgt: WMTarget, steps: int, cfg: WMConfig) -> dict:
    masks = target_masks(tgt, steps, cfg)
    out = {k: part_counts({p: m.reshape(-1) for p, m in v.items()}) for k, v in masks.items() if k != "start"}
    out["start"] = masks["start"].float().sum()
    return out


def wm_loss(wm: WorldModel, net, gr, enc: Encoded, labels: ActionBatch, bank: Bank, x_target, b, tgt: WMTarget, acts: WMActions, unknown,
            generator=None, drop=None, counts: dict | None = None) -> dict:
    c = wm.cfg
    lanes, steps, _ = gr.shape
    check_lengths(c, lanes, steps, x_target, tgt, acts)
    if tuple(unknown.shape) != (lanes, steps):
        raise ValueError(f"unknown {tuple(unknown.shape)}: need ({lanes}, {steps}), the feed's action-unknown row flag (035 §3.4, K454)")
    dev = gr.device
    rows = lanes * steps
    masks = target_masks(tgt, steps, c)
    iron = shifted(tgt.iron.bool(), 0, steps)
    unknown = unknown.bool().to(dev) | iron
    if drop is None:
        drop = torch.rand(lanes, steps, generator=generator, device=dev) < c.detail_drop
    drop = drop.bool().to(dev)
    cnt = counts or {}

    def flat(d):
        return {k: v.reshape(rows, *v.shape[2:]) for k, v in d.items()}

    def targets(k, j0, di):
        return flat({"self_idx": shifted(tgt.self_idx, k, steps), "self_frac": shifted(tgt.self_frac, k, steps),
                     "priv_idx": shifted(tgt.priv_idx, k, steps), "priv_frac": shifted(tgt.priv_frac, k, steps),
                     "event": shifted(tgt.event[:, :, di], j0, steps), "terminal": shifted(tgt.terminal[:, :, di], j0, steps),
                     "amask": shifted(tgt.amask[:, :, di], j0, steps), "outcome": shifted(tgt.outcome, 0, steps)})

    gr_f = gr.reshape(rows, -1)
    b_f = b.reshape(rows, -1)
    cell0 = acts.cell[:, :steps].reshape(rows)
    a1 = wm.unknown(wm.action_full(enc, labels, cell0, drop.reshape(rows)), unknown.reshape(rows))
    terms, xs, gs = {}, {}, {}
    for di, k in enumerate(c.distances):
        if k == 1:
            a = a1
        else:
            a = wm.unknown(wm.action_summary(acts.sum_kind[:, :, di - 1].reshape(rows, -1), acts.sum_cell[:, :, di - 1].reshape(rows, -1)),
                           unknown.reshape(rows))
        terms[f"d{k}"], x = head_loss(wm, k, gr_f, a, b_f, shifted(x_target, k, steps).reshape(rows, -1), targets(k, 0, di), flat(masks[f"d{k}"]),
                                      cnt.get(f"d{k}"))
        xs[f"d{k}"] = x.view(lanes, steps, -1)
    if c.rollout > 1:
        im = Imaginer(net.core, bank, gr, tgt.first[:, :steps], c.rollout - 1, max(1, c.loss_chunk // lanes) if c.loss_chunk > 0 else 0)
        x_prev = xs["d1"]
        for j in range(2, c.rollout + 1):
            g_j = im.step(x_prev.to(gr.dtype))
            live = masks[f"r{j}"]["state"]
            kind = torch.where(live, shifted(acts.kind, j - 1, steps), 0)
            cell = torch.where(live, shifted(acts.cell, j - 1, steps), 0)
            a = wm.unknown(wm.action_coarse(kind, cell), unknown)
            terms[f"r{j}"], x = head_loss(wm, 1, g_j.reshape(rows, -1), a.reshape(rows, -1), b_f, shifted(x_target, j, steps).reshape(rows, -1),
                                          targets(j, j - 1, 0), flat(masks[f"r{j}"]), cnt.get(f"r{j}"))
            x_prev = x.view(lanes, steps, -1)
            xs[f"r{j}"] = x_prev
            gs[f"r{j}"] = (g_j, live)
    recon = recon_loss(wm, enc.x, tgt.self_idx[:, :steps].reshape(rows, -1), tgt.self_frac[:, :steps].reshape(rows, -1), masks["start"].reshape(rows),
                       cnt.get("start"))
    return {"wm": combine_terms(terms, c), "recon": recon, "terms": terms, "x": xs, "g": gs, "unknown": unknown, "drop": drop}
