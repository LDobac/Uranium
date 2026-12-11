import copy
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.model.batch import ActionBatch, ObsBatch
from uranium.model.bins import BinLayout
from uranium.model.config import UraniumNetConfig
from uranium.model.core import Bank, State
from uranium.model.encoder import Encoded, Encoder
from uranium.model.heads import IMAGINE_THRESHOLD, ActionTable, coarse_cells
from uranium.model.layers import Mlp, simnorm
from uranium.model.rollout import Imaginer

WIN, LOSS, DRAW = 0, 1, 2
PARTS = ("latent", "self", "priv", "event", "outcome", "terminal", "mask")


@dataclass
class WMConfig:
    hidden: int = 1024
    action: int = 512
    sample: int = 512
    distances: list = field(default_factory=lambda: [1, 8, 32])
    rollout: int = 5
    unknown_rate: float = 0.1
    detail_drop: float = 0.5
    ema_tau: float = 0.05
    recon_hidden: int = 1024
    events: int = 4
    outcomes: int = 3

    def check(self) -> "WMConfig":
        if self.distances[0] != 1 or sorted(set(self.distances)) != list(self.distances):
            raise ValueError(f"world model distances {self.distances}: must start at 1 and increase (035 §1)")
        if self.rollout < 1:
            raise ValueError("rollout K must be at least 1 (035 §5)")
        for name in ("unknown_rate", "detail_drop", "ema_tau"):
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
        return torch.sigmoid(self.mask.float()) > IMAGINE_THRESHOLD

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

    def forward(self, z):
        return self.out(F.relu(self.l2(F.relu(self.l1(z))))).split(self.widths, -1)


class EmaEncoder(nn.Module):
    def __init__(self, encoder: Encoder):
        super().__init__()
        self.enc = copy.deepcopy(encoder)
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


class WorldModel(nn.Module):
    def __init__(self, net_cfg: UraniumNetConfig, table: ActionTable, self_bins: list[int], priv_bins: list[int],
                 encoder: Encoder | None = None, cfg: WMConfig | None = None):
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
        self.heads_k = nn.ModuleList(WMHead(d_in, c.hidden, self.widths) for _ in c.distances)
        self.act = ActionEmbed(net_cfg, c.action)
        self.unknown_action = nn.Parameter(torch.randn(c.action) * 0.02)
        self.recon_head = Mlp(dx, c.recon_hidden, self.self_layout.width)
        self.table = table
        self.state_width = net_cfg.state_width()
        self.ema = EmaEncoder(encoder) if encoder is not None else None

    def action_full(self, enc: Encoded, act: ActionBatch, cell, drop_detail):
        return self.act.full(enc, act, cell, ~drop_detail.bool(), self.table)

    def action_coarse(self, kind, cell):
        return self.act.coarse(kind, cell)

    def action_summary(self, counts, cells):
        return self.act.summarize(counts, cells)

    def unknown(self, a, rows):
        return torch.where(rows.bool()[..., None], self.unknown_action.to(a.dtype).expand_as(a), a)

    def heads(self, gr, a, b, k: int) -> WMOut:
        head = self.heads_k[self.cfg.distances.index(k)]
        z = torch.cat([gr, a.to(gr.dtype), b.to(gr.dtype)], -1)
        x, s, p, ev, oc, te, m = head(z)
        return WMOut(simnorm(x, self.simnorm), s, p, ev, oc, te.squeeze(-1), m)

    def leaf_value(self, gr, b):
        a = self.unknown_action.to(gr.dtype).expand(*gr.shape[:-1], -1)
        return self.heads(gr, a, b, 1).value()

    def imagine_step(self, net, state: State, gr, kind, cell, b):
        out = self.heads(gr, self.action_coarse(kind, cell), b, 1)
        s, _, state = net.core_step(out.x.to(gr.dtype), state)
        return out, s, state

    def recon(self, x):
        return self.recon_head(x)

    def ema_targets(self, obs: ObsBatch, lanes: int):
        return self.ema(obs).view(lanes, -1, self.widths[0])


def masked_mean(v, m):
    m = m.to(v.dtype)
    return (v * m).sum() / m.sum().clamp_min(1.0)


def bce(logits, target):
    return F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")


def part_losses(wm: WorldModel, out: WMOut, x_t, tg: dict, ok: dict) -> dict:
    return {
        "latent": masked_mean((out.x.float() - x_t.float()).pow(2).mean(-1), ok["state"]),
        "self": masked_mean(wm.self_layout.ce(out.self_logits, tg["self_idx"], tg["self_frac"]).mean(-1), ok["state"]),
        "priv": masked_mean(wm.priv_layout.ce(out.priv_logits, tg["priv_idx"], tg["priv_frac"]).mean(-1), ok["state"]),
        "event": masked_mean(bce(out.event, tg["event"]).mean(-1), ok["interval"]),
        "outcome": masked_mean(F.cross_entropy(out.outcome.float().flatten(0, -2), tg["outcome"].long().flatten().clamp(0, wm.cfg.outcomes - 1),
                                               reduction="none").view(tg["outcome"].shape), ok["outcome"]),
        "terminal": masked_mean(bce(out.terminal, tg["terminal"]), ok["terminal"]),
        "mask": masked_mean(bce(out.mask, tg["amask"]).mean(-1), ok["state"]),
    }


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


def wm_loss(wm: WorldModel, net, gr, enc: Encoded, labels: ActionBatch, bank: Bank, x_target, b, tgt: WMTarget, acts: WMActions,
            generator=None) -> dict:
    c = wm.cfg
    lanes, steps, _ = gr.shape
    if x_target.shape[1] < steps + c.reach():
        raise ValueError(f"targets cover {x_target.shape[1]} steps, need {steps} + {c.reach()} (035 §7)")
    dev = gr.device
    rows = lanes * steps
    masks = target_masks(tgt, steps, c)
    iron = shifted(tgt.iron.bool(), 0, steps)
    draw = torch.rand(2, lanes, steps, generator=generator, device=dev)
    unknown = (draw[0] < c.unknown_rate) | iron
    drop = draw[1] < c.detail_drop

    def targets(k):
        return {"self_idx": shifted(tgt.self_idx, k, steps), "self_frac": shifted(tgt.self_frac, k, steps),
                "priv_idx": shifted(tgt.priv_idx, k, steps), "priv_frac": shifted(tgt.priv_frac, k, steps)}

    def flat(d):
        return {k: v.reshape(rows, *v.shape[2:]) for k, v in d.items()}

    gr_f = gr.reshape(rows, -1)
    b_f = b.reshape(rows, -1)
    cell0 = acts.cell[:, :steps].reshape(rows)
    a1 = wm.unknown(wm.action_full(enc, labels, cell0, drop.reshape(rows)), unknown.reshape(rows))
    terms, outs1 = {}, None
    for di, k in enumerate(c.distances):
        if k == 1:
            a = a1
        else:
            a = wm.unknown(wm.action_summary(acts.sum_kind[:, :, di - 1].reshape(rows, -1), acts.sum_cell[:, :, di - 1].reshape(rows, -1)),
                           unknown.reshape(rows))
        out = wm.heads(gr_f, a, b_f, k)
        if k == 1:
            outs1 = out
        tg = targets(k)
        tg.update(event=tgt.event[:, :steps, di], terminal=tgt.terminal[:, :steps, di], amask=tgt.amask[:, :steps, di], outcome=tgt.outcome[:, :steps])
        terms[f"d{k}"] = part_losses(wm, out, shifted(x_target, k, steps).reshape(rows, -1), flat(tg), flat(masks[f"d{k}"]))
    if c.rollout > 1:
        im = Imaginer(net.core, bank, gr, tgt.first[:, :steps], c.rollout - 1)
        x_prev = outs1.x.view(lanes, steps, -1)
        for j in range(2, c.rollout + 1):
            g_j = im.step(x_prev.to(gr.dtype))
            live = masks[f"r{j}"]["state"]
            kind = torch.where(live, shifted(acts.kind, j - 1, steps), 0)
            cell = torch.where(live, shifted(acts.cell, j - 1, steps), 0)
            a = wm.unknown(wm.action_coarse(kind, cell), unknown)
            out = wm.heads(g_j.reshape(rows, -1), a.reshape(rows, -1), b_f, 1)
            x_prev = out.x.view(lanes, steps, -1)
            tg = targets(j)
            tg.update(event=shifted(tgt.event[:, :, 0], j - 1, steps), terminal=shifted(tgt.terminal[:, :, 0], j - 1, steps),
                      amask=shifted(tgt.amask[:, :, 0], j - 1, steps), outcome=tgt.outcome[:, :steps])
            terms[f"r{j}"] = part_losses(wm, out, shifted(x_target, j, steps).reshape(rows, -1), flat(tg), flat(masks[f"r{j}"]))
    recon = masked_mean(wm.self_layout.ce(wm.recon(enc.x), tgt.self_idx[:, :steps].reshape(rows, -1), tgt.self_frac[:, :steps].reshape(rows, -1)).mean(-1),
                        masks["start"].reshape(rows))
    sums = [sum(p.values()) for p in terms.values()]
    return {"wm": torch.stack(sums).mean(), "recon": recon, "terms": terms, "unknown": unknown, "drop": drop}
