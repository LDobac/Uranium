from dataclasses import dataclass

import torch
import torch.nn as nn

from uranium.kernels import core as core_kernel
from uranium.model.batch import ActionBatch, ObsBatch, PrivBatch
from uranium.model.config import UraniumNetConfig
from uranium.model.core import Bank, Core, HostState, State
from uranium.model.critic import Critic
from uranium.model.encoder import Encoded, Encoder
from uranium.model.heads import ActionTable, ImagineHead, PolicyHeads
from uranium.model.layers import zero_linear


@dataclass
class ActOutput:
    chosen: dict
    logp: torch.Tensor
    head_logp: torch.Tensor
    state: State


@dataclass
class SeqOutput:
    heads: dict
    x: torch.Tensor
    s: torch.Tensor
    sp: torch.Tensor
    enc: Encoded
    state: State
    bank: Bank | None = None


class UraniumNet(nn.Module):
    def __init__(self, cfg: UraniumNetConfig, action_cols: dict):
        super().__init__()
        self.cfg = cfg.check()
        self.table = ActionTable(action_cols)
        self.encoder = Encoder(cfg)
        self.core = Core(cfg)
        self.core_skip = zero_linear(cfg.core.input, cfg.state_width())
        self.heads = PolicyHeads(cfg, self.table)
        self.imagine = ImagineHead(cfg, self.table)
        self.value = Critic(cfg)

    @property
    def entity(self):
        return self.encoder.entity

    def encode(self, obs: ObsBatch, lengths=None) -> Encoded:
        return self.encoder(obs, lengths)

    def zero_state(self, b: int, device=None) -> State:
        dev = device if device is not None else self.core.pos.device
        return self.core.zero_state(b, dev)

    def core_step(self, x, s: State, first=None):
        out, u, s2 = self.core.step(x, s, first)
        return out, u, s2

    def core_seq(self, x, s0: State, first=None):
        return self.core.seq(x, s0, first)

    def skip(self, s, u):
        return s + self.core_skip(u).to(s.dtype)

    @torch.no_grad()
    def act(self, obs: ObsBatch, state: State, temp: float = 1.0, generator=None, lengths=None) -> ActOutput:
        enc = self.encode(obs, lengths)
        fused = core_kernel.check(self.core, state.n.device) == "fused"
        s, u, state = core_kernel.step(self.core, enc.x, state) if fused else self.core_step(enc.x, state)
        out = self.heads(self.skip(s, u), enc, obs, None, temp, generator, dists=False)
        return ActOutput(out["chosen"], out["joint"], out["logp"], state)

    def forward_seq(self, obs: ObsBatch, labels: ActionBatch, s0: State, t: int, first=None, loc_rows=None) -> SeqOutput:
        enc = self.encode(obs)
        b = s0.rows
        x = enc.x.view(b, t, -1)
        s, u, state, bank = self.core.seq_bank(x, s0, first)
        s = s.reshape(b * t, -1)
        sp = self.skip(s, u.reshape(b * t, -1))
        out = self.heads(sp, enc, obs, labels, 1.0, None, loc_rows)
        return SeqOutput(out, enc.x, s, sp, enc, state, bank)

    def critic(self, sp, priv: PrivBatch):
        return self.value(sp, priv)

    def refresh_state(self, s: State) -> State:
        return self.core.refresh(s)

    def reset_rows(self, s: State, rows) -> State:
        return self.core.reset_rows(s, rows)

    @staticmethod
    def select_rows(s: State, rows) -> State:
        return s.index(rows)

    @staticmethod
    def scatter_rows(s: State, rows, sub: State) -> State:
        out = []
        for name in ("g", "h", "k", "v", "n"):
            full, part = getattr(s, name), getattr(sub, name)
            out.append(full.index_copy(0, rows, part.to(full.dtype)))
        return State(*out)

    def state_to_host(self, s: State) -> HostState:
        return self.core.to_host(s)

    def state_from_host(self, h: HostState, device=None) -> State:
        return self.core.from_host(h, device if device is not None else self.core.pos.device)


def param_counts(net: UraniumNet) -> dict:
    def n(m):
        return sum(p.numel() for p in m.parameters())

    core = net.core
    core_in = n(core.inp) + (n(core.inp_ln) if core.inp_norm else 0)
    mem = n(core) - core_in - n(core.gru)
    return {
        "encoder": n(net.encoder),
        "core_in": core_in,
        "gru": n(core.gru),
        "slow_memory": mem,
        "policy_heads": n(net.heads) + n(net.core_skip),
        "imagine_head": n(net.imagine),
        "critic": n(net.value),
        "total": n(net),
    }
