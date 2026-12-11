import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.model.batch import PrivBatch
from uranium.model.config import UraniumNetConfig


class Critic(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        c = cfg.critic
        dims = [cfg.state_width() + cfg.input.privileged] + [c.hidden] * c.layers
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(dims[-1], 1)

    def forward(self, sp, priv: PrivBatch):
        x = torch.cat([sp, priv.summary.to(sp.dtype)], 1)
        for lin in self.layers:
            x = F.relu(lin(x))
        return self.out(x).float().squeeze(1)
