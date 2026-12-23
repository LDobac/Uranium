import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.kernels import MASKED
from uranium.kernels import select as select_kernel
from uranium.model.batch import ActionBatch, ObsBatch
from uranium.model.config import UraniumNetConfig
from uranium.model.encoder import OWNER_SELF, Encoded
from uranium.model.layers import GruCell, Mlp, ResMlp, entropy, gumbel_argmax, masked_log_softmax, pick, tempered, zero_linear

HEAD_NAMES = ("action", "queued", "selected", "target_unit", "target_loc")
TARGET_NONE, TARGET_UNIT, TARGET_LOC = 0, 1, 2
TARGET_KINDS = {"none": TARGET_NONE, "unit": TARGET_UNIT, "loc": TARGET_LOC}
TABLE_COLUMNS = ("uses_select", "max_select", "select_cap", "uses_queued", "target_kind", "target_cap", "loc_class", "self_target")
CAP_NAMES = ("can_move", "can_attack", "is_worker", "can_be_loaded", "is_transport_loaded", "can_stim", "can_siege", "can_unsiege", "can_cloak",
             "can_decloak", "can_lay_mine", "can_cast_lockdown", "can_cast_nuke", "can_heal", "can_cast_restoration", "can_cast_flare",
             "can_cast_matrix", "can_cast_emp", "can_cast_irradiate", "can_cast_yamato", "can_lift", "can_land_noncc", "can_land_cc", "can_rally",
             "addon_capable_cc", "addon_capable_factory", "addon_capable_starport", "addon_capable_scifac", "can_cancel_construction",
             "can_cancel_train", "can_cancel_research", "can_cancel_upgrade", "can_cancel_addon", "attackable_enemy", "any_unit", "own_unit",
             "target_resource", "repairable", "lockdownable", "healable", "restorable", "flarable", "irradiatable", "matrixable",
             "yamato_target", "loadable_transport", "can_right_click_unit", "loaded_unit", "can_stop", "can_unload_pos")
LOC_CLASS_NAMES = ("any", "walkable", "buildable_4x3", "buildable_3x2", "buildable_2x2", "cc_slot", "refinery_slot", "landable_4x3")


def action_columns(rows: list[dict], caps, locs) -> dict:
    cap = {c: i for i, c in enumerate(caps)}
    loc = {c: i for i, c in enumerate(locs)}
    rows = sorted(rows, key=lambda r: r["id"])
    if [r["id"] for r in rows] != list(range(len(rows))):
        raise ValueError("action table ids are not 0..A-1 (034-R1)")
    return {
        "uses_select": [int(r["uses_select"]) for r in rows],
        "max_select": [int(r["max_select"]) for r in rows],
        "select_cap": [cap[r["select_cap"]] if r["select_cap"] else 0 for r in rows],
        "uses_queued": [int(r["uses_queued"]) for r in rows],
        "target_kind": [TARGET_KINDS[r["target"]] for r in rows],
        "target_cap": [cap[r["target_cap"]] if r["target_cap"] else 0 for r in rows],
        "loc_class": [loc[r["loc_class"]] if r["loc_class"] else 0 for r in rows],
        "self_target": [int(r.get("self_target", False)) for r in rows],
    }


def table_columns() -> dict:
    from uranium import tables

    return action_columns(tables.rows("actions"), CAP_NAMES, LOC_CLASS_NAMES)


class ActionTable(nn.Module):
    def __init__(self, cols: dict):
        super().__init__()
        for k in TABLE_COLUMNS:
            self.register_buffer(k, torch.tensor(cols[k], dtype=torch.long), persistent=False)

    def info(self, action) -> dict:
        g = {k: getattr(self, k)[action] for k in TABLE_COLUMNS}
        return {
            "uses_select": g["uses_select"] == 1,
            "max_select": g["max_select"],
            "select_cap": g["select_cap"],
            "uses_queued": g["uses_queued"] == 1,
            "target_unit": g["target_kind"] == TARGET_UNIT,
            "target_loc": g["target_kind"] == TARGET_LOC,
            "target_cap": g["target_cap"],
            "loc_class": g["loc_class"],
            "self_target": g["self_target"] == 1,
        }


def gather_cap(unit_cap, cap):
    b, n, _ = unit_cap.shape
    return unit_cap.gather(2, cap.view(b, 1, 1).expand(b, n, 1)).view(b, n)


def gather_loc(loc_class_mask, cls):
    b, l, h, w = loc_class_mask.shape
    return loc_class_mask.view(b, l, h * w).gather(1, cls.view(b, 1, 1).expand(b, 1, h * w)).view(b, h * w)


class LocationHead(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        h = cfg.heads
        c1, c2, c3, c4 = cfg.spatial.stages
        side = cfg.input.map_size // 16

        def up(i, o):
            return nn.ConvTranspose2d(i, o, 4, stride=2, padding=1)

        self.ar = nn.Linear(h.ar, h.loc_ar_channels * side * side)
        self.ups = nn.ModuleList([up(h.loc_ar_channels + c4, c3), up(2 * c3, c2), up(2 * c2, c1), up(2 * c1, 32)])
        self.out = nn.Conv2d(32, 1, 1)
        self.channels = h.loc_ar_channels

    def forward(self, ar, s8, skips):
        b, _, s, _ = s8.shape
        x = torch.cat([F.relu(self.ar(ar)).view(b, self.channels, s, s), s8.to(ar.dtype)], 1)
        sk = [skips[2], skips[1], skips[0]]
        for i, up in enumerate(self.ups):
            x = F.relu(up(x))
            if i < 3:
                x = torch.cat([x, sk[i].to(x.dtype)], 1)
        return self.out(x).flatten(1)


class Bypass(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        h = cfg.heads
        n_s = cfg.s_raw_width()
        self.query = nn.Linear(cfg.state_width() + cfg.scalar.hidden + n_s, h.bypass)
        self.k = nn.Linear(cfg.entity.d_model, h.bypass)
        self.v = nn.Linear(cfg.entity.d_model, h.bypass)
        self.out = zero_linear(h.bypass + n_s, h.ar)
        self.heads = h.bypass_heads

    def attend(self, q, e, mask):
        b, n, _ = e.shape
        h = self.heads
        dh = q.shape[-1] // h
        k = self.k(e).view(b, n, h, dh).transpose(1, 2)
        v = self.v(e).view(b, n, h, dh).transpose(1, 2)
        scores = (q.to(k.dtype).view(b, h, 1, dh) @ k.transpose(2, 3)).float() / math.sqrt(dh)
        w = torch.softmax(scores.masked_fill(~mask[:, None, None], MASKED), 3)
        w = w * mask.any(1).to(w.dtype)[:, None, None, None]
        return (w.to(v.dtype) @ v).reshape(b, h * dh)

    def forward(self, sp, enc: Encoded, mask):
        s_raw = enc.s_raw.to(sp.dtype)
        q = self.query(torch.cat([sp, enc.c.to(sp.dtype), s_raw], 1))
        att = self.attend(q, enc.e, mask)
        return self.out(torch.cat([att, s_raw.to(att.dtype)], 1))


class PolicyHeads(nn.Module):
    def __init__(self, cfg: UraniumNetConfig, table: ActionTable):
        super().__init__()
        h, inp = cfg.heads, cfg.input
        d_s, d_e = cfg.state_width(), cfg.entity.d_model
        self.type_in = nn.Linear(d_s, h.ar)
        self.type_res = nn.ModuleList(ResMlp(h.ar) for _ in range(2))
        self.type_gate = nn.Linear(cfg.scalar.hidden, h.ar)
        self.type_out = nn.Linear(h.ar, inp.actions)
        self.ar_s = nn.Linear(d_s, h.ar)
        self.ar_action = nn.Embedding(inp.actions, h.ar)
        self.queued = Mlp(h.ar, 64, 2)
        self.ar_queued = nn.Embedding(2, h.ar)
        self.sel_key = nn.Linear(d_e, h.key)
        self.sel_end = nn.Parameter(torch.randn(h.key) * 0.02)
        self.sel_query = nn.Linear(h.ar, h.key)
        self.sel_gru = GruCell(h.key, h.key)
        self.ar_selected = nn.Linear(h.key, h.ar)
        self.tgt_key = nn.Linear(d_e, h.key)
        self.tgt_query = nn.Linear(h.ar, h.key)
        self.location = LocationHead(cfg)
        self.bypass = Bypass(cfg)
        self.table = table
        self.max_select = h.max_select

    def action_logp(self, sp, c, type_mask, u):
        x = F.relu(self.type_in(sp))
        for r in self.type_res:
            x = r(x)
        x = F.relu(x) * torch.sigmoid(self.type_gate(c.to(x.dtype)))
        x = x + u.to(x.dtype)
        return masked_log_softmax(self.type_out(x), type_mask)

    def forward(self, sp, enc: Encoded, obs: ObsBatch, labels: ActionBatch | None = None, temp: float = 1.0, generator=None, loc_rows=None, dists: bool = True) -> dict:
        temp = 1.0 if labels is not None else temp

        def choose(logp, label):
            if labels is not None:
                return label.long().clamp(0, logp.shape[-1] - 1)
            return gumbel_argmax(logp, temp, generator)

        u = self.bypass(sp, enc, obs.entity_mask)
        lp_action = tempered(self.action_logp(sp, enc.c, obs.type_mask, u), temp)
        action = choose(lp_action, None if labels is None else labels.action)
        info = self.table.info(action)
        ar = self.ar_s(sp) + self.ar_action(action) + u.to(sp.dtype)

        lp_queued = tempered(F.log_softmax(self.queued(ar).float(), -1), temp)
        queued = choose(lp_queued, None if labels is None else labels.queued) * info["uses_queued"].long()
        ar = ar + self.ar_queued(queued)

        sel, ar = self.selected(ar, enc.e, obs, info, None if labels is None else labels.selected.long(), temp, generator, dists)

        logits = (self.tgt_key(enc.e) @ self.tgt_query(ar)[:, :, None]).squeeze(2)
        cap_ok = gather_cap(obs.unit_cap, info["target_cap"]) & obs.entity_mask
        free = cap_ok & ~(sel["units"] & ~info["self_target"][:, None])
        none_free = ~free.any(1, keepdim=True)
        lp_tu = tempered(masked_log_softmax(logits, free | (cap_ok & none_free)), temp)
        target_unit = choose(lp_tu, None if labels is None else labels.target_unit)

        loc_ok = gather_loc(obs.loc_class_mask, info["loc_class"])
        if loc_rows is None:
            lp_loc = tempered(masked_log_softmax(self.location(ar, enc.s8, enc.skips), loc_ok), temp)
        else:
            sub = self.location(ar[loc_rows], enc.s8[loc_rows], [s[loc_rows] for s in enc.skips])
            lp_loc = torch.zeros(loc_ok.shape, dtype=torch.float32, device=ar.device).index_copy(0, loc_rows, masked_log_softmax(sub, loc_ok[loc_rows]))
        target_loc = choose(lp_loc, None if labels is None else labels.target_loc)

        used = torch.stack([torch.ones_like(info["uses_queued"]), info["uses_queued"], info["uses_select"], info["target_unit"], info["target_loc"]], 1).float()
        logp = torch.stack([pick(lp_action, action), pick(lp_queued, queued), sel["logp"], pick(lp_tu, target_unit), pick(lp_loc, target_loc)], 1) * used
        ent = torch.stack([entropy(lp_action), entropy(lp_queued), sel["entropy"], entropy(lp_tu), entropy(lp_loc)], 1) * used
        chosen = {"action": action, "queued": queued, "selected": sel["chosen"], "target_unit": target_unit, "target_loc": target_loc}
        dists = {"action": lp_action, "queued": lp_queued, "selected": sel["dists"], "selected_active": sel["active"], "target_unit": lp_tu, "target_loc": lp_loc}
        return {"chosen": chosen, "logp": logp, "joint": logp.sum(1), "entropy": ent, "used": used, "dists": dists}

    def selected(self, ar, e, obs: ObsBatch, info: dict, labels, temp: float, generator, dists: bool = True):
        b, n, _ = e.shape
        dev = e.device
        keys = self.sel_key(e)
        kd = keys.shape[2]
        if not dists and labels is None and not torch.is_grad_enabled() and b and 0 < n <= select_kernel.MAX_UNITS and select_kernel.check(self, dev) == "fused":
            return self.selected_fused(ar, keys, obs, info, temp, generator)
        keys_all = torch.cat([keys, self.sel_end.to(keys.dtype).view(1, 1, kd).expand(b, 1, kd)], 1)
        is_self = obs.entity_cat[..., 1] == OWNER_SELF
        base = gather_cap(obs.unit_cap, info["select_cap"]) & is_self & obs.entity_mask
        not_building = ~obs.is_building
        first_building = torch.zeros(b, 1, dtype=torch.bool, device=dev)
        chosen_units = torch.zeros(b, n, dtype=torch.bool, device=dev)
        ended = ~info["uses_select"]
        q = self.sel_query(ar)
        sum_keys = torch.zeros(b, kd, dtype=q.dtype, device=dev)
        count = torch.zeros(b, device=dev)
        logp = torch.zeros(b, device=dev)
        ent = torch.zeros(b, device=dev)
        true_col = torch.ones(b, 1, dtype=torch.bool, device=dev)
        idx = torch.arange(n, device=dev)[None]
        choices, dists, actives = [], [], []
        for k in range(self.max_select):
            active = ~ended & (info["max_select"] > k)
            units_ok = base & ~chosen_units
            if k > 0:
                units_ok = units_ok & not_building & ~first_building
            end_ok = ~units_ok.any(1, keepdim=True) if k == 0 else true_col
            allowed = torch.cat([units_ok, end_ok], 1)
            lp = tempered(masked_log_softmax((keys_all @ q[:, :, None].to(keys_all.dtype)).squeeze(2), allowed), temp)
            choice = labels[:, k].clamp(0, n) if labels is not None else gumbel_argmax(lp, temp, generator)
            af = active.float()
            logp = logp + pick(lp, choice) * af
            ent = ent + entropy(lp) * af
            is_end = choice == n
            take = active & ~is_end
            key = keys_all.gather(1, choice[:, None, None].expand(b, 1, kd)).squeeze(1)
            picked = (idx == choice[:, None]) & take[:, None]
            if k == 0:
                first_building = (picked & obs.is_building).any(1, keepdim=True)
            chosen_units = chosen_units | picked
            sum_keys = sum_keys + key.to(sum_keys.dtype) * take[:, None].to(sum_keys.dtype)
            count = count + take.float()
            q = self.sel_gru(key.to(q.dtype), q)
            ended = ended | (active & is_end) | (info["max_select"] <= k + 1)
            choices.append(torch.where(active, choice, torch.full_like(choice, n)))
            dists.append(lp)
            actives.append(active)
        mean_key = sum_keys / count.clamp_min(1.0)[:, None].to(sum_keys.dtype)
        ar = ar + self.ar_selected(mean_key) * info["uses_select"].to(ar.dtype)[:, None]
        sel = {"units": chosen_units, "chosen": torch.stack(choices, 1), "logp": logp, "entropy": ent, "dists": torch.stack(dists, 1), "active": torch.stack(actives, 1)}
        return sel, ar

    def selected_fused(self, ar, keys, obs: ObsBatch, info: dict, temp: float, generator):
        b, n, _ = keys.shape
        base = gather_cap(obs.unit_cap, info["select_cap"]) & (obs.entity_cat[..., 1] == OWNER_SELF) & obs.entity_mask
        noise = select_kernel.draw(b, n, self.max_select, keys.device, generator) if temp > 0 else None
        chosen, units, sums, count, logp, ent = select_kernel.select(self, keys, self.sel_query(ar), base, obs.is_building, info, temp, noise)
        mean_key = (sums / count.clamp_min(1.0)[:, None]).to(ar.dtype)
        ar = ar + self.ar_selected(mean_key) * info["uses_select"].to(ar.dtype)[:, None]
        return {"units": units, "chosen": chosen, "logp": logp, "entropy": ent, "dists": None, "active": None}, ar


IMAGINE_THRESHOLD = 0.5


def coarse_cells(cfg: UraniumNetConfig) -> int:
    return cfg.heads.imagine_grid * cfg.heads.imagine_grid


def coarse_of_tile(tile, side: int, grid: int):
    tile = tile.long()
    y, x = tile // side, tile % side
    return (y * grid // side) * grid + x * grid // side


def coarse_label(actions: ActionBatch, table: ActionTable, entity_cell, side: int, grid: int, entity_mask=None):
    info = table.info(actions.action.long())
    none = torch.full_like(actions.action.long(), grid * grid)
    n = entity_cell.shape[1]
    tu = actions.target_unit.long()
    idx = tu.clamp(0, n - 1)[:, None]
    unit_tile = entity_cell.long().gather(1, idx).squeeze(1)
    has_unit = (tu >= 0) & (tu < n)
    if entity_mask is not None:
        has_unit = has_unit & entity_mask.gather(1, idx).squeeze(1)
    out = torch.where(info["target_unit"] & has_unit, coarse_of_tile(unit_tile, side, grid), none)
    loc = actions.target_loc.long()
    out = torch.where(info["target_loc"], none, out)
    return torch.where(info["target_loc"] & (loc >= 0), coarse_of_tile(loc.clamp(min=0), side, grid), out)


def threshold_mask(prob, threshold: float = IMAGINE_THRESHOLD):
    return prob > threshold


class ImagineHead(nn.Module):
    def __init__(self, cfg: UraniumNetConfig, table: ActionTable, hidden: list | None = None):
        super().__init__()
        hidden = list(cfg.heads.imagine_hidden if hidden is None else hidden)
        dims = [cfg.state_width(), *hidden]
        self.trunk = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        d = dims[-1]
        self.cells = coarse_cells(cfg)
        self.type_out = nn.Linear(d, cfg.input.actions)
        self.type_emb = nn.Embedding(cfg.input.actions, d)
        self.loc_out = nn.Linear(d, self.cells + 1)
        self.table = table

    def loc_allowed(self, action, cell_ok=None):
        info = self.table.info(action)
        targeted = info["target_unit"] | info["target_loc"]
        b = action.shape[0]
        cells = torch.ones(b, self.cells, dtype=torch.bool, device=action.device) if cell_ok is None else cell_ok
        cells = cells | ~cells.any(1, keepdim=True)
        cells = cells & targeted[:, None]
        return torch.cat([cells, ~targeted[:, None]], 1)

    def forward(self, s, type_mask, labels: dict | None = None, temp: float = 1.0, generator=None, cell_ok=None) -> dict:
        x = s
        for lin in self.trunk:
            x = F.relu(lin(x))
        lp_type = tempered(masked_log_softmax(self.type_out(x), type_mask), temp if labels is None else 1.0)
        if labels is not None:
            action = labels["action"].long()
        else:
            action = gumbel_argmax(lp_type, temp, generator)
        lp_loc = masked_log_softmax(self.loc_out(x + self.type_emb(action).to(x.dtype)), self.loc_allowed(action, cell_ok))
        lp_loc = tempered(lp_loc, temp if labels is None else 1.0)
        loc = labels["loc"].long() if labels is not None else gumbel_argmax(lp_loc, temp, generator)
        logp = torch.stack([pick(lp_type, action), pick(lp_loc, loc)], 1)
        return {"action": action, "loc": loc, "logp": logp, "entropy": torch.stack([entropy(lp_type), entropy(lp_loc)], 1), "dists": {"action": lp_type, "loc": lp_loc}}
