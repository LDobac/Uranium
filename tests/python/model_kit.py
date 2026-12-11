import torch

from uranium import tables
from uranium.model.batch import ActionBatch, ObsBatch, PrivBatch
from uranium.model.config import UraniumNetConfig, apply_net
from uranium.model.heads import action_columns
from uranium.model.net import UraniumNet

CAPS = ("can_move", "can_attack", "is_worker", "can_be_loaded", "is_transport_loaded", "can_stim", "can_siege", "can_unsiege", "can_cloak",
        "can_decloak", "can_lay_mine", "can_cast_lockdown", "can_cast_nuke", "can_heal", "can_cast_restoration", "can_cast_flare",
        "can_cast_matrix", "can_cast_emp", "can_cast_irradiate", "can_cast_yamato", "can_lift", "can_land_noncc", "can_land_cc", "can_rally",
        "addon_capable_cc", "addon_capable_factory", "addon_capable_starport", "addon_capable_scifac", "can_cancel_construction",
        "can_cancel_train", "can_cancel_research", "can_cancel_upgrade", "can_cancel_addon", "attackable_enemy", "any_unit", "own_unit",
        "target_resource", "repairable", "lockdownable", "healable", "restorable", "flarable", "irradiatable", "matrixable",
        "yamato_target", "loadable_transport", "can_right_click_unit", "loaded_unit", "can_stop", "can_unload_pos")
LOCS = ("any", "walkable", "buildable_4x3", "buildable_3x2", "buildable_2x2", "cc_slot", "refinery_slot", "landable_4x3")

TINY = {
    "entity": {"d_model": 32, "layers": 2, "heads": 2, "ffn": 64, "dropout": 0.0},
    "spatial": {"stem_channels": 16, "stages": [16, 16, 32, 32], "bottleneck": 1, "scatter_channels": 8},
    "scalar": {"hidden": 32},
    "summary": {"queries": 2, "pool": 32, "neutral_queries": 1, "neutral": 16, "map": 32, "x": 64},
    "core": {"hidden": 64, "input": 32},
    "memory": {"d_model": 32, "layers": 2, "heads": 2, "ffn": 64, "tokens": 8, "write_every": 2, "read_heads": 2},
    "heads": {"ar": 32, "key": 16, "loc_ar_channels": 4, "bypass": 16, "bypass_heads": 2, "imagine_hidden": [32], "imagine_grid": 2},
    "critic": {"hidden": 32, "layers": 2},
}
TINY_MAP = 32


def cols() -> dict:
    return action_columns(tables.rows("actions"), CAPS, LOCS)


def tiny_cfg(side: int = TINY_MAP, **over) -> UraniumNetConfig:
    cfg = UraniumNetConfig()
    cfg.input.map_size = side
    sizes = {k: dict(v) for k, v in TINY.items()}
    for k, v in over.items():
        sizes.setdefault(k, {}).update(v)
    return apply_net(cfg, sizes)


def tiny_net(seed: int = 0, side: int = TINY_MAP, **over) -> UraniumNet:
    torch.manual_seed(seed)
    return UraniumNet(tiny_cfg(side, **over), cols()).eval()


def obs(cfg: UraniumNetConfig, b: int, n: int, seed: int = 0, empty_enemy: bool = False, empty: bool = False) -> ObsBatch:
    g = torch.Generator().manual_seed(seed)
    inp = cfg.input
    side = inp.map_size

    def ri(hi, *shape):
        return torch.randint(0, hi, shape, generator=g)

    owner = ri(3, b, n)
    owner[:, 0] = 0
    if empty_enemy:
        owner = torch.where(owner == 1, torch.full_like(owner, 2), owner)
    cat = torch.stack([ri(inp.unit_types, b, n), owner, ri(inp.orders, b, n), ri(inp.actions, b, n)], 2)
    pos = torch.rand(b, n, 2, generator=g) * side * 32
    cell = (pos[..., 1] // 32).long() * side + (pos[..., 0] // 32).long()
    mask = torch.rand(b, n, generator=g) < 0.85
    mask[:, 0] = True
    if empty:
        mask[:] = False
    type_mask = torch.rand(b, inp.actions, generator=g) < 0.5
    type_mask[:, 0] = True
    return ObsBatch(
        entity_cat=cat, entity_cont=torch.randn(b, n, inp.entity_cont, generator=g), entity_mask=mask, entity_cell=cell, entity_pos=pos,
        spatial=torch.rand(b, inp.spatial_channels, side, side, generator=g), scalar=torch.rand(b, inp.scalar, generator=g),
        scalar_cat=torch.stack([ri(inp.races, b), ri(inp.map_families, b), ri(inp.start_locs, b)], 1), type_mask=type_mask,
        unit_cap=torch.rand(b, n, inp.caps, generator=g) < 0.5, loc_class_mask=torch.rand(b, inp.loc_classes, side, side, generator=g) < 0.3,
        is_building=torch.rand(b, n, generator=g) < 0.3, last_action_unknown=torch.rand(b, generator=g) < 0.3,
    )


def labels_from(chosen: dict) -> ActionBatch:
    return ActionBatch(chosen["action"], chosen["queued"], chosen["selected"], chosen["target_unit"], chosen["target_loc"])


def priv(cfg: UraniumNetConfig, b: int, seed: int = 0) -> PrivBatch:
    return PrivBatch(torch.randn(b, cfg.input.privileged, generator=torch.Generator().manual_seed(seed)))
