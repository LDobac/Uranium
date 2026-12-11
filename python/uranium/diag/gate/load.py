import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from uranium.shard import wmtargets as wt

MODEL = "model.safetensors"
STATE = "train_state.json"
BINS = "bins.json"


@dataclass
class Loaded:
    model: object
    bins: wt.Bins
    meta: dict
    sha256: str
    path: Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


WM_KEY = "wm_config"
BELIEF_KEY = "belief_config"


def model_settings(meta: dict, wm_cfg, belief_kw: dict | None, ckpt: Path):
    from dataclasses import asdict

    from uranium.model.world import WMConfig

    saved_wm, saved_bel = meta.get(WM_KEY), meta.get(BELIEF_KEY)
    if saved_wm is not None:
        stored = WMConfig(**saved_wm)
        if wm_cfg is not None and asdict(wm_cfg) != asdict(stored):
            raise RuntimeError(f"{ckpt}: {WM_KEY} in {STATE} differs from the one given")
        wm_cfg = stored
    if saved_bel is not None:
        if belief_kw is not None and dict(belief_kw) != dict(saved_bel):
            raise RuntimeError(f"{ckpt}: {BELIEF_KEY} in {STATE} differs from the one given")
        belief_kw = dict(saved_bel)
    return wm_cfg or WMConfig(), belief_kw


def load(ckpt: Path, device, wm_cfg=None, belief_kw: dict | None = None) -> Loaded:
    import torch

    from uranium import feat
    from uranium.model.config import UraniumNetConfig
    from uranium.model.heads import table_columns
    from uranium.model.stage1 import Stage1
    from uranium.train import load_model

    ckpt = Path(ckpt)
    meta = json.loads((ckpt / STATE).read_text(encoding="utf-8"))
    have = (meta.get("feature_schema"), meta.get("action_schema"))
    if have != (feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION):
        raise RuntimeError(f"{ckpt}: feature/action schema {have}, this code has {(feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION)} (032-R6)")
    bins = wt.Bins.from_dict(json.loads((ckpt / BINS).read_text(encoding="utf-8")))
    cfg = UraniumNetConfig.from_dict(meta["net_config"])
    wm_cfg, belief_kw = model_settings(meta, wm_cfg, belief_kw, ckpt)
    model = Stage1.build(cfg, table_columns(), bins.self_bins(), bins.priv_bins(), bins.belief_bins(), bins.belief_nrep(), wm_cfg, belief_kw)
    load_model(model, ckpt / MODEL)
    model = model.to(torch.device(device)).eval()
    return Loaded(model, bins, meta, file_sha256(ckpt / MODEL), ckpt)
