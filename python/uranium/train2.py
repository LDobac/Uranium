"""Stage 2 BC fine-tuning from a stage 1 checkpoint: BC heads, imagine head, critic, world model + belief (041-R1·R4·R7·R33·R36·R40)."""

import argparse
import hashlib
import json
import sys
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from uranium import maps, train
from uranium.model.stage2 import CRITIC_WEIGHT, HEAD_WEIGHTS, IMAGINE_WEIGHTS, Stage2Weights, bind, make_stage2_window
from uranium.shard import trainfeed as tf

PHASE_ALL, PHASE_TARGET = "all", "target"
STAGE = 2


@dataclass
class Stage2Cfg:
    world: float | None = None
    critic: float = CRITIC_WEIGHT
    heads: dict = field(default_factory=lambda: dict(HEAD_WEIGHTS))
    imagine: dict = field(default_factory=lambda: dict(IMAGINE_WEIGHTS))
    target_lr_scale: float = 0.1
    target_epochs: int = 1

    def check(self) -> "Stage2Cfg":
        if self.world is None:
            raise ValueError("[stage2] world (BC vs world model + belief weight, 041-R36 R1) is TBD(M9, 041-R37): set it in the config")
        if set(self.heads) != set(HEAD_WEIGHTS):
            raise ValueError(f"[stage2] heads must name {sorted(HEAD_WEIGHTS)} (041-R1)")
        if set(self.imagine) != set(IMAGINE_WEIGHTS):
            raise ValueError(f"[stage2] imagine must name {sorted(IMAGINE_WEIGHTS)} (041-R1)")
        if self.target_epochs < 1 or self.target_lr_scale <= 0:
            raise ValueError("[stage2] target_epochs >= 1 and target_lr_scale > 0 (041-R4)")
        return self


@dataclass
class DataCfg2:
    root: str = "datasets/replays/shards/s048_v1"
    parts: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    subset: str = ""

    def check(self) -> "DataCfg2":
        if not self.sources:
            raise ValueError("[data] sources: list the BC sources of this stage (041-R13, world model loss on BC sources only 041-R36)")
        dup = sorted({s for s in self.sources if self.sources.count(s) > 1})
        if dup:
            raise ValueError(f"[data] sources named twice: {dup} (041-R13)")
        bad = sorted(set(self.sources) - set(tf.SOURCE_TABLE))
        if bad:
            raise ValueError(f"[data] sources {bad} not in the source table config/sources.toml (041-R32)")
        return self


def load_config(path: Path) -> tuple[train.TrainCfg, DataCfg2, dict, Stage2Cfg]:
    from uranium.model.config import net_sizes_from_table

    with open(path, "rb") as f:
        t = tomllib.load(f)
    unknown = set(t) - {"train", "data", "net", "stage2"}
    if unknown:
        raise ValueError(f"{path}: unknown tables {sorted(unknown)} (known: train, data, net, stage2)")

    def make(cls, d):
        names = {f.name for f in fields(cls)}
        bad = set(d) - names
        if bad:
            raise ValueError(f"{path}: unknown keys {sorted(bad)} in [{cls.__name__}]")
        return cls(**d)

    return (make(train.TrainCfg, t.get("train", {})), make(DataCfg2, t.get("data", {})).check(), net_sizes_from_table(t.get("net")),
            make(Stage2Cfg, t.get("stage2", {})).check())


def select_sources(items: list, sources: list) -> list:
    want = set(sources)
    return [it for it in items if str(it.meta.get("src", "")) in want]


def stage2_items(data: DataCfg2, root: Path) -> tuple[list, frozenset[str] | None]:
    from uranium.shard import split

    dc = train.DataCfg(data.root, data.parts, data.subset)
    units = train.read_subset(dc, root)
    items = select_sources(train.train_items(train.data_folders(dc, root), root, units), data.sources)
    if units is not None:
        out = units - {split.unit_of(it.meta) for it in items}
        if out:
            raise ValueError(f"{len(out)} subset units are not games of sources {data.sources} (K203 fixed train subset, 041-R13)")
    return items, units


def stage1_mix(d: Path, meta: dict, cfg: train.TrainCfg) -> None:
    mix = float(meta.get("train", {}).get("belief_mix", 0.0))
    if mix != cfg.belief_mix:
        raise RuntimeError(f"{d}: stage 1 belief_mix {mix}, this config {cfg.belief_mix}: set [train] belief_mix = {mix} "
                           f"(sample mix rate R5 carries over from stage 1, 041-R36)")


def target_items(items: list) -> list:
    return [it for it in items if str(it.meta.get("map_family", "")) in maps.TARGET_FAMILIES]


def stage2_fingerprint(base: str, s2: Stage2Cfg, sources: list) -> str:
    blob = json.dumps({"base": base, "stage2": asdict(s2), "sources": sorted(sources)}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def target_run_of(target_from: Path) -> str:
    from uranium.storage.run import HALF_DIR

    parent = Path(target_from).absolute().parent
    return parent.parent.name if parent.name == HALF_DIR else parent.name


def check_target_run(target_from: Path, run: str) -> None:
    if target_run_of(target_from) == run:
        raise ValueError(f"--target-from {target_from} is in run {run}: give the target map phase its own --run (041-R4)")


def stage1_meta(d: Path, tr: train.Trainer) -> dict:
    meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
    if meta.get("stage", 1) != 1:
        raise RuntimeError(f"{d}: stage {meta.get('stage')} checkpoint, --init takes a stage 1 checkpoint (041-R33)")
    if meta.get("bins_sha256") != train.bins_digest(tr.bins):
        raise RuntimeError(f"{d}: bin table differs from the stage 1 checkpoint (035 §2.1): give its bins.json to --bins")
    cur = json.loads(json.dumps(train.model_meta(tr.model, tr.belief_kw), sort_keys=True))
    for k in ("wm_config", "belief_config"):
        if meta.get(k) != cur[k]:
            raise RuntimeError(f"{d}: {k} differs from this model (041-R33)")
    return meta


class Stage2Trainer(train.Trainer):
    def __init__(self, cfg: train.TrainCfg, items: list, device, s2: Stage2Cfg, sources: list, **kw):
        s2.check()
        opt = dict(kw.pop("feed_opt", None) or {})
        opt["privileged"] = True
        super().__init__(cfg, items, device, feed_opt=opt, **kw)
        self.s2 = s2
        self.sources = list(sources)
        self.all_items = list(items)
        self.phase = PHASE_ALL
        self.init_from: dict | None = None
        self.target_from: dict | None = None
        self.last_sw = None
        self.weights.world = float(s2.world)
        self.s2w = Stage2Weights(dict(s2.heads), dict(s2.imagine), float(s2.critic))
        self.fp = stage2_fingerprint(self.fp, s2, self.sources)

    def _finish_window(self, win, main: train.Data, raw: dict):
        rows = main.rows
        valid = ((rows["flags"] & tf.ROW_VALID) != 0) & ((rows["flags"] & tf.ROW_TRAIN) != 0)
        tf.tally_obs_outside(self.counters.setdefault("labels", {}), rows, valid, self.feed.sources)
        sw = make_stage2_window(main.bc_actions(0, main.steps), rows, valid, raw["result"][:, :main.steps], main.priv, self.s2w, self.device)
        win.extra = bind(sw)
        self.last_sw = sw
        return win

    def extra_log(self, vals: dict) -> dict:
        out = {k: vals.get(k) for k in ("bc", "imagine", "critic")}
        out["phase"] = self.phase
        return out

    def extra_meta(self) -> dict:
        return {"stage": STAGE, "phase": self.phase, "stage2": asdict(self.s2), "sources": self.sources, "init_from": self.init_from,
                "lr_scale": self.lr_scale, "phase_start": self.phase_start, "target_from": self.target_from}

    def extra_load(self, meta: dict) -> None:
        if meta.get("stage") != STAGE:
            raise RuntimeError(f"stage {meta.get('stage')} checkpoint: resume takes stage 2 checkpoints, a stage 1 one goes to --init (041-R33)")
        self.init_from = meta.get("init_from")
        if meta["phase"] == PHASE_TARGET and self.phase != PHASE_TARGET:
            self._enter_target()
        self.lr_scale = float(meta["lr_scale"])
        self.phase_start = int(meta["phase_start"])
        self.target_from = meta["target_from"]

    def init_weights(self, d: Path) -> None:
        d = Path(d)
        meta = stage1_meta(d, self)
        stage1_mix(d, meta, self.cfg)
        train.load_model(self.model, d / train.MODEL)
        self.init_from = {"dir": d.name, "step": int(meta["step"]), "fingerprint": meta["fingerprint"]}

    def _enter_target(self) -> None:
        items = target_items(self.all_items)
        if not items:
            raise RuntimeError("no target map games (fighting_spirit, circuit_breaker) in the data (041-R4)")
        self.phase = PHASE_TARGET
        self.items = items
        sf = int(self.feed_opt.get("step_frames", train.STEP_FRAMES))
        self.per_epoch = train.epoch_updates([it.steps(sf) for it in items], self.cfg.lanes, self.cfg.steps)
        self.decay = train.decay_len(self.cfg, self.per_epoch)
        self.lr_scale = float(self.s2.target_lr_scale)
        self.epochs_cap = int(self.s2.target_epochs)

    def to_target(self, src: Path | None = None) -> None:
        if self.phase == PHASE_TARGET:
            raise RuntimeError("the checkpoint is already in the target map phase: --target-from takes the all-map phase end (041-R4)")
        self.start()
        self.known_invalid.update(self.feed.known_invalid())
        self._enter_target()
        self.phase_start = self.step
        self.target_from = None if src is None else {"dir": Path(src).name, "step": self.step, "fingerprint": self.fp}
        self.epoch = 0
        self.held = None
        self.pos_before = None
        self._open(None)

    def check_target_schedule(self, total: int) -> None:
        s = self.phase_start
        if self.cfg.decay_start >= 0 and self.cfg.decay_start <= s:
            raise ValueError(f"[train] decay_start {self.cfg.decay_start} is an absolute update at or before the target map phase start {s}: "
                             f"lr would start decayed; set it past {s} or -1 (041-R4)")
        if 0 < total <= s:
            raise ValueError(f"total {total} is an absolute update at or before the target map phase start {s}: set it past {s} or 0 (041-R4)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium train2", description=__doc__)
    p.add_argument("--run", required=True, help="run id (checkpoints/<run> on the shared drive, 061)")
    p.add_argument("--config", type=Path, required=True, help="TOML: [train], [data] (sources), [net], [stage2]")
    p.add_argument("--init", type=Path, default=None, help="stage 1 checkpoint folder: start weights of a new run (041-R33)")
    p.add_argument("--target-from", type=Path, default=None,
                   help="all-map phase checkpoint folder (kept as is): this run goes on from it on the target maps, lr x target_lr_scale (041-R4)")
    p.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--total", type=int, default=None, help="updates to train (default [train] total; 0 = until the epochs end)")
    p.add_argument("--bins", type=Path, default=None, help="bin table: the stage 1 checkpoint bins.json or a TOML (035 §2.1)")
    p.add_argument("--provisional", action="store_true", help="smoke runs and tests only: use the provisional rule bin table (K463)")
    p.add_argument("--take-over", action="store_true", help="take the run lock from another PC (061-R5)")
    p.add_argument("--data-root", type=Path, default=None, help="shared root holding the shards and split lists (default URANIUM_SHARED_DIR)")
    p.add_argument("--log", type=Path, default=None, help="append one JSON line per update and one label count line per checkpoint")
    a = p.parse_args(argv)
    if (a.init is None) == (a.target_from is None):
        p.error("give exactly one of --init (all-map phase start) or --target-from (target map phase start)")
    if a.backend == "cuda":
        train.alloc_default()
        train.train_defaults()
    import torch

    from uranium.device import configure
    from uranium.shard import wmtargets as wt
    from uranium.storage import stop
    from uranium.storage.config import StorageConfig, elog
    from uranium.storage.lock import NO_TAKE_OVER, TakeOver
    from uranium.storage.session import TrainSession

    cfg, data, net_sizes, s2 = load_config(a.config)
    total = cfg.total if a.total is None else a.total
    sc = StorageConfig.from_env()
    bins = None
    if a.bins is not None and a.bins.suffix == ".json":
        bins = wt.Bins.from_dict(json.loads(a.bins.read_text(encoding="utf-8")))
    elif a.bins is not None or not a.provisional:
        try:
            bins = wt.table_bins(a.bins)
        except FileNotFoundError as e:
            elog(f"[train2] no bin table {e.filename}: give --bins (035 §2.1), or --provisional for smoke runs only (K463)")
            return 2
    configure(a.backend)
    if a.target_from is not None:
        try:
            check_target_run(a.target_from, a.run)
        except ValueError as e:
            elog(f"[train2] {e}")
            return 2
    root = a.data_root or sc.shared
    items, units = stage2_items(data, root)
    elog(f"[train2] {len(items)} train-share games of sources {data.sources} from {data.root}{f' (subset {data.subset})' if data.subset else ''}")
    stop.install_stop_handler("train2")
    tr = Stage2Trainer(cfg, items, torch.device(a.backend), s2, data.sources, net_sizes=net_sizes, bins=bins, pre_of=train.map_pre_of(),
                       provisional=a.provisional, subset=train.subset_digest(units))
    if a.init is not None:
        tr.init_weights(a.init)
    else:
        try:
            tr.load(a.target_from)
            tr.to_target(a.target_from)
            tr.check_target_schedule(total)
        except (RuntimeError, ValueError) as e:
            elog(f"[train2] {a.target_from}: {e}")
            tr.close()
            return 2
    inner = tr.train

    def logged() -> bool:
        ok = inner()
        if ok and tr.step % train.LOG_EVERY == 0:
            line = json.dumps({k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in tr.last.items()})
            elog("[train2] " + line)
            if a.log:
                with open(a.log, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        return ok

    tr.train = logged
    tr.on_save = train.label_logger("train2", a.log)
    big = total if total > 0 else 1 << 62
    s = TrainSession(sc, a.run, big, cfg.checkpoint_every, cfg.checkpoint_minutes,
                     {"backend": a.backend, "precision": "bf16-mixed" if a.backend == "cuda" else "f32", "bins": tr.bins.source, "phase": tr.phase,
                      "kernels": tr.kernels},
                     take=TakeOver.force() if a.take_over else NO_TAKE_OVER, tag="train2")
    try:
        return s.train(tr)
    finally:
        tr.close()


if __name__ == "__main__":
    from uranium import env

    env.load()
    env.apply_malloc()
    env.apply_malloc_arenas()
    sys.exit(main())
