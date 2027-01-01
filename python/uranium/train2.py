"""Stage 2 BC fine-tuning from a stage 1 checkpoint: BC heads, imagine head, critic, world model + belief and DAgger rounds (041-R1·R4·R7·R22·R33·R36·R40)."""

import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from uranium import maps, train
from uranium.model.stage2 import CRITIC_WEIGHT, HEAD_WEIGHTS, IMAGINE_WEIGHTS, ROLLOUT_LOSS, Stage2Weights, bc_params, bind, loc_rows_mode, location_uses, make_stage2_window
from uranium.shard import INDEX
from uranium.shard import loader as ld
from uranium.shard import trainfeed as tf
from uranium.shard.dagger import PARTS

PHASE_ALL, PHASE_TARGET, PHASE_MIX, PHASE_ROUND = "all", "target", "mix", "round"
PREVIOUS = {PHASE_TARGET: PHASE_ALL, PHASE_MIX: PHASE_TARGET}
SAWTOOTH = (PHASE_MIX, PHASE_ROUND)
ROUND_KEYS = ("round_share", "dagger_shards")
ROUND_RECORD = ("round", "dagger_shards", "round_share", "dagger_parts")
MAX_ROUNDS = 5
STAGE = 2
MIX_SALT = "teacher-mix"
MIX_WARMUP_SHARE = 0.05
CP4_RACE_SHARE = {"T": 0.1495, "P": 0.4919, "Z": 0.3586}
RACE_SHARES = ("cp4", "natural", "uniform")
CELL_PHASE = {"bc": PHASE_ALL, "mix": PHASE_MIX, "round": PHASE_ROUND}
CHOICES = ("world", "teacher_share", "race_share")
IMAGINE_HEAD = "net.imagine."
IMAGINE_SIZE = "heads.imagine_hidden"


@dataclass
class Stage2Cfg:
    world: float | None = None
    critic: float = CRITIC_WEIGHT
    heads: dict = field(default_factory=lambda: dict(HEAD_WEIGHTS))
    imagine: dict = field(default_factory=lambda: dict(IMAGINE_WEIGHTS))
    target_lr_scale: float = 0.1
    target_epochs: int = 1
    teacher_sources: list = field(default_factory=list)
    teacher_share: float | None = None
    mix_epochs: int = 7
    mix_lr_scale: float = 0.1
    race_share: str = "cp4"
    round_share: float | None = None
    dagger_shards: list = field(default_factory=list)
    imagine_rollout: str = "off"

    def check(self) -> "Stage2Cfg":
        if self.world is None:
            raise ValueError("[stage2] world (BC vs world model + belief + recon weight, 041-R36 R1) is TBD(M9, 041-R37): set it in the config")
        if set(self.heads) != set(HEAD_WEIGHTS):
            raise ValueError(f"[stage2] heads must name {sorted(HEAD_WEIGHTS)} (041-R1)")
        if set(self.imagine) != set(IMAGINE_WEIGHTS):
            raise ValueError(f"[stage2] imagine must name {sorted(IMAGINE_WEIGHTS)} (041-R1)")
        if self.target_epochs < 1 or self.target_lr_scale <= 0:
            raise ValueError("[stage2] target_epochs >= 1 and target_lr_scale > 0 (041-R4)")
        if len(set(self.teacher_sources)) != len(self.teacher_sources):
            raise ValueError("[stage2] teacher_sources names a source twice (041-R34)")
        if self.teacher_share is not None and not 0.0 < self.teacher_share < 1.0:
            raise ValueError("[stage2] teacher_share must be in (0, 1) (041-R26)")
        if self.mix_epochs < 1 or self.mix_lr_scale <= 0:
            raise ValueError("[stage2] mix_epochs >= 1 (041-R14) and mix_lr_scale > 0 (041-R3)")
        if self.race_share not in RACE_SHARES:
            raise ValueError(f"[stage2] race_share must be one of {list(RACE_SHARES)} (human race ratio of the teacher mix, K283 axis 3, 041-R34)")
        if self.imagine_rollout not in ROLLOUT_LOSS:
            raise ValueError(f"[stage2] imagine_rollout must be one of {list(ROLLOUT_LOSS)} (imagine head loss on rolled-out states, "
                             "cut = no gradient past the head, 041-R35 ②)")
        if self.round_share is not None and not 0.0 < self.round_share < 1.0:
            raise ValueError("[stage2] round_share must be in (0, 1) (teacher + DAgger step share of a round, 041-R26 axis 2)")
        if len(set(self.dagger_shards)) != len(self.dagger_shards):
            raise ValueError("[stage2] dagger_shards names a folder twice (041-R13)")
        if len(self.dagger_shards) > MAX_ROUNDS:
            raise ValueError(f"[stage2] dagger_shards lists {len(self.dagger_shards)} rounds, at most {MAX_ROUNDS} (041-R22 ⑤)")
        return self

    def check_mix(self) -> None:
        if not self.teacher_sources:
            raise ValueError("[stage2] teacher_sources: list the teacher sources of the teacher mix (041-R34)")
        if self.teacher_share is None:
            raise ValueError("[stage2] teacher_share (teacher step share of the teacher mix, 041-R26) is TBD(M9, 041-R37): set it in the config")

    def check_round(self) -> None:
        if not self.teacher_sources:
            raise ValueError("[stage2] teacher_sources: list the teacher sources, a round trains on human + teacher + DAgger games (041-R22 ④)")
        if not self.dagger_shards:
            raise ValueError("[stage2] dagger_shards: list the DAgger shard folders of rounds 1..R, round R is their count (041-R22 ④)")
        if self.round_share is None:
            raise ValueError("[stage2] round_share (teacher + DAgger step share of a round, 041-R26 axis 2) is TBD(M9, decided after the "
                             "round 1 games, ②-DP7b): set it in the config")

    def round_info(self) -> dict:
        return {"round": len(self.dagger_shards), "dagger_shards": list(self.dagger_shards), "round_share": self.round_share}


@dataclass
class DataCfg2:
    root: str = "datasets/replays/shards/s048_v1"
    parts: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    subset: str = ""
    exclude: str = ""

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


def check_choices(path: Path) -> None:
    with open(path, "rb") as f:
        s = tomllib.load(f).get("stage2", {})
    missing = [k for k in CHOICES if k not in s]
    if missing:
        raise ValueError(f"{path}: [stage2] {', '.join(missing)} not written: a stage 2 main run needs {', '.join(CHOICES)} from its start, "
                         "they are in the config fingerprint and cannot change after the all-map phase starts (041-R26, R37, R40)")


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

    data, s2 = make(DataCfg2, t.get("data", {})).check(), make(Stage2Cfg, t.get("stage2", {})).check()
    bad = sorted(set(s2.teacher_sources) - set(data.sources))
    if bad:
        raise ValueError(f"{path}: [stage2] teacher_sources {bad} not in [data] sources (041-R34)")
    if s2.teacher_sources and not set(data.sources) - set(s2.teacher_sources):
        raise ValueError(f"{path}: [data] sources has no human source besides the teacher sources (041-R34)")
    return make(train.TrainCfg, t.get("train", {})), data, net_sizes_from_table(t.get("net")), s2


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


def dagger_items(names: list, root: Path) -> dict:
    out = {}
    for n in names:
        d = Path(n) if Path(n).is_absolute() else Path(root) / n
        if not d.is_dir():
            raise FileNotFoundError(f"[stage2] dagger_shards folder {d} not found (041-R22 ④)")
        out[n] = train.train_items(dagger_folders(d), root)
    return out


def published_part(d: Path) -> tuple[int, int, str] | None:
    from uranium.shard.publish import PUBLISH_RECORD

    p = d / PUBLISH_RECORD
    if not p.is_file():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    i, n = (int(x) for x in str(rec.get("part", "0/1")).split("/"))
    return i, n, str(rec.get("manifest_sha256", ""))


def dagger_folders(d: Path) -> list[Path]:
    if (d / INDEX).is_file():
        got = published_part(d)
        if got is not None and got[1] > 1:
            raise FileNotFoundError(f"[stage2] dagger_shards folder {d} is part {got[0]} of {got[1]}: give the folder of all its parts (041-R22 ④)")
        return [d]
    found = {int(p.name[5:]): p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"part_[0-9]+", p.name)} if d.is_dir() else {}
    if not (d / PARTS).is_file():
        raise FileNotFoundError(f"[stage2] dagger_shards folder {d} is neither a shard folder nor a folder of published part_<i> shard folders "
                                f"with {PARTS} (041-R22 ④)")
    want = json.loads((d / PARTS).read_text(encoding="utf-8"))
    n, list_sha = int(want["parts"]), str(want["list_sha256"])
    bad = []
    for i in range(n):
        p = found.get(i)
        got = published_part(p) if p is not None and (p / INDEX).is_file() else None
        if got is None:
            bad.append(f"part_{i} not published")
        elif got[:2] != (i, n) or got[2] != list_sha:
            bad.append(f"part_{i} published as part {got[0]}/{got[1]} of list {got[2][:12]}")
    bad += [f"part_{i} beyond {n} parts" for i in sorted(found) if i >= n]
    if bad:
        raise FileNotFoundError(f"[stage2] dagger_shards folder {d}: {n} parts of list {list_sha[:12]} wanted, {'; '.join(bad)} (041-R22 ④)")
    return [found[i] for i in range(n)]


def dagger_parts(names: list, root: Path) -> dict:
    out = {}
    for n in names:
        d = Path(n) if Path(n).is_absolute() else Path(root) / n
        folders = dagger_folders(d)
        out[n] = [{"part": p.name if p != d else ".", "of": len(folders), "index_sha256": hashlib.sha256((p / INDEX).read_bytes()).hexdigest()}
                  for p in folders]
    return out


def stage1_mix(d: Path, meta: dict, cfg: train.TrainCfg) -> None:
    mix = float(meta.get("train", {}).get("belief_mix", 0.0))
    if mix != cfg.belief_mix:
        raise RuntimeError(f"{d}: stage 1 belief_mix {mix}, this config {cfg.belief_mix}: set [train] belief_mix = {mix} "
                           f"(sample mix rate R5 carries over from stage 1, 041-R36)")


def stage1_weights(d: Path, meta: dict, cfg: train.TrainCfg) -> None:
    saved = meta.get("train", {})
    for k in ("belief", "recon"):
        w, cur = float(saved.get(k, getattr(train.TrainCfg(), k))), getattr(cfg, k)
        if w != cur:
            raise RuntimeError(f"{d}: stage 1 {k} weight {w}, this config {cur}: set [train] {k} = {w} "
                               f"(stage 1 loss weights carry over, [stage2] world multiplies them, 041-R36)")


def warn_grad_limits(d: Path, meta: dict, cfg: train.TrainCfg) -> None:
    from uranium.storage.config import elog

    saved, base = meta.get("train", {}), train.TrainCfg()
    for k in ("g_grad_cut", "mem_grad_clip"):
        was, now = saved.get(k, getattr(base, k)), getattr(cfg, k)
        if was != now:
            elog(f"[train2] warning: {Path(d).name}: checkpoint {k} {was}, this config {now} (stage 2 trains like stage 1, 041-R2)")


def target_items(items: list) -> list:
    return [it for it in items if str(it.meta.get("map_family", "")) in maps.TARGET_FAMILIES]


def human_items(items: list, teacher_sources: list) -> list:
    want = set(teacher_sources)
    return [it for it in items if str(it.meta.get("src", "")) not in want]


def bc_steps(it, step_frames: int) -> int:
    if ld.bc_excluded(it.meta):
        return 0
    n = it.steps(step_frames)
    cut = ld.bc_cutoff_frame(it.meta)
    return n if cut <= 0 else min(n, -(-(cut - 1) // step_frames))


def race_of(races: set) -> str:
    return next(iter(races)) if len(races) == 1 and races <= set(CP4_RACE_SHARE) else "?"


def race_targets(steps: dict, frac: float, race_share: str) -> dict:
    if frac >= 1.0:
        return dict(steps)
    out = {r: frac * n for r, n in steps.items() if r not in CP4_RACE_SHARE}
    races = {r: n for r, n in steps.items() if r in CP4_RACE_SHARE}
    w = {"natural": races, "uniform": {r: 1.0 for r in races}, "cp4": {r: CP4_RACE_SHARE[r] for r in races}}[race_share]
    total = sum(w.values())
    for r in races:
        out[r] = frac * sum(races.values()) * w[r] / total if total > 0 else 0.0
    return out


def mix_items(items: list, teacher_sources: list, share: float, seed: int, step_frames: int, race_share: str = "cp4",
              dagger: list = ()) -> tuple[list, dict]:
    want = set(teacher_sources)
    dagger = list(dagger)
    teacher = [it for it in items if str(it.meta.get("src", "")) in want]
    human = target_items(human_items(items, teacher_sources))
    if not teacher:
        raise RuntimeError(f"no teacher games of {sorted(want)} in the data (041-R34)")
    both = {it.key for it in items} & {it.key for it in dagger}
    if both:
        raise RuntimeError(f"{len(both)} DAgger games are also in [data] (041-R13)")
    d_steps = sum(bc_steps(it, step_frames) for it in dagger)
    teacher = teacher + dagger
    if not human:
        raise RuntimeError("no target map human games in the data for the teacher mix (041-R34)")
    games: dict = {}
    for it in human:
        g = games.setdefault(it.key[0], {"steps": 0, "src": set(), "race": set()})
        g["steps"] += bc_steps(it, step_frames)
        g["src"].add(str(it.meta.get("src", "")))
        g["race"].add(str(it.meta.get("enemy_race", "?")))
    strata: dict = {}
    for h, g in games.items():
        strata.setdefault(("/".join(sorted(g["src"])), race_of(g["race"])), []).append((h, g["steps"]))
    t_steps = sum(bc_steps(it, step_frames) for it in teacher)
    h_steps = sum(g["steps"] for g in games.values())
    want_h = t_steps * (1.0 - share) / share
    frac = min(1.0, want_h / max(1, h_steps))
    targets = {}
    for src in sorted({s for s, _ in strata}):
        n = {r: sum(x for _, x in strata[(s, r)]) for s, r in strata if s == src}
        targets.update({(src, r): t for r, t in race_targets(n, frac, race_share).items()})
    keep, by = set(), {}
    for key in sorted(strata):
        gs = sorted(strata[key], key=lambda g: (hashlib.sha256(f"{int(seed)}:{MIX_SALT}:{g[0]}".encode()).digest(), g[0]))
        n_key = sum(n for _, n in gs)
        target = min(n_key, targets[key])
        got = 0
        for h, n in gs:
            if got + n / 2 > target:
                break
            keep.add(h)
            got += n
        by[f"{key[0]}:{key[1]}"] = {"games": len(gs), "kept_games": sum(h in keep for h, _ in gs), "steps": n_key, "kept_steps": got,
                                    "short_steps": max(0, round(targets[key] - n_key))}
    kept = sum(v["kept_steps"] for v in by.values())
    out = [it for it in items if str(it.meta.get("src", "")) in want or it.key[0] in keep] + dagger
    info = {"teacher_share": share, "race_share": race_share, "counted": "bc_steps", "fraction": frac, "teacher_steps": t_steps, "dagger_steps": d_steps,
            "human_steps": h_steps, "human_kept_steps": kept, "share_got": t_steps / max(1, t_steps + kept), "strata": by,
            "short": {k: v["short_steps"] for k, v in by.items() if v["short_steps"] > 0}}
    return out, info


def stage2_record(s2: Stage2Cfg) -> dict:
    return {k: v for k, v in asdict(s2).items() if k != "imagine_rollout" or v != "off"}


def stage2_fingerprint(base: str, s2: Stage2Cfg, sources: list, cell: str | None = None) -> str:
    s = {k: v for k, v in stage2_record(s2).items() if k not in ROUND_KEYS}
    d = {"base": base, "stage2": s, "sources": sorted(sources)}
    if cell is not None:
        d["cell"] = cell
    blob = json.dumps(d, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def round_fingerprint(base: str, info: dict) -> str:
    r = {k: info.get(k) for k in ROUND_RECORD}
    return hashlib.sha256(json.dumps({"base": base, "round": r}, sort_keys=True).encode()).hexdigest()


def target_run_of(target_from: Path) -> str:
    from uranium.storage.keep import run_name

    return run_name(Path(target_from).absolute().parts)


def check_target_run(target_from: Path, run: str, flag: str = "--target-from") -> None:
    if target_run_of(target_from) == run:
        phase = {"--mix-from": "teacher mix phase", "--round-from": "DAgger round"}.get(flag, "target map phase")
        raise ValueError(f"{flag} {target_from} is in run {run}: give the {phase} its own --run (041-R4, 041-R34, 041-R22 ④)")


def check_net(d: Path, meta: dict, tr: train.Trainer, new_head: bool = False) -> bool:
    from uranium.model.config import checkpoint_mismatch

    bad = checkpoint_mismatch(meta, tr.model.net.cfg, tr.net_sizes)
    if new_head and bad and all(b.startswith(f"{IMAGINE_SIZE}:") for b in bad):
        return True
    if bad:
        raise RuntimeError(f"{d}: model settings differ from the checkpoint ({'; '.join(bad)}): give the same [net] (032-R28 ③, 032-R31 ⑧)")
    return False


def stage1_meta(d: Path, tr: train.Trainer, new_head: bool = False) -> dict:
    meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
    if meta.get("stage", 1) != 1:
        raise RuntimeError(f"{d}: stage {meta.get('stage')} checkpoint, --init takes a stage 1 checkpoint (041-R33)")
    check_net(d, meta, tr, new_head)
    if meta.get("bins_sha256") != train.bins_digest(tr.bins):
        raise RuntimeError(f"{d}: bin table differs from the stage 1 checkpoint (035 §2.1): give its bins.json to --bins")
    cur = json.loads(json.dumps(train.model_meta(tr.model, tr.belief_kw), sort_keys=True))
    for k in ("wm_config", "belief_config"):
        if meta.get(k) != cur[k]:
            raise RuntimeError(f"{d}: {k} differs from this model (041-R33)")
    return meta


def check_untrained_imagine_head(d: Path, meta: dict) -> None:
    from safetensors import safe_open

    listed = {n for g in meta.get("optimizer_groups") or [] for n in g["params"] if n.startswith(IMAGINE_HEAD)}
    path = d / train.OPTIM
    if not listed or not path.is_file():
        raise RuntimeError(f"{d}: cannot tell whether its imagine head was trained (optimizer state missing or without the head): "
                           "give the same imagine_hidden as stage 1 (032-R28 ③)")
    with safe_open(str(path), framework="pt") as f:
        stepped = sorted(k for k in f.keys() if k.startswith(IMAGINE_HEAD))
    if stepped:
        raise RuntimeError(f"{d}: its imagine head was trained (optimizer state {stepped[0]}): only an untrained head may change size, "
                           "give the same imagine_hidden as stage 1 (032-R28 ③)")


def fresh_imagine_head(net, seed: int):
    import torch

    from uranium.model.heads import ImagineHead

    gen = torch.default_generator
    kept = gen.get_state()
    try:
        gen.manual_seed(seed)
        return ImagineHead(net.cfg, net.table)
    finally:
        gen.set_state(kept)


def load_but_imagine_head(model, path: Path, seed: int) -> None:
    from safetensors.torch import load_file

    from uranium.model.layers import load_state

    state = {k: v for k, v in load_file(str(path)).items() if not k.startswith(IMAGINE_HEAD)}
    fresh = fresh_imagine_head(model.net, seed).state_dict()
    load_state(model, {**state, **{IMAGINE_HEAD + k: v for k, v in fresh.items()}}, path)


class PastTotal(RuntimeError):
    pass


class Stage2Trainer(train.Trainer):
    bc_loss = True

    def __init__(self, cfg: train.TrainCfg, items: list, device, s2: Stage2Cfg, sources: list, dagger: dict | None = None, dagger_parts: dict | None = None, **kw):
        s2.check()
        loc_rows_mode()
        dagger = dict(dagger or {})
        if sorted(dagger) != sorted(s2.dagger_shards):
            raise ValueError(f"DAgger items given for {sorted(dagger)}, [stage2] dagger_shards {s2.dagger_shards} (041-R22 ④)")
        opt = dict(kw.pop("feed_opt", None) or {})
        cell = kw.pop("cell", None)
        if cell is not None and cell not in CELL_PHASE:
            raise ValueError(f"short cell kind {cell!r} not in {list(CELL_PHASE)} (041-R37)")
        opt["privileged"] = True
        human = human_items(items, s2.teacher_sources)
        if not human:
            raise RuntimeError("no human BC games in the data: the all-map phase leaves the teacher sources out (041-R34)")
        super().__init__(cfg, human, device, feed_opt=opt, **kw)
        self.s2 = s2
        self.target_kind = self.model.net.table.target_kind.cpu().numpy()
        self.sources = list(sources)
        self.all_items = list(items)
        self.phase = PHASE_ALL
        self.init_from: dict | None = None
        self.target_from: dict | None = None
        self.mix_from: dict | None = None
        self.mix: dict | None = None
        self.dagger = {k: list(v) for k, v in dagger.items()}
        self.dagger_parts = {k: (dagger_parts or {}).get(k) for k in dagger}
        self.round: dict | None = None
        self.round_from: dict | None = None
        self.limit: int | None = None
        self.epoch_start = 0
        self.epoch_len = 0
        self.last_sw = None
        self.weights.world = float(s2.world)
        self.s2w = Stage2Weights(dict(s2.heads), dict(s2.imagine), float(s2.critic), s2.imagine_rollout)
        self.cell = cell
        self.base_fp = stage2_fingerprint(self.fp, s2, self.sources, cell)
        self.fp = self.base_fp

    def _finish_window(self, win, main: train.Data, raw: dict):
        rows = main.rows
        valid = ((rows["flags"] & tf.ROW_VALID) != 0) & ((rows["flags"] & tf.ROW_TRAIN) != 0)
        tf.tally_obs_outside(self.counters.setdefault("labels", {}), rows, valid, self.feed.sources)
        sw = make_stage2_window(main.bc_actions(0, main.steps), rows, valid, raw["result"][:, :main.steps], main.priv, self.s2w, self.device,
                                location_uses(main.bc_label["action"][:, :main.steps], self.target_kind))
        win.extra = bind(sw)
        self.last_sw = sw
        return win

    def after_backward(self) -> None:
        if self.last_sw is not None and self.last_sw.bc_n == 0:
            for p in bc_params(self.model):
                p.grad = None

    def extra_log(self, vals: dict) -> dict:
        out = {k: vals.get(k) for k in ("bc", "imagine", "critic")}
        if self.s2.imagine_rollout != "off":
            out["imagine_rollout"] = vals.get("imagine.rollout")
        out["phase"] = self.phase
        if self.cell is not None:
            out["cell"] = self.cell
        elif self.phase in SAWTOOTH:
            out["epoch_end"] = self.epoch_start + self.epoch_len
        return out

    def extra_meta(self) -> dict:
        return {"stage": STAGE, "phase": self.phase, "cell": self.cell, "stage2": stage2_record(self.s2), "sources": self.sources, "init_from": self.init_from,
                "lr_scale": self.lr_scale, "phase_start": self.phase_start, "epoch_start": self.epoch_start, "target_from": self.target_from, "mix_from": self.mix_from, "mix": self.mix,
                "round": self.round, "round_from": self.round_from}

    def load(self, d: Path) -> None:
        meta = json.loads((Path(d) / train.STATE).read_text(encoding="utf-8"))
        if self.limit is not None and int(meta["step"]) > self.limit:
            raise PastTotal(f"{d}: update {meta['step']} is past --total {self.limit}: training to {self.limit} would mark the run done "
                            f"without an update; give a later --total or 0 (041-R40)")
        if meta.get("stage") == STAGE and meta.get("cell") != self.cell:
            have = f"short cell {meta.get('cell')}" if meta.get("cell") else "stage 2 phase"
            want = f"short cell {self.cell} (--cell)" if self.cell else "stage 2 phase run"
            raise RuntimeError(f"{d}: {have} checkpoint, this run is a {want}: resume refused, a cell never goes on to another phase (041-R37, R40)")
        phase, got = meta.get("phase"), meta.get("round")
        if self.phase == PHASE_ROUND:
            if phase != PHASE_ROUND:
                raise RuntimeError(f"{d}: {phase} phase checkpoint in round {self.round['round']}'s run: give the round its own --run (041-R22 ④)")
            want = {k: self.round[k] for k in ROUND_RECORD}
            have = {k: (got or {}).get(k) for k in want}
            if have != want:
                raise RuntimeError(f"{d}: round {have}, this config round {want}: resume refused (041-R40)")
        elif phase == PHASE_ROUND:
            if not isinstance(got, dict):
                raise RuntimeError(f"{d}: round checkpoint without its round record (041-R40)")
            self.fp = round_fingerprint(self.base_fp, got)
        try:
            super().load(d)
        except BaseException:
            if self.phase != PHASE_ROUND:
                self.fp = self.base_fp
            raise
        warn_grad_limits(d, meta, self.cfg)

    def extra_load(self, meta: dict) -> None:
        if meta.get("stage") != STAGE:
            raise RuntimeError(f"stage {meta.get('stage')} checkpoint: resume takes stage 2 checkpoints, a stage 1 one goes to --init (041-R33)")
        self.init_from = meta.get("init_from")
        if meta["phase"] != self.phase:
            self._enter(meta["phase"], meta.get("round"))
        self.lr_scale = float(meta["lr_scale"])
        self.phase_start = int(meta["phase_start"])
        if "epoch_start" not in meta:
            raise RuntimeError("stage 2 checkpoint without epoch_start (made before the per-epoch teacher mix schedule, K525): "
                               "resume refused, start this phase again from its previous phase end (041-R3, R40)")
        self.epoch_start = int(meta["epoch_start"])
        self.target_from = meta["target_from"]
        self.mix_from = meta.get("mix_from")
        self.round_from = meta.get("round_from")
        if self.cell is not None:
            self.epochs_cap = 0

    def init_weights(self, d: Path) -> None:
        from uranium.storage import manifest

        d = Path(d)
        meta = stage1_meta(d, self, new_head=True)
        stage1_mix(d, meta, self.cfg)
        stage1_weights(d, meta, self.cfg)
        warn_grad_limits(d, meta, self.cfg)
        model = d / train.MODEL
        sha = manifest.sha256_file(model).sha256
        new_head = check_net(d, meta, self, new_head=True)
        if new_head:
            check_untrained_imagine_head(d, meta)
            load_but_imagine_head(self.model, model, self.cfg.seed)
        else:
            train.load_model(self.model, model)
        self.init_from = {"dir": d.name, "step": int(meta["step"]), "fingerprint": meta["fingerprint"], "checkpoint_sha256": sha}
        if new_head:
            from uranium.storage.config import elog

            was, now = list(meta["net_config"]["heads"]["imagine_hidden"]), list(self.model.net.cfg.heads.imagine_hidden)
            self.init_from["new_imagine_head"] = {"from": was, "to": now, "seed": self.cfg.seed}
            elog(f"[train2] {d.name}: imagine head {was} in the checkpoint, {now} in this config: started new from seed {self.cfg.seed}, "
                 "every other weight read from the checkpoint (032-R28 ③, 041-R35)")

    def round_items(self, info: dict) -> tuple[list, dict]:
        names = list(info["dagger_shards"])
        if len(names) != int(info["round"]):
            raise RuntimeError(f"round {info['round']} with {len(names)} DAgger shard folders: round R trains on rounds 1..R (041-R22 ④)")
        missing = [n for n in names if n not in self.dagger]
        if missing:
            raise RuntimeError(f"DAgger shard folders {missing} of round {info['round']} are not in [stage2] dagger_shards (041-R40)")
        dagger = [it for n in names for it in self.dagger[n]]
        if not dagger:
            raise RuntimeError(f"no train-share DAgger games in {names} (041-R22 ④)")
        if len({it.key for it in dagger}) != len(dagger):
            raise RuntimeError(f"a DAgger game is in two of {names} (041-R13)")
        bare = [n for n in names for it in self.dagger[n] if not it.entry.teacher[1] or not it.meta.get("teacher")]
        if bare:
            raise RuntimeError(f"{len(bare)} DAgger games of {sorted(set(bare))} have no teacher column or teacher name: relabel them first, "
                               "a round never trains on the model's own commands (041-R22 ②, R28)")
        sf = int(self.feed_opt.get("step_frames", train.STEP_FRAMES))
        items, mix = mix_items(self.all_items, self.s2.teacher_sources, float(info["round_share"]), self.cfg.seed, sf, self.s2.race_share, dagger)
        mix["round_share"] = mix.pop("teacher_share")
        mix["dagger_games"] = {n: len(self.dagger[n]) for n in names}
        return items, mix

    def with_parts(self, info: dict | None) -> dict:
        if info is None:
            self.s2.check_round()
            info = self.s2.round_info()
            return {**info, "dagger_parts": {n: self.dagger_parts.get(n) for n in info["dagger_shards"]}}
        now = {n: self.dagger_parts.get(n) for n in info["dagger_shards"]}
        if info.get("dagger_parts") != now:
            raise RuntimeError(f"round {info.get('round')} checkpoint with DAgger shard parts {info.get('dagger_parts')}, now {now}: "
                               "the DAgger shards changed since, resume refused (041-R22 ④, R40)")
        return info

    def _enter(self, phase: str, info: dict | None = None) -> None:
        sf = int(self.feed_opt.get("step_frames", train.STEP_FRAMES))
        if phase == PHASE_ALL:
            items = human_items(self.all_items, self.s2.teacher_sources)
            self.lr_scale, self.epochs_cap = 1.0, self.cfg.epochs
        elif phase == PHASE_TARGET:
            items = target_items(human_items(self.all_items, self.s2.teacher_sources))
            if not items:
                raise RuntimeError("no target map games (fighting_spirit, circuit_breaker) in the data (041-R4)")
            self.lr_scale, self.epochs_cap = float(self.s2.target_lr_scale), int(self.s2.target_epochs)
        elif phase == PHASE_MIX:
            self.s2.check_mix()
            items, self.mix = mix_items(self.all_items, self.s2.teacher_sources, float(self.s2.teacher_share), self.cfg.seed, sf, self.s2.race_share)
            if self.mix["short"]:
                from uranium.storage.config import elog

                elog(f"[train2] warning: race pools short of the {self.s2.race_share} target (steps) {self.mix['short']}: the teacher share comes out "
                     f"{self.mix['share_got']:.4f} instead of {self.s2.teacher_share} (041-R26 axis 3, R34)")
            self.lr_scale, self.epochs_cap = float(self.s2.mix_lr_scale), int(self.s2.mix_epochs)
        elif phase == PHASE_ROUND:
            info = self.with_parts(info)
            items, self.mix = self.round_items(info)
            if self.mix["short"]:
                from uranium.storage.config import elog

                elog(f"[train2] warning: race pools short of the {self.s2.race_share} target (steps) {self.mix['short']}: the teacher + DAgger share "
                     f"comes out {self.mix['share_got']:.4f} instead of {info['round_share']} (041-R26 axis 2·3, R34)")
            self.round = {k: info[k] for k in ROUND_RECORD}
            self.fp = round_fingerprint(self.base_fp, self.round)
            self.lr_scale, self.epochs_cap = float(self.s2.mix_lr_scale), 1
        else:
            raise RuntimeError(f"stage 2 phase {phase!r} unknown (041-R33)")
        self.phase = phase
        self.items = items
        self.per_epoch = train.epoch_updates([it.steps(sf) for it in items], self.cfg.lanes, self.cfg.steps)
        self.decay = train.decay_len(self.cfg, self.per_epoch)

    def to_cell(self) -> None:
        if self.cell is None:
            raise RuntimeError("not a short cell run: give --cell (041-R37)")
        if self.init_from is None or self.step != 0:
            raise RuntimeError("a short cell starts from a stage 1 checkpoint (--init) at update 0 (041-R37)")
        phase = CELL_PHASE[self.cell]
        if phase == PHASE_ROUND:
            self.s2.check_round()
        if phase != self.phase:
            self._enter(phase)
        self.lr_scale, self.epochs_cap = 1.0, 0
        self.phase_start = 0

    def _to_phase(self, phase: str) -> None:
        if self.cell is not None:
            raise RuntimeError(f"short cell {self.cell} checkpoint: a cell never goes on to another phase (041-R37)")
        if phase != PHASE_ROUND and self.phase != PREVIOUS[phase]:
            raise RuntimeError(f"the checkpoint is in the {self.phase} phase: the {phase} phase starts from the {PREVIOUS[phase]} phase end (041-R33)")
        self.start()
        self.known_invalid.update(self.feed.known_invalid())
        self._enter(phase)
        self.phase_start = self.step
        self.opt = self.new_optimizer()
        self.epoch = 0
        self.held = None
        self.pos_before = None
        self._open(None)

    def to_target(self, src: Path | None = None) -> None:
        if self.phase == PHASE_TARGET:
            raise RuntimeError("the checkpoint is already in the target map phase: --target-from takes the all-map phase end (041-R4)")
        self._to_phase(PHASE_TARGET)
        self.target_from = None if src is None else {"dir": Path(src).name, "step": self.step, "fingerprint": self.fp}

    def to_mix(self, src: Path | None = None) -> None:
        if self.phase == PHASE_TARGET and not (self.ended and self.epoch + 1 >= self.epochs_cap):
            raise RuntimeError(f"the target map phase stopped at update {self.step} before its {self.epochs_cap} epoch(s) ended: "
                               "--mix-from takes the target map phase end (041-R4, R34)")
        self._to_phase(PHASE_MIX)
        self.mix_from = None if src is None else {"dir": Path(src).name, "step": self.step, "fingerprint": self.fp}

    def to_round(self, src: Path | None = None) -> None:
        info = self.with_parts(None)
        r = info["round"]
        if self.phase == PHASE_MIX:
            if r != 1:
                raise RuntimeError(f"a teacher mix checkpoint starts round 1, [stage2] dagger_shards lists {r} rounds (041-R22 ④)")
            if not self.ended:
                raise RuntimeError(f"the teacher mix stopped at update {self.step} inside an epoch: --round-from takes a teacher mix epoch end "
                                   "(041-R3 ②, R22 ④)")
        elif self.phase == PHASE_ROUND:
            prev = self.round
            if not (self.ended and self.epoch + 1 >= self.epochs_cap):
                raise RuntimeError(f"round {prev['round']} stopped at update {self.step} before its end: --round-from takes the previous round end (041-R22 ④)")
            if prev["round"] != r - 1 or prev["dagger_shards"] != info["dagger_shards"][:-1] or prev.get("dagger_parts") != {
                    n: info["dagger_parts"][n] for n in prev["dagger_shards"]}:
                raise RuntimeError(f"round {prev['round']} checkpoint with DAgger shards {prev['dagger_shards']} (parts {prev.get('dagger_parts')}): round {r} takes them unchanged plus "
                                   f"its own as [stage2] dagger_shards, now {info['dagger_shards']} (041-R22 ④)")
        else:
            raise RuntimeError(f"the checkpoint is in the {self.phase} phase: a round starts from the teacher mix or the previous round end (041-R22 ④)")
        frm = None if src is None else {"dir": Path(src).name, "step": self.step, "fingerprint": self.fp, "phase": self.phase}
        self._to_phase(PHASE_ROUND)
        self.round_from = frm

    def _open(self, state: dict | None) -> None:
        super()._open(state)
        if self.phase not in SAWTOOTH or self.cell is not None:
            return
        if state is None:
            self.opt = self.new_optimizer()
            self.epoch_start = self.step
        loads = [0] * self.cfg.lanes
        for it, lane in zip(self.feed.items, self.lanes_of):
            loads[lane] += it.steps(self.feed.step_frames)
        self.epoch_len = max(1, math.ceil(max(loads) / self.cfg.steps))

    def decay_at(self) -> int | None:
        if self.phase == PHASE_TARGET:
            return self.phase_start + max(0, self.epochs_cap * self.per_epoch - 1 - self.decay)
        return None

    def mix_lr(self) -> float:
        c, n = self.cfg, self.epoch_len
        w = max(1, math.ceil(MIX_WARMUP_SHARE * n))
        u = self.step - self.epoch_start
        if u < w:
            return c.lr * (u + 1) / w
        t = 1.0 if u >= n - 1 else (u - w) / (n - 1 - w)
        return c.min_lr + 0.5 * (c.lr - c.min_lr) * (1.0 + math.cos(math.pi * t))

    def keep_due_at(self, step: int) -> str | None:
        return None if self.phase == PHASE_ROUND or self.cell is not None else super().keep_due_at(step)

    def lr_now(self) -> float:
        if self.cell is not None:
            return train.lr_at(self.cfg, self.step - self.phase_start, self.decay) * self.lr_scale
        if self.phase in SAWTOOTH:
            return self.mix_lr() * self.lr_scale
        d = self.decay_at()
        c = replace(self.cfg, decay_start=-1 if d is None else d - self.phase_start)
        return train.lr_at(c, self.step - self.phase_start, self.decay) * self.lr_scale

    def check_schedule(self, total: int) -> None:
        s, ds = self.phase_start, self.cfg.decay_start
        if ds >= 0:
            raise ValueError(f"[train] decay_start {ds}: stage 2 takes no decay_start; no decay in the all-map phase, the target map phase "
                             f"decays by itself over its last {self.decay} updates, the teacher mix decays every epoch to its end (041-R3): set it to -1")
        if 0 < total <= s:
            raise ValueError(f"total {total} is an absolute update at or before the {self.phase} phase start {s}: set it past {s} or 0 (041-R4)")
        if self.cell is not None:
            if total <= 0:
                raise ValueError(f"short cell {self.cell}: a cell ends at its update count, give [train] total or --total > 0 (041-R37)")
            if self.cfg.epochs:
                raise ValueError(f"[train] epochs {self.cfg.epochs}: a short cell runs to its update count over epochs, set it to 0 (041-R37)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium train2", description=__doc__)
    p.add_argument("--run", required=True, help="run id (checkpoints/<run> on the shared drive, 061)")
    p.add_argument("--config", type=Path, required=True, help="TOML: [train], [data] (sources), [net], [stage2]")
    p.add_argument("--init", type=Path, default=None, help="stage 1 checkpoint folder: start weights of a new run (041-R33)")
    p.add_argument("--target-from", type=Path, default=None,
                   help="all-map phase checkpoint folder (kept as is): this run goes on from it on the target maps, lr x target_lr_scale (041-R4)")
    p.add_argument("--mix-from", type=Path, default=None,
                   help="target map phase end checkpoint folder (kept as is): this run goes on from it with the teacher mix, lr x mix_lr_scale (041-R3, R34)")
    p.add_argument("--round-from", type=Path, default=None,
                   help="teacher mix epoch end or previous round end checkpoint folder (kept as is): this run trains DAgger round R = "
                        "len([stage2] dagger_shards) from it, one epoch, lr x mix_lr_scale (041-R22 ④)")
    p.add_argument("--cell", choices=list(CELL_PHASE), default=None,
                   help="short compare cell with --init: bc = all-map human BC, mix = teacher mix, round = DAgger round data, straight from the stage 1 "
                        "checkpoint; lr warmup then flat, no phase scale, runs to total updates over epochs (041-R37)")
    p.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--total", type=int, default=None, help="updates to train (default [train] total; 0 = until the epochs end)")
    p.add_argument("--bins", type=Path, default=None, help="bin table: the stage 1 checkpoint bins.json or a TOML (035 §2.1)")
    p.add_argument("--provisional", action="store_true", help="smoke runs and tests only: use the provisional rule bin table (K463)")
    p.add_argument("--take-over", action="store_true", help="take the run lock from another PC (061-R5)")
    p.add_argument("--data-root", type=Path, default=None, help="shared root holding the shards and split lists (default URANIUM_SHARED_DIR)")
    p.add_argument("--log", type=Path, default=None, help="append one JSON line per update and one label count line per checkpoint")
    a = p.parse_args(argv)
    starts = {"--init": a.init, "--target-from": a.target_from, "--mix-from": a.mix_from, "--round-from": a.round_from}
    if sum(x is not None for x in starts.values()) != 1:
        p.error("give exactly one of --init (all-map phase start), --target-from (target map phase start), --mix-from (teacher mix start) "
                "or --round-from (DAgger round start)")
    if a.cell is not None and a.init is None:
        p.error("--cell starts from a stage 1 checkpoint: give it with --init (041-R37)")
    if a.backend == "cuda":
        train.alloc_default()
        train.train_defaults()
        train.stage2_defaults()
    import torch

    from uranium.device import configure
    from uranium.shard import wmtargets as wt
    from uranium.storage import stop
    from uranium.storage.config import StorageConfig, elog
    from uranium.storage.lock import NO_TAKE_OVER, TakeOver
    from uranium.storage.session import TrainSession

    if a.cell is None:
        try:
            check_choices(a.config)
        except ValueError as e:
            elog(f"[train2] {e}")
            return 2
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
    try:
        loc_rows_mode()
    except ValueError as e:
        elog(f"[train2] {e}")
        return 2
    configure(a.backend)
    flag = next(k for k, v in starts.items() if v is not None)
    src = None if flag == "--init" else starts[flag]
    if src is not None:
        try:
            check_target_run(src, a.run, flag)
        except ValueError as e:
            elog(f"[train2] {e}")
            return 2
    if flag == "--round-from" or a.cell == "round":
        try:
            s2.check_round()
        except ValueError as e:
            elog(f"[train2] {a.config}: {e}")
            return 2
    root = a.data_root or sc.shared
    items, units = stage2_items(data, root)
    elog(f"[train2] {len(items)} train-share games of sources {data.sources} from {data.root}{f' (subset {data.subset})' if data.subset else ''}")
    pre_of = train.map_pre_of()
    try:
        dagger = dagger_items(s2.dagger_shards, root)
        parts = dagger_parts(s2.dagger_shards, root)
        items, dagger, exclude = train.exclude_games("train2", data, root, items, pre_of, dagger)
    except (FileNotFoundError, ValueError, KeyError) as e:
        elog(f"[train2] {e}")
        return 2
    if dagger:
        elog(f"[train2] DAgger train-share games {json.dumps({k: len(v) for k, v in dagger.items()})}")
    stop.install_stop_handler("train2")
    tr = Stage2Trainer(cfg, items, torch.device(a.backend), s2, data.sources, dagger=dagger, dagger_parts=parts, net_sizes=net_sizes, bins=bins,
                       pre_of=pre_of, provisional=a.provisional, subset=train.subset_digest(units), exclude=exclude, cell=a.cell)
    try:
        if a.init is not None:
            tr.init_weights(a.init)
            if a.cell is not None:
                tr.to_cell()
                elog(f"[train2] short cell {a.cell}: {tr.phase} data, {len(tr.items)} games, {tr.per_epoch} updates per epoch"
                     + (" " + json.dumps(tr.mix) if tr.mix else ""))
        else:
            tr.load(src)
            if flag == "--target-from":
                tr.to_target(src)
            elif flag == "--mix-from":
                tr.to_mix(src)
                elog("[train2] teacher mix " + json.dumps(tr.mix))
            else:
                tr.to_round(src)
                elog(f"[train2] round {tr.round['round']} " + json.dumps(tr.mix))
        tr.check_schedule(total)
    except (RuntimeError, ValueError) as e:
        elog(f"[train2] {src or a.init}: {e}")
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
    tr.diag = sc.cache / train.DIAG / a.run
    big = total if total > 0 else 1 << 62
    s = TrainSession(sc, a.run, big, cfg.checkpoint_every, cfg.checkpoint_minutes,
                     {"backend": a.backend, "precision": "bf16-mixed" if a.backend == "cuda" else "f32", "bins": tr.bins.source, "phase": tr.phase,
                      "cell": a.cell, "kernels": tr.kernels},
                     take=TakeOver.force() if a.take_over else NO_TAKE_OVER, tag="train2",
                     start_check=train.start_check("train2", data, items, pre_of, dagger))
    tr.limit = total if total > 0 else None
    try:
        return s.train(tr)
    except PastTotal as e:
        elog(f"[train2] {e}")
        if s.run is not None:
            s.run.release()
        return 2
    finally:
        tr.close()


if __name__ == "__main__":
    from uranium import env

    env.load()
    env.apply_malloc()
    env.apply_malloc_arenas()
    sys.exit(main())
