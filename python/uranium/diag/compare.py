"""Stage 1 short compare cells (041, K203, K204, K258, K260, K262, K263, K496~K498, K501~K504, K521): fixed train and validation subsets, config checks, mid-run stop, judgement table, resume check."""

import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CELLS = Path("config/compare/cells.toml")
GATE_MID, GATE_END, GATE_SAMPLE, TRAIN_LOG = "gate_mid", "gate_end", "gate_end_sample", "train.jsonl"
SEED2 = "_s2"
MAIN = ("explicit", "belief")
AUX = ("latent", "game_values", "event", "outcome", "recon")
TERM_IDX = {"priv": 0, "self": 1, "event": 2, "outcome": 3}
WORSE, BETTER, WITHIN = "worse", "better", "within"
TIE_KEEP, TIE_ADOPT = "keep_base", "adopt"
AXES = ("base", "encoder", "belief_size", "belief_cond", "weight_belief", "weight_recon", "mix")
STRUCTURE = ("encoder", "belief_size", "belief_cond")
WEIGHTS = ("weight_belief", "weight_recon", "mix")
WHEN = ("always", "if_adopted", "if_k480_changed", "if_outside_noise")
KEEP_LATEST = 5
AXIS_KEYS = {"base": (), "encoder": ("net.entity.", "train.segment"), "belief_size": ("net.belief.size",), "belief_cond": ("net.belief.cond",),
             "weight_belief": ("train.belief",), "weight_recon": ("train.recon",), "mix": ("train.belief_mix",)}
BELIEF_AXES = ("belief_size", "belief_cond")
Q_SETS = ("human", "public_bot")
Q_MEASURES = ("calib", "crps", "brier")
GATE_VAL_LIST = "val-list:"
SHARES = ("train", "val")
QUALITY_RULE = "6 measures each against the noise; better if none worse and one better, worse if none better and one worse, else within (K501, user 12-13)"
X_RULE = "same-encoder cells: x (latent) loss worse than noise -> not adopted (K258, K502, user 12-13); x better alone does not adopt (K517, coordinator reading of K502); encoder cells: x loss left out"
COMBO = "combo"
COMBO_CONFIG = "config.toml"
COMBO_RULE = ("one winner per axis, the best when an axis has several, judged with the K203 rule against base (K263, K503, user 12-13). "
              "best = lowest mean over seeds 1 and 2 of the sum of diff / noise over the main metrics (mix axis: sample-condition explicit loss), "
              "ties to the earlier cell (K517, coordinator reading of K503)")
RESUME_RULE = "loss curves decide (K461, 032-R19); weight relative difference reported next to the pre-kill floor, no threshold (K504, user 12-13)"
GATE_NEEDS = {GATE_MID: {"cond": "truth"}, GATE_END: {"cond": "truth", "latent": True}, GATE_SAMPLE: {"cond": "sample"}}


@dataclass
class Cell:
    name: str
    config: str
    axis: str
    order: int
    when: str = "always"
    after: str = ""
    tie: str = TIE_KEEP
    same_encoder: bool = True
    note: str = ""


@dataclass
class Plan:
    steps: int
    mid_steps: int
    warmup_share: float
    lr: float
    base: list
    val_list: str = ""
    cells: list = field(default_factory=list)

    def by_name(self) -> dict:
        return {c.name: c for c in self.cells}


def load_plan(path: Path) -> Plan:
    with open(path, "rb") as f:
        t = tomllib.load(f)
    unknown = set(t) - {"common", "cell"}
    if unknown:
        raise ValueError(f"{path}: unknown tables {sorted(unknown)}")
    c = t["common"]
    cells = [Cell(**x) for x in t.get("cell", [])]
    names = [x.name for x in cells]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: cell names repeat")
    for x in cells:
        if x.axis not in AXES:
            raise ValueError(f"{path}: cell {x.name}: axis {x.axis!r} not in {list(AXES)}")
        if x.when not in WHEN:
            raise ValueError(f"{path}: cell {x.name}: when {x.when!r} not in {list(WHEN)}")
        if x.tie not in (TIE_KEEP, TIE_ADOPT):
            raise ValueError(f"{path}: cell {x.name}: tie {x.tie!r}")
        if x.when in ("if_adopted", "if_outside_noise") and x.after not in names:
            raise ValueError(f"{path}: cell {x.name}: after {x.after!r} is not a cell")
    if not c.get("val_list"):
        raise ValueError(f"{path}: common.val_list missing: the fixed validation subset every cell is measured on (K521)")
    plan = Plan(int(c["steps"]), int(c["mid_steps"]), float(c["warmup_share"]), float(c["lr"]), list(c["base"]), str(c["val_list"]), cells)
    if len(plan.base) != 2 or any(b not in names for b in plan.base):
        raise ValueError(f"{path}: common.base must name the two base seed cells")
    return plan


def val_list_tag(plan: Plan, data_root: Path | None = None) -> str:
    from uranium.diag.gate import round_eval
    from uranium.shard.hashlist import read_hash_list

    path = Path(plan.val_list)
    if not path.is_absolute():
        if data_root is None:
            from uranium.storage.config import StorageConfig

            data_root = StorageConfig.from_env().shared
        path = Path(data_root) / path
    if not path.exists():
        raise FileNotFoundError(f"{path}: no validation subset, draw it once with compare subset --share val (K521)")
    return round_eval.list_tag(read_hash_list(path))


def updates_for(steps: int, lanes: int, t: int) -> int:
    return math.ceil(steps / (lanes * t))


def check_cell_config(plan: Plan, cell: Cell, root: Path) -> list[str]:
    from uranium import train

    cfg, data, _ = train.load_config(root / cell.config)
    per = cfg.lanes * cfg.steps
    total = updates_for(plan.steps, cfg.lanes, cfg.steps)
    mid = updates_for(plan.mid_steps, cfg.lanes, cfg.steps)
    bad = []
    if cfg.total != total:
        bad.append(f"total {cfg.total} != {total} updates ({plan.steps} steps / {per})")
    if cfg.warmup != round(plan.warmup_share * total):
        bad.append(f"warmup {cfg.warmup} != {round(plan.warmup_share * total)} ({plan.warmup_share:.0%} of {total}, K323)")
    if cfg.decay_start >= 0:
        bad.append("decay_start set: short compare cells have no decay (K261)")
    if cfg.lr != plan.lr:
        bad.append(f"lr {cfg.lr} != {plan.lr} (K261)")
    if cfg.epochs:
        bad.append("epochs set: a cell ends at total updates")
    every = cfg.checkpoint_every
    if every <= 0 or mid % every:
        bad.append(f"checkpoint_every {every} does not hit the mid update {mid} (K497)")
    elif total // every - mid // every + 1 + (1 if total % every else 0) > KEEP_LATEST:
        bad.append(f"mid checkpoint {mid} is pruned before the end (keep_latest {KEEP_LATEST})")
    if cfg.checkpoint_minutes > 0:
        bad.append(f"checkpoint_minutes > 0: time checkpoints can prune the mid checkpoint (keep_latest {KEEP_LATEST})")
    if not data.subset:
        bad.append("[data] subset missing: the fixed train subset (K203)")
    return bad


def config_diff(base: Path, other: Path) -> dict:
    a, b = _flat(_read_toml(base)), _flat(_read_toml(other))
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def effective(path: Path) -> dict:
    from uranium import train
    from uranium.model.config import NET_TABLES, InputDims, new_net_config

    cfg, data, net = train.load_config(path)
    nc = new_net_config(net, InputDims())
    out = {f"train.{k}": v for k, v in asdict(cfg).items()}
    out.update({f"data.{k}": v for k, v in asdict(data).items()})
    for sec in NET_TABLES:
        out.update({f"net.{sec}.{k}": v for k, v in asdict(getattr(nc, sec)).items()})
    return out


def on_axis(axis: str, key: str) -> bool:
    return any(key.startswith(p) if p.endswith(".") else key == p for p in AXIS_KEYS[axis])


def check_plan(plan: Plan, root: Path) -> dict:
    out = {}
    base = effective(root / plan.by_name()[plan.base[0]].config)
    for c in plan.cells:
        bad = check_cell_config(plan, c, root)
        cur = effective(root / c.config)
        diff = {k: (base.get(k), cur.get(k)) for k in sorted(set(base) | set(cur)) if k != "train.seed" and base.get(k) != cur.get(k)}
        if c.axis == "base" and diff:
            bad.append(f"base cell differs from {plan.base[0]} beyond the seed: {sorted(diff)}")
        if c.axis != "base" and not diff:
            bad.append(f"no change from {plan.base[0]}")
        outside = sorted(k for k in diff if not on_axis(c.axis, k))
        if c.axis != "base" and outside:
            bad.append(f"changes outside the {c.axis} axis: {outside} (one axis per cell, K203; encoder cells may change train.segment, K324)")
        out[c.name] = {"problems": bad, "changes": {k: list(v) for k, v in diff.items()}}
    seeds = [effective(root / plan.by_name()[b].config)["train.seed"] for b in plan.base]
    if seeds[0] == seeds[1]:
        out[plan.base[1]]["problems"].append("base cells use the same seed")
    return out


def _read_toml(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _unflat(f: dict) -> dict:
    out: dict = {}
    for k, v in f.items():
        parts = k.split(".")
        d = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        r = repr(v)
        return r if any(c in r for c in ".en") else r + ".0"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"no TOML form for {v!r}")


def dump_toml(d: dict) -> str:
    lines: list[str] = []

    def table(name: str, t: dict) -> None:
        plain = {k: v for k, v in t.items() if not isinstance(v, dict)}
        if plain or not t:
            if lines:
                lines.append("")
            lines.append(f"[{name}]")
            lines.extend(f"{k} = {_toml_value(v)}" for k, v in plain.items())
        for k, v in t.items():
            if isinstance(v, dict):
                table(f"{name}.{k}", v)

    for k, v in d.items():
        if not isinstance(v, dict):
            raise ValueError(f"top-level key {k!r} outside a table")
        table(k, v)
    return "\n".join(lines) + "\n"


def derive(src: Path, out: Path, seed: int) -> None:
    f = _flat(_read_toml(src))
    f["train.seed"] = seed
    out.write_text(dump_toml(_unflat(f)), encoding="utf-8", newline="\n")


def combine(base: Path, cells: list[Path], out: Path) -> dict:
    merged, took = merge_configs(base, cells)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump_toml(_unflat(merged)), encoding="utf-8", newline="\n")
    return took


def merge_configs(base: Path, cells: list[Path]) -> tuple[dict, dict]:
    merged = _flat(_read_toml(base))
    took: dict = {}
    for c in cells:
        for k, (old, new) in config_diff(base, c).items():
            if k == "train.seed":
                continue
            if k in took and took[k][1] != new:
                raise ValueError(f"{k}: {took[k][0]} sets {took[k][1]!r}, {c} sets {new!r}")
            took[k] = (str(c), new)
            if new is None:
                merged.pop(k, None)
            else:
                merged[k] = new
    return merged, {k: v[1] for k, v in took.items()}


def unit_order(seed: int, unit: str) -> bytes:
    return hashlib.sha256(f"compare-subset:{seed}:{unit}".encode()).digest()


def draw_subset(units: dict, steps: int, seed: int, share: str = "train") -> tuple[list[str], dict]:
    by_src: dict = {}
    for u, (src, n) in units.items():
        by_src.setdefault(src, []).append((u, n))
    total = sum(n for _, n in units.values())
    if total < steps:
        raise ValueError(f"{share} share has {total} steps, the subset needs {steps}")
    pick, report = [], {}
    for src in sorted(by_src):
        rows = sorted(by_src[src], key=lambda r: (unit_order(seed, r[0]), r[0]))
        have = sum(n for _, n in rows)
        quota = steps * have / total
        got = 0
        k = 0
        while got < quota and k < len(rows):
            pick.append(rows[k][0])
            got += rows[k][1]
            k += 1
        report[src] = {"units": k, "steps": got, f"share_{share}": have / total, "share_subset": 0.0}
    n = sum(r["steps"] for r in report.values())
    for r in report.values():
        r["share_subset"] = r["steps"] / n if n else 0.0
    return sorted(pick), {"steps": n, "units": len(pick), "seed": seed, "sources": report}


def subset_units(items: list, step_frames: int) -> dict:
    from uranium.shard import split

    out: dict = {}
    for it in items:
        u = split.unit_of(it.meta)
        src = str(it.meta.get("src", ""))
        prev = out.get(u)
        if prev is not None and prev[0] != src:
            raise ValueError(f"unit {u} has games from two sources ({prev[0]}, {src})")
        out[u] = (src, (prev[1] if prev else 0) + it.steps(step_frames))
    return out


def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _kmean(sums, cnts):
    per = _ratio(sums, cnts)
    per = np.where(cnts > 0, per, 0.0)
    return per.sum(-1).mean(-1)


def run_metrics(run, w: np.ndarray) -> dict:
    from uranium.diag.gate import report as gr

    a = run.acc
    one = np.ones(len(run.units))
    us = gr.unit_stats(run, w, np.ones(len(run.units), bool))

    def tot(x, weights):
        return np.tensordot(weights, x, axes=([weights.ndim - 1], [0]))

    def both(fn):
        return float(fn(one)), np.asarray(fn(w), np.float64)

    es, ec = a["exp_sum"], a["exp_cnt"]

    def terms(idx):
        return lambda ww: _kmean(tot(es[..., idx], ww), tot(ec[..., idx], ww))

    out = {k: (float(us[mid]["value"]), np.asarray(us[mid]["reps"], np.float64)) for k, mid in (("explicit", "①-7"), ("belief", "①-8"), ("recon", "①-10"))}
    out.update({"game_values": both(terms([TERM_IDX["priv"], TERM_IDX["self"]])),
                "event": both(terms([TERM_IDX["event"]])),
                "outcome": both(terms([TERM_IDX["outcome"]]))})
    if "lat_cnt" in a and float(a["lat_cnt"].sum()) > 0:
        out["latent"] = both(lambda ww: _kmean(tot(a["lat_sum"][..., None], ww), tot(a["lat_cnt"][..., None], ww)))
    return out


def quality_metrics(run, w: np.ndarray) -> dict:
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr

    out = {}
    for s in Q_SETS:
        r = gr.belief_quality(run, w, np.ones(len(run.units), bool), start_set=s).get(f"model.m{gm.M_BIG}")
        if not r:
            continue
        for k in Q_MEASURES:
            v, reps = float(r[k]["value"]), np.asarray(r[k]["reps"], np.float64)
            if k == "calib":
                v, reps = abs(v), np.abs(reps)
            out[f"q.{s}.{k}"] = (v, reps)
    return out


def train_step_of(meta: dict) -> int | None:
    s = meta.get("train_step")
    if s is not None:
        return int(s)
    m = re.fullmatch(r"ckpt-(\d+)", Path(str(meta.get("checkpoint", ""))).name)
    return int(m.group(1)) if m else None


def gate_layout(meta: dict) -> tuple:
    cfg = meta.get("cfg", {})
    return cfg.get("lanes"), cfg.get("steps")


def check_gate(meta: dict, where, kind: str, update: int | None = None, digest: str | None = None, data_tag: str | None = None,
               layout: tuple | None = None) -> None:
    data = str(meta.get("data", ""))
    if not data.startswith(GATE_VAL_LIST):
        raise ValueError(f"{where}: gate pass over {meta.get('data')!r}, short compare judges on the fixed validation subset only "
                         "(gate run --val-list <common.val_list>, K521; --list can hold test games, K234)")
    if data_tag is not None and data != data_tag:
        raise ValueError(f"{where}: gate pass over {data}, not the validation subset of common.val_list {data_tag} (every cell on the same list, K521)")
    if int(meta.get("starts", 0)) > 0 and meta.get("starts_data") != data:
        raise ValueError(f"{where}: start points drawn on {meta.get('starts_data') or 'no recorded list'}, the pass measures {data}: "
                         "gate starts --val-list <common.val_list>, then gate run again (K521)")
    cfg = meta.get("cfg", {})
    for k, v in GATE_NEEDS[kind].items():
        if cfg.get(k) != v:
            raise ValueError(f"{where}: {kind} needs {k} = {v!r}, the pass has {cfg.get(k)!r}")
    if layout is not None and gate_layout(meta) != tuple(layout):
        raise ValueError(f"{where}: gate pass with lanes, T = {gate_layout(meta)}, the other passes {tuple(layout)}: belief samples follow the window "
                         "(cond_seed), so every pass needs the same --lanes and --steps")
    if update is not None and train_step_of(meta) != update:
        raise ValueError(f"{where}: {kind} measured checkpoint update {train_step_of(meta)}, expected {update} (K497 same point)")
    if digest is not None:
        from uranium import train

        tc = meta.get("train_config")
        if tc is None:
            raise ValueError(f"{where}: the gate pass does not record the checkpoint config: run gate again with this code (K503)")
        if train.config_digest(tc, meta.get("train_net") or {}) != digest:
            raise ValueError(f"{where}: the checkpoint was trained with another config than the combo config now (K503): train and measure the combo again")


def verdict(d: float, noise: float) -> str:
    if not (math.isfinite(d) and math.isfinite(noise)):
        return "unknown"
    return WORSE if d > noise else BETTER if d < -noise else WITHIN


def judge(cell: dict, b1: dict, b2: dict, keys) -> dict:
    out = {}
    for k in keys:
        if k not in cell or k not in b1 or k not in b2:
            continue
        v, reps = cell[k]
        base = 0.5 * (b1[k][0] + b2[k][0])
        noise = abs(b1[k][0] - b2[k][0])
        d = v - base
        dr = reps - 0.5 * (b1[k][1] + b2[k][1])
        dr = dr[np.isfinite(dr)]
        lo, hi = (float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))) if len(dr) else (float("nan"), float("nan"))
        out[k] = {"value": v, "base": base, "diff": d, "noise": noise, "verdict": verdict(d, noise), "boot_lo": lo, "boot_hi": hi,
                  "boot_excludes_0": bool(lo > 0 or hi < 0) if math.isfinite(lo) else None}
    return out


def quality_verdict(jq: dict | None) -> str:
    vs = [r["verdict"] for r in (jq or {}).values()]
    if not vs or "unknown" in vs:
        return "unknown"
    if WORSE in vs and BETTER not in vs:
        return WORSE
    if BETTER in vs and WORSE not in vs:
        return BETTER
    return WITHIN


def belief_verdicts(j: dict, quality: str | None, keys=MAIN) -> dict:
    vs = {k: j[k]["verdict"] for k in keys if k in j}
    if quality is not None and vs.get("belief") == WITHIN:
        vs["belief"] = quality
    return vs


def x_ok(j: dict, x: bool) -> bool | None:
    if not x:
        return True
    v = j.get("latent", {}).get("verdict")
    if v is None or v == "unknown":
        return None
    return v != WORSE


def adopt_rule(j: dict, tie: str, keys=MAIN, quality: str | None = None, x: bool = False) -> bool | None:
    vs = list(belief_verdicts(j, quality, keys).values())
    if len(vs) != len(keys) or "unknown" in vs:
        return None
    xo = x_ok(j, x)
    if WORSE in vs or xo is False:
        return False
    if xo is None:
        return None
    return BETTER in vs or tie == TIE_ADOPT


def mix_rule(j_truth: dict, j_sample: dict, x: bool = False) -> bool | None:
    s = j_sample.get("explicit", {}).get("verdict")
    vs = [j_truth[k]["verdict"] for k in MAIN if k in j_truth]
    if s is None or len(vs) != len(MAIN) or "unknown" in vs + [s]:
        return None
    xo = x_ok(j_truth, x)
    if WORSE in vs or xo is False:
        return False
    if xo is None:
        return None
    return s == BETTER


def mid_stop(j: dict) -> bool | None:
    vs = [j[k]["verdict"] for k in MAIN if k in j]
    if len(vs) != len(MAIN) or "unknown" in vs:
        return None
    return all(v == WORSE for v in vs)


def read_log(path: Path) -> dict[int, dict]:
    out: dict = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if "update" in r:
                out[int(r["update"])] = r
    return out


def log_stats(path: Path, lanes: int, t: int, warmup: int) -> dict:
    rows = read_log(path)
    times = [r["update_s"] for u, r in sorted(rows.items()) if u > warmup and "grad_terms" not in r and r.get("update_s") is not None]
    mem = [r["max_alloc_gib"] for r in rows.values() if r.get("max_alloc_gib") is not None and "grad_terms" not in r]
    res = [r["max_reserved_gib"] for r in rows.values() if r.get("max_reserved_gib") is not None and "grad_terms" not in r]
    return {"updates": max(rows) if rows else 0, "ms_per_step": float(np.median(times)) * 1000.0 / (lanes * t) if times else None,
            "max_alloc_gib": max(mem) if mem else None, "max_reserved_gib": max(res) if res else None,
            "skipped": sum(1 for r in rows.values() if r.get("skipped"))}


def gate_meta(path: Path) -> dict | None:
    from uranium.diag.gate import measure as gm

    p = Path(path) / gm.STATE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _open_run(path: Path, kind: str, update: int | None = None, digest: str | None = None, data_tag: str | None = None,
              layout: tuple | None = None):
    from uranium.diag.gate import report as gr

    meta = gate_meta(path)
    if meta is None:
        return None
    check_gate(meta, path, kind, update, digest, data_tag, layout)
    if not meta.get("done"):
        return None
    return gr.Run(path)


class Results:
    def __init__(self, root: Path, n_boot: int, seed: int, data_tag: str | None = None):
        from uranium.diag.gate import stats as gs

        self.root = Path(root)
        self.n_boot, self.seed = n_boot, seed
        self.data_tag = data_tag
        self.layout = None
        self.w = None
        self.keys = None
        self.starts = None
        self.expect: dict = {}
        self.expect_digest: dict = {}
        self.cache: dict = {}
        self.runs: dict = {}
        self.gs = gs

    def run(self, name: str, kind: str):
        key = (name, kind)
        if key not in self.runs:
            path = self.root / name / kind
            if self.layout is None:
                meta = gate_meta(path)
                self.layout = gate_layout(meta) if meta is not None else None
            run = _open_run(path, kind, self.expect.get(name, {}).get(kind), self.expect_digest.get(name), self.data_tag, self.layout)
            if run is not None:
                if self.keys is None:
                    self.keys = run.keys()
                    self.w = self.gs.boot_weights(len(run.units), self.n_boot, self.seed)
                elif run.keys() != self.keys:
                    raise ValueError(f"{self.root / name / kind}: validation units differ from the other cells (same fixed set needed, K203)")
            self.runs[key] = run
        return self.runs[key]

    def metrics(self, name: str, kind: str) -> dict | None:
        key = (name, kind)
        if key not in self.cache:
            run = self.run(name, kind)
            self.cache[key] = None if run is None else run_metrics(run, self.w)
        return self.cache[key]

    def quality(self, name: str) -> dict | None:
        key = (name, "quality")
        if key not in self.cache:
            run = self.run(name, GATE_END)
            q = None
            if run is not None and int(run.meta.get("starts", 0)) > 0:
                sha = run.meta.get("starts_sha256")
                if self.starts is None:
                    self.starts = sha
                elif sha != self.starts:
                    raise ValueError(f"{self.root / name / GATE_END}: start points differ from the other cells (same --starts file needed, ①-9)")
                q = quality_metrics(run, self.w) or None
            self.cache[key] = q
        return self.cache[key]


def config_digest_of(path: Path, seed: int | None = None) -> str:
    from uranium import train

    cfg, _, net = train.load_config(path)
    d = asdict(cfg)
    if seed is not None:
        d["seed"] = seed
    return train.config_digest(d, net)


def judge_cell(res: Results, plan: Plan, name: str, kind: str) -> dict | None:
    b = [res.metrics(x, kind) for x in plan.base]
    c = res.metrics(name, kind)
    if c is None or b[0] is None or b[1] is None:
        return None
    return judge(c, b[0], b[1], MAIN + AUX)


def judge_quality(res: Results, plan: Plan, name: str) -> dict | None:
    b = [res.quality(x) for x in plan.base]
    c = res.quality(name)
    if c is None or b[0] is None or b[1] is None:
        return None
    return judge(c, b[0], b[1], tuple(f"q.{s}.{k}" for s in Q_SETS for k in Q_MEASURES))


def mid_main(a) -> int:
    from uranium.diag.gate import report as gr
    from uranium.diag.gate import stats as gs

    tag = val_list_tag(load_plan(a.cells), a.data_root)
    paths = (a.base[0], a.base[1], a.cell)
    metas = [json.loads((Path(p) / gr.gm.STATE).read_text(encoding="utf-8")) for p in paths]
    for p, m in zip(paths, metas):
        check_gate(m, p, GATE_MID, a.update, data_tag=tag, layout=gate_layout(metas[0]))
    runs = [gr.Run(p) for p in paths]
    steps = {train_step_of(r.meta) for r in runs}
    if len(steps) != 1 or None in steps:
        raise ValueError(f"mid stop: the three gate passes must measure checkpoints at the same update (K497), got {sorted(steps, key=str)}")
    if not (runs[0].keys() == runs[1].keys() == runs[2].keys()):
        raise ValueError("mid stop: the three gate passes must cover the same validation units")
    w = gs.boot_weights(len(runs[0].units), a.boot, a.seed)
    m = [run_metrics(r, w) for r in runs]
    j = judge(m[2], m[0], m[1], MAIN)
    out = {"metrics": j, "stop": mid_stop(j), "update": steps.pop()}
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


def _cell_sizes(cfg_path: Path, plan: Plan | None = None) -> dict:
    from uranium import train

    cfg, _, net = train.load_config(cfg_path)
    out = {"lanes": cfg.lanes, "T": cfg.steps, "segment": cfg.segment, "warmup": cfg.warmup, "net": net}
    if plan is not None:
        end = updates_for(plan.steps, cfg.lanes, cfg.steps)
        out["expect"] = {GATE_MID: updates_for(plan.mid_steps, cfg.lanes, cfg.steps), GATE_END: end, GATE_SAMPLE: end}
    return out


def _score(j: dict | None, keys) -> float:
    if not j or any(k not in j for k in keys):
        return math.nan
    tot = 0.0
    for k in keys:
        d, n = j[k]["diff"], j[k]["noise"]
        tot += d / n if n > 0 else (math.copysign(math.inf, d) if d else 0.0)
    return tot


def combo_score(row: dict) -> float:
    s2 = row.get("seed2") or {}
    if row["axis"] == "mix":
        parts = [_score(row.get("sample"), ("explicit",)), _score(s2.get("sample"), ("explicit",))]
    else:
        parts = [_score(row.get("end"), MAIN), _score(s2.get("end"), MAIN)]
    return sum(parts) / len(parts)


def combo_cells(rows: list) -> dict | None:
    if not rows:
        return None
    by_axis: dict = {}
    for r in rows:
        by_axis.setdefault(r["axis"], []).append(r)
    best, scores, dropped = {}, {}, []
    for axis in AXES:
        rs = by_axis.get(axis, [])
        if not rs:
            continue
        for r in rs:
            scores[r["cell"]] = combo_score(r)
        ranked = sorted(rs, key=lambda r: (math.isnan(scores[r["cell"]]), 0.0 if math.isnan(scores[r["cell"]]) else scores[r["cell"]]))
        best[axis] = ranked[0]["cell"]
        dropped += [r["cell"] for r in ranked[1:]]
    return {"cells": list(best.values()), "best": best, "scores": scores, "dropped": dropped, "run": len(best) > 1}


def build_table(plan: Plan, cfg_root: Path, res: Results, k480_changed: bool | None = None, extra: dict | None = None) -> dict:
    extra = extra or {}
    cells = sorted(plan.cells, key=lambda c: c.order)
    by = plan.by_name()
    base_sizes = _cell_sizes(cfg_root / by[plan.base[0]].config)
    for c in cells:
        e = _cell_sizes(cfg_root / c.config, plan)["expect"]
        res.expect[c.name] = e
        res.expect.setdefault(c.name + SEED2, e)
    rows, due, adopted = [], [], []
    verdicts: dict = {}

    def quality_of(name: str, belief: bool) -> tuple[dict | None, str | None]:
        if not belief:
            return None, None
        jq = judge_quality(res, plan, name)
        return jq, quality_verdict(jq)

    def cell_row(c: Cell, belief: bool) -> dict:
        sizes = _cell_sizes(cfg_root / c.config)
        row = {"cell": c.name, "axis": c.axis, "config": c.config, "when": c.when, "after": c.after, "tie": c.tie, "same_encoder": c.same_encoder,
               "lanes": sizes["lanes"], "T": sizes["T"], "segment": sizes["segment"], "note": c.note, **extra.get(c.name, {})}
        log = res.root / c.name / TRAIN_LOG
        if log.exists():
            row["train"] = log_stats(log, sizes["lanes"], sizes["T"], sizes["warmup"])
        if c.axis in ("encoder", COMBO) and (sizes["segment"], sizes["lanes"], sizes["T"]) != (base_sizes["segment"], base_sizes["lanes"], base_sizes["T"]):
            row["unroll_change"] = {"segment": [base_sizes["segment"], sizes["segment"]], "lanes": [base_sizes["lanes"], sizes["lanes"]],
                                    "T": [base_sizes["T"], sizes["T"]]}
        if c.axis == "base":
            for kind in (GATE_END, GATE_MID, GATE_SAMPLE):
                m = res.metrics(c.name, kind)
                if m is not None:
                    row[kind] = {k: v[0] for k, v in m.items()}
            q = res.quality(c.name)
            if q is not None:
                row["quality"] = {k: v[0] for k, v in q.items()}
            return row
        x = c.same_encoder
        mix = c.axis == "mix"
        j_end = judge_cell(res, plan, c.name, GATE_END)
        j_mid = judge_cell(res, plan, c.name, GATE_MID)
        if j_mid is not None:
            row["mid"] = {"judge": j_mid, "stop": mid_stop(j_mid)}
        if j_end is not None:
            if not x:
                j_end.pop("latent", None)
            row["end"] = j_end
        if mix:
            j_s = judge_cell(res, plan, c.name, GATE_SAMPLE)
            if j_s is not None:
                row["sample"] = j_s
            ok = mix_rule(j_end, j_s, x) if (j_end is not None and j_s is not None) else None
            row["outside_noise"] = None if j_s is None else j_s.get("explicit", {}).get("verdict") in (WORSE, BETTER)
        else:
            jq, qv = quality_of(c.name, belief)
            if belief:
                row["quality"] = {"judge": jq, "verdict": qv}
            ok = adopt_rule(j_end, c.tie, MAIN, qv, x) if j_end is not None else None
        if row.get("mid", {}).get("stop"):
            ok = False
        row["adopt_seed1"] = ok
        s2 = c.name + SEED2
        if ok:
            j2 = judge_cell(res, plan, s2, GATE_END)
            if j2 is not None:
                if not x:
                    j2.pop("latent", None)
                j2s = judge_cell(res, plan, s2, GATE_SAMPLE) if mix else None
                jq2, qv2 = quality_of(s2, belief)
                ok2 = (mix_rule(j2, j2s, x) if j2s is not None else None) if mix else adopt_rule(j2, c.tie, MAIN, qv2, x)
                row["seed2"] = {"end": j2, "adopt": ok2}
                if j2s is not None:
                    row["seed2"]["sample"] = j2s
                if belief:
                    row["seed2"]["quality"] = {"judge": jq2, "verdict": qv2}
                row["adopt"] = bool(ok and ok2) if ok2 is not None else None
            else:
                row["adopt"] = None
                due.append({"cell": s2, "why": f"{c.name} passed with seed 1: seed rerun (K262)", "derive": {"from": c.config, "seed": 2}})
        else:
            row["adopt"] = ok
        return row

    for c in cells:
        row = cell_row(c, c.axis in BELIEF_AXES)
        rows.append(row)
        if c.axis == "base":
            continue
        if row["adopt"]:
            adopted.append(row)
        verdicts[c.name] = row
    ran = {c.name for c in cells if res.metrics(c.name, GATE_END) is not None or verdicts.get(c.name, {}).get("mid", {}).get("stop")}
    for c in cells:
        if c.name in ran or c.axis == "base":
            continue
        if c.when == "always":
            due.append({"cell": c.name, "why": "planned"})
        elif c.when == "if_adopted" and verdicts.get(c.after, {}).get("adopt_seed1"):
            due.append({"cell": c.name, "why": f"{c.after} better than base (K495)"})
        elif c.when == "if_outside_noise" and verdicts.get(c.after, {}).get("outside_noise"):
            due.append({"cell": c.name, "why": f"{c.after} sample-condition loss outside the noise width (K496)"})
        elif c.when == "if_k480_changed" and k480_changed:
            due.append({"cell": c.name, "why": "K480 re-decision changed the term scaling (K495)"})
    if k480_changed:
        due.append({"cell": "base_new_s1, base_new_s2", "why": "K480 re-decision changed the term scaling: base again with seeds 1 and 2 (K498)"})
    combo = combo_cells(adopted)
    if combo is not None and combo["run"]:
        parts = [by[n] for n in combo["cells"]]
        path = res.root / COMBO / COMBO_CONFIG
        want, _ = merge_configs(cfg_root / by[plan.base[0]].config, [cfg_root / p.config for p in parts])
        undecided = {r["cell"] for r in rows if r["axis"] != "base" and r["cell"] in ran and r.get("adopt") is None}
        combo["waiting"] = sorted({d["cell"] for d in due} | undecided)
        mark = len(due)
        if path.exists():
            if _flat(_read_toml(path)) != want:
                raise ValueError(f"{path}: not the combo of the current winners {combo['cells']} (compare combine --table again)")
            cc = Cell(COMBO, str(path.resolve()), COMBO, max(c.order for c in cells) + 1, same_encoder=all(p.same_encoder for p in parts), note="+".join(combo["cells"]))
            e = _cell_sizes(path, plan)["expect"]
            res.expect[COMBO] = e
            res.expect.setdefault(COMBO + SEED2, e)
            res.expect_digest[COMBO] = config_digest_of(path)
            res.expect_digest[COMBO + SEED2] = config_digest_of(path, seed=2)
            row = cell_row(cc, any(p.axis in BELIEF_AXES for p in parts))
            row["combo_of"] = combo["cells"]
            rows.append(row)
            combo["adopt"] = row["adopt"]
            if res.metrics(COMBO, GATE_END) is None and not row.get("mid", {}).get("stop"):
                due.append({"cell": COMBO, "why": f"combo of {combo['cells']} (K503)"})
        else:
            due.append({"cell": COMBO, "why": f"combo of {combo['cells']}: write its config with compare combine --table (K503)",
                        "combine": {"base": by[plan.base[0]].config, "cells": [p.config for p in parts], "out": str(path)}})
        if combo["waiting"]:
            del due[mark:]
    return {"rows": rows, "due": due, "adopted": [r["cell"] for r in adopted], "combo": combo,
            "rule": {"main": list(MAIN), "x_loss": X_RULE, "noise": "|base seed 1 - base seed 2|",
                     "adopt": "no main metric worse than noise and one better (K203); tie=adopt cells also when all within (K205, K206)",
                     "belief_quality": "belief axes: belief NLL within noise -> sample quality (①-9, m 32, human and public bot, |calib|, CRPS, Brier) decides (K205, K259, 036 §2)", "quality_merge": QUALITY_RULE,
                     "mix": "sample-condition explicit loss better than noise and truth-condition main metrics not worse (K260, K496)",
                     "combo": COMBO_RULE, "mid_stop": "at the mid checkpoint both main metrics worse than noise (K497)", "boot": f"{res.n_boot} unit bootstrap 95% (K262)"}}


def _fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}" if math.isfinite(x) else "nan"
    return str(x)


def _cellv(j: dict | None, k: str) -> str:
    if not j or k not in j:
        return ""
    r = j[k]
    return f"{_fmt(r['value'])} ({r['diff']:+.4f} / {r['noise']:.4f} {r['verdict']}, CI {r['boot_lo']:+.4f}~{r['boot_hi']:+.4f})"


def markdown(t: dict) -> str:
    head = ["칸", "축", "명시 정답 손실", "belief NLL", "x 손실(같은 인코더)", "게임 값", "사건", "승패", "복원", "ms/step", "최대 할당 GiB", "레인·T·구간",
            "중간 멈춤", "판정 seed 1", "판정"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in t["rows"]:
        tr = r.get("train", {})
        if r["axis"] == "base":
            e = r.get(GATE_END, {})
            vals = [_fmt(e.get(k)) for k in ("explicit", "belief", "latent", "game_values", "event", "outcome", "recon")]
            mid = ""
            adopt1 = adopt = "기준"
        else:
            j = r.get("end")
            vals = [_cellv(j, k) for k in ("explicit", "belief", "latent", "game_values", "event", "outcome", "recon")]
            mid = "" if "mid" not in r else ("멈춤" if r["mid"]["stop"] else "계속")
            adopt1 = {True: "채택 후보", False: "기각", None: "대기"}[r.get("adopt_seed1")]
            adopt = {True: "채택", False: "기각", None: "대기"}[r.get("adopt")]
        lines.append("| " + " | ".join([r["cell"], r["axis"], *vals, _fmt(tr.get("ms_per_step"), 3), _fmt(tr.get("max_alloc_gib"), 2),
                                          f"{r['lanes']}·{r['T']}·{r['segment']}", mid, adopt1, adopt]) + " |")
    out = "\n".join(lines) + "\n"
    if any(r["axis"] == "mix" and "sample" in r for r in t["rows"]):
        out += "\n| 표본 섞기 칸 | 표본 조건 명시 정답 손실 | 정답 조건 명시 정답 손실 | 정답 조건 belief NLL |\n|---|---|---|---|\n"
        for r in t["rows"]:
            if r["axis"] == "mix" and "sample" in r:
                out += f"| {r['cell']} | {_cellv(r['sample'], 'explicit')} | {_cellv(r.get('end'), 'explicit')} | {_cellv(r.get('end'), 'belief')} |\n"
    qrows = [r for r in t["rows"] if "quality" in r and r["axis"] != "base"]
    if qrows:
        qkeys = [f"q.{s}.{k}" for s in Q_SETS for k in Q_MEASURES]
        out += ("\n| belief 축 칸 | belief NLL 판정 | 표본 품질 판정(①-9, K501) | " + " | ".join(qkeys) + " |\n|" + "---|" * (3 + len(qkeys)) + "\n")
        for r in qrows:
            q = r["quality"]
            nll = (r.get("end") or {}).get("belief", {}).get("verdict", "")
            out += f"| {r['cell']} | {nll} | {q['verdict'] if q['judge'] is not None else '①-9 없음'} | " + " | ".join(_cellv(q["judge"], k) for k in qkeys) + " |\n"
    ch = [r for r in t["rows"] if "unroll_change" in r]
    if ch:
        out += "\n| 인코더 칸 펼침 변화(K204) | 구간 | 레인 | T |\n|---|---|---|---|\n"
        for r in ch:
            u = r["unroll_change"]
            out += f"| {r['cell']} | {u['segment'][0]} → {u['segment'][1]} | {u['lanes'][0]} → {u['lanes'][1]} | {u['T'][0]} → {u['T'][1]} |\n"
    if t["due"]:
        out += "\n다음 칸:\n" + "".join(f"- {d['cell']}: {d['why']}\n" for d in t["due"])
    if t["combo"]:
        c = t["combo"]
        best = ", ".join(f"{a} {n} ({_fmt(c['scores'][n], 2)})" for a, n in c["best"].items())
        rest = ", ".join(f"{n} ({_fmt(c['scores'][n], 2)})" for n in c["dropped"])
        head = f"조합 칸(K503): {' + '.join(c['cells'])}" if c["run"] else "조합 칸(K503): 없음(승자 항목 하나)"
        out += (f"\n{head}\n- 항목별 최선: {best}" + (f"\n- 뺀 승자: {rest}" if rest else "")
                + "\n- 최선 = seed 1·2 평균 Σ(차 ÷ 잡음 폭), 낮을수록 좋음, 같으면 앞 칸(K517 코디네이터 해석)\n"
                + (f"- 대기: 남은 칸 {', '.join(c['waiting'])} 끝난 뒤 조합 칸\n" if c.get("waiting") else ""))
    return out


def table_main(a) -> int:
    plan = load_plan(a.cells)
    res = Results(a.root, a.boot, a.seed, val_list_tag(plan, a.data_root))
    extra = json.loads(a.extra.read_text(encoding="utf-8")) if a.extra else None
    k480 = {"changed": True, "same": False, "unknown": None}[a.k480]
    t = build_table(plan, a.cfg_root, res, k480, extra)
    text = json.dumps(t, indent=1, default=float)
    if a.out_json:
        a.out_json.write_text(text, encoding="utf-8")
    md = markdown(t)
    if a.out_md:
        a.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


def check_main(a) -> int:
    plan = load_plan(a.cells)
    out = check_plan(plan, a.cfg_root)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 1 if any(v["problems"] for v in out.values()) else 0


def subset_main(a) -> int:
    from uranium import train
    from uranium.shard import loader as ld
    from uranium.shard import split
    from uranium.shard.hashlist import write_hash_list
    from uranium.step import STEP_FRAMES
    from uranium.storage.config import StorageConfig

    root = a.data_root or StorageConfig.from_env().shared
    folders = [Path(p) for p in a.folders] if a.folders else train.data_folders(train.DataCfg(**({"root": a.shard_root} if a.shard_root else {})), root)
    rules = split.load_rules(root)
    every = ld.catalog(folders)
    if a.share == split.VAL:
        items = split.select(every, rules)[split.VAL]
    else:
        items = [it for it in every if split.share(it.meta, rules) == split.TRAIN]
    units, rep = draw_subset(subset_units(items, a.step_frames or STEP_FRAMES), a.steps, a.seed, a.share)
    extra = {"share": a.share}
    if a.share == split.VAL:
        from uranium.diag.gate import round_eval

        extra["data"] = round_eval.fixed_val_items(every, rules, frozenset(units))[1]
    out = a.out if a.out.is_absolute() else root / a.out
    if out.exists() and not a.force:
        raise FileExistsError(f"{out} exists: the subset is fixed once (K203, K521), --force to replace")
    write_hash_list(out, units)
    print(json.dumps({"out": str(out), **extra, **rep}, indent=1))
    return 0


def weight_diff(a_dir: Path, b_dir: Path) -> dict:
    from safetensors.numpy import load_file

    from uranium import train

    a, b = load_file(str(Path(a_dir) / train.MODEL)), load_file(str(Path(b_dir) / train.MODEL))
    if set(a) != set(b):
        raise ValueError("checkpoints hold different tensors")
    num = den = 0.0
    worst = (0.0, "")
    for k in sorted(a):
        x, y = a[k].astype(np.float64), b[k].astype(np.float64)
        d = float(((x - y) ** 2).sum())
        n = float((x ** 2).sum())
        num += d
        den += n
        rel = math.sqrt(d / n) if n > 0 else math.sqrt(d)
        if rel > worst[0]:
            worst = (rel, k)
    return {"relative_l2": math.sqrt(num / den) if den > 0 else 0.0, "worst_tensor": worst[1], "worst_relative_l2": worst[0], "bit_equal": num == 0.0}


def resume_check(cut: Path, ref: Path, noise: tuple[Path, Path] | None, upto: int | None = None, keys=("loss", "wm", "belief", "recon")) -> dict:
    a, b = read_log(cut), read_log(ref)
    common = sorted(set(a) & set(b))
    if upto is not None:
        common = [u for u in common if u <= upto]
    if not common:
        raise ValueError("no common updates")
    want = list(range(1, common[-1] + 1))
    if common != want:
        raise ValueError(f"updates missing in one log: {sorted(set(want) - set(common))[:5]}")
    z = None
    if noise is not None:
        n1, n2 = read_log(noise[0]), read_log(noise[1])
        if not all(u in n1 and u in n2 for u in common):
            raise ValueError("noise logs do not cover the compared updates")
        z = (n1, n2)
    out = {"updates": len(common)}
    ok = True
    for k in keys:
        d = [abs(a[u][k] - b[u][k]) for u in common if a[u].get(k) is not None and b[u].get(k) is not None]
        if not d:
            continue
        row = {"mean_diff": sum(d) / len(d), "max_diff": max(d), "bit_equal": max(d) == 0.0}
        if z is not None:
            zz = [abs(z[0][u][k] - z[1][u][k]) for u in common if z[0][u].get(k) is not None and z[1][u].get(k) is not None]
            row["noise_mean"] = sum(zz) / len(zz) if zz else float("nan")
            row["within"] = row["mean_diff"] <= row["noise_mean"]
            ok = ok and row["within"]
        out[k] = row
    if z is not None:
        out["within"] = ok
    return out


def resume_main(a) -> int:
    out = resume_check(a.cut, a.ref, tuple(a.noise) if a.noise else None, a.upto)
    if a.ckpt:
        out["weights"] = weight_diff(a.ckpt[0], a.ckpt[1])
    if a.floor:
        out["weights_floor"] = weight_diff(a.floor[0], a.floor[1])
    out["rule"] = RESUME_RULE
    print(json.dumps(out, indent=1))
    return 0 if out.get("within", True) else 1


def derive_main(a) -> int:
    derive(a.src, a.out, a.seed)
    print(a.out)
    return 0


def table_combo(path: Path, cfg_root: Path) -> list[Path]:
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    c = t.get("combo")
    if not c or not c.get("run"):
        raise ValueError(f"{path}: no combo (winners on fewer than two axes, K503)")
    conf = {r["cell"]: r["config"] for r in t["rows"]}
    return [cfg_root / conf[n] for n in c["cells"]]


def combine_main(a) -> int:
    cells = table_combo(a.table, a.cfg_root) if a.table else a.cells
    took = combine(a.base, cells, a.out)
    print(json.dumps({"out": str(a.out), "cells": [str(c) for c in cells], "changes": took}, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    from uranium.diag.gate import stats as gs

    p = argparse.ArgumentParser(prog="python -m uranium compare", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check", help="cell configs against the run table rules (K203, K261, K323, K497)")
    s.add_argument("--cells", type=Path, default=CELLS)
    s.add_argument("--cfg-root", type=Path, default=Path("."))
    s.set_defaults(fn=check_main)

    s = sub.add_parser("subset", help="draw a fixed subset once, whole games per source in step proportion: train share for the cells (K175, K203), validation share for the gate passes (K521)")
    s.add_argument("--share", choices=SHARES, default="train", help="val: the list for gate run --val-list and common.val_list, its data tag printed (K521)")
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", type=Path, required=True, help="hash list, relative paths under the shared root")
    s.add_argument("--data-root", type=Path)
    s.add_argument("--shard-root")
    s.add_argument("--folders", nargs="*")
    s.add_argument("--step-frames", type=int, default=0)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=subset_main)

    s = sub.add_parser("mid", help="mid-run stop at the 5M step checkpoint (K497)")
    s.add_argument("--base", type=Path, nargs=2, required=True, help="gate passes of the two base seeds at the same update")
    s.add_argument("--cell", type=Path, required=True)
    s.add_argument("--update", type=int, help="checkpoint update all three passes must have measured (default: only the same update)")
    s.add_argument("--cells", type=Path, default=CELLS, help="its common.val_list: the validation subset all passes must use (K521)")
    s.add_argument("--data-root", type=Path, help="root of a relative common.val_list (default: the shared folder)")
    s.add_argument("--boot", type=int, default=gs.BOOT)
    s.add_argument("--seed", type=int, default=gs.BOOT_SEED)
    s.add_argument("--out", type=Path)
    s.set_defaults(fn=mid_main)

    s = sub.add_parser("table", help="judgement table: <root>/<cell>/{gate_mid,gate_end,gate_end_sample,train.jsonl}")
    s.add_argument("--cells", type=Path, default=CELLS)
    s.add_argument("--cfg-root", type=Path, default=Path("."))
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--data-root", type=Path, help="root of a relative common.val_list (default: the shared folder)")
    s.add_argument("--k480", choices=("changed", "same", "unknown"), default="unknown")
    s.add_argument("--extra", type=Path, help="JSON {cell: {column: value}}, e.g. bc250 belief sample latency (K226)")
    s.add_argument("--boot", type=int, default=gs.BOOT)
    s.add_argument("--seed", type=int, default=gs.BOOT_SEED)
    s.add_argument("--out-json", type=Path)
    s.add_argument("--out-md", type=Path)
    s.set_defaults(fn=table_main)

    s = sub.add_parser("resume", help="killed-and-resumed cell vs uninterrupted run: loss curves and weights (D33, 032-R19)")
    s.add_argument("--cut", type=Path, required=True, help="--log of the killed and resumed run (later lines win)")
    s.add_argument("--ref", type=Path, required=True, help="--log of the uninterrupted run")
    s.add_argument("--noise", type=Path, nargs=2, help="--log of base seed 1 and seed 2: the noise band")
    s.add_argument("--upto", type=int)
    s.add_argument("--ckpt", type=Path, nargs=2, help="checkpoints of the two runs at the same update")
    s.add_argument("--floor", type=Path, nargs=2, help="checkpoints of the two runs at an update before the kill (nondeterminism floor)")
    s.set_defaults(fn=resume_main)

    s = sub.add_parser("derive", help="same cell config with another seed (K262 rerun)")
    s.add_argument("--src", type=Path, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(fn=derive_main)

    s = sub.add_parser("combine", help="base config + the changes of winner cells: from the table, one best winner per axis (K263, K503)")
    s.add_argument("--base", type=Path, required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--table", type=Path, help="table JSON of compare table: its combo cells")
    g.add_argument("--cells", type=Path, nargs="+")
    s.add_argument("--cfg-root", type=Path, default=Path("."))
    s.add_argument("--out", type=Path, required=True, help="<root>/combo/config.toml for compare table")
    s.set_defaults(fn=combine_main)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
