"""Stage 2 short compare cells (041-R37, K549, K550): fixed train subsets per cell kind, BC validation subset, cell config checks, judgement table and combo config."""

import argparse
import json
import math
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from uranium.diag import compare as c1

CELLS = Path("config/compare2/cells.toml")
GATE_END = "gate_end"
STAGE1 = "stage1"
TRAIN_LOG = "train.jsonl"
KINDS = ("bc", "mix", "round")
BASE = "base"
AXES = (BASE, "world", "teacher_share", "race_share", "round_share")
AXIS_KEYS = {BASE: (), "world": ("stage2.world",), "teacher_share": ("stage2.teacher_share",), "race_share": ("stage2.race_share",),
             "round_share": ("stage2.round_share", "stage2.dagger_shards")}
AXIS_KIND = {"world": "bc", "teacher_share": "mix", "race_share": "mix", "round_share": "round"}
COMBO_AXES = ("teacher_share", "race_share")
MIX_KINDS = ("mix", "round")
MIX_WAIT = "mix cells"
NOT_JUDGED = ("train.grad_terms_every",)
KEPT = ("explicit", "belief")
SHOWN = ("explicit_all", "recon", "game_values", "event", "outcome")
BC = "BC"
COMBO = "combo"
COMBO_CONFIG = "config.toml"
SUBSETS = ("bc", "mix", "val")
MIX_GROW = 1.05
WAIT_WORLD = ("waits for the weight winner: after the weight cells, set common.mix_world and [stage2] world of every mix and round cell "
              "to the [stage2] world of the weight winner, then train them (041-R37)")
KEPT_RULE = ("world model (explicit label loss without the outcome term, K534) and belief NLL kept against the stage 1 end checkpoint: "
             "paired game bootstrap 95% interval of cell - stage 1 not above 0 (better counts as kept; 041-R37, user confirmed 2026-12-15 K554)")
WIN_RULE = ("per item the candidates are its cells (weight cells) or its cells + the ratio base cell; the winner is the lowest BC validation NLL "
            "value among the kept cells with a verified stage 1 start (model hash); BC differences to the winner with their paired game "
            "bootstrap interval beside (041-R37, K260, K529)")
COMBO_RULE = ("winner values that differ from the ratio base cell merged into its config, one cell; candidates = combo + every mix cell, "
              "same rule (041-R37, K263)")


@dataclass
class Cell:
    name: str
    config: str
    kind: str
    axis: str
    order: int
    note: str = ""


@dataclass
class Plan:
    steps: int
    warmup_share: float
    lr: float
    sources: list
    teacher_sources: list
    bc_subset: str
    mix_subset: str
    val_list: str
    bc_base: str
    mix_base: str
    cells: list = field(default_factory=list)
    mix_world: float | None = None
    exclude: str = ""

    def by_name(self) -> dict:
        return {c.name: c for c in self.cells}

    def ref_of(self, cell: Cell) -> str:
        return self.bc_base if cell.kind == "bc" else self.mix_base

    def subset_of(self, kind: str) -> str:
        return self.bc_subset if kind == "bc" else self.mix_subset

    def human_sources(self) -> list:
        return [s for s in self.sources if s not in set(self.teacher_sources)]


def load_plan(path: Path) -> Plan:
    with open(path, "rb") as f:
        t = tomllib.load(f)
    unknown = set(t) - {"common", "cell"}
    if unknown:
        raise ValueError(f"{path}: unknown tables {sorted(unknown)}")
    c = dict(t["common"])
    cells = [Cell(**x) for x in t.get("cell", [])]
    names = [x.name for x in cells]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: cell names repeat")
    if STAGE1 in names or COMBO in names:
        raise ValueError(f"{path}: {STAGE1} and {COMBO} are reserved folder names")
    plan = Plan(int(c.pop("steps")), float(c.pop("warmup_share")), float(c.pop("lr")), list(c.pop("sources")), list(c.pop("teacher_sources")),
                str(c.pop("bc_subset")), str(c.pop("mix_subset")), str(c.pop("val_list")), str(c.pop("bc_base")), str(c.pop("mix_base")), cells)
    mw = c.pop("mix_world", None)
    plan.mix_world = None if mw is None else float(mw)
    plan.exclude = str(c.pop("exclude", ""))
    if c:
        raise ValueError(f"{path}: unknown keys {sorted(c)} in [common]")
    if not plan.val_list:
        raise ValueError(f"{path}: common.val_list missing: the BC validation subset every cell is measured on (K550)")
    if not set(plan.teacher_sources) <= set(plan.sources) or not plan.human_sources():
        raise ValueError(f"{path}: teacher_sources must be BC sources and leave a human source (041-R34)")
    by = plan.by_name()
    for x in cells:
        if x.kind not in KINDS:
            raise ValueError(f"{path}: cell {x.name}: kind {x.kind!r} not in {list(KINDS)}")
        if x.axis not in AXES:
            raise ValueError(f"{path}: cell {x.name}: axis {x.axis!r} not in {list(AXES)}")
        if x.axis == BASE and (x.name != plan.mix_base or x.kind != "mix"):
            raise ValueError(f"{path}: cell {x.name}: the only base cell is common.mix_base, a mix cell (teacher share 59.5%, CP4 race ratio, 041-R26)")
        if x.axis != BASE and AXIS_KIND[x.axis] != x.kind:
            raise ValueError(f"{path}: cell {x.name}: axis {x.axis} cells are {AXIS_KIND[x.axis]} cells (041-R37)")
    if plan.mix_base not in by or by[plan.mix_base].axis != BASE:
        raise ValueError(f"{path}: common.mix_base {plan.mix_base!r} must name the base cell")
    if plan.bc_base not in by or by[plan.bc_base].axis != "world":
        raise ValueError(f"{path}: common.bc_base {plan.bc_base!r} must name a weight cell (the config the other weight cells differ from)")
    return plan


def cell_updates(steps: int, lanes: int, t: int) -> int:
    return math.ceil(steps / (lanes * t))


def load_cell(path: Path):
    from uranium import train2

    return train2.load_config(path)


def effective(path: Path) -> dict:
    from uranium.model.config import NET_TABLES, InputDims, new_net_config

    cfg, data, net, s2 = load_cell(path)
    nc = new_net_config(net, InputDims())
    out = {f"train.{k}": v for k, v in asdict(cfg).items()}
    out.update({f"data.{k}": v for k, v in asdict(data).items()})
    out.update({f"stage2.{k}": v for k, v in asdict(s2).items()})
    for sec in NET_TABLES:
        out.update({f"net.{sec}.{k}": v for k, v in asdict(getattr(nc, sec)).items()})
    return out


def on_axis(axis: str, key: str) -> bool:
    return key in AXIS_KEYS[axis]


def check_cell_config(plan: Plan, cell: Cell, root: Path) -> list[str]:
    cfg, data, _, s2 = load_cell(root / cell.config)
    total = cell_updates(plan.steps, cfg.lanes, cfg.steps)
    bad = []
    if cfg.total != total:
        bad.append(f"total {cfg.total} != {total} updates ({plan.steps} steps / {cfg.lanes * cfg.steps}, 041-R37)")
    if cfg.warmup != round(plan.warmup_share * total):
        bad.append(f"warmup {cfg.warmup} != {round(plan.warmup_share * total)} ({plan.warmup_share:.0%} of {total}, 041-R37)")
    if cfg.lr != plan.lr:
        bad.append(f"lr {cfg.lr} != {plan.lr} (stage 1 cell schedule, 041-R37)")
    if cfg.decay_start >= 0:
        bad.append("decay_start set: short cells have no decay (041-R37)")
    if cfg.epochs:
        bad.append("epochs set: a cell ends at total updates (041-R37)")
    if data.subset != plan.subset_of(cell.kind):
        bad.append(f"[data] subset {data.subset!r}, the {cell.kind} cells train on {plan.subset_of(cell.kind)!r} (041-R37)")
    if data.exclude != plan.exclude:
        bad.append(f"[data] exclude {data.exclude!r} != common.exclude {plan.exclude!r}: every cell leaves out the same games (041-R37)")
    if sorted(data.sources) != sorted(plan.sources):
        bad.append(f"[data] sources {data.sources} != common.sources {plan.sources}")
    if sorted(s2.teacher_sources) != sorted(plan.teacher_sources):
        bad.append(f"[stage2] teacher_sources {s2.teacher_sources} != common.teacher_sources {plan.teacher_sources}")
    if cell.kind in MIX_KINDS and s2.teacher_share is None:
        bad.append("[stage2] teacher_share missing (041-R26)")
    if cell.kind in MIX_KINDS and plan.mix_world is not None and s2.world != plan.mix_world:
        bad.append(f"[stage2] world {s2.world} != common.mix_world {plan.mix_world}, the weight winner (041-R37)")
    if cell.kind == "round" and (s2.round_share is None or not s2.dagger_shards):
        bad.append("[stage2] round_share and dagger_shards needed by a round cell (041-R22 ④)")
    return bad


def check_plan(plan: Plan, root: Path) -> dict:
    out = {}
    refs = {k: effective(root / plan.by_name()[n].config) for k, n in (("bc", plan.bc_base), ("mix", plan.mix_base))}
    for c in plan.cells:
        bad = check_cell_config(plan, c, root)
        base = refs["bc" if c.kind == "bc" else "mix"]
        cur = effective(root / c.config)
        diff = {k: (base.get(k), cur.get(k)) for k in sorted(set(base) | set(cur)) if base.get(k) != cur.get(k)}
        judged = {k: v for k, v in diff.items() if k not in NOT_JUDGED and k != "data.subset"}
        if c.name != plan.ref_of(c):
            if not judged:
                bad.append(f"no change from {plan.ref_of(c)}")
            outside = sorted(k for k in judged if not on_axis(c.axis, k))
            if outside:
                bad.append(f"changes outside the {c.axis} axis against {plan.ref_of(c)}: {outside} (one item per cell, 041-R37)")
        out[c.name] = {"problems": bad, "changes": {k: list(v) for k, v in diff.items()}}
        if c.kind in MIX_KINDS and plan.mix_world is None:
            out[c.name]["waiting"] = WAIT_WORLD
    return out


def _gate_check(meta: dict, where, data_tag: str, layout: tuple | None, policy: bool, update: int | None) -> None:
    c1.check_gate(meta, where, c1.GATE_MID, update, None, data_tag, layout)
    if policy and not meta.get("cfg", {}).get("policy"):
        raise ValueError(f"{where}: a stage 2 cell pass needs the BC rows: gate run --policy (041-R37)")


def cell_digest(path: Path, kind: str, exclude: str = "") -> dict:
    from uranium import train, train2

    cfg, data, net, s2 = load_cell(path)
    return {"train": train.config_digest(asdict(cfg), net), "stage2": json.loads(json.dumps(train2.stage2_record(s2))), "sources": sorted(data.sources), "cell": kind,
            "exclude": exclude}


def gate_digest(meta: dict) -> dict:
    from uranium import train

    ts = meta.get("train_stage")
    if ts is None or meta.get("train_config") is None:
        raise ValueError("the gate pass does not record the checkpoint stage 2 config: run gate again with this code (041-R37)")
    return {"train": train.config_digest(meta["train_config"], meta.get("train_net") or {}), "stage2": ts.get("stage2"),
            "sources": sorted(ts.get("sources") or []), "cell": ts.get("cell"), "exclude": ts.get("exclude") or ""}


def run_metrics(run, w: np.ndarray) -> dict:
    from uranium.diag.gate import report as gr

    out = c1.run_metrics(run, w)
    us = gr.unit_stats(run, w, np.ones(len(run.units), bool))
    if BC in us:
        out[BC] = (float(us[BC]["value"]), np.asarray(us[BC]["reps"], np.float64))
    return out


class Results:
    def __init__(self, root: Path, n_boot: int, seed: int, data_tag: str, exclude: str = ""):
        self.root = Path(root)
        self.exclude = exclude
        self.n_boot, self.seed, self.data_tag = n_boot, seed, data_tag
        self.layout = None
        self.keys = None
        self.w = None
        self.expect: dict = {}
        self.cache: dict = {}
        self.stage1 = None
        self.stage1_sha256 = None
        self.init_checks: dict = {}

    def _open(self, name: str):
        from uranium.diag.gate import report as gr

        path = self.root / name / GATE_END
        meta = c1.gate_meta(path)
        if meta is None:
            return None
        if self.layout is None:
            self.layout = c1.gate_layout(meta)
        exp = self.expect.get(name)
        _gate_check(meta, path, self.data_tag, self.layout, exp is not None, None if exp is None else exp["update"])
        ts = meta.get("train_stage")
        if exp is None:
            if ts is None or not ts.get("fingerprint"):
                raise ValueError(f"{path}: the gate pass does not record the stage 1 checkpoint fingerprint (train_stage): run gate again with this code, "
                                 "the cells check their start against it (041-R37)")
            if (ts.get("stage") or 1) != 1:
                raise ValueError(f"{path}: {STAGE1} must be a pass over the stage 1 end checkpoint, not stage {ts.get('stage')} (041-R37)")
            self.stage1 = {"fingerprint": ts["fingerprint"], "step": c1.train_step_of(meta)}
            self.stage1_sha256 = meta.get("checkpoint_sha256")
        else:
            got = gate_digest(meta)
            if got != exp["digest"]:
                bad = sorted(k for k in got if got[k] != exp["digest"][k])
                raise ValueError(f"{path}: the checkpoint was trained with another {bad} than the cell config {exp['config']} now: train and measure the cell again")
            start = ts.get("init_from") or {}
            have = {"fingerprint": start.get("fingerprint"), "step": None if start.get("step") is None else int(start["step"])}
            if self.stage1 is not None and have != self.stage1:
                raise ValueError(f"{path}: the cell started from {have}, the {STAGE1} pass measures {self.stage1} "
                                 "(041-R37: every cell from the stage 1 end checkpoint)")
            sha = start.get("checkpoint_sha256")
            if self.stage1_sha256 and sha:
                if sha != self.stage1_sha256:
                    raise ValueError(f"{path}: init_from.checkpoint_sha256 {sha} differs from the {STAGE1} pass "
                                     f"{self.stage1_sha256} (041-R37)")
                self.init_checks[name] = "verified"
            elif self.stage1 is not None:
                self.init_checks[name] = "unverified"
        if not meta.get("done"):
            return None
        run = gr.Run(path)
        if self.keys is None:
            self.keys = run.keys()
            self.w = c1.game_weights(run.units, self.n_boot, self.seed)
        elif run.keys() != self.keys:
            raise ValueError(f"{path}: validation units differ from the other passes (same fixed list needed, K550)")
        return run

    def metrics(self, name: str) -> dict | None:
        if name not in self.cache:
            run = self._open(name)
            self.cache[name] = None if run is None else run_metrics(run, self.w)
        return self.cache[name]


def kept(j: dict | None) -> bool | None:
    if not j:
        return None
    vs = [j[k]["verdict"] for k in KEPT if k in j]
    if len(vs) != len(KEPT) or "unknown" in vs:
        return None
    return c1.WORSE not in vs


def choose(members: list, rows: dict, res: Results) -> dict:
    out = {"members": list(members), "pending": [m for m in members if rows[m].get("kept") is None]}
    if out["pending"]:
        out["winner"] = None
        return out
    out["unverified"] = [m for m in members if res.init_checks.get(m) != "verified"]
    able = [m for m in members if m not in out["unverified"]]
    ok = [m for m in able if rows[m]["kept"] and BC in (res.metrics(m) or {})]
    out["dropped"] = [m for m in able if m not in ok]
    if not ok:
        out["winner"] = None
        return out
    win = min(ok, key=lambda m: (res.metrics(m)[BC][0], members.index(m)))
    out["winner"] = win
    wm = res.metrics(win)
    out["vs_winner"] = {m: c1.judge(res.metrics(m), wm, (BC,))[BC] for m in ok if m != win}
    out["ties"] = [m for m, j in out["vs_winner"].items() if j["verdict"] == c1.WITHIN]
    return out


def combo_changes(plan: Plan, groups: dict, cfg_root: Path) -> dict:
    by = plan.by_name()
    base = effective(cfg_root / by[plan.mix_base].config)
    out = {}
    for axis in COMBO_AXES:
        win = (groups.get(axis) or {}).get("winner")
        if win is None or win == plan.mix_base:
            continue
        cur = effective(cfg_root / by[win].config)
        for k in AXIS_KEYS[axis]:
            if cur.get(k) != base.get(k):
                out[k] = {"from": win, "value": cur.get(k)}
    return out


def combo_config(plan: Plan, changes: dict, cfg_root: Path) -> dict:
    merged = c1._flat(c1._read_toml(cfg_root / plan.by_name()[plan.mix_base].config))
    for k, v in changes.items():
        merged[k] = v["value"]
    return merged


def _row_head(c: Cell, cfg_root: Path) -> dict:
    cfg, _, _, _ = load_cell(cfg_root / c.config)
    return {"cell": c.name, "kind": c.kind, "axis": c.axis, "config": c.config, "note": c.note, "lanes": cfg.lanes, "T": cfg.steps}


def mix_wait(plan: Plan, world: dict | None, cfg_root: Path) -> str | None:
    if plan.mix_world is None:
        return WAIT_WORLD
    win = (world or {}).get("winner")
    unsure = (world or {}).get("unverified")
    note = f"; starting weights not verified, cannot win: {', '.join(unsure)}" if unsure else ""
    if win is None:
        raise ValueError(f"common.mix_world {plan.mix_world} set before the weight cells name a winner: leave it unset until they do (041-R37){note}")
    w = effective(cfg_root / plan.by_name()[win].config)["stage2.world"]
    if w != plan.mix_world:
        raise ValueError(f"common.mix_world {plan.mix_world} is not the [stage2] world {w} of the weight winner {win} (041-R37){note}")
    for c in plan.cells:
        if c.kind in MIX_KINDS:
            cw = effective(cfg_root / c.config)["stage2.world"]
            if cw != plan.mix_world:
                raise ValueError(f"{c.config}: [stage2] world {cw}, the weight winner {win} has {w}: set it, then train and measure the cell (041-R37)")
    return None


def _cell_row(plan: Plan, c: Cell, cfg_root: Path, res: Results, stage1: dict | None) -> dict:
    cfg, _, _, _ = load_cell(cfg_root / c.config)
    row = _row_head(c, cfg_root)
    log = res.root / c.name / TRAIN_LOG
    if log.exists():
        row["train"] = c1.log_stats(log, cfg.lanes, cfg.steps, cfg.warmup)
    m = res.metrics(c.name)
    if c.name in res.init_checks:
        row["init_check"] = res.init_checks[c.name]
    if m is None:
        row["kept"] = None
        return row
    row["values"] = {k: v[0] for k, v in m.items()}
    if stage1 is not None:
        j = c1.judge(m, stage1, KEPT + SHOWN)
        row["vs_stage1"] = j
        row["kept"] = kept(j)
    else:
        row["kept"] = None
    return row


def build_table(plan: Plan, cfg_root: Path, res: Results) -> dict:
    cells = sorted(plan.cells, key=lambda c: c.order)
    for c in cells:
        cfg, _, _, _ = load_cell(cfg_root / c.config)
        res.expect[c.name] = {"update": cfg.total, "digest": cell_digest(cfg_root / c.config, c.kind, res.exclude), "config": c.config}
    stage1 = res.metrics(STAGE1)
    rows = {c.name: _cell_row(plan, c, cfg_root, res, stage1) for c in cells if c.kind == "bc"}
    groups = {}
    world = [c.name for c in cells if c.axis == "world"]
    if world:
        groups["world"] = choose(world, rows, res)
    wait = mix_wait(plan, groups.get("world"), cfg_root)
    for c in cells:
        if c.kind != "bc":
            rows[c.name] = _cell_row(plan, c, cfg_root, res, stage1) if wait is None else {**_row_head(c, cfg_root), "kept": None, "waiting": wait}
    due = []
    if stage1 is None:
        due.append({"cell": STAGE1, "why": f"gate run --val-list <common.val_list> on the stage 1 end checkpoint into {STAGE1}/{GATE_END} (041-R37)"})
    for c in cells:
        if (c.kind == "bc" or wait is None) and res.metrics(c.name) is None:
            due.append({"cell": c.name, "why": f"train2 --init <stage 1 end> --cell {c.kind} --config {c.config}, then gate run --policy --val-list into {c.name}/{GATE_END}"})
    if wait is not None and any(c.kind != "bc" for c in cells):
        due.append({"cell": MIX_WAIT, "why": wait})
    for axis in ("teacher_share", "race_share", "round_share"):
        members = [c.name for c in cells if c.axis == axis]
        if not members:
            continue
        members = [plan.mix_base] + members
        groups[axis] = choose(members, rows, res) if wait is None else {"members": members, "pending": members, "winner": None, "waiting": True}
    combo = None
    if all(groups.get(a, {}).get("winner") is not None for a in COMBO_AXES if a in groups) and any(a in groups for a in COMBO_AXES):
        changes = combo_changes(plan, groups, cfg_root)
        axes = sorted({v["from"] for v in changes.values()})
        combo = {"changes": changes, "from": axes, "run": len(axes) > 1}
        if combo["run"]:
            path = res.root / COMBO / COMBO_CONFIG
            want = combo_config(plan, changes, cfg_root)
            if not path.exists():
                due.append({"cell": COMBO, "why": f"combo of {axes}: write its config with compare2 combine --table, then train and measure it (041-R37)",
                            "combine": {"out": str(path)}})
            else:
                if c1._flat(c1._read_toml(path)) != want:
                    raise ValueError(f"{path}: not the combo of the current winners {axes} (compare2 combine --table again)")
                cc = Cell(COMBO, str(path.resolve()), "mix", COMBO, max(c.order for c in cells) + 1, note="+".join(axes))
                cfg, _, _, _ = load_cell(path)
                res.expect[COMBO] = {"update": cfg.total, "digest": cell_digest(path, "mix", res.exclude), "config": str(path)}
                rows[COMBO] = _cell_row(plan, cc, cfg_root, res, stage1)
                if res.metrics(COMBO) is None:
                    due.append({"cell": COMBO, "why": f"train2 --init <stage 1 end> --cell mix --config {path}, gate run --policy --val-list into {COMBO}/{GATE_END}"})
                else:
                    groups[COMBO] = choose([COMBO] + [c.name for c in cells if c.kind == "mix"], rows, res)
    s1 = None if stage1 is None else {k: v[0] for k, v in stage1.items()}
    return {"rows": [rows[c.name] for c in cells] + ([rows[COMBO]] if COMBO in rows else []), "stage1": s1, "groups": groups, "combo": combo, "due": due,
            "rule": {"kept": KEPT_RULE, "winner": WIN_RULE, "combo": COMBO_RULE, "explicit": c1.EXPLICIT_RULE,
                     "boot": f"{res.n_boot} paired game bootstrap 95% (K529)"}}


TABLE_KEYS = (BC, "explicit", "belief", "explicit_all", "recon", "outcome")
NAMES = {BC: "BC 검증 NLL", "explicit": "명시 정답 손실(승패 뺌)", "belief": "belief NLL", "explicit_all": "명시 정답 손실(승패 포함)", "recon": "복원", "outcome": "승패"}


def _fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}" if math.isfinite(x) else "nan"
    return str(x)


def _vs(r: dict | None) -> str:
    if not r:
        return ""
    return f"{r['diff']:+.4f} {r['verdict']} (CI {r['boot_lo']:+.4f}~{r['boot_hi']:+.4f})"


def markdown(t: dict) -> str:
    head = ["칸", "종류", "항목"] + [NAMES[k] for k in TABLE_KEYS] + ["시작 가중치", "단계 ① 대비 유지", "ms/step", "건너뜀"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    s1 = t.get("stage1") or {}
    lines.append("| " + " | ".join(["단계 ① 끝", "", ""] + [_fmt(s1.get(k)) for k in TABLE_KEYS] + ["", "기준", "", ""]) + " |")
    for r in t["rows"]:
        v, j = r.get("values") or {}, r.get("vs_stage1") or {}
        vals = []
        for k in TABLE_KEYS:
            x = _fmt(v.get(k))
            if k in j:
                x += f" (단계 ① 대비 {_vs(j[k])})"
            vals.append(x)
        keep = {True: "유지", False: "나빠짐", None: "대기"}[r.get("kept")]
        start = {"verified": "일치", "unverified": "확인 불가"}.get(r.get("init_check"), "")
        tr = r.get("train", {})
        lines.append("| " + " | ".join([r["cell"], r["kind"], r["axis"], *vals, start, keep, _fmt(tr.get("ms_per_step"), 3), _fmt(tr.get("skipped"))]) + " |")
    out = "\n".join(lines) + "\n"
    for axis, g in t["groups"].items():
        out += f"\n항목 {axis}: 후보 {', '.join(g['members'])}"
        if g.get("waiting"):
            out += " — 대기(가중 칸 승자 → common.mix_world·칸 설정 world 뒤 학습)\n"
            continue
        if g.get("pending"):
            out += f" — 대기 {', '.join(g['pending'])}\n"
            continue
        out += " — 승자 없음" if g.get("winner") is None else f" — 승자 {g['winner']}"
        out += f", 뺀 칸(나빠짐) {', '.join(g['dropped'])}" if g.get("dropped") else ""
        out += f", 뺀 칸(시작 가중치 확인 불가) {', '.join(g['unverified'])}" if g.get("unverified") else ""
        out += "\n"
        for m, r in g.get("vs_winner", {}).items():
            out += f"- {m} − {g['winner']} BC: {_vs(r)}{' (잡음 폭 안 동률)' if m in g['ties'] else ''}\n"
    c = t.get("combo")
    if c is not None:
        if not c["run"]:
            out += "\n조합 칸: 없음(기준과 다른 승자 항목이 하나 이하)\n"
        else:
            out += "\n조합 칸: " + ", ".join(f"{k} = {v['value']!r} ({v['from']})" for k, v in c["changes"].items()) + "\n"
    out += ("\n- 유지 = 단계 ① 끝 대비 세계 모델(승패 뺀 명시 정답 손실)·belief NLL의 판 단위 짝 부트스트랩 95% 구간이 0보다 위가 아님(나음 포함, 사용자 확인 2026-12-15 K554)\n"
            "- 승자 = 시작 가중치가 일치하는 유지 칸 중 BC 검증 NLL 값 최저, 승자 대비 차 구간이 0을 포함하면 잡음 폭 안 동률(041-R37, seed 재실행 없음 K529)\n")
    if t["due"]:
        out += "\n다음 칸:\n" + "".join(f"- {d['cell']}: {d['why']}\n" for d in t["due"])
    return out


def table_main(a) -> int:
    from uranium import train
    from uranium.diag.gate import round_eval
    from uranium.shard.hashlist import read_hash_list

    plan = load_plan(a.cells)
    tag = round_eval.list_tag(read_hash_list(_shared_path(plan.val_list, a.data_root)))
    res = Results(a.root, a.boot, a.seed, tag, train.subset_digest(read_exclude(plan, a.data_root)))
    t = build_table(plan, a.cfg_root, res)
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


def combine_main(a) -> int:
    plan = load_plan(a.cells)
    t = json.loads(Path(a.table).read_text(encoding="utf-8"))
    c = t.get("combo")
    if not c or not c.get("run"):
        raise ValueError(f"{a.table}: no combo (winners differ from the ratio base cell on fewer than two items, 041-R37)")
    merged = combo_config(plan, c["changes"], a.cfg_root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(c1.dump_toml(c1._unflat(merged)), encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(a.out), "changes": c["changes"]}, indent=1))
    return 0


def _shared_path(p: str, data_root: Path | None) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    if data_root is None:
        from uranium.storage.config import StorageConfig

        data_root = StorageConfig.from_env().shared
    return Path(data_root) / path


def read_exclude(plan: Plan, data_root: Path | None) -> frozenset[str] | None:
    from uranium.shard.hashlist import read_hash_list

    return read_hash_list(_shared_path(plan.exclude, data_root)) if plan.exclude else None


def bc_need(items: list, plan_cells: list, teacher_sources: list, step_frames: int) -> float:
    from uranium import train2

    want = set(teacher_sources)
    t_steps = sum(train2.bc_steps(it, step_frames) for it in items if str(it.meta.get("src", "")) in want)
    return max(t_steps * (1.0 - s) / s for s, _, _ in plan_cells)


def draw_mix(human: list, teacher: list, cells: list, teacher_sources: list, step_frames: int, seed: int) -> tuple[list[str], dict]:
    from uranium import train2
    from uranium.shard import split

    units = c1.subset_units(human, step_frames)
    have = sum(n for _, n in units.values())
    if not cells:
        raise ValueError("no mix cells in the plan: nothing to size the human subset for (041-R37)")
    steps = max(1, min(have, math.ceil(bc_need(teacher, cells, teacher_sources, step_frames))))
    by_unit: dict = {}
    game: dict = {}
    for it in human:
        by_unit.setdefault(split.unit_of(it.meta), []).append(it)
        game[it.key[0]] = game.get(it.key[0], 0) + train2.bc_steps(it, step_frames)
    half_game = max(game.values(), default=0) / 2
    while True:
        if steps >= have:
            pick, rep = sorted(units), {"steps": have, "units": len(units), "seed": seed, "sources": "all"}
        else:
            pick, rep = c1.draw_subset(units, steps, seed)
        items = [it for u in pick for it in by_unit[u]] + teacher
        checks = {}
        for share, race, cseed in cells:
            _, info = train2.mix_items(items, teacher_sources, share, cseed, step_frames, race)
            off_steps = info["human_kept_steps"] - info["teacher_steps"] * (1.0 - share) / share
            checks[f"{share}:{race}"] = {"share": share, "share_got": info["share_got"], "short": info["short"], "fraction": info["fraction"],
                                         "steps_off": round(off_steps), "rounding": round(half_game * len(info["strata"]))}
        off = sorted(k for k, v in checks.items() if v["short"] or v["fraction"] >= 1.0 or abs(v["steps_off"]) > v["rounding"])
        if not off:
            break
        if steps >= have:
            raise ValueError(f"every target map human game of the train share ({have} steps) still leaves mix cells {off} short of a race stratum, "
                             "using the whole human subset or off their teacher share by more than game rounding (half the largest game per stratum): "
                             f"{json.dumps({k: checks[k] for k in off}, default=str)} (041-R37, R34)")
        steps = min(have, math.ceil(steps * MIX_GROW))
    return pick, {"human": rep, "human_steps_available": have, "cells": checks}


def subset_main(a) -> int:
    from uranium import maps, train
    from uranium.diag.gate import round_eval
    from uranium.shard import loader as ld
    from uranium.shard import split
    from uranium.shard.hashlist import write_hash_list
    from uranium.step import STEP_FRAMES
    from uranium.storage.config import StorageConfig

    plan = load_plan(a.cells)
    if a.kind == "mix" and a.steps:
        raise ValueError("--steps: the mix subset is sized by the mix cells (041-R37), leave it out")
    root = a.data_root or StorageConfig.from_env().shared
    out = a.out if a.out.is_absolute() else root / a.out
    if out.exists() and not a.force:
        raise FileExistsError(f"{out} exists: the subset is fixed once (K203, K550), --force to replace")
    folders = [Path(p) for p in a.folders] if a.folders else train.data_folders(train.DataCfg(**({"root": a.shard_root} if a.shard_root else {})), root)
    rules = split.load_rules(root)
    every = ld.catalog(folders)
    sf = a.step_frames or STEP_FRAMES

    def src(it) -> str:
        return str(it.meta.get("src", ""))

    extra: dict = {"kind": a.kind, "seed": a.seed}
    if a.kind == "val":
        items = [it for it in split.select(every, rules)[split.VAL] if src(it) in set(plan.sources)]
        units, rep = c1.draw_subset(c1.subset_units(items, sf), a.steps or 4_000_000, a.seed, "val")
        extra["data"] = round_eval.fixed_val_items(every, rules, frozenset(units))[1]
    else:
        train_share = [it for it in every if split.share(it.meta, rules) == split.TRAIN]
        gone = read_exclude(plan, root)
        if gone is not None:
            n = len(train_share)
            train_share = [it for it in train_share if split.unit_of(it.meta) not in gone]
            extra["exclude"] = {"list": plan.exclude, "views": n - len(train_share)}
        human = [it for it in train_share if src(it) in set(plan.human_sources())]
        if a.kind == "bc":
            base = plan.by_name()[plan.bc_base]
            cfg, _, _, _ = load_cell(a.cfg_root / base.config)
            units, rep = c1.draw_subset(c1.subset_units(human, sf), a.steps or cfg.total * cfg.lanes * cfg.steps, a.seed)
        else:
            teacher = [it for it in train_share if src(it) in set(plan.teacher_sources)]
            if not teacher:
                raise ValueError(f"no train-share games of the teacher sources {plan.teacher_sources} (041-R34)")
            target = [it for it in human if str(it.meta.get("map_family", "")) in maps.TARGET_FAMILIES]
            cells = []
            for c in plan.cells:
                if c.kind == "mix":
                    cfg, _, _, s2 = load_cell(a.cfg_root / c.config)
                    cells.append((float(s2.teacher_share), s2.race_share, cfg.seed))
            pick, rep = draw_mix(target, teacher, sorted(set(cells)), plan.teacher_sources, sf, a.seed)
            t_units = sorted({split.unit_of(it.meta) for it in teacher})
            units = sorted(set(pick) | set(t_units))
            rep["teacher"] = {"units": len(t_units), "steps": sum(it.steps(sf) for it in teacher)}
    write_hash_list(out, units)
    print(json.dumps({"out": str(out), "units": len(units), **extra, **rep}, indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    from uranium.diag.gate import stats as gs

    p = argparse.ArgumentParser(prog="python -m uranium compare2", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check", help="stage 2 cell configs against the cell rules: length, warmup, no decay, subset per kind, one item per cell (041-R37)")
    s.add_argument("--cells", type=Path, default=CELLS)
    s.add_argument("--cfg-root", type=Path, default=Path("."))
    s.set_defaults(fn=check_main)

    s = sub.add_parser("subset", help="draw a fixed list once: bc = human BC train subset, mix = target map human train subset + every teacher game, "
                                      "val = BC validation subset 4M steps (041-R37, K550)")
    s.add_argument("--kind", choices=SUBSETS, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", type=Path, required=True, help="hash list, relative paths under the shared root")
    s.add_argument("--steps", type=int, default=0, help="bc: default one cell of the bc base config; val: default 4,000,000; mix: sized by the mix cells")
    s.add_argument("--cells", type=Path, default=CELLS)
    s.add_argument("--cfg-root", type=Path, default=Path("."))
    s.add_argument("--data-root", type=Path)
    s.add_argument("--shard-root")
    s.add_argument("--folders", nargs="*")
    s.add_argument("--step-frames", type=int, default=0)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=subset_main)

    s = sub.add_parser("table", help="judgement table: <root>/stage1/gate_end, <root>/<cell>/{gate_end,train.jsonl} (041-R37)")
    s.add_argument("--cells", type=Path, default=CELLS)
    s.add_argument("--cfg-root", type=Path, default=Path("."))
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--data-root", type=Path, help="root of a relative common.val_list (default: the shared folder)")
    s.add_argument("--boot", type=int, default=gs.BOOT)
    s.add_argument("--seed", type=int, default=gs.BOOT_SEED)
    s.add_argument("--out-json", type=Path)
    s.add_argument("--out-md", type=Path)
    s.set_defaults(fn=table_main)

    s = sub.add_parser("combine", help="ratio base cell config + the winner values that differ from it (041-R37, K263)")
    s.add_argument("--table", type=Path, required=True, help="table JSON of compare2 table")
    s.add_argument("--cells", type=Path, default=CELLS)
    s.add_argument("--cfg-root", type=Path, default=Path("."))
    s.add_argument("--out", type=Path, required=True, help="<root>/combo/config.toml for compare2 table")
    s.set_defaults(fn=combine_main)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
