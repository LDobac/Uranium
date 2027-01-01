"""Imagine head size comparison on a frozen stage 1 trunk (041-R35 ②·③): train the candidate heads, evaluate them per game, print the judgment table (noise = paired game bootstrap, K529)."""

import argparse
import hashlib
import json
import math
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from uranium import train, train2
from uranium.model.stage2 import IMAGINE_WEIGHTS, bc_rows, rollout_rows
from uranium.shard import split
from uranium.shard import trainfeed as tf

STAGE = "imagine-compare"
CELL_STEPS = 10_000_000
CELL_WARMUP_PCT = 5
BASE, SMALL, LARGE, ROLLOUT = "h6_5m", "h2_7m", "h15_0m", "h6_5m_rollout"
HEADS = {BASE: [1024, 1024], SMALL: [512], LARGE: [2048, 2048], ROLLOUT: [1024, 1024]}
NAMES = {BASE: "6.5M", SMALL: "2.7M", LARGE: "15.0M", ROLLOUT: "6.5M + rolled-out states"}
MODES = ("train", "eval")
REAL = "real"
EVAL_KEY = "units"
NOISE_RULE = ("paired game bootstrap 95% interval of head - 6.5M on the same validation games, both perspectives of a game drawn together (050-R2, K529, user 12-14; no second 6.5M seed head): "
              "beyond the noise when the interval excludes 0")
DATA = ("half_round", "val")


@dataclass
class CompareCfg:
    seed: int = 1
    imagine: dict = field(default_factory=lambda: dict(IMAGINE_WEIGHTS))
    warmup: int | None = None

    def check(self) -> "CompareCfg":
        if set(self.imagine) != set(IMAGINE_WEIGHTS):
            raise ValueError(f"[compare] imagine must name {sorted(IMAGINE_WEIGHTS)} (041-R1)")
        return self

    def seeds(self) -> dict:
        return {name: self.seed for name in HEADS}


def load_config(path: Path) -> tuple[train.TrainCfg, train2.DataCfg2, dict, CompareCfg]:
    from uranium.model.config import net_sizes_from_table

    with open(path, "rb") as f:
        t = tomllib.load(f)
    unknown = set(t) - {"train", "data", "net", "compare"}
    if unknown:
        raise ValueError(f"{path}: unknown tables {sorted(unknown)} (known: train, data, net, compare)")

    def make(cls, d):
        names = {f.name for f in fields(cls)}
        bad = set(d) - names
        if bad:
            raise ValueError(f"{path}: unknown keys {sorted(bad)} in [{cls.__name__}]")
        return cls(**d)

    return (make(train.TrainCfg, t.get("train", {})), make(train2.DataCfg2, t.get("data", {})).check(), net_sizes_from_table(t.get("net")),
            make(CompareCfg, t.get("compare", {})).check())


def cell_updates(cfg: train.TrainCfg) -> int:
    return math.ceil(CELL_STEPS / (cfg.lanes * cfg.steps))


def cell_warmup(cc: CompareCfg, total: int) -> tuple[int, int]:
    want = -(-total * CELL_WARMUP_PCT // 100)
    return (want if cc.warmup is None else int(cc.warmup)), want


@dataclass
class CmpWindow:
    lanes: int
    steps: int
    labels: object
    bc_row: object
    bc_src: object
    bc_w: object
    bc_col: np.ndarray
    bc_count: object
    bc_item: np.ndarray


def cmp_window(main: train.Data, device) -> CmpWindow:
    import torch

    rows = main.rows
    valid = ((rows["flags"] & tf.ROW_VALID) != 0) & ((rows["flags"] & tf.ROW_TRAIN) != 0)
    row, src, w, col = bc_rows(rows, rows["bc_weight"], valid)

    def T(a, dtype):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dtype).to(device)

    lanes, steps = valid.shape
    return CmpWindow(lanes, steps, main.bc_actions(0, main.steps), T(row, torch.long), T(src, torch.long), T(w, torch.float32), col,
                     torch.tensor(float(w.sum()), device=device), rows["item"].reshape(-1)[row].astype(np.int64))


def head_states(cw: CmpWindow, net, s0: int, s1: int, obs, gr, wm_out, rollout: bool):
    from uranium.model.heads import coarse_label

    a, b = np.searchsorted(cw.bc_col, [s0, s1], "left")
    if b <= a:
        return None
    seg = s1 - s0
    src = cw.bc_src[a:b]
    lane = src // cw.steps
    i = src % cw.steps - s0
    r = lane * seg + i
    w = cw.bc_w[a:b]
    lab = cw.labels.index(cw.bc_row[a:b])
    o = obs.index(r)
    cell = coarse_label(lab, net.table, o.entity_cell, net.cfg.input.map_size, net.cfg.heads.imagine_grid, o.entity_mask)
    states = {REAL: (gr.reshape(cw.lanes * seg, -1)[r], w)}
    if rollout and wm_out is not None:
        for key, (g_j, live) in wm_out["g"].items():
            pc, ok = rollout_rows(lane, i, int(key[1:]), live)
            states[key] = (g_j[lane, pc], w * ok.to(w.dtype))
    return lab, cell, o.type_mask, states, cw.bc_item[a:b]


def head_nll(head, s, type_mask, lab, cell):
    lp = head(s.detach(), type_mask, {"action": lab.action, "loc": cell})["logp"].float()
    return -lp[:, 0], -lp[:, 1]


class CompareTrainer(train.Trainer):
    trains_core = False

    def __init__(self, cfg: train.TrainCfg, items: list, device, cc: CompareCfg, sources: list, mode: str = "train", **kw):
        import torch

        from uranium.model.heads import ImagineHead

        cc.check()
        if mode not in MODES:
            raise ValueError(f"mode {mode!r}: one of {MODES}")
        cfg = replace(cfg, grad_terms_every=0, keep_half=False)
        opt = dict(kw.pop("feed_opt", None) or {})
        if mode == "eval":
            cfg = replace(cfg, augment=False, race_mask=0.0, epochs=1, belief_mix=0.0)
            opt["unknown_ratio"] = 0.0
        kw["recompute"] = False
        super().__init__(cfg, items, device, feed_opt=opt, **kw)
        net = self.model.net
        self.model.requires_grad_(False)
        heads = torch.nn.ModuleDict()
        seeds = cc.seeds()
        for name, hidden in HEADS.items():
            torch.manual_seed(seeds[name])
            heads[name] = ImagineHead(net.cfg, net.table, hidden)
        self.model.add_module("cmp", heads.to(self.device))
        self.heads = self.model.cmp
        self.params = list(self.heads.parameters())
        okw = {"fused": True} if self.device.type == "cuda" else {}
        self.opt = torch.optim.AdamW(self.params, lr=train.lr_at(cfg, 0, self.decay), betas=train.BETAS, eps=cfg.adam_eps, weight_decay=cfg.weight_decay,
                                     **okw)
        self.cc = cc
        self.sources = list(sources)
        self.mode = mode
        self.init_from: dict | None = None
        self.cw: CmpWindow | None = None
        self.counters["eval"] = {}
        self.units: dict = {}
        blob = json.dumps({"base": self.fp, "compare": asdict(cc), "sources": sorted(self.sources), "mode": mode}, sort_keys=True).encode()
        self.fp = hashlib.sha256(blob).hexdigest()

    def head_params(self) -> dict:
        return {k: sum(p.numel() for p in h.parameters()) for k, h in self.heads.items()}

    def unit_of(self, item: int) -> str:
        u = self.units.get(item)
        if u is None:
            it = self.feed.items[item]
            u = self.units[item] = split.unit_of(it.meta)
        return u

    def _finish_window(self, win, main: train.Data, raw: dict):
        self.cw = cmp_window(main, self.device)
        return win

    def extra_meta(self) -> dict:
        return {"stage": STAGE, "mode": self.mode, "compare": asdict(self.cc), "sources": self.sources, "init_from": self.init_from,
                "heads": self.head_params()}

    def extra_load(self, meta: dict) -> None:
        if meta.get("stage") != STAGE or meta.get("mode") != self.mode:
            raise RuntimeError(f"stage {meta.get('stage')} mode {meta.get('mode')} checkpoint: resume takes {STAGE} {self.mode} checkpoints")
        self.init_from = meta["init_from"]

    def _check_model(self, d: Path, meta: dict) -> None:
        train2.check_net(d, meta, self)
        if meta.get("bins_sha256") != train.bins_digest(self.bins):
            raise RuntimeError(f"{d}: bin table differs (035 §2.1): give its bins.json to --bins")
        cur = json.loads(json.dumps(train.model_meta(self.model, self.belief_kw), sort_keys=True))
        for k in ("wm_config", "belief_config"):
            if meta.get(k) != cur[k]:
                raise RuntimeError(f"{d}: {k} differs from this model")

    def init_weights(self, d: Path) -> None:
        from safetensors.torch import load_file

        if self.mode != "train":
            raise RuntimeError("init_weights takes the stage 1 trunk for a train run; an eval run starts from a trained compare checkpoint")
        d = Path(d)
        meta = train2.stage1_meta(d, self)
        train2.stage1_mix(d, meta, self.cfg)
        missing, unexpected = self.model.load_state_dict(load_file(str(d / train.MODEL)), strict=False)
        stray = [k for k in missing if not k.startswith("cmp.")]
        if unexpected or stray:
            raise RuntimeError(f"{d}: weights do not fit the stage 1 model (unexpected {unexpected[:3]}, missing {stray[:3]})")
        self.init_from = {"dir": d.name, "step": int(meta["step"]), "fingerprint": meta["fingerprint"]}

    def init_trained(self, d: Path) -> None:
        if self.mode != "eval":
            raise RuntimeError("init_trained starts an eval run")
        d = Path(d)
        meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
        if meta.get("stage") != STAGE or meta.get("mode") != "train":
            raise RuntimeError(f"{d}: stage {meta.get('stage')} mode {meta.get('mode')}: --from takes a trained {STAGE} checkpoint")
        if meta.get("compare") != asdict(self.cc):
            raise RuntimeError(f"{d}: [compare] differs from the trained run")
        self._check_model(d, meta)
        train.load_model(self.model, d / train.MODEL)
        self.init_from = {"dir": d.name, "step": int(meta["step"]), "fingerprint": meta["fingerprint"], "stage1": meta["init_from"]}

    def _extra(self, acc: dict):
        import torch

        cw = self.cw
        net = self.model.net
        wt = self.cc.imagine
        evaluate = self.mode == "eval"

        def extra(model, s0, s1, obs, enc, gr, u, wm_out=None):
            zero = gr.new_zeros((), dtype=torch.float32)
            got = head_states(cw, net, s0, s1, obs, gr, wm_out, True)
            if got is None:
                return zero, {}, {}
            lab, cell, tm, states, items = got
            if evaluate:
                units, inv = np.unique(np.asarray([self.unit_of(int(i)) for i in items]), return_inverse=True)
                idx = torch.from_numpy(inv.astype(np.int64)).to(gr.device)
                for name, head in self.heads.items():
                    for key, (s, w) in states.items():
                        t, loc = head_nll(head, s, tm, lab, cell)
                        v = torch.zeros(len(units), 3, dtype=torch.float64, device=gr.device)
                        v.index_add_(0, idx, torch.stack([t * w, loc * w, w], 1).double())
                        acc.setdefault(EVAL_KEY, []).append((units.tolist(), name, key, v))
                return zero, {}, {}
            den = cw.bc_count.clamp_min(1.0)
            with torch.enable_grad():
                for name, head in self.heads.items():
                    keys = list(states) if name == ROLLOUT else [REAL]
                    per = []
                    for key in keys:
                        s, w = states[key]
                        t, loc = head_nll(head, s, tm, lab, cell)
                        per.append(((wt["type"] * t + wt["loc"] * loc) * w).sum() / den)
                    loss = per[0] + (torch.stack(per[1:]).mean() if len(per) > 1 else 0.0)
                    acc[name] = loss if name not in acc else acc[name] + loss
            return zero, {}, {}

        return extra

    def train(self) -> bool:
        import torch

        from uranium.model.core import State
        from uranium.model.stage1 import window_loss

        t0 = time.perf_counter()
        win = self._window()
        if win is None:
            return False
        t1 = time.perf_counter()
        m = self.model
        m.eval()
        lanes, steps = self.cfg.lanes, self.cfg.steps
        if self.mode == "eval":
            drop = torch.zeros(lanes, steps, dtype=torch.bool, device=self.device)
        else:
            drop = (torch.rand(lanes, steps, generator=self.drop_gen) < m.wm.cfg.detail_drop).to(self.device)
        g, h, n = self.state
        st = State(g, h, h.new_empty(0), h.new_empty(0), n)
        acc: dict = {}
        win.extra = self._extra(acc)
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")
        with torch.no_grad(), amp:
            _, parts, out = window_loss(m, win, st, drop, self.weights, self.cfg.segment, False)
        lr = train.lr_at(self.cfg, self.step, self.decay) * self.lr_scale
        last = {"update": self.step + 1, "epoch": self.epoch, "mode": self.mode, "wm": float(parts["wm"]), "bc_rows": float(self.cw.bc_count)}
        if self.mode == "eval":
            ev = self.counters["eval"]
            for units, name, key, v in acc.get(EVAL_KEY, []):
                for unit, row in zip(units, v.tolist()):
                    cur = ev.setdefault(unit, {}).setdefault(name, {}).setdefault(key, [0.0, 0.0, 0.0])
                    for j, x in enumerate(row):
                        cur[j] += x
            self.counters["loss"].append(None)
        else:
            losses = {k: float(v.detach()) for k, v in acc.items()}
            finite = all(math.isfinite(v) for v in losses.values())
            norms = {}
            skipped = not finite
            if acc and finite:
                self.opt.zero_grad(set_to_none=True)
                sum(acc.values()).backward()
                for name, head in self.heads.items():
                    norms[name] = float(torch.nn.utils.clip_grad_norm_(list(head.parameters()), self.cfg.grad_clip))
                skipped = any(train.skip_norm(v) for v in norms.values())
                if skipped:
                    self.counters["skipped_norm"] = self.counters.get("skipped_norm", 0) + 1
                else:
                    for grp in self.opt.param_groups:
                        grp["lr"] = lr
                    self.opt.step()
            if skipped:
                self.counters["skipped"] += 1
            self.counters["loss"].append(sum(losses.values()) if finite and losses else None)
            last.update({"lr": lr, "loss": losses, "grad_norm": norms, "skipped": skipped})
        g2, h2, n2 = out.g.detach().float(), out.h.detach().float(), out.n.detach()
        bad = ~(torch.isfinite(g2).all(1) & torch.isfinite(h2).flatten(1).all(1))
        resets = int(bad.sum())
        if resets:
            self.counters["lane_resets"] += resets
            z = self._zero_state()
            g2 = torch.where(bad[:, None], z[0], g2)
            h2 = torch.where(bad[:, None, None, None], z[1], h2)
            n2 = torch.where(bad, z[2], n2)
        self.state = (g2, h2, n2)
        self.step += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.release_hosted()
        last.update({"lane_resets": resets, "data_s": t1 - t0, "update_s": time.perf_counter() - t0})
        self.last = last
        return True


def _sums(ev: dict, units: list, name: str, key: str) -> np.ndarray:
    return np.array([ev[u].get(name, {}).get(key, (0.0, 0.0, 0.0)) for u in units], np.float64).reshape(len(units), 3)


def _rate(s: np.ndarray, bw: np.ndarray, col: int = 0) -> tuple[float | None, np.ndarray]:
    tot = s.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (bw @ s[:, col]) / (bw @ s[:, 2])
    return (float(tot[col] / tot[2]) if tot[2] > 0 else None), reps


def nll_table(meta: dict, n_boot: int | None = None, seed: int | None = None) -> dict:
    from uranium.diag.gate import stats as gs

    ev = meta["counters"]["eval"]
    if set(ev) & set(HEADS):
        raise ValueError("the eval checkpoint holds totals, not per-game sums: run the eval again with this code (K529)")
    units = sorted(ev)
    n_boot = gs.BOOT if n_boot is None else n_boot
    seed = gs.BOOT_SEED if seed is None else seed
    bw = gs.boot_weights(len(units), n_boot, seed)
    params = meta.get("heads", {})
    rows, reps = {}, {}
    for name in HEADS:
        per, rolled = {}, []
        for key in sorted({k for u in units for k in ev[u].get(name, {})}):
            s = _sums(ev, units, name, key)
            t, t_reps = _rate(s, bw)
            per[key] = {"type": t, "loc": _rate(s, bw, 1)[0], "weight": float(s[:, 2].sum())}
            if key == REAL:
                reps[(name, "type")] = t_reps
            elif t is not None:
                rolled.append((t, t_reps))
        rows[name] = {"head": NAMES[name], "params": params.get(name), "by_state": per, "type": per.get(REAL, {}).get("type"),
                      "rolled_type": sum(v for v, _ in rolled) / len(rolled) if rolled else None}
        if rolled:
            reps[(name, "rolled_type")] = np.mean([r for _, r in rolled], 0)
    if rows[BASE]["type"] is None:
        raise ValueError("no BC label weight in the evaluation: nothing to judge")
    for name, r in rows.items():
        for kind, out in (("type", "vs_base"), ("rolled_type", "rolled_vs_base")):
            a, b = r[kind], rows[BASE][kind]
            r[out] = None if a is None or b is None else a - b
            lo, hi = gs.interval(reps[(name, kind)] - reps[(BASE, kind)]) if r[out] is not None else (float("nan"), float("nan"))
            r[out + "_ci"] = [lo, hi]
    sizes = [(rows[k]["type"], k) for k in (SMALL, BASE, LARGE) if rows[k]["type"] is not None]
    best = min(sizes)[1]
    size = NAMES[best] if best != BASE and rows[best]["vs_base_ci"][1] < 0 else NAMES[BASE]
    roll = rows[ROLLOUT]

    def beyond(ci) -> bool:
        return bool(ci[0] > 0 or ci[1] < 0)

    return {"rows": rows, "noise": {"rule": NOISE_RULE, "units": len(units), "n_boot": n_boot, "seed": seed}, "size_verdict": size,
            "rollout": {"real_vs_base": roll["vs_base"], "rolled_vs_base": roll["rolled_vs_base"],
                        "real_beyond_noise": beyond(roll["vs_base_ci"]), "rolled_beyond_noise": beyond(roll["rolled_vs_base_ci"])},
            "eval": {"step": meta["step"], "init_from": meta.get("init_from"), "sources": meta.get("sources")}}


def markdown(t: dict) -> str:
    def f(v, sign=False):
        return "-" if v is None else (f"{v:+.4f}" if sign else f"{v:.4f}")

    def ci(c):
        return "" if c is None or not all(math.isfinite(x) for x in c) else f" [{c[0]:+.4f}, {c[1]:+.4f}]"

    out = ["| head | params | action type NLL (real) | vs 6.5M [95%] | location NLL (real) | action type NLL (rolled-out, mean) | vs 6.5M [95%] |",
           "|---|---|---|---|---|---|---|"]
    for r in t["rows"].values():
        loc = r["by_state"].get(REAL, {}).get("loc")
        out.append(f"| {r['head']} | {r['params'] if r['params'] is not None else '-'} | {f(r['type'])} | {f(r['vs_base'], True)}{ci(r.get('vs_base_ci'))} | "
                   f"{f(loc)} | {f(r['rolled_type'])} | {f(r['rolled_vs_base'], True)}{ci(r.get('rolled_vs_base_ci'))} |")
    ro = t["rollout"]
    n = t["noise"]
    out += ["", f"- noise: {n['rule']}; {n['units']} games, {n['n_boot']} draws",
            f"- size (041-R35 ③): {t['size_verdict']} (the best of 2.7M, 6.5M, 15.0M only if its interval against 6.5M lies below 0, else 6.5M)",
            f"- rolled-out states cell (041-R35 ②, user decision): real {f(ro['real_vs_base'], True)} "
            f"({'beyond' if ro['real_beyond_noise'] else 'within'} noise), rolled-out {f(ro['rolled_vs_base'], True)} "
            f"({'beyond' if ro['rolled_beyond_noise'] else 'within'} noise)"]
    return "\n".join(out) + "\n"


def _bins(a, tag: str):
    from uranium.shard import wmtargets as wt
    from uranium.storage.config import elog

    if a.bins is not None and a.bins.suffix == ".json":
        return wt.Bins.from_dict(json.loads(a.bins.read_text(encoding="utf-8")))
    if a.bins is not None or not a.provisional:
        try:
            return wt.table_bins(a.bins)
        except FileNotFoundError as e:
            elog(f"[{tag}] no bin table {e.filename}: give --bins (035 §2.1), or --provisional for smoke runs only (K463)")
            raise SystemExit(2)
    return None


def _items(a, data: train2.DataCfg2, root: Path, mode: str) -> tuple[list, frozenset[str] | None]:
    from uranium.shard import loader as ld

    if mode == "train":
        return train2.stage2_items(data, root)
    folders = train.data_folders(train.DataCfg(data.root, data.parts), root)
    items = split.select(ld.catalog(folders), split.load_rules(root))[a.data]
    return train2.select_sources(items, data.sources), None


def _run(a, mode: str) -> int:
    if a.backend == "cuda":
        train.alloc_default()
        train.train_defaults()
    import torch

    from uranium.device import configure
    from uranium.storage import stop
    from uranium.storage.config import StorageConfig, elog
    from uranium.storage.lock import NO_TAKE_OVER, TakeOver
    from uranium.storage.session import TrainSession

    tag = f"{STAGE} {mode}"
    cfg, data, net_sizes, cc = load_config(a.config)
    sc = StorageConfig.from_env()
    bins = _bins(a, tag)
    configure(a.backend)
    if mode == "train":
        total = a.total if a.total is not None else (cfg.total or cell_updates(cfg))
        warm, want = cell_warmup(cc, total)
        if warm != want:
            elog(f"[{tag}] WARNING: [compare] warmup {warm}, the cell rule is {want} = ceil(5% of {total} updates) (041-R37)")
        cfg = replace(cfg, warmup=warm)
    else:
        total = 1 << 62
    root = a.data_root or sc.shared
    items, units = _items(a, data, root, mode)
    elog(f"[{tag}] {len(items)} games of sources {data.sources} from {data.root}")
    pre_of, exclude = train.map_pre_of(), ""
    if mode == "train":
        items, _, exclude = train.exclude_games(tag, data, root, items, pre_of)
    stop.install_stop_handler(STAGE)
    tr = CompareTrainer(cfg, items, torch.device(a.backend), cc, data.sources, mode, net_sizes=net_sizes, bins=bins, pre_of=pre_of,
                        provisional=a.provisional, subset=train.subset_digest(units), exclude=exclude)
    if mode == "train":
        tr.init_weights(a.init)
    else:
        tr.init_trained(getattr(a, "from"))
    inner = tr.train

    def logged() -> bool:
        ok = inner()
        if ok and tr.step % train.LOG_EVERY == 0:
            line = json.dumps(tr.last, default=float)
            elog(f"[{tag}] " + line)
            if a.log:
                with open(a.log, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        return ok

    tr.train = logged
    s = TrainSession(sc, a.run, total, cfg.checkpoint_every, cfg.checkpoint_minutes,
                     {"backend": a.backend, "precision": "bf16-mixed" if a.backend == "cuda" else "f32", "bins": tr.bins.source, "mode": mode,
                      "kernels": tr.kernels},
                     take=TakeOver.force() if a.take_over else NO_TAKE_OVER, tag=STAGE,
                     start_check=train.start_check(tag, data, items, pre_of) if mode == "train" else None)
    try:
        return s.train(tr)
    finally:
        tr.close()


def report_main(a) -> int:
    meta = json.loads((Path(a.eval) / train.STATE).read_text(encoding="utf-8"))
    if meta.get("stage") != STAGE or meta.get("mode") != "eval":
        print(f"{a.eval}: not a {STAGE} eval checkpoint", file=sys.stderr)
        return 2
    t = nll_table(meta, a.boot, a.seed)
    if a.out:
        Path(a.out).write_text(json.dumps(t, indent=1, sort_keys=True), encoding="utf-8")
    sys.stdout.write(markdown(t))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog=f"python -m uranium {STAGE}", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for mode in MODES:
        q = sub.add_parser(mode, help="train the heads on the human BC train share (one short cell, 041-R37)" if mode == "train" else
                           "action type and location NLL of every head on the validation data, resumable")
        q.add_argument("--run", required=True, help="run id (checkpoints/<run> on the shared drive, 061)")
        q.add_argument("--config", type=Path, required=True, help="TOML: [train], [data] (human BC sources), [net], [compare]")
        if mode == "train":
            q.add_argument("--init", type=Path, required=True, help="stage 1 checkpoint folder: the frozen trunk")
            q.add_argument("--total", type=int, default=None, help="updates (default [train] total, else one short cell of 10,000,000 steps)")
        else:
            q.add_argument("--from", type=Path, required=True, help="trained compare checkpoint folder")
            q.add_argument("--data", choices=DATA, default="half_round", help="validation data: the half-round sample (default) or the whole share")
        q.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
        q.add_argument("--bins", type=Path, default=None, help="bin table: the stage 1 checkpoint bins.json or a TOML (035 §2.1)")
        q.add_argument("--provisional", action="store_true", help="smoke runs and tests only: provisional rule bin table (K463)")
        q.add_argument("--take-over", action="store_true", help="take the run lock from another PC (061-R5)")
        q.add_argument("--data-root", type=Path, default=None, help="shared root holding the shards and split lists (default URANIUM_SHARED_DIR)")
        q.add_argument("--log", type=Path, default=None, help="append one JSON line per update")
    q = sub.add_parser("report", help="judgment table from an eval checkpoint")
    q.add_argument("--eval", type=Path, required=True, help="eval run checkpoint folder (its last checkpoint)")
    q.add_argument("--out", type=Path, default=None, help="also write the table as JSON")
    q.add_argument("--boot", type=int, default=None, help="bootstrap draws (default the gate default)")
    q.add_argument("--seed", type=int, default=None, help="bootstrap seed (default the gate default)")
    a = p.parse_args(argv)
    if a.cmd == "report":
        return report_main(a)
    return _run(a, a.cmd)


if __name__ == "__main__":
    from uranium import env

    env.load()
    env.apply_malloc()
    env.apply_malloc_arenas()
    sys.exit(main())
