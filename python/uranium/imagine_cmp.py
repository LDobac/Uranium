"""Imagine head size comparison on a frozen stage 1 trunk (041-R35 ②·③): train the candidate heads, evaluate them, print the judgment table."""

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
from uranium.model.stage2 import IMAGINE_WEIGHTS, bc_rows
from uranium.shard import trainfeed as tf

STAGE = "imagine-compare"
CELL_STEPS = 10_000_000
CELL_WARMUP_PCT = 5
BASE, SMALL, LARGE, SEED2, ROLLOUT = "h6_5m", "h2_7m", "h15_0m", "h6_5m_seed2", "h6_5m_rollout"
HEADS = {BASE: [1024, 1024], SMALL: [512], LARGE: [2048, 2048], SEED2: [1024, 1024], ROLLOUT: [1024, 1024]}
NAMES = {BASE: "6.5M", SMALL: "2.7M", LARGE: "15.0M", SEED2: "6.5M seed 2", ROLLOUT: "6.5M + rolled-out states"}
MODES = ("train", "eval")
REAL = "real"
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
        return {BASE: self.seed, SMALL: self.seed, LARGE: self.seed, SEED2: self.seed + 1, ROLLOUT: self.seed}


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


def cmp_window(main: train.Data, device) -> CmpWindow:
    import torch

    rows = main.rows
    valid = ((rows["flags"] & tf.ROW_VALID) != 0) & ((rows["flags"] & tf.ROW_TRAIN) != 0)
    row, src, w, col = bc_rows(rows, rows["bc_weight"], valid)

    def T(a, dtype):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dtype).to(device)

    lanes, steps = valid.shape
    return CmpWindow(lanes, steps, main.bc_actions(0, main.steps), T(row, torch.long), T(src, torch.long), T(w, torch.float32), col,
                     torch.tensor(float(w.sum()), device=device))


def rollout_rows(lane, i, j: int, live):
    p = i - (j - 1)
    pc = p.clamp_min(0)
    return pc, (p >= 0) & live[lane, pc].bool()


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
    return lab, cell, o.type_mask, states


def head_nll(head, s, type_mask, lab, cell):
    lp = head(s.detach(), type_mask, {"action": lab.action, "loc": cell})["logp"].float()
    return -lp[:, 0], -lp[:, 1]


class CompareTrainer(train.Trainer):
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
        self.opt = torch.optim.AdamW(self.params, lr=train.lr_at(cfg, 0, self.decay), betas=train.BETAS, eps=train.EPS, weight_decay=cfg.weight_decay,
                                     **okw)
        self.cc = cc
        self.sources = list(sources)
        self.mode = mode
        self.init_from: dict | None = None
        self.cw: CmpWindow | None = None
        self.counters["eval"] = {}
        blob = json.dumps({"base": self.fp, "compare": asdict(cc), "sources": sorted(self.sources), "mode": mode}, sort_keys=True).encode()
        self.fp = hashlib.sha256(blob).hexdigest()

    def head_params(self) -> dict:
        return {k: sum(p.numel() for p in h.parameters()) for k, h in self.heads.items()}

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
            lab, cell, tm, states = got
            if evaluate:
                for name, head in self.heads.items():
                    for key, (s, w) in states.items():
                        t, loc = head_nll(head, s, tm, lab, cell)
                        v = torch.stack([(t * w).sum(), (loc * w).sum(), w.sum()]).double()
                        k = (name, key)
                        acc[k] = v if k not in acc else acc[k] + v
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
            for (name, key), v in acc.items():
                cur = ev.setdefault(name, {}).setdefault(key, [0.0, 0.0, 0.0])
                for j, x in enumerate(v.tolist()):
                    cur[j] += x
            self.counters["loss"].append(None)
        else:
            losses = {k: float(v.detach()) for k, v in acc.items()}
            finite = all(math.isfinite(v) for v in losses.values())
            norms = {}
            if acc and finite:
                self.opt.zero_grad(set_to_none=True)
                sum(acc.values()).backward()
                for name, head in self.heads.items():
                    norms[name] = float(torch.nn.utils.clip_grad_norm_(list(head.parameters()), self.cfg.grad_clip))
                    if not math.isfinite(norms[name]):
                        for p in head.parameters():
                            if p.grad is not None:
                                p.grad.zero_()
                for grp in self.opt.param_groups:
                    grp["lr"] = lr
                self.opt.step()
            elif not finite:
                self.counters["skipped"] += 1
            self.counters["loss"].append(sum(losses.values()) if finite and losses else None)
            last.update({"lr": lr, "loss": losses, "grad_norm": norms, "skipped": not finite})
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


def nll_table(meta: dict) -> dict:
    ev = meta["counters"]["eval"]
    params = meta.get("heads", {})
    rows = {}
    for name in HEADS:
        per = {}
        for key, (t, loc, w) in sorted(ev.get(name, {}).items()):
            per[key] = {"type": t / w if w > 0 else None, "loc": loc / w if w > 0 else None, "weight": w}
        rolled = [v["type"] for k, v in per.items() if k != REAL and v["type"] is not None]
        rows[name] = {"head": NAMES[name], "params": params.get(name), "by_state": per, "type": per.get(REAL, {}).get("type"),
                      "rolled_type": sum(rolled) / len(rolled) if rolled else None}
    base, seed2 = rows[BASE]["type"], rows[SEED2]["type"]
    if base is None or seed2 is None:
        raise ValueError("no BC label weight in the evaluation: nothing to judge")
    noise = abs(base - seed2)
    for r in rows.values():
        r["vs_base"] = None if r["type"] is None else r["type"] - base
        r["rolled_vs_base"] = None if r["rolled_type"] is None or rows[BASE]["rolled_type"] is None else r["rolled_type"] - rows[BASE]["rolled_type"]
    sizes = [(rows[k]["type"], k) for k in (SMALL, BASE, LARGE) if rows[k]["type"] is not None]
    best_nll, best = min(sizes)
    size = NAMES[best] if best != BASE and base - best_nll > noise else NAMES[BASE]
    roll = rows[ROLLOUT]
    return {"rows": rows, "noise": noise, "size_verdict": size,
            "rollout": {"real_vs_base": roll["vs_base"], "rolled_vs_base": roll["rolled_vs_base"],
                        "real_beyond_noise": roll["vs_base"] is not None and abs(roll["vs_base"]) > noise,
                        "rolled_beyond_noise": roll["rolled_vs_base"] is not None and abs(roll["rolled_vs_base"]) > noise},
            "eval": {"step": meta["step"], "init_from": meta.get("init_from"), "sources": meta.get("sources")}}


def markdown(t: dict) -> str:
    def f(v, sign=False):
        return "-" if v is None else (f"{v:+.4f}" if sign else f"{v:.4f}")

    out = ["| head | params | action type NLL (real) | vs 6.5M | location NLL (real) | action type NLL (rolled-out, mean) | vs 6.5M |",
           "|---|---|---|---|---|---|---|"]
    for r in t["rows"].values():
        loc = r["by_state"].get(REAL, {}).get("loc")
        out.append(f"| {r['head']} | {r['params'] if r['params'] is not None else '-'} | {f(r['type'])} | {f(r['vs_base'], True)} | {f(loc)} | "
                   f"{f(r['rolled_type'])} | {f(r['rolled_vs_base'], True)} |")
    ro = t["rollout"]
    out += ["", f"- noise width (|6.5M - 6.5M seed 2|, action type NLL, real states): {t['noise']:.4f}",
            f"- size (041-R35 ③): {t['size_verdict']} (the best of 2.7M, 6.5M, 15.0M only if it beats 6.5M by more than the noise width, else 6.5M)",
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
    from uranium.shard import split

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
    stop.install_stop_handler(STAGE)
    tr = CompareTrainer(cfg, items, torch.device(a.backend), cc, data.sources, mode, net_sizes=net_sizes, bins=bins, pre_of=train.map_pre_of(),
                        provisional=a.provisional, subset=train.subset_digest(units))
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
                     take=TakeOver.force() if a.take_over else NO_TAKE_OVER, tag=STAGE)
    try:
        return s.train(tr)
    finally:
        tr.close()


def report_main(a) -> int:
    meta = json.loads((Path(a.eval) / train.STATE).read_text(encoding="utf-8"))
    if meta.get("stage") != STAGE or meta.get("mode") != "eval":
        print(f"{a.eval}: not a {STAGE} eval checkpoint", file=sys.stderr)
        return 2
    t = nll_table(meta)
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
