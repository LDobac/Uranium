"""Gate metric tools (050-R11, 036 §6, gate metrics plan): run a checkpoint pass, then report, compare, half-round, dagger, branch, understanding, bunker and tables."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from uranium.diag.gate import stats as gs

DATA = ("half_round", "half_round_bc", "test", "val", "train")
KEEP = ("all", "human", "bot", "public_bot")
START_SET = {"human": "human", "public_bot": "public_bot"}


def _items(a):
    from uranium import train
    from uranium.shard import loader as ld
    from uranium.shard import split
    from uranium.storage.config import StorageConfig

    def root():
        return a.data_root or StorageConfig.from_env().shared

    folders = [Path(p) for p in a.folders] if a.folders else train.data_folders(train.DataCfg(**({"root": a.shard_root} if a.shard_root else {})), root())
    items = ld.catalog(folders)
    if getattr(a, "val_list", None):
        from uranium.diag.gate import round_eval
        from uranium.shard.hashlist import read_hash_list

        if a.list:
            raise ValueError("--val-list and --list are exclusive")
        return round_eval.fixed_val_items(items, split.load_rules(root()), read_hash_list(a.val_list))
    if a.list:
        keep = {x.strip() for x in Path(a.list).read_text(encoding="utf-8").splitlines() if x.strip()}
        return [it for it in items if it.key[0] in keep or split.unit_of(it.meta) in keep], f"list:{Path(a.list).name}"
    out = split.select(items, split.load_rules(root()))
    if a.data not in out:
        raise ValueError(f"no {split.HALF_ROUND_BC_UNITS.name}: draw the stage 2 BC half-round sample once with split half-round --bc (040-R5, 041-R14)")
    return out[a.data], a.data


def _cfg_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def _maps(a, items: list):
    if a.no_maps:
        if a.missing_maps is not None:
            raise ValueError("--no-maps and --missing-maps are exclusive")
        return None, None
    from uranium import train

    pre_of = train.map_pre_of()
    missing = train.missing_precompute(items, pre_of)
    if missing is not None and not missing.names:
        raise ValueError(train.refusal(missing))
    games = missing.games if missing is not None else 0
    if games != (a.missing_maps or 0):
        raise ValueError((train.refusal(missing) if missing is not None else "every map of the games has its precompute (031)")
                         + f"; --missing-maps {a.missing_maps if a.missing_maps is not None else 'not given'}, games without map precompute {games}")
    return pre_of, {"games": games, "maps": sorted(missing.names) if missing is not None else []}


def cmd_run(a) -> int:
    import torch

    from uranium import device as udev
    from uranium.diag.gate import load as gl
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import starts as gst
    from uranium.model.world import WMConfig
    from uranium.train import alloc_default

    backend = udev.detect() if torch.device(a.device).type == "cuda" else "cpu"
    if backend == "cuda":
        alloc_default()
    udev.configure(backend)
    udev.infer_defaults(backend)
    udev.gate_defaults(a.device)
    wm = _cfg_json(a.wm_config)
    loaded = gl.load(a.ckpt, a.device, WMConfig(**wm) if wm else None, _cfg_json(a.belief_config))
    items, tag = _items(a)
    pre_of, missing = _maps(a, items)
    cfg = gm.GateCfg(lanes=a.lanes, steps=a.steps, segment=a.segment, save_every=a.save_every, seed=a.seed, probe_rows=a.probe_rows, policy=a.policy,
                     cond=a.cond, latent=a.latent)
    starts = gst.read(a.starts) if a.starts else []
    feed_opt = None
    if a.extra_sources:
        from uranium.shard import trainfeed

        feed_opt = {"sources": trainfeed.SOURCE_TABLE + tuple(a.extra_sources)}
    p = gm.GatePass(loaded, items, a.device, a.out, cfg, starts=starts, pre_of=pre_of, feed_opt=feed_opt, data_tag=tag, missing_maps=missing)
    p.resume()
    from uranium.storage import stop

    stop.install_stop_handler("gate")
    try:
        done = p.run(a.max_windows, stop.stop_requested)
    finally:
        p.close()
    print(json.dumps({"out": str(a.out), "done": done, "windows": p.windows, "units": p.n_units}))
    return 0


def _keep(name):
    from uranium.diag.gate import report as gr

    return {"all": None, "human": gr.human, "bot": lambda u: not gr.human(u), "public_bot": gr.public_bot}[name]


def _dump(d, out):
    from uranium.diag.gate import report as gr

    s = json.dumps(gr.strip(d), ensure_ascii=False, indent=1, allow_nan=True)
    if out:
        Path(out).write_text(s + "\n", encoding="utf-8")
    else:
        sys.stdout.write(s + "\n")


def _baseline(a, run):
    if not a.pool:
        return None
    from uranium.diag.gate import marginal

    return marginal.baseline(run, a.pool, a.window_s, seed=a.seed)


def _ridge(a):
    if not a.ridge:
        return None
    from uranium.diag.gate import trainstats as ts

    return ts.read_ridge(a.ridge)


def cmd_report(a) -> int:
    from uranium.diag.gate import report as gr

    run = gr.Run(a.run)
    _dump(gr.report(run, _keep(a.keep), None, _baseline(a, run), a.boot, a.seed, _ridge(a), START_SET.get(a.keep, "all")), a.out)
    return 0


def cmd_understanding(a) -> int:
    from uranium.diag.gate import report as gr
    from uranium.diag.gate import understand as gu

    _dump(gu.understanding(gr.Run(a.run), _keep(a.keep), a.boot, a.seed), a.out)
    return 0


def cmd_bunker(a) -> int:
    from uranium.diag.gate import report as gr
    from uranium.diag.gate import understand as gu

    _dump(gu.bunker_prior(gr.Run(a.run), _keep(a.keep), a.boot, a.seed), a.out)
    return 0


def cmd_compare(a) -> int:
    from uranium.diag.gate import report as gr

    cur, ref = gr.Run(a.cur), gr.Run(a.ref)
    _dump(gr.compare_full(cur, ref, _keep(a.keep), None, _baseline(a, cur), a.boot, a.seed, _ridge(a), _baseline(a, ref), START_SET.get(a.keep, "all")), a.out)
    return 0


def cmd_half_round(a) -> int:
    from uranium.diag.gate import report as gr

    _dump(gr.half_round(gr.Run(a.prev), gr.Run(a.cur), a.boot, a.seed, a.stage), a.out)
    return 0


def cmd_dagger(a) -> int:
    from uranium.diag.gate import report as gr

    _dump(gr.dagger_round(gr.Run(a.run), gr.Run(a.prev) if a.prev else None, a.boot, a.seed), a.out)
    return 0


def cmd_dagger_list(a) -> int:
    from uranium.diag.gate import round_eval
    from uranium.shard import loader as ld
    from uranium.shard import split
    from uranium.shard.hashlist import read_hash_list, write_hash_list
    from uranium.storage.config import StorageConfig

    root = a.data_root or StorageConfig.from_env().shared
    units = round_eval.dagger_val_units(ld.catalog([Path(p) for p in a.folders]), split.load_rules(root))
    if a.out.exists():
        if read_hash_list(a.out) != units:
            raise ValueError(f"{a.out}: the fixed list already holds other games (K483: one list for every round)")
    else:
        write_hash_list(a.out, units)
    print(json.dumps({"out": str(a.out), "games": len(units), "data": round_eval.list_tag(units)}))
    return 0


def cmd_round_report(a) -> int:
    from uranium.diag.gate import round_eval
    from uranium.fsutil import write_durable

    from uranium.runner.dagger import ROUNDS

    if not 1 <= a.round <= ROUNDS:
        raise ValueError(f"--round {a.round} outside 1..{ROUNDS} (041-R22 ⑤)")
    if a.prev_stage is None or a.prev_score is None:
        raise ValueError("give --prev-stage and --prev-score together: round 1 compares with the teacher mix end checkpoint's own gate_oss "
                         "300 games and score run (K511), later rounds with the previous round")
    current = round_eval.read_stage(a.stage)
    previous = round_eval.read_stage(a.prev_stage)
    stage_two = round_eval.read_stage(a.stage_two) if a.stage_two else None
    agreement = round_eval.agreement(current, a.score, previous, a.prev_score, a.boot, a.seed)
    text = round_eval.markdown(current, previous, stage_two, agreement, round_eval.prev_label(a.round))
    if a.out:
        write_durable(a.out, text.encode("utf-8"))
    else:
        sys.stdout.write(text)
    return 0


def cmd_self_ratio(a) -> int:
    from uranium.diag.gate import report as gr

    _dump(gr.self_game_ratio(gr.Run(a.self_run), gr.Run(a.corpus), a.boot, a.seed), a.out)
    return 0


def cmd_branch(a) -> int:
    from uranium.diag.gate import branch as gb
    from uranium.diag.gate import report as gr

    _dump(gb.branch_report(gr.Run(a.run), a.job, a.manifest, a.boot, a.seed, event_sign=a.event_sign), a.out)
    return 0


def _ref(spec: str):
    from uranium.diag.gate import tables as gt

    name, _, v = spec.partition("=")
    parts = v.split(",")
    if re.fullmatch(r"\d+/\d+", parts[0]):
        out = {}
        for i, x in enumerate(parts):
            label, _, wn = x.rpartition(":") if i else ("전체", "", x)
            if not re.fullmatch(r"\d+/\d+", wn) or not label:
                raise ValueError(f"--ref {spec!r}: expected name=W/N[,row:W/N...]")
            w, n = wn.split("/")
            out[label] = (int(w), int(n))
        return name, out
    return name, gt.read_games(Path(v))


def cmd_tables(a) -> int:
    from uranium.diag.gate import tables as gt

    out = []
    if a.games:
        refs = dict(_ref(s) for s in a.ref or [])
        title = "표 A. 공개 봇 300판" + (f" ({gt.SEARCH[a.search]})" if a.search else "")
        out.append(gt.md_table_a(gt.table_a(gt.read_games(a.games), refs), title))
    if a.compare:
        cmp = json.loads(Path(a.compare).read_text(encoding="utf-8"))
        br = json.loads(Path(a.branch).read_text(encoding="utf-8")) if a.branch else None
        bref = json.loads(Path(a.branch_ref).read_text(encoding="utf-8")) if a.branch_ref else None
        out.append(gt.md_table_b(gt.table_b(cmp, br, bref)))
    if a.table_c:
        out.append(gt.md_table_c(json.loads(Path(a.table_c).read_text(encoding="utf-8"))))
    if a.table_d:
        out.append(gt.md_table_d(json.loads(Path(a.table_d).read_text(encoding="utf-8"))))
    text = "\n".join(out)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def cmd_starts(a) -> int:
    from uranium.diag.gate import starts as gst

    items, tag = _items(a)
    pre_of = None
    if not a.no_maps:
        from uranium import train
        pre_of = train.map_pre_of()
    s = gst.gate_starts(items, trigger=a.trigger, interval=a.interval, every=a.every, seed=a.seed, pre_of=pre_of, sets=tuple(a.sets))
    gst.write(a.out, s, data=tag)
    per = {n: {g: sum(x["sets"].get(n) == g for x in s) for g in ("trigger", "interval")} for n in a.sets}
    print(json.dumps({"starts": len(s), "sets": per, "units": len(items), "data": tag}))
    return 0


def cmd_trainstats(a) -> int:
    from uranium.diag.gate import trainstats as ts
    from uranium.storage import stop

    items, _ = _items(a)
    items = ts.pick_games(items, a.games, a.games_seed)
    bins = _bins(a)
    pre_of = None
    if not a.no_maps:
        from uranium import train
        pre_of = train.map_pre_of()
    c = ts.Collect(items, bins, a.out, every=a.every, seed=a.games_seed, pre_of=pre_of, save_every=a.save_every, ridge=not a.pool_only)
    c.resume()
    stop.install_stop_handler("gate-trainstats")
    try:
        done = c.run(a.max_games, stop.stop_requested)
    finally:
        c.close()
    print(json.dumps({"out": str(a.out), "done": done, "games": c.done, "of": len(items)}))
    if done and not a.pool_only:
        print(json.dumps(ts.fit(a.out)))
    return 0


def _bins(a):
    from uranium.shard import wmtargets as wt

    return wt.Bins.from_dict(json.loads(Path(a.bins).read_text(encoding="utf-8")))


def _data_args(p):
    p.add_argument("--data", choices=DATA, default="test")
    p.add_argument("--list", type=Path, help="keep only games whose sha256 or split unit is in this file")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--shard-root", help="shard root under the shared folder (DataCfg.root)")
    p.add_argument("--folders", nargs="*", help="shard part folders, instead of the shared shard root")


def _boot_args(p):
    p.add_argument("--boot", type=int, default=gs.BOOT)
    p.add_argument("--seed", type=int, default=gs.BOOT_SEED)
    p.add_argument("--out", type=Path)


def main(argv=None) -> int:
    from uranium import env

    env.load()
    env.apply_malloc()
    env.apply_malloc_arenas()
    ap = argparse.ArgumentParser(prog="python -m uranium.diag.gate", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="checkpoint pass over a data share, resumable")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--wm-config", type=Path, help="JSON of WMConfig fields when the checkpoint differs from the default")
    p.add_argument("--belief-config", type=Path, help="JSON of belief keyword sizes when the checkpoint differs from the default")
    p.add_argument("--starts", type=Path, help="JSONL start points (rep, persp, step, group)")
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--segment", type=int, default=16)
    p.add_argument("--save-every", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-windows", type=int)
    p.add_argument("--no-maps", action="store_true", help="score without map input; recorded in the result")
    p.add_argument("--missing-maps", type=int, help="go on although exactly this many games have no map precompute (031)")
    p.add_argument("--extra-sources", nargs="*", help="source names added to the feed source table (test data)")
    p.add_argument("--policy", action="store_true", help="also run the policy heads with the data labels: BC NLL and greedy action agreement, type only and type + target + position (stage ② half round, ②-6)")
    p.add_argument("--cond", choices=("truth", "sample"), default="truth",
                   help="world model belief condition in the loss rows: truth (privileged answer) or sample (the model's own belief sample, R5 short compare, K260)")
    p.add_argument("--latent", action="store_true", help="also the x (latent) prediction loss against the EMA encoder, per distance (short compare, K258)")
    p.add_argument("--probe-rows", type=int, default=0, help="[g, r] rows kept per game for the ①-11 understanding probe (100 = old probe), 0 = off")
    _data_args(p)
    p.add_argument("--val-list", type=Path, help="fixed validation list: dagger-list (K483) or compare subset --share val (K521); every listed game, validation share only")
    p.set_defaults(fn=cmd_run)
    for name, fn, args in (("report", cmd_report, ("run",)), ("compare", cmd_compare, ("cur", "ref"))):
        p = sub.add_parser(name)
        for x in args:
            p.add_argument(f"--{x}", type=Path, required=True)
        p.add_argument("--keep", choices=KEEP, default="all")
        p.add_argument("--pool", type=Path, help="finished trainstats folder: the ±window baseline (①-9)")
        p.add_argument("--ridge", type=Path, help="trainstats folder with ridge.npz: the ①-1 current-answer ridge baseline")
        p.add_argument("--window-s", type=float, default=60.0)
        _boot_args(p)
        p.set_defaults(fn=fn)
    for name, fn, hp in (("understanding", cmd_understanding, "①-11 understanding re-probe Q1-Q13 from a run made with --probe-rows (K476)"),
                         ("bunker", cmd_bunker, "②-5 bunker prior and mask over zerg-opponent games, every step a decision (K477)")):
        p = sub.add_parser(name, help=hp)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--keep", choices=KEEP, default="all")
        _boot_args(p)
        p.set_defaults(fn=fn)
    p = sub.add_parser("half-round", help="stop candidate: stage 1 = ①-7 and ①-8, stage 2 = BC validation NLL (runs with --policy)")
    p.add_argument("--prev", type=Path, required=True)
    p.add_argument("--cur", type=Path, required=True)
    p.add_argument("--stage", type=int, choices=(1, 2), default=1)
    _boot_args(p)
    p.set_defaults(fn=cmd_half_round)
    p = sub.add_parser("dagger", help="②-6 DAgger round: action agreement with the data labels (teacher labels on DAgger validation games), vs the previous round")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--prev", type=Path)
    _boot_args(p)
    p.set_defaults(fn=cmd_dagger)
    p = sub.add_parser("round-report", help="DAgger round table A and teacher agreement (050-R11)")
    p.add_argument("--round", type=int, required=True, help="DAgger round number (1..5)")
    p.add_argument("--stage", type=Path, required=True, help="current gate_oss stage directory after eval-status")
    p.add_argument("--prev-stage", type=Path, help="previous round's gate_oss stage directory; round 1: the teacher mix end checkpoint's (K511)")
    p.add_argument("--stage-two", type=Path, help="stage ② final gate_oss stage directory, when available")
    p.add_argument("--score", type=Path, required=True, help="finished `run --policy --val-list` of this round's checkpoint (K483)")
    p.add_argument("--prev-score", type=Path, help="the previous round (round 1: teacher mix end) checkpoint's run on the same --val-list")
    _boot_args(p)
    p.set_defaults(fn=cmd_round_report)
    p = sub.add_parser("dagger-list", help="fixed DAgger validation game list (K483): DAgger games with BC labels in the validation share")
    p.add_argument("--folders", nargs="+", required=True, help="DAgger shard part folders")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--out", type=Path, required=True, help="list file; an existing list must hold the same games")
    p.set_defaults(fn=cmd_dagger_list)
    p = sub.add_parser("self-ratio")
    p.add_argument("--self-run", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    _boot_args(p)
    p.set_defaults(fn=cmd_self_ratio)
    p = sub.add_parser("branch")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--event-sign", type=float, default=-1.0)
    _boot_args(p)
    p.set_defaults(fn=cmd_branch)
    p = sub.add_parser("tables")
    p.add_argument("--games", type=Path, help="normalized game records JSONL (table A)")
    p.add_argument("--ref", nargs="*", help="name=FILE.jsonl, or name=W/N[,row:W/N...] (row = table A row such as ZZZKBot)")
    p.add_argument("--search", choices=("on", "off"), help="stage ④ on: table A title for search on / search off")
    p.add_argument("--compare", type=Path, help="compare JSON (table B)")
    p.add_argument("--branch", type=Path, help="branch JSON (table B ①-4·①-5)")
    p.add_argument("--branch-ref", type=Path, help="branch JSON of the stage ① end checkpoint (table B stage ① end and difference columns)")
    p.add_argument("--table-c", type=Path)
    p.add_argument("--table-d", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(fn=cmd_tables)
    p = sub.add_parser("starts", help="gate start points per set (all for ①-1, human and public_bot for ①-9): search-trigger steps and fixed-interval steps")
    p.add_argument("--sets", nargs="+", default=["all", "human", "public_bot"], choices=["all", "human", "public_bot"])
    p.add_argument("--trigger", type=int, default=5000)
    p.add_argument("--interval", type=int, default=5000)
    p.add_argument("--every", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-maps", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    _data_args(p)
    p.add_argument("--val-list", type=Path, help="draw only on this fixed validation list, the one gate run --val-list measures (short compare, K521)")
    p.set_defaults(fn=cmd_starts)
    p = sub.add_parser("trainstats", help="training-share pool for the ①-9 baseline and ridge statistics for ①-1 (K471), resumable")
    p.add_argument("--bins", type=Path, required=True, help="bins.json of the measured checkpoint")
    p.add_argument("--games", type=int, default=10000)
    p.add_argument("--games-seed", type=int, default=0)
    p.add_argument("--every", type=int, default=40)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-games", type=int)
    p.add_argument("--pool-only", action="store_true")
    p.add_argument("--no-maps", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    _data_args(p)
    p.set_defaults(fn=cmd_trainstats, data="train")
    a = ap.parse_args(argv)
    np.seterr(all="ignore")
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
