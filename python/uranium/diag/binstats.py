"""Value bin statistics over the train share and the world model / belief bin table (035 §2.1-2.2, 035-R2, 035-R3, 036: count bins to p99.9, log 64 bins).

collect: per-part partial counts (resumable, one file per shard part, per source inside), part list in parts.json.
merge:   exact sum of partial counts, fails on a missing part unless --partial.
table:   bin table TOML from merged counts.
sizes:   output widths and parameter counts from a bin table.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import socket
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from uranium import tables

TABLE_FILE = tables.TABLES / "wm_bins.toml"
TABLE_VERSION = 1
PERCENTILE = 0.999
LOG_BINS = 64
UPGRADE_BINS = 4
BINARY_BINS = 2
MAP_BINS = 16
TIME, RESOURCE, SUPPLY, UPGRADE, BINARY, COUNT, MAP = "time", "resource", "supply", "upgrade", "binary", "count", "map"
LOG_KINDS = (TIME, RESOURCE, SUPPLY)
MODE_INT, MODE_REPS = "int", "reps"
UPGRADES, TECHS = 63, 47
KEY_SHIFT = 40
KEY_BIAS = 1 << 39
GROUPS = ("priv", "self")
PART_LIST = "parts.json"


def priv_kinds(n_priv: int = 383) -> list[str]:
    out = [RESOURCE] * 2 + [SUPPLY] * 3 + [UPGRADE] * UPGRADES + [BINARY] * TECHS
    if n_priv - len(out) <= 0 or (n_priv - len(out)) % 2:
        raise ValueError(f"privileged {n_priv} values: unit counts do not pair up (035 §2.1)")
    return out + [COUNT] * (n_priv - len(out))


def self_kinds(dims: dict) -> list[str]:
    obs = int(dims["self_visible"])
    head = [TIME] * 2 + [RESOURCE] * 2 + [SUPPLY] * 3 + [UPGRADE] * UPGRADES + [BINARY] * (TECHS + TECHS + UPGRADES)
    own = int(dims["self_scalar"]) - len(head) - obs
    if own <= 0 or own % 2:
        raise ValueError(f"self scalar {dims['self_scalar']}: own unit counts do not pair up (035 §2.2)")
    return head + [COUNT] * (own + obs) + [COUNT] * obs + [MAP] * int(dims["self_map"])


def stat_columns(dims: dict) -> int:
    return int(dims["privileged"]) + int(dims["self_scalar"]) + int(dims["self_visible"])


def encode(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(values, np.int64)
    col = np.broadcast_to(np.arange(v.shape[-1], dtype=np.int64), v.shape)
    keys = (col << KEY_SHIFT) | (v + KEY_BIAS)
    return np.unique(keys.ravel(), return_counts=True)


def decode(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(keys, np.int64)
    return k >> KEY_SHIFT, (k & ((1 << KEY_SHIFT) - 1)) - KEY_BIAS


def add(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    parts = [p for p in parts if p[0].size]
    if not parts:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    k = np.concatenate([p[0] for p in parts])
    c = np.concatenate([np.asarray(p[1], np.int64) for p in parts])
    u, inv = np.unique(k, return_inverse=True)
    out = np.zeros(u.size, np.int64)
    np.add.at(out, inv, c)
    return u.astype(np.int64), out


class Stats:
    def __init__(self):
        self.src: dict[str, dict] = {}

    def entry(self, s: str) -> dict:
        return self.src.setdefault(s, {"pieces": [], "views": 0, "steps": 0})

    def add_rows(self, s: str, values: np.ndarray) -> None:
        e = self.entry(s)
        e["pieces"].append(encode(values))
        e["views"] += 1
        e["steps"] += int(values.shape[0])
        if len(e["pieces"]) >= 64:
            e["pieces"] = [add(e["pieces"])]

    def add_counts(self, s: str, keys, counts, views: int, steps: int) -> None:
        e = self.entry(s)
        e["pieces"].append((np.asarray(keys, np.int64), np.asarray(counts, np.int64)))
        e["views"] += int(views)
        e["steps"] += int(steps)

    def merge(self, other: "Stats") -> "Stats":
        for s, e in other.src.items():
            k, c = add(e["pieces"])
            self.add_counts(s, k, c, e["views"], e["steps"])
        return self

    def final(self) -> dict:
        return {s: (*add(e["pieces"]), e["views"], e["steps"]) for s, e in sorted(self.src.items())}

    def save(self, path: Path, info: dict) -> None:
        arrays, sources = {}, []
        for i, (s, (k, c, v, n)) in enumerate(self.final().items()):
            arrays[f"k{i}"], arrays[f"c{i}"] = k, c
            sources.append({"src": s, "views": v, "steps": n})
        meta = dict(info, sources=sources)
        path = Path(path)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), np.uint8), **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> tuple["Stats", dict]:
        with np.load(path) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            st = cls()
            for i, s in enumerate(meta["sources"]):
                st.add_counts(s["src"], z[f"k{i}"], z[f"c{i}"], s["views"], s["steps"])
        return st, meta


def view_rows(ctx, reader, entry, meta: dict) -> np.ndarray:
    from uranium import wmlabel as wl
    from uranium.shard.loader import branch_first_step

    g = wl.game_from_shard(ctx, reader, entry, meta=meta, self_state=True)
    try:
        n = g.n_steps
        first = min(branch_first_step(meta), n)
        steps = np.arange(first, n, dtype=np.uint32)
        out = wl.targets(ctx, [g], np.zeros(steps.size, np.uint32), steps, want={"priv", "self_scalar", "self_visible"})
    finally:
        g.close()
    return np.concatenate([out["priv"].astype(np.int64), out["self_scalar"].astype(np.int64), out["self_visible"].astype(np.int64)], 1)


def collect_part(part: Path, rules, ctx, limit: int | None = None, keys: set | None = None) -> tuple[Stats, dict]:
    from uranium import shard as sh
    from uranium.shard import split

    r = sh.Reader(part)
    st = Stats()
    skipped = {}
    entries = r.entries if limit is None else r.entries[:limit]
    for e in entries:
        if keys is not None and e.key not in keys:
            continue
        m = r.meta(e)
        s = split.share(m, rules)
        if s != split.TRAIN:
            skipped[s] = skipped.get(s, 0) + 1
            continue
        st.add_rows(str(m.get("src", "")), view_rows(ctx, r, e, m))
    return st, {"part": part.name, "entries": len(entries), "skipped": skipped}


def part_dirs(root: Path) -> list[Path]:
    out = [p for p in Path(root).iterdir() if p.is_dir() and p.name.startswith("part_") and (p / "index.bin").exists()]
    return sorted(out, key=lambda p: int(p.name.split("_", 1)[1]))


def _claim(path: Path, tag: str) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(tag)
    return True


def _worker(root: str, out: str, shared: str, tag: str, limit: int | None, only: tuple[str, ...]) -> None:
    from uranium import wmlabel as wl
    from uranium.shard import split

    rules = split.load_rules(Path(shared))
    ctx = wl.Context()
    out_p = Path(out)
    for part in part_dirs(Path(root)):
        if only and part.name not in only:
            continue
        res = out_p / "parts" / f"{part.name}.npz"
        if res.exists() or not _claim(out_p / "claims" / part.name, tag):
            continue
        t0 = time.time()
        st, info = collect_part(part, rules, ctx, limit)
        info.update(seconds=round(time.time() - t0, 1), limit=limit)
        st.save(res, info)
        print(f"{part.name} {info['entries']} views {info['seconds']} s", flush=True)


def release_stale(out: Path, tag: str) -> list[str]:
    freed = []
    cd = out / "claims"
    for c in sorted(cd.iterdir()):
        if c.read_text(encoding="utf-8").strip() == tag and not (out / "parts" / f"{c.name}.npz").exists():
            c.unlink()
            freed.append(c.name)
    return freed


def cmd_collect(a) -> None:
    out = Path(a.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    (out / "claims").mkdir(parents=True, exist_ok=True)
    only = tuple(x for x in a.parts.split(",") if x)
    write_part_list(out, [p.name for p in part_dirs(Path(a.root)) if not only or p.name in only])
    tag = a.tag or socket.gethostname()
    freed = release_stale(out, tag)
    if freed:
        print(f"released {len(freed)} unfinished claims of {tag}", flush=True)
    procs = [mp.Process(target=_worker, args=(a.root, a.out, a.shared, tag, a.limit, only)) for _ in range(a.jobs)]
    for p in procs:
        p.start()
    bad = 0
    for p in procs:
        p.join()
        bad += p.exitcode != 0
    if bad:
        sys.exit(f"{bad} worker(s) failed")


def write_part_list(out: Path, names: list[str]) -> None:
    path = Path(out) / PART_LIST
    names = sorted(names)
    if path.exists():
        have = json.loads(path.read_text(encoding="utf-8"))
        if have != names:
            raise SystemExit(f"{path}: part list differs from this run ({len(have)} vs {len(names)} parts), use another --out")
        return
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(names), encoding="utf-8")
    os.replace(tmp, path)


def merge_dir(out: Path, root: Path | None = None, partial: bool = False) -> tuple[Stats, list[dict]]:
    files = sorted((Path(out) / "parts").glob("part_*.npz"))
    if not partial:
        if root is not None:
            want = {p.name for p in part_dirs(root)}
        elif (Path(out) / PART_LIST).exists():
            want = set(json.loads((Path(out) / PART_LIST).read_text(encoding="utf-8")))
        else:
            raise SystemExit(f"{Path(out) / PART_LIST} missing: give --root or --partial")
        missing = want - {f.stem for f in files}
        if missing:
            raise SystemExit(f"{len(missing)} parts missing, e.g. {sorted(missing)[:5]}")
    total, infos = Stats(), []
    for f in files:
        st, meta = Stats.load(f)
        total.merge(st)
        infos.append(meta)
    return total, infos


def cmd_merge(a) -> None:
    total, infos = merge_dir(Path(a.out), Path(a.root) if a.root else None, a.partial)
    info = {"parts": len(infos), "skipped": {}, "entries": sum(i["entries"] for i in infos)}
    for i in infos:
        for s, n in i["skipped"].items():
            info["skipped"][s] = info["skipped"].get(s, 0) + n
    total.save(Path(a.merged), info)
    for s, (k, c, v, n) in total.final().items():
        print(f"{s}: {v} views, {n} steps")


def column_hist(keys: np.ndarray, counts: np.ndarray, n_cols: int) -> list[tuple[np.ndarray, np.ndarray]]:
    col, val = decode(keys)
    order = np.lexsort((val, col))
    col, val, cnt = col[order], val[order], np.asarray(counts, np.int64)[order]
    cuts = np.searchsorted(col, np.arange(n_cols + 1))
    return [(val[cuts[i]:cuts[i + 1]], cnt[cuts[i]:cuts[i + 1]]) for i in range(n_cols)]


def percentile(vals: np.ndarray, cnt: np.ndarray, q: float = PERCENTILE) -> int:
    if vals.size == 0:
        return 0
    cum = np.cumsum(cnt)
    return int(vals[int(np.searchsorted(cum, q * cum[-1], side="left"))])


def log_reps(top: float, n: int = LOG_BINS) -> list[float]:
    top = max(float(top), 1.0)
    r = [float(np.float32(math.expm1(i * math.log1p(top) / (n - 1)))) for i in range(n)]
    r[0] = 0.0
    return r


def map_reps(n: int = MAP_BINS) -> list[float]:
    return [float(np.float32(i / (n - 1))) for i in range(n)]


def build_table(keys: np.ndarray, counts: np.ndarray, dims: dict, meta: dict) -> dict:
    n_priv = int(dims["privileged"])
    kinds = {"priv": priv_kinds(n_priv), "self": self_kinds(dims)}
    hist = column_hist(keys, counts, stat_columns(dims))
    col_of = {"priv": lambda v: v, "self": lambda v: n_priv + v}
    reps = {"map16": map_reps()}
    out = {"version": TABLE_VERSION, "meta": meta, "reps": reps}
    for grp in GROUPS:
        mode, n_bins, rep, p999, vmax = [], [], [], [], []
        for v, k in enumerate(kinds[grp]):
            if k == MAP:
                mode.append(MODE_REPS)
                n_bins.append(MAP_BINS)
                rep.append("map16")
                p999.append(-1)
                vmax.append(-1)
                continue
            vals, cnt = hist[col_of[grp](v)]
            if vals.size and vals[0] < 0:
                raise ValueError(f"{grp} value {v} ({k}): negative raw value {int(vals[0])}")
            p, top = percentile(vals, cnt), int(vals[-1]) if vals.size else 0
            p999.append(p)
            vmax.append(top)
            if k in LOG_KINDS:
                name = f"{grp}_{v}"
                reps[name] = log_reps(p)
                mode.append(MODE_REPS)
                n_bins.append(LOG_BINS)
                rep.append(name)
            elif k == UPGRADE:
                mode.append(MODE_INT)
                n_bins.append(UPGRADE_BINS)
                rep.append("")
            elif k == BINARY:
                mode.append(MODE_INT)
                n_bins.append(BINARY_BINS)
                rep.append("")
            else:
                mode.append(MODE_INT)
                n_bins.append(p + 2)
                rep.append("")
        out[grp] = {"kind": kinds[grp], "mode": mode, "n_bins": n_bins, "reps": rep, "p999": p999, "max": vmax}
    return out


def _toml_value(x) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        return repr(float(x))
    if isinstance(x, str):
        return json.dumps(x, ensure_ascii=False)
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in x) + "]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k} = {_toml_value(v)}" for k, v in x.items()) + "}"
    raise TypeError(f"no TOML form for {type(x)}")


def to_toml(t: dict) -> str:
    lines = [f"version = {t['version']}", "", "[meta]"]
    for k, v in t["meta"].items():
        lines.append(f"{k} = {_toml_value(v)}")
    for grp in GROUPS:
        lines += ["", f"[{grp}]"]
        for k, v in t[grp].items():
            lines.append(f"{k} = {_toml_value(v)}")
    lines += ["", "[reps]"]
    for k, v in t["reps"].items():
        lines.append(f"{k} = {_toml_value(v)}")
    return "\n".join(lines) + "\n"


def load_table(path: Path = TABLE_FILE) -> dict:
    t = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if t.get("version") != TABLE_VERSION:
        raise ValueError(f"{path}: bin table version {t.get('version')}, expected {TABLE_VERSION}")
    for grp in GROUPS:
        g = t[grp]
        n = len(g["kind"])
        if any(len(g[k]) != n for k in ("mode", "n_bins", "reps")):
            raise ValueError(f"{path}: [{grp}] columns differ in length")
        for v, (m, b, r) in enumerate(zip(g["mode"], g["n_bins"], g["reps"])):
            if b < 2 or m not in (MODE_INT, MODE_REPS) or (m == MODE_REPS) != bool(r) or (r and len(t["reps"][r]) != b):
                raise ValueError(f"{path}: [{grp}] value {v} has a bad bin entry")
    return t


def bin_table(t: dict, grp: str):
    from uranium import wmlabel as wl

    g = t[grp]
    modes = [wl.BIN_REPS if m == MODE_REPS else wl.BIN_INT for m in g["mode"]]
    reps = [t["reps"][r] if r else [] for r in g["reps"]]
    return wl.BinTable(modes, g["n_bins"], reps)


def cmd_table(a) -> None:
    from uranium import wmlabel as wl

    st, meta = Stats.load(Path(a.merged))
    total = Stats()
    for s, (k, c, v, n) in st.final().items():
        total.add_counts("all", k, c, v, n)
    k, c, views, steps = total.final()["all"]
    with wl.Context() as ctx:
        dims = ctx.dims
    info = {"data": a.data, "share": "train", "views": views, "steps": steps, "percentile": PERCENTILE, "log_bins": LOG_BINS,
            "map_bins": MAP_BINS, "count_rule": "int bins 0..p999 plus one bin above", "log_rule": "reps expm1(i*log1p(p999)/63)",
            "map_rule": "reps i/15 on 0..1",
            "sources": [{"src": s["src"], "views": s["views"], "steps": s["steps"]} for s in meta["sources"]]}
    t = build_table(k, c, dims, info)
    Path(a.out).write_text(to_toml(t), encoding="utf-8")
    load_table(Path(a.out))
    print(f"wrote {a.out}: priv width {sum(t['priv']['n_bins'])}, self width {sum(t['self']['n_bins'])}")


def head_params(d_in: int, hidden: int, width: int) -> int:
    return d_in * hidden + hidden + hidden * hidden + hidden + hidden * width + width


def sizes(t: dict) -> dict:
    import torch

    from uranium.model.belief import Belief, BeliefConfig
    from uranium.model.bins import belief_kinds
    from uranium.model.config import BELIEF_SIZES, COND_CROSS, COND_CROSS5, COND_PREPEND, TOKENS_GROUP, TOKENS_VALUE, UraniumNetConfig
    from uranium.model.world import WMConfig

    cfg = UraniumNetConfig()
    wm = WMConfig()
    self_w, priv_w = sum(t["self"]["n_bins"]), sum(t["priv"]["n_bins"])
    acts = cfg.input.actions
    out_w = cfg.summary.x + self_w + priv_w + wm.events + wm.outcomes + 1 + acts
    d_in = cfg.state_width() + wm.action + wm.sample
    hidden, rh = cfg.world.hidden, cfg.world.recon_hidden
    res = {"self_values": len(t["self"]["n_bins"]), "self_width": self_w, "priv_values": len(t["priv"]["n_bins"]), "priv_width": priv_w,
           "head_out": out_w, "head_in": d_in, "head_params": head_params(d_in, hidden, out_w), "heads": len(wm.distances),
           "head_out_layer_params": hidden * out_w + out_w,
           "recon_params": cfg.summary.x * rh + rh + rh * self_w + self_w}
    res["heads_params"] = res["heads"] * res["head_params"]
    bins = t["priv"]["n_bins"] + [BINARY_BINS] * 4
    bel = {}
    with torch.device("meta"):
        for size in BELIEF_SIZES:
            for tokens in (TOKENS_GROUP, TOKENS_VALUE):
                for cond in (COND_CROSS, COND_PREPEND, COND_CROSS5):
                    b = Belief(BeliefConfig(size=size, tokens=tokens, cond=cond), cfg.state_width(), bins, torch.zeros(len(bins), max(bins)),
                               belief_kinds())
                    bel[f"{size}/{tokens}/{cond}"] = {"params": sum(p.numel() for p in b.parameters()), "tokens": b.n_tok,
                                                      "bin_params": b.value_emb.numel() + b.out_w.numel() + b.out_b.numel()}
    res["belief"] = bel
    res["belief_width"] = sum(bins)
    return res


def cmd_sizes(a) -> None:
    print(json.dumps(sizes(load_table(Path(a.table))), indent=1))


def main(argv=None) -> None:
    from uranium import env

    env.load()
    env.apply_malloc()
    env.apply_malloc_arenas()
    ap = argparse.ArgumentParser(prog="python -m uranium.diag.binstats", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--root", required=True, help="shard folder with part_* (s048_v1)")
    c.add_argument("--shared", required=True, help="shared drive root (split hash lists)")
    c.add_argument("--out", required=True, help="output folder (parts/, claims/)")
    c.add_argument("--jobs", type=int, default=1)
    c.add_argument("--tag", default="", help="claim owner name (default host name)")
    c.add_argument("--limit", type=int, default=None, help="first N views per part (test runs)")
    c.add_argument("--parts", default="", help="comma list of part names (test runs)")
    c.set_defaults(fn=cmd_collect)
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    m.add_argument("--root", default="", help="shard folder: expected parts (default: parts.json written by collect)")
    m.add_argument("--partial", action="store_true", help="merge whatever parts exist (no missing-part check)")
    m.add_argument("--merged", required=True)
    m.set_defaults(fn=cmd_merge)
    t = sub.add_parser("table")
    t.add_argument("--merged", required=True)
    t.add_argument("--data", required=True, help="dataset name recorded in the table")
    t.add_argument("--out", default=str(TABLE_FILE))
    t.set_defaults(fn=cmd_table)
    s = sub.add_parser("sizes")
    s.add_argument("--table", default=str(TABLE_FILE))
    s.set_defaults(fn=cmd_sizes)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
