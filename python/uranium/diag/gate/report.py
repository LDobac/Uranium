import json
from pathlib import Path

import numpy as np

from uranium.diag.gate import measure as gm
from uranium.diag.gate import stats as gs
from uranium.shard.build import HUMAN_SOURCES
from uranium.shard.trainfeed import tally_total
from uranium.wmlabel import EVENTS

SPLIT_J = (1, 8, 16, 32)
ROW_CHUNK = 4
RIDGE_CHUNK = 1024


class Run:
    def __init__(self, out: Path):
        self.out = Path(out)
        self.meta = json.loads((self.out / gm.STATE).read_text(encoding="utf-8"))
        if not self.meta.get("done"):
            raise RuntimeError(f"{self.out}: run not finished (resume it first)")
        self.acc = gm.read_acc(self.out, self.meta)
        self.units = self.meta["units"]
        self._parts: dict = {}

    def part(self, name: str) -> dict:
        if name not in self._parts:
            self._parts[name] = gm.load_parts(self.out, name, int(self.meta["parts"]))
        return self._parts[name]

    def keys(self) -> list[tuple[str, int]]:
        return [(u["rep"], int(u["persp"])) for u in self.units]


def unit_mask(run: Run, keep=None) -> np.ndarray:
    if keep is None:
        return np.ones(len(run.units), bool)
    return np.array([bool(keep(u)) for u in run.units])


def human(u: dict) -> bool:
    return u["src"] in HUMAN_SOURCES


def public_bot(u: dict) -> bool:
    from uranium.diag.gate.tables import BOTS

    name = str(u.get("enemy_name") or "").lower()
    return not human(u) and any(b.lower() in name for b in BOTS)


def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def explicit_loss(sums, cnts):
    per = _ratio(sums, cnts)
    per = np.where(cnts > 0, per, 0.0)
    return per.sum(-1).mean(-1)


def unit_stats(run: Run, w: np.ndarray, mask: np.ndarray) -> dict:
    a = run.acc
    W = w * mask[None]
    one = mask.astype(np.float64)

    def tot(x, weights):
        return np.tensordot(weights, x, axes=([weights.ndim - 1], [0]))

    out = {}
    es, ec = a["exp_sum"], a["exp_cnt"]
    point_sum, point_cnt = tot(es, one), tot(ec, one)
    out["①-7"] = _summ(explicit_loss(point_sum, point_cnt), explicit_loss(tot(es, W), tot(ec, W)))
    no_outcome = [i for i, term in enumerate(gm.TERMS) if term != "outcome"]
    value = explicit_loss(point_sum[:, no_outcome], point_cnt[:, no_outcome])
    out["①-7.no_outcome"] = {"value": float(value), "lo": None, "hi": None}
    terms = {}
    for ki in range(es.shape[1]):
        for ti, name in enumerate(gm.TERMS):
            p = _ratio(tot(es[:, ki, ti], one), tot(ec[:, ki, ti], one))
            terms[f"d{ki}.{name}"] = {"value": float(p), "count": float(tot(ec[:, ki, ti], one))}
    out["①-7"]["terms"] = terms
    for mid, s, c in (("①-8", "bel_sum", "bel_cnt"), ("①-10", "rec_sum", "rec_cnt")):
        reps = _ratio(tot(a[s], W), tot(a[c], W))
        out[mid] = _summ(_ratio(tot(a[s], one), tot(a[c], one)), reps)
        out[mid]["reps"] = reps
        out[mid]["steps"] = float(tot(a[c], one))
    if "bc_cnt" in a and float(tot(a["bc_cnt"], one)) > 0:
        for mid, s in (("BC", "bc_sum"), ("agree", "agree_sum"), ("agree_full", "agree_full_sum")):
            reps = _ratio(tot(a[s], W), tot(a["bc_cnt"], W))
            out[mid] = _summ(_ratio(tot(a[s], one), tot(a["bc_cnt"], one)), reps)
            out[mid]["reps"] = reps
            out[mid]["steps"] = float(tot(a["bc_cnt"], one))
            out[mid]["non_finite_steps"] = float(tot(a["bc_bad"], one))
            for k, name in (("bc_deferred", "deferred_steps"), ("bc_no_obs", "no_obs_steps")):
                if k in a:
                    out[mid][name] = float(tot(a[k], one))
    return out


def _summ(point, reps) -> dict:
    out = gs.summarize(point, reps)
    out["reps"] = np.asarray(reps, np.float64)
    return out


def paired_tree(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        if "reps" in a and "reps" in b and "value" in a:
            return gs.paired(a["value"], a["reps"], b["value"], b["reps"])
        out = {}
        for k in a:
            if k in b:
                d = paired_tree(a[k], b[k])
                if d is not None and d != {}:
                    out[k] = d
        return out
    return None


def per_unit(unit, x, n_units: int) -> np.ndarray:
    x = np.asarray(x, np.float64)
    out = np.zeros((n_units,) + x.shape[1:])
    np.add.at(out, unit, x)
    return out


def _row_boot(fn, unit_of_row, w, *arrays):
    point = fn(None, *arrays)[0]
    reps = []
    wf = w.astype(np.float32)
    for i in range(0, w.shape[0], ROW_CHUNK):
        reps.append(fn(wf[i:i + ROW_CHUNK][:, unit_of_row], *arrays))
    return point, np.concatenate(reps) if reps else np.zeros(0)


def _sorted(score, desc: bool, *arrays):
    order = np.argsort(-score if desc else score, kind="stable")
    return (score[order],) + tuple(a[order] for a in arrays)


def iron_units(run: Run) -> np.ndarray:
    return np.array([bool(u.get("iron")) for u in run.units])


def iron_explicit(run: Run, w: np.ndarray, mask: np.ndarray) -> dict | None:
    sel = mask & iron_units(run)
    if not sel.any():
        return None
    a = run.acc
    W = w * sel[None]
    one = sel.astype(np.float64)
    es, ec = a["exp_all_sum"], a["exp_all_cnt"]
    reps = explicit_loss(np.tensordot(W, es, axes=([1], [0])), np.tensordot(W, ec, axes=([1], [0])))
    out = _summ(explicit_loss(np.tensordot(one, es, axes=([0], [0])), np.tensordot(one, ec, axes=([0], [0]))), reps)
    out["units"] = int(sel.sum())
    return out


def rare_events(run: Run, w: np.ndarray, mask: np.ndarray, distances, iron: bool = False) -> dict:
    r = run.part("rows")
    out = {}
    if not r:
        return out
    keep_u = mask[r["unit"]]
    if iron:
        keep_u = keep_u & iron_units(run)[r["unit"]]
        if not keep_u.any():
            return out
    for di, k in enumerate(distances):
        sel = keep_u & r["ev_mask_all" if iron else "ev_mask"][:, di]
        unit = r["unit"][sel]
        for ei, ev in enumerate(EVENTS):
            y = r["ev_label"][sel, di, ei]
            row = {"positive_rate": float(y.mean()) if len(y) else float("nan"), "rows": int(len(y))}
            for ii, inp in enumerate(("actual", "unknown")):
                s = r["ev_score"][sel, ii, di, ei].astype(np.float64)
                ss, yy, uu = _sorted(s, True, y, unit)
                p, reps = _row_boot(lambda ww, y_, s_: gs.average_precision(y_, s_, ww, presorted=True), uu, w, yy, ss)
                row[f"pr_auc.{inp}"] = _summ(p, reps)
                p, reps = _row_boot(lambda ww, yy, ss: gs.recall_at(yy, ss, 0.5, ww), unit, w, y, s)
                row[f"recall.{inp}"] = _summ(p, reps)
            ps = r["ev_pers"][sel, ei].astype(np.float64)
            row["persistence.pr_auc"] = float(gs.average_precision(y, ps)[0])
            row["persistence.recall"] = float(gs.recall_at(y, ps, 0.5)[0])
            out[f"k{k}.{ev}"] = row
    return out


def outcome_by_start(run: Run, w: np.ndarray, mask: np.ndarray, distances) -> dict:
    r = run.part("rows")
    out = {}
    if not r:
        return out
    cls = np.array([u.get("start_class") or "unknown" for u in run.units])
    for c in ("adjacent", "diagonal"):
        sel = mask[r["unit"]] & (cls[r["unit"]] == c) & np.isin(r["outcome"], (0, 1))
        y = r["outcome"][sel] == 0
        unit = r["unit"][sel]
        row = {"rows": int(sel.sum()), "units": int(len(np.unique(unit)))}
        for di, k in enumerate(distances):
            s = r["value"][sel, di].astype(np.float64)
            ss, yy, uu = _sorted(s, False, y, unit)
            p, reps = _row_boot(lambda ww, y_, s_: gs.auc(y_, s_, ww, presorted=True), uu, w, yy, ss)
            row[f"auc.k{k}"] = _summ(p, reps)
        out[c] = row
    return out


def _start_sel(st: dict, mask: np.ndarray, group: int, iron: bool):
    return mask[st["unit"]] & (st["group"] == group) & (st["iron"] == iron)


def ridge_errors(st: dict, ridge: dict) -> tuple[np.ndarray, np.ndarray]:
    n_priv = st["fut_priv"].shape[2]
    n_self = st["fut_self"].shape[2]
    n = len(st["unit"])
    x = np.concatenate([st["y_idx"][:, :n_priv] + st["y_frac"][:, :n_priv], st["self_idx"] + st["self_frac"], np.ones((n, 1))], 1).astype(np.float32)
    es = np.zeros((n, len(gm.S1_STEPS)))
    ep = np.zeros((n, len(gm.S1_STEPS)))
    for ji, j in enumerate(gm.S1_STEPS):
        wj = ridge[j].astype(np.float32)
        for a in range(0, n, RIDGE_CHUNK):
            pred = x[a:a + RIDGE_CHUNK] @ wj
            es[a:a + RIDGE_CHUNK, ji] = np.abs(pred[:, :n_self] - st["fut_self"][a:a + RIDGE_CHUNK, ji].astype(np.float32)).mean(1)
            ep[a:a + RIDGE_CHUNK, ji] = np.abs(pred[:, n_self:] - st["fut_priv"][a:a + RIDGE_CHUNK, ji].astype(np.float32)).mean(1)
    return es, ep


def open_loop(run: Run, w: np.ndarray, mask: np.ndarray, ridge: dict | None = None) -> dict:
    st = run.part("starts")
    out = {}
    if not st:
        return out
    rid = ridge_errors(st, ridge) if ridge is not None else None
    for iron in (False, True):
        for gi, gname in enumerate(gm.GROUPS):
            sel = _start_sel(st, mask, gi, iron)
            if not sel.any():
                continue
            unit = st["unit"][sel]
            ok = st["ok"][sel].astype(np.float64)

            def tot(x, weights):
                return weights @ per_unit(unit, x, weights.shape[1])

            def ratio_of(num, den, j):
                n = num * ok[:, j:j + 1]
                d = den * ok[:, j:j + 1]
                pt = _ratio(n.sum(0), d.sum(0))
                reps = _ratio(tot(n, w), tot(d, w))
                return pt, reps

            res = {"starts": int(sel.sum()), "units": int(len(np.unique(unit)))}
            for ci, cname in enumerate(gm.CONDS):
                for js in SPLIT_J:
                    j = js - 1
                    for nm, num, den in (("self", st["e_self"][sel, ci], st["pers_self"][sel]), ("priv", st["e_priv"][sel, ci], st["pers_priv"][sel]),
                                         ("priv_vs_sample_copy", st["e_priv"][sel, ci], st["pers_priv_sample"][sel]),
                                         ("latent", st["lat"][sel, ci], st["lat_den"][sel])):
                        pt, reps = ratio_of(num[:, j:j + 1], den[:, j:j + 1], j)
                        key = f"①-2.j{js}.{cname}" if nm == "latent" else f"①-1.{nm}.j{js}.{cname}"
                        res[key] = _summ(pt[0], reps[:, 0])
                    if rid is not None and ci == 0:
                        ji = gm.S1_STEPS.index(js)
                        for nm, num, den in (("self", rid[0][sel], st["pers_self"][sel]), ("priv", rid[1][sel], st["pers_priv"][sel])):
                            pt, reps = ratio_of(num[:, ji:ji + 1], den[:, j:j + 1], j)
                            res[f"①-1.{nm}.j{js}.ridge"] = _summ(pt[0], reps[:, 0])
                for ki, k in enumerate(gm.HEAD_K):
                    okk = st["ok_k"][sel, ki].astype(np.float64)[:, None]
                    for nm, num, den in (("self", st["k_self"][sel, ci, ki], st["pers_self"][sel, k - 1]),
                                         ("priv", st["k_priv"][sel, ci, ki], st["pers_priv"][sel, k - 1]),
                                         ("latent", st["k_lat"][sel, ci, ki], st["lat_den"][sel, k - 1])):
                        n = num[:, None] * okk
                        d = den[:, None] * okk
                        res[f"①-3.{nm}.k{k}.{cname}"] = _summ(_ratio(n.sum(), d.sum()), _ratio(tot(n, w), tot(d, w))[:, 0])
            out[f"{gname}{'.iron' if iron else ''}"] = res
    return out


def monitor_s1(run: Run) -> dict:
    a = run.acc
    out = {}
    n = a["s1_n"]
    for ci, name in enumerate(("imagined.sample", "imagined.truth", "real")):
        for si, j in enumerate(gm.S1_STEPS):
            if n[ci, si] <= 0:
                continue
            mean = a["s1_sum"][ci, si] / n[ci, si]
            var = np.clip(a["s1_sq"][ci, si] / n[ci, si] - mean ** 2, 0.0, None)
            out[f"{name}.j{j}"] = {"entropy": float(a["s1_ent"][ci, si] / n[ci, si]), "dim_std": float(np.sqrt(var).mean()), "n": float(n[ci, si])}
    return out


def belief_quality(run: Run, w: np.ndarray, mask: np.ndarray, value_mask=None, baseline=None, start_set: str = "all") -> dict:
    st = run.part("starts")
    out = {}
    if not st:
        return out
    sel = mask[st["unit"]] & (st["set_group"][:, gm.SETS.index(start_set)] >= 0)
    if not sel.any():
        return out
    z = st["z"][sel].astype(np.float64)
    y = st["y_idx"][sel].astype(np.float64) + st["y_frac"][sel].astype(np.float64)
    unit = st["unit"][sel]
    nv = y.shape[1]
    nev = len(EVENTS)
    if value_mask is not None:
        vm = value_mask[sel]
    elif "hidden" in st:
        vm = st["hidden"][sel]
    else:
        raise ValueError(f"{run.out}: starts have no hidden-cell mask (measured before version 2); give value_mask")
    U = w.shape[1]

    def boot(num, den):
        return _summ(_ratio(num.sum(), den.sum()), _ratio(w @ per_unit(unit, num, U), w @ per_unit(unit, den, U)))
    sources = {"model": z}
    if baseline is not None:
        sources["baseline"] = baseline[sel].astype(np.float64)
    for sname, zz in sources.items():
        for m in (gm.M_BIG, gm.M_SMALL):
            zs = zz[:, :m]
            extra = zz[:, gm.SAMPLES - 1]
            cov, exp = gs.range_cover(zs, y, extra)
            cells = {"calib": (cov.astype(np.float64) - exp.astype(np.float64)), "cover": cov.astype(np.float64), "expect": exp.astype(np.float64)}
            res = {}
            for nm, v in cells.items():
                num = (v * vm).sum(1)
                den = vm.sum(1).astype(np.float64)
                res[nm] = boot(num, den)
            crps = gs.crps_bins(zs[:, :, :nv - nev], y[:, :nv - nev])
            pm = vm[:, :nv - nev]
            num, den = (crps * pm).sum(1), pm.sum(1).astype(np.float64)
            res["crps"] = boot(num, den)
            br = gs.brier(zs[:, :, nv - nev:], y[:, nv - nev:])
            em = vm[:, nv - nev:]
            num, den = (br * em).sum(1), em.sum(1).astype(np.float64)
            res["brier"] = boot(num, den)
            if m == gm.M_BIG:
                sd = zs.std(1)
                gap = np.abs(zs.mean(1) - y)
                res["①-S2"] = {"value": float(_ratio((sd * vm).sum(), vm.sum())) / float(_ratio((gap * vm).sum(), vm.sum()))}
            res["starts"] = int(sel.sum())
            res["hidden_cells"] = int(vm.sum())
            out[f"{sname}.m{m}"] = res
    return out


def report(run: Run, keep=None, value_mask=None, baseline=None, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED, ridge: dict | None = None,
           start_set: str = "all") -> dict:
    distances = [int(k) for k in run.meta["distances"]]
    w = gs.boot_weights(len(run.units), n_boot, seed)
    mask = unit_mask(run, keep)
    out = {"run": str(run.out), "checkpoint_sha256": run.meta["checkpoint_sha256"], "data": run.meta["data"], "units": int(mask.sum()),
           "map_input": run.meta.get("map_input"), "missing_maps": run.meta.get("missing_maps"), "boot": n_boot, "boot_seed": seed}
    by = run.meta.get("labels", {})
    out["labels"] = {"total": tally_total(by), "by_source": by}
    out.update(unit_stats(run, w, mask))
    out["①-6"] = rare_events(run, w, mask, distances)
    iron = iron_explicit(run, w, mask)
    if iron is not None:
        out["①-7.iron"] = iron
        out["①-6.iron"] = rare_events(run, w, mask, distances, iron=True)
    out["①-1·①-2·①-3"] = open_loop(run, w, mask, ridge)
    out["①-9"] = belief_quality(run, w, mask, value_mask, baseline, start_set)
    out["①-9"]["start_set"] = start_set
    out["①-S1"] = monitor_s1(run)
    out["①-S3"] = outcome_by_start(run, w, mask, distances)
    return out


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k != "reps"}
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    if isinstance(d, np.ndarray):
        return d.tolist()
    return d


def compare(a: Run, b: Run, keep=None, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED) -> dict:
    if a.keys() != b.keys():
        raise ValueError("paired comparison needs the same units in the same order (same data set)")
    w = gs.boot_weights(len(a.units), n_boot, seed)
    mask = unit_mask(a, keep)
    ua, ub = unit_stats(a, w, mask), unit_stats(b, w, mask)
    out = {
        mid: gs.paired(ua[mid]["value"], ua[mid]["reps"], ub[mid]["value"], ub[mid]["reps"])
        for mid in ("①-7", "①-8", "①-10", "BC", "agree", "agree_full")
        if mid in ua and mid in ub
    }
    out["①-7.no_outcome"] = {"cur": ua["①-7.no_outcome"]["value"], "prev": ub["①-7.no_outcome"]["value"]}
    return out


def compare_full(a: Run, b: Run, keep=None, value_mask=None, baseline=None, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED,
                 ridge: dict | None = None, baseline_ref=None, start_set: str = "all") -> dict:
    if a.keys() != b.keys():
        raise ValueError("paired comparison needs the same units in the same order (same data set)")
    if min(int(r.meta.get("starts", 0)) for r in (a, b)) > 0 and a.meta.get("starts_sha256") != b.meta.get("starts_sha256"):
        raise ValueError(f"{a.out}, {b.out}: start points differ (same --starts file needed, ①-9)")
    if (baseline is None) != (baseline_ref is None):
        raise ValueError("give the ①-9 baseline for both runs (each from its own start rows) or for neither")
    ra = report(a, keep, value_mask, baseline, n_boot, seed, ridge, start_set)
    rb = report(b, keep, value_mask, baseline_ref, n_boot, seed, ridge, start_set)
    return {"cur": strip(ra), "ref": strip(rb), "diff": paired_tree(ra, rb)}


def half_round(prev: Run, cur: Run, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED, stage: int = 1) -> dict:
    d = compare(cur, prev, None, n_boot, seed)
    if stage == 1:
        keys = ("①-7", "①-8")
    else:
        if "BC" not in d:
            raise ValueError("stage ② half round needs both runs made with --policy (BC validation NLL)")
        keys = ("BC",)
    stop = all(d[m]["within_noise"] for m in keys)
    out = {m: d[m] for m in ("BC", "①-7", "①-8") if m in d}
    out.update({"stage": stage, "decides": list(keys), "stop_candidate": bool(stop)})
    if stage == 1:
        out["both_primary_metrics_worsened"] = all(d[m]["lo"] > 0 for m in keys)
        out["①-7.no_outcome"] = d["①-7.no_outcome"]
    return out


def dagger_round(cur: Run, prev: Run | None = None, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED) -> dict:
    keys = ("agree", "agree_full")
    w = gs.boot_weights(len(cur.units), n_boot, seed)
    uc = unit_stats(cur, w, unit_mask(cur))
    if "agree" not in uc:
        raise ValueError(f"{cur.out}: no policy rows (run with --policy)")
    out = {f"②-6.{k}": strip(uc[k]) for k in keys}
    out["main"] = "②-6.agree"
    out["BC"] = strip(uc["BC"])
    if prev is None:
        return out
    if prev.keys() == cur.keys():
        d = compare(cur, prev, None, n_boot, seed)
        out["vs_prev"] = {k: dict(d[k], paired=True) for k in keys}
        return out
    wp = gs.boot_weights(len(prev.units), n_boot, seed + 1)
    up = unit_stats(prev, wp, unit_mask(prev))
    if "agree" not in up:
        raise ValueError(f"{prev.out}: no policy rows (run with --policy)")
    out["vs_prev"] = {k: dict(gs.paired(uc[k]["value"], uc[k]["reps"], up[k]["value"], up[k]["reps"]), paired=False) for k in keys}
    return out


def self_game_ratio(self_run: Run, corpus: Run, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED) -> dict:
    wa = gs.boot_weights(len(self_run.units), n_boot, seed)
    wb = gs.boot_weights(len(corpus.units), n_boot, seed + 1)
    a = unit_stats(self_run, wa, unit_mask(self_run))["①-7"]
    b = unit_stats(corpus, wb, unit_mask(corpus))["①-7"]
    out = {"②-3": _summ(_ratio(np.float64(a["value"]), np.float64(b["value"])), _ratio(np.asarray(a["reps"]), np.asarray(b["reps"]))), "self": strip(a),
           "corpus": strip(b)}
    oa, ob = open_loop(self_run, wa, unit_mask(self_run)), open_loop(corpus, wb, unit_mask(corpus))
    r1 = {}
    for g in oa:
        if g not in ob:
            continue
        for k, va in oa[g].items():
            if k.startswith("①-1.") and k in ob[g]:
                vb = ob[g][k]
                r1[f"{g}.{k}"] = {**strip(_summ(_ratio(np.float64(va["value"]), np.float64(vb["value"])), _ratio(np.asarray(va["reps"]), np.asarray(vb["reps"])))), "self": va["value"],
                                  "corpus": vb["value"]}
    out["②-3.①-1"] = r1
    return out
