import argparse
import functools
import json
from pathlib import Path

import torch

from uranium import tables as tb
from uranium.passes import ForcedPass

HEADS = ("action", "delay", "queued", "selected", "target_unit", "target_loc")
RACES = ("terran", "protoss", "zerg")
LOC_GROUPS = ("build", "move", "rally", "other")
LOC_WITHIN = 4.0
LOC_UNIT = ("045-R7 over the scored steps with a location label (all, and by the label action: build = group build, move = group move, "
            "rally = SetRally_Pos, other = the rest): steps, nll = mean -log p of the label cell, within4 = share with the Euclidean distance "
            "between the argmax cell and the label cell <= 4 cells, exact = share with argmax = label, err_mean = mean distance (cells, map tiles)")

UNITS = {
    "action_top1 / action_top5": "share of scored steps",
    "delay_mae_frames": "mean |predicted - label| delay in game frames (bucket values, 031-R11)",
    "delay_mae_buckets": "the same in delay bucket indices",
    "target_loc_err_*": "Euclidean distance in target_loc cells (map tiles)",
    "nll.<head>": "mean -log p of the label over the scored steps that use the head (nll_steps.<head>)",
    "steps": "steps with a usable label (041-R11 weight 1); padding and void labels are not scored",
    "win_open_mse": "mean (win_open - result)^2 over the steps of decided games (032-R18, result +1 / -1)",
    "surrender.*": "031-R12 check replayed per game (041-AC4): games, games where it held, the share of those won, first frame it held",
    "by_enemy_race.<race>": "steps, action_top1 and nll.<head> (as above) over the steps of games against that race (the race the view's enemy played, GameInfo; 050-R9 val500_race)",
    "aux_*, jepa_tgt_std": "032-R24 aux losses before the loss weight over the split (models with the modules only, 041-R23 5)",
}
PER_GAME_UNIT = ("047-R10 5 (--per-game): one row per scored game view, key replay_sha256 (with perspective_slot), sorted by both: steps = scored steps, "
                 "action_top1_count = scored steps whose label action is the argmax, nll_sum.<head> = sum of -log p of the label over the scored steps "
                 "that use the head, nll_steps.<head> = those steps; summed over the rows they give steps, action_top1 * steps, nll.<head> * nll_steps.<head> "
                 "and nll_steps.<head> of the report")


@functools.cache
def loc_group_of() -> torch.Tensor:
    names = tb.action_names()
    rally = tb.action_id("SetRally_Pos")

    def group(aid: int) -> int:
        g = tb.action_group(aid)
        return 0 if g == "build" else 1 if g == "move" else 2 if aid == rally else 3

    return torch.tensor([group(i) for i in range(len(names))])


def add_parser(sub) -> None:
    p = sub.add_parser("bc-eval", help="offline BC metrics of a checkpoint on a split")
    p.add_argument("--dataset", action="append", default=[])
    p.add_argument("--shards", action="append", default=[])
    p.add_argument("--checkpoint", required=True, help="checkpoint folder, or a run folder on the shared drive (its LATEST)")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--backend", choices=["cuda", "rocm", "cpu"])
    p.add_argument("--precision", choices=["f32"], help="override the backend's default precision (045-R7 location metrics: f32)")
    p.add_argument("--core", choices=["lstm", "gtrxl"], help="checked against the checkpoint")
    p.add_argument("--games", type=int, help="score this many games by a fixed-seed shuffle of the split")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--config", default="config/bc.toml")
    p.add_argument("--out", help="also write the JSON report to this file")
    p.add_argument("--bunker-before", type=int, metavar="FRAME",
                   help="also report mean p(Build_Bunker) on scored steps before this frame, per enemy race (4:00 = 5760)")
    p.add_argument("--chain-start-sources", nargs="+", metavar="SRC", choices=["botgen", "dagger"],
                   help="score these sources' chained steps from their chain-start observation (default none; config ignored)")
    p.add_argument("--per-game", action="store_true",
                   help="also report one row per game (key replay_sha256: steps, action top-1 count, per-head NLL sums and steps) under per_game")
    p.add_argument("--maps-dir", help=argparse.SUPPRESS)
    p.add_argument("--synthetic-maps", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(fn=main)


class Acc:
    def __init__(self, delay_frames: list[int]):
        self.delay_frames = torch.tensor(delay_frames, dtype=torch.float64)
        self.steps = self.top1 = self.top5 = 0
        self.delay_abs = self.delay_abs_frames = 0.0
        self.loc_n = self.loc_exact = 0
        self.loc_err: list[torch.Tensor] = []
        self.sel_n = self.sel_tp = self.sel_fp = self.sel_fn = 0
        self.nll = [0.0] * len(HEADS)
        self.nll_n = [0] * len(HEADS)
        self.by_race: dict = {}
        self.by_game: dict = {}
        self.loc_groups = torch.zeros(1 + len(LOC_GROUPS), 5, dtype=torch.float64)

    @torch.no_grad()
    def score(self, out: dict, g: dict, has_loc, sel_len, races: dict | None = None, games: dict | None = None) -> None:
        d, lp = out["dists"], out["logp"]
        dev = d["action"].device
        ok = torch.as_tensor(g["weights"], device=dev) > 0
        lab = {k: torch.as_tensor(g[k], device=dev).long() for k in ("action", "delay", "selected", "target_loc")}
        self.steps += int(ok.sum())
        a = d["action"].float()
        want = a.gather(1, lab["action"][:, None])
        better = (a > want).sum(1)
        self.top1 += int(((better == 0) & ok).sum())
        self.top5 += int(((better < 5) & ok).sum())
        dp = d["delay"].argmax(1)
        frames = self.delay_frames.to(dev)
        self.delay_abs += float(((dp - lab["delay"]).abs().double() * ok).sum())
        self.delay_abs_frames += float(((frames[dp] - frames[lab["delay"]]).abs() * ok).sum())

        loc_rows = ok & torch.as_tensor(has_loc, device=dev)
        if bool(loc_rows.any()):
            p = d["target_loc"].argmax(1)[loc_rows]
            t = lab["target_loc"][loc_rows]
            m = round(d["target_loc"].shape[1] ** 0.5)
            dy, dx = (p // m - t // m).float(), (p % m - t % m).float()
            self.loc_err.append((dx * dx + dy * dy).sqrt().cpu())
            self.loc_exact += int((p == t).sum())
            self.loc_n += int(loc_rows.sum())
            self.score_loc(d["target_loc"], lp["target_loc"], lab, loc_rows)

        sl = torch.as_tensor(sel_len, device=dev).long()
        sel_rows = ok & (sl > 0)
        if bool(sel_rows.any()):
            dist = d["selected"][sel_rows]
            s, end = dist.shape[1], dist.shape[2] - 1
            pred = dist.argmax(2)
            n_sel = sl[sel_rows]
            k = torch.arange(s, device=dev)[None]
            take = (k < torch.clamp(n_sel + 1, max=s)[:, None]) & ((pred == end).long().cumsum(1) == 0)
            labels = lab["selected"][sel_rows]
            hit = ((pred[:, :, None] == labels[:, None, :]) & (labels[:, None, :] != end)).any(2) & take
            tp = int(hit.sum())
            self.sel_n += int(sel_rows.sum())
            self.sel_tp += tp
            self.sel_fp += int(take.sum()) - tp
            self.sel_fn += int(n_sel.sum()) - tp

        uses = {"queued": d["uses_queued"], "selected": d["uses_select"], "target_unit": d["uses_target_unit"], "target_loc": d["uses_target_loc"]}
        for h, k in enumerate(HEADS):
            used = ok if k in ("action", "delay") else ok & uses[k].bool()
            self.nll[h] -= float((lp[k].double() * used).sum())
            self.nll_n[h] += int(used.sum())
        for name, rows in (races or {}).items():
            r_ok = ok & torch.as_tensor(rows, device=dev)
            acc = self.by_race.setdefault(name, {"steps": 0, "top1": 0, "nll": [0.0] * len(HEADS), "nll_n": [0] * len(HEADS)})
            acc["steps"] += int(r_ok.sum())
            acc["top1"] += int(((better == 0) & r_ok).sum())
            for h, k in enumerate(HEADS):
                used = r_ok if k in ("action", "delay") else r_ok & uses[k].bool()
                acc["nll"][h] -= float((lp[k].double() * used).sum())
                acc["nll_n"][h] += int(used.sum())
        for key, rows in (games or {}).items():
            g_ok = ok & torch.as_tensor(rows, device=dev)
            acc = self.by_game.setdefault(key, {"steps": 0, "top1": 0, "nll": [0.0] * len(HEADS), "nll_n": [0] * len(HEADS)})
            acc["steps"] += int(g_ok.sum())
            acc["top1"] += int(((better == 0) & g_ok).sum())
            for h, k in enumerate(HEADS):
                used = g_ok if k in ("action", "delay") else g_ok & uses[k].bool()
                acc["nll"][h] -= float((lp[k].double() * used).sum())
                acc["nll_n"][h] += int(used.sum())

    def game_report(self) -> list:
        return [{"replay_sha256": sha, "perspective_slot": slot, "steps": a["steps"], "action_top1_count": a["top1"],
                 "nll_sum": {k: a["nll"][h] for h, k in enumerate(HEADS)}, "nll_steps": {k: a["nll_n"][h] for h, k in enumerate(HEADS)}}
                for (sha, slot), a in sorted(self.by_game.items())]

    def score_loc(self, dist, logp, lab: dict, rows) -> None:
        p = dist[rows].argmax(1)
        t = lab["target_loc"][rows]
        m = round(dist.shape[1] ** 0.5)
        dy, dx = (p // m - t // m).double(), (p % m - t % m).double()
        err = (dx * dx + dy * dy).sqrt()
        vals = torch.stack([torch.ones_like(err), -logp[rows].double(), (err <= LOC_WITHIN).double(), (p == t).double(), err], 1)
        groups = loc_group_of().to(p.device)
        grp = groups[lab["action"][rows].clamp(0, len(groups) - 1)]
        sel = torch.stack([torch.ones_like(err)] + [(grp == i).double() for i in range(len(LOC_GROUPS))])
        self.loc_groups += (sel @ vals).cpu()

    def loc_report(self) -> dict:
        out = {}
        for i, name in enumerate(("all", *LOC_GROUPS)):
            n, nll, within, exact, err = self.loc_groups[i].tolist()
            out[name] = {"steps": int(n), "nll": nll / n if n else None, "within4": within / n if n else None,
                         "exact": exact / n if n else None, "err_mean": err / n if n else None}
        return out

    def race_report(self) -> dict:
        out = {}
        for name in [*RACES, *sorted(set(self.by_race) - set(RACES))]:
            a = self.by_race.get(name, {"steps": 0, "top1": 0, "nll": [0.0] * len(HEADS), "nll_n": [0] * len(HEADS)})
            out[name] = {
                "steps": a["steps"], "action_top1": a["top1"] / a["steps"] if a["steps"] else None,
                "nll": {k: a["nll"][h] / max(a["nll_n"][h], 1) for h, k in enumerate(HEADS)},
                "nll_steps": {k: a["nll_n"][h] for h, k in enumerate(HEADS)},
            }
        return out

    def report(self, ckpt: str, split: str, games: int, seed) -> dict:
        n = max(self.steps, 1)
        errs = torch.sort(torch.cat(self.loc_err)).values if self.loc_err else torch.zeros(0)
        prec = self.sel_tp / max(self.sel_tp + self.sel_fp, 1)
        rec = self.sel_tp / max(self.sel_tp + self.sel_fn, 1)
        top1 = self.top1 / n
        return {
            "checkpoint": ckpt, "split": split, "games": games, "selection_seed": seed, "steps": self.steps,
            "action_top1": top1, "action_top5": self.top5 / n,
            "delay_mae_frames": self.delay_abs_frames / n, "delay_mae_buckets": self.delay_abs / n,
            "target_loc_steps": self.loc_n,
            "target_loc_err_mean": float(errs.double().mean()) if len(errs) else 0.0,
            "target_loc_err_median": float(errs[len(errs) // 2]) if len(errs) else 0.0,
            "target_loc_exact": self.loc_exact / max(self.loc_n, 1),
            "selected_steps": self.sel_n,
            "selected_f1": 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0,
            "nll": {k: self.nll[h] / max(self.nll_n[h], 1) for h, k in enumerate(HEADS)},
            "nll_steps": {k: self.nll_n[h] for h, k in enumerate(HEADS)},
            "ac1_pass": top1 >= 0.5 if split == "test" else None,
            "by_enemy_race": self.race_report(),
            "win_open_mse": None, "surrender": None,
            "units": UNITS,
            "target_loc_groups": self.loc_report(),
            "target_loc_groups_unit": LOC_UNIT,
        }


class BunkerAcc:
    def __init__(self, before: int):
        self.before = before
        self.action = tb.action_id("Build_Bunker")
        self.sum: dict[str, float] = {}
        self.n: dict[str, int] = {}

    @torch.no_grad()
    def add(self, out: dict, g: dict, rows_race: list[str]) -> None:
        dev = out["dists"]["action"].device
        ok = torch.as_tensor(g["weights"], device=dev) > 0
        frame = torch.round(torch.as_tensor(g["scalar"][:, 0], device=dev).double() * tb.FRAME_SCALE)
        take = ok & (frame < self.before)
        p = out["dists"]["action"][:, self.action].double().exp()
        for name in ["all", *set(rows_race)]:
            rows = take if name == "all" else take & torch.as_tensor([x == name for x in rows_race], device=dev)
            self.sum[name] = self.sum.get(name, 0.0) + float((p * rows).sum())
            self.n[name] = self.n.get(name, 0) + int(rows.sum())

    def report(self) -> dict:
        def one(k):
            n = self.n.get(k, 0)
            return {"steps": n, "mean_p": self.sum[k] / n if n else None}
        races = [*RACES, *sorted(set(self.n) - set(RACES) - {"all"})]
        return {"before_frame": self.before, "action": "Build_Bunker",
                "unit": "mean p(Build_Bunker) of the action head over the scored steps observed before the frame",
                "all": one("all"), "by_enemy_race": {r: one(r) for r in races}}


@torch.no_grad()
def evaluate(dirs: list[str], ckpt_dir: str, split: str, games, seed: int, config: str, device, precision: str, core=None, maps_dir=None, synthetic_maps=False,
             bunker_before: int | None = None, chain_start_sources: list[str] | None = None, per_game: bool = False) -> dict:
    from uranium import _core
    from uranium.device import autocast
    from uranium.model import to_obs

    fp = ForcedPass(config, device, precision)
    net = fp.load(ckpt_dir)
    if core is not None and net.cfg.core.kind.lower() != core:
        raise ValueError(f"checkpoint core {net.cfg.core.kind} != requested {core}")
    has_open = net.value.open is not None
    cs = {} if not chain_start_sources else {"chain_start_sources": list(chain_start_sources)}
    stream = fp.stream(dirs, split, games=games, seed=seed, has_open=has_open, maps_dir=maps_dir, synthetic_maps=synthetic_maps, **cs)
    t = fp.t
    acc = Acc(json.loads(_core.feature_dims())["delay_buckets"])
    aux = AuxAcc(net) if net.cfg.variant.aux() else None
    bunker = BunkerAcc(bunker_before) if bunker_before is not None else None
    lane_race, lane_game, seen = None, None, -1
    for bi, b, gi, start, end, _, hg in fp.groups(stream):
        if bi != seen:
            lane_race, seen = [r or "unknown" for r in b.lane_enemy_races()], bi
            if per_game:
                lane_game = list(zip(b.lane_games(), b.lane_perspectives()))
        obs, labels = to_obs(hg, device), net.labels(hg, device)
        priv = torch.as_tensor(hg["privileged"]).to(device, torch.float32)
        s0 = fp.state0(hg, fp.states[gi])
        with autocast(device, precision):
            out = net.forward_seq(obs, labels, priv, s0, t, **({"aux": True} if aux else {}))
        fp.states[gi] = out["state"]
        has_loc, sel_len = b.label_extras(start, end, t)
        rows = [lane_race[l] for l in range(start, end) for _ in range(t)]
        game_rows = None
        if per_game:
            keys = [lane_game[l] for l in range(start, end) for _ in range(t)]
            game_rows = {k: torch.tensor([x == k for x in keys]) for k in set(keys) if k[0]}
        acc.score(out, hg, has_loc, sel_len, {r: torch.tensor([x == r for x in rows]) for r in set(rows)}, game_rows)
        if bunker is not None:
            bunker.add(out, hg, rows)
        if aux is not None:
            aux.add(out, hg, priv, hg["b"], t)
        if out["win_open"] is not None:
            stream.decide(b, start, end, t, out["win_open"].float().cpu().numpy())
    rep = acc.report(ckpt_dir, split, stream.games, seed if games is not None else None)
    tail = json.loads(stream.finish())
    rep["win_open_mse"], rep["surrender"] = tail["win_open_mse"], tail["surrender"]
    if aux is not None:
        rep.update(aux.report())
    if bunker is not None:
        rep["bunker_before"] = bunker.report()
    if chain_start_sources:
        rep["chain_start_sources"] = list(chain_start_sources)
    if per_game:
        rep["per_game"], rep["per_game_unit"] = acc.game_report(), PER_GAME_UNIT
    return rep


class AuxAcc:
    def __init__(self, net):
        v = net.cfg.variant
        self.priv, self.ks = v.aux_priv, list(v.aux_jepa)
        self.priv_sum = 0.0
        self.priv_n = 0
        self.sums = [0.0] * len(self.ks)
        self.pairs = [0] * len(self.ks)
        self.moments = None
        self.real = 0

    @torch.no_grad()
    def add(self, out: dict, hg: dict, priv, b: int, t: int) -> None:
        from uranium.model.auxiliary import jepa_moments, jepa_sums, priv_sum

        dev = priv.device
        real = torch.as_tensor(hg["real"], device=dev).bool()
        if self.priv:
            rows = real & torch.as_tensor(hg["priv_present"], device=dev).bool()
            self.priv_sum += float(priv_sum(out["aux_priv"], priv, rows.float()))
            self.priv_n += int(rows.sum())
        if self.ks:
            r = real.view(b, t)
            for i, (k, s) in enumerate(zip(self.ks, jepa_sums(out["aux_jepa"], out["jepa_target"], r, r, self.ks))):
                self.sums[i] += float(s)
                self.pairs[i] += int((r[:, :t - k] & r[:, k:]).sum()) if k < t else 0
            m = jepa_moments(out["jepa_target"], real.float()).cpu()
            self.moments = m if self.moments is None else self.moments + m
            self.real += int(real.sum())

    def report(self) -> dict:
        from uranium.model.auxiliary import jepa_std
        from uranium.model.config import AUX_JEPA_SLOTS

        per = [s / c if c else None for s, c in zip(self.sums, self.pairs)]
        live = [x for x in per if x is not None]
        out = {"aux_priv": self.priv_sum / self.priv_n if self.priv and self.priv_n else None,
               "aux_jepa": sum(live) / len(live) if live else None,
               "jepa_tgt_std": float(jepa_std(self.moments[:2], self.real)) if self.moments is not None and self.real else None,
               "jepa_tgt_std_raw": float(jepa_std(self.moments[2:], self.real)) if self.moments is not None and self.real else None}
        for i in range(AUX_JEPA_SLOTS):
            out[f"aux_jepa_slot{i + 1}"] = per[i] if i < len(per) else None
        return out


def main(a) -> int:
    from uranium import _core
    from uranium.device import configure, resolve

    dirs = _core.dataset_dirs(a.dataset, a.shards)
    ckpt_dir = str(_core.resolve_checkpoint(a.checkpoint))
    backend, device, precision = resolve(a.backend)
    configure(backend)
    precision = getattr(a, "precision", None) or precision
    rep = evaluate(dirs, ckpt_dir, a.split, a.games, a.seed, a.config, device, precision, a.core, a.maps_dir, a.synthetic_maps,
                   a.bunker_before, getattr(a, "chain_start_sources", None), getattr(a, "per_game", False))
    rep["backend"], rep["precision"] = backend, precision
    text = json.dumps(rep, indent=2)
    print(text)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(out)
    return 0
