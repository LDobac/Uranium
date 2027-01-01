import json
import math

import pytest

from test_shard_feed import _write_game, teacher_blob, teacher_raws
from test_train_stage2 import _fake, _meta_of, _Reached, digest, make, s2cfg
from uranium.shard import loader as ld

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")

ROUND_SEEDS = {"r1": (101, 102, 103), "r2": (111, 112, 113), "r3": (121, 122), "nc": (131,), "nn": (141,)}


@pytest.fixture(scope="module")
def rounddata(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage2round")
    for g in range(1, 17):
        kw = _meta_of(g)
        kw["src"] = "botgen" if g % 4 == 0 else "community"
        kw["enemy_race"] = "TPZ"[g % 3]
        _write_game(root / "data", g, crowd=True, **kw)
    for name, seeds in ROUND_SEEDS.items():
        for s in seeds:
            kw = _meta_of(s - 100)
            kw.update(src="dagger", enemy_race="TPZ"[s % 3])
            if name != "nc":
                kw["teacher_col"] = teacher_blob(teacher_raws())
            if name != "nn":
                kw["teacher"] = "terran_react"
            _write_game(root / name, s, crowd=True, **kw)
    return root


def make_round(rd, names=("r1",), round_share=0.5, mix_epochs=1, **over):
    s2 = s2cfg(teacher_sources=["botgen"], teacher_share=0.5, mix_epochs=mix_epochs, round_share=round_share, dagger_shards=list(names))
    over.setdefault("lanes", 1)
    dagger = {n: ld.catalog([rd / n]) for n in names}
    return make(rd / "data", s2=s2, sources=("community", "botgen"), dagger=dagger, **over)


def _save(tr, d):
    d.mkdir(parents=True)
    tr.save(d)
    return d


@pytest.fixture(scope="module")
def mix_end(rounddata, tmp_path_factory):
    d = tmp_path_factory.mktemp("mixend")
    tr = make_round(rounddata)
    try:
        while tr.train():
            pass
        tr.to_target()
        while tr.train():
            pass
        tr.to_mix()
        mid = None
        while tr.train():
            if mid is None:
                mid = _save(tr, d / "mid")
        assert tr.phase == "mix" and tr.ended and mid is not None
        return _save(tr, d / "end"), mid
    finally:
        tr.close()


def _chain(rd, tmp, src, cuts=(), end_cut=False, after_switch=False):
    rounds = []
    for r, names in ((1, ["r1"]), (2, ["r1", "r2"])):
        def fresh(names=names, src=src):
            tr = make_round(rd, names)
            tr.load(src)
            tr.to_round(src)
            return tr

        tr = fresh()
        lrs, opt = [], []
        try:
            if after_switch:
                d = _save(tr, tmp / f"s{r}")
                tr.close()
                tr = fresh()
                tr.load(d)
            n = 0
            while tr.train():
                n += 1
                lrs.append(tr.last["lr"])
                opt.append({float(s["step"]) for s in tr.opt.state.values()})
                if (r, n) in cuts:
                    d = _save(tr, tmp / f"c{r}_{n}")
                    tr.close()
                    tr = fresh()
                    tr.load(d)
            if end_cut:
                d = _save(tr, tmp / f"e{r}")
                tr.close()
                tr = fresh()
                tr.load(d)
                assert not tr.train()
            rounds.append({"round": dict(tr.round), "len": tr.epoch_len, "lr": lrs, "opt": opt, "start": tr.phase_start, "epoch_start": tr.epoch_start})
            src = _save(tr, tmp / f"end{r}")
            last = (list(tr.counters["loss"]), digest(tr), tr.counters["labels"])
        finally:
            tr.close()
    return last, rounds


def test_round_data_whole_teacher_dagger_and_human_subsample_041_r22_r26(rounddata, mix_end):
    from uranium import train, train2

    end, _ = mix_end
    tr = make_round(rounddata, ["r1", "r2"], round_share=0.75)
    try:
        assert tr.fp == tr.base_fp
        tr.load(end)
        mix_fp = tr.fp
        with pytest.raises(RuntimeError, match="starts round 1"):
            tr.to_round(end)
    finally:
        tr.close()
    tr = make_round(rounddata, ["r1"], round_share=0.75)
    try:
        tr.load(end)
        assert tr.fp == mix_fp and tr.phase == "mix"
        n0 = tr.step
        tr.to_round(end)
        assert tr.phase == "round" and tr.phase_start == n0 and tr.epoch_start == n0 and tr.epochs_cap == 1 and tr.lr_scale == pytest.approx(0.1)
        assert len(tr.opt.state) == 0 and tr.keep_due() is None
        assert tr.round == {"round": 1, "dagger_shards": ["r1"], "round_share": 0.75, "dagger_parts": {"r1": None}}
        assert tr.fp == train2.round_fingerprint(tr.base_fp, tr.round) != tr.base_fp
        assert tr.round_from == {"dir": end.name, "step": n0, "fingerprint": mix_fp, "phase": "mix"}
        sf = tr.feed.step_frames
        src = lambda it: it.meta["src"]
        teacher = [it for it in tr.all_items if src(it) == "botgen"]
        dagger = ld.catalog([rounddata / "r1"])
        keys = {it.key for it in tr.items}
        assert {it.key for it in teacher} <= keys and {it.key for it in dagger} <= keys
        assert not {it.key for it in ld.catalog([rounddata / "r2"])} & keys
        human = [it for it in tr.items if src(it) == "community"]
        assert human and {it.meta["map_family"] for it in human} <= {"fighting_spirit", "circuit_breaker"}
        info = tr.mix
        d_steps = sum(train2.bc_steps(it, sf) for it in dagger)
        assert info["dagger_steps"] == d_steps > 0 and info["round_share"] == 0.75 and "teacher_share" not in info
        assert all(it.entry.teacher[1] and it.meta["teacher"] for it in dagger)
        assert info["teacher_steps"] == d_steps + sum(train2.bc_steps(it, sf) for it in teacher)
        assert info["human_kept_steps"] == sum(train2.bc_steps(it, sf) for it in human)
        assert info["dagger_games"] == {"r1": len(dagger)}
        assert {it.key for it in tr.feed.items} == keys
        loads = [0]
        for it, lane in zip(tr.feed.items, tr.lanes_of):
            loads[lane] += it.steps(sf)
        assert tr.epoch_len == math.ceil(loads[0] / tr.cfg.steps)
        n = 0
        while tr.train():
            n += 1
        assert n == tr.epoch_len and tr.epoch == 0 and tr.ended
        meta = json.loads((_save(tr, end.parent / "r1end") / train.STATE).read_text(encoding="utf-8"))
        assert meta["phase"] == "round" and meta["round"] == tr.round and meta["fingerprint"] == tr.fp and meta["mix"]["dagger_steps"] == d_steps
        assert meta["round_from"]["phase"] == "mix" and meta["epoch_start"] == n0
    finally:
        tr.close()


def test_round_1_from_a_teacher_mix_epoch_end_before_the_last_epoch_041_r22_k526(rounddata, tmp_path):
    tr = make_round(rounddata, mix_epochs=2)
    try:
        while tr.train():
            pass
        tr.to_target()
        while tr.train():
            pass
        tr.to_mix()
        ends = []
        while tr.train():
            assert tr.last["epoch_end"] == tr.epoch_start + tr.epoch_len and tr.last["phase"] == "mix"
            ends.append(tr.last["epoch_end"])
            if tr.step == tr.last["epoch_end"]:
                break
        assert tr.epoch == 0 and tr.epochs_cap == 2 and len(set(ends)) == 1 and tr.last["lr"] == pytest.approx(3e-7)
        d = _save(tr, tmp_path / "e0")
    finally:
        tr.close()
    tr = make_round(rounddata, mix_epochs=2)
    try:
        tr.load(d)
        assert tr.ended and tr.epoch == 0
        tr.to_round(d)
        assert tr.phase == "round" and tr.train() and tr.last["epoch_end"] == tr.phase_start + tr.epoch_len
    finally:
        tr.close()


def test_round_refuses_unrelabelled_dagger_games_041_r22_ac5(rounddata, mix_end):
    end, _ = mix_end
    for name in ("nc", "nn"):
        tr = make_round(rounddata, [name])
        try:
            tr.load(end)
            with pytest.raises(RuntimeError, match="relabel them first"):
                tr.to_round(end)
            assert tr.phase == "mix"
        finally:
            tr.close()


def test_resume_past_total_refused_041_r40(rounddata, mix_end):
    from uranium import train, train2

    _, mid = mix_end
    step = json.loads((mid / train.STATE).read_text(encoding="utf-8"))["step"]
    tr = make_round(rounddata)
    try:
        tr.limit = step - 1
        with pytest.raises(train2.PastTotal, match="past --total"):
            tr.load(mid)
        assert tr.step == 0 and tr.phase == "all"
        tr.limit = step
        tr.load(mid)
        assert tr.step == step
    finally:
        tr.close()


def test_dagger_items_train_share_only_041_r22(tmp_path):
    import hashlib

    from uranium import train2
    from uranium.shard import split
    from uranium.shard.hashlist import write_hash_list

    root = tmp_path / "root"
    hd = root / split.HASHES
    hd.mkdir(parents=True)
    (hd / split.HALF_ROUND_SEED.name).write_text("7\n")
    listed = hashlib.sha256(bytes([201])).hexdigest()
    write_hash_list(root / split.TEST_ONLY_GAMES, [listed])
    write_hash_list(root / split.TEST_ONLY_PROBE_TRUNKS, [])
    write_hash_list(root / split.TEST_ONLY_B1_TRUNKS, [])
    for g in range(201, 241):
        _write_game(root / "dagger" / "r1", g, src="dagger", teacher="terran_react", teacher_col=teacher_blob(teacher_raws()))
    got = train2.dagger_items(["dagger/r1"], root)
    rules = split.load_rules(root)
    shares = {it.key: split.share(it.meta, rules) for it in ld.catalog([root / "dagger" / "r1"])}
    assert list(got) == ["dagger/r1"] and got["dagger/r1"]
    assert {it.key for it in got["dagger/r1"]} == {k for k, s in shares.items() if s == split.TRAIN}
    assert shares[(listed, 0)] == split.TEST and split.VAL in shares.values()
    assert len(got["dagger/r1"]) < len(shares)


def test_round_share_counts_teacher_and_dagger_bc_steps_041_r26():
    from uranium import train2

    teacher = [_fake("t", "botgen", "T", 3000, teacher="terran_react")]
    dagger = [_fake("d1", "dagger", "Z", 4000, teacher="terran_react"), _fake("d2", "dagger_r1", "P", 1000, teacher="terran_tp")]
    human = [_fake(f"h{r}{k}", "ladder", r, 100) for r in "TPZ" for k in range(100)]
    out, info = train2.mix_items(teacher + human, ["botgen"], 0.6, 3, 6, "natural", dagger)
    assert info["dagger_steps"] == 2400 + 1000 and info["teacher_steps"] == 1920 + 3400
    assert info["fraction"] == pytest.approx(5320 * 0.4 / 0.6 / 30000)
    assert info["human_kept_steps"] == pytest.approx(5320 * 0.4 / 0.6, abs=150)
    assert {"t", "d1", "d2"} <= {it.key[0] for it in out}
    base, _ = train2.mix_items(teacher + human, ["botgen"], 0.6, 3, 6, "natural")
    assert {it.key for it in base if it.meta["src"] == "ladder"} < {it.key for it in out if it.meta["src"] == "ladder"}
    with pytest.raises(RuntimeError, match="also in"):
        train2.mix_items(teacher + human + dagger[:1], ["botgen"], 0.6, 3, 6, "natural", dagger)


def test_round_resume_mid_and_end_same_as_uncut_041_r40_ac10_k525(rounddata, mix_end, tmp_path):
    end, _ = mix_end
    want, rounds = _chain(rounddata, tmp_path / "w", end)
    assert [r["round"]["round"] for r in rounds] == [1, 2] and rounds[1]["round"]["dagger_shards"] == ["r1", "r2"]
    for r in rounds:
        n = r["len"]
        w = max(1, math.ceil(0.05 * n))
        assert n >= 3 and len(r["lr"]) == n and r["opt"] == [{float(k)} for k in range(1, n + 1)] and r["epoch_start"] == r["start"]
        assert r["lr"][0] == pytest.approx(3e-5 / w) and r["lr"][-1] == pytest.approx(3e-7) and max(r["lr"]) == pytest.approx(3e-5)
    assert rounds[1]["start"] == rounds[0]["start"] + rounds[0]["len"] and rounds[1]["len"] > rounds[0]["len"]
    lr1 = rounds[0]["lr"]
    mid = (len(lr1) // 2, len(rounds[1]["lr"]) // 2)
    for k, kw in enumerate(({"cuts": ((1, 1), (1, mid[0]), (2, mid[1]))}, {"end_cut": True}, {"after_switch": True},
                            {"cuts": ((1, len(lr1) - 1), (2, 1))})):
        got, again = _chain(rounddata, tmp_path / f"g{k}", end, **kw)
        assert got == want, kw
        assert [(r["lr"], r["round"], r["len"]) for r in again] == [(r["lr"], r["round"], r["len"]) for r in rounds], kw


def test_round_refuses_other_list_share_and_bad_starts_041_r40_r22(rounddata, mix_end, tmp_path):
    from uranium import train

    end, mid = mix_end
    tr = make_round(rounddata)
    try:
        tr.load(mid)
        with pytest.raises(RuntimeError, match="inside an epoch"):
            tr.to_round(mid)
    finally:
        tr.close()
    tr = make_round(rounddata)
    try:
        tr.load(end)
        tr.to_round(end)
        assert tr.train() and tr.train()
        r1_mid = _save(tr, tmp_path / "r1mid")
        while tr.train():
            pass
        r1_end = _save(tr, tmp_path / "r1end")
        with pytest.raises(RuntimeError, match="its own --run"):
            tr.load(end)
    finally:
        tr.close()
    tr = make_round(rounddata, ["r1", "r2"])
    try:
        tr.load(r1_mid)
        with pytest.raises(RuntimeError, match="before its end"):
            tr.to_round(r1_mid)
    finally:
        tr.close()
    for names, pat in ((["r1"], "plus its own"), (["r2", "r1"], "plus its own"), (["r1", "r2", "r3"], "plus its own")):
        tr = make_round(rounddata, names)
        try:
            tr.load(r1_end)
            assert tr.round["dagger_shards"] == ["r1"] and tr.phase == "round"
            with pytest.raises(RuntimeError, match=pat):
                tr.to_round(r1_end)
        finally:
            tr.close()
    tr = make_round(rounddata, ["r2"])
    try:
        with pytest.raises(RuntimeError, match="not in \\[stage2\\] dagger_shards"):
            tr.load(r1_end)
    finally:
        tr.close()
    tr = make_round(rounddata, ["r1", "r2"])
    try:
        tr.load(r1_end)
        tr.to_round(r1_end)
        assert tr.train()
        r2_mid = _save(tr, tmp_path / "r2mid")
    finally:
        tr.close()
    for names, share in ((["r1", "r3"], 0.5), (["r1", "r2"], 0.6)):
        tr = make_round(rounddata, names, round_share=share)
        try:
            tr.load(r1_end)
            tr.to_round(r1_end)
            with pytest.raises(RuntimeError, match="resume refused"):
                tr.load(r2_mid)
        finally:
            tr.close()
    p = r2_mid / train.STATE
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["round"]["round_share"] = 0.6
    p.write_text(json.dumps(meta), encoding="utf-8")
    tr = make_round(rounddata, ["r1", "r2"], round_share=0.6)
    try:
        with pytest.raises(RuntimeError, match="config or bin table differs"):
            tr.load(r2_mid)
    finally:
        tr.close()


def test_round_config_checks_and_base_fingerprint_041_r22_r26_r40(rounddata, tmp_path):
    from uranium import train2

    with pytest.raises(ValueError, match="TBD"):
        train2.Stage2Cfg(world=0.5, teacher_sources=["botgen"], dagger_shards=["r1"]).check_round()
    with pytest.raises(ValueError, match="dagger_shards"):
        train2.Stage2Cfg(world=0.5, teacher_sources=["botgen"], round_share=0.5).check_round()
    with pytest.raises(ValueError, match="teacher_sources"):
        train2.Stage2Cfg(world=0.5, round_share=0.5, dagger_shards=["r1"]).check_round()
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        train2.Stage2Cfg(world=0.5, round_share=1.0).check()
    with pytest.raises(ValueError, match="twice"):
        train2.Stage2Cfg(world=0.5, dagger_shards=["r1", "r1"]).check()
    with pytest.raises(ValueError, match="at most 5"):
        train2.Stage2Cfg(world=0.5, dagger_shards=[f"r{k}" for k in range(6)]).check()
    assert train2.Stage2Cfg(world=0.5).round_share is None
    a = train2.Stage2Cfg(world=0.5, teacher_sources=["botgen"], teacher_share=0.5)
    b = train2.Stage2Cfg(world=0.5, teacher_sources=["botgen"], teacher_share=0.5, round_share=0.4, dagger_shards=["r1"])
    assert train2.stage2_fingerprint("x", a, ["botgen"]) == train2.stage2_fingerprint("x", b, ["botgen"])
    info = b.round_info()
    assert info == {"round": 1, "dagger_shards": ["r1"], "round_share": 0.4}
    fps = {train2.round_fingerprint("x", {**info, **d}) for d in ({}, {"round": 2}, {"dagger_shards": ["r2"]}, {"round_share": 0.5})}
    assert len(fps) == 4
    with pytest.raises(ValueError, match="DAgger items given"):
        train2.Stage2Trainer(None, [], "cpu", b, ["botgen"], dagger={})
    p = tmp_path / "c.toml"
    p.write_text('[data]\nsources = ["community", "botgen"]\n[stage2]\nworld = 0.5\nteacher_sources = ["botgen"]\nteacher_share = 0.5\n'
                 'round_share = 0.595\ndagger_shards = ["dagger/r1/shard"]\n', encoding="utf-8")
    _, _, _, s2 = train2.load_config(p)
    assert s2.round_share == 0.595 and s2.dagger_shards == ["dagger/r1/shard"]
    root = tmp_path / "shared"
    with pytest.raises(FileNotFoundError, match="not found"):
        train2.dagger_items(["dagger/r1/shard"], root)


def test_train2_main_round_from_checks_041_r22(tmp_path, monkeypatch, capsys):
    from uranium import device as dv
    from uranium import train, train2

    p = tmp_path / "c.toml"
    base = '[data]\nsources = ["community", "botgen"]\n[stage2]\nworld = 0.25\nteacher_sources = ["botgen"]\nteacher_share = 0.5\nrace_share = "cp4"\ndagger_shards = ["d/r1"]\n'
    p.write_text(base, encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))

    def reached(*a, **kw):
        raise _Reached

    monkeypatch.setattr(train, "data_folders", reached)
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    src = tmp_path / "cache" / "checkpoints" / "mix" / "ckpt-9"
    argv = ["--config", str(p), "--backend", "cpu", "--provisional"]
    assert train2.main(["--run", "mix", "--round-from", str(src), *argv]) == 2
    assert "DAgger round its own --run" in capsys.readouterr().err
    assert train2.main(["--run", "r1", "--round-from", str(src), *argv]) == 2
    assert "round_share" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        train2.main(["--run", "r1", "--round-from", str(src), "--mix-from", str(src), *argv])
    p.write_text(base + "round_share = 0.595\n", encoding="utf-8")
    with pytest.raises(_Reached):
        train2.main(["--run", "r1", "--round-from", str(src), *argv])


def test_train2_main_past_total_releases_lock_and_exits_2_041_r40(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from uranium import device as dv
    from uranium import train, train2
    from uranium.storage import session, stop

    p = tmp_path / "c.toml"
    p.write_text('[data]\nsources = ["community"]\n[stage2]\nworld = 0.25\nteacher_share = 0.5\nrace_share = "cp4"\n', encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    monkeypatch.setattr(stop, "install_stop_handler", lambda tag: None)
    monkeypatch.setattr(train, "map_pre_of", lambda: None)
    monkeypatch.setattr(train2, "stage2_items", lambda data, root: ([], None))
    monkeypatch.setattr(train2, "dagger_items", lambda shards, root: {"r1": ["dagger game"]})
    monkeypatch.setattr(train2, "dagger_parts", lambda shards, root: {})
    log, checks = [], []
    monkeypatch.setattr(train, "missing_precompute", lambda items, pre_of: train.MissingMaps(1, "no maps", ["map 1"]) if items == ["dagger game"] else None)

    class Tr:
        def __init__(self, *a, **kw):
            self.limit, self.phase, self.step, self.kernels = None, "all", 0, {}
            self.bins = SimpleNamespace(source="provisional")
            self.train = lambda: True

        def init_weights(self, d):
            pass

        def check_schedule(self, total):
            pass

        def load(self, d):
            log.append(("limit", self.limit))
            if self.limit is not None and 9 > self.limit:
                raise train2.PastTotal(f"{d}: update 9 is past --total {self.limit}")

        def close(self):
            log.append("closed")

    class Session:
        def __init__(self, *a, start_check, **kw):
            self.run = None
            checks.append(start_check(True))

        def train(self, tr):
            self.run = SimpleNamespace(release=lambda: log.append("released"))
            tr.load("ckpt-9")
            return 0

    monkeypatch.setattr(train2, "Stage2Trainer", Tr)
    monkeypatch.setattr(session, "TrainSession", Session)
    argv = ["--run", "r", "--config", str(p), "--init", str(tmp_path / "s1"), "--backend", "cpu", "--provisional"]
    assert train2.main([*argv, "--total", "5"]) == 2
    assert "past --total 5" in capsys.readouterr().err
    assert log == [("limit", 5), "released", "closed"]
    log.clear()
    assert train2.main([*argv, "--total", "0"]) == 0
    assert log == [("limit", None), "closed"] and len(checks) == 2 and all("no maps: map 1" in c for c in checks)


def _write_round_config(path):
    from test_train_stage1 import TINY

    tables = {
        "train": dict(lanes=1, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=2, label_threads=2, grad_terms_every=0, checkpoint_every=1),
        "data": {"sources": ["community", "botgen"]},
        "stage2": dict(world=0.5, teacher_sources=["botgen"], teacher_share=0.5, mix_epochs=1, race_share="cp4", round_share=0.5, dagger_shards=["r1"]),
        **{f"net.{k}": v for k, v in TINY.items()},
    }
    path.write_text("".join(f"[{t}]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in d.items()) for t, d in tables.items()), encoding="utf-8")
    return path


def _spawn_round(rd, root, config, src, tick):
    import subprocess
    import sys
    from pathlib import Path

    from test_ckpt_resume import _cfg

    c = _cfg(root, "pc-a")
    cmd = [sys.executable, str(Path(__file__).with_name("train_stage2_proc.py")), "--data", str(rd / "data"), "--dagger", str(rd), "--shared", str(c.shared),
           "--cache", str(c.cache), "--host", "pc-a", "--tick", str(tick), "--run", "r", "--config", str(config), "--round-from", str(src),
           "--backend", "cpu", "--provisional", "--total", "0"]
    with open(root / "stderr.log", "ab") as f:
        return c, subprocess.Popen(cmd, stderr=f)


def _round_result(rd, d):
    tr = make_round(rd)
    try:
        tr.load(d)
        return {"step": tr.step, "epoch": tr.epoch, "counters": tr.counters, "digest": digest(tr), "drop": tr.drop_gen.get_state().tolist(),
                "mix": tr.mix, "phase": tr.phase, "phase_start": tr.phase_start,
                "epoch_start": tr.epoch_start, "lr_scale": tr.lr_scale, "round": tr.round, "round_from": tr.round_from, "fp": tr.fp, "ended": tr.ended}
    finally:
        tr.close()


def test_killed_stage2_round_resumes_bit_equal_041_ac10_ac11(rounddata, mix_end, tmp_path):
    from storage_fake_train import kill_tree
    from test_ckpt_resume import _final, _latest, _wait
    from uranium import train
    from uranium.storage import status

    end, _ = mix_end
    start = json.loads((end / train.STATE).read_text(encoding="utf-8"))["step"]
    config = _write_round_config(tmp_path / "c.toml")
    for name in ("whole", "cut"):
        (tmp_path / name).mkdir()
    c, p = _spawn_round(rounddata, tmp_path / "whole", config, end, 0.0)
    assert p.wait(timeout=600) == 0 and status.is_done(c, "r")
    want = _round_result(rounddata, _final(c)[1])
    assert want["phase"] == "round" and want["ended"] and want["phase_start"] == start and want["step"] >= start + 3

    c, p = _spawn_round(rounddata, tmp_path / "cut", config, end, 1.0)
    try:
        _wait("a pushed round checkpoint", 300, lambda: _latest(c) > start)
    finally:
        kill_tree(p)
    before = _latest(c)
    assert start < before < want["step"] and not status.is_done(c, "r")
    c, p = _spawn_round(rounddata, tmp_path / "cut", config, end, 0.0)
    assert p.wait(timeout=600) == 0 and status.is_done(c, "r")
    assert _round_result(rounddata, _final(c)[1]) == want
    starts = [x["step"] for x in status.read_devices(c, "r") if x["event"] == "start"]
    assert len(starts) == 2 and starts[0] == start and before <= starts[1] <= before + 1
