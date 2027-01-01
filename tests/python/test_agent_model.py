import json
import threading
from dataclasses import fields

import numpy as np
import pytest
import torch

import feat_kit as fk
import model_kit as mk
from uranium import feat, proto
from uranium import transport as tr
from uranium.agent import server as sv
from uranium.agent.model import ACT_MS_WINDOW, CheckpointError, ModelPolicy, Step, WrongModel, autocast, read_weights, shared_view, state_put_, step_tensors
from uranium.agent.policies import PolicySpec, Router
from uranium.model.batch import ObsBatch
from uranium.model.config import UraniumNetConfig
from uranium.model.core import State
from uranium.model.heads import table_columns
from uranium.measure.scout import KEYS
from uranium.measure.session import SessionMetrics
from uranium.model.net import UraniumNet
from uranium.step import STEP_FRAMES

pytestmark = pytest.mark.cpp

SIDE = feat.MAP


def tiny(seed: int = 0, **over) -> UraniumNet:
    return mk.tiny_net(seed, SIDE, **over)


def save_ckpt(d, net: UraniumNet, schema=(feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION), manifest: bool = False, drop: str | None = None):
    from safetensors.torch import save_file

    d.mkdir(parents=True, exist_ok=True)
    sd = net.state_dict()
    save_file({f"net.{k}": sd[k].detach().cpu().contiguous() for k in sorted(sd) if drop is None or drop not in k}, str(d / "model.safetensors"))
    meta = {"net_config": net.cfg.to_dict(), "feature_schema": schema[0], "action_schema": schema[1]}
    (d / "train_state.json").write_text(json.dumps(meta), encoding="utf-8")
    if manifest:
        from uranium.storage.manifest import Manifest

        Manifest.build(d).write(d)
    return d


def game(session: int, spec: PolicySpec | None = None, info: bytes | None = None) -> sv.Game:
    g = sv.Game(session, 7, session, 0, info or fk.game_info())
    g.spec = spec
    return g


def frames(step: int, n: int) -> list[bytes]:
    rich = fk.rich_units()
    small = fk.Builder()
    small.add(fk.SELF, "Terran_SCV", (12, 12))
    small.add(fk.SELF, "Terran_Marine", (14, 12))
    small.add(fk.ENEMY, "Zerg_Zergling", (30, 30))
    pool = [fk.frame(1 + STEP_FRAMES * step, rich, True), fk.frame(1 + STEP_FRAMES * step, small)]
    return [pool[i % 2] for i in range(n)]


def batch(games: list[sv.Game], step: int) -> list[sv.Frame]:
    fs = frames(step, len(games))
    return [sv.Frame(g, 1 + STEP_FRAMES * step, m, None) for g, m in zip(games, fs)]


def policy(path, **kw) -> ModelPolicy:
    kw.setdefault("sample", "argmax")
    return ModelPolicy(str(path), "cpu", "f32", **kw)


def decode(msg: bytes):
    kind, body, arrays = proto.decode(msg)
    assert kind == proto.MSG_ACT
    return body, arrays


def test_model_policy_answers_six_frame_steps_032_r9_031_r9_020_r5(tmp_path):
    ck = save_ckpt(tmp_path / "run" / "ckpt-3", tiny())
    p = policy(ck, sample="stochastic")
    gs = [game(1), game(2)]
    for g in gs:
        p.start(g)
    for step in range(4):
        out = p.act(batch(gs, step))
        assert len(out) == 2
        for m in out:
            body, _ = decode(m)
            assert int(body["advance_frames"]) == STEP_FRAMES and int(body["surrender"]) == 0
    m = SessionMetrics.for_game(gs[0].info)
    assert p.wants_metrics(gs[0])
    rec = p.end(gs[0], sv.Result(7, 1, True, metrics=m.record()))
    sha = read_weights(str(ck)).sha256
    assert list(rec["model"]) == ["checkpoint", "sample", "decisions", *KEYS, "ops", "rush_combat"]
    assert (rec["model"]["checkpoint"], rec["model"]["sample"], rec["model"]["decisions"]) == (f"ckpt-3@{sha[:12]}", "stochastic", 4)
    assert rec["policy"] == "model" and rec["policy_version"] == f"ckpt-3@{sha[:12]}:stochastic"
    assert rec["decisions"] == 4 and rec["feature_errors"] == 0 and rec["policy_versions"] == [[0, f"ckpt-3@{sha[:12]}"]]
    assert sum(rec["exec_rejected"].values()) <= 4 and rec["act_ms"]["p50"] > 0
    assert p.free and p.free[-1] == 0


def test_sampled_choice_runs_through_the_executor_031_r4(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(3))
    p = policy(ck)
    gs = [game(i) for i in range(4)]
    for g in gs:
        p.start(g)
    sent = 0
    k = p.net.cfg.heads.max_select
    for step in range(6):
        out = p.act(batch(gs, step))
        last = p.last
        for j, i in enumerate(last["rows"]):
            pk = last["packed"][j]
            _, arrays = decode(out[i])
            if len(arrays["cmds"]):
                sent += 1
                assert int(pk[0]) != 0
            assert all(0 <= int(c) <= last["width"] for c in pk[2:2 + k])
    rej = sum(sum(s.rejected.values()) for s in p.sessions.values())
    dec = sum(s.decisions for s in p.sessions.values())
    assert dec == 24 and sent + rej <= dec and set().union(*(s.rejected for s in p.sessions.values())) <= set(feat.EXEC.values())


def test_batch_equals_per_session_no_state_mixing_032_r14_032_ac24_1(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(5))
    together = policy(ck)
    gs = [game(i) for i in range(3)]
    for g in gs:
        together.start(g)
    alone = []
    for i in range(3):
        p = policy(ck)
        p.start(game(i))
        alone.append(p)
    for step in range(5):
        fr = batch(gs, step)
        got = together.act(fr)
        lp_t = together.last["head_logp"]
        for i, p in enumerate(alone):
            want = p.act([sv.Frame(game(i), fr[i].frame, fr[i].msg, None)])
            assert got[i] == want[0]
            torch.testing.assert_close(lp_t[i], p.last["head_logp"][0], rtol=1e-5, atol=1e-5)


def test_session_start_resets_its_slot_032_r5_032_r14(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(6))
    p = policy(ck, capacity=1)
    g = game(1)
    p.start(g)
    for step in range(3):
        p.act(batch([g], step))
    assert int(p.bank.n[0]) == 3
    p.end(g, sv.Result(7, 1, True))
    g2 = game(2)
    p.start(g2)
    assert int(p.bank.n[0]) == 0 and float(p.bank.g.abs().sum()) == 0.0
    p.act(batch([g2], 0))
    fresh = policy(ck)
    fresh.start(game(9))
    fresh.act(batch([game(9)], 0))
    torch.testing.assert_close(p.last["head_logp"], fresh.last["head_logp"])


def test_slots_grow_past_capacity_032_r14(tmp_path):
    p = policy(save_ckpt(tmp_path / "c", tiny()), capacity=1)
    gs = [game(i) for i in range(3)]
    for g in gs:
        p.start(g)
    assert p.bank.rows == 4 and sorted(s.slot for s in p.sessions.values()) == [0, 1, 2]
    assert len(p.act(batch(gs, 0))) == 3


def test_weight_swap_applies_from_next_batch_and_rebuilds_kv_032_r16_032_ac24_3(tmp_path):
    a = save_ckpt(tmp_path / "run" / "ckpt-1", tiny(1))
    b = save_ckpt(tmp_path / "run" / "ckpt-2", tiny(2))
    p = policy(a)
    g = game(1)
    p.start(g)
    for step in range(3):
        p.act(batch([g], step))
    v_old = p.version
    v_new = p.request_load(str(b))
    assert p.version == v_old and v_new != v_old
    p.act(batch([g], 3))
    assert p.version == v_new and p.checkpoint == str(b.resolve()) and p.swaps == 1
    with torch.no_grad():
        again = p.net.refresh_state(p.bank)
    for f in fields(State):
        torch.testing.assert_close(getattr(p.bank, f.name), getattr(again, f.name))
    rec = p.end(g, sv.Result(7, 1, True))
    assert rec["policy_versions"] == [[0, v_old], [3, v_new]] and rec["policy_version"] == f"{v_new}:argmax"
    assert rec["checkpoint"] == str(b.resolve())


def test_idle_weight_swap_applies_before_routing_check_032_r16_k246(tmp_path):
    a = save_ckpt(tmp_path / "run" / "ckpt-1", tiny(1))
    b = save_ckpt(tmp_path / "run" / "ckpt-2", tiny(2))
    p = policy(a)
    v_new = p.request_load(str(b))
    with pytest.raises(WrongModel):
        p.start(game(1, PolicySpec(kind="model", name=str(a))))
    assert p.version == v_new and p.pending is None
    p.start(game(2, PolicySpec(kind="model", name=str(b))))
    p.start(game(3, PolicySpec(kind="model", name=v_new)))
    p.act(batch([game(2), game(3)], 0))
    rec = p.end(game(2), sv.Result(7, 1, True))
    assert rec["policy_versions"] == [[0, v_new]] and rec["checkpoint"] == str(b.resolve())


def test_input_sizes_beyond_the_encoder_checked_032_r6(tmp_path):
    for over in ({"privileged": 7}, {"observed_types": 9}):
        with pytest.raises(CheckpointError, match="032-R6"):
            policy(save_ckpt(tmp_path / str(len(over)) / next(iter(over)), tiny(input=over)))


def test_weight_swap_refuses_other_shapes_032_r16(tmp_path):
    p = policy(save_ckpt(tmp_path / "a", tiny()))
    other = save_ckpt(tmp_path / "b", tiny(core={"hidden": 48}))
    with pytest.raises(CheckpointError, match="032-R16"):
        p.request_load(str(other))
    assert p.pending is None


def test_old_checkpoint_without_simnorm_layernorm_refused_032_r31(tmp_path):
    old = save_ckpt(tmp_path / "old", tiny(), drop=".x_norm.")
    with pytest.raises(CheckpointError, match="LayerNorm ahead of SimNorm"):
        policy(old)
    p = policy(save_ckpt(tmp_path / "new", tiny()))
    with pytest.raises(CheckpointError, match="LayerNorm ahead of SimNorm"):
        p.request_load(str(old))
    assert p.pending is None


def test_checkpoint_schema_and_sizes_checked_032_r6(tmp_path):
    with pytest.raises(CheckpointError, match="032-R6"):
        policy(save_ckpt(tmp_path / "a", tiny(), schema=(feat.SCHEMA_VERSION - 1, feat.ACTION_SCHEMA_VERSION)))
    small = mk.tiny_net(0, 32)
    with pytest.raises(CheckpointError, match="032-R6"):
        policy(save_ckpt(tmp_path / "b", small))
    (tmp_path / "c").mkdir()
    with pytest.raises(CheckpointError, match="032-R28"):
        policy(tmp_path / "c")


def test_route_for_another_checkpoint_or_sampling_is_rejected_k246_032_r15(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny())
    p = policy(ck)
    with pytest.raises(WrongModel):
        p.start(game(1, PolicySpec(kind="model", name="checkpoints/other/ckpt-1")))
    with pytest.raises(WrongModel):
        p.start(game(1, PolicySpec(kind="model", name=str(ck), sampling="greedy")))
    p.start(game(2, PolicySpec(kind="model", name=str(ck), sampling="stochastic")))
    assert p.sessions[2].temp == 1.0
    p.start(game(3, PolicySpec(kind="model")))
    assert p.sessions[3].temp == 0.0
    p.start(game(4, PolicySpec(kind="model", name=p.version)))
    p.start(game(5, PolicySpec(kind="model", name=str(tmp_path / "x" / ".." / "c"))))
    for bad in ("../c", f"{p.version}x", "checkpoints/../c"):
        with pytest.raises(WrongModel):
            p.start(game(6, PolicySpec(kind="model", name=bad)))


def test_model_batch_error_ends_only_that_batch_032_r14_062_r2(tmp_path, monkeypatch):
    ck = save_ckpt(tmp_path / "c", tiny())
    p = policy(ck, batch=2)
    gs = [game(i) for i in range(4)]
    for g in gs:
        p.start(g)
    real = p.forward
    calls = []

    def flaky(obs, state, temp, lengths=None):
        calls.append(obs.rows)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(obs, state, temp, lengths)

    monkeypatch.setattr(p, "forward", flaky)
    out = p.act(batch(gs, 0))
    assert [m is None for m in out] == [False, False, True, True] and p.act_errors == 1
    assert p.act(batch(gs[:2], 1))[0] is not None
    recs = [p.end(g, sv.Result(7, 0, True)) for g in gs]
    assert "act_error" not in recs[0] and recs[2]["act_error"] == "RuntimeError: boom" and recs[3]["act_error"] == recs[2]["act_error"]
    assert p.sessions == {} and p.act_ms.maxlen == ACT_MS_WINDOW and p.stats()["act_ms"]["window"] == 2


def test_graph_switch_from_env_032_r19(tmp_path, monkeypatch):
    ck = save_ckpt(tmp_path / "c", tiny())
    monkeypatch.setenv("URANIUM_INFER_GRAPH", "maybe")
    with pytest.raises(ValueError, match="URANIUM_INFER_GRAPH"):
        policy(ck)
    monkeypatch.setenv("URANIUM_INFER_GRAPH", "on")
    assert policy(ck).graphed is None


def test_shared_drive_checkpoint_pulled_through_manifest_061_r11_k246(tmp_path, monkeypatch):
    shared, cache = tmp_path / "shared", tmp_path / "cache"
    rel = "checkpoints/r1/ckpt-8"
    save_ckpt(shared / rel, tiny(), manifest=True)
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(shared))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(cache))
    monkeypatch.setenv("URANIUM_SHARED_LOCAL", "0")
    w = read_weights(rel)
    assert w.dir == cache / rel and (cache / rel / "model.safetensors").is_file()
    p = policy(rel)
    p.start(game(1, PolicySpec(kind="model", name=rel)))
    rel2 = "checkpoints/r1/ckpt-9"
    save_ckpt(shared / rel2, tiny(4), manifest=True)
    with open(shared / rel2 / "model.safetensors", "r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 1]))
    from uranium.storage.manifest import ManifestMismatch

    with pytest.raises(ManifestMismatch, match="061-R7"):
        p.request_load(rel2)
    (shared / "checkpoints" / "r1" / "nomanifest").mkdir()
    with pytest.raises(CheckpointError, match="manifest"):
        p.request_load("checkpoints/r1/nomanifest")
    with pytest.raises(CheckpointError, match="manifest"):
        p.request_load(str(shared / "checkpoints" / "r1" / "nomanifest"))
    w = read_weights(str(shared / rel))
    assert w.name == rel and w.dir == cache / rel
    p.start(game(2, PolicySpec(kind="model", name=str(shared / rel))))
    p.start(game(3, PolicySpec(kind="model", name="checkpoints/./r1/ckpt-8")))
    monkeypatch.setenv("URANIUM_SHARED_LOCAL", "1")
    assert read_weights(rel).dir == shared / rel


def test_control_load_swaps_weights_032_r16_020_r11_061_r11(tmp_path, monkeypatch):
    from uranium.agent.control import Client, Control

    shared = tmp_path / "shared"
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(shared))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("URANIUM_SHARED_LOCAL", "0")
    a = save_ckpt(shared / "checkpoints" / "a", tiny(1), manifest=True)
    save_ckpt(shared / "checkpoints" / "b", tiny(2), manifest=True)
    p = policy("checkpoints/a")
    router = Router({"model": p})
    ctl = Control(router, "127.0.0.1:0")
    try:
        with Client(ctl.addr) as c:
            assert c.model()["version"] == p.version and c.model()["batches"] == 0
            v = c.load("checkpoints/b")
            assert c.call({"op": "load"})["ok"] is False
            assert c.call({"op": "load", "checkpoint": "checkpoints/missing"})["ok"] is False
            for bad in (str(a), "checkpoints/../checkpoints/b", "../outside"):
                r = c.call({"op": "load", "checkpoint": bad})
                assert r["ok"] is False and "061-R11" in r["error"]
    finally:
        ctl.close()
    assert p.pending is not None and p.pending.version == v
    no_model = Router({"t0": object()})
    from uranium.agent.control import handle

    assert handle(no_model, b'{"op": "load", "checkpoint": "x"}')["ok"] is False


def _bridge(addr: str, slot: int, steps: int, out: dict):
    with tr.connect(addr, 5000) as c:
        c.send(tr.hello(7, slot))
        c.send(fk.game_info())
        acts = []
        for step in range(steps):
            c.send(frames(step, 2)[slot])
            acts.append(c.recv(10000))
        end = np.zeros(1, proto.GAME_END)
        end[0]["frame"], end[0]["winner"] = 1 + STEP_FRAMES * steps, slot
        c.send(proto.encode(proto.MSG_GAME_END, end))
    out[slot] = acts


def test_served_through_agent_server_and_router_062_r2_001_r6(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny())
    p = policy(ck)
    router = Router({"model": p}, PolicySpec(kind="model", sampling="stochastic"))
    with sv.Server() as s:
        addr = s.listen("127.0.0.1:0")
        out = {}
        ts = [threading.Thread(target=_bridge, args=(addr, i, 5, out)) for i in range(2)]
        for t in ts:
            t.start()
        results = sv.Serve(s, router).run(games=2)
        for t in ts:
            t.join()
    assert sorted(out) == [0, 1] and all(len(v) == 5 for v in out.values())
    for v in out.values():
        for m in v:
            assert int(decode(m)[0]["advance_frames"]) == STEP_FRAMES
    recs = [r.record() for r in results]
    assert all(r["policy"] == "model" and r["sampling"] == "stochastic" and r["decisions"] == 5 for r in recs)
    assert p.sessions == {} and len(p.free) == p.bank.rows


def gpu_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA or ROCm device")


def run_steps(p: ModelPolicy, steps: int, n: int = 3) -> list:
    gs = [game(i) for i in range(n)]
    for g in gs:
        p.start(g)
    out = []
    for step in range(steps):
        msgs = p.act(batch(gs, step))
        out.append((msgs, p.last["head_logp"].clone(), p.last["packed"].copy()))
    return out


def test_warmup_cpu_smallest_shape_first_game_unchanged_020_r15_k562(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(5))

    def play(warm: bool):
        p = policy(ck, sample="stochastic", seed=11, batch=4)
        info = p.warmup(16) if warm else None
        return info, run_steps(p, 4)

    info, warmed = play(True)
    _, cold = play(False)
    assert info["batches"] == [1] and info["widths"] == [64] and info["temps"] == [1.0]
    assert info["shapes"] == 1 and info["graphs"] is None and info["out_of_memory"] == [] and info["seconds"] >= 0
    for (ma, la, pa), (mb, lb, pb) in zip(warmed, cold, strict=True):
        assert ma == mb and torch.equal(la, lb) and np.array_equal(pa, pb)


def test_eval_server_batch_within_warmup_range_020_r15_k566(tmp_path, monkeypatch):
    import argparse

    from uranium.agent import cli
    from uranium.runner import dagger
    from uranium.runner import evalworker as W

    class Started(Exception):
        pass

    cmds = []

    def fake_server(cmd, log_path, abort=None):
        cmds.append(cmd)
        raise Started

    monkeypatch.setattr(dagger, "InferServer", fake_server)
    ck = save_ckpt(tmp_path / "c", tiny(5))
    with pytest.raises(Started):
        W.start_infer(str(ck), "127.0.0.1:0", "127.0.0.1:0", "cpu", 3, tmp_path / "log", warmup_batch=W.INFER_BATCH)
    parser = argparse.ArgumentParser()
    cli.build(parser)
    a = parser.parse_args(cmds[0][4:])
    assert a.batch == W.INFER_BATCH == 16 and a.warmup_batch == W.INFER_BATCH
    p = policy(a.checkpoint, capacity=a.capacity, batch=a.batch)
    rows = []
    forward = p.forward

    def record(obs, state, temp, lengths=None):
        rows.append(obs.rows)
        return forward(obs, state, temp, lengths)

    monkeypatch.setattr(p, "forward", record)
    gs = [game(i) for i in range(20)]
    for g in gs:
        p.start(g)
    out = p.act(batch(gs, 0))
    warm = {1 << k for k in range(a.warmup_batch.bit_length())}
    assert all(m is not None for m in out) and sorted(rows) == [4, 16]
    assert {1 << (r - 1).bit_length() for r in rows} <= warm


@pytest.mark.gpu
def test_device_matches_cpu_032_ac1_k29(tmp_path, monkeypatch):
    gpu_or_skip()
    ck = save_ckpt(tmp_path / "c", tiny(7))
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    cpu = run_steps(policy(ck), 4)
    for graph in (False, True):
        dev = run_steps(ModelPolicy(str(ck), "cuda", "f32", sample="argmax", graph=graph), 4)
        tol = 1e-4
        for (m_c, lp_c, pk_c), (m_d, lp_d, pk_d) in zip(cpu, dev):
            torch.testing.assert_close(lp_d, lp_c, rtol=tol, atol=tol)
            assert np.array_equal(pk_c, pk_d) and m_c == m_d


@pytest.mark.gpu
def test_device_from_env_graph_switch_032_r19(tmp_path, monkeypatch):
    gpu_or_skip()
    ck = save_ckpt(tmp_path / "c", tiny(7))
    for mode, on in (("off", False), ("on", True)):
        monkeypatch.setenv("URANIUM_INFER_GRAPH", mode)
        assert (ModelPolicy(str(ck), "cuda", "f32").graphed is not None) is on


def _kl(lc, ld):
    pc = lc.float().exp()
    return torch.where(pc > 0, pc * (lc.float() - ld.float()), torch.zeros_like(pc)).sum(-1)


@pytest.mark.gpu
def test_cuda_bf16_within_ac1_limits_032_ac1_032_r8(tmp_path):
    gpu_or_skip()
    if torch.version.hip:
        pytest.skip("bf16 is the CUDA host precision (032-R8)")
    ck = save_ckpt(tmp_path / "c", tiny(8))
    cpu = run_steps(policy(ck), 4, n=16)
    for graph in (False, True):
        dev = run_steps(ModelPolicy(str(ck), "cuda", "bf16", sample="argmax", graph=graph), 4, n=16)
        assert max(float((d[1] - c[1]).abs().max()) for c, d in zip(cpu, dev)) <= 0.15
        same = sum(int((d[2] == c[2]).all(1).sum()) for c, d in zip(cpu, dev))
        assert same >= 0.95 * sum(len(c[2]) for c in cpu)
    net = mk.tiny_net(8)
    o = mk.obs(net.cfg, 64, 24, seed=3)
    with torch.no_grad():
        lab = mk.labels_from(net.act(o, net.zero_state(64), 0.0).chosen)
        ref = net.forward_seq(o, lab, net.zero_state(64), 1).heads
        dev = torch.device("cuda")
        net_d = mk.tiny_net(8).to(dev)
        with autocast(dev, "bf16"):
            got = net_d.forward_seq(o.to(dev), lab.to(dev), net_d.zero_state(64, dev), 1).heads
    used = ref["used"]
    for j, k in enumerate(("action", "queued", "target_unit", "target_loc")):
        kl = _kl(ref["dists"][k], got["dists"][k].cpu())
        w = used[:, (0, 1, 3, 4)[j]]
        assert float((kl * w).sum() / w.sum().clamp_min(1)) <= 1e-3, k
    act = ref["dists"]["selected_active"].float()
    kl = _kl(ref["dists"]["selected"], got["dists"]["selected"].cpu())
    assert float((kl * act).sum() / act.sum().clamp_min(1)) <= 1e-3


@pytest.mark.gpu
@pytest.mark.parametrize("expandable", [False, True])
def test_graph_replay_matches_eager_pads_batch_and_resets_on_swap_032_r19(tmp_path, expandable):
    import os

    gpu_or_skip()
    if expandable and torch.version.hip:
        pytest.skip("expandable_segments is refused on ROCm (060-R9)")
    before = "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    torch._C._accelerator_setAllocatorSettings(f"expandable_segments:{expandable}")
    try:
        _graph_swap_run(tmp_path)
    finally:
        torch._C._accelerator_setAllocatorSettings(f"expandable_segments:{before}")


def _graph_swap_run(tmp_path):
    a = save_ckpt(tmp_path / "a", tiny(9))
    b = save_ckpt(tmp_path / "b", tiny(10))
    eager = ModelPolicy(str(a), "cuda", "f32", sample="argmax", graph=False)
    graph = ModelPolicy(str(a), "cuda", "f32", sample="argmax", graph=True)
    gs = [game(i) for i in range(3)]
    for p in (eager, graph):
        for g in gs:
            p.start(g)
    for step in range(5):
        if step == 3:
            for p in (eager, graph):
                p.request_load(str(b))
        fr = batch(gs, step)
        assert eager.act(fr) == graph.act(fr)
        torch.testing.assert_close(graph.last["head_logp"], eager.last["head_logp"], rtol=1e-5, atol=1e-5)
    assert graph.graphed.captures == 2 and set(graph.graphed.graphs) == {(0.0, 4, 64)}


@pytest.mark.gpu
def test_graph_stochastic_draws_differ_per_replay_d18(tmp_path):
    gpu_or_skip()
    p = ModelPolicy(str(save_ckpt(tmp_path / "a", tiny(11))), "cuda", "f32", sample="stochastic", graph=True)
    seen = set()
    for _ in range(4):
        out = run_steps(p, 2, n=2)
        seen.update(tuple(int(x) for x in pk[:, -1]) for _, _, pk in out)
        for g in list(p.sessions):
            p.end(game(g), sv.Result(7, 0, True))
    assert len(seen) > 1 and p.graphed.captures == 1


@pytest.mark.gpu
def test_graph_failure_falls_back_to_eager_for_that_key_032_r19(tmp_path, monkeypatch):
    gpu_or_skip()
    ck = save_ckpt(tmp_path / "a", tiny(12))
    eager = ModelPolicy(str(ck), "cuda", "f32", sample="argmax", graph=False)
    graph = ModelPolicy(str(ck), "cuda", "f32", sample="argmax", graph=True)

    def broken(*a):
        raise RuntimeError("capture refused")

    monkeypatch.setattr(graph.graphed, "_capture", broken)
    gs = [game(i) for i in range(3)]
    for p in (eager, graph):
        for g in gs:
            p.start(g)
    for step in range(3):
        fr = batch(gs, step)
        assert eager.act(fr) == graph.act(fr)
        torch.testing.assert_close(graph.last["head_logp"], eager.last["head_logp"], rtol=1e-5, atol=1e-5)
    assert set(graph.graphed.eager_keys) == {(0.0, 4, 64)} and graph.graphed.graphs == {} and graph.act_errors == 0
    assert graph.stats()["graph_eager"] == {"(0.0, 4, 64)": "RuntimeError: capture refused"}


def test_shared_view_one_store_per_key_grows_032_r19_k563():
    store = {}
    a = shared_view(store, "x", torch.ones(2, 3))
    b = shared_view(store, "x", torch.ones(1, 3))
    assert a.shape == (2, 3) and a.is_contiguous() and b.data_ptr() == a.data_ptr() and len(store) == 1
    c = shared_view(store, "x", torch.ones(4, 3))
    assert c.data_ptr() != a.data_ptr() and store[("x", torch.float32)].numel() == 12 and len(store) == 1
    shared_view(store, "x", torch.ones(2, dtype=torch.long))
    assert len(store) == 2


def test_graph_share_switch_from_env_032_r19_k563(tmp_path, monkeypatch):
    ck = save_ckpt(tmp_path / "c", tiny())
    monkeypatch.setenv("URANIUM_INFER_GRAPH_SHARE", "maybe")
    with pytest.raises(ValueError, match="URANIUM_INFER_GRAPH_SHARE"):
        policy(ck)


def _rand_obs(p: ModelPolicy, b: int, w: int, gen: torch.Generator):
    obs = p._dummy_obs(b, w)
    for name in ("entity_cont", "entity_pos", "spatial", "scalar"):
        t = getattr(obs, name)
        t.copy_(torch.randn(t.shape, generator=gen))
    n = torch.randint(1, w + 1, (b,), generator=gen)
    obs.entity_mask.copy_(torch.arange(w)[None] < n[:, None])
    return obs


def _rand_state(p: ModelPolicy, b: int, gen: torch.Generator) -> State:
    s = p.net.zero_state(b, p.device)
    for name in ("g", "h", "k", "v"):
        t = getattr(s, name)
        t.copy_(torch.randn(t.shape, generator=gen))
    s.n.copy_(torch.randint(0, 3, (b,), generator=gen))
    return s


@pytest.mark.gpu
def test_graph_shared_buffers_same_bits_as_own_buffers_032_r19_k563(tmp_path, monkeypatch):
    gpu_or_skip()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    det, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        _shared_vs_own(tmp_path, monkeypatch)
    finally:
        torch.use_deterministic_algorithms(det, warn_only=warn)


def _shared_vs_own(tmp_path, monkeypatch):
    ck = save_ckpt(tmp_path / "a", tiny(13))
    shapes = [(4, 64, 0.0), (16, 192, 1.0), (1, 128, 0.0), (3, 64, 1.0), (16, 192, 0.0), (4, 64, 0.0), (2, 128, 1.0), (8, 192, 1.0)]
    runs = {}
    for share in ("off", "on"):
        monkeypatch.setenv("URANIUM_INFER_GRAPH_SHARE", share)
        p = ModelPolicy(str(ck), "cuda", "f32", sample="argmax", graph=True)
        gen = torch.Generator().manual_seed(5)
        torch.manual_seed(7)
        outs = []
        for b, w, t in shapes:
            step = p.forward(_rand_obs(p, b, w, gen), _rand_state(p, b, gen), t)
            outs.append([x.cpu().clone() for x in step_tensors(step)])
        runs[share] = (outs, p.graphed)
    for off, on in zip(runs["off"][0], runs["on"][0], strict=True):
        assert all(torch.equal(a, b) for a, b in zip(off, on, strict=True))
    g = runs["on"][1]
    assert g.share and not runs["off"][1].share and g.captures == 7 and len(g.graphs) == 7
    assert len(g.inputs) == len(fields(ObsBatch)) + len(fields(State)) and len(g.outputs) == len(outs[0])


def test_agent_meta_no_belief_kernel_060_r1(tmp_path, monkeypatch):
    save_ckpt(tmp_path / "ck", mk.tiny_net(side=128))
    monkeypatch.setenv("URANIUM_BELIEF_LOOP", "fused")
    p = ModelPolicy(str(tmp_path / "ck"), "cpu", "f32")
    assert "URANIUM_BELIEF_LOOP=torch" in p.kernels and "URANIUM_BELIEF_LOOP=fused" not in p.kernels


def test_agent_meta_select_kernel_060_r1(tmp_path, monkeypatch):
    save_ckpt(tmp_path / "ck", mk.tiny_net(side=128))
    monkeypatch.setenv("URANIUM_SELECT_LOOP", "fused")
    monkeypatch.setenv("URANIUM_CORE_LOOP", "fused")
    monkeypatch.setenv("URANIUM_SMALL_LINEAR", "fused")
    p = ModelPolicy(str(tmp_path / "ck"), "cpu", "f32")
    assert "URANIUM_SELECT_LOOP=torch" in p.kernels and "URANIUM_SELECT_LOOP=fused" not in p.kernels
    assert "URANIUM_CORE_LOOP=torch" in p.kernels and "URANIUM_SMALL_LINEAR=torch" in p.kernels


def test_agent_passes_live_entity_counts_032_r19(tmp_path, monkeypatch):
    from uranium.kernels import pack

    save_ckpt(tmp_path / "ck", mk.tiny_net(side=128))
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    p = ModelPolicy(str(tmp_path / "ck"), "cpu", "f32")
    assert "URANIUM_ENTITY_PACK=off" in p.kernels
    seen = []
    monkeypatch.setattr(p.net, "act", lambda obs, state, temp, lengths=None, act=p.net.act: seen.append((obs.entity_mask.shape, list(lengths))) or act(obs, state, temp, lengths=lengths))
    p.warmup(1)
    assert seen and all(n == [shape[1]] * shape[0] for shape, n in seen)


def core_loop_net(seed, **over):
    return tiny(seed, **over, summary={"x": 256}, core={"hidden": 512, "input": 256, "gru_norm": True, "gru_form": "dreamer", "inp_norm": True},
                memory={"d_model": 256, "layers": 2, "heads": 4, "read_heads": 4, "ffn": 512, "tokens": 32})


@pytest.mark.gpu
@pytest.mark.parametrize("graph", [False, True])
def test_agent_core_loop_same_play_over_swap_restore_and_growth_032_r19_032_r14(tmp_path, monkeypatch, graph):
    from uranium.agent.model import GraphedAct
    from uranium.kernels import core as ck

    gpu_or_skip()
    a, b = save_ckpt(tmp_path / "a", core_loop_net(9)), save_ckpt(tmp_path / "b", core_loop_net(10))
    ps = {}
    for mode in ck.CORE_LOOP_MODES:
        monkeypatch.setenv(ck.CORE_LOOP, mode)
        ps[mode] = ModelPolicy(str(a), "cuda", "f32", sample="argmax", graph=graph, capacity=2)
    assert "URANIUM_CORE_LOOP=fused" in ps["fused"].kernels
    gs, kept = [game(i) for i in range(3)], {}
    real = GraphedAct._capture

    def flaky(self, obs, state, temp, *rest):
        if self.net is ps["fused"].net and obs.rows == 4:
            raise RuntimeError("simulated capture failure")
        return real(self, obs, state, temp, *rest)

    monkeypatch.setattr(GraphedAct, "_capture", flaky)
    for step in range(20):
        out = {}
        for mode, p in ps.items():
            monkeypatch.setenv(ck.CORE_LOOP, mode)
            if step == 0:
                for g in gs[:2]:
                    p.start(g)
            if step == 5:
                p.start(gs[2])
            if step == 9:
                kept[mode] = p.slot_state(p.sessions[0].slot)
            if step == 12:
                p.set_slot_state(p.sessions[0].slot, kept[mode])
            if step == 15:
                p.request_load(str(b))
            out[mode] = p.act(batch(gs[:2] if step < 5 else gs, step))
        assert out["torch"] == out["fused"], step
        torch.testing.assert_close(ps["fused"].last["head_logp"], ps["torch"].last["head_logp"], rtol=1e-3, atol=1e-3)
    for i in range(3):
        x, y = (p.slot_state(p.sessions[i].slot) for p in ps.values())
        assert int(x["n"]) == int(y["n"]) and all(np.allclose(x[k], y[k], rtol=1e-3, atol=1e-3) for k in x)
    assert ps["fused"].swaps == 1 and not any(p.act_errors for p in ps.values())


@pytest.mark.gpu
def test_graph_core_split_writes_due_rows_like_reference_032_r19(tmp_path, monkeypatch):
    from uranium.kernels import core as ck

    gpu_or_skip()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    p = ModelPolicy(str(save_ckpt(tmp_path / "a", core_loop_net(9))), "cuda", "f32", sample="argmax", graph=True)
    gen, every = torch.Generator().manual_seed(3), p.net.core.every
    for b, n in ((1, [every - 1]), (2, [0, 2 * every - 1]), (3, [every - 1, 5, 33 * every - 1]), (4, [1, 2, 3, 4]), (3, [every - 1] * 3)):
        obs, state = _rand_obs(p, b, 64, gen), _rand_state(p, b, gen)
        state.n.copy_(torch.tensor(n, device=p.device))
        monkeypatch.setenv(ck.CORE_LOOP, "torch")
        want = p.net.act(obs, state, 0.0)
        monkeypatch.setenv(ck.CORE_LOOP, "fused")
        kept = State(*(getattr(state, f.name).clone() for f in fields(State)))
        got = p.graphed(obs, state, 0.0)
        got = Step({k: v.clone() for k, v in got.chosen.items()}, got.head_logp, State(*(getattr(got.state, f.name).clone() for f in fields(State))))
        assert all(torch.equal(getattr(state, f.name), getattr(kept, f.name)) for f in fields(State))
        bank, rows = _rand_state(p, 6, gen), torch.tensor([4, 0, 5, 2][:b], device=p.device)
        for f in fields(State):
            getattr(bank, f.name)[rows] = getattr(state, f.name)
        rest = torch.tensor([i for i in range(6) if i not in rows.tolist()], device=p.device)
        before = bank.index(rest)
        slots = p.graphed(obs, ck.Slots(bank, rows), 0.0)
        assert slots.state.due.tolist() == [i for i, v in enumerate(n) if v % every == every - 1]
        state_put_(bank, rows, slots.state)
        for f in fields(State):
            w = getattr(want.state, f.name)
            torch.testing.assert_close(getattr(got.state, f.name).to(w.dtype), w, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(getattr(bank, f.name)[rows].to(w.dtype), w, rtol=1e-3, atol=1e-3)
            assert torch.equal(getattr(bank, f.name)[rest], getattr(before, f.name))
        for k, v in want.chosen.items():
            assert torch.equal(got.chosen[k], v) and torch.equal(slots.chosen[k], v), k
    assert p.graphed.captures == 3 and not p.graphed.eager_keys


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["f32", "bf16"])
@pytest.mark.parametrize("share", ["off", "on"])
def test_graph_parts_around_packed_entities_same_as_eager_032_r19(tmp_path, monkeypatch, share, precision):
    gpu_or_skip()
    if precision == "bf16" and torch.version.hip:
        pytest.skip("bf16 is the CUDA host precision (032-R8)")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    det, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        _parts_vs_eager(tmp_path, monkeypatch, share, precision)
    finally:
        torch.use_deterministic_algorithms(det, warn_only=warn)


def _parts_vs_eager(tmp_path, monkeypatch, share, precision):
    import uranium.agent.model as am
    from uranium.kernels import core as ck
    from uranium.kernels import pack

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    monkeypatch.setenv("URANIUM_INFER_GRAPH_SHARE", share)
    a, b = (save_ckpt(tmp_path / n, core_loop_net(s, entity={"d_model": 384, "heads": 12})) for n, s in (("a", 9), ("b", 10)))
    p = ModelPolicy(str(a), "cuda", precision, graph=True)
    assert {"URANIUM_ENTITY_PACK=on", "URANIUM_CORE_LOOP=fused"} <= set(p.kernels)
    gen = torch.Generator().manual_seed(6)
    for i, (rows, width, temp) in enumerate([(3, 64, 1.0), (16, 192, 1.0), (4, 64, 0.0), (8, 128, 1.0), (3, 64, 1.0), (16, 192, 0.0), (17, 64, 1.0), (4, 64, 1.0)]):
        if i == 6:
            p.request_load(str(b))
            p._apply_pending()
            assert p.graphed.count() == 0
        obs, bank = _rand_obs(p, rows, width, gen), _rand_state(p, 20, gen)
        n = obs.entity_mask.sum(1).cpu().numpy()
        at = torch.randperm(20, generator=gen)[:rows].to(p.device)
        got = {}
        for on in (16, 0):
            monkeypatch.setattr(am, "PARTS_MAX", on)
            torch.cuda.manual_seed(i)
            s = p.forward(obs, ck.Slots(bank, at), temp, n)
            mine = State(*(getattr(bank, f.name).clone() for f in fields(State)))
            state_put_(mine, at, s.state)
            got[on] = ({k: v.clone() for k, v in s.chosen.items()}, s.head_logp.clone(), mine, torch.cuda.get_rng_state())
        assert all(torch.equal(got[16][0][k], got[0][0][k]) for k in got[0][0]) and torch.equal(got[16][3], got[0][3])
        torch.testing.assert_close(got[16][1], got[0][1], rtol=1e-5, atol=1e-5)
        for f in fields(State):
            torch.testing.assert_close(getattr(got[16][2], f.name), getattr(got[0][2], f.name), rtol=1e-4, atol=1e-5)
    assert not p.graphed.eager_keys and p.graphed.parts


@pytest.mark.gpu
@pytest.mark.parametrize("fail_at", [2, 3], ids=["warmup", "capture"])
def test_graph_parts_failure_and_batch_limit_fall_back_to_eager_032_r19(tmp_path, monkeypatch, fail_at):
    from uranium.kernels import core as ck
    from uranium.kernels import pack

    gpu_or_skip()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    ckpt = str(save_ckpt(tmp_path / "a", core_loop_net(9, entity={"d_model": 384, "heads": 12})))
    p, small = (ModelPolicy(ckpt, "cuda", "f32", graph=True, graph_max_batch=m) for m in (0, 2))
    gen = torch.Generator().manual_seed(8)
    obs, bank, at = _rand_obs(p, 4, 64, gen), _rand_state(p, 6, gen), torch.arange(4, device=p.device)
    n, real, calls = obs.entity_mask.sum(1).cpu().numpy(), p.net.heads.forward, []

    def flaky(*a, **k):
        out = real(*a, **k)
        calls.append(1)
        if len(calls) == fail_at:
            raise RuntimeError("simulated head failure")
        return out

    torch.cuda.manual_seed(3)
    want = small.forward(obs, ck.Slots(bank, at), 1.0, n)
    assert small.graphed.count() == 0 and not small.graphed.eager_keys
    monkeypatch.setattr(p.net.heads, "forward", flaky)
    for _ in range(2):
        torch.cuda.manual_seed(3)
        got = p.forward(obs, ck.Slots(bank, at), 1.0, n)
        assert all(torch.equal(got.chosen[k], v) for k, v in want.chosen.items())
    assert list(p.graphed.eager_keys) == [("packed", 4, 64)] and p.graphed.count() == 0


@pytest.mark.gpu
def test_graph_core_returned_state_feeds_next_step_032_r19(tmp_path, monkeypatch):
    from uranium.kernels import core as ck

    gpu_or_skip()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    p = ModelPolicy(str(save_ckpt(tmp_path / "a", core_loop_net(9))), "cuda", "f32", sample="argmax", graph=True)
    gen, every = torch.Generator().manual_seed(4), p.net.core.every
    got = want = _rand_state(p, 2, gen)
    got.n.copy_(torch.tensor([every - 3, 2 * every - 2], device=p.device))
    for _ in range(every + 3):
        obs = _rand_obs(p, 2, 64, gen)
        monkeypatch.setenv(ck.CORE_LOOP, "torch")
        want = p.net.act(obs, want, 0.0).state
        monkeypatch.setenv(ck.CORE_LOOP, "fused")
        got = p.graphed(obs, got, 0.0).state
        assert torch.equal(got.n, want.n)
        for name in ("g", "h", "k", "v"):
            w = getattr(want, name)
            torch.testing.assert_close(getattr(got, name).to(w.dtype), w, rtol=1e-3, atol=1e-3)
    assert p.graphed.captures == 1 and not p.graphed.eager_keys


@pytest.mark.gpu
@pytest.mark.parametrize("graph", [False, True])
def test_agent_small_linear_same_play_over_swap_032_r19_060_r1(tmp_path, monkeypatch, graph):
    from uranium.kernels import small

    gpu_or_skip()
    size = {"summary": {"x": 256}, "core": {"hidden": 512}, "heads": {"ar": 512}}
    a, b = save_ckpt(tmp_path / "a", tiny(9, **size)), save_ckpt(tmp_path / "b", tiny(10, **size))
    ps = {}
    for mode in small.SMALL_LINEAR_MODES:
        monkeypatch.setenv(small.SMALL_LINEAR, mode)
        ps[mode] = ModelPolicy(str(a), "cuda", "f32", sample="argmax", graph=graph)
        on = [n for n, m in ps[mode].net.named_modules() if "forward" in vars(m)]
        assert on == (list(small.targets(ps[mode].net)) if mode == "fused" else []) and (mode == "torch" or on)
    assert "URANIUM_SMALL_LINEAR=fused" in ps["fused"].kernels
    gs = [game(i) for i in range(2)]
    for p in ps.values():
        for g in gs:
            p.start(g)
    for step in range(6):
        if step == 3:
            for p in ps.values():
                p.request_load(str(b))
        assert ps["torch"].act(batch(gs, step)) == ps["fused"].act(batch(gs, step))
        torch.testing.assert_close(ps["fused"].last["head_logp"], ps["torch"].last["head_logp"], rtol=1e-3, atol=1e-3)
    assert ps["fused"].swaps == 1 and not any(p.act_errors for p in ps.values())


@pytest.mark.gpu
@pytest.mark.parametrize("graph", [False, True])
def test_agent_spatial_fuse_installed_same_play_over_swap_032_r19_060_r1(tmp_path, monkeypatch, graph):
    from uranium.kernels import spatial

    gpu_or_skip()
    a, b = save_ckpt(tmp_path / "a", UraniumNet(UraniumNetConfig(), table_columns())), save_ckpt(tmp_path / "b", UraniumNet(UraniumNetConfig(), table_columns()))
    ps = {}
    for mode in spatial.SPATIAL_FUSE_MODES:
        monkeypatch.setenv(spatial.SPATIAL_FUSE, mode)
        ps[mode] = ModelPolicy(str(a), "cuda", "f32", sample="argmax", graph=graph)
        assert ("forward" in vars(ps[mode].net.encoder.spatial)) == (mode == "fused")
    assert "forward" in vars(ps["fused"].net.heads.location)
    assert "URANIUM_SPATIAL_FUSE=fused" in ps["fused"].kernels
    gs = [game(i) for i in range(2)]
    for p in ps.values():
        for g in gs:
            p.start(g)
    for step in range(6):
        if step == 3:
            for p in ps.values():
                p.request_load(str(b))
        assert ps["torch"].act(batch(gs, step)) == ps["fused"].act(batch(gs, step))
        torch.testing.assert_close(ps["fused"].last["head_logp"], ps["torch"].last["head_logp"], rtol=1e-3, atol=1e-3)
    assert ps["fused"].swaps == 1 and not any(p.act_errors for p in ps.values())


@pytest.mark.gpu
@pytest.mark.parametrize("graph", [False, True])
def test_agent_bypass_fuse_installed_same_play_over_swap_032_r19_060_r1(tmp_path, monkeypatch, graph):
    from uranium.kernels import bypass

    gpu_or_skip()
    a, b = save_ckpt(tmp_path / "a", UraniumNet(UraniumNetConfig(), table_columns())), save_ckpt(tmp_path / "b", UraniumNet(UraniumNetConfig(), table_columns()))
    ps = {}
    for mode in bypass.BYPASS_FUSE_MODES:
        monkeypatch.setenv(bypass.BYPASS_FUSE, mode)
        ps[mode] = ModelPolicy(str(a), "cuda", "f32", sample="argmax", graph=graph)
        assert ("attend" in vars(ps[mode].net.heads.bypass)) == (mode == "fused")
    assert "URANIUM_BYPASS_FUSE=fused" in ps["fused"].kernels
    gs = [game(i) for i in range(2)]
    for p in ps.values():
        for g in gs:
            p.start(g)
    for step in range(6):
        if step == 3:
            for p in ps.values():
                p.request_load(str(b))
        assert ps["torch"].act(batch(gs, step)) == ps["fused"].act(batch(gs, step))
        torch.testing.assert_close(ps["fused"].last["head_logp"], ps["torch"].last["head_logp"], rtol=1e-3, atol=1e-3)
    assert ps["fused"].swaps == 1 and not any(p.act_errors for p in ps.values())
