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
from uranium.agent.model import ACT_MS_WINDOW, CheckpointError, ModelPolicy, WrongModel, autocast, read_weights
from uranium.agent.policies import PolicySpec, Router
from uranium.model.core import State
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
    rec = p.end(gs[0], sv.Result(7, 1, True))
    sha = read_weights(str(ck)).sha256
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

    def flaky(obs, state, temp):
        calls.append(obs.rows)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(obs, state, temp)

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


def test_warmup_leaves_first_game_unchanged_020_r15(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(5))

    def play(warm: bool):
        p = policy(ck, sample="stochastic", seed=11, batch=4)
        info = p.warmup() if warm else None
        return info, run_steps(p, 4)

    info, warmed = play(True)
    _, cold = play(False)
    assert info["batches"] == [1, 2, 4] and info["widths"] == list(range(64, feat.N_MAX + 1, 64)) and info["temps"] == [1.0]
    assert info["shapes"] == 3 * len(info["widths"]) and info["graphs"] is None and info["seconds"] >= 0
    for (ma, la, pa), (mb, lb, pb) in zip(warmed, cold, strict=True):
        assert ma == mb and torch.equal(la, lb) and np.array_equal(pa, pb)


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
