"""Agent server: bridges connect, frames are batched, the policy answers (062-R2 ⑪, 062-R3, 032-R14·R16)."""

import json
import sys

from uranium.agent import server as sv

POLICIES = ("t0", "random", "model")


def make_model(a):
    from uranium import device
    from uranium.agent.model import ModelPolicy

    backend, dev, precision = device.resolve(None if a.backend == "auto" else a.backend)
    device.configure(backend)
    device.infer_defaults(backend)
    return ModelPolicy(a.checkpoint, dev, precision, capacity=a.capacity, batch=a.batch, feat_threads=a.feat_threads, sample=a.sample,
                       seed=a.seed)


def make_policy(a):
    from uranium.agent.policies import PolicySpec, RandomPolicy, Router, T0Policy

    if a.policy == "model" and not a.checkpoint:
        raise SystemExit("--policy model needs --checkpoint")
    policies = {"t0": T0Policy(a.build), "random": RandomPolicy(seed=a.seed, advance_frames=a.advance_frames)}
    if a.checkpoint:
        policies["model"] = make_model(a)
    default = PolicySpec(kind=a.policy, build=a.build, seed=a.seed, sampling=a.sample if a.policy == "model" else "")
    return Router(policies, default, require_route=a.require_route)


def build(p) -> None:
    p.add_argument("--listen", action="append", required=True, help="shared memory name or host:port; repeat for both")
    p.add_argument("--ring-bytes", type=int, default=0, help="shared memory ring size, 0 = library default")
    p.add_argument("--policy", choices=POLICIES, default="t0", help="default policy for unrouted sessions (020-R11)")
    p.add_argument("--build", default="standard", help="T0 build for unrouted sessions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--advance-frames", type=int, default=8, help="frames per decision for the random policy")
    p.add_argument("--checkpoint", default=None,
                   help="model checkpoint folder: relative to URANIUM_SHARED_DIR (pulled through its manifest, 061-R11) or an absolute path (K246)")
    p.add_argument("--backend", choices=("auto", "cuda", "rocm", "cpu"), default="auto", help="model inference device (060-R1)")
    p.add_argument("--sample", choices=("stochastic", "argmax"), default="stochastic",
                   help="model sampling for sessions whose route gives none (032-R15; stochastic = temperature 1)")
    p.add_argument("--capacity", type=int, default=16, help="model state slots allocated at start; grows when full (032-R14)")
    p.add_argument("--feat-threads", type=int, default=1, help="feature extraction threads per batch (062-R7)")
    p.add_argument("--games", type=int, default=None, help="exit after this many finished sessions")
    p.add_argument("--batch", type=int, default=256, help="max frames per batch")
    p.add_argument("--warmup", action="store_true", help="run every (batch power of two, entity width) model shape once before serving (020-R15 ②)")
    p.add_argument("--warmup-batch", type=int, default=0, help="largest warm-up batch (0 = --batch)")
    p.add_argument("--min-frames", type=int, default=1, help="wait for this many frames before answering")
    p.add_argument("--wait-ms", type=int, default=0, help="max extra wait for --min-frames")
    p.add_argument("--results", default=None, help="append one JSON line per finished session (results.jsonl)")
    p.add_argument("--control", default=None, help="host:port for route registration and weight swaps, one JSON line per request (020-R11, 032-R16); 0.0.0.0:<port> for a remote scheduler, 127.0.0.1:<port> for local only")
    p.add_argument("--require-route", action="store_true", help="reject sessions without a registered route (remote inference servers, 020-R11)")
    p.add_argument("--digest", action="store_true", help="sha256 of GameInfo and every RawFrame per session")


def run(a) -> int:
    with sv.Server() as s:
        for addr in a.listen:
            print(json.dumps({"listen": s.listen(addr, a.ring_bytes)}), flush=True)
        policy = make_policy(a)
        model = policy.policies.get("model")
        if model is not None:
            print(json.dumps({"model": model.checkpoint, "version": model.version, "device": str(model.device), "precision": model.precision,
                              "kernels": model.kernels, "graph": model.graphed is not None}), flush=True)
            if a.warmup:
                print(json.dumps({"warmup": model.warmup(a.warmup_batch)}), flush=True)
        control = None
        if a.control:
            from uranium.agent.control import Control

            control = Control(policy, a.control)
            print(json.dumps({"control": control.addr}), flush=True)
        serve = sv.Serve(s, policy, batch=a.batch, min_frames=a.min_frames, wait_ms=a.wait_ms, digest=a.digest,
                         results=a.results)
        done = 0
        while a.games is None or done < a.games:
            for r in serve.step(500):
                done += r.started
                print(json.dumps(r.record()), flush=True)
        serve.close()
        if control is not None:
            control.close()
        stats = {"stats": s.stats()}
        if model is not None:
            stats["model"] = model.stats()
        print(json.dumps(stats), file=sys.stderr, flush=True)
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("agent", help="agent server (062)", description=__doc__)
    build(p)
    p.set_defaults(fn=run)
