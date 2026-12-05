"""Agent server: bridges connect, frames are batched, the policy answers (062-R2 ⑪, 062-R3)."""

import json
import sys

from uranium import proto
from uranium.agent import server as sv

POLICIES = ("random",)


def make_policy(a):
    from uranium.agent.policies import RandomPolicy

    return RandomPolicy(seed=a.seed, advance_frames=a.advance_frames)


def end_frame(r: sv.Result) -> int | None:
    return int(proto.decode(r.end)[1]["frame"]) if r.end else None


def winner(r: sv.Result) -> int | None:
    return int(proto.decode(r.end)[1]["winner"]) if r.end else None


def build(p) -> None:
    p.add_argument("--listen", action="append", required=True, help="shared memory name or host:port; repeat for both")
    p.add_argument("--ring-bytes", type=int, default=0, help="shared memory ring size, 0 = library default")
    p.add_argument("--policy", choices=POLICIES, default="random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--advance-frames", type=int, default=8, help="frames per decision for the random policy")
    p.add_argument("--games", type=int, default=None, help="exit after this many finished sessions")
    p.add_argument("--batch", type=int, default=256, help="max frames per batch")
    p.add_argument("--min-frames", type=int, default=1, help="wait for this many frames before answering")
    p.add_argument("--wait-ms", type=int, default=0, help="max extra wait for --min-frames")
    p.add_argument("--digest", action="store_true", help="sha256 of GameInfo and every RawFrame per session")


def run(a) -> int:
    with sv.Server() as s:
        for addr in a.listen:
            print(json.dumps({"listen": s.listen(addr, a.ring_bytes)}), flush=True)
        serve = sv.Serve(s, make_policy(a), batch=a.batch, min_frames=a.min_frames, wait_ms=a.wait_ms, digest=a.digest)
        done = 0
        while a.games is None or done < a.games:
            for r in serve.step(500):
                done += 1
                print(json.dumps({"game_id": r.game_id, "slot": r.slot, "ended": r.ended, "error": r.error, "frames": r.frames,
                                  "end_frame": end_frame(r), "winner": winner(r), "digest": r.digest}),
                      flush=True)
        print(json.dumps({"stats": s.stats()}), file=sys.stderr, flush=True)
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("agent", help="agent server (062)", description=__doc__)
    build(p)
    p.set_defaults(fn=run)
