import base64
from functools import cache

from uranium import cpp
from uranium import shard as sh
from uranium.shard.build import cmd_blob


@cache
def _z(n):
    return base64.b64encode(cpp.zstd_compress(bytes(n), 3)).decode()


def make_meta(sha, perspective, enemy, steps, **extra):
    w = h = 64
    gi = {"map_name": "synthetic", "width": w, "height": h, "walkable_zstd_b64": _z(w * h * 16),
          "buildable_zstd_b64": _z(w * h), "ground_height_zstd_b64": _z(w * h),
          "start_locations": [[1, 1], [2, 2]],
          "players": [{"id": slot, "race": 1, "is_self": own, "is_enemy": not own, "name": "", "start": [1, 1]}
                      for slot, own in ((perspective, True), (enemy, False))]}
    return {"rep_sha256": sha.hex(), "perspective": perspective, "enemy": enemy, "steps": steps, "observations": 3 * steps,
            "src": "test", "map_hash": "11" * 32, "map_family": "other", "game_info": gi, "matchup": "TvT", "race": "T",
            "apm": 0, "result": 0, "result_source": "none", "stage": "S1", "end_reason": "unknown", "time_limit": None,
            "bc_apm_low": True, "bc_short": True, "bc_excluded": None, "automation_frames": 0, "enemy_automation_frames": 0,
            "automation_review": False, "trunk": None, "branch_frame": None, "versions": {}, **extra}


@cache
def _empty_columns():
    return cmd_blob([]), cpp.shard_pack({f"e.{k}": b"" for k in ("frame", "view", "kind", "command", "unit_type", "unit", "x", "y")}, 9)


def perspective(sha, slot=0, enemy=1, steps=0, bundles=(), **meta):
    cmd, events = _empty_columns()
    return sh.PerspectiveData(sha, slot, enemy, steps, bundles, cmd, events, make_meta(sha, slot, enemy, steps, **meta))
