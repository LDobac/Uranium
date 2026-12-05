import json
from pathlib import Path

from uranium.measure import eval_common as ec

ROOT = Path(__file__).resolve().parents[2]

_LINEAGE: dict = {}


def _lineage() -> dict:
    if not _LINEAGE:
        from uranium.measure import protocol

        _LINEAGE.update(LIN=protocol.load_lineage())
    return _LINEAGE


def __getattr__(name: str):
    if name == "LIN":
        return _lineage()[name]
    raise AttributeError(name)


def dump(path: Path, cmds: list, frames: int = 20000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rep": "x", "frames": frames, "players": [{"id": 0, "race": 1}, {"id": 1, "race": 0}], "cmds": cmds}), encoding="utf-8")


def build(frame: int, x: int, y: int, ty: int) -> list:
    h = "1e" + "".join(f"{v & 0xFF:02x}{v >> 8:02x}" for v in (x, y, ty))
    return [frame, 0, 12, h]


def le16(*vals: int) -> str:
    return "".join(f"{v & 0xFF:02x}{v >> 8:02x}" for v in vals)


def rclick(frame: int, x: int, y: int, target: int) -> list:
    return [frame, 0, 20, le16(x, y, target, 228) + "00"]


def order(frame: int, x: int, y: int, target: int, order_id: int) -> list:
    return [frame, 0, 21, le16(x, y, target, 228) + f"{order_id:02x}" + "00"]


def make_job(tmp_path: Path, pid: str, rows: list[dict], ledger: list[dict] | None = None, plan_text: str | None = None) -> Path:
    job = tmp_path / pid
    (job / "plans").mkdir(parents=True)
    (job / "results").mkdir()
    (job / "games").mkdir()
    from uranium.measure import protocol

    (job / "plans" / "01.toml").write_text(plan_text or protocol.render(_lineage()["LIN"], pid, "checkpoints/m2-r1/ckpt-5", pid), encoding="utf-8")
    (job / "job.toml").write_text('stages = ["plans/01.toml"]\nhosts = "hosts.toml"\n', encoding="utf-8")
    (job / "results" / "h.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (job / "games" / "h.jsonl").write_text("".join(json.dumps(g) + "\n" for g in ledger or []), encoding="utf-8")
    return job


def row(n: int, won, **model) -> dict:
    return {"game_id": 100000 + n, "slot": 0, "won": won, "reason": "Elimination", "end_frame": 1440 * n,
            "model": {"checkpoint": "ckpt-5@0", "zero_last_failed": False, "sample": "stochastic", **model}}


def cmds(n: int, frame: int = 100, player: int = 0) -> list:
    return [[frame, player, 9, "0101"] for _ in range(n)]


def ops_value(mined: int, end_s: float = 600.0, sblock_first_s=None, cc_lift_s: float = 0.0, rush: dict | None = None) -> dict:
    from uranium.measure import tables

    keys = dict.fromkeys(tables.OPS_KEYS, 0.0)
    keys.update(end_s=end_s, mined=mined, sblock_first_s=sblock_first_s, cc_lift_s=cc_lift_s, inc_10m=None if end_s < 600 else 900.0)
    return {"ops": keys, "rush_combat": rush}


def rush_value(pull_s=None, scv_lost: int = 0, kills: int = 0, bunker_load_s=None, focus_hhi=None) -> dict:
    return {"in_s": 200.0, "enemy_max": 6, "pull_s": pull_s, "pull_max": 3, "scv_move_max": 0, "scv_lost": scv_lost, "kills": kills,
            "bunker_marines_max": 0, "bunker_load_s": bunker_load_s, "bunker_empty_s": 0.0, "focus_hhi": focus_hhi, "focus_obs": 1}


def write_ops(cache: Path, n: int, value: dict, slot: int = 0, version: int = ec.OPS_CACHE_VERSION) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    line = {"rep": f"g{n}.rep", "perspective": slot, "frames": 20000, **value, "cache_version": version}
    (cache / f"g{n}.ops.json").write_text(json.dumps(line) + "\n", encoding="utf-8")


def opponent(p1: dict) -> tuple[str, str, str]:
    return (p1["kind"], p1.get("build", "standard") if p1["kind"] == "t0" else p1["name"], p1["race"])
