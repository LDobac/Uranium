import datetime
import json
import os
import uuid
from pathlib import Path

DAILY_CSV = "daily_counts.csv"
HEADER = "date_kst,downloads_ok,terran_views,games_with_terran,tvt_games,skipped,failed,other,updated_at\n"


def _row() -> dict:
    return {"ok": 0, "skipped": 0, "failed": 0, "other": 0, "terran_views": 0, "tvt": 0, "games_with_terran": 0}


def counts(lines, since: str | None = None) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    seen = set()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict):
            continue
        ts = r.get("collected_at")
        if not isinstance(ts, str) or not ts:
            continue
        try:
            day = datetime.datetime.fromisoformat(ts[:19]).strftime("%Y-%m-%d")
        except ValueError:
            continue
        if since is not None and day < since:
            continue
        d = rows.setdefault(day, _row())
        st = r.get("status", "other")
        if st != "ok":
            d[st if st in ("skipped", "failed") else "other"] += 1
            continue
        key = r.get("sha256") or r.get("match")
        if key in seen:
            d["other"] += 1
            continue
        seen.add(key)
        d["ok"] += 1
        players = r.get("players") if isinstance(r.get("players"), list) else []
        t = sum(1 for p in players if isinstance(p, dict) and str(p.get("race", "")).lower() == "terran")
        d["terran_views"] += t
        d["games_with_terran"] += 1 if t else 0
        d["tvt"] += 1 if t == 2 else 0
    return rows


def csv_text(rows: dict[str, dict], now: str) -> str:
    out = [HEADER]
    for day in sorted(rows):
        d = rows[day]
        out.append(f"{day},{d['ok']},{d['terran_views']},{d['games_with_terran']},{d['tvt']},{d['skipped']},{d['failed']},{d['other']},{now}\n")
    return "".join(out)


def write(ladder_dir: Path, since: str | None = None) -> dict[str, dict]:
    with open(ladder_dir / "collect.jsonl", encoding="utf-8", errors="replace") as f:
        rows = counts(f, since)
    out = ladder_dir / DAILY_CSV
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        tmp.write_bytes(csv_text(rows, now).encode("utf-8"))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return rows
