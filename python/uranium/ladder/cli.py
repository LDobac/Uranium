"""SC:R ladder replay collector over the logged-in client's local web API (spec 043)."""

import argparse
import datetime
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from uranium.ladder import collect, daily, redact, schema
from uranium.ladder.api import Api, FetchError, Http, LadderError, parse_json

DEFAULT_RPS = 0.5


@dataclass
class Settings:
    port: int | None
    rps: float
    shared_dir: Path | None

    @classmethod
    def from_env(cls, environ=os.environ) -> "Settings":
        rps_text = environ.get("URANIUM_LADDER_RPS", "").strip()
        try:
            rps = float(rps_text) if rps_text else DEFAULT_RPS
        except ValueError:
            raise LadderError("URANIUM_LADDER_RPS must be a positive number") from None
        if not (rps > 0 and math.isfinite(rps)):
            raise LadderError("URANIUM_LADDER_RPS must be a positive number")
        port_text = environ.get("URANIUM_SCR_API_PORT", "").strip()
        port = None
        if port_text:
            if not port_text.isdigit() or not 0 < int(port_text) < 65536:
                raise LadderError("URANIUM_SCR_API_PORT must be a TCP port number")
            port = int(port_text)
        shared = environ.get("URANIUM_SHARED_DIR", "")
        return cls(port, rps, Path(shared) if shared else None)

    def paths(self) -> collect.Paths:
        if self.shared_dir is None:
            raise LadderError("URANIUM_SHARED_DIR is not set")
        return collect.Paths.from_shared(self.shared_dir)


def link_in_saved_responses(folder: Path, url: str) -> bool:
    escaped = url.replace("/", "\\/")
    for f in folder.glob("*.json"):
        text = f.read_bytes().decode("utf-8", errors="replace")
        if url in text or escaped in text:
            return True
    return False


def print_shape(body: bytes) -> None:
    try:
        v = json.loads(body)
    except ValueError:
        print(f"<non-JSON body, {len(body)} bytes>", flush=True)
        return
    print(json.dumps(redact.shape(v), indent=2), flush=True)


def cmd_probe(s: Settings, a) -> int:
    out = Path(a.out) if a.out else s.paths().ladder / "probe"
    out.mkdir(parents=True, exist_ok=True)
    http = Http(s.rps)
    try:
        if a.download:
            return probe_download(http, out, a.download)
        api = Api.connect(http, s.port)
        steps = []
        if a.leaderboard is not None:
            steps.append(("leaderboard page", schema.leaderboard_page(a.leaderboard, 0, 100), f"leaderboard_{a.leaderboard}.json"))
        if a.toon is not None:
            steps.append(("profile", schema.profile(a.toon, a.gateway), "profile.json"))
            if a.gamemode is not None and a.season is not None:
                steps.append(("match history", schema.match_history(a.toon, str(a.gateway), a.gamemode, a.season), "history.json"))
        if a.match_id is not None:
            steps.append(("match info", schema.match_info(a.match_id), "match.json"))
        if not steps:
            steps = [("leaderboard list", schema.LEADERBOARD_LIST, "leaderboard.json"), ("gateways", schema.GATEWAYS, "gateway.json")]
        for what, path, name in steps:
            r = http.get(api.url(path))
            (out / name).write_bytes(r.body)
            print(f"\n== {what}: HTTP {r.status} ({len(r.body)} bytes) -> <probe>/{name}", flush=True)
            print(f"headers: {', '.join(r.header_names)}", flush=True)
            print_shape(r.body)
        print(f"\nraw responses: {out}", flush=True)
        return 0
    finally:
        http.report()


def probe_download(http: Http, out: Path, url: str) -> int:
    if not link_in_saved_responses(out, url):
        raise LadderError(f"this link does not appear in any saved probe response in {out} (043-R2)")
    r = http.get(url)
    print(f"== replay download from {redact.url_host(url)}: HTTP {r.status} ({len(r.body)} bytes)", flush=True)
    print(f"headers: {', '.join(r.header_names)}", flush=True)
    if r.status != 200:
        print_shape(r.body)
        raise LadderError(f"download failed with HTTP {r.status}")
    (out / "replay.rep").write_bytes(r.body)
    print(f"sha256 {collect.sha256_hex(r.body)}, first bytes {r.body[:16].hex()}", flush=True)
    print(f"saved: {out / 'replay.rep'}", flush=True)
    return 0


def cmd_shape(s: Settings, a) -> int:
    try:
        v = parse_json(Path(a.file).read_bytes())
    except FetchError as e:
        raise LadderError(str(e)) from None
    if a.pointer is not None:
        try:
            v = redact.pointer(v, a.pointer)
        except KeyError:
            raise LadderError(f"no value at {a.pointer}") from None
    print(json.dumps(redact.shape(v), indent=2), flush=True)
    return 0


def cmd_collect(s: Settings, a) -> int:
    plan = collect.Plan.load(Path(a.plan))
    paths = s.paths()
    http = Http(s.rps)
    try:
        r = collect.run(http, s.port, paths, plan, collect.Opts(a.limit, a.dry_run, a.retry_failed))
    finally:
        http.report()
    print(f"done: ok {r.ok}, skipped {r.skipped}, failed {r.failed}", flush=True)
    return 0


def cmd_status(s: Settings, a) -> int:
    md = collect.status_markdown(s.paths().records)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
        sys.stdout.flush()
    return 0


def since_day(text: str | None) -> str | None:
    if text is None:
        return None
    try:
        return datetime.date.fromisoformat(text).isoformat()
    except ValueError:
        raise LadderError("--since must be YYYY-MM-DD") from None


def cmd_daily(s: Settings, a) -> int:
    rows = daily.write(s.paths().ladder, since_day(a.since))
    for day in sorted(rows):
        d = rows[day]
        print(f"{day} ok {d['ok']} terran_views {d['terran_views']} skipped {d['skipped']} failed {d['failed']} other {d['other']}", flush=True)
    return 0


def build(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="ladder_cmd", required=True)
    q = sub.add_parser("probe", help="one leaderboard / profile / match / replay step: raw response saved, shape printed (043-AC1)")
    q.add_argument("--out", help="raw-response folder (default <URANIUM_SHARED_DIR>/datasets/replays/ladder/probe)")
    q.add_argument("--leaderboard", type=int)
    q.add_argument("--toon")
    q.add_argument("--gateway", type=int)
    q.add_argument("--gamemode")
    q.add_argument("--season")
    q.add_argument("--match-id")
    q.add_argument("--download", help="replay link from a saved probe response")
    q.set_defaults(ladder_fn=cmd_probe)
    q = sub.add_parser("shape", help="redacted shape of a saved response")
    q.add_argument("file")
    q.add_argument("--pointer", help="RFC 6901 pointer, e.g. /replays/0")
    q.set_defaults(ladder_fn=cmd_shape)
    q = sub.add_parser("collect", help="collection run into raw/scr_ladder and ladder/collect.jsonl")
    q.add_argument("--plan", required=True)
    q.add_argument("--limit", type=int, help="most downloads in this run")
    q.add_argument("--dry-run", action="store_true", help="list new ladder links per tracked player only")
    q.add_argument("--retry-failed", nargs="?", const="schema:", default=None, help="refetch matches whose latest record failed with this reason prefix (default schema:)")
    q.set_defaults(ladder_fn=cmd_collect)
    q = sub.add_parser("status", help="collect.jsonl counts per status, matchup and map (no player names)")
    q.add_argument("--out", help="markdown file instead of stdout")
    q.set_defaults(ladder_fn=cmd_status)
    q = sub.add_parser("daily", help="collect.jsonl per collection day (local date) -> ladder/daily_counts.csv")
    q.add_argument("--since", help="first day YYYY-MM-DD (default all days)")
    q.set_defaults(ladder_fn=cmd_daily)


def run(a) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass
    if a.ladder_cmd == "probe" and a.toon is not None and a.gateway is None:
        print("Error: --toon needs --gateway", file=sys.stderr, flush=True)
        return 2
    try:
        return a.ladder_fn(Settings.from_env(), a)
    except (LadderError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr, flush=True)
        return 1


def add_parser(sub) -> None:
    p = sub.add_parser("ladder", help="SC:R ladder replay collector (043)", description=__doc__)
    build(p)
    p.set_defaults(fn=run)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium ladder", description=__doc__)
    build(p)
    return run(p.parse_args(argv))
