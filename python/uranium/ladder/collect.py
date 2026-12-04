import datetime
import hashlib
import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from uranium.ladder import schema
from uranium.ladder.api import Api, FetchError, Http, LadderError
from uranium.ladder.lock import LOCK_NAME, CollectorLock

SRC = "scr_ladder"
MAX_CONSECUTIVE_FAILURES = 20
RECORDS = "collect.jsonl"
RAW_INDEX = "raw_index.json"
PLAN_KEYS = {"gateways", "gamemode", "min_bucket", "page_size"}


@dataclass
class Plan:
    gateways: list[int]
    gamemode: int
    min_bucket: int | None = None
    page_size: int = 100

    @classmethod
    def load(cls, path: Path) -> "Plan":
        try:
            d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise LadderError(f"{path}: {e}") from None
        extra = set(d) - PLAN_KEYS
        if extra:
            raise LadderError(f"{path}: unknown keys {sorted(extra)}")

        def uint(v, what):
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= schema.U32_MAX:
                raise LadderError(f"{path}: {what} must be an unsigned integer")
            return v

        if "gateways" not in d or not isinstance(d["gateways"], list):
            raise LadderError(f"{path}: gateways must be a list")
        if "gamemode" not in d:
            raise LadderError(f"{path}: missing gamemode")
        mb = d.get("min_bucket")
        if mb is not None and (isinstance(mb, bool) or not isinstance(mb, int)):
            raise LadderError(f"{path}: min_bucket must be an integer")
        return cls([uint(g, "gateway") for g in d["gateways"]], uint(d["gamemode"], "gamemode"), mb, uint(d.get("page_size", 100), "page_size"))


@dataclass
class Paths:
    ladder: Path
    raw_root: Path

    @classmethod
    def from_shared(cls, shared: Path) -> "Paths":
        ladder = Path(shared) / "datasets" / "replays" / "ladder"
        return cls(ladder, ladder.parent / "raw")

    @property
    def records(self) -> Path:
        return self.ladder / RECORDS

    @property
    def raw_src(self) -> Path:
        return self.raw_root / SRC


@dataclass
class Opts:
    limit: int | None = None
    dry_run: bool = False
    retry_failed: str | None = None


@dataclass
class Summary:
    ok: int = 0
    skipped: int = 0
    failed: int = 0


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def now_rfc3339() -> str:
    return datetime.datetime.now().astimezone().isoformat()


def record_line(r: dict) -> str:
    return json.dumps(r, ensure_ascii=False, separators=(",", ":"))


def new_record(link: str, create_time: int | None) -> dict:
    return {"match": link, "status": "", "reason": None, "sha256": None, "md5": None, "file": None, "season_id": None, "map_name": None, "map_md5": None,
            "players": [], "winner": None, "create_time": create_time, "collected_at": now_rfc3339()}


def finish(r: dict) -> dict:
    return {k: v for k, v in r.items() if v is not None or k == "players"}


class Recorder:
    def __init__(self, path: Path, guard=lambda: None):
        self.guard = guard
        self.seen: set[str] = set()
        self.summary = Summary()
        path.parent.mkdir(parents=True, exist_ok=True)
        tail = b""
        if path.exists():
            data = path.read_bytes()
            tail = data[-1:]
            for line in data.decode("utf-8", errors="replace").splitlines():
                try:
                    v = json.loads(line)
                except ValueError:
                    continue
                if isinstance(v, dict) and isinstance(v.get("match"), str):
                    self.seen.add(v["match"])
        self.file = open(path, "ab")
        if tail not in (b"", b"\n"):
            self.file.write(b"\n")
            self.file.flush()

    def write(self, r: dict) -> None:
        self.guard()
        r = finish(r)
        if r["status"] == "ok":
            self.summary.ok += 1
        elif r["status"] == "skipped":
            self.summary.skipped += 1
        else:
            self.summary.failed += 1
        self.seen.add(r["match"])
        self.file.write((record_line(r) + "\n").encode("utf-8"))
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class Failures:
    def __init__(self):
        self.n = 0

    def fail(self, what: str) -> None:
        self.n += 1
        if self.n >= MAX_CONSECUTIVE_FAILURES:
            raise LadderError(f"{self.n} failures in a row (last: {what}); stopping (043-R9)")

    def reset(self) -> None:
        self.n = 0


def latest_records(text: str) -> tuple[list[dict], int]:
    last: dict[str, dict] = {}
    bad = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(r, dict) or not isinstance(r.get("match"), str) or not isinstance(r.get("status"), str):
            bad += 1
            continue
        last[r["match"]] = r
    return list(last.values()), bad


def latest_records_of(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise LadderError(f"{path}: {e}") from None
    records, bad = latest_records(text)
    if bad:
        print(f"warning: {bad} unparsable lines in {path} skipped", flush=True)
    return records


def retry_targets(path: Path, prefix: str) -> list[tuple[str, int]]:
    return [(r["match"], r.get("create_time") or 0) for r in latest_records_of(path)
            if r["status"] == "failed" and isinstance(r.get("reason"), str) and r["reason"].startswith(prefix)]


def describe(r: dict, info: schema.MatchInfo) -> None:
    first = info.players[0] if info.players else None
    r["map_name"] = first.game_attr("map_name") if first else None
    r["map_md5"] = first.game_attr("map_md5") if first else None
    r["season_id"] = next((p.score.season_id for p in info.players if p.score is not None and p.score.season_id is not None), None)
    r["winner"] = info.agreed_winner()
    r["players"] = [finish({
        "toon": p.name,
        "gateway_id": p.gateway_id,
        "race": p.race(),
        "rating": p.score.base if p.score else None,
        "bucket": p.score.bucket_new if p.score else None,
        "reports": {t: g.result for t, g in sorted(p.game_result.items()) if t},
    }) for p in info.players]


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def fetch_match(api: Api, http: Http, paths: Paths, raw_shas: set[str], link: str, create_time: int) -> tuple[dict, bool]:
    r = new_record(link, create_time)
    try:
        info = api.json(http, schema.match_info(link), schema.MatchInfo.parse)
    except FetchError as e:
        r["status"], r["reason"] = "failed", str(e)
        return r, False
    describe(r, info)
    if not info.replays:
        r["status"], r["reason"] = "skipped", "no replay url"
        return r, False
    last_err, fetched = "", False
    for rep in info.replays:
        try:
            data = http.get_ok(rep.url)
        except FetchError as e:
            last_err = f"download: {e}"
            continue
        fetched = True
        md5 = hashlib.md5(data).hexdigest()
        if md5 != rep.md5.lower():
            last_err = "download: md5 mismatch"
            continue
        sha = sha256_hex(data)
        r["md5"], r["sha256"] = md5, sha
        name = sha256_hex(link.encode("utf-8"))[:32] + ".rep"
        target = paths.raw_src / name
        own = target.is_file() and sha256_hex(target.read_bytes()) == sha
        if sha in raw_shas and not own:
            r["status"], r["reason"] = "skipped", "duplicate"
            return r, True
        if not own:
            paths.raw_src.mkdir(parents=True, exist_ok=True)
            write_atomic(target, data)
        raw_shas.add(sha)
        r["file"], r["status"] = name, "ok"
        return r, True
    r["status"], r["reason"] = "failed", last_err
    return r, fetched


def raw_index(raw_root: Path, cache: Path) -> set[str]:
    try:
        old = json.loads(cache.read_text(encoding="utf-8"))
        if not isinstance(old, dict):
            old = {}
    except (OSError, ValueError):
        old = {}
    files = sorted(p for p in raw_root.rglob("*") if p.suffix.lower() == ".rep" and p.is_file()) if raw_root.is_dir() else []
    total, hashed, new = len(files), 0, {}
    print(f"raw index: {total} replays under raw/", flush=True)
    for f in files:
        st = f.stat()
        mtime = st.st_mtime_ns // 10**9
        key = f.relative_to(raw_root).as_posix()
        e = old.pop(key, None)
        if not (isinstance(e, dict) and e.get("len") == st.st_size and e.get("mtime") == mtime and isinstance(e.get("sha256"), str)):
            hashed += 1
            if hashed % 5000 == 0:
                print(f"raw index: hashed {hashed} new files ({len(new)} of {total} scanned)", flush=True)
            e = {"len": st.st_size, "mtime": mtime, "sha256": sha256_hex(f.read_bytes())}
        new[key] = e
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(cache, json.dumps(dict(sorted(new.items())), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    print(f"raw index: {total} replays, {hashed} newly hashed", flush=True)
    return {e["sha256"] for e in new.values()}


def _line(tag: str, r: dict) -> str:
    detail = r.get("reason") or (r["sha256"][:12] if r.get("sha256") else "")
    return f"{tag} {r['status']} {detail}"


def _fetch_and_record(api, http, paths, raw_shas, rec, failures, link, create_time, tag) -> bool:
    rec.guard()
    r, downloaded = fetch_match(api, http, paths, raw_shas, link, create_time)
    print(_line(tag, r), flush=True)
    rec.write(r)
    if r["status"] == "failed":
        failures.fail("match")
    else:
        failures.reset()
    return downloaded


def run(http: Http, api_port: int | None, paths: Paths, plan: Plan, opt: Opts) -> Summary:
    if plan.min_bucket is None:
        raise LadderError("plan has no min_bucket: rank letter to bucket mapping not confirmed (043-R5)")
    with CollectorLock(paths.ladder / LOCK_NAME) as lock:
        rec = Recorder(paths.records, lock.check)
        try:
            return _run(http, api_port, paths, plan, opt, rec)
        finally:
            rec.close()


def _run(http: Http, api_port: int | None, paths: Paths, plan: Plan, opt: Opts, rec: Recorder) -> Summary:
    raw_shas = set() if opt.dry_run else raw_index(paths.raw_root, paths.ladder / RAW_INDEX)
    failures = Failures()
    downloads = 0
    if opt.retry_failed is not None:
        targets = retry_targets(paths.records, opt.retry_failed)
        print(f"retry: {len(targets)} matches whose latest record failed with this reason", flush=True)
        if opt.dry_run or not targets:
            return rec.summary
        api = Api.connect(http, api_port)
        for i, (link, create_time) in enumerate(targets):
            if opt.limit is not None and downloads >= opt.limit:
                break
            if _fetch_and_record(api, http, paths, raw_shas, rec, failures, link, create_time, f"[retry {i + 1}/{len(targets)}]"):
                downloads += 1
        return rec.summary
    api = Api.connect(http, api_port)
    try:
        lists = api.json(http, schema.LEADERBOARD_LIST, schema.LeaderboardList.parse)
    except FetchError as e:
        raise LadderError(f"leaderboard list: {e}") from None
    players: list[schema.LeaderboardEntry] = []
    for gw in plan.gateways:
        lb = lists.current(gw, plan.gamemode)
        if lb is None:
            raise LadderError(f"no leaderboard for gateway {gw}, gamemode {plan.gamemode}")
        before, offset = len(players), 0
        while True:
            try:
                page = api.json(http, schema.leaderboard_page(lb.id, offset, plan.page_size), schema.LeaderboardPage.parse)
                entries = page.entries()
            except FetchError as e:
                raise LadderError(f"leaderboard {lb.id}: {e}") from None
            except schema.SchemaError as e:
                raise LadderError(f"leaderboard {lb.id}: schema: {e}") from None
            tracked = [e for e in entries if e.bucket >= plan.min_bucket]
            players.extend(tracked)
            if not tracked or len(entries) < plan.page_size:
                break
            offset += plan.page_size
        print(f"gateway {gw}: leaderboard {lb.id} season {lb.season_id}: {len(players) - before} tracked players", flush=True)
    uniq, ordered = set(), []
    for p in players:
        if (p.toon, p.gateway_id) not in uniq:
            uniq.add((p.toon, p.gateway_id))
            ordered.append(p)
    n = len(ordered)
    for i, p in enumerate(ordered):
        tag = f"[{i + 1}/{n} gw{p.gateway_id}]"
        rec.guard()
        try:
            prof = api.json(http, schema.profile(p.toon, p.gateway_id), schema.Profile.parse)
        except FetchError as e:
            print(f"{tag} profile failed: {e}", flush=True)
            failures.fail("profile")
            continue
        links = [(r.link, r.create_time) for r in prof.replays if r.is_ladder_1v1() and r.create_time < schema.MAX_REAL_TIME and r.link not in rec.seen]
        print(f"{tag} {len(links)} new ladder 1v1 links", flush=True)
        if opt.dry_run:
            continue
        for link, create_time in links:
            if link in rec.seen:
                continue
            if opt.limit is not None and downloads >= opt.limit:
                return rec.summary
            if _fetch_and_record(api, http, paths, raw_shas, rec, failures, link, create_time, tag):
                downloads += 1
    return rec.summary


def matchup(r: dict) -> str:
    order = {"T": 0, "P": 1, "Z": 2}
    races = []
    for p in r.get("players") or []:
        race = p.get("race") if isinstance(p, dict) else None
        c = race[0] if isinstance(race, str) and race else "?"
        races.append(c.upper() if c.isascii() else c)
    races.sort(key=lambda c: order.get(c, 3))
    return "v".join(races)


def status_markdown(path: Path) -> str:
    by_status: dict[str, int] = {}
    by_matchup: dict[str, int] = {}
    by_map: dict[str, int] = {}
    for r in latest_records_of(path):
        reason = r.get("reason")
        key = f"{r['status']} ({reason.split(':', 1)[0]})" if isinstance(reason, str) else r["status"]
        by_status[key] = by_status.get(key, 0) + 1
        if r["status"] == "ok":
            m = matchup(r)
            by_matchup[m] = by_matchup.get(m, 0) + 1
            name = r.get("map_name") if isinstance(r.get("map_name"), str) else "?"
            by_map[name] = by_map.get(name, 0) + 1
    md = f"# {SRC} collection status\n\n| status | games |\n|---|---|\n"
    md += "".join(f"| {k} | {v} |\n" for k, v in sorted(by_status.items()))
    md += "\n| matchup | stored |\n|---|---|\n"
    md += "".join(f"| {k} | {v} |\n" for k, v in sorted(by_matchup.items()))
    md += "\n| map | stored |\n|---|---|\n"
    md += "".join(f"| {k} | {v} |\n" for k, v in sorted(by_map.items()))
    return md
