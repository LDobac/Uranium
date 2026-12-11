"""Merge DP8, branch and human perspectives into a local build list (040, 043, 048)."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple
from fractions import Fraction
from pathlib import Path, PurePosixPath

from uranium import env, replay
from uranium.replay import header

from . import ShardError, automation, build
from .hashlist import is_sha_hex
from .teacher import write_atomic

COLLECT = Path("datasets/replays/ladder/collect.jsonl")
DEFAULT_HOSTS = (("linux-1", 10, 1), ("linux-2", 10, 1), ("linux-3", 4, 1), ("windows", 4, 1))
WINNER_COUNTS = ("matched", "no_record", "no_winner", "unmatched", "conflict", "parse_error")


def collect_winners(path, dry_run):
    winners = defaultdict(set)
    ignored_tail = 0
    if not path.is_file():
        return winners, ignored_tail
    with path.open("rb") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                if dry_run and not line.endswith(b"\n"):
                    ignored_tail += 1
                    break
                raise ShardError(f"Invalid collection record at line {n} (043-R8)") from None
            if not isinstance(record, dict):
                raise ShardError(f"Invalid collection record at line {n} (043-R8)")
            if record.get("status") != "ok" and (record.get("status"), record.get("reason")) != ("skipped", "duplicate"):
                continue
            digest = record.get("sha256")
            if not isinstance(digest, str) or not is_sha_hex(digest.lower()):
                raise ShardError(f"Invalid collection SHA at line {n} (043-R8)")
            names = winners[digest.lower()]
            winner = record.get("winner")
            if isinstance(winner, str) and winner:
                names.add(winner)
    return winners, ignored_tail


def match_winner(names, active):
    if names is None:
        return None, "no_record"
    if not names:
        return None, "no_winner"
    if len(names) > 1:
        return None, "conflict"
    matches = [p.id for p in active if header.decode_title(p.name) in names]
    if len(matches) != 1:
        return None, "unmatched"
    return matches[0], "matched"


def human_replay(root, rel, winners, conflicts, accounts, scanned):
    src = PurePosixPath(rel).parts[0]
    ladder = automation.is_ladder(src)
    if accounts is None and not ladder:
        return src, [], "automation_lists_missing", None
    data = (root / automation.RAW / rel).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    joined = ladder or digest in winners
    try:
        rep = replay.parse(data)
    except automation.PARSE_ERRORS:
        return src, [], "parse_error", "parse_error" if joined else None
    active = [p for p, _ in rep.active_players()]
    winner, outcome = match_winner(winners.get(digest), active) if joined else (None, None)
    if digest in conflicts:
        winner, outcome = None, "conflict"
    terran = [p.id for p in active if p.race == header.RACE_TERRAN]
    if len(active) != 2 or len({p.id for p in active}) != 2:
        reason = "not_1v1"
    elif not terran:
        reason = "no_terran"
    elif max(rep.header.map_width, rep.header.map_height) > 128:
        reason = "map_too_large"
    elif build.map_excluded(hashlib.sha256(rep.map).hexdigest(), rep.header.map_name):
        reason = "excluded_map"
    elif accounts is None:
        reason = "automation_lists_missing"
    elif digest not in scanned:
        reason = "not_scanned"
    elif any(automation.account_key(p.name) in accounts for p in active):
        reason = "automation_account"
    else:
        path = (automation.RAW / rel).as_posix()
        rows = [build.Row(src, path, digest, pid, recorded_winner_id=winner) for pid in terran]
        return src, rows, None, outcome
    return src, [], reason, outcome


def listed_winner(root, row, names):
    if not names:
        return None, "no_winner"
    data = build._read_checked(root, row.rel, row.sha256)
    try:
        rep = replay.parse(data)
    except automation.PARSE_ERRORS:
        return None, "parse_error"
    return match_winner(names, [p for p, _ in rep.active_players()])


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            columns = line.rstrip("\r\n").split("\t")
            if not 4 <= len(columns) <= 12:
                raise ShardError(f"{path.name}:{n}: expected 4–12 build columns")
            row = build.Row.parse(line)
            rel = PurePosixPath(row.rel)
            if (not row.src or not is_sha_hex(row.sha256.lower()) or not rel.parts or rel.is_absolute()
                    or ".." in rel.parts or "\\" in row.rel or ":" in row.rel):
                raise ShardError(f"{path.name}:{n}: invalid source, relative path or SHA")
            if build.is_source(row.src, build.HUMAN_SOURCES):
                raise ShardError(f"{path.name}:{n}: human rows must come from the automation-checked scan (040-R28)")
            row.sha256 = row.sha256.lower()
            row.rel = rel.as_posix()
            yield row


def part_table(row_count, parts, hosts):
    if len({name for name, _, _ in hosts}) != len(hosts):
        raise ValueError("Host labels must be unique")
    capacity = [Fraction(slots) / step_ms for _, slots, step_ms in hosts]
    quotas = [parts * power / sum(capacity) for power in capacity]
    counts = [int(q) for q in quotas]
    priority = sorted(range(len(hosts)), key=lambda i: (counts[i] - quotas[i], i))
    for i in priority[:parts - sum(counts)]:
        counts[i] += 1
    base, remainder = divmod(row_count, parts)
    lines = ["part\thost\tslots\trows\n"]
    i = 0
    for (host, slots, _), count in zip(hosts, counts):
        for _ in range(count):
            lines.append(f"{i}/{parts}\t{host}\t{slots}\t{base + (i < remainder)}\n")
            i += 1
    return "".join(lines)


def make_list(root, sources, out, parts, hosts, jobs, dry_run=False):
    if build.on_shared(out) or out.resolve().is_relative_to(root.resolve()):
        raise ShardError("Build list output must be local")
    paths = [root / p for p in (automation.ACCOUNT_LIST, automation.SCANNED_LIST, automation.LISTS_STAMP)]
    diagnostic = dry_run and not any(p.exists(follow_symlinks=False) for p in paths)
    accounts, scanned, stamp = (None, None, None) if diagnostic else automation.load_lists(*paths)
    collect_path = root / COLLECT
    winners, ignored_tail = collect_winners(collect_path, dry_run)
    rows = {}
    file_shas = {}
    source_counts = defaultdict(Counter)
    excluded = defaultdict(Counter)
    winner_counts = Counter(dict.fromkeys(WINNER_COUNTS, 0))
    other_winner_counts = Counter()
    emitted_winners = Counter()

    def add(row, outcome):
        if file_shas.setdefault(row.rel, row.sha256) != row.sha256:
            raise ShardError(f"{row.rel}: conflicting raw SHA values")
        key = (row.src, row.rel, row.player_id)
        previous = rows.setdefault(key, row)
        if previous is row:
            source_counts[row.src]["rows"] += 1
            if outcome is not None:
                emitted_winners[outcome] += 1
        elif previous == row:
            excluded[row.src]["repeated_input_row"] += 1
        else:
            raise ShardError(f"{row.rel}: conflicting metadata for one perspective")

    listed = [row for path in sources for row in read_rows(path)]
    checked = {}
    conflicts = set()
    for row in listed:
        if row.sha256 in winners:
            key = (row.rel, row.sha256)
            if key not in checked:
                checked[key] = listed_winner(root, row, winners[row.sha256])
            winner, _ = checked[key]
            if winner is not None and row.recorded_winner_id is not None and row.recorded_winner_id != winner:
                conflicts.add(row.sha256)
    for (_, digest), (_, outcome) in checked.items():
        other_winner_counts["conflict" if digest in conflicts else outcome] += 1
    for row in listed:
        source_counts[row.src]["input_rows"] += 1
        winner, outcome = checked.get((row.rel, row.sha256), (None, None))
        if row.sha256 in conflicts:
            winner, outcome = None, "conflict"
        if outcome not in (None, "no_winner"):
            row.recorded_winner_id = winner
        add(row, outcome)

    raw = root / automation.RAW
    files = automation.replay_files(raw, automation.human_sources(raw))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for src, perspectives, reason, outcome in pool.map(
            lambda rel: human_replay(root, rel, winners, conflicts, accounts, scanned),
            (rel for rel, _, _ in files), buffersize=jobs * 2,
        ):
            source_counts[src]["raw_files"] += 1
            source_counts[src].setdefault("rows", 0)
            if outcome is not None:
                counts = winner_counts if automation.is_ladder(src) else other_winner_counts
                counts[outcome] += 1
            if reason is not None:
                excluded[src][reason] += 1
            for row in perspectives:
                add(row, outcome)
    if not dry_run and any(c["not_scanned"] for c in excluded.values()):
        raise ShardError("Unscanned human replays: refresh the automation lists (040-R28)")

    report = {
        "diagnostic_only": diagnostic,
        "rows": len(rows),
        "sources": source_counts,
        "excluded": excluded,
        "automation_lists": stamp,
        "ladder": {
            "collection_log_present": collect_path.is_file(),
            "ignored_partial_log_lines": ignored_tail,
            "raw_files": winner_counts,
            "other_source_files": other_winner_counts,
            "emitted_rows": {} if diagnostic else emitted_winners,
        },
    }
    if diagnostic:
        return report

    manifest = "".join(
        "\t".join("" if value is None else str(value) for value in astuple(rows[key])[:None if rows[key].record_delay is not None else -1]) + "\n"
        for key in sorted(rows)
    )
    assignments = part_table(len(rows), parts, hosts)
    report["manifest_sha256"] = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    report["parts_sha256"] = hashlib.sha256(assignments.encode("utf-8")).hexdigest()
    write_atomic(out / "all.tsv", manifest)
    write_atomic(out / "parts.tsv", assignments)
    write_atomic(out / "summary.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv=None):
    env.load()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("URANIUM_SHARED_DIR"), help="Replay tree (read only)")
    for name in ("model", "teacher", "branch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Local directory for all.tsv, parts.tsv and summary.json")
    parser.add_argument("--parts", type=int, required=True)
    parser.add_argument("--host", action="append", nargs=3, metavar=("LABEL", "SLOTS", "MS_PER_STEP"),
                        help="Capacity = slots / ms per step. Repeat for each host. Defaults: 10/10/4/4 slots, equal per-slot speed.")
    parser.add_argument("--jobs", type=int, default=4, help="Concurrent human replay reads")
    parser.add_argument("--dry-run", action="store_true",
                        help="Allow an active collection log. With all automation files absent, print diagnostics only.")
    args = parser.parse_args(argv)
    if args.root is None or not args.root.is_dir():
        parser.error("Existing --root or URANIUM_SHARED_DIR required")
    if args.jobs < 1 or args.parts < 1:
        parser.error("--jobs and --parts must be positive")
    try:
        hosts = [(name, int(slots), Fraction(step)) for name, slots, step in (args.host or DEFAULT_HOSTS)]
        if any(not name or any(c.isspace() for c in name) or slots < 1 or step <= 0 for name, slots, step in hosts):
            raise ValueError("Each host needs a label without whitespace, positive slots and positive ms per step")
        report = make_list(args.root, (args.model, args.teacher, args.branch), args.out, args.parts, hosts, args.jobs, args.dry_run)
    except (OSError, ValueError, ZeroDivisionError, ShardError) as e:
        parser.error(str(e))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
