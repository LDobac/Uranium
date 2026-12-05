"""Rewrite judge fields in bundle folder meta (meta.jsonl and index.bin only, 048-R13)."""

import argparse
import sys
from pathlib import Path

from . import rewrite_meta
from .build import Row, retime


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium.shard.remeta", description=__doc__)
    p.add_argument("--manifest", required=True, type=Path, help="build list TSV with the time limit column (040-R21)")
    p.add_argument("folders", nargs="+", type=Path)
    a = p.parse_args(argv)
    limits = {}
    for ln in a.manifest.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = Row.parse(ln)
            limits[row.sha256] = row.time_limit
    for f in a.folders:
        n = rewrite_meta(f, lambda m: retime(m, limits[m["rep_sha256"]]) if m["rep_sha256"] in limits else m)
        print(f"{f}: {n} meta rewritten", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
