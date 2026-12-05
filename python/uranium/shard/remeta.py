"""Rewrite judge fields in bundle folder meta (meta.jsonl and index.bin only, 048-R13)."""

import argparse
import sys
from pathlib import Path

from . import rewrite_meta
from .build import retime


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium.shard.remeta", description=__doc__)
    p.add_argument("--manifest", required=True, type=Path, help="build list TSV with the time limit column (040-R21)")
    p.add_argument("folders", nargs="+", type=Path)
    a = p.parse_args(argv)
    limits = {}
    for ln in a.manifest.read_text(encoding="utf-8").splitlines():
        row = ln.split("\t")
        if len(row) > 4 and row[4].strip():
            limits[row[2]] = int(row[4])
    for f in a.folders:
        n = rewrite_meta(f, lambda m: retime(m, limits.get(m["rep_sha256"])))
        print(f"{f}: {n} meta rewritten", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
