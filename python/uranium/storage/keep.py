"""Keep a checkpoint for good (061-R6): `python -m uranium keep-gate --run <run> --step <step> --name <gate>`.

Copies checkpoints/<run>/ckpt-<step> to checkpoints/<run>/gate/<gate> on the shared drive. Needs no run lock, continues an interrupted copy.
The copy gets its final name only after every file matches the manifest. An existing copy is verified and must hold the same checkpoint.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from uranium.storage import share_io, stop
from uranium.storage.config import StorageConfig, check_name, elog, probe_share
from uranium.storage.manifest import MANIFEST_FILE, Manifest, ManifestMismatch, manifest_paths, pull_tree, verify_dir
from uranium.storage.status import ckpt_name

GATE_DIR = "gate"
KEPT_DIRS = ("half", GATE_DIR, "promoted")
TMP_MARK = ".tmp-"
STATE = "train_state.json"
KEPT = re.compile(rf"checkpoints/[^/]+/(?:{'|'.join(KEPT_DIRS)})/([^/]+)")


def is_kept(checkpoint: str, shared: Path | None = None) -> bool:
    p = Path(checkpoint)
    if shared is not None and p.is_absolute() and p.is_relative_to(shared):
        p = p.relative_to(shared)
    m = KEPT.fullmatch(p.as_posix().replace("\\", "/"))
    return m is not None and m.group(1) != ".." and TMP_MARK not in m.group(1)


def run_name(parts: tuple[str, ...]) -> str:
    k = len(parts) - 2
    if k > 0 and parts[k] in KEPT_DIRS:
        k -= 1
    return parts[max(k, 0)]


def _saved_step(d: Path) -> int | None:
    try:
        v = json.loads((d / STATE).read_bytes())
    except (OSError, ValueError):
        return None
    return v.get("step") if isinstance(v, dict) else None


def _has_manifest(d: Path) -> bool:
    try:
        (d / MANIFEST_FILE).stat()
    except FileNotFoundError:
        return False
    return True


def _on_share(src: Path) -> bool:
    if _has_manifest(src):
        return True
    src.parent.stat()
    return False


def _check_existing(src: Path, dst: Path, step: int) -> None:
    kept = verify_dir(dst)
    if _on_share(src):
        if Manifest.read(src).files != kept.files:
            raise FileExistsError(f"{dst} already exists with another checkpoint than {src.name}")
        return
    got = _saved_step(dst)
    if got != step:
        raise FileExistsError(f"{dst} already exists with step {got}, not {step}; {src.name} is gone from the shared drive")
    elog(f"[keep] {src.name} is gone from the shared drive; {dst} is intact and holds step {step}")


def _finish(tmp: Path, dst: Path) -> None:
    m = Manifest.read(tmp)
    extra = sorted(set(manifest_paths(tmp)) - set(m.files))
    if extra:
        raise ManifestMismatch(f"{tmp} has files outside its manifest ({', '.join(extra[:5])}): delete that folder and run again")
    m.verify_on_server(tmp)
    share_io.replace(tmp, dst)


def keep_gate(run_dir: Path, step: int, name: str, host: str) -> Path:
    check_name(name)
    check_name(host)
    if TMP_MARK in name:
        raise ValueError(f"name {name!r} has {TMP_MARK!r}, the mark of an unfinished copy")
    src = run_dir / ckpt_name(step)
    dst = run_dir / GATE_DIR / name
    if dst.exists():
        _check_existing(src, dst, step)
        return dst
    tmp = dst.with_name(f"{name}{TMP_MARK}{src.name}-{host}")
    try:
        if _on_share(src):
            pull_tree(src, tmp)
        elif _has_manifest(tmp):
            elog(f"[keep] {src.name} is gone from the shared drive; finishing the complete copy {tmp}")
        else:
            raise FileNotFoundError(f"{src} has no {MANIFEST_FILE}")
        _finish(tmp, dst)
    except OSError as e:
        if dst.exists():
            _check_existing(src, dst, step)
            shutil.rmtree(tmp, ignore_errors=True)
            return dst
        if not _on_share(src) and not _has_manifest(tmp):
            left = f"; unfinished copy: {tmp}" if tmp.exists() else ""
            raise FileNotFoundError(f"{src} is not on the shared drive: pruned (061-R6) or never pushed, nothing kept{left}") from e
        raise
    return dst



def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium keep-gate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run id, checkpoints/<run> on the shared drive")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--name", required=True, help="folder name under gate/")
    a = p.parse_args(argv)
    stop.install_stop_handler("keep")
    try:
        cfg = StorageConfig.from_env()
        check_name(a.run)
        probe_share(cfg)
        dst = keep_gate(cfg.shared / "checkpoints" / a.run, a.step, a.name, cfg.host)
    except stop.Interrupted as e:
        print(f"Stopped: {e}", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(dst.relative_to(cfg.shared).as_posix())
    return 0
