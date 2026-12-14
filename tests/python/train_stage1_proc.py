import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from uranium import train  # noqa: E402
from uranium.model.world import WMConfig  # noqa: E402
from uranium.shard import loader as ld  # noqa: E402
from uranium.shard import trainfeed  # noqa: E402
from uranium.storage import stop  # noqa: E402
from uranium.storage.config import StorageConfig  # noqa: E402
from uranium.storage.session import TrainSession  # noqa: E402

SOURCES = trainfeed.SOURCE_TABLE + ("test",)
TINY = {
    "entity": {"d_model": 32, "layers": 1, "heads": 2, "ffn": 64, "dropout": 0.1},
    "spatial": {"stem_channels": 16, "stages": [16, 16, 16, 16], "bottleneck": 1, "scatter_channels": 8},
    "scalar": {"hidden": 32},
    "summary": {"queries": 2, "pool": 32, "neutral_queries": 1, "neutral": 16, "map": 32, "x": 64},
    "core": {"hidden": 64, "input": 32},
    "memory": {"d_model": 32, "layers": 1, "heads": 2, "ffn": 64, "tokens": 8, "write_every": 8, "read_heads": 2},
    "heads": {"ar": 32, "key": 16, "loc_ar_channels": 4, "bypass": 16, "bypass_heads": 2, "imagine_hidden": [32], "imagine_grid": 8},
    "critic": {"hidden": 32, "layers": 1},
    "world": {"hidden": 32, "recon_hidden": 16},
}
BELIEF = {"d": 32, "blocks": 1, "heads": 2, "vector_hidden": 32, "vector_out": 16}


def build(data: Path) -> train.Trainer:
    torch.set_num_threads(1)
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)
    return train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                         feed_opt={"sources": SOURCES}, provisional=True)


def hold(marks: Path, first: int) -> None:
    from uranium.storage import manifest, run

    real = manifest.Manifest.verify_on_server

    def held(self, d):
        step = run.parse_ckpt(Path(d).name.split(".tmp-")[0])
        if first and step is not None and step >= first:
            (marks / f"pushing-{step}").write_text("")
            time.sleep(3600)
        return real(self, d)

    manifest.Manifest.verify_on_server = held


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--total", type=int, required=True)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--tick", type=float, default=0.0)
    p.add_argument("--stop-file", type=Path)
    p.add_argument("--hold-push-from", type=int, default=0)
    p.add_argument("--marks", type=Path)
    a = p.parse_args()
    stop.install_stop_handler("stage1")
    cfg = StorageConfig(a.shared, a.cache, a.host, heartbeat_every=0.2)
    tr = build(a.data)
    if a.tick:
        inner = tr.train

        def slow() -> bool:
            time.sleep(a.tick)
            return inner()

        tr.train = slow
    if a.marks:
        hold(a.marks, a.hold_push_from)
        counted = tr.train

        def marked() -> bool:
            ok = counted()
            (a.marks / "step").write_text(str(tr.step))
            return ok

        tr.train = marked
    s = TrainSession(cfg, "r", a.total, a.every, 0, {"backend": "cpu", "precision": "f32"}, tag="stage1", stop_file=a.stop_file)
    try:
        return s.train(tr)
    finally:
        tr.close()


if __name__ == "__main__":
    sys.exit(main())
