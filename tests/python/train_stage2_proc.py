import argparse
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from train_stage1_proc import BELIEF, SOURCES  # noqa: E402
from uranium import train, train2  # noqa: E402
from uranium.model.world import WMConfig  # noqa: E402
from uranium.shard import loader as ld  # noqa: E402
from uranium.storage.config import StorageConfig  # noqa: E402


def patch(data: Path, dagger: Path, cfg: StorageConfig, tick: float) -> None:
    real = train2.Stage2Trainer

    def build(*a, **kw):
        tr = real(*a, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF, feed_opt={"sources": SOURCES}, **kw)
        inner = tr.train

        def slow() -> bool:
            time.sleep(tick)
            return inner()

        tr.train = slow
        return tr

    train2.Stage2Trainer = build
    train2.stage2_items = lambda c, root: (ld.catalog([data]), None)
    train2.dagger_items = lambda names, root: {n: ld.catalog([dagger / n]) for n in names}
    train2.dagger_parts = lambda names, root: {}
    train.map_pre_of = lambda: None
    train.missing_precompute = lambda items, pre_of: None
    StorageConfig.from_env = partial(lambda c: c, cfg)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dagger", type=Path, required=True)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--tick", type=float, default=0.0)
    a, argv = p.parse_known_args()
    torch.set_num_threads(1)
    patch(a.data, a.dagger, StorageConfig(a.shared, a.cache, a.host, heartbeat_every=0.2), a.tick)
    return train2.main(argv)


if __name__ == "__main__":
    sys.exit(main())
