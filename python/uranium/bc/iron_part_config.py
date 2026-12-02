"""Writes the run config of one Iron mass part (047-R16): the template config with only [steps] s2 / s2_warmup set from a bc-epoch count of that part folder"""

import argparse
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config"
TEMPLATE = CONFIG / "bc_m2b_irononly_t2.toml"
RATIO = CONFIG / "bc_m2b_teacher_t2.toml"
SOURCE = "iron"
STEP_KEYS = ("s2", "s2_warmup")


def flat(t: dict, pre: str = "") -> dict:
    out = {}
    for k, x in t.items():
        out.update(flat(x, f"{pre}{k}.") if isinstance(x, dict) else {f"{pre}{k}": x})
    return out


def warmup(s2: int, ratio: Path = RATIO) -> int:
    st = tomllib.loads(ratio.read_text(encoding="utf-8"))["steps"]
    return round(s2 * st["s2_warmup"] / st["s2"])


def check_epoch(epoch: dict, template: dict) -> int:
    want = (template["lanes"], template["seq_len"], template["data"]["seed"])
    got = (epoch.get("lanes"), epoch.get("seq_len"), epoch.get("seed"))
    if got != want:
        raise SystemExit(f"bc-epoch lanes / seq_len / seed {got} are not the template's {want}: count with --config <template>")
    s2 = epoch["s2"]
    sources = sorted(s2.get("by_source", {}))
    if sources != [SOURCE]:
        raise SystemExit(f"bc-epoch s2 sources {sources}: an Iron mass part has {SOURCE} games only (047-R16)")
    if int(s2["updates"]) <= 0:
        raise SystemExit("bc-epoch s2 updates is 0: no train games in the part folder")
    return int(s2["updates"])


def render(text: str, s2: int, s2_warmup: int) -> str:
    head = re.search(r"(?m)^\[steps\][ \t]*$", text)
    if head is None:
        raise SystemExit("template has no [steps] table")
    nxt = re.search(r"(?m)^\[", text[head.end():])
    end = head.end() + (nxt.start() if nxt else len(text) - head.end())
    body = text[head.end():end]
    for key, val in (("s2", s2), ("s2_warmup", s2_warmup)):
        body, n = re.subn(rf"(?m)^{key}[ \t]*=[ \t]*\d+[ \t]*$", f"{key} = {val}", body)
        if n != 1:
            raise SystemExit(f"template [steps] has {n} lines '{key} = <n>'")
    return text[:head.end()] + body + text[end:]


def check_only_steps(template_text: str, out_text: str, s2: int, s2_warmup: int) -> None:
    a, b = flat(tomllib.loads(template_text)), flat(tomllib.loads(out_text))
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    if not diff <= {f"steps.{k}" for k in STEP_KEYS} or (b["steps.s2"], b["steps.s2_warmup"]) != (s2, s2_warmup):
        raise SystemExit(f"run config differs from the template outside [steps] s2 / s2_warmup: {sorted(diff)}")


def read_epoch(path: Path) -> dict:
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"))


def write(epoch: dict, out: Path, template: Path = TEMPLATE, ratio: Path = RATIO) -> dict:
    out = out.resolve()
    if out.is_relative_to(CONFIG.resolve()):
        raise SystemExit(f"{out}: run configs go outside config/ (untracked, e.g. local/work/), 047-R16")
    text = template.read_text(encoding="utf-8")
    s2 = check_epoch(epoch, tomllib.loads(text))
    s2_warmup = warmup(s2, ratio)
    new = render(text, s2, s2_warmup)
    check_only_steps(text, new, s2, s2_warmup)
    if out.exists() and out.read_text(encoding="utf-8") != new:
        raise SystemExit(f"{out} exists with other content: a part run config is written once")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new, encoding="utf-8", newline="")
    sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()  # noqa: E731
    return {"config": str(out), "sha256": sha(new), "template": str(template), "template_sha256": sha(text),
            "s2": s2, "s2_warmup": s2_warmup, "games": epoch["s2"]["games"], "steps": epoch["s2"]["steps"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epoch", type=Path, required=True, help="bc-epoch JSON output of the part folder, counted with --config <template> (UTF-8 with or without BOM, or UTF-16 with BOM)")
    ap.add_argument("--out", type=Path, required=True, help="run config to write, outside config/ (e.g. local/work/iron_mass_train/bc_m2b_ironp01_t2.toml)")
    ap.add_argument("--template", type=Path, default=TEMPLATE, help="tracked template config (default: the Iron-only pretraining config)")
    a = ap.parse_args(argv)
    print(json.dumps(write(read_epoch(a.epoch), a.out, a.template), indent=2))


if __name__ == "__main__":
    sys.exit(main())
