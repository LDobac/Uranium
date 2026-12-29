import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KEY = re.compile(r"URANIUM_[A-Z0-9_]+")
REMOVED = {"URANIUM_LOC_OUT", "URANIUM_BIAS_GRAD", "URANIUM_CONV_WGRAD", "URANIUM_LINEAR_WGRAD", "URANIUM_H2D", "URANIUM_CHANNELS_LAST",
           "URANIUM_SPATIAL_BF16", "URANIUM_BC_PAD_ENTITIES", "URANIUM_COMPILE", "URANIUM_RL_COMPILE", "URANIUM_RL_CHANNELS_LAST", "URANIUM_ADAM"}
NO_VALUE = {"URANIUM_INFER_GRAPH_MAX_BATCH", "URANIUM_TRAIN_COMPILE_PARTS", "URANIUM_COMPILE_DYNAMIC", "URANIUM_COMPILE_RNG"}
GATE = {"URANIUM_GATE_FAST"}


def _table() -> dict:
    lines = (ROOT / "docs/guide/commands.md").read_text(encoding="utf-8").splitlines()
    at = lines.index("| 키 | 내용 | CUDA 호스트 | Linux ROCm 호스트 |") + 2
    out = {}
    for line in lines[at:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        value = re.search(r"`([^`]+)`", cells[-2])
        for k in KEY.findall(cells[0]):
            assert k not in out, k
            out[k] = value and value[1]
    return out


def _value(node, names: dict):
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.IfExp):
        return _value(node.orelse, names)
    return names.get(node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None)


def _reads(sources: list) -> dict:
    trees = [ast.parse(s) for s in sources]
    names = {}
    for tree in trees:
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) and KEY.fullmatch(n.value.value):
                names.update({t.id: n.value.value for t in n.targets if isinstance(t, ast.Name)})
    out, via = {}, {}

    def add(key, default):
        out.setdefault(key, set()).update(() if default is None else (default,))

    calls = [(f, c) for tree in trees for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.Module)) for c in ast.walk(f)]
    for f, c in calls:
        if isinstance(c, ast.Subscript) and ast.unparse(c.value).endswith("environ") and isinstance(c.ctx, ast.Load):
            add(_value(c.slice, names), None)
        if not isinstance(c, ast.Call) or not c.args:
            continue
        called = ast.unparse(c.func)
        if called.split(".")[-1] == "env_choice" and len(c.args) == 3:
            args = [a.arg for a in f.args.args] if isinstance(f, ast.FunctionDef) else []
            if isinstance(c.args[0], ast.Name) and c.args[0].id in args:
                via[f.name] = args.index(c.args[0].id), _value(c.args[2], names)
            else:
                add(_value(c.args[0], names), _value(c.args[2], names))
        elif called.endswith("environ.get"):
            add(_value(c.args[0], names), None)
    for _, c in calls:
        name = ast.unparse(c.func).split(".")[-1] if isinstance(c, ast.Call) else None
        if name in via and len(c.args) > via[name][0]:
            add(_value(c.args[via[name][0]], names), via[name][1])
    return out


@pytest.fixture(scope="module")
def reads() -> dict:
    return _reads([p.read_text(encoding="utf-8") for p in sorted((ROOT / "python/uranium").rglob("*.py"))])


def _effective(reads: dict, key: str):
    from uranium import device, train

    env = dict(device.GATE_GPU_DEFAULTS) if key in GATE else {}
    if key not in GATE:
        train.train_defaults(env)
        train.stage1_defaults(env)
    for k, v in device.IMPL_DEFAULTS["cuda"].items():
        env.setdefault(k, v)
    if key in env:
        return env[key]
    got = reads.get(key, set())
    assert len(got) == 1, f"{key}: code defaults {sorted(got)}"
    return next(iter(got))


def test_documented_switches_have_a_reader_032_r19(reads):
    table = _table()
    assert len(table) > 50 and REMOVED <= table.keys()
    missing = sorted(k for k in table if k not in REMOVED and k not in reads)
    assert not missing, f"commands.md lists switches no code reads: {missing}"


def test_documented_cuda_defaults_match_stage1_training_032_r19(reads):
    table = {k: v for k, v in _table().items() if k not in REMOVED | NO_VALUE}
    wrong = {k: (v, _effective(reads, k)) for k, v in table.items() if v != _effective(reads, k)}
    assert not wrong, f"commands.md value, value used by stage 1 CUDA training: {wrong}"


def _env_example() -> dict:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    return {m[1]: lines[i - 1] for i, line in enumerate(lines) if (m := re.fullmatch(r"# (URANIUM_[A-Z0-9_]+)=", line))}


def test_env_example_and_table_name_the_stage1_only_defaults_032_r19():
    from uranium import train

    text, said = (ROOT / "docs/guide/commands.md").read_text(encoding="utf-8"), _env_example()
    for k, v in train.STAGE1_CUDA_DEFAULTS.items():
        if k in train.STAGE2_CUDA_DEFAULTS:
            continue
        assert f"(stage-1 train on CUDA {v}, " in said[k], k
        row = next(line for line in text.splitlines() if line.startswith(f"| `{k}` |"))
        assert re.match(f"1단계 학습[^`]*`{v}`", row.strip("| ").split(" | ")[-2]), k
    assert said["URANIUM_TRAIN_TERMS_ONCE"].endswith("(off)") and said["URANIUM_TRAIN_PREFETCH"].endswith("(off)")


def test_spec_names_the_stage1_defaults_032_r19():
    from uranium import train

    lines = (ROOT / "docs/spec/2026_10_15_22_24_032-model-architecture.md").read_text(encoding="utf-8").splitlines()
    line = next(x for x in lines if x.startswith("- 1단계 학습(`train`) 최적화 스위치"))
    said = {}
    for m in re.finditer(r"`(URANIUM_[A-Z0-9_]+)`\((.*?)(?=`URANIUM_[A-Z0-9_]+`\(|$)", line):
        v = re.search(r"기본(?:은)? `([^`]+)`", m[2])
        if v:
            said.setdefault(m[1], v[1])
    want = {k: v for k, v in train.STAGE1_CUDA_DEFAULTS.items() if k not in train.STAGE2_CUDA_DEFAULTS}
    want |= {"URANIUM_TRAIN_TERMS_ONCE": "off", "URANIUM_TRAIN_PREFETCH": "off", "URANIUM_LOC_ROWS": "off"}
    assert {k: said.get(k) for k in want} == want


def test_location_rows_switch_says_the_code_default_everywhere_032_r19(reads):
    from uranium.model.stage2 import LOC_ROW_MODES, LOC_ROWS

    (default,) = reads[LOC_ROWS]
    row = next(line for line in (ROOT / "docs/guide/commands.md").read_text(encoding="utf-8").splitlines() if line.startswith(f"| `{LOC_ROWS}` |"))
    said = _env_example()[LOC_ROWS]
    assert row.strip("| ").split(" | ")[-2:] == [f"`{default}`"] * 2 and said.endswith(f"({default} / {default})")
    assert all(f"`{m}` =" in row and re.search(rf"\b{m}\b", said) for m in LOC_ROW_MODES) and "mult8" not in row + said


def test_every_switch_is_documented_032_r19():
    from uranium.device import IMPL_SWITCHES

    assert not sorted(set(IMPL_SWITCHES) - _table().keys())


def test_a_switch_without_a_reader_is_found_032_r19():
    listed = 'SWITCHES = ("URANIUM_STEM_PAD",)\n'
    used = 'PAD = "URANIUM_STEM_PAD"\ndef pad():\n    return env_choice(PAD, ("off", "on"), "off")\n'
    assert _reads([listed]) == {} and _reads([listed, used]) == {"URANIUM_STEM_PAD": {"off"}}
