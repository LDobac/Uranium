import importlib.util
from pathlib import Path

import pytest

from uranium import tables

ROOT = Path(__file__).resolve().parents[2]
BWAPI = ROOT / "third_party" / "bwapi" / "bwapi"
NAMES = ("unit_types.toml", "tech_types.toml", "upgrade_types.toml", "weapon_types.toml", "order_types.toml")


def load_tool():
    spec = importlib.util.spec_from_file_location("bwapi_tables", ROOT / "tools" / "bwapi-tables" / "bwapi_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_013_r1_enum_names_with_gaps_and_comments():
    t = load_tool()
    header = "namespace Foo { namespace Enum {} }\nnamespace FooTypes { namespace Enum { enum Enum { A, // x\n B /* y, z */, D = 4, E, MAX }; } }"
    assert t.enum_names(header, "FooTypes") == ["A", "B", "Unused_2", "Unused_3", "D", "E"]


def test_013_r1_array_skips_declarations_and_nested_items():
    t = load_tool()
    src = "extern int xsize[3]; int size[3] = { {1, 2}, f(3, 4), 5 };"
    assert t.array(src, "size") == ["{1, 2}", "f(3, 4)", "5"]
    assert t.fit(["1"], 3, "0", "x") == ["1", "0", "0"]
    with pytest.raises(t.TableError):
        t.fit(["1", "2"], 1, "0", "x")


def test_013_r1_toml_form():
    t = load_tool()
    text = t.table_toml([{"id": 0, "name": "A\"b", "flags": [], "d": [1, -2], "req": [[3, 1]], "ok": False, "speed": 4.0, "s2": 4.57}])
    assert text == 'source = "BWAPI 4.2 BWAPILIB/Source"\n\n[[rows]]\nid = 0\nname = "A\\"b"\nflags = []\nd = [1, -2]\nreq = [[3, 1]]\nok = false\nspeed = 4.0\ns2 = 4.57\n'


@pytest.mark.skipif(not BWAPI.is_dir(), reason="BWAPI 4.2 source not under third_party")
def test_013_r1_generated_tables_equal_stored():
    out = load_tool().generate(BWAPI)
    for name in NAMES:
        stored = (tables.TABLES / name).read_bytes().replace(b"\r\n", b"\n")
        assert out[name].encode("utf-8") == stored, name
