import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "bridge" / "openbw" / "build" / ("uranium_bridge_test.exe" if sys.platform == "win32" else "uranium_bridge_test")


@pytest.mark.skipif(not EXE.is_file() and os.environ.get("URANIUM_CPP_REQUIRED") != "1", reason=f"bridge not built: {EXE}")
def test_bridge_session_checks_010_ac8_010_r14_011_r24():
    r = subprocess.run([str(EXE)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"
