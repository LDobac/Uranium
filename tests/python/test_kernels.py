import ast
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from uranium import device, kernels
from uranium.kernels import ENTITY_ATTN, KernelError
from uranium.kernels.attention import HEAD_DIM, MAX_TABLE_ROWS, available, require

REASON = "simulated: 'cp1' codec can't decode bytes in position 0--1"


def fake_net(heads: int = 1, rows: int | None = 32):
    cfg = SimpleNamespace(entity=SimpleNamespace(d_model=HEAD_DIM * heads, heads=heads))
    return SimpleNamespace(cfg=cfg, entity=SimpleNamespace(bias_table=None if rows is None else torch.zeros(rows, heads)))


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "_WARNED", set())
    calls = []

    def fail(name):
        calls.append(name)
        raise RuntimeError(REASON)

    monkeypatch.setattr(kernels, "build", fail)
    return calls


@pytest.fixture
def gpu(monkeypatch):
    monkeypatch.setattr(kernels, "on_gpu", lambda dev: True)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_060_r1_backend_default_requests_fused(monkeypatch, backend):
    monkeypatch.delenv(ENTITY_ATTN, raising=False)
    monkeypatch.setattr(device.torch.backends.cudnn, "benchmark", False)
    device.configure(backend)
    assert kernels.entity_attn_requested() == "fused"


LOOPS = {"URANIUM_BELIEF_LOOP": "fused", "URANIUM_SELECT_LOOP": "fused", "URANIUM_ENTITY_PACK": "on", "URANIUM_CORE_LOOP": "fused", "URANIUM_SMALL_LINEAR": "fused",
         "URANIUM_SPATIAL_FUSE": "fused", "URANIUM_BYPASS_FUSE": "fused"}


@pytest.mark.parametrize("backend,want", [("rocm", LOOPS), ("cuda", {"URANIUM_CORE_LOOP": "fused"}), ("cpu", {})])
def test_060_r1_inference_kernels_backend_defaults(monkeypatch, backend, want):
    for k in LOOPS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(device.torch.backends.cudnn, "benchmark", False)
    device.configure(backend)
    assert {k: v for k in LOOPS if (v := device.os.environ.get(k))} == want


@pytest.mark.parametrize("backend", ["rocm", "cuda"])
def test_060_r1_inference_kernels_off_switch_beats_the_default(monkeypatch, backend):
    off = {k: "off" if v == "on" else "torch" for k, v in LOOPS.items()}
    for k, v in off.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(device.torch.backends.cudnn, "benchmark", False)
    device.configure(backend)
    assert {k: device.os.environ[k] for k in LOOPS} == off


def test_060_r1_cpu_backend_sets_no_kernel(monkeypatch):
    monkeypatch.delenv(ENTITY_ATTN, raising=False)
    device.configure("cpu")
    assert kernels.entity_attn_requested() == "torch"


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_060_r1_requested_kernel_load_failure_is_start_error(monkeypatch, fresh, gpu, backend):
    monkeypatch.setenv(ENTITY_ATTN, device.IMPL_DEFAULTS[backend][ENTITY_ATTN])
    with pytest.raises(KernelError) as e:
        kernels.check(fake_net(), "cuda")
    assert REASON in str(e.value) and f"{ENTITY_ATTN}=torch" in str(e.value)
    assert fresh == ["attn_bias"]


def test_060_r1_reference_on_cpu_or_torch_switch(monkeypatch, fresh):
    net = fake_net()
    monkeypatch.setenv(ENTITY_ATTN, "fused")
    assert kernels.check(net, "cpu") == "torch"
    monkeypatch.setattr(kernels, "on_gpu", lambda dev: True)
    monkeypatch.setenv(ENTITY_ATTN, "torch")
    assert kernels.check(net, "cuda") == "torch"
    assert fresh == []


@pytest.mark.parametrize("heads,rows,why", [(4, 32, "head width"), (1, 66, "rows 66 > 64"), (1, None, "distance bias off")])
def test_060_r1_unsupported_shape_warns_once_without_loading(monkeypatch, capsys, fresh, gpu, heads, rows, why):
    monkeypatch.setenv(ENTITY_ATTN, "fused")
    net = fake_net(heads, rows)
    if heads != 1:
        net.cfg.entity.d_model = 32
    assert kernels.entity_attn_unsupported(net) is not None
    assert kernels.check(net, "cuda") == "torch"
    assert kernels.check(net, "cuda") == "torch"
    err = capsys.readouterr().err
    assert err.count("[kernels] WARNING") == 1 and why in err
    assert fresh == []


def test_060_r1_supported_shape_matches_kernel_limits():
    assert kernels.entity_attn_unsupported(fake_net()) is None
    assert kernels.entity_attn_unsupported(fake_net(rows=MAX_TABLE_ROWS)) is None


def test_060_r1_build_env_is_scoped(monkeypatch):
    monkeypatch.setattr(kernels.sys, "platform", "win32")
    monkeypatch.delenv("TORCH_DONT_CHECK_COMPILER_ABI", raising=False)
    with kernels.build_env():
        assert kernels.os.environ["TORCH_DONT_CHECK_COMPILER_ABI"] == "1"
    assert "TORCH_DONT_CHECK_COMPILER_ABI" not in kernels.os.environ


def test_060_r1_available_does_not_raise(fresh):
    assert available("cuda") is False
    assert available("cpu") is False
    with pytest.raises(KernelError, match="not loaded"):
        require("cuda")


def test_060_r1_meta_records_used_implementation(monkeypatch, fresh):
    net = fake_net()
    monkeypatch.delenv(ENTITY_ATTN, raising=False)
    assert f"{ENTITY_ATTN}=torch" in kernels.meta(net, "cpu")
    assert not any(s.startswith(kernels.REQUESTED) for s in kernels.meta(net, "cpu"))
    monkeypatch.setenv(ENTITY_ATTN, "fused")
    m = kernels.meta(net, "cpu")
    assert f"{ENTITY_ATTN}=torch" in m and f"{kernels.REQUESTED}{ENTITY_ATTN}=fused" in m and f"{ENTITY_ATTN}=fused" not in m
    monkeypatch.setattr(kernels, "on_gpu", lambda dev: True)
    monkeypatch.setattr(kernels, "_LOADED", {"attn_bias": object()})
    m = kernels.meta(net, "cuda")
    assert f"{ENTITY_ATTN}=fused" in m and not any(s.startswith(kernels.REQUESTED) for s in m)


def kernel_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    if not available("cuda"):
        pytest.skip("attn_bias kernel not built on this host")


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12)).item()


def inputs(n: int, valid: int, all_masked: bool):
    g = torch.Generator(device="cuda").manual_seed(n)
    q, k, v, dout = (torch.randn(2, 8, n, HEAD_DIM, device="cuda", generator=g) for _ in range(4))
    bucket = torch.randint(0, 32, (2, n, n), device="cuda", generator=g, dtype=torch.uint8)
    table = torch.randn(32, 8, device="cuda", generator=g)
    key_ok = torch.zeros(2, n, dtype=torch.bool, device="cuda")
    key_ok[:, :valid] = True
    if all_masked:
        key_ok[0] = False
    return q, k, v, dout, bucket, table, key_ok


@pytest.mark.gpu
@pytest.mark.parametrize("n,valid,all_masked", [(100, 77, False), (130, 90, True), (64, 64, False)])
def test_060_r1_fused_forward_matches_reference(n, valid, all_masked):
    kernel_or_skip()
    from uranium.kernels.attention import fused, reference

    q, k, v, _, bucket, table, key_ok = inputs(n, valid, all_masked)
    with torch.no_grad():
        a = fused(q, k, v, bucket, table, key_ok)
        b = reference(q, k, v, bucket, table, key_ok, 1 / math.sqrt(HEAD_DIM))
    assert rel(a, b) < 1e-4


@pytest.mark.gpu
@pytest.mark.parametrize("n,valid,all_masked", [(100, 77, False), (130, 90, True), (64, 64, False)])
def test_060_r1_fused_backward_matches_reference(n, valid, all_masked):
    kernel_or_skip()
    if torch.version.hip:
        pytest.skip("ROCm runs the kernel forward only (060-R1 1)")
    from uranium.kernels.attention import fused, reference

    q, k, v, dout, bucket, table, key_ok = inputs(n, valid, all_masked)
    res = {}
    for name in ("ref", "fused"):
        qq, kk, vv, tt = (x.detach().clone().requires_grad_() for x in (q, k, v, table))
        out = reference(qq, kk, vv, bucket, tt, key_ok, 1 / math.sqrt(HEAD_DIM)) if name == "ref" else fused(qq, kk, vv, bucket, tt, key_ok)
        out.backward(dout)
        res[name] = (out, qq.grad, kk.grad, vv.grad, tt.grad)
    for label, a, b in zip(("out", "dq", "dk", "dv", "dtable"), res["fused"], res["ref"]):
        assert rel(a, b) < 1e-4, label


@pytest.mark.gpu
def test_060_r1_fused_backward_raises_on_rocm():
    kernel_or_skip()
    if not torch.version.hip:
        pytest.skip("ROCm only")
    from uranium.kernels.attention import fused

    q, k, v, dout, bucket, table, key_ok = inputs(64, 64, False)
    out = fused(q.requires_grad_(), k, v, bucket, table, key_ok)
    with pytest.raises(KernelError, match="HIP"):
        out.backward(dout)


CONSOLE_CHILD = """
import ctypes, sys
from pathlib import Path
k = ctypes.windll.kernel32
assert k.SetConsoleCP(int(sys.argv[1])) and k.SetConsoleOutputCP(int(sys.argv[1]))
from uranium.kernels import batch_env
env = batch_env(Path(sys.argv[2]))
assert k.GetConsoleOutputCP() == int(sys.argv[1])
print(ascii({n: env.get(n) for n in ("URANIUM_T_KO", "URANIUM_T_SET")}))
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console code pages")
@pytest.mark.parametrize("page", [65001, 949, 437])
def test_060_r1_build_env_reads_any_console_code_page(tmp_path, page):
    bat = tmp_path / "vars.bat"
    bat.write_bytes(b"@echo off\r\necho noise\r\nset URANIUM_T_SET=a=b c\r\n")
    value = "\ud55c\uae00 \u00e9 \U0001f600"
    p = subprocess.run([sys.executable, "-c", CONSOLE_CHILD, str(page), str(bat)], env={**os.environ, "URANIUM_T_KO": value}, capture_output=True, encoding="ascii", creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)
    assert p.returncode == 0, p.stderr
    assert ast.literal_eval(p.stdout) == {"URANIUM_T_KO": value, "URANIUM_T_SET": "a=b c"}
