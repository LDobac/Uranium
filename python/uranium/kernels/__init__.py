import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from uranium.env import env_choice

ENTITY_ATTN = "URANIUM_ENTITY_ATTN"
ENTITY_ATTN_MODES = ("torch", "fused")
ATTN_TC = "URANIUM_ATTN_TC"
ATTN_TC_MODES = ("off", "on")
REQUESTED = "requested:"
MASKED = -1e9
WIN_BUILD_ENV = {"TORCH_DONT_CHECK_COMPILER_ABI": "1"}
_HERE = Path(__file__).resolve().parent
_LOADED: dict = {}
_ERRORS: dict = {}
_WARNED: set = set()


class KernelError(RuntimeError):
    pass


def build_dir(name: str) -> Path:
    root = Path(os.environ.get("URANIUM_KERNEL_DIR") or Path.home() / ".cache" / "uranium" / "kernels")
    tag = f"torch{torch.__version__}-{'hip' + str(torch.version.hip) if torch.version.hip else 'cuda' + str(torch.version.cuda)}".replace("+", "_")
    d = root / tag / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def batch_env(bat: Path) -> dict:
    cmd = os.environ.get("ComSpec", "cmd.exe")
    out = subprocess.run(f'"{cmd}" /d /s /c ""{bat}" >nul && "{cmd}" /u /d /c set"', capture_output=True).stdout.decode("utf-16-le", "surrogatepass")
    pairs = (line.partition("=") for line in out.split("\r\n"))
    return {k: v for k, sep, v in pairs if sep and k}


def msvc_env() -> None:
    if sys.platform != "win32" or shutil.which("cl"):
        return
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return
    root = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath", "-utf8"], capture_output=True, encoding="utf-8").stdout.strip()
    bat = Path(root) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not root or not bat.exists():
        return
    os.environ.update(batch_env(bat))


@contextlib.contextmanager
def build_env():
    if sys.platform != "win32":
        yield
        return
    old = {k: os.environ.get(k) for k in WIN_BUILD_ENV}
    os.environ.update(WIN_BUILD_ENV)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def build(name: str):
    from torch.utils.cpp_extension import load as cpp_load

    msvc_env()
    if torch.version.hip and not os.environ.get("PYTORCH_ROCM_ARCH") and torch.cuda.is_available():
        os.environ["PYTORCH_ROCM_ARCH"] = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    win = ["/Zc:preprocessor"] if sys.platform == "win32" else []
    with build_env():
        return cpp_load(name=f"uranium_{name}", sources=[str(_HERE / f"{name}.cu")], extra_cflags=["-O3", *win], extra_cuda_cflags=["-O3", *(f"-Xcompiler={f}" for f in win)], build_directory=str(build_dir(name)), verbose=False)


def load(name: str):
    if name in _LOADED:
        return _LOADED[name]
    mod = None
    try:
        mod = build(name)
    except Exception as e:  # noqa: BLE001
        lines = str(e).strip().splitlines()
        _ERRORS[name] = f"{type(e).__name__}: {lines[0][:300] if lines else ''}"
    _LOADED[name] = mod
    return mod


def load_error(name: str) -> str | None:
    return _ERRORS.get(name)


def entity_attn_requested() -> str:
    return env_choice(ENTITY_ATTN, ENTITY_ATTN_MODES, "torch")


def entity_attn_unsupported(net) -> str | None:
    return entity_shape_unsupported(net.entity.bias_table, net.cfg.entity.d_model, net.cfg.entity.heads)


def entity_shape_unsupported(table, d: int, heads: int) -> str | None:
    from uranium.kernels.attention import HEAD_DIM, MAX_TABLE_ROWS

    if table is None:
        return "distance bias off"
    width = d // heads
    rows = table.shape[0]
    if width != HEAD_DIM:
        return f"head width {width} != {HEAD_DIM}"
    if rows > MAX_TABLE_ROWS:
        return f"distance bias table rows {rows} > {MAX_TABLE_ROWS}"
    return None


def on_gpu(device) -> bool:
    return torch.device(device).type == "cuda"


def check(net, device) -> str:
    if entity_attn_requested() != "fused" or not on_gpu(device):
        return "torch"
    why = entity_attn_unsupported(net)
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: attn_bias does not support this model ({why}): {ENTITY_ATTN}=fused runs the PyTorch reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "torch"
    if load("attn_bias") is None:
        raise KernelError(f"[kernels] attn_bias: {ENTITY_ATTN}=fused is requested on {'ROCm' if torch.version.hip else 'CUDA'} but the kernel did not build or load ({load_error('attn_bias')}). Fix the build or set {ENTITY_ATTN}=torch to run the PyTorch reference (060-R1 ⑤)")
    return "fused"


def act_only() -> dict:
    from uranium.kernels import bypass, core, pack, select, small, spatial

    out = {core.CORE_LOOP: "torch"} if core.requested() == "fused" else {}
    if select.requested() == "fused":
        out[select.SELECT_LOOP] = "torch"
    if small.requested() == "fused":
        out[small.SMALL_LINEAR] = "torch"
    if spatial.requested() == "fused":
        out[spatial.SPATIAL_FUSE] = "torch"
    if bypass.requested() == "fused":
        out[bypass.BYPASS_FUSE] = "torch"
    return {**out, pack.ENTITY_PACK: "off"} if pack.requested() else out


def attn_tc_requested() -> bool:
    return env_choice(ATTN_TC, ATTN_TC_MODES, "off") == "on"


def check_tc(attn: str, device, train: bool) -> str:
    from uranium.kernels import attention

    if not train:
        return "on" if attn == "fused" and attention.tc_on() else "off"
    on = attn == "fused" and attn_tc_requested()
    if on and not attention.tc_supported(device):
        print(f"[kernels] WARNING: {ATTN_TC}=on needs a CUDA sm80+ training device: the attn_bias fp32 kernel runs (060-R1 ⑥)", file=sys.stderr, flush=True)
        on = False
    if on and load("attn_bias_tc") is None:
        raise KernelError(f"[kernels] attn_bias_tc: {ATTN_TC}=on is requested but the kernel did not build or load ({load_error('attn_bias_tc')}). Fix the build or set {ATTN_TC}=off (060-R1 ⑤)")
    attention.set_tc(on)
    return "on" if on else "off"


def meta(net, device, train: bool = False, extra: dict | None = None) -> list[str]:
    from uranium.device import impl_settings, train_applied

    attn = check(net, device)
    applied = {ENTITY_ATTN: attn, ATTN_TC: check_tc(attn, device, train), **train_applied(device, train), **(extra or {})}
    out = []
    for s in impl_settings():
        k, want = s.split("=", 1)
        if k not in applied:
            out.append(s)
            continue
        out.append(f"{k}={applied[k]}")
        if want != applied[k]:
            out.append(f"{REQUESTED}{k}={want}")
    for k, v in applied.items():
        if v != "off" and not any(s.startswith(f"{k}=") for s in out):
            out.append(f"{k}={v}")
    return out
