import contextlib
import os
import sys
import threading
import time

import torch

from uranium.env import env_choice

BACKENDS = ("cuda", "rocm", "cpu")


def detect() -> str:
    if torch.cuda.is_available():
        return "rocm" if torch.version.hip else "cuda"
    return "cpu"


def resolve(backend: str | None) -> tuple[str, torch.device, str]:
    backend = backend or detect()
    if backend not in BACKENDS:
        raise ValueError(f"backend {backend!r}: expected one of {BACKENDS}")
    if backend == "cpu":
        return backend, torch.device("cpu"), "f32"
    if not torch.cuda.is_available():
        raise RuntimeError(f"backend {backend}: no GPU visible to PyTorch")
    hip = torch.version.hip is not None
    if (backend == "rocm") != hip:
        raise RuntimeError(f"backend {backend}: this PyTorch is built for {'ROCm' if hip else 'CUDA'}")
    return backend, torch.device("cuda"), "bf16" if backend == "cuda" else "f32"


IMPL_DEFAULTS = {
    "rocm": {"URANIUM_ENTITY_ATTN": "fused", "URANIUM_BELIEF_LOOP": "fused", "URANIUM_SELECT_LOOP": "fused", "URANIUM_ENTITY_PACK": "on",
             "URANIUM_CORE_LOOP": "fused", "URANIUM_SMALL_LINEAR": "fused", "URANIUM_SPATIAL_FUSE": "fused", "URANIUM_BYPASS_FUSE": "fused"},
    "cuda": {"URANIUM_ENTITY_ATTN": "fused", "URANIUM_CORE_LOOP": "fused"},
    "cpu": {},
}


ALLOC_KEYS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")


def expandable_settings(environ=None) -> list[str]:
    environ = os.environ if environ is None else environ
    out = []
    for k in ALLOC_KEYS:
        for opt in environ.get(k, "").split(","):
            name, _, value = opt.partition(":")
            if name.strip() == "expandable_segments" and value.strip().lower() == "true":
                out.append(f"{k}={environ[k]}")
    return out


def alloc_guard(hip: bool | None = None, environ=None) -> None:
    hip = torch.version.hip is not None if hip is None else hip
    bad = expandable_settings(environ) if hip else []
    if bad:
        raise RuntimeError(f"[device] ROCm: {', '.join(bad)} turns on expandable_segments, which gives wrong, run-to-run different results "
                           "on this backend; unset it (060-R9)")


def configure(backend: str) -> None:
    if backend != "cpu":
        alloc_guard()
    torch.backends.cudnn.benchmark = backend == "cuda"
    for k, v in IMPL_DEFAULTS[backend].items():
        os.environ.setdefault(k, v)


INFER_DEFAULTS = {"cuda": {"URANIUM_BELIEF_LOOP": "fused", "URANIUM_SELECT_LOOP": "fused"}}


def infer_defaults(backend: str, environ=None) -> dict:
    environ = os.environ if environ is None else environ
    return {k: environ.setdefault(k, v) for k, v in INFER_DEFAULTS.get(backend, {}).items()}


IMPL_SWITCHES = (
    "URANIUM_LOC_ROWS", "URANIUM_LOC_OUT", "URANIUM_H2D", "URANIUM_BIAS_GRAD", "URANIUM_CONV_WGRAD", "URANIUM_LINEAR_WGRAD",
    "URANIUM_ENTITY_ATTN", "URANIUM_ADAM", "URANIUM_COMPILE", "URANIUM_COMPILE_DYNAMIC", "URANIUM_COMPILE_RNG", "URANIUM_INFER_GRAPH",
    "URANIUM_INFER_GRAPH_MAX_BATCH", "URANIUM_INFER_GRAPH_SHARE", "URANIUM_CHANNELS_LAST", "URANIUM_SPATIAL_BF16", "URANIUM_STEM_PAD",
    "URANIUM_BC_PAD_ENTITIES", "URANIUM_RL_COMPILE", "URANIUM_RL_CHANNELS_LAST", "URANIUM_BIN_CE", "URANIUM_TRAIN_COMPILE",
    "URANIUM_TRAIN_COMPILE_PARTS", "URANIUM_FEED_HOST", "URANIUM_GATE_FAST",
    "URANIUM_TRAIN_GRAPH", "URANIUM_TRAIN_GRAPH_SEGMENT", "URANIUM_TRAIN_GRAPH_HOST_STATE", "URANIUM_TRAIN_PAD_ENTITIES",
    "URANIUM_TRAIN_PREFETCH", "URANIUM_TRAIN_EMA_GROUP", "URANIUM_TRAIN_ASYNC_PUSH", "URANIUM_TRAIN_WGRAD_BATCH",
    "URANIUM_BELIEF_SELECT", "URANIUM_BELIEF_LOOP", "URANIUM_SELECT_LOOP", "URANIUM_ENTITY_PACK", "URANIUM_CORE_LOOP", "URANIUM_SMALL_LINEAR", "URANIUM_SPATIAL_FUSE", "URANIUM_BYPASS_FUSE",
    "URANIUM_TRAIN_COMPILE_ENCODER",
    "URANIUM_TRAIN_STATE_FORWARD", "URANIUM_TRAIN_COMPILE_EMA", "URANIUM_TRAIN_BF16_WEIGHTS",
    "URANIUM_TRAIN_WGRAD_SEGMENTS", "URANIUM_TRAIN_KEEP_LINEAR", "URANIUM_TRAIN_ENTITY_SPLIT", "URANIUM_TRAIN_SPLIT_FLOOR", "URANIUM_TRAIN_COPY_AHEAD", "URANIUM_ATTN_TC", "URANIUM_BELIEF_TC",
    "URANIUM_TRAIN_BELIEF_BATCH", "URANIUM_DROP_MASK", "URANIUM_FEED_MAP", "URANIUM_TRAIN_MAP_SUMMARY", "URANIUM_TRAIN_POS_GATHER", "URANIUM_TRAIN_EMA_SPAN",
    "URANIUM_TRAIN_TERMS_ONCE", "URANIUM_TRAIN_WRITE_ROWS", "URANIUM_TRAIN_GRAPH_TRIM",
    "URANIUM_TRITON_BINARY_ONLY",
)


def impl_settings() -> list[str]:
    return [f"{k}={os.environ[k]}" for k in IMPL_SWITCHES if os.environ.get(k)]


COMPILE_MODES = ("off", "default", "max-autotune", "max-autotune-no-cudagraphs", "reduce-overhead")
COMPILE_DYNAMIC = {"auto": None, "on": True, "off": False}
COMPILE_RECOMPILE_LIMIT = 64
COMPILE_RNG_MODES = ("eager", "inductor")
TRITON_BINARY_ONLY = "URANIUM_TRITON_BINARY_ONLY"
TRITON_TEXT = (".source", ".ttir", ".ttgir", ".llir", ".ptx", ".amdgcn")


def compile_graphs(key: str = "URANIUM_COMPILE") -> bool:
    return env_choice(key, COMPILE_MODES, "off") in ("reduce-overhead", "max-autotune")


def triton_binary_only() -> bool:
    return env_choice(TRITON_BINARY_ONLY, ("off", "on"), "on") == "on"


def drop_triton_text(cls) -> None:
    init = cls.__init__
    if getattr(init, "drops_text", False):
        return

    def __init__(self, src, metadata_group, hash):
        files = {k: p for k, p in metadata_group.items() if not k.endswith(TRITON_TEXT)} if triton_binary_only() else metadata_group
        init(self, src, files, hash)
        self.metadata_group = metadata_group

    __init__.drops_text = True
    cls.__init__ = __init__


def compiled(fn, key: str = "URANIUM_COMPILE", dynamic: bool | None = None):
    mode = env_choice(key, COMPILE_MODES, "off")
    if mode == "off":
        return fn
    import importlib.util

    if torch.cuda.is_available() and importlib.util.find_spec("triton") is None:
        print(f"[compile] {key}={mode} needs Triton (Windows: the triton-windows package); running eager", flush=True)
        return fn
    if torch.cuda.is_available() and triton_binary_only():
        from triton.compiler.compiler import CompiledKernel

        drop_triton_text(CompiledKernel)
    dynamic = COMPILE_DYNAMIC[env_choice("URANIUM_COMPILE_DYNAMIC", tuple(COMPILE_DYNAMIC), "auto")] if dynamic is None else dynamic
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, COMPILE_RECOMPILE_LIMIT)
    torch._inductor.config.fallback_random = env_choice("URANIUM_COMPILE_RNG", COMPILE_RNG_MODES, "eager") == "eager"
    return torch.compile(fn, mode=None if mode == "default" else mode, dynamic=dynamic)


TRAIN_COMPILE = "URANIUM_TRAIN_COMPILE"
TRAIN_COMPILE_PARTS = "URANIUM_TRAIN_COMPILE_PARTS"
TRAIN_COMPILE_MODES = ("off", "default", "max-autotune-no-cudagraphs")
TRAIN_PARTS = ("core", "imagine", "head")
TRAIN_COMPILE_ENCODER = "URANIUM_TRAIN_COMPILE_ENCODER"
TRAIN_COMPILE_EMA = "URANIUM_TRAIN_COMPILE_EMA"
TRAIN_PAD_ENTITIES = "URANIUM_TRAIN_PAD_ENTITIES"
ENCODER_PART = "encoder"
FEED_HOST = "URANIUM_FEED_HOST"
_train_fns: dict = {}
_train_scope = 0
_encoder_scope = 0


@contextlib.contextmanager
def train_scope():
    global _train_scope
    _train_scope += 1
    try:
        yield
    finally:
        _train_scope -= 1


def in_train_scope() -> bool:
    return _train_scope > 0


@contextlib.contextmanager
def encoder_compile_scope():
    global _encoder_scope
    _encoder_scope += 1
    try:
        yield
    finally:
        _encoder_scope -= 1


def _pad_on() -> bool:
    return os.environ.get(TRAIN_PAD_ENTITIES, "off") not in ("", "off")


def encoder_compile_ok() -> bool:
    return _encoder_scope > 0 and _pad_on()


def train_parts() -> tuple:
    if env_choice(TRAIN_COMPILE, TRAIN_COMPILE_MODES, "off") == "off":
        return ()
    raw = os.environ.get(TRAIN_COMPILE_PARTS, "") or ",".join(TRAIN_PARTS)
    parts = tuple(p for p in raw.split(",") if p)
    bad = [p for p in parts if p not in TRAIN_PARTS]
    if bad:
        raise ValueError(f"{TRAIN_COMPILE_PARTS}={raw!r}: unknown parts {bad}, expected {TRAIN_PARTS}")
    return parts + (ENCODER_PART,) if train_compile_encoder() and _pad_on() else parts


def train_compile_encoder() -> bool:
    return env_choice(TRAIN_COMPILE_ENCODER, ("off", "on"), "off") == "on"


def ema_compiled(part: str, fn):
    if env_choice(TRAIN_COMPILE_EMA, ("off", "on"), "off") == "off" or not _pad_on() or env_choice(TRAIN_COMPILE, TRAIN_COMPILE_MODES, "off") == "off":
        return None
    key = (part, os.environ.get(TRAIN_COMPILE), None)
    if key not in _train_fns:
        _train_fns[key] = compiled(fn, TRAIN_COMPILE, False)
    return _train_fns[key]


def encoder_scope_on() -> bool:
    return _encoder_scope > 0


def train_compiled(part: str, fn, name: str | None = None):
    if not _train_scope or part not in train_parts() or (part == ENCODER_PART and not encoder_compile_ok()):
        return None
    key = (name or part, os.environ.get(TRAIN_COMPILE), os.environ.get("URANIUM_COMPILE_DYNAMIC"))
    if key not in _train_fns:
        _train_fns[key] = compiled(fn, TRAIN_COMPILE, False) if part == ENCODER_PART else compiled(fn, TRAIN_COMPILE)
    return _train_fns[key]


def feed_host(device: torch.device) -> bool:
    return device.type == "cuda" and env_choice(FEED_HOST, ("off", "on"), "off") == "on"


GATE_FAST = "URANIUM_GATE_FAST"
GATE_GPU_DEFAULTS = {FEED_HOST: "on", GATE_FAST: "on"}


def gate_fast() -> bool:
    return env_choice(GATE_FAST, ("off", "on"), "off") == "on"


def gate_defaults(device, environ=None) -> dict:
    environ = os.environ if environ is None else environ
    if torch.device(device).type != "cuda":
        return {}
    return {k: environ.setdefault(k, v) for k, v in GATE_GPU_DEFAULTS.items()}


def train_applied(device: torch.device, train: bool) -> dict:
    import importlib.util

    parts = train_parts() if train else ()
    on = bool(parts) and device.type == "cuda" and importlib.util.find_spec("triton") is not None
    return {TRAIN_COMPILE: env_choice(TRAIN_COMPILE, TRAIN_COMPILE_MODES, "off") if on else "off",
            TRAIN_COMPILE_PARTS: ",".join(parts) if on else "off", FEED_HOST: "on" if train and feed_host(device) else "off"}


ADAM_IMPLS = ("default", "foreach", "fused", "single")


def adam_impl() -> dict:
    mode = env_choice("URANIUM_ADAM", ADAM_IMPLS, "default")
    return {} if mode == "default" else {"fused": True} if mode == "fused" else {"foreach": mode == "foreach"}


class DeviceLock:
    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False
        self._waiting = 0
        self._mine = threading.local()

    def _held(self) -> int:
        return getattr(self._mine, "n", 0)

    @contextlib.contextmanager
    def shared(self):
        with self._cond:
            while self._writer or (self._waiting and not self._held()):
                self._cond.wait()
            self._readers += 1
        self._mine.n = self._held() + 1
        try:
            yield
        finally:
            self._mine.n -= 1
            with self._cond:
                self._readers -= 1
                self._cond.notify_all()

    @contextlib.contextmanager
    def exclusive(self):
        held = self._held()
        with self._cond:
            self._readers -= held
            self._waiting += 1
            self._cond.notify_all()
            while self._writer or self._readers:
                self._cond.wait()
            self._waiting -= 1
            self._writer = True
        self._mine.n = 0
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._readers += held
                self._cond.notify_all()
            self._mine.n = held


DEVICE_LOCK = DeviceLock()

EXIT_DEVICE_FATAL = 70
DEVICE_FATAL_TEXT = ("illegal memory access", "Sticky error", "CUDA error", "HIP error")
DEVICE_NONFATAL_TEXT = ("out of memory", "operation not permitted when stream is capturing", "capture invalidated")
DEVICE_NONFATAL_CODES = frozenset([2, *range(900, 909)])


def _chain(e: BaseException | None):
    seen: set[int] = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        yield e
        e = e.__cause__ or e.__context__


def is_device_fatal(e: BaseException | None) -> bool:
    acc = getattr(torch, "AcceleratorError", None)
    oom = getattr(torch, "OutOfMemoryError", None)
    chain = list(_chain(e))
    for x in chain:
        if oom is not None and isinstance(x, oom):
            return False
        if getattr(x, "error_code", None) in DEVICE_NONFATAL_CODES:
            return False
        msg = str(x)
        if any(t in msg for t in DEVICE_NONFATAL_TEXT):
            return False
    for x in chain:
        if acc is not None and isinstance(x, acc):
            return True
        if any(t in str(x) for t in DEVICE_FATAL_TEXT):
            return True
    return False


def exit_if_device_fatal(e: BaseException, where: str) -> None:
    if not is_device_fatal(e):
        return
    lines = str(e).strip().splitlines()
    first = lines[0] if lines else ""
    try:
        print(f"[device] {where}: fatal device error ({type(e).__name__}: {first}); exiting {EXIT_DEVICE_FATAL} without saving, the watchdog restarts from LATEST (042-R20, 060-R6)", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    time.sleep(0.2)
    os._exit(EXIT_DEVICE_FATAL)


@contextlib.contextmanager
def device_fatal_guard(where: str):
    try:
        yield
    except BaseException as e:
        exit_if_device_fatal(e, where)
        raise


def autocast(device: torch.device, precision: str):
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()
