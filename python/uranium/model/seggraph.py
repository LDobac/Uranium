import dataclasses
import gc
import weakref
from functools import partial

import torch

from uranium.device import encoder_compile_scope
from uranium.env import env_choice
from uranium.feat import N_MAX
from uranium.model.belief import BeliefTarget
from uranium.model.core import State
from uranium.model.rollout import plain_chunks

_RUNNERS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
HOST_STATE = "URANIUM_TRAIN_GRAPH_HOST_STATE"


def _pack_nothing(t):
    return None


def _unpack_nothing(x):
    raise RuntimeError("segment graph forward keeps no activations")


def _flat(x, out: list):
    if isinstance(x, torch.Tensor):
        out.append(x)
        return ("T",)
    if dataclasses.is_dataclass(x):
        return ("D", type(x), [(f.name, _flat(getattr(x, f.name), out)) for f in dataclasses.fields(x)])
    if isinstance(x, dict):
        return ("M", [(k, _flat(v, out)) for k, v in x.items()])
    return ("C", x)


def _unflat(spec, it):
    kind = spec[0]
    if kind == "T":
        return next(it)
    if kind == "D":
        return spec[1](**{k: _unflat(s, it) for k, s in spec[2]})
    if kind == "M":
        return {k: _unflat(s, it) for k, s in spec[1]}
    return spec[1]


def _key(spec, flat: list) -> tuple:
    return (repr(spec), tuple((tuple(t.shape), t.dtype) for t in flat))


def segment_inputs(win, x_target, counts: dict, bel_count, drop, s0: int, seg: int, r: int) -> dict:
    from uranium.model.stage1 import sub_acts, sub_target

    s1 = s0 + seg
    b = win.belief
    out = {"obs": win.obs_of(s0, s1), "labels": win.labels_of(s0, s1), "first": win.first[:, s0:s1], "unknown": win.unknown[:, s0:s1],
           "tgt": sub_target(win.tgt, s0, s1 + r), "acts": sub_acts(win.acts, s0, s1, r),
           "belief": BeliefTarget(b.idx[:, s0:s1], b.frac[:, s0:s1], b.mask[:, s0:s1]), "x_target": x_target[:, s0:s1 + r],
           "drop": drop[:, s0:s1], "counts": counts, "bel_count": bel_count}
    if win.extra is not None:
        static = getattr(win.extra, "static", None)
        if static is None:
            raise RuntimeError("the window's extra loss has no fixed-shape segment inputs (inputs, static): it cannot run in a segment graph (032-R19)")
        out["extra"] = win.extra.inputs(s0, s1)
        out["extra_static"] = static
    return out


class _StaticWindow:
    def __init__(self, lanes: int, seg: int, inp: dict):
        self.lanes, self.steps = lanes, seg
        self._obs, self._labels = inp["obs"], inp["labels"]
        self.first, self.unknown, self.tgt, self.acts, self.belief = inp["first"], inp["unknown"], inp["tgt"], inp["acts"], inp["belief"]
        self.extra = inp["extra_static"](inp["extra"]) if "extra" in inp else None

    def obs_of(self, a: int, b: int):
        return self._obs

    def labels_of(self, a: int, b: int):
        return self._labels


def _view(shared: dict, i: int, t: torch.Tensor, scale: int) -> torch.Tensor:
    k = (i, t.dtype)
    store = shared.get(k)
    if store is None:
        store = shared[k] = torch.empty(t.numel(), dtype=t.dtype, device=t.device)
    elif store.numel() < t.numel():
        store = shared[k] = torch.empty(t.numel() * scale, dtype=t.dtype, device=t.device)
    return store[:t.numel()].view(t.shape)


class _Entry:
    def __init__(self, spec, flat: list, shared: dict, n: int):
        self.spec = spec
        scale = max(1, -(-N_MAX // max(1, n)))
        self.flat = [_view(shared, i, t, scale) for i, t in enumerate(flat)]
        with torch.no_grad():
            torch._foreach_copy_(self.flat, [t.detach() for t in flat])
        self.fwd = None
        self.bwd = None
        self.draws = 0
        self.layout = None
        self.vec = None

    def load(self, flat: list) -> None:
        with torch.no_grad():
            torch._foreach_copy_(self.flat, [t.detach() for t in flat])

    def inputs(self) -> dict:
        return _unflat(self.spec, iter(self.flat))


class SegmentGraphs:
    def __init__(self, model, seg: int, weights, device: torch.device, late: bool = False):
        self.model, self.seg, self.weights, self.device, self.late = model, seg, weights, device, late
        model.net.core.dense_writes = True
        self.mempool = torch.cuda.MemPool()
        self.pool = self.mempool.id
        self.stream = torch.cuda.Stream(device)
        self.allowed = None
        self.entries: dict = {}
        self.shared: dict = {}
        self.params = None
        self.gbuf: list = []
        self.state = None
        self.acc = None
        self.captures = 0
        self.trainable: list = []
        self.host: list = []

    def _amp(self, amp: list):
        from uranium.model.stage1 import _autocast

        return _autocast(amp, False)

    def _fn(self, entry: _Entry):
        from uranium.model.stage1 import _segment

        inp = entry.inputs()
        win = _StaticWindow(inp["tgt"].valid.shape[0], self.seg, inp)
        return partial(_segment, self.model, win, inp["x_target"], inp["counts"], inp["bel_count"], inp["drop"], 0, self.seg, self.weights)

    def _entry(self, inp: dict) -> _Entry:
        flat: list = []
        spec = _flat(inp, flat)
        key = _key(spec, flat)
        e = self.entries.get(key)
        if e is None:
            e = self.entries[key] = _Entry(spec, flat, self.shared, inp["obs"].entity_mask.shape[1])
        else:
            e.load(flat)
        return e

    def _buffers(self, state: State) -> None:
        if self.state is None:
            g, h, n = state.g.detach(), state.h.detach(), state.n.detach()
            self.state = {"g": g.clone(), "h": h.clone(), "n": n.clone(), "gb": g.clone().requires_grad_(), "hb": h.clone().requires_grad_(),
                          "nb": n.clone(), "dg": torch.zeros_like(g), "dh": torch.zeros_like(h)}
            self.state["gb"].grad = torch.zeros_like(g)
            self.state["hb"].grad = torch.zeros_like(h)

    def ready(self) -> bool:
        return self.params is not None

    def learn_params(self, params, extra=()) -> None:
        params = list(params)
        keep = {id(p) for p in extra}
        self.params = [p for p in params if p.grad is not None or id(p) in keep]
        self.gbuf = [torch.zeros_like(p) for p in self.params]
        self.trainable = [id(p) for p in params if p.requires_grad]

    def check_params(self) -> None:
        now = [id(p) for p in self.model.parameters() if p.requires_grad]
        if now != self.trainable:
            raise RuntimeError("trainable parameters changed after the graphs learned them: graphs would drop or miss gradients (032-R19); "
                               "release the graphs (seggraph.release) before changing requires_grad")

    def _side(self, fn) -> None:
        s = self.stream
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.cuda.use_mem_pool(self.mempool, self.device):
            fn()
        torch.cuda.current_stream(self.device).wait_stream(s)

    def _live(self) -> set:
        self.stream.synchronize()
        out = set()
        for seg in self.mempool.snapshot():
            a = seg["address"]
            for b in seg["blocks"]:
                if b["state"] != "inactive":
                    out.add((a, b["size"]))
                a += b["size"]
        return out

    def _check_pool(self) -> None:
        extra = self._live() - self.allowed
        if extra:
            raise RuntimeError(f"graph warmup left {len(extra)} live blocks ({sum(s for _, s in extra)} bytes) in the graph pool")

    def _warm_backward(self, fn, amp: list, sink=None) -> None:
        held = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        try:
            self._side(lambda: self._backward_body(fn, amp, sink))
        finally:
            for p, gr in zip(self.params, held):
                p.grad = gr

    def _forward_body(self, fn, amp: list):
        st = self.state
        with torch.enable_grad(), plain_chunks(), torch.autograd.graph.saved_tensors_hooks(_pack_nothing, _unpack_nothing), self._amp(amp), \
                encoder_compile_scope():
            loss, parts, _, g, h, n = fn(st["g"], st["h"], st["n"])
        return loss.detach(), {k: v.detach() for k, v in parts.items()}, g.detach(), h.detach(), n.detach()

    def _state_body(self, fn, amp: list):
        st = self.state
        with torch.enable_grad(), plain_chunks(), torch.autograd.graph.saved_tensors_hooks(_pack_nothing, _unpack_nothing), self._amp(amp), \
                encoder_compile_scope():
            *_, g, h, n = fn(st["g"], st["h"], st["n"], state_only=True)
        return g.detach(), h.detach(), n.detach()

    def _generator(self):
        return torch.cuda.default_generators[self.device.index if self.device.index is not None else torch.cuda.current_device()]

    def _capture_state(self, e: _Entry, amp: list) -> None:
        torch.cuda.empty_cache()
        fn = self._fn(e)
        st = self.state
        keep = [st[k].clone() for k in ("g", "h", "n")]
        self._side(lambda: self._state_body(fn, amp))
        gen = self._generator()
        start = gen.get_offset()
        self._side(lambda: self._forward_body(fn, amp))
        e.draws = gen.get_offset() - start
        if self.allowed is None:
            self._warm_backward(fn, amp)
            self.allowed = self._live()
        self._check_pool()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
            g, h, n = self._state_body(fn, amp)
            with torch.no_grad():
                st["g"].copy_(g)
                st["h"].copy_(h)
                st["n"].copy_(n)
        del g, h, n
        with torch.no_grad():
            for k, t in zip(("g", "h", "n"), keep):
                st[k].copy_(t)
        e.fwd = graph
        self.captures += 1

    def _capture_forward(self, e: _Entry, amp: list) -> None:
        torch.cuda.empty_cache()
        fn = self._fn(e)
        st = self.state
        keep = [st[k].clone() for k in ("g", "h", "n")]
        if self.acc is None:
            loss, parts, *_ = self._forward_body(fn, amp)
            self.acc = {"loss": torch.zeros_like(loss, dtype=torch.float32), **{k: torch.zeros_like(v) for k, v in parts.items()}}
            for k, t in zip(("g", "h", "n"), keep):
                st[k].copy_(t)
        self._side(lambda: self._forward_body(fn, amp))
        if self.allowed is None:
            self._warm_backward(fn, amp)
            self.allowed = self._live()
        self._check_pool()
        with torch.no_grad():
            for k, t in zip(("g", "h", "n"), keep):
                st[k].copy_(t)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
            loss, parts, g, h, n = self._forward_body(fn, amp)
            with torch.no_grad():
                self.acc["loss"].add_(loss)
                for k, v in parts.items():
                    self.acc[k].add_(v)
                st["g"].copy_(g)
                st["h"].copy_(h)
                st["n"].copy_(n)
        del loss, parts, g, h, n
        e.fwd = graph
        self.captures += 1

    def _backward_body(self, fn, amp: list, sink=None) -> None:
        st = self.state
        gb, hb = st["gb"], st["hb"]
        with torch.enable_grad(), plain_chunks(), self._amp(amp), encoder_compile_scope():
            loss, parts, _, go, ho, _ = fn(gb, hb, st["nb"])
        if sink is not None:
            sink({"loss": loss.detach(), **parts})
        del parts
        torch.autograd.backward([loss, go, ho], [None, st["dg"], st["dh"]])

    def _capture_backward(self, e: _Entry, amp: list) -> None:
        torch.cuda.empty_cache()
        fn = self._fn(e)
        st = self.state
        keep = [st["dg"].clone(), st["dh"].clone()]
        sink = None
        if self.late:
            def learn(vals):
                e.layout = [(k, tuple(v.shape), v.numel()) for k, v in vals.items()]

            def sink(vals):
                with torch.no_grad():
                    torch.cat([v.float().reshape(-1) for v in vals.values()], out=e.vec)

            self._warm_backward(fn, amp, learn)
            e.vec = torch.empty(sum(n for *_, n in e.layout), dtype=torch.float32, device=self.device)
        else:
            self._warm_backward(fn, amp)
        self._check_pool()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
            with torch.no_grad():
                st["gb"].grad.zero_()
                st["hb"].grad.zero_()
            self._backward_body(fn, amp, sink)
            with torch.no_grad():
                st["dg"].copy_(st["gb"].grad)
                st["dh"].copy_(st["hb"].grad)
        with torch.no_grad():
            st["dg"].copy_(keep[0])
            st["dh"].copy_(keep[1])
        e.bwd = graph
        self.captures += 1

    def forward(self, win, state: State, x_target, counts: dict, bel_count, drop, amp: list, cut: int = 0, clip=None):
        t, seg = win.steps, self.seg
        r = self.model.wm.cfg.reach()
        dev = self.device
        self.check_params()
        self._buffers(state)
        st = self.state
        with torch.no_grad():
            st["g"].copy_(state.g)
            st["h"].copy_(state.h)
            st["n"].copy_(state.n)
            if self.acc is not None:
                torch._foreach_zero_(list(self.acc.values()))
        saved = []
        for s0 in range(0, t, seg):
            e = self._entry(segment_inputs(win, x_target, counts, bel_count, drop, s0, seg, r))
            rng = torch.cuda.get_rng_state(dev)
            saved.append((s0, *self._keep(len(saved)), rng))
            if self.late:
                if e.fwd is None:
                    self._capture_state(e, amp)
                    torch.cuda.set_rng_state(rng, dev)
                gen = self._generator()
                start = gen.get_offset()
                e.fwd.replay()
                gen.set_offset(start + e.draws)
                continue
            if e.fwd is None:
                fresh = self.acc is None
                self._capture_forward(e, amp)
                if fresh:
                    torch._foreach_zero_(list(self.acc.values()))
                torch.cuda.set_rng_state(rng, dev)
            e.fwd.replay()
        total = None if self.late else self.acc["loss"].clone()
        parts = None if self.late else {k: v.clone() for k, v in self.acc.items() if k != "loss"}
        out = State(st["g"].clone(), st["h"].clone(), st["h"].new_empty(0), st["h"].new_empty(0), st["n"].clone())
        return total, parts, out, partial(self.backward, win, x_target, counts, bel_count, drop, saved, amp, cut, clip)

    def _keep(self, i: int) -> tuple:
        st = self.state
        if env_choice(HOST_STATE, ("on", "off"), "on") == "off":
            return st["g"].clone(), st["h"].clone(), st["n"].clone()
        if i == len(self.host):
            self.host.append(tuple(torch.empty(st[k].shape, dtype=st[k].dtype, pin_memory=True) for k in ("g", "h", "n")))
        out = self.host[i]
        for t, k in zip(out, ("g", "h", "n")):
            t.copy_(st[k], non_blocking=True)
        return out

    def backward(self, win, x_target, counts: dict, bel_count, drop, saved: list, amp: list, cut: int = 0, clip=None):
        from uranium.model.stage1 import cut_at

        seg, dev = self.seg, self.device
        r = self.model.wm.cfg.reach()
        st = self.state
        for p, b in zip(self.params, self.gbuf):
            p.grad = b
        with torch.no_grad():
            torch._foreach_zero_(self.gbuf + [st["dg"], st["dh"]])
        got = []
        with torch.random.fork_rng(devices=[dev]):
            for s0, g, h, n, rng in reversed(saved):
                e = self._entry(segment_inputs(win, x_target, counts, bel_count, drop, s0, seg, r))
                with torch.no_grad():
                    st["gb"].copy_(g, non_blocking=True)
                    st["hb"].copy_(h, non_blocking=True)
                    st["nb"].copy_(n, non_blocking=True)
                if e.bwd is None:
                    self._capture_backward(e, amp)
                torch.cuda.set_rng_state(rng, dev)
                if self.late:
                    gen = self._generator()
                    start = gen.get_offset()
                    e.bwd.replay()
                    if gen.get_offset() - start != e.draws:
                        raise RuntimeError(f"segment {s0}: the recompute drew {gen.get_offset() - start} random offsets, the state forward skipped {e.draws} (032-R19)")
                    got.append((e.layout, e.vec.clone()))
                else:
                    e.bwd.replay()
                if cut_at(s0, cut):
                    with torch.no_grad():
                        st["dg"].zero_()
                        if clip is not None:
                            clip.inplace(st["dh"])
        return _totals(got[::-1]) if self.late else None


def _totals(got: list) -> tuple:
    vals: dict = {}
    host = torch.cat([v for _, v in got]).cpu()
    at = 0
    for layout, _ in got:
        for k, shape, n in layout:
            v = host[at:at + n].view(shape)
            vals[k] = vals[k] + v if k in vals else v
            at += n
    return vals.pop("loss"), vals


def release(model) -> bool:
    r = _RUNNERS.pop(model, None)
    if r is None:
        return False
    for p in r.params or []:
        p.grad = None
    del r
    gc.collect()
    torch.cuda.empty_cache()
    return True


def runner(model, seg: int, weights, device: torch.device) -> SegmentGraphs:
    from uranium.model.stage1 import state_forward

    late = state_forward()
    r = _RUNNERS.get(model)
    if r is None or r.seg != seg or r.weights != weights or r.late != late:
        r = _RUNNERS[model] = SegmentGraphs(model, seg, weights, device, late)
    return r
