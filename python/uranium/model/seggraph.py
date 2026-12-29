import contextlib
import dataclasses
import gc
import os
import time
import weakref
from functools import partial

import torch
import torch.nn as nn

from uranium.device import TRAIN_COMPILE, encoder_compile_scope, train_parts
from uranium.env import env_choice
from uranium.feat import N_MAX
from uranium.kernels.attention import tc_on
from uranium.kernels.belief import tc_on as belief_tc_on
from uranium.model.belief import BELIEF_BATCH, Belief, BeliefTarget, belief_batch
from uranium.kernels.feed import DROP_MASK, MODES
from uranium.kernels.rows import write_rows
from uranium.model.core import State, pos_gather
from uranium.model.encoder import entity_split, stem_pad
from uranium.model.rollout import plain_chunks
from uranium.model.wgrad import KEEP_LINEAR, WGRAD_BATCH, WGRAD_SEGMENTS, CoreOutputs, GradStore, keep_linear, wgrad_batch, wgrad_segments

_RUNNERS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
HOST_STATE = "URANIUM_TRAIN_GRAPH_HOST_STATE"
BF16_WEIGHTS = "URANIUM_TRAIN_BF16_WEIGHTS"
COPY_AHEAD = "URANIUM_TRAIN_COPY_AHEAD"
GRAPH_TRIM = "URANIUM_TRAIN_GRAPH_TRIM"
AHEAD_SEGMENTS = 1
_MADE = {"graphs": 0}


def bf16_weights() -> bool:
    return env_choice(BF16_WEIGHTS, ("off", "on"), "off") == "on"


def copy_ahead() -> bool:
    return env_choice(COPY_AHEAD, ("off", "on"), "off") == "on"


def graph_trim() -> bool:
    return env_choice(GRAPH_TRIM, ("off", "on"), "off") == "on"


def graphs_made() -> int:
    return _MADE["graphs"]


def _count_graph() -> None:
    _MADE["graphs"] += 1


def trim(device: torch.device, before: int) -> dict | None:
    made = graphs_made() - before
    if not made or not graph_trim():
        return None
    held = torch.cuda.memory_reserved(device)
    t = time.perf_counter()
    torch.cuda.empty_cache()
    s = time.perf_counter() - t
    return {"graphs": made, "reserved_before_gib": held / 2**30, "reserved_after_gib": torch.cuda.memory_reserved(device) / 2**30, "s": s}


def built_with() -> tuple:
    return wgrad_batch(), entity_split(), tc_on(), belief_tc_on(), belief_batch(), pos_gather(), write_rows(), stem_pad(1), env_choice(DROP_MASK, MODES, "torch"), train_parts(), os.environ.get(TRAIN_COMPILE)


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
    from uranium.model.encoder import split_rows
    from uranium.model.stage1 import sub_acts, sub_target

    s1 = s0 + seg
    b = win.belief
    out = {"obs": win.obs_of(s0, s1), "labels": win.labels_of(s0, s1), "first": win.first[:, s0:s1], "unknown": win.unknown[:, s0:s1],
           "tgt": sub_target(win.tgt, s0, s1 + r), "acts": sub_acts(win.acts, s0, s1, r),
           "belief": BeliefTarget(b.idx[:, s0:s1], b.frac[:, s0:s1], b.mask[:, s0:s1]), "x_target": x_target[:, s0:s1 + r],
           "drop": drop[:, s0:s1], "counts": counts, "bel_count": bel_count}
    groups = entity_split()
    if groups and win.n_of is not None:
        out["split"] = split_rows(win.n_of(s0, s1), out["obs"].entity_mask.shape[1], groups, x_target.device)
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
        self.split, self.n_of = inp.get("split"), None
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
        self.own_draws = 0
        self.layout = None
        self.vec = None

    def load(self, flat: list) -> None:
        with torch.no_grad():
            torch._foreach_copy_(self.flat, [t.detach() for t in flat])

    def inputs(self) -> dict:
        return _unflat(self.spec, iter(self.flat))


class Bf16Weights:
    def __init__(self, model, params: list):
        many = {id(p) for p in (*model.wm.act.parameters(), model.belief.out_b, *(model.net.encoder.entity.parameters() if entity_split() else ()))}
        used = {id(p) for p in params} - many
        made: dict = {}
        self.slots, self.pairs = [], []
        for m in model.modules():
            names = ("weight", "bias") if isinstance(m, (nn.Linear, nn.Conv2d)) else ("out_w", "out_b") if isinstance(m, Belief) else ()
            for k in names:
                p = m._parameters.get(k)
                if p is None or id(p) not in used or p.dtype != torch.float32:
                    continue
                if id(p) not in made:
                    made[id(p)] = torch.empty_like(p, dtype=torch.bfloat16).requires_grad_()
                    made[id(p)].full = p
                    self.pairs.append((p, made[id(p)]))
                self.slots.append((m, k, p, made[id(p)]))

    @torch.no_grad()
    def load(self) -> None:
        torch._foreach_copy_([s for _, s in self.pairs], [p for p, _ in self.pairs])

    @contextlib.contextmanager
    def used(self):
        try:
            for m, k, _, s in self.slots:
                m._parameters[k] = s
            yield
        finally:
            for m, k, p, _ in self.slots:
                m._parameters[k] = p

    @torch.no_grad()
    def add_grads(self) -> None:
        for p, s in self.pairs:
            if s.grad is not None and p.grad is not None:
                p.grad.add_(s.grad)
            s.grad = None


class SegmentGraphs:
    def __init__(self, model, seg: int, weights, device: torch.device, late: bool = False, bf16: bool = False, keep: int = 0,
                 linear: bool = False):
        if linear and not (late and (keep or wgrad_batch())):
            raise RuntimeError(f"{KEEP_LINEAR}=on needs URANIUM_TRAIN_STATE_FORWARD=on and {WGRAD_BATCH}=on or {WGRAD_SEGMENTS} on (032-R19)")
        self.model, self.seg, self.weights, self.device, self.late, self.bf16 = model, seg, weights, device, late, bf16
        self.bel_batch = belief_batch() if weights.mix > 0 else 0
        if self.bel_batch and not late:
            raise RuntimeError(f"{BELIEF_BATCH} needs URANIUM_TRAIN_STATE_FORWARD=on (032-R19)")
        self.bel: dict = {}
        self.casts = None
        self.store = GradStore(keep) if keep else None
        self.keep_n = keep
        self.linear = linear
        self.made_with = built_with()
        self.copier = torch.cuda.Stream(device) if copy_ahead() else None
        self.outs = CoreOutputs() if linear else None
        self.outs_kept: list = []
        self.flush_graph = None
        self.grads: dict = {}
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

    @contextlib.contextmanager
    def _amp(self, amp: list):
        from uranium.model.stage1 import _autocast

        with _autocast(amp, False), contextlib.nullcontext() if self.casts is None else self.casts.used(), \
                contextlib.nullcontext() if self.store is None else self.store.used():
            yield

    def _fn(self, entry: _Entry):
        from uranium.model.stage1 import _segment

        inp = entry.inputs()
        win = _StaticWindow(inp["tgt"].valid.shape[0], self.seg, inp)
        return partial(_segment, self.model, win, inp["x_target"], inp["counts"], inp["bel_count"], inp["drop"], 0, self.seg, self.weights)

    def _feed(self, keys, make):
        if self.copier is None:
            for k in keys:
                yield k, make(k)
            return
        main = torch.cuda.current_stream(self.device)
        self.copier.wait_stream(main)
        main.wait_stream(self.copier)
        keys, ready, ran = list(keys), None, []
        for i, k in enumerate(keys):
            if ready is None:
                inp = make(k)
            else:
                inp, done = ready
                main.wait_event(done)
                flat: list = []
                _flat(inp, flat)
                for t in flat:
                    if t.is_cuda:
                        t.record_stream(main)
            yield k, inp
            del inp
            ran.append(main.record_event())
            if len(ran) > AHEAD_SEGMENTS:
                ran.pop(0).synchronize()
            if i + 1 < len(keys):
                with torch.cuda.stream(self.copier):
                    ready = make(keys[i + 1]), self.copier.record_event()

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

    def rounds_apart(self) -> bool:
        return bool(self.bf16 or self.keep_n or self.linear or entity_split() or self.bel_batch)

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

    def in_pool(self, fn):
        got = []
        self._side(lambda: got.append(fn()))
        gc.collect()
        return got[0]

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
            gc.collect()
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
                encoder_compile_scope(), contextlib.nullcontext() if self.outs is None else self.outs.recording():
            cache = {"gr": None} if self.bel_batch else None
            *_, g, h, n = fn(st["g"], st["h"], st["n"], cache=cache, state_only=True)
        return g.detach(), h.detach(), n.detach(), None if cache is None else cache["gr"]

    def _bel_buffers(self, gr) -> None:
        if self.bel:
            return
        rows, k = gr.shape[0], self.bel_batch
        nrep = self.model.belief.nrep
        self.bel = {"gr": torch.empty_like(gr), "grs": gr.new_empty((k * rows,) + tuple(gr.shape[1:])),
                    "s": nrep.new_empty(rows, nrep.shape[0]), "pick": torch.empty(rows, dtype=torch.bool, device=gr.device)}

    def _bel_draw(self, done: list, starts: list, amp: list) -> None:
        from uranium.model.stage1 import _autocast

        b, gen = self.bel, self._generator()
        rows, parts = b["gr"].shape[0], len(starts)
        got = b["s"].new_empty(parts * rows, b["s"].shape[1]), b["pick"].new_empty(parts * rows)

        def run():
            s, pick = self.model.belief.draw_batch(b["grs"][:parts * rows], parts, self.weights.mix, lambda i: gen.set_offset(starts[i]))
            got[0].copy_(s)
            got[1].copy_(pick)

        end = gen.get_offset()
        with _autocast(amp, False):
            self._side(run)
        gen.set_offset(end)
        done += zip(got[0].split(rows), got[1].split(rows))

    def _generator(self):
        return torch.cuda.default_generators[self.device.index if self.device.index is not None else torch.cuda.current_device()]

    def _capture_state(self, e: _Entry, amp: list) -> None:
        torch.cuda.empty_cache()
        fn = self._fn(e)
        st = self.state
        keep = [st[k].clone() for k in ("g", "h", "n")]
        gen = self._generator()
        start = gen.get_offset()

        def warm():
            gr = self._state_body(fn, amp)[3]
            if gr is not None:
                made.append((gr.shape, gr.dtype))

        made: list = []
        self._side(warm)
        e.own_draws = gen.get_offset() - start
        if made:
            self._bel_buffers(torch.empty(made[0][0], dtype=made[0][1], device=self.device))
        if self.outs is not None:
            self.outs.allocate()
        start = gen.get_offset()
        self._side(lambda: self._forward_body(fn, amp))
        e.draws = gen.get_offset() - start
        if self.allowed is None:
            self._warm_backward(fn, amp)
            gc.collect()
            self.allowed = self._live()
        self._check_pool()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
            g, h, n, gr = self._state_body(fn, amp)
            with torch.no_grad():
                st["g"].copy_(g)
                st["h"].copy_(h)
                st["n"].copy_(n)
                if gr is not None:
                    self.bel["gr"].copy_(gr)
            if self.outs is not None:
                self.outs.write()
        del g, h, n, gr
        with torch.no_grad():
            for k, t in zip(("g", "h", "n"), keep):
                st[k].copy_(t)
        e.fwd = graph
        self.captures += 1
        _count_graph()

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
            gc.collect()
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
        _count_graph()

    def _backward_body(self, fn, amp: list, sink=None) -> None:
        st = self.state
        gb, hb = st["gb"], st["hb"]
        with torch.enable_grad(), plain_chunks(), self._amp(amp), encoder_compile_scope(), \
                contextlib.nullcontext() if self.outs is None else self.outs.using():
            loss, parts, _, go, ho, _ = fn(gb, hb, st["nb"], cache={k: self.bel[k] for k in ("s", "pick")} if self.bel_batch else None)
        if sink is not None:
            sink({"loss": loss.detach(), **parts})
        del parts
        torch.autograd.backward([loss, go, ho], [None, st["dg"], st["dh"]])
        if self.casts is not None:
            self.casts.add_grads()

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
        if self.store is not None and self.store.slots is None:
            self.store.allocate(self.device)
        self._check_pool()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
            with torch.no_grad():
                st["gb"].grad.zero_()
                st["hb"].grad.zero_()
            if self.store is not None:
                self.store.clear()
            self._backward_body(fn, amp, sink)
            with torch.no_grad():
                st["dg"].copy_(st["gb"].grad)
                st["dh"].copy_(st["hb"].grad)
        with torch.no_grad():
            st["dg"].copy_(keep[0])
            st["dh"].copy_(keep[1])
        e.bwd = graph
        self.captures += 1
        _count_graph()

    def _flush(self) -> None:
        if self.flush_graph is None:
            self._side(lambda: self.store.flush(self.grads))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
                self.store.flush(self.grads, self.keep_n)
            self.flush_graph = graph
            _count_graph()
        else:
            self.flush_graph.replay()
        self.store.held = 0

    def forward(self, win, state: State, x_target, counts: dict, bel_count, drop, amp: list, cut: int = 0, clip=None):
        t, seg = win.steps, self.seg
        r = self.model.wm.cfg.reach()
        dev = self.device
        self.check_params()
        if self.bf16:
            if ("cuda", True, torch.bfloat16) not in amp:
                raise RuntimeError(f"{BF16_WEIGHTS}=on needs bf16 autocast (032-R8)")
            if self.casts is None:
                self.casts = Bf16Weights(self.model, self.params)
            self.casts.load()
        self._buffers(state)
        st = self.state
        with torch.no_grad():
            st["g"].copy_(state.g)
            st["h"].copy_(state.h)
            st["n"].copy_(state.n)
            if self.acc is not None:
                torch._foreach_zero_(list(self.acc.values()))
        saved, bel, starts = [], [], []
        for s0, inp in self._feed(range(0, t, seg), lambda s: segment_inputs(win, x_target, counts, bel_count, drop, s, seg, r)):
            e = self._entry(inp)
            del inp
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
                if self.bel_batch:
                    rows = self.bel["gr"].shape[0]
                    with torch.no_grad():
                        self.bel["grs"][len(starts) * rows:(len(starts) + 1) * rows].copy_(self.bel["gr"])
                    starts.append(start + e.own_draws)
                    if len(starts) == self.bel_batch:
                        self._bel_draw(bel, starts, amp)
                        starts = []
                if self.outs is not None:
                    i = len(saved) - 1
                    if i == len(self.outs_kept):
                        self.outs_kept.append(self.outs.save(None))
                    else:
                        self.outs.save(self.outs_kept[i])
                continue
            if e.fwd is None:
                fresh = self.acc is None
                self._capture_forward(e, amp)
                if fresh:
                    torch._foreach_zero_(list(self.acc.values()))
                torch.cuda.set_rng_state(rng, dev)
            e.fwd.replay()
        if starts:
            self._bel_draw(bel, starts, amp)
        total = None if self.late else self.acc["loss"].clone()
        parts = None if self.late else {k: v.clone() for k, v in self.acc.items() if k != "loss"}
        out = State(st["g"].clone(), st["h"].clone(), st["h"].new_empty(0), st["h"].new_empty(0), st["n"].clone())
        return total, parts, out, partial(self.backward, win, x_target, counts, bel_count, drop, saved, amp, cut, clip, bel)

    def _keep(self, i: int) -> tuple:
        st = self.state
        if env_choice(HOST_STATE, ("on", "off"), "on") == "off":
            return st["g"].clone(), st["h"].clone(), st["n"].clone()
        if i == len(self.host):
            self.host.append(tuple(torch.empty(st[k].shape, dtype=st[k].dtype, pin_memory=True) for k in ("g", "h", "n")))
        out = self.host[i]
        if self.copier is None:
            for t, k in zip(out, ("g", "h", "n")):
                t.copy_(st[k], non_blocking=True)
            return out
        held = [st[k].clone() for k in ("g", "h", "n")]
        self.copier.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.copier):
            for t, c in zip(out, held):
                t.copy_(c, non_blocking=True)
                c.record_stream(self.copier)
        return out

    def backward(self, win, x_target, counts: dict, bel_count, drop, saved: list, amp: list, cut: int = 0, clip=None, bel: list | None = None):
        from uranium.model.stage1 import cut_at

        seg, dev = self.seg, self.device
        r = self.model.wm.cfg.reach()
        st = self.state
        for p, b in zip(self.params, self.gbuf):
            p.grad = b
        self.grads = dict(zip(self.params, self.gbuf))
        if self.store is not None:
            self.store.held = 0
        with torch.no_grad():
            torch._foreach_zero_(self.gbuf + [st["dg"], st["dh"]])
        got = []

        def make(i: int) -> dict:
            s0, *held, _ = saved[i]
            if self.copier is not None:
                held = [v.to(dev, non_blocking=True) for v in held]
            return {"inputs": segment_inputs(win, x_target, counts, bel_count, drop, s0, seg, r), "state": dict(zip(("g", "h", "n"), held))}

        with torch.random.fork_rng(devices=[dev]):
            for i, inp in self._feed(range(len(saved) - 1, -1, -1), make):
                s0, *_, rng = saved[i]
                g, h, n = (inp["state"][k] for k in ("g", "h", "n"))
                e = self._entry(inp["inputs"])
                del inp
                with torch.no_grad():
                    st["gb"].copy_(g, non_blocking=True)
                    st["hb"].copy_(h, non_blocking=True)
                    st["nb"].copy_(n, non_blocking=True)
                if self.outs is not None:
                    self.outs.load(self.outs_kept[i])
                if self.bel_batch:
                    with torch.no_grad():
                        self.bel["s"].copy_(bel[i][0])
                        self.bel["pick"].copy_(bel[i][1])
                if e.bwd is None:
                    self._capture_backward(e, amp)
                torch.cuda.set_rng_state(rng, dev)
                if self.late:
                    gen = self._generator()
                    start = gen.get_offset()
                    e.bwd.replay()
                    want = e.own_draws if self.bel_batch else e.draws
                    if gen.get_offset() - start != want:
                        raise RuntimeError(f"segment {s0}: the recompute drew {gen.get_offset() - start} random offsets, the state forward counted {want} (032-R19)")
                    got.append((e.layout, e.vec.clone()))
                else:
                    e.bwd.replay()
                if self.store is not None and self.store.push():
                    self._flush()
                if cut_at(s0, cut):
                    with torch.no_grad():
                        st["dg"].zero_()
                        if clip is not None:
                            clip.inplace(st["dh"])
            if self.store is not None and self.store.held:
                self.store.flush(self.grads)
                self.store.held = 0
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


def current(model) -> SegmentGraphs | None:
    return _RUNNERS.get(model)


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

    late, bf16, keep, linear = state_forward(), bf16_weights(), wgrad_segments(), keep_linear()
    r = _RUNNERS.get(model)
    if r is None or r.seg != seg or r.weights != weights or r.late != late or r.bf16 != bf16 or r.keep_n != keep or r.linear != linear or r.made_with != built_with() or (r.copier is not None) != copy_ahead():
        r = _RUNNERS[model] = SegmentGraphs(model, seg, weights, device, late, bf16, keep, linear)
    return r
