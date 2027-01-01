import base64
import json
import socket
import socketserver
import threading
from dataclasses import asdict, fields

from uranium import decisions
from uranium.agent.policies import PolicySpec, Router

SPEC_TYPES = {"kind": str, "build": str, "seed": int, "name": str, "surrender": bool, "sampling": str, "branch": str}

MAX_LINE = 1 << 16
MAX_REPLY = 1 << 24


def spec_from(d: dict) -> PolicySpec:
    names = {f.name for f in fields(PolicySpec)}
    if not isinstance(d, dict):
        raise ValueError("spec must be an object")
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown spec fields: {sorted(unknown)}")
    for k, v in d.items():
        t = SPEC_TYPES[k]
        if not isinstance(v, t) or (t is int and isinstance(v, bool)):
            raise ValueError(f"spec field {k} must be {t.__name__}")
    spec = PolicySpec(**d)
    if spec.kind == "t0":
        from uranium import t0

        if spec.build not in t0.builds():
            raise ValueError(f"unknown T0 build {spec.build!r}")
    return spec


def blob_as(rows: list[dict], convert) -> list[dict]:
    return [{**r, decisions.BLOB_KEY: convert(r[decisions.BLOB_KEY])} if decisions.BLOB_KEY in r else r for r in rows]


def handle(router: Router, line: bytes) -> dict:
    try:
        req = json.loads(line)
        if not isinstance(req, dict):
            return {"ok": False, "error": "request must be a JSON object"}
        op = req.get("op")
        if op == "ping":
            return {"ok": True}
        if op == "route":
            spec = spec_from(req.get("spec", {}))
            if spec.kind not in router.policies:
                return {"ok": False, "error": f"policy {spec.kind!r} not served here"}
            router.route(int(req["game_id"]), int(req["index"]), spec)
            return {"ok": True}
        if op == "sessions":
            return {"ok": True, "sessions": router.sessions(int(req["game_id"]), bool(req.get("pop", True)))}
        if op == "results":
            pop = bool(req.get("pop", True))
            rows = router.results(int(req["game_id"]), pop)
            if not pop:
                return {"ok": True, "results": [{k: v for k, v in r.items() if k != decisions.BLOB_KEY} for r in rows]}
            return {"ok": True, "results": blob_as(rows, lambda b: base64.b64encode(b).decode("ascii"))}
        if op in ("load", "model"):
            model = router.policies.get("model")
            if model is None:
                return {"ok": False, "error": "no model served here"}
            if op == "load":
                ckpt = req.get("checkpoint")
                if not isinstance(ckpt, str) or not ckpt:
                    return {"ok": False, "error": "load needs a checkpoint path relative to the shared drive root"}
                from uranium.agent.model import relative_name

                return {"ok": True, "version": model.request_load(relative_name(ckpt))}
            return {"ok": True, "checkpoint": model.checkpoint, "version": model.version, "swaps": model.swaps, "batches": model.batches}
        return {"ok": False, "error": f"unknown op {op!r}"}
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


class Control:
    def __init__(self, router: Router, addr: str):
        host, port = addr.rsplit(":", 1)
        rt = router

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                while True:
                    line = self.rfile.readline(MAX_LINE)
                    if not line:
                        return
                    self.wfile.write((json.dumps(handle(rt, line)) + "\n").encode())
                    self.wfile.flush()

        class Srv(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.srv = Srv((host.strip("[]"), int(port)), Handler)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    @property
    def addr(self) -> str:
        h, p = self.srv.server_address[:2]
        return f"{h}:{p}"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


class Client:
    def __init__(self, addr: str, timeout_s: float = 10.0):
        host, port = addr.rsplit(":", 1)
        self.sock = socket.create_connection((host.strip("[]"), int(port)), timeout=timeout_s)
        self.rf = self.sock.makefile("rb")

    def call(self, req: dict) -> dict:
        self.sock.sendall((json.dumps(req) + "\n").encode())
        line = self.rf.readline(MAX_REPLY)
        if not line:
            raise ConnectionError("agent control closed")
        return json.loads(line)

    def route(self, game_id: int, index: int, spec: PolicySpec) -> None:
        d = asdict(spec)
        if not d["branch"]:
            del d["branch"]
        r = self.call({"op": "route", "game_id": game_id, "index": index, "spec": d})
        if not r.get("ok"):
            raise RuntimeError(f"route ({game_id}, {index}) rejected: {r.get('error')}")

    def sessions(self, game_id: int, pop: bool = True) -> int:
        r = self.call({"op": "sessions", "game_id": game_id, "pop": pop})
        if not r.get("ok"):
            raise RuntimeError(f"sessions ({game_id}) failed: {r.get('error')}")
        return int(r["sessions"])

    def results(self, game_id: int, pop: bool = True) -> list[dict]:
        r = self.call({"op": "results", "game_id": game_id, "pop": pop})
        if not r.get("ok"):
            raise RuntimeError(f"results ({game_id}) failed: {r.get('error')}")
        return blob_as(r["results"], base64.b64decode)

    def load(self, checkpoint: str) -> str:
        r = self.call({"op": "load", "checkpoint": checkpoint})
        if not r.get("ok"):
            raise RuntimeError(f"load {checkpoint} failed: {r.get('error')}")
        return str(r["version"])

    def model(self) -> dict:
        r = self.call({"op": "model"})
        if not r.get("ok"):
            raise RuntimeError(f"model query failed: {r.get('error')}")
        return r

    def close(self) -> None:
        self.rf.close()
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
