import http.client
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from uranium.ladder import port, schema

MAX_BODY = 64 << 20
RETRIES = 2
RETRY_PAUSE = 5.0
TIMEOUT = 30.0
LOOPBACK = ("127.0.0.1", "localhost", "::1")
UNAUTHORIZED = "SC:R local API answered HTTP 401 (unauthorized): client logged out or its Battle.net session was lost; log in again (043-R9)"


class LadderError(RuntimeError):
    pass


NET_ERRORS = (OSError, LadderError, ValueError, http.client.HTTPException)


class FetchError(Exception):
    def __init__(self, kind: str, detail):
        super().__init__(kind, detail)
        self.kind = kind
        self.detail = detail

    def __str__(self) -> str:
        if self.kind == "status":
            return f"http {self.detail}"
        return f"{self.kind}: {self.detail}"


class Limiter:
    def __init__(self, rps: float, clock=time.monotonic, sleep=time.sleep):
        self.interval = 1.0 / rps
        self.next: float | None = None
        self.sent: list[float] = []
        self.clock = clock
        self.sleep = sleep

    def reserve(self, now: float) -> float:
        at = self.next if self.next is not None and self.next > now else now
        self.next = at + self.interval
        return at - now

    def wait(self) -> None:
        d = self.reserve(self.clock())
        if d > 0:
            self.sleep(d)
        now = self.clock()
        while self.sent and now - self.sent[-1] < self.interval:
            self.sleep(self.interval - (now - self.sent[-1]))
            now = self.clock()
        self.sent.append(now)
        self.next = now + self.interval

    def stats(self) -> "RateStats":
        return RateStats.of(self.sent)


@dataclass
class RateStats:
    requests: int
    min_gap: float | None
    max_per_second: int

    @classmethod
    def of(cls, sent: list[float]) -> "RateStats":
        gaps = [max(0.0, b - a) for a, b in zip(sent, sent[1:])]
        best, lo = 0, 0
        for hi in range(len(sent)):
            while sent[hi] - sent[lo] >= 1.0:
                lo += 1
            best = max(best, hi - lo + 1)
        return cls(len(sent), min(gaps) if gaps else None, best)

    def within(self, rps: float) -> bool:
        gap_ok = self.min_gap is None or self.min_gap >= 0.95 / rps
        return gap_ok and self.max_per_second <= max(1, math.ceil(rps))

    def line(self, rps: float) -> str:
        gap = "-" if self.min_gap is None else f"{self.min_gap:.3f} s"
        verdict = "within" if self.within(rps) else "OVER"
        return f"requests: {self.requests} paced, min gap {gap}, max {self.max_per_second} in any 1 s, limit {rps} req/s: {verdict} (043-R4, 043-AC4)"


@dataclass
class Reply:
    status: int
    header_names: list[str]
    body: bytes


class _PacedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, limiter: Limiter):
        self.limiter = limiter

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            self.limiter.wait()
        return new


def _read(resp) -> bytes:
    body = resp.read(MAX_BODY + 1)
    if len(body) > MAX_BODY:
        raise LadderError(f"body over {MAX_BODY} bytes")
    return body


class Http:
    def __init__(self, rps: float):
        self.rps = rps
        self.limiter = Limiter(rps)
        self.opener = urllib.request.build_opener(_PacedRedirect(self.limiter))
        self.local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _PacedRedirect(self.limiter))

    @staticmethod
    def is_local(url: str) -> bool:
        return (urllib.parse.urlsplit(url).hostname or "") in LOOPBACK

    def _opener_for(self, url: str):
        return self.local_opener if self.is_local(url) else self.opener

    def rate_stats(self) -> RateStats:
        return self.limiter.stats()

    def report(self) -> None:
        s = self.limiter.stats()
        if s.requests > 0:
            print(s.line(self.rps), flush=True)

    def get(self, url: str) -> Reply:
        self.limiter.wait()
        req = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
        try:
            with self._opener_for(url).open(req, timeout=TIMEOUT) as resp:
                return Reply(resp.status, list(resp.headers.keys()), _read(resp))
        except urllib.error.HTTPError as e:
            with e:
                return Reply(e.code, list(e.headers.keys()) if e.headers else [], _read(e))

    def get_ok(self, url: str) -> bytes:
        attempt = 0
        while True:
            try:
                r = self.get(url)
            except NET_ERRORS as e:
                r, err = None, FetchError("net", _net_reason(e))
            if r is not None:
                if r.status == 401 and self.is_local(url):
                    raise LadderError(UNAUTHORIZED)
                if r.status == 200 and not is_internal_error(r.body):
                    return r.body
                if r.status == 200:
                    err = FetchError("net", "Internal error body")
                elif r.status < 500:
                    raise FetchError("status", r.status)
                else:
                    err = FetchError("status", r.status)
            if attempt == RETRIES:
                raise err
            attempt += 1
            time.sleep(RETRY_PAUSE * attempt)


def _net_reason(e: Exception) -> str:
    if isinstance(e, urllib.error.URLError):
        return f"{type(e.reason).__name__ if isinstance(e.reason, BaseException) else 'URLError'}: {e.reason}"
    return f"{type(e).__name__}: {e}"


def is_internal_error(body: bytes) -> bool:
    return len(body) < 256 and "Internal error" in body.decode("utf-8", errors="replace")


def fix_lone_surrogates(text: str) -> str:
    def esc(i: int) -> int | None:
        if text[i:i + 2] != "\\u":
            return None
        h = text[i + 2:i + 6]
        if len(h) != 4 or any(c not in "0123456789abcdefABCDEF" for c in h):
            return None
        return int(h, 16)

    def hi(u):
        return u is not None and 0xD800 <= u < 0xDC00

    def lo(u):
        return u is not None and 0xDC00 <= u < 0xE000

    out = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "\\":
            u = esc(i)
            if u is not None:
                if hi(u) and lo(esc(i + 6)):
                    out.append(text[i:i + 12])
                    i += 12
                    continue
                if hi(u) or lo(u):
                    out.append("\\ufffd")
                    i += 6
                    continue
            out.append(text[i:i + 2])
            i += 2
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def parse_json(body: bytes):
    try:
        return json.loads(fix_lone_surrogates(body.decode("utf-8", errors="replace")))
    except json.JSONDecodeError as e:
        raise FetchError("schema", f"invalid JSON at line {e.lineno} column {e.colno}") from None


class Api:
    def __init__(self, base: str):
        self.base = base

    @classmethod
    def connect(cls, http: Http, api_port: int | None) -> "Api":
        ports = [api_port] if api_port is not None else port.candidates()
        unauthorized = False
        for p in ports:
            for prefix in schema.PATH_PREFIXES:
                base = f"http://127.0.0.1:{p}{prefix}"
                try:
                    r = http.get(base + schema.LEADERBOARD_LIST)
                except NET_ERRORS as e:
                    print(f"api: port {p}, prefix {prefix!r} -> {_net_reason(e)}", flush=True)
                    continue
                if r.status == 200:
                    try:
                        json.loads(r.body)
                    except ValueError:
                        pass
                    else:
                        print(f"api: port {p}, prefix {prefix!r}", flush=True)
                        return cls(base)
                print(f"api: port {p}, prefix {prefix!r} -> HTTP {r.status}", flush=True)
                unauthorized |= r.status == 401
        if unauthorized:
            raise LadderError(f"{UNAUTHORIZED} (ports tried: {ports})")
        raise LadderError(f"no candidate port answered {schema.LEADERBOARD_LIST} with JSON (ports tried: {ports})")

    def url(self, path: str) -> str:
        return self.base + path

    def json(self, http: Http, path: str, parse):
        v = parse_json(http.get_ok(self.url(path)))
        try:
            return parse(v)
        except schema.SchemaError as e:
            raise FetchError("schema", str(e)) from None
