import json
from collections import Counter
from pathlib import Path

import numpy as np

from uranium.measure import eval_common as ec

WON, LOST, DRAW, TIME_LIMIT, INVALID = "won", "lost", "draw", "time_limit", "invalid"
RESULTS = (WON, LOST, DRAW, TIME_LIMIT, INVALID)
RACES = (("terran", "테란"), ("protoss", "프로토스"), ("zerg", "저그"))
MAPS = (("fighting_spirit", "투혼"), ("circuit_breaker", "서킷브레이커"))
STARTS = (("adjacent", "시작 위치 인접"), ("diagonal", "시작 위치 대각"))
BOTS = ("UAlbertaBot", "Steamhammer", "ZZZKBot", "Stardust", "Iron", "McRave")
BOT_LABEL = {"ZZZKBot": "ZZZKBot(단계 ④부터 학습에 안 쓴 봇, 따로 보고)"}
SEARCH = {"on": "탐색 켬", "off": "탐색 끔"}


def read_games(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("result") not in RESULTS:
            raise ValueError(f"{path}: result {g.get('result')!r} not in {RESULTS}")
        out.append(g)
    return out


def tally(games: list[dict]) -> dict:
    c = {r: 0 for r in RESULTS}
    for g in games:
        c[g["result"]] += 1
    c["n"] = c[WON] + c[LOST] + c[DRAW] + c[TIME_LIMIT]
    return c


def _rows(games: list[dict], by_race: bool) -> list[tuple[str, list[dict]]]:
    rows = [("전체", games)]
    for rk, rn in RACES:
        race_games = [g for g in games if str(g.get("race", "")).lower() == rk]
        if by_race:
            rows.append((rn, race_games))
        for mk, mn in MAPS:
            rows.append((f"{rn} × {mn}", [g for g in race_games if g.get("map") == mk]))
    for sk, sn in STARTS:
        rows.append((sn, [g for g in games if g.get("start") == sk]))
    for b in BOTS:
        rows.append((BOT_LABEL.get(b, b), [g for g in games if g.get("bot") == b]))
    return rows


def _cell(cur: dict, ref) -> dict:
    if ref is None or ref["n"] == 0 or cur["n"] == 0:
        return {"diff_pp": None, "p": None}
    return {"diff_pp": 100.0 * (cur[WON] / cur["n"] - ref[WON] / ref["n"]),
            "p": ec.fisher_p(cur[WON], cur["n"], ref[WON], ref["n"])}


def table_a(games: list[dict], refs: dict[str, object], *, by_race: bool = False) -> dict:
    ref_rows = {}
    for name, ref in refs.items():
        if isinstance(ref, list):
            ref_rows[name] = {label: tally(g) for label, g in _rows(ref, by_race)}
        elif isinstance(ref, dict):
            ref_rows[name] = {BOT_LABEL.get(k, k): {WON: int(w), "n": int(n)} for k, (w, n) in ref.items()}
        elif ref is not None:
            ref_rows[name] = {"전체": {WON: int(ref[0]), "n": int(ref[1])}}
        else:
            ref_rows[name] = {}
    rows = []
    for label, g in _rows(games, by_race):
        c = tally(g)
        lo, hi = ec.wilson(c[WON], c["n"])
        row = {"row": label, "won": c[WON], "n": c["n"], "rate": c[WON] / c["n"] if c["n"] else None, "wilson": [lo, hi]}
        for name in refs:
            row[name] = _cell(c, ref_rows[name].get(label))
        rows.append(row)
    tot = tally(games)
    return {"rows": rows, "refs": list(refs), "draw": tot[DRAW], "time_limit": tot[TIME_LIMIT], "invalid": tot[INVALID],
            "void": dict(sorted(Counter(g["void"] for g in games if g["result"] == INVALID and g.get("void")).items())),
            "unknown_start": sum(1 for g in games if g.get("start") not in dict(STARTS))}


def _pct(x):
    return "" if x is None else f"{100.0 * x:.1f}"


def _f(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def md_table_a(t: dict, title: str = "표 A. 공개 봇 300판") -> str:
    head = ["행", "이번 승/판(%)", "Wilson 95%"]
    for name in t["refs"]:
        head += [f"{name} 대비 차(%p)", "p"]
    lines = [title, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in t["rows"]:
        cells = [r["row"], f"{r['won']}/{r['n']}({_pct(r['rate'])})", f"{_pct(r['wilson'][0])}~{_pct(r['wilson'][1])}"]
        for name in t["refs"]:
            c = r[name]
            cells += [_f(c["diff_pp"], 1), _f(c["p"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"- 무효 {t['invalid']}, 무승부 {t['draw']}, 시간 상한 {t['time_limit']}, 시작 위치 모름 {t['unknown_start']}",
              *(["- 무효 이유: " + ", ".join(f"{why} {n}" for why, n in t["void"].items())] if t["void"] else []),
              "- 판 = 유효 판(무승부·시간 상한 포함, 무효 제외), T0 기준 63/236·Checkpoint 4 기록 50/293과 같은 분모"]
    return "\n".join(lines) + "\n"


def _span(d) -> str:
    lo, hi = _f(d.get("lo"), 4), _f(d.get("hi"), 4)
    return f"{lo}~{hi}" if lo and hi else ""


def _iv(d):
    if not isinstance(d, dict) or "value" not in d:
        return "", ""
    return _f(d["value"], 4), _span(d)


def _div(d):
    if not isinstance(d, dict) or "diff" not in d:
        return "", ""
    return _f(d["diff"], 4), _span(d)


def _num(x) -> dict:
    if isinstance(x, dict):
        return x
    return {"value": float("nan") if x is None else float(x)}


def _get(d, path):
    for k in path:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d


def _branch_rows(branch: dict, ref: dict | None) -> list[dict]:
    rows = []
    for kk, v in branch.items():
        if not kk.startswith("k"):
            continue
        for pair, e in v.items():
            if not isinstance(e, dict) or "sign_point" not in e:
                continue
            cells = [("㉮ sign_point", ("sign_point",)), ("Spearman", ("spearman",)), ("㉯ sign_alt_rate", ("sign_alt_rate",))]
            cells += [(f"㉯ {a}", ("sign_alt", a, "agree")) for a in e.get("sign_alt", {})]
            for name, path in cells:
                got = _get(e, path)
                cur = _num(None if got == {} else got)
                rg = _get(ref.get(kk, {}).get(pair, {}), path) if ref else {}
                r = {} if rg == {} else _num(rg)
                d = {}
                if r and np.isfinite(cur.get("value", np.nan)) and np.isfinite(r.get("value", np.nan)):
                    d = {"diff": float(cur["value"]) - float(r["value"])}
                rows.append({"metric": f"①-4·①-5 {kk} {pair} {name}", "cur": cur, "ref": r, "diff": d})
    return rows


def _leaves(d, prefix=()):
    if isinstance(d, dict) and "value" in d and "lo" in d:
        yield prefix, d
        return
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _leaves(v, prefix + (k,))


TABLE_B_ROWS = (("①-7", "①-7"), ("①-7.no_outcome", "①-7 승패 항 제외"), ("①-7.iron", "①-7 Iron 관점"),
                ("①-8", "①-8"), ("①-10", "①-10"), ("①-1·①-2·①-3", "①-1·①-2·①-3"),
                ("①-6", "①-6"), ("①-6.iron", "①-6 Iron 관점"), ("①-9", "①-9"), ("BC", "단계 ② BC 검증 NLL"),
                ("agree", "②-6 교사 일치율(행동 종류, 주)"), ("agree_full", "②-6 교사 일치율(전체 행동)"))


def table_b(cmp: dict, branch: dict | None = None, branch_ref: dict | None = None) -> list[dict]:
    rows = []
    for mid, label in TABLE_B_ROWS:
        cur, ref, diff = cmp["cur"].get(mid, {}), cmp["ref"].get(mid, {}), cmp["diff"].get(mid, {})
        for path, leaf in _leaves(cur):
            r, d = ref, diff
            for k in path:
                r = r.get(k, {}) if isinstance(r, dict) else {}
                d = d.get(k, {}) if isinstance(d, dict) else {}
            rows.append({"metric": " ".join((label,) + path), "cur": leaf, "ref": r, "diff": d})
    if branch:
        rows += _branch_rows(branch, branch_ref)
    return rows


def md_table_b(rows: list[dict], title: str = "표 B. 세계 모델·belief 지표(단계 ① 끝 대비, 시험 몫 전부)") -> str:
    lines = [title, "", "| 지표 | 이번 | 95% 구간 | 단계 ① 끝 | 차 | 차 95% 구간(짝) |", "|---|---|---|---|---|---|"]
    for r in rows:
        v, iv = _iv(r["cur"])
        rv, _ = _iv(r["ref"])
        dv, div = _div(r["diff"])
        lines.append(f"| {r['metric']} | {v} | {iv} | {rv} | {dv} | {div} |")
    return "\n".join(lines) + "\n"


TABLE_C = ("plan·판 구성", "seed 목록·시작 위치 규칙", "봇 버전", "시간 상한·무승부", "무효 규칙·항복", "T0 대 공개 봇 300판 승률")
TABLE_D = ("자동 규칙 결과(앵커 교체 등)", "다음 단계 시작 여부", "되돌릴 체크포인트")


def md_table_c(items: dict) -> str:
    lines = ["표 C. 실행기 조건 대조", "", "| 항목 | 옛 기록 | 새 실행기 | 같음 |", "|---|---|---|---|"]
    for k in TABLE_C:
        v = items.get(k, {})
        lines.append(f"| {k} | {v.get('old', '')} | {v.get('new', '')} | {v.get('same', '')} |")
    return "\n".join(lines) + "\n"


def md_table_d(items: dict) -> str:
    lines = ["표 D. 자동 규칙·진행", "", "| 항목 | 내용 |", "|---|---|"]
    for k in TABLE_D:
        lines.append(f"| {k} | {items.get(k, '')} |")
    return "\n".join(lines) + "\n"
