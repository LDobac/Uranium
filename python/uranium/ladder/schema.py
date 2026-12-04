from dataclasses import dataclass, field

PATH_PREFIXES = ("", "/web-api")
LEADERBOARD_LIST = "/v1/leaderboard"
GATEWAYS = "/v1/gateway"
LADDER_LINK_PREFIX = "MM-"
MAX_REAL_TIME = 0xFFFFFFFF
RESULT_WIN = "Win"
RESULT_LOSS = "Loss"
U32_MAX = 0xFFFFFFFF
U64_MAX = 0xFFFFFFFFFFFFFFFF


class SchemaError(ValueError):
    pass


def enc(s: str) -> str:
    keep = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.~"
    return "".join(chr(b) if b in keep else f"%{b:02X}" for b in s.encode("utf-8"))


def leaderboard_page(lb_id: int, offset: int, length: int) -> str:
    return f"/v1/leaderboard/{lb_id}?offset={offset}&length={length}"


def profile(toon: str, gateway: int) -> str:
    return f"/v2/aurora-profile-by-toon/{enc(toon)}/{gateway}?request_flags=scr_profile"


def match_info(link: str) -> str:
    return f"/v1/matchmaker-gameinfo-playerinfo/{enc(link)}"


def match_history(toon: str, gateway: str, gamemode: str, season: str) -> str:
    return f"/v1/matchmaker-gameinfo-by-toon/{enc(toon)}/{enc(gateway)}/{enc(gamemode)}/{enc(season)}"


def _obj(v, where: str) -> dict:
    if not isinstance(v, dict):
        raise SchemaError(f"{where}: expected an object")
    return v


def _field(o: dict, key: str, where: str):
    if key not in o:
        raise SchemaError(f"{where}: missing field `{key}`")
    return o[key]


def _str(v, where: str) -> str:
    if not isinstance(v, str):
        raise SchemaError(f"{where}: expected a string")
    return v


def _int(v, where: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise SchemaError(f"{where}: expected an integer in range")
    return v


def _u32(v, where: str) -> int:
    return _int(v, where, 0, U32_MAX)


def _u64(v, where: str) -> int:
    return _int(v, where, 0, U64_MAX)


def _i64(v, where: str) -> int:
    return _int(v, where, -(1 << 63), (1 << 63) - 1)


def _map(v, where: str) -> dict:
    return _obj(v, where)


def _list(v, where: str) -> list:
    if not isinstance(v, list):
        raise SchemaError(f"{where}: expected an array")
    return v


def as_str(v) -> str | None:
    return v if isinstance(v, str) else None


@dataclass
class LeaderboardMeta:
    id: int
    gamemode_id: int
    gateway_id: int
    season_id: int


@dataclass
class LeaderboardList:
    leaderboards: list[LeaderboardMeta]

    @classmethod
    def parse(cls, v) -> "LeaderboardList":
        o = _obj(v, "leaderboard list")
        lbs = _map(_field(o, "leaderboards", "leaderboard list"), "leaderboards")
        out = []
        for k in sorted(lbs):
            m = _obj(lbs[k], "leaderboard")
            out.append(LeaderboardMeta(
                id=_u64(_field(m, "id", "leaderboard"), "leaderboard id"),
                gamemode_id=_u32(_field(m, "gamemode_id", "leaderboard"), "gamemode_id"),
                gateway_id=_u32(_field(m, "gateway_id", "leaderboard"), "gateway_id"),
                season_id=_u32(_field(m, "season_id", "leaderboard"), "season_id"),
            ))
        return cls(out)

    def current(self, gateway: int, gamemode: int) -> LeaderboardMeta | None:
        best = None
        for lb in self.leaderboards:
            if lb.gateway_id == gateway and lb.gamemode_id == gamemode and (best is None or lb.season_id >= best.season_id):
                best = lb
        return best


@dataclass(frozen=True)
class LeaderboardEntry:
    toon: str
    gateway_id: int
    rating: int
    bucket: int


@dataclass
class LeaderboardPage:
    columns: list[str]
    rows: list[list]

    @classmethod
    def parse(cls, v) -> "LeaderboardPage":
        o = _obj(v, "leaderboard page")
        cols = [_str(c, "leaderboard column") for c in _list(_field(o, "columns", "leaderboard page"), "columns")]
        rows = [_list(r, "leaderboard row") for r in _list(_field(o, "rows", "leaderboard page"), "rows")]
        return cls(cols, rows)

    def entries(self) -> list[LeaderboardEntry]:
        def col(name: str) -> int:
            if name not in self.columns:
                raise SchemaError(f"leaderboard column {name} missing")
            return self.columns.index(name)

        toon, gw, rating, bucket = col("toon"), col("gateway_id"), col("rating"), col("bucket")
        out = []
        for r in self.rows:
            def cell(i: int) -> int:
                v = r[i] if i < len(r) else None
                if isinstance(v, bool) or not isinstance(v, int) or not -(1 << 63) <= v < (1 << 63):
                    raise SchemaError(f"leaderboard cell {self.columns[i]} not an integer")
                return v

            t = r[toon] if toon < len(r) else None
            if not isinstance(t, str):
                raise SchemaError("leaderboard toon not a string")
            out.append(LeaderboardEntry(t, cell(gw) & U32_MAX, cell(rating), cell(bucket)))
        return out


@dataclass
class ProfileReplay:
    attributes: dict
    create_time: int
    link: str

    def is_ladder_1v1(self) -> bool:
        return self.link.startswith(LADDER_LINK_PREFIX) and as_str(self.attributes.get("replay_humans")) == "2"


@dataclass
class Profile:
    replays: list[ProfileReplay]

    @classmethod
    def parse(cls, v) -> "Profile":
        o = _obj(v, "profile")
        out = []
        for r in _list(o.get("replays", []), "replays"):
            r = _obj(r, "profile replay")
            out.append(ProfileReplay(
                attributes=_map(r.get("attributes", {}), "replay attributes"),
                create_time=_u64(_field(r, "create_time", "profile replay"), "create_time"),
                link=_str(_field(r, "link", "profile replay"), "link"),
            ))
        return cls(out)


@dataclass
class GameResult:
    result: str
    attributes: dict


@dataclass
class Score:
    base: int
    bucket_new: int
    season_id: int | None


@dataclass
class MatchPlayer:
    name: str
    gateway_id: int
    game_attributes: dict
    game_result: dict[str, GameResult]
    info_attributes: dict
    score: Score | None

    @classmethod
    def parse(cls, v) -> "MatchPlayer":
        o = _obj(v, "player")
        gi = _obj(_field(o, "game_info", "player"), "game_info")
        results = {}
        grs = _map(_field(o, "game_result", "player"), "game_result")
        for k in sorted(grs):
            g = _obj(grs[k], "game_result")
            results[k] = GameResult(_str(_field(g, "result", "game_result"), "result"), _map(g.get("attributes", {}), "game_result attributes"))
        score = None
        s = o.get("score")
        if s is not None:
            s = _obj(s, "score")
            season = s.get("season_id")
            score = Score(
                base=_i64(_field(s, "base", "score"), "score base"),
                bucket_new=_i64(_field(s, "bucket_new", "score"), "score bucket_new"),
                season_id=None if season is None else _u32(season, "score season_id"),
            )
        return cls(
            name=_str(_field(o, "name", "player"), "name"),
            gateway_id=_u32(_field(o, "gateway_id", "player"), "gateway_id"),
            game_attributes=_map(_field(gi, "attributes", "game_info"), "game_info attributes"),
            game_result=results,
            info_attributes=_map(_field(o, "info_attributes", "player"), "info_attributes"),
            score=score,
        )

    def race(self) -> str | None:
        g = self.game_result.get(self.name)
        r = as_str(g.attributes.get("race")) if g is not None else None
        return r if r is not None else as_str(self.info_attributes.get("race"))

    def game_attr(self, key: str) -> str | None:
        return as_str(self.game_attributes.get(key))


@dataclass
class MatchReplay:
    md5: str
    url: str


@dataclass
class MatchInfo:
    players: list[MatchPlayer]
    replays: list[MatchReplay] = field(default_factory=list)

    @classmethod
    def parse(cls, v) -> "MatchInfo":
        o = _obj(v, "match info")
        ps = _map(_field(o, "players", "match info"), "players")
        players = [MatchPlayer.parse(ps[k]) for k in sorted(ps)]
        reps = []
        for r in _list(_field(o, "replays", "match info"), "replays"):
            r = _obj(r, "match replay")
            reps.append(MatchReplay(_str(_field(r, "md5", "match replay"), "md5"), _str(_field(r, "url", "match replay"), "url")))
        return cls(players, reps)

    def agreed_winner(self) -> str | None:
        toons = [p.name for p in self.players]
        if len(toons) != 2:
            return None
        winner = None
        for t in toons:
            reports = [p.game_result[t].result if t in p.game_result else "" for p in self.players]
            if all(r == RESULT_WIN for r in reports):
                winner = t
            elif not all(r == RESULT_LOSS for r in reports):
                return None
        return winner
