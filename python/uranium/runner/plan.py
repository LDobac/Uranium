import os
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from uranium.hostd.control import GameSpec, PlayerSpec

MAPS = {"fighting_spirit": "FightingSpirit", "circuit_breaker": "CircuitBreaker"}
MAP_SELS = (*MAPS, "both")
RACES = {"terran": "Terran", "protoss": "Protoss", "zerg": "Zerg", "random": "Random"}
SAMPLES = ("argmax", "stochastic")
T0_BUILDS = {"standard": None, "zerg_rush": "zerg", "terran_drop": "terran", "protoss_dt": "protoss", "zerg_muta": "zerg",
             "terran_react": "terran", "terran_tp": "terran"}
PLAN_KEYS = {"name", "seed_base", "same_seed", "seeds", "max_frames", "wall_timeout_s", "privileged", "save_replay", "concede", "act_log", "snapshots",
             "branches", "verify_state", "host_games", "bot_host_games", "matchup"}
MATCHUP_KEYS = {"map", "games", "p0", "p1", "p1_random_ratio"}
SIDE_KEYS = {"t0": {"kind", "race", "build", "name"}, "oss": {"kind", "name", "race"}, "model": {"kind", "checkpoint", "sample", "name"}}
U32 = 0xFFFFFFFF


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Side:
    kind: str
    race: str
    build: str = "standard"
    name: str | None = None
    checkpoint: str = ""
    sample: str = "argmax"

    def model(self) -> tuple[str, str] | None:
        return (self.checkpoint, self.sample) if self.kind == "model" else None

    def display_name(self, random: bool) -> str:
        if self.kind in ("model", "t0") and self.name is not None:
            return self.name
        if self.kind == "model":
            return run_name(self.checkpoint)
        if self.kind == "t0":
            race = "random" if random else self.race
            return f"T0-{race}" if self.build == "standard" else f"T0-{race}-{self.build}"
        return self.name


@dataclass(frozen=True)
class Matchup:
    map: str
    games: int
    p0: Side
    p1: Side
    p1_random_ratio: float = 0.0


@dataclass
class Plan:
    name: str
    matchups: list[Matchup]
    seed_base: int = 1000
    same_seed: bool = False
    seeds: list[int] | None = None
    max_frames: int = 86_400
    wall_timeout_s: int = 1800
    privileged: bool = False
    save_replay: bool = False
    concede: bool = False
    act_log: bool = False
    snapshots: list = field(default_factory=list)
    branches: str | None = None
    verify_state: bool = False
    host_games: int | None = None
    bot_host_games: dict[str, int] = field(default_factory=dict)

    def games(self) -> int:
        return sum(m.games for m in self.matchups)

    def seed_of(self, n: int) -> int:
        if self.seeds is not None:
            return self.seeds[n - 1]
        if self.same_seed:
            return self.seed_base
        return (self.seed_base + n) & U32

    def all_seeds(self) -> list[int]:
        return [self.seed_of(n) for n in range(1, self.games() + 1)]

    def uses_branch_keys(self) -> bool:
        return self.act_log or bool(self.snapshots) or self.branches is not None or self.verify_state


@dataclass
class Job:
    matchup: int
    spec: GameSpec
    t0_builds: tuple[str, str]
    models: tuple
    attempt: int = 0


def run_name(checkpoint: str) -> str:
    parts = [p for p in checkpoint.replace("\\", "/").split("/") if p]
    if len(parts) >= 2 and (parts[-1].startswith("ckpt-") or parts[-1] == "last"):
        return parts[-2]
    return parts[-1] if parts else checkpoint


def _uint(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= U32:
        raise PlanError(f"{what} must be an unsigned 32-bit integer")
    return v


def _bool(v, what: str) -> bool:
    if not isinstance(v, bool):
        raise PlanError(f"{what} must be true or false")
    return v


def _side(d, what: str) -> Side:
    if not isinstance(d, dict):
        raise PlanError(f"{what} must be a table")
    kind = d.get("kind")
    if kind not in SIDE_KEYS:
        raise PlanError(f"{what}: kind must be one of {sorted(SIDE_KEYS)}")
    extra = set(d) - SIDE_KEYS[kind]
    if extra:
        raise PlanError(f"{what}: unknown keys {sorted(extra)}")
    if kind == "model":
        sample = d.get("sample", "argmax")
        if sample not in SAMPLES or not isinstance(d.get("checkpoint"), str):
            raise PlanError(f"{what}: model needs checkpoint and sample in {SAMPLES}")
        return Side("model", "terran", checkpoint=d["checkpoint"], sample=sample, name=d.get("name"))
    race = d.get("race")
    if race not in RACES:
        raise PlanError(f"{what}: race must be one of {sorted(RACES)}")
    if kind == "oss":
        if not isinstance(d.get("name"), str) or not d["name"]:
            raise PlanError(f"{what}: oss needs a bot name")
        return Side("oss", race, name=d["name"])
    build = d.get("build", "standard")
    if build not in T0_BUILDS:
        raise PlanError(f"{what}: unknown T0 build {build!r}")
    if T0_BUILDS[build] is not None and T0_BUILDS[build] != race:
        raise PlanError(f"{what}: T0 build `{build}` plays {T0_BUILDS[build]}, not {race}")
    name = d.get("name")
    if name is not None and not isinstance(name, str):
        raise PlanError(f"{what}: name must be a string")
    return Side("t0", race, build=build, name=name)


def parse_plan(d: dict) -> Plan:
    extra = set(d) - PLAN_KEYS
    if extra:
        raise PlanError(f"unknown plan keys {sorted(extra)}")
    if not isinstance(d.get("name"), str):
        raise PlanError("plan needs a name")
    ms = d.get("matchup")
    if not isinstance(ms, list) or not ms:
        raise PlanError("plan has no [[matchup]]")
    matchups = []
    for i, m in enumerate(ms):
        if not isinstance(m, dict):
            raise PlanError(f"matchup {i} must be a table")
        extra = set(m) - MATCHUP_KEYS
        if extra:
            raise PlanError(f"matchup {i}: unknown keys {sorted(extra)}")
        if m.get("map") not in MAP_SELS:
            raise PlanError(f"matchup {i}: map must be one of {list(MAP_SELS)}")
        ratio = m.get("p1_random_ratio", 0.0)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.0 <= ratio <= 1.0:
            raise PlanError(f"matchup {i}: p1_random_ratio must be in [0, 1]")
        mu = Matchup(m["map"], _uint(m.get("games"), f"matchup {i}: games"), _side(m.get("p0"), f"matchup {i}: p0"), _side(m.get("p1"), f"matchup {i}: p1"),
                     float(ratio))
        if mu.p1_random_ratio > 0 and mu.p1.kind == "t0" and mu.p1.build != "standard":
            raise PlanError(f"matchup {i}: p1_random_ratio needs a multi-race bot, not a scenario build (021-R7)")
        matchups.append(mu)
    seeds = d.get("seeds")
    if seeds is not None:
        if not isinstance(seeds, list):
            raise PlanError("seeds must be a list")
        seeds = [_uint(s, "seed") for s in seeds]
    snapshots = d.get("snapshots", [])
    if not isinstance(snapshots, list):
        raise PlanError("snapshots must be a list of tables")
    branches = d.get("branches")
    if branches is not None and not isinstance(branches, str):
        raise PlanError("branches must be a file name")
    plan = Plan(name=d["name"], matchups=matchups, seed_base=_uint(d.get("seed_base", 1000), "seed_base"),
                same_seed=_bool(d.get("same_seed", False), "same_seed"), seeds=seeds, max_frames=_uint(d.get("max_frames", 86_400), "max_frames"),
                wall_timeout_s=_uint(d.get("wall_timeout_s", 1800), "wall_timeout_s"), privileged=_bool(d.get("privileged", False), "privileged"),
                save_replay=_bool(d.get("save_replay", False), "save_replay"), concede=_bool(d.get("concede", False), "concede"), act_log=_bool(d.get("act_log", False), "act_log"), snapshots=snapshots,
                branches=branches, verify_state=_bool(d.get("verify_state", False), "verify_state"))
    if plan.seeds is not None:
        if plan.same_seed:
            raise PlanError("plan has both `seeds` and `same_seed = true` (020-R20)")
        if len(plan.seeds) != plan.games():
            raise PlanError(f"plan `seeds` has {len(plan.seeds)} seeds for {plan.games()} games (020-R20)")
    hg = d.get("host_games")
    if hg is not None:
        plan.host_games = _uint(hg, "host_games")
        if plan.host_games < 1:
            raise PlanError("host_games must be at least 1 (050-R9)")
    plan.bot_host_games = _bot_host_games(d.get("bot_host_games", {}), plan)
    if plan.verify_state and plan.branches is None:
        raise PlanError("verify_state goes with branches (020-R22 ③)")
    if plan.snapshots and plan.branches is not None:
        raise PlanError("snapshots and branches in one plan: a branch game is not a trunk (051-R3, 051-R10)")
    return plan


def _bot_host_games(v, plan: Plan) -> dict[str, int]:
    if not isinstance(v, dict):
        raise PlanError("bot_host_games must be a table of public bot name = games at once per host (020-R15 ④)")
    bots = {s.name for m in plan.matchups for s in (m.p0, m.p1) if s.kind == "oss"}
    out = {}
    for name, n in v.items():
        if name not in bots:
            raise PlanError(f"bot_host_games: the plan has no public bot {name!r} (it has {sorted(bots)})")
        out[name] = _uint(n, f"bot_host_games.{name}")
        if out[name] < 1:
            raise PlanError(f"bot_host_games.{name} must be at least 1 (020-R15 ④)")
    return out


def load_plan(path: Path) -> Plan:
    try:
        d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise PlanError(f"{path}: {e}") from None
    try:
        return parse_plan(d)
    except PlanError as e:
        raise PlanError(f"{path}: {e}") from None


@dataclass(frozen=True)
class HostEntry:
    addr: str
    max_games: int | None = None


def load_hosts(path: Path) -> list[HostEntry]:
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for h in d.get("host", []):
        if not isinstance(h, dict) or not isinstance(h.get("addr"), str):
            raise PlanError(f"{path}: every [[host]] needs addr")
        mg = h.get("max_games")
        out.append(HostEntry(h["addr"], None if mg is None else _uint(mg, "max_games")))
    return out


def hosts_file(environ=os.environ) -> Path | None:
    v = environ.get("URANIUM_HOSTS_FILE", "").strip()
    return Path(v) if v else None


def unit_hash(i: int) -> float:
    m = (1 << 64) - 1
    x = (i + 0x9E3779B97F4A7C15) & m
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    x ^= x >> 31
    return (x >> 11) / float(1 << 53)


def bot_key(m: Matchup) -> tuple:
    s = m.p0 if m.p1.kind == "model" else m.p1
    return (s.kind, s.name) if s.kind == "oss" else (s.kind, s.race, s.build)


def start_order(plan: Plan) -> list[int]:
    keys = [bot_key(m) for m in plan.matchups for _ in range(m.games)]
    total, seen, at = Counter(keys), Counter(), []
    for n, k in enumerate(keys, 1):
        at.append((Fraction(2 * seen[k] + 1, 2 * total[k]), n))
        seen[k] += 1
    return [n for _, n in sorted(at)]


def job_bots(job: Job) -> set[str]:
    return {p.bot for p in job.spec.players if p.kind == "oss"}


def expand(plan: Plan, agent_addr: str) -> list[Job]:
    jobs, n = [], 0
    for mi, m in enumerate(plan.matchups):
        for g in range(m.games):
            n += 1
            map_key = MAPS[m.map] if m.map in MAPS else ("FightingSpirit" if g % 2 == 0 else "CircuitBreaker")
            random = unit_hash(n) < m.p1_random_ratio and m.p1.model() is None

            def player(s: Side, rnd: bool) -> PlayerSpec:
                race = "Random" if rnd else RACES[s.race]
                if s.kind == "oss":
                    return PlayerSpec(race, "oss", bot=s.name, name=s.display_name(rnd))
                return PlayerSpec(race, "bridge", agent_addr=agent_addr, name=s.display_name(rnd))

            jobs.append(Job(mi, GameSpec(game_id=n, map=map_key, players=[player(m.p0, False), player(m.p1, random)], seed=plan.seed_of(n),
                                         max_frames=plan.max_frames, privileged=plan.privileged, save_replay=plan.save_replay,
                                         wall_timeout_s=plan.wall_timeout_s),
                            (m.p0.build if m.p0.kind == "t0" else "standard", m.p1.build if m.p1.kind == "t0" else "standard"),
                            (m.p0.model(), m.p1.model())))
    return jobs
