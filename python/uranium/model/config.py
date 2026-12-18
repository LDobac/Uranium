import math
import tomllib
from dataclasses import asdict, dataclass, field, fields


@dataclass
class InputDims:
    unit_types: int = 234
    owners: int = 3
    orders: int = 190
    actions: int = 101
    entity_cont: int = 76
    spatial_channels: int = 26
    map_size: int = 128
    scalar: int = 550
    races: int = 4
    map_families: int = 3
    start_locs: int = 8
    caps: int = 50
    loc_classes: int = 8
    privileged: int = 383
    observed_types: int = 134


@dataclass
class EntityConfig:
    d_model: int = 384
    layers: int = 4
    heads: int = 12
    ffn: int = 1536
    dropout: float = 0.1
    unit_type_emb: int = 64
    owner_emb: int = 8
    order_emb: int = 32
    last_action_emb: int = 16
    distance_buckets: int = 16
    distance_bias: bool = True


@dataclass
class SpatialConfig:
    scatter_channels: int = 32
    stem_channels: int = 32
    stages: list = field(default_factory=lambda: [64, 64, 128, 128])
    bottleneck: int = 2


@dataclass
class ScalarConfig:
    hidden: int = 512
    race_emb: int = 32
    map_family_emb: int = 16
    start_loc_emb: int = 8


@dataclass
class SummaryConfig:
    queries: int = 4
    pool: int = 512
    neutral_queries: int = 2
    neutral: int = 128
    map: int = 512
    x: int = 1024
    simnorm: int = 8
    part_norm: bool = False


@dataclass
class CoreConfig:
    hidden: int = 4096
    input: int = 1024
    gru_norm: bool = False
    gru_form: str = "split"
    inp_norm: bool = False


@dataclass
class MemoryConfig:
    d_model: int = 1024
    layers: int = 4
    heads: int = 16
    ffn: int = 4096
    tokens: int = 128
    write_every: int = 8
    read_heads: int = 16


@dataclass
class HeadsConfig:
    ar: int = 512
    key: int = 64
    max_select: int = 12
    loc_ar_channels: int = 16
    bypass: int = 256
    bypass_heads: int = 8
    imagine_hidden: list = field(default_factory=lambda: [1024, 1024])
    imagine_grid: int = 8


@dataclass
class CriticConfig:
    hidden: int = 768
    layers: int = 2


@dataclass
class WorldConfig:
    hidden: int = 1024
    recon_hidden: int = 1024


BELIEF_SIZES = {"S": (512, 2), "M": (512, 4), "L": (1024, 4)}
TOKENS_GROUP, TOKENS_VALUE = "group", "value"
COND_CROSS, COND_PREPEND, COND_CROSS5 = "cross", "prepend", "cross5"
COND_PIECES = 5


@dataclass
class BeliefNetConfig:
    size: str = "M"
    tokens: str = TOKENS_GROUP
    cond: str = COND_CROSS


NET_TABLES = {
    "entity": EntityConfig, "spatial": SpatialConfig, "scalar": ScalarConfig, "summary": SummaryConfig,
    "core": CoreConfig, "memory": MemoryConfig, "heads": HeadsConfig, "critic": CriticConfig,
    "world": WorldConfig, "belief": BeliefNetConfig,
}
NET_NOT_SIZE = ("entity.dropout",)
FIXED_LISTS = {"spatial.stages": 4}
NET_CHOICES = {
    "belief.size": tuple(BELIEF_SIZES),
    "belief.tokens": (TOKENS_GROUP, TOKENS_VALUE),
    "belief.cond": (COND_CROSS, COND_PREPEND, COND_CROSS5),
    "core.gru_form": ("split", "x", "dreamer"),
}


@dataclass
class UraniumNetConfig:
    input: InputDims = field(default_factory=InputDims)
    entity: EntityConfig = field(default_factory=EntityConfig)
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    scalar: ScalarConfig = field(default_factory=ScalarConfig)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    core: CoreConfig = field(default_factory=CoreConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    heads: HeadsConfig = field(default_factory=HeadsConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    belief: BeliefNetConfig = field(default_factory=BeliefNetConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "UraniumNetConfig":
        kw = {}
        for f in fields(cls):
            sub = {"input": InputDims, **NET_TABLES}[f.name]
            kw[f.name] = sub(**{k: list(v) if isinstance(v, list) else v for k, v in (d.get(f.name) or {}).items()})
        return cls(**kw).check()

    def state_width(self) -> int:
        return self.core.hidden + self.memory.d_model

    def s_raw_width(self) -> int:
        return 5 + self.input.observed_types

    def check(self) -> "UraniumNetConfig":
        e, m, s = self.entity, self.memory, self.summary
        if e.d_model % e.heads:
            raise ValueError(f"[net] entity.d_model = {e.d_model} does not divide into {e.heads} heads (032-R28)")
        if m.d_model % m.heads or m.d_model % m.read_heads:
            raise ValueError(f"[net] memory.d_model = {m.d_model} does not divide into the memory heads (032-R28)")
        if self.heads.bypass % self.heads.bypass_heads:
            raise ValueError(f"[net] heads.bypass = {self.heads.bypass} does not divide into {self.heads.bypass_heads} heads (032-R28)")
        if s.x % s.simnorm:
            raise ValueError(f"[net] summary.x = {s.x} does not divide into SimNorm groups of {s.simnorm} (032-R31 ⑤)")
        side = self.input.map_size
        if side % 16:
            raise ValueError(f"map side {side} does not divide by 16 (032 §2.2)")
        if side % self.heads.imagine_grid:
            raise ValueError(f"[net] heads.imagine_grid = {self.heads.imagine_grid} does not tile the map side {side}")
        for c in self.spatial.stages:
            if c % 16:
                raise ValueError(f"[net] spatial.stages = {self.spatial.stages}: channels must divide into GroupNorm groups of 16 (032-R22 ②)")
        if self.spatial.stem_channels % 16:
            raise ValueError(f"[net] spatial.stem_channels = {self.spatial.stem_channels}: not a multiple of 16 (032-R22 ②)")
        for name, allowed in NET_CHOICES.items():
            sec, k = name.split(".")
            if getattr(getattr(self, sec), k) not in allowed:
                raise ValueError(f"[net] {name} = {getattr(getattr(self, sec), k)!r}: expected one of {list(allowed)} (032-R28 ②)")
        if self.core.gru_form != "split" and not self.core.gru_norm:
            raise ValueError(f"[net] core.gru_form = {self.core.gru_form!r}: needs core.gru_norm = true (032-R37)")
        if self.belief.cond == COND_CROSS5 and self.core.hidden != (COND_PIECES - 1) * self.memory.d_model:
            raise ValueError(f"[net] belief.cond = {COND_CROSS5!r}: needs core.hidden = {COND_PIECES - 1} x memory.d_model (g {COND_PIECES - 1} pieces + r, 036 §2)")
        return self


def _net_value(name: str, want, v):
    if name in NET_CHOICES:
        if type(v) is not str or v not in NET_CHOICES[name]:
            raise ValueError(f"[net] {name} = {v!r}: expected one of {list(NET_CHOICES[name])} (032-R28 ②)")
        return v
    if want in (float, "float"):
        if type(v) is not float or not math.isfinite(v) or not 0.0 <= v < 1.0:
            raise ValueError(f"[net] {name} = {v!r}: expected a float in [0, 1) (032-R28 ②)")
        return v
    if want in (bool, "bool"):
        if type(v) is not bool:
            raise ValueError(f"[net] {name} = {v!r}: expected true or false (032-R28 ②)")
        return v
    if want in (list, "list"):
        size = FIXED_LISTS.get(name)
        if type(v) is not list or not v or (size and len(v) != size) or any(type(x) is not int or x <= 0 for x in v):
            what = f"{size} integers" if size else "one or more integers"
            raise ValueError(f"[net] {name} = {v!r}: expected a list of {what} > 0 (032-R28 ②)")
        return list(v)
    if type(v) is not int or v <= 0:
        raise ValueError(f"[net] {name} = {v!r}: expected an integer > 0 (032-R28 ②)")
    return v


def net_sizes_from_table(table: dict | None) -> dict:
    if table is None:
        return {}
    if not isinstance(table, dict):
        raise ValueError(f"[net] = {table!r}: expected a table of sub-tables (032-R28)")
    out = {}
    for sec, v in table.items():
        if sec == "input":
            raise ValueError("[net] input: not a [net] table, observation sizes come from the feature schema (030, 032-R28 ②)")
        cls = NET_TABLES.get(sec)
        if cls is None:
            raise ValueError(f"[net]: unknown table {sec!r} (known: {sorted(NET_TABLES)})")
        if not isinstance(v, dict):
            raise ValueError(f"[net] {sec} = {v!r}: expected a table (032-R28 ②)")
        names = {f.name: f.type for f in fields(cls)}
        sub = {}
        for k, x in v.items():
            if k not in names:
                raise ValueError(f"[net] {sec}: unknown key {k!r} (known: {sorted(names)})")
            sub[k] = _net_value(f"{sec}.{k}", names[k], x)
        out[sec] = sub
    return out


def apply_net(cfg: UraniumNetConfig, sizes: dict | None) -> UraniumNetConfig:
    for sec, sub in (sizes or {}).items():
        part = getattr(cfg, sec)
        for k, v in sub.items():
            setattr(part, k, list(v) if isinstance(v, list) else v)
    return cfg.check()


def net_keys(sizes: dict | None) -> list[str]:
    return [f"{sec}.{k}" for sec, sub in (sizes or {}).items() for k in sub]


def size_mismatch(have: UraniumNetConfig, want: UraniumNetConfig, sizes: dict | None = None) -> list[str]:
    given = set(net_keys(sizes))
    out = []
    for sec in NET_TABLES:
        a, b = asdict(getattr(have, sec)), asdict(getattr(want, sec))
        for k in a:
            name = f"{sec}.{k}"
            if a[k] != b[k] and (name not in NET_NOT_SIZE or name in given):
                out.append(f"{name}: checkpoint {a[k]!r} != requested {b[k]!r}")
    return out


def checkpoint_mismatch(meta: dict, want: UraniumNetConfig, sizes: dict | None = None) -> list[str]:
    saved = meta.get("net_config")
    if not isinstance(saved, dict):
        return ["net_config missing from the checkpoint meta"]
    return size_mismatch(UraniumNetConfig.from_dict(saved), want, sizes)


def check_rl_table(table: dict) -> None:
    if "net" in table:
        raise ValueError("[net] in an RL config: RL reads the model sizes from the checkpoint meta (032-R28 ④)")


def input_dims() -> InputDims:
    from uranium import feat

    with feat.Features() as fx:
        d = fx.dims
    return InputDims(
        actions=d["actions"], entity_cont=d["entity_cont"], spatial_channels=d["spatial"], map_size=int(math.isqrt(d["cells"])),
        scalar=d["scalar"], caps=d["caps"], loc_classes=d["loc_classes"], privileged=d["privileged"], observed_types=d["observed_types"],
    )


def new_net_config(sizes: dict | None = None, inp: InputDims | None = None) -> UraniumNetConfig:
    cfg = UraniumNetConfig()
    cfg.input = inp if inp is not None else input_dims()
    return apply_net(cfg, sizes)


def config_net(path: str) -> dict:
    with open(path, "rb") as f:
        return net_sizes_from_table(tomllib.load(f).get("net"))
