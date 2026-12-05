#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ur::t0 {

using UnitId = uint32_t;

struct Pos {
    uint16_t x = 0;
    uint16_t y = 0;
    auto operator<=>(const Pos&) const = default;
};
using Tile = Pos;

inline Pos P(int64_t x, int64_t y) { return Pos{static_cast<uint16_t>(x), static_cast<uint16_t>(y)}; }

constexpr size_t USIZE_MAX = SIZE_MAX;

enum class Race : uint8_t { Zerg, Terran, Protoss, Random, Unknown };

namespace flags {
constexpr uint32_t COMPLETED = 1u << 0;
constexpr uint32_t CONSTRUCTING = 1u << 1;
constexpr uint32_t SIEGED = 1u << 2;
constexpr uint32_t BURROWED = 1u << 3;
constexpr uint32_t CLOAKED = 1u << 4;
constexpr uint32_t DETECTED = 1u << 5;
constexpr uint32_t LIFTED = 1u << 6;
constexpr uint32_t STIMMED = 1u << 7;
constexpr uint32_t CARRYING = 1u << 8;
constexpr uint32_t LOADED = 1u << 9;
constexpr uint32_t IDLE = 1u << 10;
constexpr uint32_t UNDER_ATTACK = 1u << 11;
constexpr uint32_t GATHERING = 1u << 12;
constexpr uint32_t TRAINING = 1u << 13;
constexpr uint32_t BEING_CONSTRUCTED = 1u << 14;
constexpr uint32_t MOVING = 1u << 15;
}

struct BitGrid {
    uint16_t width = 0;
    uint16_t height = 0;
    std::vector<uint8_t> bits;

    static BitGrid make(uint16_t w, uint16_t h) {
        BitGrid g;
        g.width = w;
        g.height = h;
        g.bits.assign((static_cast<size_t>(w) * h + 7) / 8, 0);
        return g;
    }
    static BitGrid filled(uint16_t w, uint16_t h) {
        BitGrid g = make(w, h);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) g.bits[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
        return g;
    }
    bool get(int64_t x, int64_t y) const {
        if (x < 0 || y < 0 || x >= width || y >= height) return false;
        size_t i = static_cast<size_t>(y) * width + static_cast<size_t>(x);
        if (i / 8 >= bits.size()) return false;
        return (bits[i / 8] >> (i % 8)) & 1u;
    }
    void set(int64_t x, int64_t y, bool v) {
        if (x < 0 || y < 0 || x >= width || y >= height) return;
        size_t i = static_cast<size_t>(y) * width + static_cast<size_t>(x);
        if (v) bits[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
        else bits[i / 8] &= static_cast<uint8_t>(~(1u << (i % 8)));
    }
};

struct UnitState {
    UnitId id = 0;
    uint8_t owner = 0;
    uint16_t unit_type = 0;
    Pos pos;
    uint16_t hp = 0;
    uint16_t order = 0;
    std::optional<UnitId> order_target;
    std::optional<Pos> order_pos;
    uint32_t flags = 0;
    uint16_t build_queue[5] = {0, 0, 0, 0, 0};
    uint16_t remaining_build = 0;
    std::optional<UnitId> loaded_in;
    bool has_addon = false;

    bool has(uint32_t f) const { return (flags & f) != 0; }
};

struct PlayerState {
    int32_t minerals = 0;
    int32_t gas = 0;
    uint16_t supply_used = 0;
    uint16_t supply_total = 0;
    uint64_t tech = 0;
    uint64_t researching = 0;
};

struct RawFrame {
    uint32_t frame = 0;
    PlayerState self_state;
    std::vector<UnitState> units;
    BitGrid visibility;
    BitGrid creep;
};

struct PlayerInfo {
    uint8_t id = 0;
    Race race = Race::Unknown;
    std::optional<Tile> start_tile;
    bool is_self = false;
    bool is_enemy = false;
};

struct StaticMap {
    uint16_t width_tiles = 0;
    uint16_t height_tiles = 0;
    BitGrid walkable;
    BitGrid buildable;
    std::vector<Tile> start_locations;
};

struct GameInfo {
    uint16_t map_w = 0;
    uint16_t map_h = 0;
    uint8_t self_player = 0;
    std::vector<PlayerInfo> players;
    StaticMap static_map;
};

struct Target {
    bool is_unit = false;
    UnitId unit = 0;
    Pos pos;
    bool operator==(const Target& o) const { return is_unit == o.is_unit && (is_unit ? unit == o.unit : pos == o.pos); }
    static Target U(UnitId id) { return Target{true, id, {}}; }
    static Target At(Pos p) { return Target{false, 0, p}; }
};

enum class Ord : uint8_t {
    Move, Attack, Patrol, Hold, Stop, RightClick, Siege, Unsiege, Cloak, Decloak, Burrow, Unburrow, Lift, Land, Load, UnloadAll,
    Repair, Gather, ReturnCargo, UseTech, Unload
};

struct CmdOrder {
    Ord k = Ord::Stop;
    Target target;
    bool has_target = false;
    Pos pos;
    bool has_pos = false;
    UnitId id = 0;
    uint16_t tech = 0;

    static CmdOrder with_target(Ord k, Target t) { CmdOrder o; o.k = k; o.target = t; o.has_target = true; return o; }
    static CmdOrder with_id(Ord k, UnitId id) { CmdOrder o; o.k = k; o.id = id; return o; }
    static CmdOrder bare(Ord k) { CmdOrder o; o.k = k; return o; }
    static CmdOrder at(Ord k, Pos p) { CmdOrder o; o.k = k; o.pos = p; o.has_pos = true; return o; }
    bool operator==(const CmdOrder& o) const;
};

enum class CmdKind : uint8_t { Unit, Build, BuildAddon, Train, Morph, Research, Upgrade, Cancel, SetRally };

struct Command {
    CmdKind kind = CmdKind::Unit;
    std::vector<UnitId> units;
    CmdOrder order;
    bool queued = false;
    UnitId unit = 0;
    uint16_t type = 0;
    Tile tile;
    uint8_t cancel = 0;
    Target target;

    static Command unit_cmd(std::vector<UnitId> ids, CmdOrder o) { Command c; c.kind = CmdKind::Unit; c.units = std::move(ids); c.order = o; return c; }
    static Command build(UnitId w, uint16_t ty, Tile t) { Command c; c.kind = CmdKind::Build; c.unit = w; c.type = ty; c.tile = t; return c; }
    static Command simple(CmdKind k, UnitId u, uint16_t ty) { Command c; c.kind = k; c.unit = u; c.type = ty; return c; }
    bool operator==(const Command& o) const;
};

struct Act {
    std::vector<Command> cmds;
    uint32_t advance_frames = 0;
};

constexpr uint16_t MARINE = 0, SCV = 7, DROPSHIP = 11, CC = 106, DEPOT = 109, REFINERY = 110, BARRACKS = 111, FACTORY = 113,
                   STARPORT = 114, CONTROL_TOWER = 115, BUNKER = 125, SIEGE_TANK = 5, SIEGE_TANK_SIEGED = 30, MACHINE_SHOP = 120,
                   TECH_TANK_SIEGE = 5, ZERGLING = 37, HYDRALISK = 38, MUTALISK = 43, LARVA = 35, DRONE = 41, OVERLORD = 42,
                   HATCHERY = 131, LAIR = 132, HIVE = 133, SPIRE = 141, SPAWNING_POOL = 142, EXTRACTOR = 149, DARK_TEMPLAR = 61,
                   PROBE = 64, ZEALOT = 65, NEXUS = 154, PYLON = 156, ASSIMILATOR = 157, GATEWAY = 160, CITADEL = 163,
                   CYBERNETICS_CORE = 164, TEMPLAR_ARCHIVES = 165, GEYSER = 188;
constexpr uint16_t MINERAL_FIELDS[3] = {176, 177, 178};

constexpr uint16_t ORDER_MOVE = 6, ORDER_PLACE_BUILDING = 30, ORDER_CONSTRUCTING = 33, ORDER_REPAIR = 34, ORDER_MOVE_TO_GAS = 81,
                   ORDER_WAIT_FOR_GAS = 82, ORDER_HARVEST_GAS = 83, ORDER_RETURN_GAS = 84, ORDER_MOVE_TO_MINERALS = 85,
                   ORDER_WAIT_FOR_MINERALS = 86, ORDER_MINING_MINERALS = 87, ORDER_RETURN_MINERALS = 90, ORDER_SIEGING = 98,
                   ORDER_UNSIEGING = 99;
constexpr uint16_t ATTACK_ORDERS[5] = {8, 9, 10, 11, 14};
constexpr uint32_t FPS = 24;
constexpr uint16_t UNIT_TYPE_COUNT = 234;

namespace tbits {
constexpr uint8_t KNOWN = 1, ARMY = 2, FLYER = 4;
}
uint8_t type_bits(uint16_t ty);
inline bool type_known(uint16_t ty) { return (type_bits(ty) & tbits::KNOWN) != 0; }
inline bool is_army_type(uint16_t ty) { return (type_bits(ty) & tbits::ARMY) != 0; }
inline bool is_flyer_type(uint16_t ty) { return (type_bits(ty) & tbits::FLYER) != 0; }
inline bool is_ground_army_type(uint16_t ty) { return is_army_type(ty) && !is_flyer_type(ty); }
std::optional<Race> race_of(uint16_t ty);

bool is_mineral(uint16_t ty);
bool is_resource(uint16_t ty);
bool is_building(uint16_t ty);
bool is_resource_depot(uint16_t ty);
bool is_tank(uint16_t ty);
bool is_worker(uint16_t ty);
bool is_refinery(uint16_t ty);
int32_t cost(uint16_t ty);
int32_t gas_cost(uint16_t ty);
int32_t supply_cost(uint16_t ty);
Pos tile_size(uint16_t ty);
Pos footprint(uint16_t ty);
Tile addon_tile(Tile parent);
Tile building_tile(const UnitState& u);

bool done(const UnitState& u);
int64_t dist2(Pos a, Pos b);
Pos centroid(const std::vector<const UnitState*>& units);
const UnitState* nearest(Pos p, const std::vector<const UnitState*>& units);
inline bool is_neutral_owner(uint8_t owner) { return owner >= 8; }
inline bool is_enemy(const UnitState& u, uint8_t me) { return u.owner != me && !is_neutral_owner(u.owner); }

template <class C, class T>
bool contains(const C& c, const T& v) {
    for (const auto& x : c)
        if (x == v) return true;
    return false;
}

template <class C, class F>
auto min_by(const C& c, F key) -> decltype(&*std::begin(c)) {
    decltype(&*std::begin(c)) best = nullptr;
    for (const auto& x : c) {
        if (best == nullptr || key(x) < key(*best)) best = &x;
    }
    return best;
}

constexpr int64_t TILE = 32;
constexpr uint16_t BUNKER_HP = 350;
constexpr int64_t CHOKE_MIN = 8;
constexpr int64_t BUNKER_SEARCH_MAX = 9;
constexpr int64_t SCOUT_AWAY_TILES = 12;
constexpr uint32_t STEP_FRAMES = 8;
constexpr uint32_t WAVE_PERIOD = 48;
constexpr uint32_t PENDING_TIMEOUT = 24 * 25;
constexpr uint16_t CELL = 8;
constexpr size_t DROP_SIZE = 8;
constexpr uint32_t LOAD_TIMEOUT = 24 * 20;
constexpr int64_t DEFEND_RADIUS = 20 * 32;
constexpr uint32_t SCV_HP = 60;
constexpr int64_t OUT_TILES = DEFEND_RADIUS / 32;
constexpr int32_t RESOURCE_PAD = 3;

Pos depot_center(Tile t);
Pos bunker_center(Tile t);
bool within(Pos a, Pos b, int64_t tiles);
Pos toward(Pos from, Pos to, double tiles);
std::vector<Tile> ground_path(const BitGrid& walk, Tile from, Tile to, const std::set<Tile>& solid);
int64_t pick_key(bool rings, Pos a, Pos b);
int64_t pick_key_id(bool by_id, Pos a, Pos b);
Pos snap(Pos p);
int64_t octant(int64_t dx, int64_t dy);

enum class Build : uint8_t { Standard, ZergRush, TerranDrop, ProtossDt, ZergMuta, TerranReact, TerranTp };
constexpr int32_t BUILD_COUNT = 7;
const char* build_name(Build b);
const char* build_id_tag(Build b);
std::optional<Race> build_race(Build b);
bool needs_map_hints(Build b);
Build for_lobby(Build b, const GameInfo& info);

enum class Tactic : uint8_t { Waves, Drop };
struct Supply {
    bool larva = false;
    uint16_t ty = 0;
};

struct ReactParams {
    uint32_t first_depot_supply = 9;
    uint32_t barracks_supply = 11;
    uint32_t second_depot_supply = 15;
    uint32_t pool_start_max = 95 * FPS;
    uint32_t pool_done_before = 95 * FPS + 1200;
    size_t lings_min = 2;
    uint32_t lings_before = 170 * FPS;
    size_t lings_many = 6;
    uint32_t lings_many_before = 180 * FPS;
    int64_t army_radius = 20;
    size_t army_min = 2;
    int64_t main_radius = 10;
    int64_t main_look = 3;
    int64_t main_drones_radius = 12;
    size_t drones_max = 6;
    uint32_t main_before = 210 * FPS;
    uint32_t one_base_from = 150 * FPS;
    uint32_t one_base_before = 240 * FPS;
    uint32_t judge_until = 480 * FPS;
    uint32_t expand_hold_until = 220 * FPS;
    int32_t expand_minerals = 400;
    int64_t bunker_min = 4;
    int64_t bunker_max = 6;
    int64_t path_min = 5;
    int64_t path_max = 7;
    int64_t path_near = 2;
    int32_t bunker_resource_pad = 1;
    size_t load_max = 4;
    int64_t pull_bunker = 3;
    int64_t pull_base = 5;
    size_t pull_max = 6;
    size_t pull_keep = 4;
    uint32_t retarget = 48;
    int64_t harass_radius = 3;
    size_t harass_guards = 2;
    int64_t harass_release = 6;
    uint32_t repair_below_pct = 90;
    size_t repairers = 2;
    size_t marine_ratio = 2;
    int64_t marine_radius = 12;
    size_t macro_marines = 8;
    uint32_t macro_quiet = 60 * FPS;
    size_t macro_marines_any = 12;
    uint32_t resume_after = 48;
    uint32_t natural_bunker_from = 240 * FPS;
    int64_t scout_look = 3;
    uint32_t scout_look_max = 15 * FPS;
    uint32_t bunker_order_expiry = 144;
};

struct TpParams {
    uint32_t refinery_supply = 12;
    size_t gas_workers = 3;
    size_t marines_before_factory = 4;
    int32_t factory_gas = 100;
    uint32_t scout_stay_until = 160 * FPS;
    uint32_t scout_hp_pct = 50;
    int64_t scout_circle = 6;
    size_t prod_min = 2;
    uint32_t prod_before = 160 * FPS;
    size_t zealots_min = 2;
    size_t marines_min = 4;
    uint32_t units_before = 210 * FPS;
    uint32_t proxy_from = 150 * FPS;
    uint32_t proxy_before = 210 * FPS;
    int64_t proxy_look = 3;
    int64_t proxy_radius = 12;
    int64_t army_radius = 20;
    size_t army_min = 2;
    int64_t main_radius = 10;
    uint32_t judge_until = 480 * FPS;
    int32_t expand_minerals = 400;
    uint32_t expand_by = 240 * FPS;
    size_t expand_tanks = 2;
    size_t barracks_p = 3;
    size_t barracks_t = 2;
    size_t scv_per_cc = 22;
    size_t scv_max = 40;
    size_t barracks_d = 2;
    uint32_t quiet = 60 * FPS;
    size_t macro_marines = 8;
    size_t macro_tanks = 2;
    size_t macro_tanks_any = 4;
    double tank_wait = 3.0;
    int64_t siege_range = 11;
    int64_t unsiege_range = 13;
    uint32_t unsiege_quiet = 10 * FPS;
    size_t wave_tanks = 4;
    uint32_t wave_supply = 40;
    uint32_t late_wave_from = 720 * FPS;
    uint32_t late_wave_supply = 20;
    int64_t group_gap = 8;
    uint32_t retarget = 48;
    size_t repairers = 2;
    size_t pull_max = 6;
    size_t marine_ratio = 2;
    size_t expand_tanks_p = 3;
    uint32_t idle_grace = 16;
    bool marines_hold_p = true;

    ReactParams react_params() const {
        ReactParams r;
        r.repairers = repairers;
        r.pull_max = pull_max;
        r.marine_ratio = marine_ratio;
        return r;
    }
};

struct MapHints {
    std::vector<Tile> base_locs;
    std::vector<Tile> chokes;
};

struct Special {
    uint16_t producer = 0;
    uint16_t unit = 0;
    size_t cap = 0;
};

struct Kit {
    Race race = Race::Terran;
    uint16_t worker = SCV;
    size_t max_workers = 22;
    Supply supply{false, DEPOT};
    uint16_t production = BARRACKS;
    size_t production_cap = 3;
    size_t production_at_workers[3] = {10, 14, 14};
    uint16_t army = MARINE;
    size_t first_wave = 10;
    uint16_t attacker = MARINE;
    size_t army_cap = USIZE_MAX;
    std::vector<uint16_t> tech;
    size_t gas_workers = 0;
    std::optional<Special> special;
    Tactic tactic = Tactic::Waves;
    bool scout = false;
    bool defend = false;
    std::optional<ReactParams> react;
    std::optional<TpParams> tp;

    static Kit for_build(Race race, Build build);
    static Kit terran();
    static Kit protoss();
    static Kit zerg();
    static Kit zerg_rush();
    static Kit zerg_muta();
    static Kit protoss_dt();
    static Kit terran_drop();
    static Kit terran_react();
    static Kit terran_tp();
};

enum class Branch : uint8_t { Macro, Defence };
enum class RushRule : uint8_t { PoolStart, PoolDone, Lings, Army, Drones, OneBase };
enum class TpRule : uint8_t { Gates, Zealots, ProxyGate, Rax, Marines, ProxyRax, Army };
enum class Matchup : uint8_t { Protoss, Terran };

uint32_t pool_start_frame(uint32_t frame, uint16_t hp);

struct RuleContext {
    std::vector<Pos> depots;
    std::vector<Tile> starts;
    std::optional<Pos> scout;
    std::vector<Pos> known_hatcheries;
    bool extractor_seen = false;
};
std::vector<RushRule> rush_rules(const ReactParams& p, const RawFrame& f, uint8_t me, const RuleContext& cx);

struct TpContext {
    std::vector<Pos> depots;
    std::vector<Tile> starts;
    std::optional<Pos> scout;
    std::set<std::pair<Tile, uint16_t>> prod_seen;
};
std::vector<TpRule> tp_rules(const TpParams& p, const RawFrame& f, uint8_t me, const TpContext& cx);

struct ReactStats {
    std::optional<uint32_t> main_frame, rush_frame;
    std::optional<RushRule> rush_rule;
    uint32_t defences = 0;
    std::optional<uint32_t> macro_frame, expand_frame;
    Branch branch = Branch::Macro;
    std::optional<uint32_t> pool_start_frame, pool_seen_frame;
    uint32_t lings_max = 0;
    std::optional<uint32_t> contact_frame, bunker_frame;
    std::map<RushRule, uint32_t> rule_frames;
};

struct TpStats {
    std::optional<uint32_t> main_frame, rush_frame;
    std::optional<TpRule> rush_rule;
    uint32_t defences = 0;
    std::optional<uint32_t> macro_frame, refinery_frame, factory_frame, shop_frame, siege_frame, tank_frame, expand_frame, wave_frame;
    Branch branch = Branch::Macro;
    std::optional<uint32_t> contact_frame, bunker_frame;
    std::map<TpRule, uint32_t> rule_frames;
};

struct Harass {
    std::vector<UnitId> guards;
    UnitId target = 0;
    UnitId builder = 0;
    Pos at;
    uint32_t last_order = 0;
};

bool due_on(bool aligned, std::optional<uint32_t> last, uint32_t frame, uint32_t every);

struct ReactState {
    ReactParams p;
    Branch branch = Branch::Macro;
    std::vector<Tile> chokes;
    std::optional<Tile> natural;
    std::optional<Tile> enemy_main;
    std::optional<Tile> main_site;
    std::optional<Pos> def_base;
    std::optional<std::vector<Tile>> main_path;
    uint32_t last_contact = 0;
    std::vector<UnitId> pulled;
    std::vector<UnitId> repairers;
    std::set<UnitId> holding;
    bool marines_attack = false;
    bool extractor_seen = false;
    std::optional<Harass> harass;
    std::map<UnitId, uint32_t> orphan_since;
    std::map<UnitId, std::pair<UnitId, uint32_t>> resumers;
    std::optional<uint32_t> last_marines, last_pull, last_repair;
    bool scout_out = false;
    ReactStats stats;

    ReactState(ReactParams params, const MapHints& hints, std::optional<Pos> home, const std::vector<Tile>& starts);
};

struct FailedSite {
    Tile tile;
    uint16_t ty = 0;
    uint32_t until = 0;
};

struct TpState {
    TpParams p;
    Race lobby = Race::Unknown;
    std::optional<Race> seen;
    std::vector<UnitId> gas_crew;
    std::map<UnitId, uint32_t> idle_since;
    std::vector<FailedSite> failed_sites;
    std::map<UnitId, uint32_t> gas_seen;
    std::optional<std::pair<UnitId, uint32_t>> refinery_since;
    std::optional<uint32_t> last_gas, last_shop, last_research, last_tanks;
    std::set<std::pair<Tile, uint16_t>> prod_seen;
    std::map<UnitId, uint32_t> quiet;
    std::optional<uint16_t> order_sieging, order_unsieging;
    std::vector<uint16_t> gas_orders, mineral_orders;
    TpStats stats;

    TpState(TpParams params, const GameInfo& info);
    Matchup matchup() const;
};

class Placer {
public:
    explicit Placer(const StaticMap& map);
    template <class Ok>
    std::optional<Tile> find_padded(uint16_t ty, Pos near, const std::vector<UnitState>& units, const std::vector<std::pair<Tile, uint16_t>>& reserved,
                                    int32_t max_r, int32_t resource_pad, Ok ok) const;
    template <class Ok>
    std::optional<Tile> find_where(uint16_t ty, Pos near, const std::vector<UnitState>& units, const std::vector<std::pair<Tile, uint16_t>>& reserved,
                                   int32_t max_r, Ok ok) const {
        return find_padded(ty, near, units, reserved, max_r, RESOURCE_PAD, ok);
    }
    std::optional<Tile> find(uint16_t ty, Pos near, const std::vector<UnitState>& units, const std::vector<std::pair<Tile, uint16_t>>& reserved) const;
    template <class Ok>
    std::optional<Tile> first_fit(uint16_t ty, const std::vector<Tile>& candidates, const std::vector<UnitState>& units,
                                  const std::vector<std::pair<Tile, uint16_t>>& reserved, int32_t resource_pad, Ok ok) const;

private:
    std::vector<uint8_t> blocked(const std::vector<UnitState>& units, const std::vector<std::pair<Tile, uint16_t>>& reserved, int32_t resource_pad) const;
    bool fits(int32_t x, int32_t y, uint16_t w, uint16_t h, const std::vector<uint8_t>& blocked) const;

    BitGrid buildable_;
    uint16_t w_;
    uint16_t h_;
};

template <class Ok>
std::optional<Tile> Placer::find_padded(uint16_t ty, Pos near, const std::vector<UnitState>& units, const std::vector<std::pair<Tile, uint16_t>>& reserved,
                                        int32_t max_r, int32_t resource_pad, Ok ok) const {
    std::vector<uint8_t> b = blocked(units, reserved, resource_pad);
    Pos fp = footprint(ty);
    int32_t cx = near.x / 32, cy = near.y / 32;
    for (int32_t r = 2; r < max_r; ++r)
        for (int32_t dy = -r; dy <= r; ++dy)
            for (int32_t dx = -r; dx <= r; ++dx) {
                if ((dx < 0 ? -dx : dx) != r && (dy < 0 ? -dy : dy) != r) continue;
                int32_t x = cx + dx, y = cy + dy;
                if (fits(x, y, fp.x, fp.y, b) && ok(P(x, y))) return P(x, y);
            }
    return std::nullopt;
}

template <class Ok>
std::optional<Tile> Placer::first_fit(uint16_t ty, const std::vector<Tile>& candidates, const std::vector<UnitState>& units,
                                      const std::vector<std::pair<Tile, uint16_t>>& reserved, int32_t resource_pad, Ok ok) const {
    std::vector<uint8_t> b = blocked(units, reserved, resource_pad);
    Pos fp = footprint(ty);
    for (Tile t : candidates)
        if (fits(t.x, t.y, fp.x, fp.y, b) && ok(t)) return t;
    return std::nullopt;
}

struct Pending {
    uint16_t ty = 0;
    Tile tile;
    UnitId worker = 0;
    uint32_t issued = 0;
};

enum class DropPhaseKind : uint8_t { Load, Fly, Fight };
struct DropPhase {
    DropPhaseKind k = DropPhaseKind::Load;
    uint32_t since = 0;
};

struct Drop {
    UnitId ship = 0;
    std::vector<UnitId> squad;
    DropPhase phase;
    uint32_t last_order = 0;
};

using Mine = std::vector<const UnitState*>;
using Reserved = std::vector<std::pair<Tile, uint16_t>>;
using Cmds = std::vector<Command>;

struct Brain {
    Kit kit;
    uint8_t me = 0;
    std::vector<Tile> starts;
    BitGrid walkable;
    Placer placer;
    std::vector<Pending> pending;
    uint32_t last_supply_order = 0;
    std::map<UnitId, std::pair<Pos, uint16_t>> enemy_buildings;
    std::vector<bool> scouted;
    std::vector<uint32_t> cell_seen;
    uint16_t cells_w = 0;
    uint16_t cells_h = 0;
    uint32_t last_wave = 0;
    std::vector<UnitId> gas_crew;
    std::optional<UnitId> scout;
    bool scout_done = false;
    uint32_t scout_order = 0;
    std::vector<Drop> drops;
    uint32_t last_defend = 0;
    std::optional<Pos> home;
    Pos map_center;
    std::optional<ReactState> react;
    std::optional<TpState> tp;

    Brain(const GameInfo& info, Kit k, const MapHints& hints);

    Act act(const RawFrame& f);
    std::optional<ReactStats> react_stats() const;
    std::optional<TpStats> tp_stats() const;

    void update_memory(const RawFrame& f);
    std::optional<Pos> attack_target(const RawFrame& f, Pos from);
    std::optional<Pos> drop_target(const RawFrame& f, Pos from);

    std::optional<Tile> place(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const Reserved& reserved) const;
    bool order_build(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds);
    bool order_tech(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds);
    std::optional<UnitId> free_worker(const Mine& mine) const;

    void scouting(const RawFrame& f, const Mine& mine, UnitId id, const Mine& minerals, Cmds& cmds);
    void drop_step(const RawFrame& f, const Mine& mine, Pos base, Cmds& cmds);
    void defend(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& kept, Cmds& cmds);
    std::optional<std::pair<Pos, std::vector<UnitId>>> guard_order(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& kept) const;

    bool react_marines_attack() const;
    std::optional<int64_t> react_guard_radius() const;
    Reserved react_reserved_sites() const;
    std::optional<Branch> react_branch() const;
    std::vector<UnitId> react_busy() const;
    std::optional<bool> react_supply_low(const RawFrame& f, size_t depots) const;
    std::optional<std::pair<size_t, bool>> react_production(const RawFrame& f, const Mine& mine, size_t prod_count) const;
    bool natural_started(const Mine& mine) const;

    static std::vector<Pos> own_depots(const Mine& mine);
    std::optional<Pos> home_depot(const Mine& mine) const;
    std::vector<Tile> other_starts() const;
    void react_observe(const RawFrame& f, const Mine& mine);
    std::optional<ReactStats> teacher_stats() const;

    std::optional<Tile> bunker_site(const RawFrame& f, Pos center, Pos to, const Reserved& reserved) const;
    std::optional<Tile> main_bunker_site(const RawFrame& f, Pos center, Pos to, const Reserved& reserved) const;
    void plan_main_path(const RawFrame& f, Pos base);
    Pos bunker_facing(Pos center, std::optional<Pos> outer_of) const;
    std::pair<int32_t, int32_t> react_build(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds, int32_t& minerals);
    std::pair<Pos, Pos> defence_base(const Mine& mine, Pos main) const;
    bool order_build_at(uint16_t ty, Tile tile, const RawFrame& f, const Mine& mine, const std::vector<UnitId>& busy, Cmds& cmds);

    std::vector<UnitId> react_reserved_marines(const Mine& mine) const;
    std::vector<std::pair<UnitId, std::vector<UnitId>>> garrison(const Mine& mine) const;
    void react_marines(const RawFrame& f, const Mine& mine, Cmds& cmds);
    bool hold_marines(const Mine& mine, Cmds& cmds);

    void react_scouting(const RawFrame& f, const Mine& mine, const Mine& minerals, Cmds& cmds);
    void pick_scout(const RawFrame& f, const Mine& mine);

    void react_scvs(const RawFrame& f, const Mine& mine, const Mine& minerals, Cmds& cmds);
    void react_harass(const RawFrame& f, const Mine& mine, const Mine& minerals, Cmds& cmds);
    void react_resume(const RawFrame& f, const Mine& mine, Cmds& cmds);

    void tp_observe(const RawFrame& f, const Mine& mine);
    std::optional<std::optional<Pos>> tp_scout_target(const RawFrame& f, const UnitState& s, Tile main) const;
    Pos circle_point(Pos c, Pos pos, int64_t radius) const;

    std::vector<Pos> stale_cells() const;
    static size_t tanks_done(const Mine& mine);
    std::optional<Pos> tp_tank_spot(const Mine& mine) const;
    void tp_army(const RawFrame& f, const Mine& mine, const std::vector<UnitId>& kept, Cmds& cmds);

    std::vector<UnitId> tp_gas_crew() const;
    bool natural_done(const Mine& mine) const;
    void tp_idle(const RawFrame& f, const Mine& mine);
    Reserved tp_failed_sites() const;
    bool tp_idle_long(UnitId id, uint32_t frame) const;
    void tp_gas(const RawFrame& f, const Mine& mine, Cmds& cmds);
    std::optional<bool> tp_order_build(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds);
    std::pair<int32_t, int32_t> tp_build(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds, int32_t& minerals,
                                         int32_t& gas);
    int32_t tp_train(const RawFrame& f, const Mine& mine, int32_t& minerals, int32_t& gas, int32_t& supply_free, Cmds& cmds);
    std::optional<size_t> tp_marine_cap(const Mine& mine) const;
    std::optional<size_t> tp_max_workers(const Mine& mine) const;
    size_t tp_barracks_cap(const Mine& mine) const;
};

bool bunker_order_stale(const ReactParams& p, const Pending& q, const RawFrame& f, const Mine& mine);
bool clear_of_units(const RawFrame& f, Tile t);

Brain for_game_hints(const GameInfo& info, Build build, const MapHints& hints);

std::string debug_cmds(const std::vector<Command>& cmds);
uint64_t fnv1a64(const std::string& s);

bool decode_game_info(const void* msg, uint64_t len, GameInfo& out);
bool decode_raw_frame(const void* msg, uint64_t len, RawFrame& out);
std::vector<uint8_t> encode_act(const Act& act);
std::vector<uint8_t> encode_game_info(const GameInfo& info);
std::vector<uint8_t> encode_raw_frame(const RawFrame& f, uint16_t w, uint16_t h);

}
