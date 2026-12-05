#include <cmath>
#include <deque>

#include "t0.hpp"

namespace ur::t0 {

namespace {

constexpr uint8_t kTypeBits[UNIT_TYPE_COUNT] = {
    35, 35, 35, 35, 35, 35, 35, 33, 39, 39, 35, 39, 39, 35, 39, 35, 35, 35, 35, 35, 35, 39, 39, 35, 35, 35, 35, 39, 39, 39, 35, 35, 35, 37,
    35, 17, 17, 19, 19, 19, 19, 17, 21, 23, 23, 23, 19, 23, 19, 23, 19, 19, 19, 19, 19, 23, 23, 23, 39, 21, 55, 51, 23, 51, 49, 51, 51, 51,
    51, 55, 55, 55, 55, 55, 51, 51, 51, 51, 51, 51, 55, 51, 55, 51, 55, 51, 55, 51, 55, 3, 3, 19, 19, 3, 7, 3, 3, 17, 55, 35, 35, 7, 39, 19,
    19, 1, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 3, 3, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49,
    49, 49, 49, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 49, 33, 17, 33, 49, 17, 33, 49, 17, 33, 49, 33, 17, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3};

}

uint8_t type_bits(uint16_t ty) { return ty < UNIT_TYPE_COUNT ? kTypeBits[ty] : 0; }

std::optional<Race> race_of(uint16_t ty) {
    switch ((type_bits(ty) >> 4) & 3) {
        case 1: return Race::Zerg;
        case 2: return Race::Terran;
        case 3: return Race::Protoss;
        default: return std::nullopt;
    }
}

bool is_mineral(uint16_t ty) { return ty == MINERAL_FIELDS[0] || ty == MINERAL_FIELDS[1] || ty == MINERAL_FIELDS[2]; }
bool is_resource(uint16_t ty) { return is_mineral(ty) || ty == GEYSER; }
bool is_building(uint16_t ty) { return ty >= 106 && ty <= 175 && ty != 153; }
bool is_resource_depot(uint16_t ty) { return ty == CC || ty == NEXUS || ty == HATCHERY || ty == LAIR || ty == HIVE; }
bool is_tank(uint16_t ty) { return ty == SIEGE_TANK || ty == SIEGE_TANK_SIEGED; }
bool is_worker(uint16_t ty) { return ty == SCV || ty == PROBE || ty == DRONE; }
bool is_refinery(uint16_t ty) { return ty == REFINERY || ty == EXTRACTOR || ty == ASSIMILATOR; }

int32_t cost(uint16_t ty) {
    switch (ty) {
        case DEPOT: case PYLON: case OVERLORD: return 100;
        case BARRACKS: case GATEWAY: return 150;
        case SPAWNING_POOL: return 200;
        case CC: case NEXUS: return 400;
        case HATCHERY: return 300;
        case REFINERY: case ASSIMILATOR: case BUNKER: return 100;
        case ZEALOT: return 100;
        case FACTORY: case SPIRE: case CYBERNETICS_CORE: return 200;
        case STARPORT: case LAIR: case CITADEL: case TEMPLAR_ARCHIVES: case SIEGE_TANK: return 150;
        case DROPSHIP: case MUTALISK: return 100;
        case CONTROL_TOWER: case MACHINE_SHOP: return 50;
        case DARK_TEMPLAR: return 125;
        default: return 50;
    }
}

int32_t gas_cost(uint16_t ty) {
    switch (ty) {
        case FACTORY: case STARPORT: case DROPSHIP: case LAIR: case MUTALISK: case CITADEL: case DARK_TEMPLAR: case SIEGE_TANK: return 100;
        case SPIRE: return 150;
        case TEMPLAR_ARCHIVES: return 200;
        case CONTROL_TOWER: case MACHINE_SHOP: return 50;
        default: return 0;
    }
}

int32_t supply_cost(uint16_t ty) {
    switch (ty) {
        case ZEALOT: case DARK_TEMPLAR: case MUTALISK: case DROPSHIP: case SIEGE_TANK: return 4;
        default: return 2;
    }
}

Pos tile_size(uint16_t ty) {
    switch (ty) {
        case CC: case BARRACKS: case NEXUS: case GATEWAY: case HATCHERY: case LAIR: case HIVE: return {4, 3};
        case DEPOT: case BUNKER: case SPAWNING_POOL: case CYBERNETICS_CORE: case CITADEL: case TEMPLAR_ARCHIVES: return {3, 2};
        case PYLON: case SPIRE: case CONTROL_TOWER: return {2, 2};
        case REFINERY: case EXTRACTOR: case ASSIMILATOR: case GEYSER: return {4, 2};
        default: break;
    }
    if (is_mineral(ty)) return {2, 1};
    if (is_building(ty)) return {4, 3};
    return {1, 1};
}

Pos footprint(uint16_t ty) {
    Pos s = tile_size(ty);
    if (ty == FACTORY || ty == STARPORT) return P(s.x + 2, s.y);
    return s;
}

Tile addon_tile(Tile parent) { return P(parent.x + 4, parent.y + 1); }

Tile building_tile(const UnitState& u) {
    Pos s = tile_size(u.unit_type);
    int32_t x = u.pos.x - s.x * 16, y = u.pos.y - s.y * 16;
    return P((x < 0 ? 0 : x) / 32, (y < 0 ? 0 : y) / 32);
}

bool done(const UnitState& u) { return u.has(flags::COMPLETED) && !u.has(flags::BEING_CONSTRUCTED) && u.remaining_build == 0; }

int64_t dist2(Pos a, Pos b) {
    int64_t dx = static_cast<int64_t>(a.x) - b.x, dy = static_cast<int64_t>(a.y) - b.y;
    return dx * dx + dy * dy;
}

Pos centroid(const std::vector<const UnitState*>& units) {
    uint64_t n = units.empty() ? 1 : units.size();
    uint64_t sx = 0, sy = 0;
    for (const UnitState* u : units) {
        sx += u->pos.x;
        sy += u->pos.y;
    }
    return P(static_cast<int64_t>(sx / n), static_cast<int64_t>(sy / n));
}

const UnitState* nearest(Pos p, const std::vector<const UnitState*>& units) {
    const UnitState* best = nullptr;
    int64_t bd = 0;
    for (const UnitState* u : units) {
        int64_t d = dist2(p, u->pos);
        if (best == nullptr || d < bd) {
            best = u;
            bd = d;
        }
    }
    return best;
}

Pos depot_center(Tile t) { return P(t.x * 32 + 64, t.y * 32 + 48); }
Pos bunker_center(Tile t) { return P(t.x * 32 + 48, t.y * 32 + 32); }
bool within(Pos a, Pos b, int64_t tiles) { return dist2(a, b) <= (tiles * TILE) * (tiles * TILE); }

namespace {
uint16_t to_u16(double v) {
    if (!(v > 0.0)) return 0;
    if (v >= 65535.0) return 65535;
    return static_cast<uint16_t>(v);
}
}

Pos toward(Pos from, Pos to, double tiles) {
    double dx = static_cast<double>(to.x) - static_cast<double>(from.x);
    double dy = static_cast<double>(to.y) - static_cast<double>(from.y);
    double sq = dx * dx;
    sq = sq + dy * dy;
    double len = std::sqrt(sq);
    if (len < 1.0) return from;
    double k = tiles * static_cast<double>(TILE) / len;
    double px = dx * k;
    double py = dy * k;
    px = static_cast<double>(from.x) + px;
    py = static_cast<double>(from.y) + py;
    return Pos{to_u16(std::round(px)), to_u16(std::round(py))};
}

std::vector<Tile> ground_path(const BitGrid& walk, Tile from, Tile to, const std::set<Tile>& solid) {
    int32_t w = walk.width / 4, h = walk.height / 4;
    if (w == 0 || h == 0) return {};
    auto idx = [&](int32_t x, int32_t y) { return static_cast<size_t>(y * w + x); };
    for (bool strict : {true, false}) {
        auto ok = [&](int32_t x, int32_t y) -> bool {
            if (x < 0 || y < 0 || x >= w || y >= h) return false;
            Tile t = P(x, y);
            if (t == from || t == to) return true;
            if (solid.count(t)) return false;
            bool all = true, any = false;
            for (int32_t dy = 0; dy < 4; ++dy)
                for (int32_t dx = 0; dx < 4; ++dx) {
                    bool c = walk.get(static_cast<uint16_t>(t.x * 4 + dx), static_cast<uint16_t>(t.y * 4 + dy));
                    all = all && c;
                    any = any || c;
                }
            return strict ? all : any;
        };
        int32_t fx = from.x, fy = from.y, tx = to.x, ty = to.y;
        if (!ok(fx, fy) || !ok(tx, ty)) return {};
        std::vector<uint32_t> prev(static_cast<size_t>(w) * h, UINT32_MAX);
        prev[idx(fx, fy)] = static_cast<uint32_t>(idx(fx, fy));
        std::deque<std::pair<int32_t, int32_t>> q{{fx, fy}};
        static const int32_t dirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
        while (!q.empty()) {
            auto [x, y] = q.front();
            q.pop_front();
            if (x == tx && y == ty) {
                std::vector<Tile> out{to};
                size_t i = idx(x, y);
                while (i != idx(fx, fy)) {
                    i = prev[i];
                    out.push_back(P(static_cast<int32_t>(i) % w, static_cast<int32_t>(i) / w));
                }
                std::vector<Tile> rev(out.rbegin(), out.rend());
                return rev;
            }
            for (const auto& d : dirs) {
                int32_t nx = x + d[0], ny = y + d[1];
                if (!ok(nx, ny) || prev[idx(nx, ny)] != UINT32_MAX || (d[0] != 0 && d[1] != 0 && !(ok(x + d[0], y) && ok(x, y + d[1])))) continue;
                prev[idx(nx, ny)] = static_cast<uint32_t>(idx(x, y));
                q.emplace_back(nx, ny);
            }
        }
    }
    return {};
}

int64_t pick_key(bool rings, Pos a, Pos b) {
    if (rings) return static_cast<int64_t>(std::sqrt(static_cast<double>(dist2(a, b)))) / 128;
    return dist2(a, b);
}

int64_t pick_key_id(bool by_id, Pos a, Pos b) { return by_id ? 0 : dist2(a, b); }

Pos snap(Pos p) { return P(p.x / 128 * 128 + 64, p.y / 128 * 128 + 64); }

int64_t octant(int64_t dx, int64_t dy) {
    if (dx == 0 && dy == 0) return 0;
    int64_t ax = dx < 0 ? -dx : dx, ay = dy < 0 ? -dy : dy;
    int64_t j;
    if ((ay + ax) * (ay + ax) < 2 * ax * ax) j = 0;
    else if (ay > ax && (ay - ax) * (ay - ax) > 2 * ax * ax) j = 2;
    else j = 1;
    if (dx >= 0 && dy >= 0) return j;
    if (dx < 0 && dy >= 0) return 4 - j;
    if (dx < 0) return -(4 - j);
    return -j;
}

bool due_on(bool aligned, std::optional<uint32_t> last, uint32_t frame, uint32_t every) {
    if (aligned) return frame % every < STEP_FRAMES && (!last || frame / every != *last / every);
    return !last || frame >= *last + every;
}

const char* build_name(Build b) {
    static const char* names[] = {"standard", "zerg_rush", "terran_drop", "protoss_dt", "zerg_muta", "terran_react", "terran_tp"};
    return names[static_cast<int>(b)];
}

const char* build_id_tag(Build b) {
    static const char* tags[] = {nullptr, "rush", "drop", "dt", "muta", "react", "tp"};
    return tags[static_cast<int>(b)];
}

std::optional<Race> build_race(Build b) {
    switch (b) {
        case Build::Standard: return std::nullopt;
        case Build::ZergRush: case Build::ZergMuta: return Race::Zerg;
        case Build::TerranDrop: case Build::TerranReact: case Build::TerranTp: return Race::Terran;
        case Build::ProtossDt: return Race::Protoss;
    }
    return std::nullopt;
}

bool needs_map_hints(Build b) { return b == Build::TerranReact || b == Build::TerranTp; }

Build for_lobby(Build b, const GameInfo& info) {
    std::optional<Race> enemy;
    for (const PlayerInfo& p : info.players)
        if (p.is_enemy) {
            enemy = p.race;
            break;
        }
    if (b == Build::TerranTp && enemy == Race::Zerg) return Build::TerranReact;
    return b;
}

Kit Kit::terran() { return Kit{}; }

Kit Kit::protoss() {
    Kit k;
    k.race = Race::Protoss;
    k.worker = PROBE;
    k.max_workers = 20;
    k.supply = {false, PYLON};
    k.production = GATEWAY;
    k.production_cap = 3;
    k.production_at_workers[0] = 10;
    k.production_at_workers[1] = 13;
    k.production_at_workers[2] = 15;
    k.army = ZEALOT;
    k.first_wave = 6;
    k.attacker = ZEALOT;
    return k;
}

Kit Kit::zerg() {
    Kit k;
    k.race = Race::Zerg;
    k.worker = DRONE;
    k.max_workers = 14;
    k.supply = {true, OVERLORD};
    k.production = SPAWNING_POOL;
    k.production_cap = 1;
    k.production_at_workers[0] = 9;
    k.production_at_workers[1] = USIZE_MAX;
    k.production_at_workers[2] = USIZE_MAX;
    k.army = ZERGLING;
    k.first_wave = 12;
    k.attacker = ZERGLING;
    return k;
}

Kit Kit::zerg_rush() {
    Kit k = zerg();
    k.max_workers = 6;
    k.production_at_workers[0] = 5;
    k.production_at_workers[1] = USIZE_MAX;
    k.production_at_workers[2] = USIZE_MAX;
    k.first_wave = 6;
    return k;
}

Kit Kit::zerg_muta() {
    Kit k = zerg();
    k.max_workers = 16;
    k.first_wave = 5;
    k.attacker = MUTALISK;
    k.army_cap = 6;
    k.tech = {EXTRACTOR, LAIR, SPIRE};
    k.gas_workers = 3;
    k.special = Special{LARVA, MUTALISK, USIZE_MAX};
    k.defend = true;
    return k;
}

Kit Kit::protoss_dt() {
    Kit k = protoss();
    k.production_cap = 2;
    k.first_wave = 2;
    k.attacker = DARK_TEMPLAR;
    k.army_cap = 3;
    k.tech = {ASSIMILATOR, CYBERNETICS_CORE, CITADEL, TEMPLAR_ARCHIVES};
    k.gas_workers = 3;
    k.special = Special{GATEWAY, DARK_TEMPLAR, USIZE_MAX};
    k.defend = true;
    return k;
}

Kit Kit::terran_drop() {
    Kit k = terran();
    k.production_cap = 2;
    k.production_at_workers[0] = 10;
    k.production_at_workers[1] = 16;
    k.production_at_workers[2] = USIZE_MAX;
    k.tech = {REFINERY, FACTORY, STARPORT, CONTROL_TOWER};
    k.gas_workers = 3;
    k.special = Special{STARPORT, DROPSHIP, 2};
    k.tactic = Tactic::Drop;
    k.scout = true;
    k.defend = true;
    return k;
}

Kit Kit::terran_react() {
    Kit k = terran();
    k.defend = true;
    k.react = ReactParams{};
    return k;
}

Kit Kit::terran_tp() {
    Kit k = terran();
    TpParams tp;
    k.defend = true;
    k.react = tp.react_params();
    k.tp = tp;
    return k;
}

Kit Kit::for_build(Race race, Build build) {
    Build b = build_race(build) == race ? build : Build::Standard;
    switch (b) {
        case Build::ZergRush: return zerg_rush();
        case Build::ZergMuta: return zerg_muta();
        case Build::TerranDrop: return terran_drop();
        case Build::ProtossDt: return protoss_dt();
        case Build::TerranReact: return terran_react();
        case Build::TerranTp: return terran_tp();
        case Build::Standard: break;
    }
    if (race == Race::Protoss) return protoss();
    if (race == Race::Zerg) return zerg();
    return terran();
}

Placer::Placer(const StaticMap& map) : buildable_(map.buildable), w_(map.width_tiles), h_(map.height_tiles) {}

std::optional<Tile> Placer::find(uint16_t ty, Pos near, const std::vector<UnitState>& units, const Reserved& reserved) const {
    return find_where(ty, near, units, reserved, 24, [](Tile) { return true; });
}

std::vector<uint8_t> Placer::blocked(const std::vector<UnitState>& units, const Reserved& reserved, int32_t resource_pad) const {
    std::vector<uint8_t> b(static_cast<size_t>(w_) * h_, 0);
    auto mark = [&](int32_t x0, int32_t y0, int32_t w, int32_t h, int32_t pad) {
        for (int32_t y = y0 - pad; y < y0 + h + pad; ++y)
            for (int32_t x = x0 - pad; x < x0 + w + pad; ++x)
                if (x >= 0 && y >= 0 && static_cast<uint16_t>(x) < w_ && static_cast<uint16_t>(y) < h_ && x < 65536 && y < 65536)
                    b[static_cast<size_t>(y) * w_ + static_cast<size_t>(x)] = 1;
    };
    for (const UnitState& u : units) {
        if (is_resource(u.unit_type) || is_building(u.unit_type)) {
            Tile t = building_tile(u);
            Pos s = footprint(u.unit_type);
            int32_t pad = is_resource(u.unit_type) ? resource_pad : 1;
            mark(t.x, t.y, s.x, s.y, pad);
        }
    }
    for (const auto& [t, rty] : reserved) {
        Pos s = footprint(rty);
        mark(t.x, t.y, s.x, s.y, 1);
    }
    return b;
}

bool Placer::fits(int32_t x, int32_t y, uint16_t w, uint16_t h, const std::vector<uint8_t>& blocked) const {
    if (x < 1 || y < 1 || x + static_cast<int32_t>(w) >= static_cast<int32_t>(w_) || y + static_cast<int32_t>(h) >= static_cast<int32_t>(h_)) return false;
    for (int32_t ty = y; ty < y + static_cast<int32_t>(h); ++ty)
        for (int32_t tx = x; tx < x + static_cast<int32_t>(w); ++tx)
            if (!buildable_.get(static_cast<uint16_t>(tx), static_cast<uint16_t>(ty)) || blocked[static_cast<size_t>(ty) * w_ + static_cast<size_t>(tx)])
                return false;
    return true;
}

uint32_t pool_start_frame(uint32_t frame, uint16_t hp) {
    uint32_t extra = static_cast<uint32_t>(hp > 75 ? hp - 75 : 0) * 16 / 9;
    return frame > extra ? frame - extra : 0;
}

std::vector<RushRule> rush_rules(const ReactParams& p, const RawFrame& f, uint8_t me, const RuleContext& cx) {
    std::vector<RushRule> out;
    if (f.frame >= p.judge_until) return out;
    Mine enemies;
    for (const UnitState& u : f.units)
        if (is_enemy(u, me)) enemies.push_back(&u);
    Mine pools;
    for (const UnitState* u : enemies)
        if (u->unit_type == SPAWNING_POOL) pools.push_back(u);
    bool any = false;
    for (const UnitState* u : pools)
        if (!u->has(flags::COMPLETED) && pool_start_frame(f.frame, u->hp) <= p.pool_start_max) any = true;
    if (any) out.push_back(RushRule::PoolStart);
    bool pool_done = false;
    for (const UnitState* u : pools)
        if (u->has(flags::COMPLETED)) pool_done = true;
    if (f.frame < p.pool_done_before && pool_done) out.push_back(RushRule::PoolDone);
    size_t lings = 0;
    for (const UnitState* u : enemies)
        if (u->unit_type == ZERGLING) ++lings;
    if ((f.frame < p.lings_before && lings >= p.lings_min) || (f.frame < p.lings_many_before && lings >= p.lings_many)) out.push_back(RushRule::Lings);
    size_t near_army = 0;
    for (const UnitState* u : enemies) {
        if (!is_army_type(u->unit_type)) continue;
        for (Pos d : cx.depots)
            if (within(u->pos, d, p.army_radius)) {
                ++near_army;
                break;
            }
    }
    if (near_army >= p.army_min) out.push_back(RushRule::Army);
    const UnitState* start_hatchery = nullptr;
    for (const UnitState* h : enemies) {
        if (!is_resource_depot(h->unit_type)) continue;
        bool at_start = false;
        for (Tile s : cx.starts)
            if (within(h->pos, depot_center(s), p.main_radius)) at_start = true;
        if (at_start) {
            start_hatchery = h;
            break;
        }
    }
    if (start_hatchery && cx.scout && !pools.empty()) {
        const UnitState* h = start_hatchery;
        bool only = true;
        for (Pos k : cx.known_hatcheries)
            if (!within(k, h->pos, 2)) only = false;
        if (within(*cx.scout, h->pos, p.main_look) && only) {
            size_t drones = 0;
            for (const UnitState* u : enemies)
                if (u->unit_type == DRONE && within(u->pos, h->pos, p.main_drones_radius)) ++drones;
            if (f.frame < p.main_before && drones <= p.drones_max) out.push_back(RushRule::Drones);
            if (f.frame >= p.one_base_from && f.frame < p.one_base_before && pool_done && !cx.extractor_seen) out.push_back(RushRule::OneBase);
        }
    }
    return out;
}

std::vector<TpRule> tp_rules(const TpParams& p, const RawFrame& f, uint8_t me, const TpContext& cx) {
    std::vector<TpRule> out;
    if (f.frame >= p.judge_until) return out;
    Mine enemies;
    for (const UnitState& u : f.units)
        if (is_enemy(u, me)) enemies.push_back(&u);
    auto count = [&](uint16_t ty) {
        size_t n = 0;
        for (const UnitState* u : enemies)
            if (u->unit_type == ty) ++n;
        return n;
    };
    auto proxy = [&](uint16_t depot, uint16_t prod) {
        if (!(f.frame >= p.proxy_from && f.frame < p.proxy_before) || !cx.scout) return false;
        Pos sc = *cx.scout;
        for (const UnitState* d : enemies) {
            if (d->unit_type != depot || !within(sc, d->pos, p.proxy_look)) continue;
            for (Tile s : cx.starts)
                if (within(d->pos, depot_center(s), p.main_radius) && !cx.prod_seen.count({s, prod})) return true;
        }
        return false;
    };
    if (f.frame < p.prod_before && count(GATEWAY) >= p.prod_min) out.push_back(TpRule::Gates);
    if (f.frame < p.units_before && count(ZEALOT) >= p.zealots_min) out.push_back(TpRule::Zealots);
    if (proxy(NEXUS, GATEWAY)) out.push_back(TpRule::ProxyGate);
    if (f.frame < p.prod_before && count(BARRACKS) >= p.prod_min) out.push_back(TpRule::Rax);
    if (f.frame < p.units_before && count(MARINE) >= p.marines_min) out.push_back(TpRule::Marines);
    if (proxy(CC, BARRACKS)) out.push_back(TpRule::ProxyRax);
    size_t near_army = 0;
    for (const UnitState* u : enemies) {
        if (!is_army_type(u->unit_type)) continue;
        for (Pos d : cx.depots)
            if (within(u->pos, d, p.army_radius)) {
                ++near_army;
                break;
            }
    }
    if (near_army >= p.army_min) out.push_back(TpRule::Army);
    return out;
}

ReactState::ReactState(ReactParams params, const MapHints& hints, std::optional<Pos> home, const std::vector<Tile>& starts)
    : p(params), chokes(hints.chokes) {
    if (home) {
        const Tile* best = nullptr;
        std::tuple<int64_t, Tile> bk;
        for (const Tile& b : hints.base_locs) {
            bool near_start = false;
            for (Tile s : starts) {
                int64_t ddx = static_cast<int64_t>(b.x) - s.x, ddy = static_cast<int64_t>(b.y) - s.y;
                if ((ddx < 0 ? -ddx : ddx) <= 4 && (ddy < 0 ? -ddy : ddy) <= 4) near_start = true;
            }
            if (near_start) continue;
            std::tuple<int64_t, Tile> k{dist2(depot_center(b), *home), b};
            if (best == nullptr || k < bk) {
                best = &b;
                bk = k;
            }
        }
        if (best) natural = *best;
    }
}

TpState::TpState(TpParams params, const GameInfo& info) : p(params) {
    lobby = Race::Unknown;
    for (const PlayerInfo& q : info.players)
        if (q.is_enemy) {
            lobby = q.race;
            break;
        }
    order_sieging = ORDER_SIEGING;
    order_unsieging = ORDER_UNSIEGING;
    gas_orders = {ORDER_MOVE_TO_GAS, ORDER_WAIT_FOR_GAS, ORDER_HARVEST_GAS, ORDER_RETURN_GAS};
    mineral_orders = {ORDER_MOVE_TO_MINERALS, ORDER_WAIT_FOR_MINERALS, ORDER_MINING_MINERALS, ORDER_RETURN_MINERALS};
}

Matchup TpState::matchup() const {
    if (lobby == Race::Protoss) return Matchup::Protoss;
    if ((lobby == Race::Random || lobby == Race::Unknown) && seen == Race::Protoss) return Matchup::Protoss;
    return Matchup::Terran;
}

bool CmdOrder::operator==(const CmdOrder& o) const {
    if (k != o.k) return false;
    switch (k) {
        case Ord::Move: case Ord::Attack: case Ord::RightClick: return target == o.target;
        case Ord::Patrol: case Ord::Land: return pos == o.pos;
        case Ord::UnloadAll: return has_pos == o.has_pos && (!has_pos || pos == o.pos);
        case Ord::Load: case Ord::Repair: case Ord::Gather: case Ord::Unload: return id == o.id;
        case Ord::UseTech: return tech == o.tech && has_target == o.has_target && (!has_target || target == o.target);
        default: return true;
    }
}

bool Command::operator==(const Command& o) const {
    if (kind != o.kind) return false;
    switch (kind) {
        case CmdKind::Unit: return units == o.units && order == o.order && queued == o.queued;
        case CmdKind::Build: return unit == o.unit && type == o.type && tile == o.tile;
        case CmdKind::Cancel: return unit == o.unit && cancel == o.cancel;
        case CmdKind::SetRally: return unit == o.unit && target == o.target;
        default: return unit == o.unit && type == o.type;
    }
}

}
