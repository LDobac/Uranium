#include <algorithm>
#include <cstring>
#include <tuple>

#include "core.hpp"
#include "policy.hpp"

namespace ur::feat {

namespace {

template <class T>
bool read_array(const uint8_t* base, uint64_t len, const UrArray& a, std::vector<T>& out) {
    if (a.rec_size < sizeof(T)) return false;
    if (static_cast<uint64_t>(a.off) + static_cast<uint64_t>(a.n) * a.rec_size > len) return false;
    out.resize(a.n);
    for (uint32_t i = 0; i < a.n; ++i) std::memcpy(&out[i], base + a.off + static_cast<size_t>(i) * a.rec_size, sizeof(T));
    return true;
}

BitGrid grid(std::vector<uint8_t>&& bits, int w, int h) {
    BitGrid g;
    g.w = w;
    g.h = h;
    g.bits = std::move(bits);
    return g;
}

EffectKind bullet_kind(uint16_t b) {
    switch (b) {
        case policy::kBulletNukeDot: return EffectKind::NukeDot;
        case policy::kBulletPsionicStorm: return EffectKind::PsionicStorm;
        case policy::kBulletEmpMissile: return EffectKind::EmpShockwave;
        case policy::kBulletPlagueCloud: return EffectKind::Plague;
        case policy::kBulletEnsnare: return EffectKind::Ensnare;
        default: return EffectKind::Other;
    }
}

int race_index(uint8_t lobby) {
    switch (lobby) {
        case 0: return RACE_ZERG;
        case 1: return RACE_TERRAN;
        case 2: return RACE_PROTOSS;
        default: return RACE_UNKNOWN;
    }
}

int race_of_name(const std::string& r) {
    if (r == "Terran") return RACE_TERRAN;
    if (r == "Zerg") return RACE_ZERG;
    if (r == "Protoss") return RACE_PROTOSS;
    return RACE_UNKNOWN;
}

}

bool decode_frame(const void* msg, uint64_t len, const Tables& t, Frame& out) {
    if (msg == nullptr || ur_msg_check(msg, len) != UR_MSG_OK) return false;
    UrRawFrameMsg m;
    std::memcpy(&m, msg, sizeof(UrMsgHeader));
    if (m.header.kind != UR_MSG_RAW_FRAME || len < sizeof m) return false;
    std::memcpy(&m, msg, sizeof m);
    const uint8_t* base = static_cast<const uint8_t*>(msg);
    std::vector<UrEventRec> events;
    std::vector<UrEffectRec> effects;
    std::vector<uint8_t> vis, exp, creep;
    out.units.clear();
    if (!read_array(base, len, m.units, out.units) || !read_array(base, len, m.events, events) || !read_array(base, len, m.effects, effects) ||
        !read_array(base, len, m.visibility, vis) || !read_array(base, len, m.explored, exp) || !read_array(base, len, m.creep, creep))
        return false;
    out.frame = m.frame;
    out.w = m.width_tiles;
    out.h = m.height_tiles;
    out.self_state = m.self_state;
    std::stable_sort(out.units.begin(), out.units.end(),
                     [](const Unit& a, const Unit& b) { return policy::unit_order_key(a) < policy::unit_order_key(b); });
    out.destroyed.clear();
    for (const UrEventRec& e : events)
        if (e.kind == UR_EV_DESTROY && e.unit >= 0) out.destroyed.push_back(static_cast<uint32_t>(e.unit));
    out.effects.clear();
    for (const UrEffectRec& e : effects) out.effects.push_back(Effect{bullet_kind(e.bullet_type), e.x, e.y});
    for (const Unit& u : out.units) {
        if (u.type == t.ids.dark_swarm) out.effects.push_back(Effect{EffectKind::DarkSwarm, u.x, u.y});
        else if (u.type == t.ids.disruption_web) out.effects.push_back(Effect{EffectKind::DisruptionWeb, u.x, u.y});
    }
    out.visibility = grid(std::move(vis), out.w, out.h);
    out.explored = grid(std::move(exp), out.w, out.h);
    out.creep = grid(std::move(creep), out.w, out.h);
    return true;
}

bool decode_game_info(const void* msg, uint64_t len, GameInfo& out) {
    if (msg == nullptr || ur_msg_check(msg, len) != UR_MSG_OK) return false;
    UrGameInfoMsg m;
    std::memcpy(&m, msg, sizeof(UrMsgHeader));
    if (m.header.kind != UR_MSG_GAME_INFO || len < sizeof m) return false;
    std::memcpy(&m, msg, sizeof m);
    const uint8_t* base = static_cast<const uint8_t*>(msg);
    std::vector<UrPlayerRec> players;
    std::vector<uint8_t> walk, build, height;
    std::vector<UrTile> starts;
    if (!read_array(base, len, m.players, players) || !read_array(base, len, m.walkable, walk) || !read_array(base, len, m.buildable, build) ||
        !read_array(base, len, m.ground_height, height) || !read_array(base, len, m.start_locations, starts))
        return false;
    out = GameInfo{};
    out.self_player = m.self_player;
    out.map.w = m.width_tiles;
    out.map.h = m.height_tiles;
    out.map.walkable = grid(std::move(walk), out.map.w * 4, out.map.h * 4);
    out.map.buildable = grid(std::move(build), out.map.w, out.map.h);
    out.map.ground_height = std::move(height);
    for (const UrTile& s : starts) out.map.start_locations.push_back(Tile{s.x, s.y});
    for (const UrPlayerRec& p : players) out.players.push_back(PlayerInfo{p.id, p.race, p.is_self != 0, p.is_enemy != 0, p.start_x, p.start_y});
    return true;
}

bool make_map_info(const GameInfo& gi, const Precompute* pre, int map_family, MapInfo& out) {
    const StaticMap& s = gi.map;
    int w = s.w, h = s.h;
    if (w > MAP || h > MAP || w <= 0 || h <= 0) return false;
    out = MapInfo{};
    out.width = w;
    out.height = h;
    out.map_family = map_family;
    out.walkable.assign(CELLS, 0);
    out.buildable.assign(CELLS, 0);
    out.static_channels.assign(static_cast<size_t>(STATIC_CHANNELS) * CELLS, 0.0f);
    auto set = [&](int c, int x, int y) {
        if (x >= 0 && y >= 0 && x < MAP && y < MAP) out.static_channels[static_cast<size_t>(c) * CELLS + y * MAP + x] = 1.0f;
    };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = y * MAP + x;
            size_t hi = static_cast<size_t>(y) * w + x;
            uint8_t height = hi < s.ground_height.size() ? s.ground_height[hi] : 0;
            set(height <= 1 ? ch::HEIGHT_LOW : height <= 3 ? ch::HEIGHT_HIGH : ch::HEIGHT_VERY_HIGH, x, y);
            bool walk = false;
            for (int dy = 0; dy < 4 && !walk; ++dy)
                for (int dx = 0; dx < 4 && !walk; ++dx) walk = s.walkable.get(x * 4 + dx, y * 4 + dy);
            out.walkable[i] = walk;
            out.buildable[i] = s.buildable.get(x, y);
            if (walk) set(ch::WALKABLE, x, y);
            if (out.buildable[i]) set(ch::BUILDABLE, x, y);
            set(ch::VALID_MAP, x, y);
        }
    auto rect = [&](int c, const Tile& t) {
        for (int dy = 0; dy < 3; ++dy)
            for (int dx = 0; dx < 4; ++dx) set(c, t.x + dx, t.y + dy);
    };
    for (const Tile& t : s.start_locations) rect(ch::START_LOC, t);
    if (pre) {
        for (const Tile& t : pre->base_locs) rect(ch::BASE_LOC, t);
        for (const Tile& t : pre->chokes) set(ch::CHOKE, t.x, t.y);
        for (const Tile& t : pre->wall_candidates) set(ch::WALL_CANDIDATE, t.x, t.y);
        out.resources = pre->resources;
    }
    out.start_locations = s.start_locations;
    for (const PlayerInfo& p : gi.players) {
        if (!p.is_self || p.start_x < 0 || p.start_y < 0) continue;
        for (size_t i = 0; i < s.start_locations.size(); ++i)
            if (s.start_locations[i].x == p.start_x && s.start_locations[i].y == p.start_y) {
                out.self_start = static_cast<int>(i);
                break;
            }
        break;
    }
    return true;
}

std::pair<bool, ResTile> resource_tile(const Tables& t, uint16_t type, uint16_t x, uint16_t y) {
    const UnitType* ut = t.unit(type);
    if (!ut) return {false, {0, 0}};
    Unit u{};
    u.type = type;
    u.x = x;
    u.y = y;
    return {true, top_left(u, *ut)};
}

void memory_init(Memory& m, const GameInfo& gi, bool enemy_race_masked) {
    m = Memory{};
    m.self_player = gi.self_player;
    for (const PlayerInfo& p : gi.players)
        if (p.is_enemy) m.enemies.push_back(p.id);
    m.enemy_race = RACE_UNKNOWN;
    if (!enemy_race_masked)
        for (const PlayerInfo& p : gi.players)
            if (p.is_enemy) {
                m.enemy_race = race_index(p.race);
                break;
            }
    m.last_visible.assign(CELLS, NEVER);
}

void memory_observe(Memory& m, const Frame& f, const Tables& t, const MapInfo& map) {
    m.frame = f.frame;
    int w = std::min(f.w, MAP), h = std::min(f.h, MAP);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (f.visibility.get(x, y)) m.last_visible[y * MAP + x] = f.frame;
    std::map<uint16_t, uint16_t> counts;
    std::unordered_set<uint32_t> neutral_resources;
    std::unordered_set<uint32_t> visible_ids;
    for (const Unit& u : f.units) visible_ids.insert(u.id);
    for (const Unit& u : f.units) {
        const UnitType* ut = t.unit(u.type);
        if (!ut) continue;
        if (m.is_enemy(u.owner)) {
            ++counts[u.type];
            if (m.enemy_race == RACE_UNKNOWN) m.enemy_race = race_of_name(ut->race);
            if (ut->is_building()) m.enemy_buildings[u.id] = Remembered{u, f.frame};
        } else if (u.owner != m.self_player && ut->is_resource()) {
            ResTile key = top_left(u, *ut);
            neutral_resources.insert(u.id);
            m.resources_gone.erase(key);
            m.resources[key] = Remembered{u, f.frame};
        }
    }
    for (const auto& [ty, n] : counts) {
        uint16_t& v = m.enemy_max_seen[ty];
        v = std::max(v, n);
    }
    for (uint32_t id : f.destroyed) {
        m.enemy_buildings.erase(id);
        m.unit_last_action.erase(id);
        if (neutral_resources.count(id)) continue;
        for (auto it = m.resources.begin(); it != m.resources.end();) {
            if (it->second.unit.id == id) {
                m.resources_gone.insert(it->first);
                it = m.resources.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto it = m.enemy_buildings.begin(); it != m.enemy_buildings.end();) {
        const Unit& u = it->second.unit;
        if (visible_ids.count(it->first) || !f.visibility.get(u.x / 32, u.y / 32)) ++it;
        else it = m.enemy_buildings.erase(it);
    }
    for (auto it = m.resources.begin(); it != m.resources.end();) {
        const Unit& u = it->second.unit;
        bool missing = visible_ids.count(u.id) ? !neutral_resources.count(u.id) : f.visibility.get(u.x / 32, u.y / 32);
        if (missing) {
            m.resources_gone.insert(it->first);
            it = m.resources.erase(it);
        } else {
            ++it;
        }
    }
    for (const MapResource& r : map.resources) {
        auto [ok, k] = resource_tile(t, r.unit_type, r.x, r.y);
        if (!ok) continue;
        if (!m.resources.count(k) && f.visibility.get(r.x / 32, r.y / 32)) m.resources_gone.insert(k);
    }
}

}
