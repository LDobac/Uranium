#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "tables.hpp"
#include "uranium/feat.h"
#include "uranium/proto.h"

namespace ur::feat {

constexpr int MAP = 128;
constexpr int CELLS = MAP * MAP;
constexpr int N_MAX = 512;
constexpr int ENTITY_CAT = 4;
constexpr int ENTITY_CONT = 76;
constexpr int SPATIAL = 26;
constexpr int K = 50;
constexpr int L = 8;
constexpr int ORDERS = 190;
constexpr int STATIC_CHANNELS = 10;
constexpr int CONT_POS = 6;
constexpr int CONT_VEL = 40;
constexpr int CONT_ANGLE = 42;

constexpr int OWNER_SELF = 0;
constexpr int OWNER_ENEMY = 1;
constexpr int OWNER_NEUTRAL = 2;

constexpr int RACE_TERRAN = 0;
constexpr int RACE_PROTOSS = 1;
constexpr int RACE_ZERG = 2;
constexpr int RACE_UNKNOWN = 3;

constexpr uint32_t UNSEEN_RESOURCE_ID = 0xFFFF0000u;
constexpr uint32_t NEVER = 0xFFFFFFFFu;
constexpr uint8_t NEUTRAL_PLAYER = 11;

namespace ch {
constexpr int HEIGHT_LOW = 0, HEIGHT_HIGH = 1, HEIGHT_VERY_HIGH = 2, WALKABLE = 3, BUILDABLE = 4, START_LOC = 5, BASE_LOC = 6, CHOKE = 7,
              WALL_CANDIDATE = 8, VALID_MAP = 9, VISIBLE_NOW = 10, EXPLORED = 11, LAST_SEEN_AGE = 12, CREEP = 13, OWN_BUILDING = 14,
              ENEMY_BUILDING = 15, OWN_GROUND = 16, OWN_AIR = 17, ENEMY_GROUND = 18, ENEMY_AIR = 19, HAZARD_STORM = 20, HAZARD_SWARM = 21,
              HAZARD_WEB = 22, HAZARD_NUKE = 23, HAZARD_OTHER = 24, SCANNER = 25;
}

namespace cap {
constexpr int can_move = 0, can_attack = 1, is_worker = 2, can_be_loaded = 3, is_transport_loaded = 4, can_stim = 5, can_siege = 6,
              can_unsiege = 7, can_cloak = 8, can_decloak = 9, can_lay_mine = 10, can_cast_lockdown = 11, can_cast_nuke = 12, can_heal = 13,
              can_cast_restoration = 14, can_cast_flare = 15, can_cast_matrix = 16, can_cast_emp = 17, can_cast_irradiate = 18,
              can_cast_yamato = 19, can_lift = 20, can_land_noncc = 21, can_land_cc = 22, can_rally = 23, addon_capable_cc = 24,
              addon_capable_factory = 25, addon_capable_starport = 26, addon_capable_scifac = 27, can_cancel_construction = 28,
              can_cancel_train = 29, can_cancel_research = 30, can_cancel_upgrade = 31, can_cancel_addon = 32, attackable_enemy = 33,
              any_unit = 34, own_unit = 35, target_resource = 36, repairable = 37, lockdownable = 38, healable = 39, restorable = 40,
              flarable = 41, irradiatable = 42, matrixable = 43, yamato_target = 44, loadable_transport = 45, can_right_click_unit = 46,
              loaded_unit = 47, can_stop = 48, can_unload_pos = 49;
}

namespace loc {
constexpr int any = 0, walkable = 1, b43 = 2, b32 = 3, b22 = 4, cc_slot = 5, refinery_slot = 6, landable_4x3 = 7;
}

namespace fl {
constexpr uint32_t COMPLETED = 1u << 0, CONSTRUCTING = 1u << 1, SIEGED = 1u << 2, BURROWED = 1u << 3, CLOAKED = 1u << 4, DETECTED = 1u << 5,
                   LIFTED = 1u << 6, CARRYING = 1u << 8, LOADED = 1u << 9, IDLE = 1u << 10, UNDER_ATTACK = 1u << 11;
}

namespace tm {
constexpr int LOCKDOWN = 0, IRRADIATE = 1, MATRIX = 2, STASIS = 3, PLAGUE = 4, ENSNARE = 5, MAELSTROM = 6, STIM = 7;
}

enum class EffectKind : uint8_t { PsionicStorm, DarkSwarm, DisruptionWeb, NukeDot, EmpShockwave, Irradiate, Plague, Ensnare, Other };

struct Effect {
    EffectKind kind;
    uint16_t x, y;
};

struct BitGrid {
    int w = 0, h = 0;
    std::vector<uint8_t> bits;
    bool get(int x, int y) const {
        if (x < 0 || y < 0 || x >= w || y >= h) return false;
        size_t i = static_cast<size_t>(y) * w + x;
        return (i >> 3) < bits.size() && ((bits[i >> 3] >> (i & 7)) & 1u) != 0;
    }
};

using Unit = UrUnitRec;

inline bool has(const Unit& u, uint32_t f) { return (u.flags & f) != 0; }
inline bool loaded(const Unit& u) { return has(u, fl::LOADED) || u.loaded_in >= 0; }
inline bool disabled(const Unit& u) { return u.timers[tm::LOCKDOWN] > 0 || u.timers[tm::STASIS] > 0 || u.timers[tm::MAELSTROM] > 0; }

struct Frame {
    uint32_t frame = 0;
    int w = 0, h = 0;
    UrPlayerStateRec self_state{};
    std::vector<Unit> units;
    std::vector<uint32_t> destroyed;
    std::vector<Effect> effects;
    BitGrid visibility, explored, creep;
};

struct MapResource {
    uint16_t unit_type;
    uint16_t x, y;
    uint32_t amount;
};

struct Tile {
    uint16_t x, y;
    bool operator==(const Tile& o) const { return x == o.x && y == o.y; }
};

struct StaticMap {
    int w = 0, h = 0;
    BitGrid walkable;
    BitGrid buildable;
    std::vector<uint8_t> ground_height;
    std::vector<Tile> start_locations;
};

struct PlayerInfo {
    uint8_t id;
    uint8_t race;
    bool is_self, is_enemy;
    int32_t start_x, start_y;
};

struct GameInfo {
    StaticMap map;
    uint8_t self_player = 0;
    std::vector<PlayerInfo> players;
};

struct Precompute {
    std::vector<Tile> base_locs, chokes, wall_candidates;
    std::vector<MapResource> resources;
};

struct MapInfo {
    int width = 0, height = 0;
    std::vector<float> static_channels;
    std::vector<uint8_t> walkable, buildable;
    std::vector<Tile> start_locations;
    int self_start = -1;
    int map_family = 0;
    std::vector<MapResource> resources;
    bool in_map(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
};

struct Remembered {
    Unit unit;
    uint32_t seen_frame;
};

using ResTile = std::pair<int, int>;

struct Memory {
    uint8_t self_player = 0;
    std::vector<uint8_t> enemies;
    int enemy_race = RACE_UNKNOWN;
    bool replay_labels = false;
    std::map<uint32_t, Remembered> enemy_buildings;
    std::map<ResTile, Remembered> resources;
    std::set<ResTile> resources_gone;
    std::map<uint16_t, uint16_t> enemy_max_seen;
    std::unordered_map<uint32_t, uint16_t> unit_last_action;
    int last_action = -1;
    bool last_action_unknown = false;
    uint32_t frame = 0;
    std::vector<uint32_t> last_visible;
    bool is_enemy(uint8_t owner) const {
        for (uint8_t e : enemies)
            if (e == owner) return true;
        return false;
    }
};

struct Entity {
    Unit unit;
    int owner;
    bool remembered;
    uint32_t seen_frame;
};

inline int fdiv(int a, int b) {
    int q = a / b, r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

inline std::pair<int, int> top_left(const Unit& u, const UnitType& t) {
    return {fdiv(static_cast<int>(u.x) - t.tile_width * 16, 32), fdiv(static_cast<int>(u.y) - t.tile_height * 16, 32)};
}

struct World {
    const Frame& frame;
    const Memory& mem;
    const MapInfo& map;
    const Tables& t;
    std::vector<Entity> entities;
    std::unordered_map<uint16_t, uint32_t> own_completed;
    std::unordered_map<uint32_t, int> cargo;
    std::unordered_map<uint32_t, uint16_t> addon_of;
    bool nuke_ready = false;
    std::vector<uint8_t> blocked;

    World(const Frame& f, const Memory& m, const MapInfo& mi, const Tables& tb);
    const UnitType* ty(const Unit& u) const { return t.unit(u.type); }
    bool researched(int tech) const;
    uint16_t tech_energy(int tech) const;
    bool has_completed(int type) const {
        auto it = own_completed.find(static_cast<uint16_t>(type));
        return it != own_completed.end() && it->second > 0;
    }
    bool building_addon(const Unit& u) const;
    bool addon_incomplete(const Unit& b) const;
    int queue_len(const Unit& u) const {
        int n = 0;
        for (uint16_t q : u.build_queue) n += q != t.ids.none;
        return n;
    }
    std::vector<const Unit*> producers(int producer, int need_addon, bool research) const;
};

using Caps = std::array<uint8_t, K>;

Caps unit_caps(const World& w, const Entity& e);
std::vector<uint8_t> loc_masks(const World& w);
std::vector<uint8_t> type_mask(const World& w, const std::vector<Caps>& caps, const std::vector<uint8_t>& locs);
std::vector<const Unit*> pick_building_candidates(const World& w, const Action& a);
std::vector<const Unit*> worker_candidates(const World& w);
const Unit* pick_worker(const World& w, int tx, int ty);

bool decode_frame(const void* msg, uint64_t len, const Tables& t, Frame& out);
bool decode_game_info(const void* msg, uint64_t len, GameInfo& out);
bool make_map_info(const GameInfo& gi, const Precompute* pre, int map_family, MapInfo& out);
void memory_init(Memory& m, const GameInfo& gi, bool enemy_race_masked);
void memory_observe(Memory& m, const Frame& f, const Tables& t, const MapInfo& map);
std::pair<bool, ResTile> resource_tile(const Tables& t, uint16_t type, uint16_t x, uint16_t y);

Precompute precompute(const Tables& t, const StaticMap& map, const std::vector<MapResource>& resources);
bool chk_resources(const Tables& t, const uint8_t* chk, size_t len, std::vector<MapResource>& out);

int hazard_radius(EffectKind k);
void position_features(float px, float py, int width, int height, float* out);
int32_t cell_of_pixel(float px, float py, int w, int h);

}
