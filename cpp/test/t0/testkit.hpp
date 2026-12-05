#pragma once

#include "t0_test.hpp"

namespace ur::t0::kit {

constexpr Tile OURS{10, 10};
constexpr Tile THEIRS{110, 110};
constexpr Tile NATURAL{10, 26};
constexpr uint16_t DRAGOON = 66;

inline GameInfo info(Race enemy = Race::Zerg) {
    GameInfo g;
    g.map_w = 128;
    g.map_h = 128;
    g.self_player = 0;
    PlayerInfo a;
    a.id = 0;
    a.race = Race::Terran;
    a.start_tile = OURS;
    a.is_self = true;
    PlayerInfo b;
    b.id = 1;
    b.race = enemy;
    b.is_enemy = true;
    g.players = {a, b};
    g.static_map.width_tiles = 128;
    g.static_map.height_tiles = 128;
    g.static_map.walkable = BitGrid::filled(512, 512);
    g.static_map.buildable = BitGrid::filled(128, 128);
    g.static_map.start_locations = {OURS, THEIRS};
    return g;
}

inline MapHints hints() { return MapHints{{OURS, THEIRS, NATURAL, Tile{60, 60}}, {Tile{24, 10}, Tile{10, 40}, Tile{100, 100}}}; }

inline UnitState unit(UnitId id, uint16_t ty, Pos pos) {
    UnitState u;
    u.id = id;
    u.owner = 0;
    u.unit_type = ty;
    u.pos = pos;
    u.hp = 40;
    u.flags = flags::COMPLETED | flags::IDLE;
    return u;
}

inline UnitState owned(uint8_t owner, UnitState u) {
    u.owner = owner;
    return u;
}

inline UnitState enemy(UnitId id, uint16_t ty, Pos pos) { return owned(1, unit(id, ty, pos)); }

inline UnitState with_flags(uint32_t fl, UnitState u) {
    u.flags = fl;
    return u;
}

inline UnitState with_hp(uint16_t hp, UnitState u) {
    u.hp = hp;
    return u;
}

inline RawFrame frame(uint32_t n, std::vector<UnitState> units, int32_t minerals, uint16_t supply_used, uint16_t supply_total = 60) {
    RawFrame f;
    f.frame = n;
    f.self_state.minerals = minerals;
    f.self_state.supply_used = supply_used;
    f.self_state.supply_total = supply_total;
    f.units = std::move(units);
    f.visibility = BitGrid::filled(128, 128);
    f.creep = BitGrid::make(128, 128);
    return f;
}

inline RawFrame dark(RawFrame f) {
    f.visibility = BitGrid::make(128, 128);
    return f;
}

inline Pos home() { return depot_center(OURS); }

inline std::vector<UnitState> base(uint32_t scvs) {
    Pos h = home();
    std::vector<UnitState> v = {
        unit(1, CC, h),
        unit(2, BARRACKS, P(h.x + 200, h.y + 160)),
        owned(11, unit(3, 176, P(h.x - 200, h.y))),
        unit(6, DEPOT, P(h.x - 48, h.y - 160)),
        unit(7, DEPOT, P(h.x + 80, h.y - 160)),
    };
    for (uint32_t i = 0; i < scvs; ++i) v.push_back(unit(100 + i, SCV, P(h.x - 100, h.y + 10 * i)));
    return v;
}

inline std::vector<UnitState> cc_only(uint32_t scvs, uint32_t step = 10) {
    Pos h = home();
    std::vector<UnitState> v = {unit(1, CC, h), owned(11, unit(3, 176, P(h.x - 200, h.y)))};
    for (uint32_t i = 0; i < scvs; ++i) v.push_back(unit(100 + i, SCV, P(h.x - 100, h.y + step * i)));
    return v;
}

inline Brain react_teacher() { return Brain(info(), Kit::for_build(Race::Terran, Build::TerranReact), hints()); }

RawFrame golden_frame(uint32_t n);

}
