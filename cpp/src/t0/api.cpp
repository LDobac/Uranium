#include <algorithm>
#include <cstring>
#include <memory>
#include <new>

#include "../layout.hpp"
#include "t0.hpp"
#include "testkit.hpp"
#include "uranium/proto.h"
#include "uranium/t0.h"

namespace ur::t0 {

namespace kit {

RawFrame golden_frame(uint32_t n) {
    Pos h = home();
    uint32_t scvs = std::min<uint32_t>(4 + n / 300, 22);
    std::vector<UnitState> u = n < 1600 ? cc_only(scvs, 4) : base(scvs);
    if (n >= 2800 && n < 3100) {
        Pos m = depot_center(THEIRS);
        u.push_back(enemy(80, HATCHERY, m));
        u.push_back(enemy(81, SPAWNING_POOL, P(m.x + 160, m.y)));
    }
    if (n >= 4000 && n < 5000) {
        u.push_back(with_hp(250, unit(60, BUNKER, P(h.x + 5 * 32, h.y + 64))));
        for (uint32_t i = 0; i < 6; ++i) u.push_back(unit(200 + i, MARINE, P(h.x + 40, h.y + 100 + 8 * i)));
        for (uint32_t i = 0; i < 4; ++i) u.push_back(enemy(90 + i, ZERGLING, P(h.x + 5 * 32 + 10 * i, h.y + 128)));
    }
    if (n % 96 == 0) {
        int k = 0;
        for (UnitState& x : u)
            if (x.unit_type == SCV && k < 2) {
                x.flags = flags::COMPLETED | flags::IDLE | flags::CARRYING;
                ++k;
            }
    }
    return frame(n, std::move(u), 120 + static_cast<int32_t>(n % 400), static_cast<uint16_t>(2 * scvs));
}

}

namespace {

struct Handle {
    Brain brain;
    Build build;
    std::vector<uint8_t> last;
};

int32_t opt(const std::optional<uint32_t>& v) { return v ? static_cast<int32_t>(*v) : UR_T0_NONE; }

uint64_t golden(bool via_messages) {
    GameInfo gi = kit::info();
    if (via_messages) {
        std::vector<uint8_t> m = encode_game_info(gi);
        GameInfo back;
        if (!decode_game_info(m.data(), m.size(), back)) return 0;
        gi = back;
    }
    Brain b(gi, Kit::for_build(Race::Terran, Build::TerranReact), kit::hints());
    std::string out;
    for (uint32_t n = 8; n <= 7200; n += 8) {
        RawFrame f = kit::golden_frame(n);
        if (via_messages) {
            std::vector<uint8_t> m = encode_raw_frame(f, 128, 128);
            RawFrame back;
            if (!decode_raw_frame(m.data(), m.size(), back)) return 0;
            f = back;
        }
        Act a = b.act(f);
        if (n != 8) out += '\n';
        out += std::to_string(n);
        out += ' ';
        out += debug_cmds(a.cmds);
    }
    return fnv1a64(out);
}

struct Const {
    const char* name;
    int32_t value;
};

constexpr Const kConsts[] = {
    {"unit:Terran_Marine", MARINE},
    {"unit:Terran_SCV", SCV},
    {"unit:Terran_Dropship", DROPSHIP},
    {"unit:Terran_Command_Center", CC},
    {"unit:Terran_Supply_Depot", DEPOT},
    {"unit:Terran_Refinery", REFINERY},
    {"unit:Terran_Barracks", BARRACKS},
    {"unit:Terran_Factory", FACTORY},
    {"unit:Terran_Starport", STARPORT},
    {"unit:Terran_Control_Tower", CONTROL_TOWER},
    {"unit:Terran_Bunker", BUNKER},
    {"unit:Terran_Siege_Tank_Tank_Mode", SIEGE_TANK},
    {"unit:Terran_Siege_Tank_Siege_Mode", SIEGE_TANK_SIEGED},
    {"unit:Terran_Machine_Shop", MACHINE_SHOP},
    {"unit:Zerg_Zergling", ZERGLING},
    {"unit:Zerg_Hydralisk", HYDRALISK},
    {"unit:Zerg_Mutalisk", MUTALISK},
    {"unit:Zerg_Larva", LARVA},
    {"unit:Zerg_Drone", DRONE},
    {"unit:Zerg_Overlord", OVERLORD},
    {"unit:Zerg_Hatchery", HATCHERY},
    {"unit:Zerg_Lair", LAIR},
    {"unit:Zerg_Hive", HIVE},
    {"unit:Zerg_Spire", SPIRE},
    {"unit:Zerg_Spawning_Pool", SPAWNING_POOL},
    {"unit:Zerg_Extractor", EXTRACTOR},
    {"unit:Protoss_Dark_Templar", DARK_TEMPLAR},
    {"unit:Protoss_Probe", PROBE},
    {"unit:Protoss_Zealot", ZEALOT},
    {"unit:Protoss_Dragoon", kit::DRAGOON},
    {"unit:Protoss_Nexus", NEXUS},
    {"unit:Protoss_Pylon", PYLON},
    {"unit:Protoss_Assimilator", ASSIMILATOR},
    {"unit:Protoss_Gateway", GATEWAY},
    {"unit:Protoss_Citadel_of_Adun", CITADEL},
    {"unit:Protoss_Cybernetics_Core", CYBERNETICS_CORE},
    {"unit:Protoss_Templar_Archives", TEMPLAR_ARCHIVES},
    {"unit:Resource_Mineral_Field", MINERAL_FIELDS[0]},
    {"unit:Resource_Mineral_Field_Type_2", MINERAL_FIELDS[1]},
    {"unit:Resource_Mineral_Field_Type_3", MINERAL_FIELDS[2]},
    {"unit:Resource_Vespene_Geyser", GEYSER},
    {"tech:Tank_Siege_Mode", TECH_TANK_SIEGE},
    {"order:Move", ORDER_MOVE},
    {"order:PlaceBuilding", ORDER_PLACE_BUILDING},
    {"order:ConstructingBuilding", ORDER_CONSTRUCTING},
    {"order:Repair", ORDER_REPAIR},
    {"order:MoveToGas", ORDER_MOVE_TO_GAS},
    {"order:WaitForGas", ORDER_WAIT_FOR_GAS},
    {"order:HarvestGas", ORDER_HARVEST_GAS},
    {"order:ReturnGas", ORDER_RETURN_GAS},
    {"order:MoveToMinerals", ORDER_MOVE_TO_MINERALS},
    {"order:WaitForMinerals", ORDER_WAIT_FOR_MINERALS},
    {"order:MiningMinerals", ORDER_MINING_MINERALS},
    {"order:ReturnMinerals", ORDER_RETURN_MINERALS},
    {"order:Sieging", ORDER_SIEGING},
    {"order:Unsieging", ORDER_UNSIEGING},
    {"order:Attack1", ATTACK_ORDERS[0]},
    {"order:Attack2", ATTACK_ORDERS[1]},
    {"order:AttackUnit", ATTACK_ORDERS[2]},
    {"order:AttackFixedRange", ATTACK_ORDERS[3]},
    {"order:AttackMove", ATTACK_ORDERS[4]},
};

constexpr UrLayoutEntry kLayouts[] = {
    UR_LAYOUT(UrT0Tile, x),
    UR_LAYOUT(UrT0Tile, y),
    UR_LAYOUT(UrT0ReactStats, main_frame),
    UR_LAYOUT(UrT0ReactStats, rush_frame),
    UR_LAYOUT(UrT0ReactStats, rush_rule),
    UR_LAYOUT(UrT0ReactStats, defences),
    UR_LAYOUT(UrT0ReactStats, macro_frame),
    UR_LAYOUT(UrT0ReactStats, expand_frame),
    UR_LAYOUT(UrT0ReactStats, branch),
    UR_LAYOUT(UrT0ReactStats, pool_start_frame),
    UR_LAYOUT(UrT0ReactStats, pool_seen_frame),
    UR_LAYOUT(UrT0ReactStats, lings_max),
    UR_LAYOUT(UrT0ReactStats, contact_frame),
    UR_LAYOUT(UrT0ReactStats, bunker_frame),
    UR_LAYOUT(UrT0ReactStats, rule_frames),
    UR_LAYOUT(UrT0TpStats, main_frame),
    UR_LAYOUT(UrT0TpStats, rush_frame),
    UR_LAYOUT(UrT0TpStats, rush_rule),
    UR_LAYOUT(UrT0TpStats, defences),
    UR_LAYOUT(UrT0TpStats, macro_frame),
    UR_LAYOUT(UrT0TpStats, refinery_frame),
    UR_LAYOUT(UrT0TpStats, factory_frame),
    UR_LAYOUT(UrT0TpStats, shop_frame),
    UR_LAYOUT(UrT0TpStats, siege_frame),
    UR_LAYOUT(UrT0TpStats, tank_frame),
    UR_LAYOUT(UrT0TpStats, expand_frame),
    UR_LAYOUT(UrT0TpStats, wave_frame),
    UR_LAYOUT(UrT0TpStats, branch),
    UR_LAYOUT(UrT0TpStats, contact_frame),
    UR_LAYOUT(UrT0TpStats, bunker_frame),
    UR_LAYOUT(UrT0TpStats, rule_frames),
};

std::vector<Tile> tiles(const UrT0Tile* p, uint32_t n) {
    std::vector<Tile> out;
    for (uint32_t i = 0; p && i < n; ++i) out.push_back(Tile{p[i].x, p[i].y});
    return out;
}

int64_t copy_out(const std::vector<uint8_t>& v, void* out, uint64_t cap) {
    if (out != nullptr && v.size() <= cap) std::memcpy(out, v.data(), v.size());
    return static_cast<int64_t>(v.size());
}

}

}

using namespace ur::t0;

extern "C" {

UR_API int32_t ur_t0_build_count(void) { return BUILD_COUNT; }

UR_API const char* ur_t0_build_name(int32_t build) {
    if (build < 0 || build >= BUILD_COUNT) return nullptr;
    return build_name(static_cast<Build>(build));
}

UR_API int32_t ur_t0_build_from_name(const char* name) {
    if (name == nullptr) return UR_T0_ERR_ARG;
    for (int32_t i = 0; i < BUILD_COUNT; ++i)
        if (std::strcmp(build_name(static_cast<Build>(i)), name) == 0) return i;
    return UR_T0_ERR_BUILD;
}

UR_API int32_t ur_t0_build_needs_hints(int32_t build) {
    if (build < 0 || build >= BUILD_COUNT) return UR_T0_ERR_BUILD;
    return needs_map_hints(static_cast<Build>(build)) ? 1 : 0;
}

UR_API int32_t ur_t0_new(const void* game_info_msg, uint64_t len, int32_t build, const UrT0Tile* base_locs, uint32_t n_base_locs,
                         const UrT0Tile* chokes, uint32_t n_chokes, void** out) {
    if (out == nullptr || game_info_msg == nullptr) return UR_T0_ERR_ARG;
    *out = nullptr;
    if (build < 0 || build >= BUILD_COUNT) return UR_T0_ERR_BUILD;
    try {
        GameInfo info;
        if (!decode_game_info(game_info_msg, len, info)) return UR_T0_ERR_MSG;
        MapHints hints{tiles(base_locs, n_base_locs), tiles(chokes, n_chokes)};
        Build b = for_lobby(static_cast<Build>(build), info);
        *out = new Handle{for_game_hints(info, static_cast<Build>(build), hints), b, {}};
        return UR_T0_OK;
    } catch (...) {
        return UR_T0_ERR_INTERNAL;
    }
}

UR_API void ur_t0_free(void* handle) { delete static_cast<Handle*>(handle); }

UR_API int32_t ur_t0_build(void* handle) {
    if (handle == nullptr) return UR_T0_ERR_ARG;
    return static_cast<int32_t>(static_cast<Handle*>(handle)->build);
}

UR_API int64_t ur_t0_act(void* handle, const void* raw_frame_msg, uint64_t len, void* out_act_msg, uint64_t cap) {
    if (handle == nullptr || raw_frame_msg == nullptr) return UR_T0_ERR_ARG;
    Handle* h = static_cast<Handle*>(handle);
    try {
        RawFrame f;
        if (!decode_raw_frame(raw_frame_msg, len, f)) return UR_T0_ERR_MSG;
        h->last = encode_act(h->brain.act(f));
        return copy_out(h->last, out_act_msg, cap);
    } catch (...) {
        return UR_T0_ERR_INTERNAL;
    }
}

UR_API int64_t ur_t0_last_act(void* handle, void* out_act_msg, uint64_t cap) {
    if (handle == nullptr) return UR_T0_ERR_ARG;
    return copy_out(static_cast<Handle*>(handle)->last, out_act_msg, cap);
}

UR_API int32_t ur_t0_react_stats(void* handle, UrT0ReactStats* out) {
    if (handle == nullptr || out == nullptr) return UR_T0_ERR_ARG;
    std::optional<ReactStats> s = static_cast<Handle*>(handle)->brain.react_stats();
    if (!s) return 0;
    UrT0ReactStats o{};
    o.main_frame = opt(s->main_frame);
    o.rush_frame = opt(s->rush_frame);
    o.rush_rule = s->rush_rule ? static_cast<int32_t>(*s->rush_rule) : UR_T0_NONE;
    o.defences = s->defences;
    o.macro_frame = opt(s->macro_frame);
    o.expand_frame = opt(s->expand_frame);
    o.branch = static_cast<uint32_t>(s->branch);
    o.pool_start_frame = opt(s->pool_start_frame);
    o.pool_seen_frame = opt(s->pool_seen_frame);
    o.lings_max = s->lings_max;
    o.contact_frame = opt(s->contact_frame);
    o.bunker_frame = opt(s->bunker_frame);
    for (int32_t& v : o.rule_frames) v = UR_T0_NONE;
    for (const auto& [rule, fr] : s->rule_frames) o.rule_frames[static_cast<int>(rule)] = static_cast<int32_t>(fr);
    *out = o;
    return 1;
}

UR_API int32_t ur_t0_tp_stats(void* handle, UrT0TpStats* out) {
    if (handle == nullptr || out == nullptr) return UR_T0_ERR_ARG;
    std::optional<TpStats> s = static_cast<Handle*>(handle)->brain.tp_stats();
    if (!s) return 0;
    UrT0TpStats o{};
    o.main_frame = opt(s->main_frame);
    o.rush_frame = opt(s->rush_frame);
    o.rush_rule = s->rush_rule ? static_cast<int32_t>(*s->rush_rule) : UR_T0_NONE;
    o.defences = s->defences;
    o.macro_frame = opt(s->macro_frame);
    o.refinery_frame = opt(s->refinery_frame);
    o.factory_frame = opt(s->factory_frame);
    o.shop_frame = opt(s->shop_frame);
    o.siege_frame = opt(s->siege_frame);
    o.tank_frame = opt(s->tank_frame);
    o.expand_frame = opt(s->expand_frame);
    o.wave_frame = opt(s->wave_frame);
    o.branch = static_cast<uint32_t>(s->branch);
    o.contact_frame = opt(s->contact_frame);
    o.bunker_frame = opt(s->bunker_frame);
    for (int32_t& v : o.rule_frames) v = UR_T0_NONE;
    for (const auto& [rule, fr] : s->rule_frames) o.rule_frames[static_cast<int>(rule)] = static_cast<int32_t>(fr);
    *out = o;
    return 1;
}

UR_API uint32_t ur_t0_layout_count(void) { return static_cast<uint32_t>(sizeof(kLayouts) / sizeof(kLayouts[0])); }

UR_API int32_t ur_t0_layout_get(uint32_t index, UrLayoutEntry* out) {
    if (out == nullptr || index >= ur_t0_layout_count()) return UR_T0_ERR_ARG;
    *out = kLayouts[index];
    return UR_T0_OK;
}

UR_API uint32_t ur_t0_type_bits(uint32_t unit_type) {
    if (unit_type > 0xFFFF) return 0;
    uint16_t ty = static_cast<uint16_t>(unit_type);
    return type_bits(ty) | (is_building(ty) ? UR_T0_TYPE_BUILDING : 0u);
}

UR_API uint32_t ur_t0_const_count(void) { return static_cast<uint32_t>(sizeof(kConsts) / sizeof(kConsts[0])); }

UR_API const char* ur_t0_const_name(uint32_t index) { return index < ur_t0_const_count() ? kConsts[index].name : nullptr; }

UR_API int32_t ur_t0_const_value(uint32_t index) { return index < ur_t0_const_count() ? kConsts[index].value : UR_T0_NONE; }

UR_API uint64_t ur_t0_golden_digest(int32_t via_messages) {
    try {
        return golden(via_messages != 0);
    } catch (...) {
        return 0;
    }
}

}
