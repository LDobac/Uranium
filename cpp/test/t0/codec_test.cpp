#include <algorithm>
#include <cstring>

#include "t0_test.hpp"
#include "uranium/proto_codec.hpp"

namespace ur::t0 {

namespace {

struct TileRec {
    uint16_t x;
    uint16_t y;
};

uint8_t race_to(Race r) {
    switch (r) {
        case Race::Zerg: return 0;
        case Race::Terran: return 1;
        case Race::Protoss: return 2;
        case Race::Random: return 6;
        default: return 8;
    }
}

}

std::vector<uint8_t> encode_game_info(const GameInfo& info) {
    std::vector<UrPlayerRec> players;
    for (const PlayerInfo& p : info.players) {
        UrPlayerRec r{};
        r.id = p.id;
        r.race = race_to(p.race);
        r.is_self = p.is_self;
        r.is_enemy = p.is_enemy;
        r.start_x = p.start_tile ? p.start_tile->x : UR_ID_NONE;
        r.start_y = p.start_tile ? p.start_tile->y : UR_ID_NONE;
        players.push_back(r);
    }
    std::vector<TileRec> starts;
    for (Tile t : info.static_map.start_locations) starts.push_back(TileRec{t.x, t.y});
    std::vector<uint8_t> heights(static_cast<size_t>(info.static_map.width_tiles) * info.static_map.height_tiles, 0);
    ur::MsgBuilder b;
    b.begin(UR_MSG_GAME_INFO);
    UrGameInfoMsg* m = b.body<UrGameInfoMsg>();
    m->width_tiles = info.map_w;
    m->height_tiles = info.map_h;
    m->self_player = info.self_player;
    b.array(players);
    b.array(info.static_map.walkable.bits);
    b.array(info.static_map.buildable.bits);
    b.array(heights);
    b.array(starts);
    return b.finish();
}

std::vector<uint8_t> encode_raw_frame(const RawFrame& f, uint16_t w, uint16_t h) {
    std::vector<UrUnitRec> units;
    for (const UnitState& u : f.units) {
        UrUnitRec r{};
        r.id = u.id;
        r.owner = u.owner;
        r.type = u.unit_type;
        r.x = u.pos.x;
        r.y = u.pos.y;
        r.hp = u.hp;
        r.order = u.order;
        r.order_target = u.order_target ? static_cast<int32_t>(*u.order_target) : UR_ID_NONE;
        r.order_x = u.order_pos ? u.order_pos->x : UR_ID_NONE;
        r.order_y = u.order_pos ? u.order_pos->y : UR_ID_NONE;
        r.flags = u.flags;
        for (int i = 0; i < 5; ++i) r.build_queue[i] = u.build_queue[i];
        r.remaining_build = u.remaining_build;
        r.loaded_in = u.loaded_in ? static_cast<int32_t>(*u.loaded_in) : UR_ID_NONE;
        r.has_addon = u.has_addon ? 1 : 0;
        r.target = r.build_unit = r.addon = r.nydus_exit = r.hatchery = r.power_up = UR_ID_NONE;
        units.push_back(r);
    }
    ur::MsgBuilder b;
    b.begin(UR_MSG_RAW_FRAME);
    UrRawFrameMsg* m = b.body<UrRawFrameMsg>();
    m->frame = f.frame;
    m->width_tiles = w;
    m->height_tiles = h;
    m->self_state.minerals = f.self_state.minerals;
    m->self_state.gas = f.self_state.gas;
    m->self_state.supply_used = f.self_state.supply_used;
    m->self_state.supply_total = f.self_state.supply_total;
    m->self_state.tech = f.self_state.tech;
    m->self_state.researching = f.self_state.researching;
    b.array(units);
    b.array(nullptr, 0, sizeof(UrEventRec));
    b.array(nullptr, 0, sizeof(UrEffectRec));
    b.array(f.visibility.bits);
    std::vector<uint8_t> explored((static_cast<size_t>(w) * h + 7) / 8, 0);
    b.array(explored);
    b.array(f.creep.bits);
    return b.finish();
}

namespace {

void dbg_pos(std::string& s, Pos p) {
    s += '(';
    s += std::to_string(p.x);
    s += ", ";
    s += std::to_string(p.y);
    s += ')';
}

void dbg_target(std::string& s, const Target& t) {
    if (t.is_unit) {
        s += "Unit(" + std::to_string(t.unit) + ")";
    } else {
        s += "Pos(";
        dbg_pos(s, t.pos);
        s += ')';
    }
}

void dbg_order(std::string& s, const CmdOrder& o) {
    static const char* names[] = {"Move", "Attack", "Patrol", "Hold", "Stop", "RightClick", "Siege", "Unsiege", "Cloak", "Decloak", "Burrow",
                                  "Unburrow", "Lift", "Land", "Load", "UnloadAll", "Repair", "Gather", "ReturnCargo", "UseTech", "Unload"};
    switch (o.k) {
        case Ord::Move: case Ord::Attack: case Ord::RightClick:
            s += names[static_cast<int>(o.k)];
            s += '(';
            dbg_target(s, o.target);
            s += ')';
            break;
        case Ord::Patrol: case Ord::Land:
            s += names[static_cast<int>(o.k)];
            s += '(';
            dbg_pos(s, o.pos);
            s += ')';
            break;
        case Ord::Load: case Ord::Repair: case Ord::Gather: case Ord::Unload:
            s += names[static_cast<int>(o.k)];
            s += '(' + std::to_string(o.id) + ')';
            break;
        case Ord::UnloadAll:
            s += "UnloadAll(";
            if (o.has_pos) {
                s += "Some(";
                dbg_pos(s, o.pos);
                s += ')';
            } else {
                s += "None";
            }
            s += ')';
            break;
        case Ord::UseTech:
            s += "UseTech { tech: " + std::to_string(o.tech) + ", target: ";
            if (o.has_target) {
                s += "Some(";
                dbg_target(s, o.target);
                s += ')';
            } else {
                s += "None";
            }
            s += " }";
            break;
        default: s += names[static_cast<int>(o.k)]; break;
    }
}

void dbg_cmd(std::string& s, const Command& c) {
    static const char* cancels[] = {"Construction", "Train", "Research", "Upgrade", "Addon", "Morph"};
    switch (c.kind) {
        case CmdKind::Unit: {
            s += "Unit { units: [";
            for (size_t i = 0; i < c.units.size(); ++i) {
                if (i) s += ", ";
                s += std::to_string(c.units[i]);
            }
            s += "], order: ";
            dbg_order(s, c.order);
            s += c.queued ? ", queued: true }" : ", queued: false }";
            break;
        }
        case CmdKind::Build:
            s += "Build { worker: " + std::to_string(c.unit) + ", unit_type: " + std::to_string(c.type) + ", tile: ";
            dbg_pos(s, c.tile);
            s += " }";
            break;
        case CmdKind::BuildAddon: s += "BuildAddon { building: " + std::to_string(c.unit) + ", unit_type: " + std::to_string(c.type) + " }"; break;
        case CmdKind::Train: s += "Train { building: " + std::to_string(c.unit) + ", unit_type: " + std::to_string(c.type) + " }"; break;
        case CmdKind::Morph: s += "Morph { unit: " + std::to_string(c.unit) + ", unit_type: " + std::to_string(c.type) + " }"; break;
        case CmdKind::Research: s += "Research { building: " + std::to_string(c.unit) + ", tech: " + std::to_string(c.type) + " }"; break;
        case CmdKind::Upgrade: s += "Upgrade { building: " + std::to_string(c.unit) + ", upgrade: " + std::to_string(c.type) + " }"; break;
        case CmdKind::Cancel: s += "Cancel { unit: " + std::to_string(c.unit) + ", kind: " + cancels[c.cancel % 6] + " }"; break;
        case CmdKind::SetRally:
            s += "SetRally { building: " + std::to_string(c.unit) + ", target: ";
            dbg_target(s, c.target);
            s += " }";
            break;
    }
}

}

std::string debug_cmds(const std::vector<Command>& cmds) {
    std::string s = "[";
    for (size_t i = 0; i < cmds.size(); ++i) {
        if (i) s += ", ";
        dbg_cmd(s, cmds[i]);
    }
    s += ']';
    return s;
}

uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
}

}
