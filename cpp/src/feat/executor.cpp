#include <algorithm>

#include "session.hpp"

using namespace ur::feat;

namespace {

int order_code(Cmd c) {
    switch (c) {
        case Cmd::UnitMove: return UR_ORD_MOVE;
        case Cmd::UnitAttack: return UR_ORD_ATTACK;
        case Cmd::UnitPatrol: return UR_ORD_PATROL;
        case Cmd::UnitHold: return UR_ORD_HOLD;
        case Cmd::UnitStop: return UR_ORD_STOP;
        case Cmd::UnitRightClick: return UR_ORD_RIGHT_CLICK;
        case Cmd::UnitGather: return UR_ORD_GATHER;
        case Cmd::UnitReturnCargo: return UR_ORD_RETURN_CARGO;
        case Cmd::UnitRepair: return UR_ORD_REPAIR;
        case Cmd::UnitUseTech: return UR_ORD_USE_TECH;
        case Cmd::UnitSiege: return UR_ORD_SIEGE;
        case Cmd::UnitUnsiege: return UR_ORD_UNSIEGE;
        case Cmd::UnitCloak: return UR_ORD_CLOAK;
        case Cmd::UnitDecloak: return UR_ORD_DECLOAK;
        case Cmd::UnitLoad: return UR_ORD_LOAD;
        case Cmd::UnitUnloadAll: return UR_ORD_UNLOAD_ALL;
        case Cmd::UnitUnload: return UR_ORD_UNLOAD;
        case Cmd::UnitLift: return UR_ORD_LIFT;
        case Cmd::UnitLand: return UR_ORD_LAND;
        default: return -1;
    }
}

int32_t execute(const UrFeat& f, const UrFeatAction& act, UrFeatCommand& result) {
    if (act.action >= f.types.size()) return UR_EXEC_UNKNOWN_ACTION;
    if (!f.types[act.action]) return UR_EXEC_TYPE_MASKED;
    if (act.action == 0) return UR_EXEC_OK;
    const Action& a = f.tables->actions[act.action];
    const World& w = *f.world;
    UrCmdRec& cmd = result.cmd;
    cmd.unit = cmd.target_unit = cmd.x = cmd.y = UR_ID_NONE;
    if (a.uses_select) {
        if (act.n_selected == 0 || act.n_selected > UR_FEAT_MAX_SELECT || static_cast<int>(act.n_selected) > a.max_select)
            return UR_EXEC_BAD_SELECTION;
        for (uint32_t j = 0; j < act.n_selected; ++j) {
            uint32_t i = act.selected[j];
            if (i >= f.caps.size() || !f.caps[i][a.select_cap]) return UR_EXEC_BAD_SELECTION;
            const Entity& e = w.entities[i];
            if (e.owner != OWNER_SELF || std::find(act.selected, act.selected + j, i) != act.selected + j) return UR_EXEC_BAD_SELECTION;
            if (act.n_selected > 1 && w.ty(e.unit)->is_building()) return UR_EXEC_BAD_SELECTION;
            result.units[result.n_units++] = static_cast<int32_t>(e.unit.id);
        }
    }
    if (a.target == Target::Unit) {
        int32_t i = act.target_unit;
        if (i < 0 || static_cast<size_t>(i) >= f.caps.size() || !f.caps[i][a.target_cap]) return UR_EXEC_BAD_TARGET;
        const uint32_t* sel_end = act.selected + std::min<uint32_t>(act.n_selected, UR_FEAT_MAX_SELECT);
        if (!a.self_target && std::find(act.selected, sel_end, static_cast<uint32_t>(i)) != sel_end) return UR_EXEC_BAD_TARGET;
        const Unit& target = w.entities[i].unit;
        if (a.command == Cmd::UnitUnload && (result.n_units == 0 || target.loaded_in != result.units[0])) return UR_EXEC_BAD_TARGET;
        cmd.target_unit = static_cast<int32_t>(target.id);
    }
    if (a.target == Target::Loc) {
        int32_t tile = act.target_loc;
        if (tile < 0 || tile >= CELLS || a.loc_class < 0 || !f.locs[static_cast<size_t>(a.loc_class) * CELLS + tile]) return UR_EXEC_BAD_LOCATION;
        cmd.x = tile % MAP;
        cmd.y = tile / MAP;
        if (a.command != Cmd::Build && a.command != Cmd::UnitLand) {
            cmd.x = cmd.x * 32 + 16;
            cmd.y = cmd.y * 32 + 16;
        }
    }
    if (a.executor != Exec::None) {
        const Unit* picked = nullptr;
        if (a.executor == Exec::PickWorker) {
            picked = pick_worker(w, cmd.x, cmd.y);
        } else {
            std::vector<const Unit*> candidates = pick_building_candidates(w, a);
            if (!candidates.empty()) picked = candidates.front();
        }
        if (!picked) return UR_EXEC_NO_EXECUTOR_UNIT;
        result.units[0] = static_cast<int32_t>(picked->id);
        result.n_units = 1;
    }
    int order = order_code(a.command);
    if (order >= 0) {
        cmd.kind = UR_CMD_UNIT;
        cmd.order = static_cast<uint8_t>(order);
        cmd.n_units = static_cast<uint16_t>(result.n_units);
        bool forced_now = a.command == Cmd::UnitUnload || (a.command == Cmd::UnitUseTech && a.executor == Exec::PickBuilding);
        cmd.queued = a.uses_queued && act.queued && !forced_now ? 1 : 0;
        if (a.command == Cmd::UnitUseTech) cmd.type = static_cast<uint16_t>(a.tech);
    } else {
        cmd.unit = result.units[0];
        switch (a.command) {
            case Cmd::Build: cmd.kind = UR_CMD_BUILD; cmd.type = static_cast<uint16_t>(a.unit_type); break;
            case Cmd::BuildAddon: cmd.kind = UR_CMD_BUILD_ADDON; cmd.type = static_cast<uint16_t>(a.unit_type); break;
            case Cmd::Train: cmd.kind = UR_CMD_TRAIN; cmd.type = static_cast<uint16_t>(a.unit_type); break;
            case Cmd::Research: cmd.kind = UR_CMD_RESEARCH; cmd.type = static_cast<uint16_t>(a.tech); break;
            case Cmd::Upgrade: cmd.kind = UR_CMD_UPGRADE; cmd.type = static_cast<uint16_t>(a.upgrade); break;
            case Cmd::SetRally: cmd.kind = UR_CMD_SET_RALLY; break;
            case Cmd::Cancel: cmd.kind = UR_CMD_CANCEL; cmd.cancel_kind = static_cast<uint8_t>(a.cancel); break;
            default: return UR_EXEC_UNKNOWN_ACTION;
        }
    }
    result.has_cmd = 1;
    return UR_EXEC_OK;
}

}

UR_API int32_t ur_feat_execute(UrFeat* f, const UrFeatAction* act, UrFeatCommand* out) {
    if (!f || !act || !out) return UR_FEAT_ERR_ARG;
    *out = UrFeatCommand{};
    if (!f->world) return UR_FEAT_ERR_STATE;
    try {
        UrFeatCommand result{};
        int32_t r = execute(*f, *act, result);
        if (r == UR_EXEC_OK) *out = result;
        return r;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}
