#include "uranium/abi.h"
#include "layout.hpp"
#include "uranium/proto.h"
#include "uranium/agent.h"
#include "uranium/step.h"

namespace {

constexpr UrLayoutEntry kLayouts[] = {
    UR_LAYOUT(UrBuildInfo, abi_version),
    UR_LAYOUT(UrBuildInfo, zstd_version),
    UR_LAYOUT(UrBuildInfo, compiler),
    UR_LAYOUT(UrBuildInfo, compiler_version),
    UR_LAYOUT(UrBuildInfo, pointer_size),
    UR_LAYOUT(UrAgentEvent, session),
    UR_LAYOUT(UrAgentEvent, game_id),
    UR_LAYOUT(UrAgentEvent, kind),
    UR_LAYOUT(UrAgentEvent, frame),
    UR_LAYOUT(UrAgentEvent, error),
    UR_LAYOUT(UrAgentEvent, slot),
    UR_LAYOUT(UrAgentEvent, mode),
    UR_LAYOUT(UrAgentEvent, backend),
    UR_LAYOUT(UrAgentEvent, has_priv),
    UR_LAYOUT(UrAgentEvent, msg_len),
    UR_LAYOUT(UrAgentEvent, priv_len),
    UR_LAYOUT(UrAgentStats, accepted),
    UR_LAYOUT(UrAgentStats, rejected),
    UR_LAYOUT(UrAgentStats, frames),
    UR_LAYOUT(UrAgentStats, replies),
    UR_LAYOUT(UrAgentStats, polls),
    UR_LAYOUT(UrAgentStats, batched_frames),
    UR_LAYOUT(UrAgentStats, live_sessions),
    UR_LAYOUT(UrAgentStats, max_batch),
    UR_LAYOUT(UrLayoutEntry, type_name),
    UR_LAYOUT(UrLayoutEntry, field_name),
    UR_LAYOUT(UrLayoutEntry, type_size),
    UR_LAYOUT(UrLayoutEntry, offset),
    UR_LAYOUT(UrLayoutEntry, size),
    UR_LAYOUT(UrMsgHeader, magic),
    UR_LAYOUT(UrMsgHeader, protocol_version),
    UR_LAYOUT(UrMsgHeader, kind),
    UR_LAYOUT(UrMsgHeader, size),
    UR_LAYOUT(UrArray, off),
    UR_LAYOUT(UrArray, n),
    UR_LAYOUT(UrArray, rec_size),
    UR_LAYOUT(UrArray, reserved),
    UR_LAYOUT(UrHello, header),
    UR_LAYOUT(UrHello, game_id),
    UR_LAYOUT(UrHello, backend),
    UR_LAYOUT(UrHello, mode),
    UR_LAYOUT(UrHello, slot),
    UR_LAYOUT(UrHello, reserved),
    UR_LAYOUT(UrHello, game_version),
    UR_LAYOUT(UrPlayerStateRec, minerals),
    UR_LAYOUT(UrPlayerStateRec, gas),
    UR_LAYOUT(UrPlayerStateRec, supply_used),
    UR_LAYOUT(UrPlayerStateRec, supply_total),
    UR_LAYOUT(UrPlayerStateRec, upgrades),
    UR_LAYOUT(UrPlayerStateRec, reserved),
    UR_LAYOUT(UrPlayerStateRec, tech),
    UR_LAYOUT(UrPlayerStateRec, researching),
    UR_LAYOUT(UrPlayerStateRec, upgrading),
    UR_LAYOUT(UrUnitRec, id),
    UR_LAYOUT(UrUnitRec, owner),
    UR_LAYOUT(UrUnitRec, angle),
    UR_LAYOUT(UrUnitRec, type),
    UR_LAYOUT(UrUnitRec, x),
    UR_LAYOUT(UrUnitRec, y),
    UR_LAYOUT(UrUnitRec, vx),
    UR_LAYOUT(UrUnitRec, vy),
    UR_LAYOUT(UrUnitRec, hp),
    UR_LAYOUT(UrUnitRec, shield),
    UR_LAYOUT(UrUnitRec, energy),
    UR_LAYOUT(UrUnitRec, order),
    UR_LAYOUT(UrUnitRec, order_target),
    UR_LAYOUT(UrUnitRec, order_x),
    UR_LAYOUT(UrUnitRec, order_y),
    UR_LAYOUT(UrUnitRec, ground_cd),
    UR_LAYOUT(UrUnitRec, air_cd),
    UR_LAYOUT(UrUnitRec, spell_cd),
    UR_LAYOUT(UrUnitRec, spider_mines),
    UR_LAYOUT(UrUnitRec, flags),
    UR_LAYOUT(UrUnitRec, build_queue),
    UR_LAYOUT(UrUnitRec, remaining_train),
    UR_LAYOUT(UrUnitRec, remaining_build),
    UR_LAYOUT(UrUnitRec, remaining_research),
    UR_LAYOUT(UrUnitRec, resources),
    UR_LAYOUT(UrUnitRec, reserved),
    UR_LAYOUT(UrUnitRec, loaded_in),
    UR_LAYOUT(UrUnitRec, timers),
    UR_LAYOUT(UrUnitRec, blind),
    UR_LAYOUT(UrUnitRec, parasite),
    UR_LAYOUT(UrUnitRec, nuke_armed),
    UR_LAYOUT(UrUnitRec, has_addon),
    UR_LAYOUT(UrUnitRec, kill_count),
    UR_LAYOUT(UrUnitRec, build_type),
    UR_LAYOUT(UrUnitRec, secondary_order),
    UR_LAYOUT(UrUnitRec, order_timer),
    UR_LAYOUT(UrUnitRec, acid_spores),
    UR_LAYOUT(UrUnitRec, interceptors),
    UR_LAYOUT(UrUnitRec, scarabs),
    UR_LAYOUT(UrUnitRec, reserved2),
    UR_LAYOUT(UrUnitRec, rally_x),
    UR_LAYOUT(UrUnitRec, rally_y),
    UR_LAYOUT(UrUnitRec, reserved3),
    UR_LAYOUT(UrUnitRec, target),
    UR_LAYOUT(UrUnitRec, build_unit),
    UR_LAYOUT(UrUnitRec, addon),
    UR_LAYOUT(UrUnitRec, nydus_exit),
    UR_LAYOUT(UrUnitRec, hatchery),
    UR_LAYOUT(UrUnitRec, power_up),
    UR_LAYOUT(UrEventRec, kind),
    UR_LAYOUT(UrEventRec, command),
    UR_LAYOUT(UrEventRec, unit_type),
    UR_LAYOUT(UrEventRec, unit),
    UR_LAYOUT(UrEventRec, x),
    UR_LAYOUT(UrEventRec, y),
    UR_LAYOUT(UrEffectRec, bullet_type),
    UR_LAYOUT(UrEffectRec, x),
    UR_LAYOUT(UrEffectRec, y),
    UR_LAYOUT(UrEffectRec, reserved),
    UR_LAYOUT(UrEffectRec, remaining),
    UR_LAYOUT(UrEffectRec, owner),
    UR_LAYOUT(UrEffectRec, source),
    UR_LAYOUT(UrEffectRec, target),
    UR_LAYOUT(UrEffectRec, target_x),
    UR_LAYOUT(UrEffectRec, target_y),
    UR_LAYOUT(UrEffectRec, vx),
    UR_LAYOUT(UrEffectRec, vy),
    UR_LAYOUT(UrEffectRec, angle),
    UR_LAYOUT(UrEffectRec, reserved2),
    UR_LAYOUT(UrPlayerScoreRec, unit_score),
    UR_LAYOUT(UrPlayerScoreRec, kill_score),
    UR_LAYOUT(UrPlayerScoreRec, building_score),
    UR_LAYOUT(UrPlayerScoreRec, razing_score),
    UR_LAYOUT(UrPlayerScoreRec, gathered_minerals),
    UR_LAYOUT(UrPlayerScoreRec, gathered_gas),
    UR_LAYOUT(UrPlayerScoreRec, spent_minerals),
    UR_LAYOUT(UrPlayerScoreRec, spent_gas),
    UR_LAYOUT(UrPlayerScoreRec, repaired_minerals),
    UR_LAYOUT(UrPlayerScoreRec, repaired_gas),
    UR_LAYOUT(UrTypeCountRec, type),
    UR_LAYOUT(UrTypeCountRec, count),
    UR_LAYOUT(UrPlayerRec, id),
    UR_LAYOUT(UrPlayerRec, race),
    UR_LAYOUT(UrPlayerRec, is_self),
    UR_LAYOUT(UrPlayerRec, is_enemy),
    UR_LAYOUT(UrPlayerRec, start_x),
    UR_LAYOUT(UrPlayerRec, start_y),
    UR_LAYOUT(UrPlayerRec, name),
    UR_LAYOUT(UrCmdRec, kind),
    UR_LAYOUT(UrCmdRec, order),
    UR_LAYOUT(UrCmdRec, queued),
    UR_LAYOUT(UrCmdRec, cancel_kind),
    UR_LAYOUT(UrCmdRec, unit),
    UR_LAYOUT(UrCmdRec, target_unit),
    UR_LAYOUT(UrCmdRec, x),
    UR_LAYOUT(UrCmdRec, y),
    UR_LAYOUT(UrCmdRec, type),
    UR_LAYOUT(UrCmdRec, n_units),
    UR_LAYOUT(UrCmdRec, units_offset),
    UR_LAYOUT(UrGameInfoMsg, header),
    UR_LAYOUT(UrGameInfoMsg, map_hash),
    UR_LAYOUT(UrGameInfoMsg, map_name),
    UR_LAYOUT(UrGameInfoMsg, width_tiles),
    UR_LAYOUT(UrGameInfoMsg, height_tiles),
    UR_LAYOUT(UrGameInfoMsg, self_player),
    UR_LAYOUT(UrGameInfoMsg, reserved),
    UR_LAYOUT(UrGameInfoMsg, players),
    UR_LAYOUT(UrGameInfoMsg, walkable),
    UR_LAYOUT(UrGameInfoMsg, buildable),
    UR_LAYOUT(UrGameInfoMsg, ground_height),
    UR_LAYOUT(UrGameInfoMsg, start_locations),
    UR_LAYOUT(UrPrivilegedMsg, header),
    UR_LAYOUT(UrPrivilegedMsg, frame),
    UR_LAYOUT(UrPrivilegedMsg, reserved),
    UR_LAYOUT(UrPrivilegedMsg, enemy),
    UR_LAYOUT(UrPrivilegedMsg, completed),
    UR_LAYOUT(UrPrivilegedMsg, in_production),
    UR_LAYOUT(UrRawFrameMsg, header),
    UR_LAYOUT(UrRawFrameMsg, frame),
    UR_LAYOUT(UrRawFrameMsg, width_tiles),
    UR_LAYOUT(UrRawFrameMsg, height_tiles),
    UR_LAYOUT(UrRawFrameMsg, self_state),
    UR_LAYOUT(UrRawFrameMsg, self_score),
    UR_LAYOUT(UrRawFrameMsg, units),
    UR_LAYOUT(UrRawFrameMsg, events),
    UR_LAYOUT(UrRawFrameMsg, effects),
    UR_LAYOUT(UrRawFrameMsg, visibility),
    UR_LAYOUT(UrRawFrameMsg, explored),
    UR_LAYOUT(UrRawFrameMsg, creep),
    UR_LAYOUT(UrRawFrameMsg, killed_counts),
    UR_LAYOUT(UrRawFrameMsg, dead_counts),
    UR_LAYOUT(UrActMsg, header),
    UR_LAYOUT(UrActMsg, advance_frames),
    UR_LAYOUT(UrActMsg, valid_until_frame),
    UR_LAYOUT(UrActMsg, surrender),
    UR_LAYOUT(UrActMsg, reserved),
    UR_LAYOUT(UrActMsg, cmds),
    UR_LAYOUT(UrActMsg, unit_pool),
    UR_LAYOUT(UrActMsg, surrender_chat),
    UR_LAYOUT(UrGameEndMsg, header),
    UR_LAYOUT(UrGameEndMsg, winner),
    UR_LAYOUT(UrGameEndMsg, frame),
    UR_LAYOUT(UrGameEndMsg, reason),
    UR_LAYOUT(UrGameEndMsg, has_stats),
    UR_LAYOUT(UrGameEndMsg, reserved),
    UR_LAYOUT(UrGameEndMsg, game_frames),
    UR_LAYOUT(UrGameEndMsg, observations),
    UR_LAYOUT(UrGameEndMsg, game_time_ms),
    UR_LAYOUT(UrGameEndMsg, agent_wait_ms),
    UR_LAYOUT(UrGameEndMsg, serialize_us_p99),
    UR_LAYOUT(UrGameEndMsg, final_frame),
};

constexpr uint32_t compiler_id() {
#if defined(_MSC_VER) && !defined(__clang__)
    return UR_COMPILER_MSVC;
#elif defined(__clang__)
    return UR_COMPILER_CLANG;
#elif defined(__GNUC__)
    return UR_COMPILER_GCC;
#else
    return UR_COMPILER_UNKNOWN;
#endif
}

constexpr uint32_t compiler_version() {
#if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint32_t>(_MSC_FULL_VER);
#elif defined(__clang__)
    return static_cast<uint32_t>(__clang_major__ * 10000 + __clang_minor__ * 100 + __clang_patchlevel__);
#elif defined(__GNUC__)
    return static_cast<uint32_t>(__GNUC__ * 10000 + __GNUC_MINOR__ * 100 + __GNUC_PATCHLEVEL__);
#else
    return 0;
#endif
}

}

extern "C" {

UR_API uint32_t ur_abi_version(void) { return UR_ABI_VERSION; }

UR_API uint32_t ur_step_frames(void) { return UR_STEP_FRAMES; }

UR_API void ur_build_info(UrBuildInfo* out) {
    if (out == nullptr) return;
    out->abi_version = UR_ABI_VERSION;
    out->zstd_version = URANIUM_ZSTD_VERSION;
    out->compiler = compiler_id();
    out->compiler_version = compiler_version();
    out->pointer_size = sizeof(void*);
}

UR_API uint32_t ur_layout_count(void) { return static_cast<uint32_t>(sizeof(kLayouts) / sizeof(kLayouts[0])); }

UR_API int32_t ur_layout_get(uint32_t index, UrLayoutEntry* out) {
    if (out == nullptr || index >= ur_layout_count()) return -1;
    *out = kLayouts[index];
    return 0;
}

}
