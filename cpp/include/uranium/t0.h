#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_T0_BUILD_STANDARD 0
#define UR_T0_BUILD_ZERG_RUSH 1
#define UR_T0_BUILD_TERRAN_DROP 2
#define UR_T0_BUILD_PROTOSS_DT 3
#define UR_T0_BUILD_ZERG_MUTA 4
#define UR_T0_BUILD_TERRAN_REACT 5
#define UR_T0_BUILD_TERRAN_TP 6

#define UR_T0_OK 0
#define UR_T0_ERR_ARG (-1)
#define UR_T0_ERR_MSG (-2)
#define UR_T0_ERR_BUILD (-3)
#define UR_T0_ERR_INTERNAL (-4)

#define UR_T0_NONE (-1)
#define UR_T0_RULES 8

#define UR_T0_TYPE_KNOWN 1u
#define UR_T0_TYPE_ARMY 2u
#define UR_T0_TYPE_FLYER 4u
#define UR_T0_TYPE_RACE_SHIFT 4u
#define UR_T0_TYPE_BUILDING 128u

typedef struct UrT0Tile {
    uint16_t x;
    uint16_t y;
} UrT0Tile;

typedef struct UrT0ReactStats {
    int32_t main_frame;
    int32_t rush_frame;
    int32_t rush_rule;
    uint32_t defences;
    int32_t macro_frame;
    int32_t expand_frame;
    uint32_t branch;
    int32_t pool_start_frame;
    int32_t pool_seen_frame;
    uint32_t lings_max;
    int32_t contact_frame;
    int32_t bunker_frame;
    int32_t rule_frames[UR_T0_RULES];
} UrT0ReactStats;

typedef struct UrT0TpStats {
    int32_t main_frame;
    int32_t rush_frame;
    int32_t rush_rule;
    uint32_t defences;
    int32_t macro_frame;
    int32_t refinery_frame;
    int32_t factory_frame;
    int32_t shop_frame;
    int32_t siege_frame;
    int32_t tank_frame;
    int32_t expand_frame;
    int32_t wave_frame;
    uint32_t branch;
    int32_t contact_frame;
    int32_t bunker_frame;
    int32_t rule_frames[UR_T0_RULES];
} UrT0TpStats;

UR_API int32_t ur_t0_build_count(void);
UR_API const char* ur_t0_build_name(int32_t build);
UR_API int32_t ur_t0_build_from_name(const char* name);
UR_API int32_t ur_t0_build_needs_hints(int32_t build);

UR_API int32_t ur_t0_new(const void* game_info_msg, uint64_t len, int32_t build, const UrT0Tile* base_locs, uint32_t n_base_locs,
                         const UrT0Tile* chokes, uint32_t n_chokes, void** out);
UR_API void ur_t0_free(void* handle);
UR_API int32_t ur_t0_build(void* handle);
UR_API int64_t ur_t0_act(void* handle, const void* raw_frame_msg, uint64_t len, void* out_act_msg, uint64_t cap);
UR_API int64_t ur_t0_last_act(void* handle, void* out_act_msg, uint64_t cap);
UR_API int32_t ur_t0_react_stats(void* handle, UrT0ReactStats* out);
UR_API int32_t ur_t0_tp_stats(void* handle, UrT0TpStats* out);

UR_API uint32_t ur_t0_layout_count(void);
UR_API int32_t ur_t0_layout_get(uint32_t index, UrLayoutEntry* out);
UR_API uint32_t ur_t0_type_bits(uint32_t unit_type);
UR_API uint32_t ur_t0_const_count(void);
UR_API const char* ur_t0_const_name(uint32_t index);
UR_API int32_t ur_t0_const_value(uint32_t index);

UR_API uint64_t ur_t0_golden_digest(int32_t via_messages);
UR_API uint32_t ur_t0_selftest_count(void);
UR_API const char* ur_t0_selftest_name(uint32_t index);
UR_API int32_t ur_t0_selftest_run(uint32_t index, char* msg, uint64_t cap);

#ifdef __cplusplus
}
#endif
