#pragma once

#include "uranium/abi.h"
#include "uranium/feat.h"
#include "uranium/label.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_WM_VERSION 1u

#define UR_WM_OK 0
#define UR_WM_ERR_ARG (-1)
#define UR_WM_ERR_STATE (-2)
#define UR_WM_ERR_FORMAT (-3)
#define UR_WM_ERR_TABLES (-4)
#define UR_WM_ERR_FEAT (-5)
#define UR_WM_ERR_LABEL (-6)
#define UR_WM_ERR_INTERNAL (-7)

#define UR_WM_EVENTS 4u
#define UR_WM_EV_ENGAGE 0u
#define UR_WM_EV_ARRIVE 1u
#define UR_WM_EV_COMPLETE 2u
#define UR_WM_EV_LOAD 3u

#define UR_WM_DISTANCES 3u
#define UR_WM_SUMMARIES 2u
#define UR_WM_COARSE 65u
#define UR_WM_COARSE_NONE 64u
#define UR_WM_COARSE_BLOCK 16u
#define UR_WM_MAP_BLOCKS 8u
#define UR_WM_MAP_SUMMARY 1664u
#define UR_WM_ARRIVE_RADIUS 384

#define UR_WM_RESULT_WIN 0u
#define UR_WM_RESULT_LOSS 1u
#define UR_WM_RESULT_DRAW 2u
#define UR_WM_RESULT_NONE 255u

#define UR_WM_SELF_STATE 1u
#define UR_WM_ENGAGE_UNIT_TARGET 2u

#define UR_WM_BIN_INT 0u
#define UR_WM_BIN_REPS 1u

typedef struct UrWm UrWm;
typedef struct UrWmGame UrWmGame;

typedef struct UrWmDims {
    uint32_t version;
    uint32_t events;
    uint32_t distances;
    uint32_t summaries;
    uint32_t distance[UR_WM_DISTANCES];
    uint32_t summary[UR_WM_SUMMARIES];
    uint32_t actions;
    uint32_t coarse;
    uint32_t privileged;
    uint32_t self_scalar;
    uint32_t self_visible;
    uint32_t self_map;
    uint32_t self_total;
    uint32_t reserved;
} UrWmDims;

typedef struct UrWmGameSpec {
    const void* game_info;
    uint64_t game_info_len;
    const UrMapPre* pre;
    const UrLabelCmds* cmds;
    const void* events;
    uint64_t events_len;
    int32_t map_family;
    uint32_t step_frames;
    uint32_t n_steps;
    uint32_t flags;
    uint8_t result;
    uint8_t term_known;
    uint8_t reserved[6];
} UrWmGameSpec;

typedef struct UrWmRegions {
    int32_t main_x[2];
    int32_t main_y[2];
    int32_t natural_x[2];
    int32_t natural_y[2];
    uint8_t has_main[2];
    uint8_t has_natural[2];
    uint8_t self_player;
    uint8_t enemy_player;
    uint16_t map_w;
    uint16_t map_h;
    uint16_t reserved;
} UrWmRegions;

typedef struct UrWmRow {
    uint32_t game;
    uint32_t step;
    uint32_t sym;
    uint32_t reserved;
} UrWmRow;

typedef struct UrWmBinTable {
    const uint8_t* mode;
    const uint16_t* n_bins;
    const uint32_t* rep_off;
    const float* reps;
    uint32_t n_values;
    uint32_t n_reps;
} UrWmBinTable;

typedef struct UrWmOut {
    uint8_t* valid;
    uint8_t* event;
    uint8_t* term;
    uint8_t* term_mask;
    uint8_t* result;
    uint8_t* opp_event;
    int32_t* priv;
    uint16_t* priv_bin;
    float* priv_w;
    uint8_t* act_cell;
    uint16_t* sum_count;
    uint16_t* sum_cell;
    int32_t* self_scalar;
    uint16_t* self_visible;
    float* self_map;
    uint8_t* self_mask;
    uint16_t* self_bin;
    float* self_w;
} UrWmOut;

UR_API int32_t ur_wm_last_error(char* out, uint64_t cap);
UR_API int32_t ur_wm_new(const char* tables_dir, UrWm** out);
UR_API void ur_wm_free(UrWm* wm);
UR_API int32_t ur_wm_dims(const UrWm* wm, UrWmDims* out);

UR_API int32_t ur_wm_game_new(const UrWm* wm, const UrWmGameSpec* spec, UrWmGame** out);
UR_API int32_t ur_wm_game_push_obs(UrWmGame* g, const void* self_obs, uint64_t self_len, const void* opp_obs, uint64_t opp_len);
UR_API int32_t ur_wm_game_push_bundle(UrWmGame* g, const void* grid, uint64_t grid_len, const void* mid, uint64_t mid_len);
UR_API int32_t ur_wm_game_finish(UrWmGame* g);
UR_API void ur_wm_game_free(UrWmGame* g);
UR_API int32_t ur_wm_game_regions(const UrWmGame* g, UrWmRegions* out);
UR_API int64_t ur_wm_game_frame_events(const UrWmGame* g, uint32_t* frames, uint8_t* bits, uint64_t cap);
UR_API int32_t ur_wm_game_labels(const UrWmGame* g, UrLabelStep* out, uint32_t cap);

UR_API int32_t ur_wm_targets(const UrWm* wm, const UrWmGame* const* games, uint32_t n_games, const UrWmRow* rows, uint64_t n_rows,
                             const UrWmBinTable* priv_bins, const UrWmBinTable* self_bins, const UrWmOut* out, uint32_t threads);
UR_API int32_t ur_wm_self_state(const UrFeat* f, const UrFeatObs* obs, int32_t* scalar, uint16_t* visible, float* map);
UR_API int32_t ur_wm_bin(const UrWmBinTable* table, const float* values, uint64_t n_rows, uint16_t* bin, float* w, uint32_t threads);

UR_API uint32_t ur_wm_layout_count(void);
UR_API int32_t ur_wm_layout_get(uint32_t index, UrLayoutEntry* out);

#ifdef __cplusplus
}
#endif
