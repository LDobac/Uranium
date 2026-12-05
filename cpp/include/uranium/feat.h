#pragma once

#include "uranium/abi.h"
#include "uranium/proto.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_FEAT_SCHEMA_VERSION 8u
#define UR_ACTION_SCHEMA_VERSION 2u
#define UR_MAP_PRECOMPUTE_VERSION 2u
#define UR_FEAT_MAP 128u
#define UR_FEAT_CELLS 16384u
#define UR_FEAT_N_MAX 512u
#define UR_FEAT_ENTITY_CAT 4u
#define UR_FEAT_ENTITY_CONT 76u
#define UR_FEAT_SPATIAL 26u
#define UR_FEAT_SCALAR_CAT 3u
#define UR_FEAT_CAPS 50u
#define UR_FEAT_LOC_CLASSES 8u
#define UR_FEAT_MAX_SELECT 12u

#define UR_FEAT_OK 0
#define UR_FEAT_ERR_ARG (-1)
#define UR_FEAT_ERR_TABLES (-2)
#define UR_FEAT_ERR_MSG (-3)
#define UR_FEAT_ERR_STATE (-4)
#define UR_FEAT_ERR_MAP (-5)
#define UR_FEAT_ERR_CAP (-6)

#define UR_FEAT_BEGIN_ENEMY_RACE_MASKED 1u
#define UR_FEAT_BEGIN_REPLAY_LABELS 2u

#define UR_EXEC_OK 0
#define UR_EXEC_UNKNOWN_ACTION 1
#define UR_EXEC_TYPE_MASKED 2
#define UR_EXEC_BAD_SELECTION 3
#define UR_EXEC_BAD_TARGET 4
#define UR_EXEC_BAD_LOCATION 5
#define UR_EXEC_NO_EXECUTOR_UNIT 6

#define UR_SYM_FLIP_X 1u
#define UR_SYM_FLIP_Y 2u

typedef struct UrFeat UrFeat;

typedef struct UrTile {
    uint16_t x;
    uint16_t y;
} UrTile;

typedef struct UrMapResource {
    uint16_t unit_type;
    uint16_t x;
    uint16_t y;
    uint16_t reserved;
    uint32_t amount;
} UrMapResource;

typedef struct UrMapPre {
    UrTile* base_locs;
    UrTile* chokes;
    UrTile* wall_candidates;
    UrMapResource* resources;
    uint32_t base_cap;
    uint32_t choke_cap;
    uint32_t wall_cap;
    uint32_t resource_cap;
    uint32_t n_base;
    uint32_t n_chokes;
    uint32_t n_walls;
    uint32_t n_resources;
} UrMapPre;

typedef struct UrFeatDims {
    uint32_t schema_version;
    uint32_t action_schema_version;
    uint32_t n_max;
    uint32_t entity_cat;
    uint32_t entity_cont;
    uint32_t spatial;
    uint32_t cells;
    uint32_t scalar;
    uint32_t scalar_cat;
    uint32_t actions;
    uint32_t caps;
    uint32_t loc_classes;
    uint32_t privileged;
    uint32_t terran_types;
    uint32_t observed_types;
    uint32_t map_precompute_version;
} UrFeatDims;

typedef struct UrFeatObs {
    int32_t* entity_cat;
    float* entity_cont;
    uint8_t* entity_mask;
    int32_t* entity_cell;
    float* entity_pos;
    float* spatial;
    float* scalar;
    int32_t* scalar_cat;
    uint8_t* type_mask;
    uint8_t* unit_cap;
    uint8_t* loc_class_mask;
    uint32_t* entity_id;
    uint8_t* is_building;
    uint32_t n_cap;
    uint32_t n;
    uint32_t frame;
    uint16_t map_w;
    uint16_t map_h;
    uint8_t last_action_unknown;
    uint8_t reserved[7];
} UrFeatObs;

typedef struct UrFeatPrivileged {
    float* summary;
    uint32_t cap;
    uint32_t n;
    uint32_t frame;
    uint32_t reserved;
} UrFeatPrivileged;

typedef struct UrFeatAction {
    uint16_t action;
    uint8_t queued;
    uint8_t n_selected;
    int32_t target_unit;
    int32_t target_loc;
    uint32_t selected[UR_FEAT_MAX_SELECT];
} UrFeatAction;

typedef struct UrFeatCommand {
    UrCmdRec cmd;
    uint32_t has_cmd;
    uint32_t n_units;
    int32_t units[UR_FEAT_MAX_SELECT];
} UrFeatCommand;

UR_API int32_t ur_feat_new(const char* tables_dir, UrFeat** out);
UR_API void ur_feat_free(UrFeat* f);
UR_API int32_t ur_feat_dims(const UrFeat* f, UrFeatDims* out);
UR_API int32_t ur_feat_begin(UrFeat* f, const void* game_info, uint64_t len, const UrMapPre* pre, int32_t map_family, uint32_t flags);
UR_API int32_t ur_feat_step(UrFeat* f, const void* raw_frame, uint64_t len, UrFeatObs* out);
UR_API int32_t ur_feat_step_batch(UrFeat* const* fs, const void* const* raw_frames, const uint64_t* lens, UrFeatObs* outs, int32_t* results,
                                  uint32_t n, uint32_t threads);
UR_API int32_t ur_feat_execute(UrFeat* f, const UrFeatAction* act, UrFeatCommand* out);
UR_API int32_t ur_feat_record(UrFeat* f, uint16_t action, const uint32_t* units, uint32_t n_units);
UR_API int32_t ur_feat_record_unknown(UrFeat* f);
UR_API int32_t ur_feat_privileged(const UrFeat* f, const void* privileged_msg, uint64_t len, UrFeatPrivileged* out);

UR_API int32_t ur_feat_augment(const UrFeat* f, const UrFeatObs* src, UrFeatObs* dst, uint32_t sym);
UR_API int32_t ur_feat_augment_loc(const UrFeat* f, uint16_t action, int32_t tile, uint16_t map_w, uint16_t map_h, uint32_t sym);
UR_API int32_t ur_feat_augment_rect(uint16_t map_w, uint16_t map_h, uint32_t sym, int32_t x, int32_t y, int32_t fw, int32_t fh, int32_t* out_x,
                                    int32_t* out_y);
UR_API int32_t ur_feat_augment_pixel(uint16_t map_w, uint16_t map_h, uint32_t sym, float x, float y, float* out_x, float* out_y);
UR_API int32_t ur_feat_augment_grid(uint16_t map_w, uint16_t map_h, uint32_t sym, const float* src, float* dst, uint32_t channels);

UR_API int32_t ur_map_chk_resources(const UrFeat* f, const void* chk, uint64_t len, UrMapResource* out, uint32_t cap, uint32_t* n);
UR_API int32_t ur_map_precompute(const UrFeat* f, const void* game_info, uint64_t len, const UrMapResource* resources, uint32_t n_resources,
                                 UrMapPre* out);

UR_API uint32_t ur_feat_layout_count(void);
UR_API int32_t ur_feat_layout_get(uint32_t index, UrLayoutEntry* out);

#ifdef __cplusplus
}
#endif
