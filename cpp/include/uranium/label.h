#pragma once

#include "uranium/abi.h"
#include "uranium/feat.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_LABEL_VERSION 1u
#define UR_LABEL_MAX_DEFER 4u
#define UR_LABEL_MAX_GROUP 12u
#define UR_LABEL_UNKNOWN_ACTION 65535u
#define UR_LABEL_NONE 0xFFFFFFFFu
#define UR_LABEL_INVALID_MAX_PERMILLE 200u

#define UR_LABEL_OK 0
#define UR_LABEL_ERR_ARG (-1)
#define UR_LABEL_ERR_STATE (-2)
#define UR_LABEL_ERR_FORMAT (-3)
#define UR_LABEL_ERR_CAP (-4)

#define UR_LABEL_KIND_NOOP 0u
#define UR_LABEL_KIND_CMD 1u
#define UR_LABEL_KIND_UNKNOWN_ONLY 2u

#define UR_LABEL_DROP_CUTOFF 1u
#define UR_LABEL_DROP_TEACHER_REPEAT 2u

#define UR_LABEL_VALID 0u
#define UR_LABEL_R_UNKNOWN 1u
#define UR_LABEL_R_UNKNOWN_ACTION 2u
#define UR_LABEL_R_TYPE_MASK 3u
#define UR_LABEL_R_SELECT_EMPTY 4u
#define UR_LABEL_R_SELECT_NOT_VISIBLE 5u
#define UR_LABEL_R_TARGET_SELECTED 6u
#define UR_LABEL_R_SELECT_CAP 7u
#define UR_LABEL_R_SELECT_BUILDING 8u
#define UR_LABEL_R_TARGET_UNIT_MISSING 9u
#define UR_LABEL_R_TARGET_UNIT_CAP 10u
#define UR_LABEL_R_TARGET_LOC 11u
#define UR_LABEL_R_TARGET_NOT_IN_TRANSPORT 12u
#define UR_LABEL_REASONS 13u

typedef struct UrLabelCmds {
    const uint32_t* frame;
    const uint8_t* tile_coords;
    const uint16_t* action;
    const uint16_t* n_sel;
    const int32_t* sel;
    const int32_t* target;
    const uint16_t* x;
    const uint16_t* y;
    const uint8_t* queued;
    const uint8_t* unknown;
    uint64_t n;
    uint64_t n_sel_total;
} UrLabelCmds;

typedef struct UrLabelStep {
    uint16_t action;
    uint8_t kind;
    uint8_t queued;
    uint8_t drop;
    uint8_t n_sel;
    uint16_t n_raw;
    int32_t target_unit;
    int32_t target_tile;
    uint32_t obs_step;
    uint32_t cmd_frame;
    uint32_t first_cmd;
    uint32_t delay;
    int32_t sel[UR_LABEL_MAX_GROUP];
} UrLabelStep;

typedef struct UrLabelCounts {
    uint64_t commands;
    uint64_t unknown;
    uint64_t known;
    uint64_t groups;
    uint64_t emitted;
    uint64_t overwrite;
    uint64_t cap;
    uint64_t end;
    uint64_t overwrite_raw;
    uint64_t cap_raw;
    uint64_t end_raw;
    uint64_t delay_hist[UR_LABEL_MAX_DEFER + 1];
    uint64_t steps;
    uint64_t noop_steps;
    uint64_t unknown_only_steps;
    uint64_t cutoff_steps;
    uint64_t teacher_drop_steps;
} UrLabelCounts;

typedef struct UrLabelHost {
    uint16_t action;
    uint8_t queued;
    uint8_t n_selected;
    uint8_t reason;
    uint8_t weight;
    uint16_t record_action;
    int32_t target_unit;
    int32_t target_loc;
    uint32_t selected[UR_FEAT_MAX_SELECT];
    uint32_t n_acting;
    uint32_t acting[UR_FEAT_MAX_SELECT];
} UrLabelHost;

typedef struct UrLabelValidity {
    uint64_t labeled;
    uint64_t invalid;
    uint64_t unknown;
    uint64_t by_reason[UR_LABEL_REASONS];
    uint32_t bc_excluded;
    uint32_t reserved;
} UrLabelValidity;

UR_API int32_t ur_label_steps(const UrFeat* f, const UrLabelCmds* cmds, uint32_t n_steps, uint32_t step_frames, uint32_t cutoff_frame, const uint8_t* teacher_drop,
                              UrLabelStep* out, UrLabelCounts* counts);
UR_API int32_t ur_label_resolve(const UrFeat* f, const UrFeatObs* obs, const void* raw_frame, uint64_t len, const UrLabelStep* step,
                                uint32_t step_frames, UrLabelHost* out);
UR_API int32_t ur_label_tally(UrLabelValidity* v, const UrLabelStep* step, const UrLabelHost* host);
UR_API const char* ur_label_reason_name(uint32_t reason);

UR_API uint32_t ur_label_layout_count(void);
UR_API int32_t ur_label_layout_get(uint32_t index, UrLayoutEntry* out);

#ifdef __cplusplus
}
#endif
