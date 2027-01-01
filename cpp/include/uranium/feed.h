#pragma once

#include "uranium/abi.h"
#include "uranium/feat.h"
#include "uranium/label.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_FEED_ERR_ARG (-1)
#define UR_FEED_ERR_STATE (-2)
#define UR_FEED_ERR_IO (-3)
#define UR_FEED_ERR_FORMAT (-4)
#define UR_FEED_ERR_CAP (-5)
#define UR_FEED_ERR_INTERNAL (-6)
#define UR_FEED_ERR_FEAT (-7)
#define UR_FEED_ERR_LABEL (-8)

#define UR_FEED_END 1
#define UR_FEED_WAIT 2

#define UR_FEED_ENEMY 1u
#define UR_FEED_PRIVILEGED 2u
#define UR_FEED_PREPASS 4u
#define UR_FEED_COMPACT 8u

#define UR_FEED_ROW_VALID 1u
#define UR_FEED_ROW_START 2u
#define UR_FEED_ROW_TRAIN 4u
#define UR_FEED_ROW_BC_EXCLUDED 8u
#define UR_FEED_ROW_INVALID_RATIO 16u
#define UR_FEED_ROW_ACTION_UNKNOWN 32u

#define UR_FEED_INVALID_UNKNOWN 0u
#define UR_FEED_INVALID_NO 1u
#define UR_FEED_INVALID_YES 2u

#define UR_FEED_ALIGN 64u
#define UR_FEED_NO_FILE 0xFFFFFFFFu
#define UR_FEED_NO_STATIC 0xFFFFFFFFu

#define UR_FEED_F_HEAD 0u
#define UR_FEED_F_ROWS 1u
#define UR_FEED_F_LABEL 2u
#define UR_FEED_F_SELF 3u
#define UR_FEED_F_ENEMY 16u
#define UR_FEED_F_PRIVILEGED 29u
#define UR_FEED_F_MAP_BITS 30u
#define UR_FEED_F_MAP_COUNT 31u
#define UR_FEED_F_MAP_AGE 32u
#define UR_FEED_F_LOC_BITS 33u
#define UR_FEED_F_STATIC 34u
#define UR_FEED_F_BC_LABEL 35u
#define UR_FEED_OBS_FIELDS 13u
#define UR_FEED_FIELDS 36u
#define UR_FEED_OBS_SPATIAL 5u
#define UR_FEED_OBS_LOC 10u

#define UR_FEED_STATIC_CHANNELS 10u
#define UR_FEED_BIT_CHANNELS 11u
#define UR_FEED_COUNT_CHANNELS 4u
#define UR_FEED_COUNT_MAX 255u
#define UR_FEED_PLANE_BYTES 2048u

typedef struct UrFeedHead {
    uint64_t chunk;
    uint32_t lanes;
    uint32_t steps;
    uint32_t valid_rows;
    uint32_t n_static;
} UrFeedHead;

typedef struct UrFeedRow {
    uint64_t item;
    uint32_t step;
    uint32_t frame;
    uint32_t obs_step;
    uint32_t flags;
    uint32_t loss_mask;
    uint32_t n_self;
    uint32_t n_enemy;
    uint32_t source;
    uint16_t map_w;
    uint16_t map_h;
    uint8_t bc_weight;
    uint8_t last_action_unknown;
    uint8_t enemy_last_action_unknown;
    uint8_t sym;
    uint32_t static_slot;
    uint32_t bc_obs_step;
} UrFeedRow;

typedef struct UrFeedConfig {
    uint32_t lanes;
    uint32_t steps;
    uint32_t step_frames;
    uint32_t n_buffers;
    uint32_t prepass_threads;
    uint32_t ahead;
    uint32_t flags;
    uint32_t n_cap;
    uint32_t read_tries;
    uint32_t retry_ms;
    uint64_t buffer_bytes;
    uint64_t offset[UR_FEED_FIELDS];
    uint64_t row_bytes[UR_FEED_FIELDS];
} UrFeedConfig;

typedef struct UrFeedItem {
    uint64_t id;
    uint64_t cmd_off;
    uint64_t cmd_len;
    uint64_t event_off;
    uint64_t event_len;
    uint64_t bundle_at;
    uint64_t teacher_off;
    uint64_t teacher_len;
    uint64_t record_off;
    uint64_t record_len;
    uint32_t lane;
    uint32_t grid_file;
    uint32_t mid_file;
    uint32_t cmd_file;
    uint32_t event_file;
    uint32_t teacher_file;
    uint32_t record_file;
    uint32_t n_grid;
    uint32_t n_steps;
    uint32_t n_bundles;
} UrFeedItem;

typedef struct UrFeedGame {
    const void* game_info;
    uint64_t game_info_len;
    const void* enemy_game_info;
    uint64_t enemy_game_info_len;
    const UrMapPre* pre;
    int32_t map_family;
    uint32_t cutoff_frame;
    uint32_t first_step;
    uint32_t loss_mask;
    uint32_t source;
    uint8_t race_masked;
    uint8_t bc_excluded;
    uint8_t invalid;
    uint8_t unknown_all;
    uint8_t sym;
    uint8_t reserved[3];
    uint32_t unknown_threshold;
    uint64_t unknown_key;
} UrFeedGame;

typedef struct UrFeedMapSpec {
    uint8_t static_channels[UR_FEED_STATIC_CHANNELS];
    uint8_t bit_channels[UR_FEED_BIT_CHANNELS];
    uint8_t count_channels[UR_FEED_COUNT_CHANNELS];
    uint8_t age_channel;
    uint8_t reserved[6];
    float count_table[UR_FEED_COUNT_MAX + 1];
} UrFeedMapSpec;

typedef struct UrFeedStats {
    uint64_t chunks;
    uint64_t rows;
    uint64_t items;
    uint64_t prepass_items;
    uint64_t prepass_steps;
    uint64_t catch_up_steps;
    uint64_t lane_game_wait_ns;
    uint64_t lane_buffer_wait_ns;
    uint64_t consumer_wait_ns;
    uint64_t read_retries;
} UrFeedStats;

UR_API int32_t ur_feed_last_error(char* out, uint64_t cap);
UR_API void* ur_feed_new(const char* tables_dir, const UrFeedConfig* cfg, void* const* buffers, const uint8_t* tile_ops, uint32_t n_tile_ops);
UR_API int32_t ur_feed_add_file(void* h, const char* path);
UR_API int32_t ur_feed_add_items(void* h, const UrFeedItem* items, uint64_t n, const uint64_t* bundles, uint64_t n_bundle_words);
UR_API int32_t ur_feed_seek(void* h, const uint64_t* pos, uint32_t n);
UR_API int32_t ur_feed_start(void* h);
UR_API int32_t ur_feed_wanted(void* h, uint64_t* out, uint32_t cap);
UR_API int32_t ur_feed_prepare(void* h, uint64_t item, const UrFeedGame* game);
UR_API int32_t ur_feed_next(void* h, uint32_t* buffer, uint32_t timeout_ms);
UR_API int32_t ur_feed_release(void* h, uint32_t buffer);
UR_API int32_t ur_feed_position(void* h, uint64_t* out, uint32_t n);
UR_API int32_t ur_feed_validity(void* h, uint64_t item, UrLabelValidity* out);
UR_API int32_t ur_feed_counts(void* h, uint64_t item, UrLabelCounts* record, UrLabelCounts* teacher);
UR_API int32_t ur_feed_stats(void* h, UrFeedStats* out);
UR_API int32_t ur_feed_open_files(void* h, uint64_t* now, uint64_t* peak);
UR_API void ur_feed_free(void* h);
UR_API int32_t ur_feed_map_spec(UrFeedMapSpec* out);
UR_API int32_t ur_feed_map_summary(const uint8_t* bits, const uint8_t* count, const float* age, const uint8_t* statics, uint32_t n_static, const uint32_t* slot,
                                   const uint32_t* rows, uint64_t n, uint32_t blocks, uint32_t threads, float* out);
UR_API uint32_t ur_feed_layout_count(void);
UR_API int32_t ur_feed_layout_get(uint32_t index, UrLayoutEntry* out);

#ifdef __cplusplus
}
#endif
