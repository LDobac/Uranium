#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_LOADER_ERR_ARG (-1)
#define UR_LOADER_ERR_STATE (-2)
#define UR_LOADER_ERR_IO (-3)
#define UR_LOADER_ERR_FORMAT (-4)
#define UR_LOADER_ERR_CAP (-5)
#define UR_LOADER_ERR_INTERNAL (-6)

#define UR_LOADER_END 1

#define UR_LOADER_ROW_VALID 1u
#define UR_LOADER_ROW_START 2u

#define UR_LOADER_ALIGN 64u
#define UR_LOADER_NO_FILE 0xFFFFFFFFu

typedef struct UrLoaderHead {
    uint64_t batch;
    uint64_t arena_used;
    uint32_t lanes;
    uint32_t steps;
    uint32_t valid_rows;
    uint32_t reserved;
} UrLoaderHead;

typedef struct UrLoaderRow {
    uint64_t item;
    uint64_t offset[2];
    uint32_t size[2];
    uint32_t step;
    uint32_t frame;
    uint32_t flags;
    uint32_t reserved;
} UrLoaderRow;

UR_API int32_t ur_loader_last_error(char* out, uint64_t cap);
UR_API uint64_t ur_loader_arena_offset(uint32_t lanes, uint32_t steps);

UR_API void* ur_loader_new(uint32_t lanes, uint32_t steps, uint32_t step_frames, uint32_t n_buffers, void* const* buffers,
                           uint64_t buffer_bytes);
UR_API int32_t ur_loader_add_file(void* h, const char* path);
UR_API int32_t ur_loader_add_item(void* h, uint32_t lane, uint64_t item, uint32_t grid_file, uint32_t mid_file, uint32_t n_grid_steps,
                                  uint32_t n_steps, uint32_t n_bundles, const uint64_t* bundles);
UR_API int32_t ur_loader_seek(void* h, const uint64_t* pos, uint32_t n);
UR_API int32_t ur_loader_start(void* h);
UR_API int32_t ur_loader_next(void* h, uint32_t* buffer);
UR_API int32_t ur_loader_release(void* h, uint32_t buffer);
UR_API int32_t ur_loader_position(void* h, uint64_t* out, uint32_t n);
UR_API int32_t ur_loader_open_files(void* h, uint64_t* now, uint64_t* peak);
UR_API void ur_loader_free(void* h);

#ifdef __cplusplus
}
#endif
