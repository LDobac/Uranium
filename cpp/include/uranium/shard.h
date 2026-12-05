#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_SHARD_ERR_ARG (-1)
#define UR_SHARD_ERR_FORMAT (-2)
#define UR_SHARD_ERR_CAP (-3)
#define UR_SHARD_ERR_INPUT (-4)
#define UR_SHARD_ERR_INTERNAL (-5)

UR_API int32_t ur_shard_last_error(char* out, uint64_t cap);

UR_API int64_t ur_shard_pack(const char* const* names, const void* const* data, const uint64_t* sizes, uint32_t n, int32_t level, void* out,
                             uint64_t cap);
UR_API int32_t ur_shard_unpack_open(const void* blob, uint64_t n, void** out);
UR_API int32_t ur_shard_unpack_count(void* h);
UR_API int64_t ur_shard_unpack_col(void* h, uint32_t index, char* name, uint64_t name_cap, void* out, uint64_t cap);
UR_API void ur_shard_unpack_free(void* h);

UR_API void* ur_shard_enc_new(int32_t level);
UR_API int32_t ur_shard_enc_push(void* enc, const void* self_obs, uint64_t self_len, const void* opp_obs, uint64_t opp_len);
UR_API int32_t ur_shard_enc_finish(void* enc);
UR_API uint32_t ur_shard_enc_bundles(void* enc);
UR_API int32_t ur_shard_enc_bundle_steps(void* enc, uint32_t index, uint32_t* first_step, uint32_t* n_steps);
UR_API int64_t ur_shard_enc_bundle(void* enc, uint32_t index, uint32_t kind, void* out, uint64_t cap);
UR_API void ur_shard_enc_free(void* enc);

UR_API int32_t ur_shard_dec_open(const void* grid, uint64_t grid_len, const void* mid, uint64_t mid_len, void** out);
UR_API int64_t ur_shard_dec_view(void* h, uint32_t view, void* out, uint64_t cap, uint32_t* n_obs);
UR_API void ur_shard_dec_free(void* h);

#ifdef __cplusplus
}
#endif
