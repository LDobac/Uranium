#include <zstd.h>

#include "uranium/abi.h"

static_assert(ZSTD_VERSION_NUMBER == URANIUM_ZSTD_VERSION, "vendored zstd version differs from CMake pin");

extern "C" {

UR_API uint64_t ur_zstd_bound(uint64_t src_size) { return ZSTD_compressBound(static_cast<size_t>(src_size)); }

UR_API int64_t ur_zstd_compress(void* dst, uint64_t dst_cap, const void* src, uint64_t src_size, int32_t level) {
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    if (cctx == nullptr) return UR_ZSTD_ERR_ALLOC;
    size_t r = ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
    if (!ZSTD_isError(r)) r = ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
    if (!ZSTD_isError(r)) r = ZSTD_CCtx_setParameter(cctx, ZSTD_c_contentSizeFlag, 1);
    if (!ZSTD_isError(r)) r = ZSTD_compress2(cctx, dst, static_cast<size_t>(dst_cap), src, static_cast<size_t>(src_size));
    ZSTD_freeCCtx(cctx);
    if (ZSTD_isError(r)) return -static_cast<int64_t>(ZSTD_getErrorCode(r)) - 1;
    return static_cast<int64_t>(r);
}

UR_API int64_t ur_zstd_decompress(void* dst, uint64_t dst_cap, const void* src, uint64_t src_size) {
    size_t r = ZSTD_decompress(dst, static_cast<size_t>(dst_cap), src, static_cast<size_t>(src_size));
    if (ZSTD_isError(r)) return -static_cast<int64_t>(ZSTD_getErrorCode(r)) - 1;
    return static_cast<int64_t>(r);
}

}
