#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(URANIUM_CPP_BUILD)
#define UR_API __declspec(dllexport)
#else
#define UR_API __declspec(dllimport)
#endif
#else
#define UR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define UR_ABI_VERSION 3u

#define UR_ZSTD_ERR_ALLOC (-4294967296LL)

#define UR_COMPILER_UNKNOWN 0u
#define UR_COMPILER_MSVC 1u
#define UR_COMPILER_GCC 2u
#define UR_COMPILER_CLANG 3u

typedef struct UrBuildInfo {
    uint32_t abi_version;
    uint32_t zstd_version;
    uint32_t compiler;
    uint32_t compiler_version;
    uint64_t pointer_size;
} UrBuildInfo;

typedef struct UrLayoutEntry {
    const char* type_name;
    const char* field_name;
    uint64_t type_size;
    uint64_t offset;
    uint64_t size;
} UrLayoutEntry;

UR_API uint32_t ur_abi_version(void);
UR_API void ur_build_info(UrBuildInfo* out);
UR_API uint32_t ur_layout_count(void);
UR_API int32_t ur_layout_get(uint32_t index, UrLayoutEntry* out);

UR_API uint64_t ur_zstd_bound(uint64_t src_size);
UR_API int64_t ur_zstd_compress(void* dst, uint64_t dst_cap, const void* src, uint64_t src_size, int32_t level);
UR_API int64_t ur_zstd_decompress(void* dst, uint64_t dst_cap, const void* src, uint64_t src_size);
UR_API void ur_sha256(const void* data, uint64_t n, uint8_t* out);
UR_API uint64_t ur_fnv1a64(const void* data, uint64_t n);

#ifdef __cplusplus
}
#endif
