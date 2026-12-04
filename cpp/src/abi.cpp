#include "uranium/abi.h"
#include "layout.hpp"
#include "uranium/proto.h"

namespace {

constexpr UrLayoutEntry kLayouts[] = {
    UR_LAYOUT(UrBuildInfo, abi_version),
    UR_LAYOUT(UrBuildInfo, zstd_version),
    UR_LAYOUT(UrBuildInfo, compiler),
    UR_LAYOUT(UrBuildInfo, compiler_version),
    UR_LAYOUT(UrBuildInfo, pointer_size),
    UR_LAYOUT(UrLayoutEntry, type_name),
    UR_LAYOUT(UrLayoutEntry, field_name),
    UR_LAYOUT(UrLayoutEntry, type_size),
    UR_LAYOUT(UrLayoutEntry, offset),
    UR_LAYOUT(UrLayoutEntry, size),
    UR_LAYOUT(UrMsgHeader, magic),
    UR_LAYOUT(UrMsgHeader, protocol_version),
    UR_LAYOUT(UrMsgHeader, kind),
    UR_LAYOUT(UrMsgHeader, size),
    UR_LAYOUT(UrHello, header),
    UR_LAYOUT(UrHello, game_id),
    UR_LAYOUT(UrHello, backend),
    UR_LAYOUT(UrHello, mode),
    UR_LAYOUT(UrHello, slot),
    UR_LAYOUT(UrHello, reserved),
    UR_LAYOUT(UrHello, game_version),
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
