#include "ext0018.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace urb {
namespace {

void* lookup(const char* name) {
#if defined(_WIN32)
    HMODULE m = GetModuleHandleA("BWAPI.dll");
    return m ? reinterpret_cast<void*>(GetProcAddress(m, name)) : nullptr;
#else
    return dlsym(RTLD_DEFAULT, name);
#endif
}

}

Vision0018 resolve_vision_0018() {
    Vision0018 v;
    v.detected_by_fn = reinterpret_cast<int (*)(const void*, const void*)>(lookup("uranium_unit_detected_by"));
    v.tile_vision_fn = reinterpret_cast<int (*)(int, int, const void*)>(lookup("uranium_tile_vision"));
    return v;
}

}
