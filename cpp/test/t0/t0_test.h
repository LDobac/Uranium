#pragma once

#include "uranium/t0.h"

#ifdef __cplusplus
extern "C" {
#endif

UR_API uint64_t ur_t0_golden_digest(int32_t via_messages);
UR_API uint32_t ur_t0_selftest_count(void);
UR_API const char* ur_t0_selftest_name(uint32_t index);
UR_API int32_t ur_t0_selftest_run(uint32_t index, char* msg, uint64_t cap);

#ifdef __cplusplus
}
#endif
