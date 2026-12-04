#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_PKWARE_ERR_INPUT_END (-1)
#define UR_PKWARE_ERR_HEADER (-2)
#define UR_PKWARE_ERR_DISTANCE (-3)
#define UR_PKWARE_ERR_OUTPUT_FULL (-4)
#define UR_PKWARE_ERR_CODE (-5)

UR_API int64_t ur_pkware_explode(void* dst, uint64_t dst_cap, const void* src, uint64_t src_size);

#ifdef __cplusplus
}
#endif
