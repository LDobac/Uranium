#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_PROTOCOL_VERSION 6u
#define UR_MSG_MAGIC 0x4D52555Au
#define UR_GAME_VERSION_LEN 32

#define UR_MSG_HELLO 1u
#define UR_MSG_GAME_INFO 2u
#define UR_MSG_PRIVILEGED 3u
#define UR_MSG_RAW_FRAME 4u
#define UR_MSG_ACT 5u
#define UR_MSG_GAME_END 6u

#define UR_BACKEND_OPENBW 0u
#define UR_BACKEND_REMASTERED 1u
#define UR_MODE_LOCKSTEP 0u
#define UR_MODE_REALTIME 1u

#define UR_MSG_OK 0
#define UR_MSG_ERR_SHORT (-1)
#define UR_MSG_ERR_MAGIC (-2)
#define UR_MSG_ERR_VERSION (-3)
#define UR_MSG_ERR_SIZE (-4)
#define UR_MSG_ERR_KIND (-5)
#define UR_MSG_ERR_FIELD (-6)

typedef struct UrMsgHeader {
    uint32_t magic;
    uint32_t protocol_version;
    uint32_t kind;
    uint32_t size;
} UrMsgHeader;

typedef struct UrHello {
    UrMsgHeader header;
    uint64_t game_id;
    uint8_t backend;
    uint8_t mode;
    uint8_t slot;
    uint8_t reserved;
    char game_version[UR_GAME_VERSION_LEN];
} UrHello;

UR_API void ur_msg_header_init(UrMsgHeader* h, uint32_t kind, uint32_t size);
UR_API int32_t ur_msg_check(const void* msg, uint64_t len);
UR_API int32_t ur_hello_check(const void* msg, uint64_t len);

#ifdef __cplusplus
}
#endif
