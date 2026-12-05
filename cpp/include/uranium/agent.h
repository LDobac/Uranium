#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_AG_EV_START 1u
#define UR_AG_EV_FRAME 2u
#define UR_AG_EV_END 3u
#define UR_AG_EV_GONE 4u

#define UR_AG_MSG_INFO 0u
#define UR_AG_MSG_FRAME 1u
#define UR_AG_MSG_PRIV 2u
#define UR_AG_MSG_END 3u
#define UR_AG_MSG_HELLO 4u

#define UR_AG_ERR_SESSION (-20)
#define UR_AG_ERR_STATE (-21)
#define UR_AG_ERR_EMPTY (-22)
#define UR_AG_ERR_CLOSED (-23)
#define UR_AG_ERR_KICKED (-24)

typedef struct UrAgentServer UrAgentServer;

typedef struct UrAgentEvent {
    uint64_t session;
    uint64_t game_id;
    uint32_t kind;
    uint32_t frame;
    int32_t error;
    uint8_t slot;
    uint8_t mode;
    uint8_t backend;
    uint8_t has_priv;
    uint32_t msg_len;
    uint32_t priv_len;
} UrAgentEvent;

typedef struct UrAgentStats {
    uint64_t accepted;
    uint64_t rejected;
    uint64_t frames;
    uint64_t replies;
    uint64_t polls;
    uint64_t batched_frames;
    uint32_t live_sessions;
    uint32_t max_batch;
} UrAgentStats;

UR_API int32_t ur_agent_server_new(UrAgentServer** out);
UR_API int32_t ur_agent_listen(UrAgentServer* s, const char* addr, uint64_t ring_bytes, char* bound, uint64_t cap);
UR_API int32_t ur_agent_poll(UrAgentServer* s, UrAgentEvent* events, uint32_t cap, uint32_t min_frames, int32_t wait_ms,
                             int32_t timeout_ms);
UR_API int64_t ur_agent_msg(UrAgentServer* s, uint64_t session, uint32_t which, void* buf, uint64_t cap);
UR_API int32_t ur_agent_reply(UrAgentServer* s, uint64_t session, const void* act, uint64_t len, int32_t timeout_ms);
UR_API int32_t ur_agent_kick(UrAgentServer* s, uint64_t session);
UR_API int32_t ur_agent_release(UrAgentServer* s, uint64_t session);
UR_API void ur_agent_stats(const UrAgentServer* s, UrAgentStats* out);
UR_API void ur_agent_server_free(UrAgentServer* s);

#ifdef __cplusplus
}
#endif
