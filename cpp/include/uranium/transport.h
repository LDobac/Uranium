#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_TR_OK 0
#define UR_TR_ERR_TIMEOUT (-1)
#define UR_TR_ERR_PEER_GONE (-2)
#define UR_TR_ERR_TOO_BIG (-3)
#define UR_TR_ERR_IO (-4)
#define UR_TR_ERR_ADDR (-5)
#define UR_TR_ERR_IN_USE (-6)
#define UR_TR_ERR_ARG (-7)
#define UR_TR_ERR_VERSION (-8)

#define UR_TR_MAX_MESSAGE (64u << 20)
#define UR_TR_ADDR_LEN 128

typedef struct UrListener UrListener;
typedef struct UrConn UrConn;

UR_API int32_t ur_listen(const char* addr, uint64_t ring_bytes, UrListener** out);
UR_API int32_t ur_listener_addr(const UrListener* l, char* buf, uint64_t cap);
UR_API int32_t ur_accept(UrListener* l, int32_t timeout_ms, UrConn** out);
UR_API void ur_listener_close(UrListener* l);

UR_API int32_t ur_connect(const char* addr, int32_t timeout_ms, UrConn** out);
UR_API int32_t ur_send(UrConn* c, const void* data, uint32_t len, int32_t timeout_ms);
UR_API int32_t ur_recv(UrConn* c, void* buf, uint32_t cap, uint32_t* len, int32_t timeout_ms);
UR_API int32_t ur_conn_is_shm(const UrConn* c);
UR_API void ur_conn_close(UrConn* c);

#ifdef __cplusplus
}
#endif
