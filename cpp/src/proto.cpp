#include "uranium/proto.h"

#include <cstring>

namespace {

bool known_kind(uint32_t k) { return k >= UR_MSG_HELLO && k <= UR_MSG_GAME_END; }

}

extern "C" {

UR_API void ur_msg_header_init(UrMsgHeader* h, uint32_t kind, uint32_t size) {
    if (h == nullptr) return;
    h->magic = UR_MSG_MAGIC;
    h->protocol_version = UR_PROTOCOL_VERSION;
    h->kind = kind;
    h->size = size;
}

UR_API int32_t ur_msg_check(const void* msg, uint64_t len) {
    if (msg == nullptr || len < sizeof(UrMsgHeader)) return UR_MSG_ERR_SHORT;
    UrMsgHeader h;
    std::memcpy(&h, msg, sizeof h);
    if (h.magic != UR_MSG_MAGIC) return UR_MSG_ERR_MAGIC;
    if (h.protocol_version != UR_PROTOCOL_VERSION) return UR_MSG_ERR_VERSION;
    if (h.size != len) return UR_MSG_ERR_SIZE;
    if (!known_kind(h.kind)) return UR_MSG_ERR_KIND;
    return UR_MSG_OK;
}

UR_API int32_t ur_hello_check(const void* msg, uint64_t len) {
    int32_t r = ur_msg_check(msg, len);
    if (r != UR_MSG_OK) return r;
    UrHello m;
    if (len != sizeof m) return UR_MSG_ERR_SIZE;
    std::memcpy(&m, msg, sizeof m);
    if (m.header.kind != UR_MSG_HELLO) return UR_MSG_ERR_KIND;
    if (m.backend > UR_BACKEND_REMASTERED || m.mode > UR_MODE_REALTIME || m.reserved != 0) return UR_MSG_ERR_FIELD;
    if (std::memchr(m.game_version, 0, UR_GAME_VERSION_LEN) == nullptr) return UR_MSG_ERR_FIELD;
    return UR_MSG_OK;
}

}
