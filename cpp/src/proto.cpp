#include "uranium/proto.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <tuple>

#include "uranium/proto_codec.hpp"

namespace ur {
namespace {

std::tuple<int, int64_t, int64_t> event_key(const UrEventRec& e) {
    switch (e.kind) {
        case UR_EV_NUKE: return {e.kind, e.x, e.y};
        case UR_EV_CMD_FAILED: return {e.kind, e.unit, e.x};
        case UR_EV_UNIT_REJECTED: return {e.kind, e.x, static_cast<uint32_t>(e.unit)};
        default: return {e.kind, static_cast<uint32_t>(e.unit), 0};
    }
}

constexpr MsgSchema kSchemas[] = {
    {UR_MSG_HELLO, sizeof(UrHello), 0, {}},
    {UR_MSG_GAME_INFO, sizeof(UrGameInfoMsg), 5, {sizeof(UrPlayerRec), 1, 1, 1, 4}},
    {UR_MSG_PRIVILEGED, sizeof(UrPrivilegedMsg), 2, {sizeof(UrTypeCountRec), sizeof(UrTypeCountRec)}},
    {UR_MSG_RAW_FRAME, sizeof(UrRawFrameMsg), 8, {sizeof(UrUnitRec), sizeof(UrEventRec), sizeof(UrEffectRec), 1, 1, 1, 2, 2}},
    {UR_MSG_ACT, sizeof(UrActMsg), 3, {sizeof(UrCmdRec), 4, 1}},
    {UR_MSG_GAME_END, sizeof(UrGameEndMsg), 1, {1}},
};

static_assert(offsetof(UrGameInfoMsg, players) == sizeof(UrGameInfoMsg) - 16 * 5);
static_assert(offsetof(UrPrivilegedMsg, completed) == sizeof(UrPrivilegedMsg) - 16 * 2);
static_assert(offsetof(UrRawFrameMsg, units) == sizeof(UrRawFrameMsg) - 16 * 8);
static_assert(offsetof(UrActMsg, cmds) == sizeof(UrActMsg) - 16 * 3);
static_assert(offsetof(UrGameEndMsg, final_frame) == sizeof(UrGameEndMsg) - 16 * 1);
static_assert(sizeof(UrUnitRec) == 128 && sizeof(UrEffectRec) == 36 && sizeof(UrPlayerStateRec) == 104 && sizeof(UrCmdRec) == 28);

}

const MsgSchema* msg_schema(uint32_t kind) {
    for (const MsgSchema& s : kSchemas)
        if (s.kind == kind) return &s;
    return nullptr;
}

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
    const ur::MsgSchema* s = ur::msg_schema(h.kind);
    if (s == nullptr) return UR_MSG_ERR_KIND;
    if (len < s->body || (s->n_arrays == 0 && len != s->body)) return UR_MSG_ERR_SIZE;
    const uint8_t* base = static_cast<const uint8_t*>(msg);
    for (uint32_t i = 0; i < s->n_arrays; ++i) {
        UrArray a;
        std::memcpy(&a, base + s->body - 16u * (s->n_arrays - i), sizeof a);
        uint64_t end = static_cast<uint64_t>(a.off) + static_cast<uint64_t>(a.n) * a.rec_size;
        if (a.off % 8 != 0 || a.off < s->body || a.rec_size < s->min_rec[i] || a.reserved != 0 || end > len)
            return UR_MSG_ERR_ARRAY;
    }
    return UR_MSG_OK;
}

UR_API int32_t ur_hello_check(const void* msg, uint64_t len) {
    int32_t r = ur_msg_check(msg, len);
    if (r != UR_MSG_OK) return r;
    UrHello m;
    std::memcpy(&m, msg, sizeof m);
    if (m.header.kind != UR_MSG_HELLO) return UR_MSG_ERR_KIND;
    if (m.backend > UR_BACKEND_REMASTERED || m.mode > UR_MODE_REALTIME || m.reserved != 0) return UR_MSG_ERR_FIELD;
    if (std::memchr(m.game_version, 0, UR_GAME_VERSION_LEN) == nullptr) return UR_MSG_ERR_FIELD;
    return UR_MSG_OK;
}

UR_API int64_t ur_msg_reencode(const void* msg, uint64_t len, void* out, uint64_t cap) {
    int32_t r = ur_msg_check(msg, len);
    if (r != UR_MSG_OK) return r;
    const uint8_t* base = static_cast<const uint8_t*>(msg);
    UrMsgHeader h;
    std::memcpy(&h, msg, sizeof h);
    const ur::MsgSchema* s = ur::msg_schema(h.kind);
    ur::MsgBuilder b;
    b.begin(h.kind);
    std::memcpy(b.body<uint8_t>() + sizeof(UrMsgHeader), base + sizeof(UrMsgHeader), s->body - sizeof(UrMsgHeader));
    for (uint32_t i = 0; i < s->n_arrays; ++i) {
        UrArray a;
        std::memcpy(&a, base + s->body - 16u * (s->n_arrays - i), sizeof a);
        b.array(base + a.off, a.n, a.rec_size);
    }
    const std::vector<uint8_t>& v = b.finish();
    if (v.size() > cap) return UR_MSG_ERR_SIZE;
    std::memcpy(out, v.data(), v.size());
    return static_cast<int64_t>(v.size());
}

}

UR_API uint32_t ur_events_sort(UrEventRec* ev, uint32_t n) {
    if (ev == nullptr) return 0;
    UrEventRec* end = std::remove_if(ev, ev + n, [](const UrEventRec& e) { return e.kind <= UR_EV_EVADE && e.unit < 0; });
    std::stable_sort(ev, end, [](const UrEventRec& a, const UrEventRec& b) { return ur::event_key(a) < ur::event_key(b); });
    return static_cast<uint32_t>(end - ev);
}
