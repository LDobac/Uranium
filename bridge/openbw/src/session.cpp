#include "session.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>

#include "uranium/sha256.hpp"

namespace urb {
namespace {

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

auto effect_key(const UrEffectRec& e) {
    return std::make_tuple(e.bullet_type, e.x, e.y, e.remaining, e.owner, e.source, e.target, e.target_x, e.target_y, e.vx, e.vy,
                           e.angle);
}

template <class T>
bool read_array(const uint8_t* base, const UrArray& a, std::vector<T>& out) {
    if (a.rec_size < sizeof(T)) return false;
    out.resize(a.n);
    for (uint32_t i = 0; i < a.n; ++i) std::memcpy(&out[i], base + a.off + static_cast<size_t>(i) * a.rec_size, sizeof(T));
    return true;
}

}

bool hex_hash(const std::string& s, std::array<uint8_t, 32>& out) {
    if (s.size() != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        int a = nib(s[2 * i]), b = nib(s[2 * i + 1]);
        if (a < 0 || b < 0) return false;
        out[i] = (uint8_t)(a * 16 + b);
    }
    return true;
}

std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}

uint64_t env_u64(const char* name, uint64_t fallback) {
    std::string v = env(name);
    if (v.empty()) return fallback;
    char* end = nullptr;
    unsigned long long x = std::strtoull(v.c_str(), &end, 10);
    return end && *end == 0 ? static_cast<uint64_t>(x) : fallback;
}

void log(const std::string& msg) { std::fprintf(stderr, "[uranium-bridge] %s\n", msg.c_str()); }

std::string surrender_check(uint32_t n_cmds, const std::string& chat) {
    if (n_cmds != 0) return "010-R13: surrender with " + std::to_string(n_cmds) + " commands";
    if (chat.size() >= UR_MAX_SURRENDER_CHAT)
        return "010-R13: surrender chat is " + std::to_string(chat.size()) + " bytes (max " + std::to_string(UR_MAX_SURRENDER_CHAT - 1) + ")";
    if (chat.find('\0') != std::string::npos) return "010-R13: surrender chat contains NUL";
    return "";
}

std::string parse_act(const std::vector<uint8_t>& msg, Act& out) {
    int32_t rc = ur_msg_check(msg.data(), msg.size());
    if (rc != UR_MSG_OK) return "bad message (" + std::to_string(rc) + ")";
    UrActMsg m;
    std::memcpy(&m, msg.data(), sizeof(UrMsgHeader));
    if (m.header.kind != UR_MSG_ACT) return "expected Act, got kind " + std::to_string(m.header.kind);
    std::memcpy(&m, msg.data(), sizeof m);
    std::vector<uint8_t> chat;
    if (!read_array(msg.data(), m.cmds, out.cmds) || !read_array(msg.data(), m.unit_pool, out.pool) ||
        !read_array(msg.data(), m.surrender_chat, chat))
        return "bad Act arrays";
    for (const UrCmdRec& c : out.cmds) {
        if (c.kind > UR_CMD_SET_RALLY) return "unknown command kind " + std::to_string(c.kind);
        if (c.kind == UR_CMD_UNIT &&
            (c.n_units > 12 || static_cast<uint64_t>(c.units_offset) + c.n_units > out.pool.size() || c.order > UR_ORD_UNLOAD))
            return "bad unit command";
    }
    out.advance_frames = m.advance_frames < 1 ? 1 : m.advance_frames;
    out.surrender = m.surrender != 0;
    out.chat.assign(chat.begin(), chat.end());
    if (out.surrender) {
        std::string e = surrender_check(static_cast<uint32_t>(out.cmds.size()), out.chat);
        if (!e.empty()) return e;
    } else if (!out.chat.empty()) {
        return "surrender chat without surrender";
    }
    return "";
}

void sort_events(std::vector<UrEventRec>& ev) { ev.resize(ur_events_sort(ev.data(), static_cast<uint32_t>(ev.size()))); }

void sort_effects(std::vector<UrEffectRec>& ef) {
    std::stable_sort(ef.begin(), ef.end(), [](const UrEffectRec& a, const UrEffectRec& b) { return effect_key(a) < effect_key(b); });
}

const std::vector<uint8_t>& encode_frame(ur::MsgBuilder& b, uint16_t w, uint16_t h, const Observation& o) {
    std::vector<UrUnitRec> units = o.units;
    std::stable_sort(units.begin(), units.end(), [](const UrUnitRec& x, const UrUnitRec& y) { return x.id < y.id; });
    std::vector<UrEventRec> events = o.events;
    sort_events(events);
    std::vector<UrEffectRec> effects = o.effects;
    sort_effects(effects);
    b.begin(UR_MSG_RAW_FRAME);
    UrRawFrameMsg* m = b.body<UrRawFrameMsg>();
    m->frame = o.frame;
    m->width_tiles = w;
    m->height_tiles = h;
    m->self_state = o.self_state;
    m->self_score = o.self_score;
    b.array(units);
    b.array(events);
    b.array(effects);
    std::vector<uint8_t> bits;
    size_t tiles = static_cast<size_t>(w) * h;
    for (const std::vector<uint8_t>* g : {&o.visible, &o.explored, &o.creep}) {
        ur::pack_bits(g->data(), std::min(tiles, g->size()), bits);
        b.array(bits);
    }
    b.array(o.killed_counts);
    b.array(o.dead_counts);
    return b.finish();
}

Session::~Session() { ur_conn_close(conn_); }

bool Session::send(const std::vector<uint8_t>& m) {
    int32_t rc = ur_send(conn_, m.data(), static_cast<uint32_t>(m.size()), 60000);
    if (rc != UR_TR_OK) log("send failed (" + std::to_string(rc) + ")");
    return rc == UR_TR_OK;
}

bool Session::start(const StaticInfo& info) {
    started_us_ = now_us();
    w_ = info.width;
    h_ = info.height;
    std::string addr = env("URANIUM_AGENT_ADDR");
    if (addr.empty()) {
        log("URANIUM_AGENT_ADDR not set");
        return false;
    }
    int32_t rc = ur_connect(addr.c_str(), 30000, &conn_);
    if (rc != UR_TR_OK) {
        log("connect " + addr + " failed (" + std::to_string(rc) + ")");
        return false;
    }
    b_.begin(UR_MSG_HELLO);
    UrHello* hello = b_.body<UrHello>();
    hello->game_id = env_u64("URANIUM_GAME_ID", 0);
    hello->backend = UR_BACKEND_OPENBW;
    hello->mode = UR_MODE_LOCKSTEP;
    hello->slot = info.self_id;
    std::strncpy(hello->game_version, "openbw-bwapi-4.2", UR_GAME_VERSION_LEN - 1);
    if (!send(b_.finish())) return false;

    std::array<uint8_t, 32> hash{};
    if (!info.map_hash_hex.empty()) {
        if (!hex_hash(info.map_hash_hex, hash)) {
            log("bad map hash " + info.map_hash_hex);
            return false;
        }
    } else if (!ur::sha256_file(info.map_path, hash)) {
        log("cannot read map " + info.map_path + " for hashing");
        hash.fill(0);
    }
    std::vector<UrPlayerRec> players = info.players;
    std::sort(players.begin(), players.end(), [](const UrPlayerRec& a, const UrPlayerRec& b) { return a.id < b.id; });
    b_.begin(UR_MSG_GAME_INFO);
    UrGameInfoMsg* g = b_.body<UrGameInfoMsg>();
    std::memcpy(g->map_hash, hash.data(), 32);
    std::strncpy(g->map_name, info.map_name.c_str(), UR_MAP_NAME_LEN - 1);
    g->width_tiles = info.width;
    g->height_tiles = info.height;
    g->self_player = info.self_id;
    b_.array(players);
    std::vector<uint8_t> bits;
    ur::pack_bits(info.walkable.data(), info.walkable.size(), bits);
    b_.array(bits);
    ur::pack_bits(info.buildable.data(), info.buildable.size(), bits);
    b_.array(bits);
    b_.array(info.ground_height);
    b_.array(info.starts.data(), static_cast<uint32_t>(info.starts.size() / 2), 4);
    return send(b_.finish());
}

bool Session::step(const Observation& obs, const PrivilegedObs* priv, Act& act) {
    int64_t t0 = now_us();
    if (priv) {
        b_.begin(UR_MSG_PRIVILEGED);
        UrPrivilegedMsg* p = b_.body<UrPrivilegedMsg>();
        p->frame = obs.frame;
        p->enemy = priv->enemy;
        b_.array(priv->completed);
        b_.array(priv->in_production);
        if (!send(b_.finish())) return false;
    }
    if (!send(encode_frame(b_, w_, h_, obs))) return false;
    int64_t t1 = now_us();
    uint32_t n = 0;
    in_.resize(1 << 16);
    int32_t rc = ur_recv(conn_, in_.data(), static_cast<uint32_t>(in_.size()), &n, -1);
    if (rc == UR_TR_ERR_TOO_BIG) {
        in_.resize(n);
        rc = ur_recv(conn_, in_.data(), n, &n, -1);
    }
    if (rc != UR_TR_OK) {
        log("recv Act failed (" + std::to_string(rc) + ")");
        return false;
    }
    in_.resize(n);
    int64_t t2 = now_us();
    std::string err = parse_act(in_, act);
    if (!err.empty()) {
        log("Act rejected at frame " + std::to_string(obs.frame) + ": " + err);
        return false;
    }
    if (act.surrender) {
        log("011-R21: surrender at frame " + std::to_string(obs.frame));
        act.advance_frames = kSurrenderLeaveFrames;
    }
    next_frame_ = obs.frame + act.advance_frames;
    ++observations_;
    serialize_us_.push_back(static_cast<double>(t1 - t0));
    agent_wait_us_ += t2 - t1;
    in_bridge_us_ += t2 - t0;
    return true;
}

void Session::end(int32_t winner, uint8_t reason, uint32_t frame, const Observation* last) {
    if (conn_ == nullptr) return;
    std::vector<uint8_t> final_frame;
    if (last) final_frame = encode_frame(b_, w_, h_, *last);
    double p99 = 0;
    if (!serialize_us_.empty()) {
        std::sort(serialize_us_.begin(), serialize_us_.end());
        size_t i = std::min(serialize_us_.size() - 1, static_cast<size_t>(serialize_us_.size() * 0.99));
        p99 = serialize_us_[i];
    }
    b_.begin(UR_MSG_GAME_END);
    UrGameEndMsg* e = b_.body<UrGameEndMsg>();
    e->winner = winner;
    e->frame = frame;
    e->reason = reason;
    e->has_stats = 1;
    e->game_frames = frame;
    e->observations = observations_;
    int64_t total = now_us() - started_us_;
    e->game_time_ms = static_cast<double>(std::max<int64_t>(0, total - in_bridge_us_)) / 1000.0;
    e->agent_wait_ms = static_cast<double>(agent_wait_us_) / 1000.0;
    e->serialize_us_p99 = p99;
    b_.array(final_frame);
    send(b_.finish());
}

}
