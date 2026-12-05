#include "uranium/agent.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "uranium/proto.h"
#include "uranium/transport.h"

namespace {

constexpr int32_t kSliceMs = 200;
constexpr int32_t kRecvSliceMs = 2000;
constexpr int32_t kAcceptBackoffMs = 50;

enum class State { Hello, Info, Running, Waiting, Ended, Gone };

struct Session {
    uint64_t id = 0;
    UrConn* conn = nullptr;
    std::mutex send_mu;
    State state = State::Hello;
    UrHello hello{};
    std::vector<uint8_t> hello_msg;
    std::vector<uint8_t> info;
    std::vector<uint8_t> frame;
    std::vector<uint8_t> priv;
    std::vector<uint8_t> end;
    uint32_t frame_no = 0;
    bool priv_fresh = false;
    std::thread reader;
    std::atomic<bool> kicked{false};
};

struct Event {
    uint64_t session;
    uint32_t kind;
    int32_t error;
};

uint32_t msg_kind(const std::vector<uint8_t>& m) {
    return m.size() >= sizeof(UrMsgHeader) ? reinterpret_cast<const UrMsgHeader*>(m.data())->kind : 0;
}

}

struct UrAgentServer {
    std::mutex mu;
    std::condition_variable cv;
    std::map<uint64_t, std::shared_ptr<Session>> sessions;
    std::deque<Event> events;
    std::vector<UrListener*> listeners;
    std::vector<std::thread> acceptors;
    std::atomic<bool> stop{false};
    uint64_t next_id = 1;
    UrAgentStats stats{};

    void push(uint64_t session, uint32_t kind, int32_t error) {
        events.push_back({session, kind, error});
        if (kind == UR_AG_EV_FRAME) ++stats.frames;
        cv.notify_all();
    }

    void finish(const std::shared_ptr<Session>& s, State st, uint32_t kind, int32_t error) {
        std::lock_guard<std::mutex> g(mu);
        bool started = s->state != State::Hello && s->state != State::Info;
        s->state = st;
        if (stats.live_sessions && started) --stats.live_sessions;
        if (started || kind == UR_AG_EV_GONE) push(s->id, kind, error);
    }

    int32_t recv_msg(Session& s, std::vector<uint8_t>& buf) {
        buf.resize(std::max<size_t>(buf.capacity(), 1u << 16));
        for (;;) {
            if (stop) return UR_AG_ERR_CLOSED;
            if (s.kicked) return UR_AG_ERR_KICKED;
            uint32_t n = 0;
            int32_t rc = ur_recv(s.conn, buf.data(), static_cast<uint32_t>(buf.size()), &n, kRecvSliceMs);
            if (rc == UR_TR_ERR_TIMEOUT) continue;
            if (rc == UR_TR_ERR_TOO_BIG && n > buf.size()) {
                buf.resize(n);
                continue;
            }
            if (rc != UR_TR_OK) return rc;
            buf.resize(n);
            return UR_TR_OK;
        }
    }

    void read_loop(std::shared_ptr<Session> s) {
        std::vector<uint8_t> buf;
        int32_t rc = recv_msg(*s, buf);
        if (rc == UR_TR_OK) rc = ur_hello_check(buf.data(), buf.size());
        if (rc != UR_TR_OK) {
            {
                std::lock_guard<std::mutex> g(mu);
                ++stats.rejected;
            }
            finish(s, State::Gone, UR_AG_EV_GONE, rc);
            close_conn(*s);
            return;
        }
        {
            std::lock_guard<std::mutex> g(mu);
            std::memcpy(&s->hello, buf.data(), sizeof(UrHello));
            s->hello_msg = buf;
            s->state = State::Info;
        }
        for (;;) {
            rc = recv_msg(*s, buf);
            if (rc == UR_TR_OK) rc = ur_msg_check(buf.data(), buf.size());
            if (rc != UR_TR_OK) {
                finish(s, State::Gone, UR_AG_EV_GONE, rc);
                break;
            }
            uint32_t kind = msg_kind(buf);
            std::unique_lock<std::mutex> g(mu);
            if (kind == UR_MSG_GAME_INFO && s->state == State::Info) {
                s->info = buf;
                s->state = State::Running;
                ++stats.live_sessions;
                push(s->id, UR_AG_EV_START, 0);
            } else if (kind == UR_MSG_PRIVILEGED && s->state == State::Running && s->hello.mode == UR_MODE_LOCKSTEP) {
                s->priv = buf;
                s->priv_fresh = true;
            } else if (kind == UR_MSG_RAW_FRAME && (s->state == State::Running ||
                                                    (s->state == State::Waiting && s->hello.mode == UR_MODE_REALTIME))) {
                s->frame = buf;
                s->frame_no = reinterpret_cast<const UrRawFrameMsg*>(buf.data())->frame;
                bool replaced = s->state == State::Waiting;
                s->state = State::Waiting;
                if (s->priv_fresh && reinterpret_cast<const UrPrivilegedMsg*>(s->priv.data())->frame != s->frame_no)
                    s->priv_fresh = false;
                if (replaced)
                    events.erase(std::remove_if(events.begin(), events.end(),
                                                [&](const Event& e) { return e.session == s->id && e.kind == UR_AG_EV_FRAME; }),
                                 events.end());
                push(s->id, UR_AG_EV_FRAME, 0);
            } else if (kind == UR_MSG_GAME_END && (s->state == State::Running || s->state == State::Waiting)) {
                s->end = buf;
                g.unlock();
                finish(s, State::Ended, UR_AG_EV_END, 0);
                break;
            } else {
                g.unlock();
                finish(s, State::Gone, UR_AG_EV_GONE, UR_AG_ERR_STATE);
                break;
            }
        }
        close_conn(*s);
    }

    void close_conn(Session& s) {
        std::lock_guard<std::mutex> g(s.send_mu);
        if (s.conn) {
            ur_conn_close(s.conn);
            s.conn = nullptr;
        }
    }

    void accept_loop(UrListener* l) {
        while (!stop) {
            UrConn* c = nullptr;
            int32_t rc = ur_accept(l, kSliceMs, &c);
            if (rc != UR_TR_OK || c == nullptr) {
                if (rc != UR_TR_ERR_TIMEOUT) std::this_thread::sleep_for(std::chrono::milliseconds(kAcceptBackoffMs));
                continue;
            }
            auto s = std::make_shared<Session>();
            s->conn = c;
            std::lock_guard<std::mutex> g(mu);
            s->id = next_id++;
            ++stats.accepted;
            sessions[s->id] = s;
            s->reader = std::thread(&UrAgentServer::read_loop, this, s);
        }
    }

    size_t pending_frames() const {
        size_t n = 0;
        for (const Event& e : events) n += e.kind == UR_AG_EV_FRAME;
        return n;
    }

    bool all_waiting() const {
        for (const auto& kv : sessions)
            if (kv.second->state == State::Running) return false;
        return true;
    }

    ~UrAgentServer() {
        stop = true;
        for (std::thread& t : acceptors) t.join();
        for (UrListener* l : listeners) ur_listener_close(l);
        std::map<uint64_t, std::shared_ptr<Session>> all;
        {
            std::lock_guard<std::mutex> g(mu);
            all.swap(sessions);
        }
        for (auto& kv : all)
            if (kv.second->reader.joinable()) kv.second->reader.join();
    }
};

extern "C" {

UR_API int32_t ur_agent_server_new(UrAgentServer** out) {
    if (out == nullptr) return UR_TR_ERR_ARG;
    *out = new UrAgentServer();
    return UR_TR_OK;
}

UR_API int32_t ur_agent_listen(UrAgentServer* s, const char* addr, uint64_t ring_bytes, char* bound, uint64_t cap) {
    if (s == nullptr || addr == nullptr) return UR_TR_ERR_ARG;
    UrListener* l = nullptr;
    int32_t rc = ur_listen(addr, ring_bytes, &l);
    if (rc != UR_TR_OK) return rc;
    if (bound != nullptr && cap > 0) {
        rc = ur_listener_addr(l, bound, cap);
        if (rc != UR_TR_OK) {
            ur_listener_close(l);
            return rc;
        }
    }
    std::lock_guard<std::mutex> g(s->mu);
    s->listeners.push_back(l);
    s->acceptors.emplace_back(&UrAgentServer::accept_loop, s, l);
    return UR_TR_OK;
}

UR_API int32_t ur_agent_poll(UrAgentServer* s, UrAgentEvent* events, uint32_t cap, uint32_t min_frames, int32_t wait_ms,
                             int32_t timeout_ms) {
    if (s == nullptr || (events == nullptr && cap != 0)) return UR_TR_ERR_ARG;
    using clock = std::chrono::steady_clock;
    std::unique_lock<std::mutex> g(s->mu);
    auto has_event = [&] { return !s->events.empty(); };
    if (timeout_ms < 0)
        s->cv.wait(g, has_event);
    else if (!s->cv.wait_for(g, std::chrono::milliseconds(timeout_ms), has_event))
        return 0;
    if (min_frames > 1 && wait_ms > 0) {
        auto until = clock::now() + std::chrono::milliseconds(wait_ms);
        s->cv.wait_until(g, until, [&] { return s->pending_frames() >= min_frames || s->all_waiting(); });
    }
    uint32_t n = 0;
    uint32_t frames = 0;
    while (n < cap && !s->events.empty()) {
        Event e = s->events.front();
        s->events.pop_front();
        auto it = s->sessions.find(e.session);
        if (it == s->sessions.end()) continue;
        const Session& ss = *it->second;
        UrAgentEvent& o = events[n++];
        std::memset(&o, 0, sizeof(o));
        o.session = e.session;
        o.game_id = ss.hello.game_id;
        o.kind = e.kind;
        o.error = e.error;
        o.slot = ss.hello.slot;
        o.mode = ss.hello.mode;
        o.backend = ss.hello.backend;
        if (e.kind == UR_AG_EV_START) o.msg_len = static_cast<uint32_t>(ss.info.size());
        if (e.kind == UR_AG_EV_FRAME) {
            o.frame = ss.frame_no;
            o.msg_len = static_cast<uint32_t>(ss.frame.size());
            o.has_priv = ss.priv_fresh ? 1 : 0;
            o.priv_len = ss.priv_fresh ? static_cast<uint32_t>(ss.priv.size()) : 0;
            ++frames;
        }
        if (e.kind == UR_AG_EV_END) {
            o.msg_len = static_cast<uint32_t>(ss.end.size());
            o.frame = ss.end.size() >= sizeof(UrGameEndMsg) ? reinterpret_cast<const UrGameEndMsg*>(ss.end.data())->frame : 0;
        }
    }
    ++s->stats.polls;
    s->stats.batched_frames += frames;
    s->stats.max_batch = std::max(s->stats.max_batch, frames);
    return static_cast<int32_t>(n);
}

UR_API int64_t ur_agent_msg(UrAgentServer* s, uint64_t session, uint32_t which, void* buf, uint64_t cap) {
    if (s == nullptr) return UR_TR_ERR_ARG;
    std::lock_guard<std::mutex> g(s->mu);
    auto it = s->sessions.find(session);
    if (it == s->sessions.end()) return UR_AG_ERR_SESSION;
    const Session& ss = *it->second;
    const std::vector<uint8_t>* m = nullptr;
    switch (which) {
    case UR_AG_MSG_INFO: m = &ss.info; break;
    case UR_AG_MSG_FRAME: m = &ss.frame; break;
    case UR_AG_MSG_PRIV: m = ss.priv_fresh ? &ss.priv : nullptr; break;
    case UR_AG_MSG_END: m = &ss.end; break;
    case UR_AG_MSG_HELLO: m = &ss.hello_msg; break;
    default: return UR_TR_ERR_ARG;
    }
    if (m == nullptr || m->empty()) return UR_AG_ERR_EMPTY;
    if (buf != nullptr && cap >= m->size()) std::memcpy(buf, m->data(), m->size());
    return static_cast<int64_t>(m->size());
}

UR_API int32_t ur_agent_reply(UrAgentServer* s, uint64_t session, const void* act, uint64_t len, int32_t timeout_ms) {
    if (s == nullptr || act == nullptr) return UR_TR_ERR_ARG;
    int32_t rc = ur_msg_check(act, len);
    if (rc != UR_MSG_OK) return rc;
    if (reinterpret_cast<const UrMsgHeader*>(act)->kind != UR_MSG_ACT) return UR_MSG_ERR_KIND;
    std::shared_ptr<Session> ss;
    {
        std::lock_guard<std::mutex> g(s->mu);
        auto it = s->sessions.find(session);
        if (it == s->sessions.end()) return UR_AG_ERR_SESSION;
        ss = it->second;
        if (ss->state != State::Waiting) return UR_AG_ERR_STATE;
        ss->state = State::Running;
        ss->priv_fresh = false;
        ++s->stats.replies;
    }
    std::lock_guard<std::mutex> g(ss->send_mu);
    if (ss->conn == nullptr) return UR_AG_ERR_CLOSED;
    return ur_send(ss->conn, act, static_cast<uint32_t>(len), timeout_ms);
}

UR_API int32_t ur_agent_kick(UrAgentServer* s, uint64_t session) {
    if (s == nullptr) return UR_TR_ERR_ARG;
    std::lock_guard<std::mutex> g(s->mu);
    auto it = s->sessions.find(session);
    if (it == s->sessions.end()) return UR_AG_ERR_SESSION;
    it->second->kicked = true;
    return UR_TR_OK;
}

UR_API int32_t ur_agent_release(UrAgentServer* s, uint64_t session) {
    if (s == nullptr) return UR_TR_ERR_ARG;
    std::shared_ptr<Session> ss;
    {
        std::lock_guard<std::mutex> g(s->mu);
        auto it = s->sessions.find(session);
        if (it == s->sessions.end()) return UR_AG_ERR_SESSION;
        ss = it->second;
        if (ss->state != State::Ended && ss->state != State::Gone) return UR_AG_ERR_STATE;
        s->sessions.erase(it);
        s->events.erase(std::remove_if(s->events.begin(), s->events.end(), [&](const Event& e) { return e.session == session; }),
                        s->events.end());
    }
    if (ss->reader.joinable()) ss->reader.join();
    return UR_TR_OK;
}

UR_API void ur_agent_stats(const UrAgentServer* s, UrAgentStats* out) {
    if (s == nullptr || out == nullptr) return;
    std::lock_guard<std::mutex> g(const_cast<UrAgentServer*>(s)->mu);
    *out = s->stats;
}

UR_API void ur_agent_server_free(UrAgentServer* s) { delete s; }

}
