#include "transport_impl.hpp"

#include <chrono>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <signal.h>
#include <unistd.h>
#endif

namespace ur {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint32_t self_pid() {
#if defined(_WIN32)
    return static_cast<uint32_t>(GetCurrentProcessId());
#else
    return static_cast<uint32_t>(getpid());
#endif
}

bool pid_alive(uint32_t pid) {
    if (pid == 0) return false;
#if defined(_WIN32)
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD r = WaitForSingleObject(h, 0);
    CloseHandle(h);
    return r == WAIT_TIMEOUT;
#else
    return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

void sleep_ms(int32_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

Deadline::Deadline(int32_t timeout_ms) : end_(timeout_ms < 0 ? 0 : now_ms() + timeout_ms), infinite_(timeout_ms < 0) {}

bool Deadline::passed() const { return !infinite_ && now_ms() >= end_; }

int32_t Deadline::slice(int32_t max_ms) const {
    if (infinite_) return max_ms;
    int64_t left = end_ - now_ms();
    if (left <= 0) return 0;
    return static_cast<int32_t>(left < max_ms ? left : max_ms);
}

bool valid_shm_name(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (char ch : name) {
        bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_';
        if (!ok) return false;
    }
    return true;
}

}

namespace {

bool is_tcp(const char* addr) { return std::strchr(addr, ':') != nullptr; }

}

extern "C" {

UR_API int32_t ur_listen(const char* addr, uint64_t ring_bytes, UrListener** out) {
    if (addr == nullptr || out == nullptr) return UR_TR_ERR_ARG;
    *out = nullptr;
    if (is_tcp(addr)) return ur::tcp_listen(addr, out);
    return ur::shm_listen(addr, ring_bytes, out);
}

UR_API int32_t ur_listener_addr(const UrListener* l, char* buf, uint64_t cap) {
    if (l == nullptr || buf == nullptr) return UR_TR_ERR_ARG;
    std::string a = l->addr();
    if (a.size() + 1 > cap) return UR_TR_ERR_TOO_BIG;
    std::memcpy(buf, a.c_str(), a.size() + 1);
    return UR_TR_OK;
}

UR_API int32_t ur_accept(UrListener* l, int32_t timeout_ms, UrConn** out) {
    if (l == nullptr || out == nullptr) return UR_TR_ERR_ARG;
    *out = nullptr;
    return l->accept(timeout_ms, out);
}

UR_API void ur_listener_close(UrListener* l) { delete l; }

UR_API int32_t ur_connect(const char* addr, int32_t timeout_ms, UrConn** out) {
    if (addr == nullptr || out == nullptr) return UR_TR_ERR_ARG;
    *out = nullptr;
    if (is_tcp(addr)) return ur::tcp_connect(addr, timeout_ms, out);
    return ur::shm_connect(addr, timeout_ms, out);
}

UR_API int32_t ur_send(UrConn* c, const void* data, uint32_t len, int32_t timeout_ms) {
    if (c == nullptr || (data == nullptr && len != 0)) return UR_TR_ERR_ARG;
    if (len > UR_TR_MAX_MESSAGE) return UR_TR_ERR_TOO_BIG;
    return c->send(data, len, timeout_ms);
}

UR_API int32_t ur_recv(UrConn* c, void* buf, uint32_t cap, uint32_t* len, int32_t timeout_ms) {
    if (c == nullptr || len == nullptr || (buf == nullptr && cap != 0)) return UR_TR_ERR_ARG;
    return c->recv(buf, cap, len, timeout_ms);
}

UR_API int32_t ur_conn_is_shm(const UrConn* c) { return c != nullptr && c->is_shm() ? 1 : 0; }

UR_API void ur_conn_close(UrConn* c) { delete c; }

}
