#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <zstd.h>

#include "transport_impl.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
constexpr sock_t kBad = INVALID_SOCKET;
#define UR_POLL WSAPoll
#define UR_CLOSE closesocket
#else
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
constexpr sock_t kBad = -1;
#define UR_POLL poll
#define UR_CLOSE close
#endif

namespace ur {
namespace {

constexpr int32_t kSliceMs = 50;
constexpr int kZstdLevel = 1;

bool net_init() {
#if defined(_WIN32)
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [] {
        WSADATA d;
        ok = WSAStartup(MAKEWORD(2, 2), &d) == 0;
    });
    return ok;
#else
    return true;
#endif
}

bool split(const std::string& addr, std::string& host, std::string& port) {
    size_t c = addr.rfind(':');
    if (c == std::string::npos || c + 1 >= addr.size()) return false;
    host = addr.substr(0, c);
    port = addr.substr(c + 1);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
    return true;
}

void set_nonblock(sock_t s, bool on) {
#if defined(_WIN32)
    u_long m = on ? 1 : 0;
    ioctlsocket(s, FIONBIO, &m);
#else
    int f = fcntl(s, F_GETFL, 0);
    fcntl(s, F_SETFL, on ? (f | O_NONBLOCK) : (f & ~O_NONBLOCK));
#endif
}

bool connect_pending() {
#if defined(_WIN32)
    return WSAGetLastError() == WSAEWOULDBLOCK;
#else
    return errno == EINPROGRESS;
#endif
}

void set_nodelay(sock_t s) {
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
}

int32_t wait_io(sock_t s, short ev, const Deadline& dl) {
    for (;;) {
        int32_t ms = dl.slice(kSliceMs);
        pollfd p{};
        p.fd = s;
        p.events = ev;
        int r = UR_POLL(&p, 1, ms);
        if (r > 0) return (p.revents & (ev | POLLHUP | POLLERR)) ? UR_TR_OK : UR_TR_ERR_IO;
        if (r < 0) return UR_TR_ERR_IO;
        if (dl.passed() || ms == 0) return UR_TR_ERR_TIMEOUT;
    }
}

class TcpConn final : public UrConn {
public:
    explicit TcpConn(sock_t s) : s_(s), cctx_(ZSTD_createCCtx()), dctx_(ZSTD_createDCtx()) {
        set_nodelay(s_);
        if (cctx_) ZSTD_CCtx_setParameter(cctx_, ZSTD_c_compressionLevel, kZstdLevel);
    }
    ~TcpConn() override {
        UR_CLOSE(s_);
        ZSTD_freeCCtx(cctx_);
        ZSTD_freeDCtx(dctx_);
    }

    bool is_shm() const override { return false; }

    int32_t send(const void* data, uint32_t len, int32_t timeout_ms) override {
        if (cctx_ == nullptr) return UR_TR_ERR_IO;
        size_t bound = ZSTD_compressBound(len);
        out_.resize(4 + bound);
        uint8_t* p = out_.data();
        size_t z = ZSTD_compress2(cctx_, p + 4, bound, data, len);
        if (ZSTD_isError(z) || z > UR_TR_MAX_MESSAGE) return UR_TR_ERR_IO;
        uint32_t n = static_cast<uint32_t>(z);
        p[0] = static_cast<uint8_t>(n);
        p[1] = static_cast<uint8_t>(n >> 8);
        p[2] = static_cast<uint8_t>(n >> 16);
        p[3] = static_cast<uint8_t>(n >> 24);
        size_t total = 4 + z;
        Deadline dl(timeout_ms);
        size_t done = 0;
        while (done < total) {
            int32_t rc = wait_io(s_, POLLOUT, dl);
            if (rc != UR_TR_OK) return rc == UR_TR_ERR_TIMEOUT && done ? UR_TR_ERR_IO : rc;
            int chunk = static_cast<int>(std::min<size_t>(total - done, 1u << 30));
            auto r = ::send(s_, reinterpret_cast<const char*>(p + done), chunk, 0);
            if (r <= 0) return UR_TR_ERR_PEER_GONE;
            done += static_cast<size_t>(r);
        }
        return UR_TR_OK;
    }

    int32_t recv(void* buf, uint32_t cap, uint32_t* len, int32_t timeout_ms) override {
        Deadline dl(timeout_ms);
        if (!pending_) {
            int32_t rc = wait_io(s_, POLLIN, dl);
            if (rc != UR_TR_OK) return rc;
            uint8_t h[4];
            rc = read_all(h, 4, true, dl);
            if (rc != UR_TR_OK) return rc;
            uint32_t n = static_cast<uint32_t>(h[0]) | static_cast<uint32_t>(h[1]) << 8 | static_cast<uint32_t>(h[2]) << 16 |
                         static_cast<uint32_t>(h[3]) << 24;
            if (n > UR_TR_MAX_MESSAGE) return UR_TR_ERR_IO;
            in_.resize(n);
            rc = read_all(in_.data(), n, false, dl);
            if (rc != UR_TR_OK) return rc;
            unsigned long long size = ZSTD_getFrameContentSize(in_.data(), in_.size());
            if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN || size > UR_TR_MAX_MESSAGE) return UR_TR_ERR_IO;
            pending_len_ = static_cast<uint32_t>(size);
            pending_ = true;
        }
        *len = pending_len_;
        if (pending_len_ > cap) return UR_TR_ERR_TOO_BIG;
        pending_ = false;
        if (dctx_ == nullptr) return UR_TR_ERR_IO;
        size_t r = ZSTD_decompressDCtx(dctx_, buf, cap, in_.data(), in_.size());
        if (ZSTD_isError(r) || r != pending_len_) return UR_TR_ERR_IO;
        return UR_TR_OK;
    }

private:
    int32_t read_all(uint8_t* p, uint32_t n, bool header, const Deadline& dl) {
        uint32_t got = 0;
        while (got < n) {
            int32_t rc = wait_io(s_, POLLIN, dl);
            if (rc == UR_TR_ERR_TIMEOUT) return UR_TR_ERR_IO;
            if (rc != UR_TR_OK) return rc;
            int chunk = static_cast<int>(std::min<uint32_t>(n - got, 1u << 30));
            auto r = ::recv(s_, reinterpret_cast<char*>(p + got), chunk, 0);
            if (r == 0) return header && got == 0 ? UR_TR_ERR_PEER_GONE : UR_TR_ERR_IO;
            if (r < 0) return UR_TR_ERR_PEER_GONE;
            got += static_cast<uint32_t>(r);
        }
        return UR_TR_OK;
    }

    sock_t s_;
    ZSTD_CCtx* cctx_;
    ZSTD_DCtx* dctx_;
    std::vector<uint8_t> out_;
    std::vector<uint8_t> in_;
    bool pending_ = false;
    uint32_t pending_len_ = 0;
};

class TcpListener final : public UrListener {
public:
    explicit TcpListener(sock_t s) : s_(s) {}
    ~TcpListener() override { UR_CLOSE(s_); }

    std::string addr() const override {
        sockaddr_storage ss{};
        socklen_t n = sizeof ss;
        if (getsockname(s_, reinterpret_cast<sockaddr*>(&ss), &n) != 0) return "";
        char host[NI_MAXHOST], port[NI_MAXSERV];
        if (getnameinfo(reinterpret_cast<sockaddr*>(&ss), n, host, sizeof host, port, sizeof port, NI_NUMERICHOST | NI_NUMERICSERV) != 0)
            return "";
        std::string h = host;
        if (h.find(':') != std::string::npos) h = "[" + h + "]";
        return h + ":" + port;
    }

    int32_t accept(int32_t timeout_ms, UrConn** out) override {
        Deadline dl(timeout_ms);
        int32_t rc = wait_io(s_, POLLIN, dl);
        if (rc != UR_TR_OK) return rc;
        sock_t c = ::accept(s_, nullptr, nullptr);
        if (c == kBad) return UR_TR_ERR_IO;
        *out = new TcpConn(c);
        return UR_TR_OK;
    }

private:
    sock_t s_;
};

}

int32_t tcp_listen(const std::string& addr, UrListener** out) {
    if (!net_init()) return UR_TR_ERR_IO;
    std::string host, port;
    if (!split(addr, host, port)) return UR_TR_ERR_ADDR;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.empty() ? nullptr : host.c_str(), port.c_str(), &hints, &res) != 0) return UR_TR_ERR_ADDR;
    int32_t rc = UR_TR_ERR_IO;
    for (addrinfo* a = res; a; a = a->ai_next) {
        sock_t s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == kBad) continue;
#if !defined(_WIN32)
        int one = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#endif
        if (bind(s, a->ai_addr, static_cast<int>(a->ai_addrlen)) == 0 && listen(s, 64) == 0) {
            *out = new TcpListener(s);
            rc = UR_TR_OK;
            break;
        }
        rc = UR_TR_ERR_IN_USE;
        UR_CLOSE(s);
    }
    freeaddrinfo(res);
    return rc;
}

int32_t tcp_connect(const std::string& addr, int32_t timeout_ms, UrConn** out) {
    if (!net_init()) return UR_TR_ERR_IO;
    std::string host, port;
    if (!split(addr, host, port)) return UR_TR_ERR_ADDR;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0) return UR_TR_ERR_ADDR;
    Deadline dl(timeout_ms);
    int32_t rc = UR_TR_ERR_TIMEOUT;
    for (;;) {
        for (addrinfo* a = res; a; a = a->ai_next) {
            sock_t s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (s == kBad) continue;
            set_nonblock(s, true);
            bool ok = connect(s, a->ai_addr, static_cast<int>(a->ai_addrlen)) == 0;
            if (!ok && connect_pending() && wait_io(s, POLLOUT, dl) == UR_TR_OK) {
                int err = 0;
                socklen_t len = sizeof err;
                ok = getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len) == 0 && err == 0;
            }
            if (ok) {
                set_nonblock(s, false);
                *out = new TcpConn(s);
                freeaddrinfo(res);
                return UR_TR_OK;
            }
            UR_CLOSE(s);
        }
        int32_t ms = dl.slice(kSliceMs);
        if (ms == 0) break;
        sleep_ms(ms);
    }
    freeaddrinfo(res);
    return rc;
}

}
