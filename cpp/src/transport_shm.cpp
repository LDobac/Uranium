#include <atomic>
#include <cstring>
#include <new>
#include <string>

#include "transport_impl.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <climits>
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

namespace ur {
namespace {

constexpr uint32_t kChanMagic = 0x4E414843u;
constexpr uint32_t kListenMagic = 0x4E54534Cu;
constexpr uint32_t kLayout = 2;
constexpr int kSlots = 64;
constexpr uint32_t kSlotReady = 0x40000000u;
constexpr uint32_t kLegacySlotReady = 1u;
constexpr uint32_t kTicketMask = 0x3FFFFFFFu;
constexpr uint32_t kSlotClaimed = 0x80000000u;
constexpr int32_t kSliceMs = 50;
constexpr uint64_t kDefaultRing = 4u << 20;
constexpr uint64_t kMinRing = 64u << 10;
constexpr uint64_t kMaxRing = 1u << 30;

static_assert(std::atomic<uint32_t>::is_always_lock_free && std::atomic<uint64_t>::is_always_lock_free);

struct alignas(64) Side {
    std::atomic<uint64_t> pos;
    std::atomic<uint32_t> seq;
    std::atomic<uint32_t> waiters;
};

struct Ring {
    Side head;
    Side tail;
};

struct ChanHeader {
    uint32_t magic;
    uint32_t layout;
    uint64_t ring_bytes;
    std::atomic<uint32_t> pid[2];
    std::atomic<uint32_t> expected[2];
    std::atomic<uint32_t> closed[2];
    Ring ring[2];
};

struct ListenSlot {
    std::atomic<uint32_t> state;
    uint32_t pid;
    char name[120];
};

struct ListenHeader {
    uint32_t magic;
    uint32_t layout;
    uint64_t ring_bytes;
    std::atomic<uint32_t> owner;
    std::atomic<uint32_t> closed;
    Side posted;
    Side freed;
    ListenSlot slots[kSlots];
};

constexpr uint64_t kChanData = (sizeof(ChanHeader) + 4095) & ~uint64_t(4095);
constexpr int kChanEvents = 4;
constexpr int kListenEvents = 2;

std::string os_name(const std::string& name) {
#if defined(_WIN32)
    return "Local\\uranium." + name;
#else
    return "/uranium." + name;
#endif
}

struct Mapping {
    void* base = nullptr;
    uint64_t size = 0;
#if defined(_WIN32)
    HANDLE handle = nullptr;
    HANDLE events[4] = {nullptr, nullptr, nullptr, nullptr};
#endif
    std::string name;

    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { close(); }

    void close() {
#if defined(_WIN32)
        if (base) UnmapViewOfFile(base);
        if (handle) CloseHandle(handle);
        for (HANDLE& e : events) {
            if (e) CloseHandle(e);
            e = nullptr;
        }
        handle = nullptr;
#else
        if (base) munmap(base, size);
#endif
        base = nullptr;
    }

    int32_t create(const std::string& n, uint64_t bytes, int nevents) {
        name = n;
        size = bytes;
        std::string os = os_name(n);
#if defined(_WIN32)
        handle = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, static_cast<DWORD>(bytes >> 32),
                                    static_cast<DWORD>(bytes & 0xFFFFFFFFu), os.c_str());
        if (handle == nullptr) return UR_TR_ERR_IO;
        if (GetLastError() == ERROR_ALREADY_EXISTS) {
            CloseHandle(handle);
            handle = nullptr;
            return UR_TR_ERR_IN_USE;
        }
        base = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, static_cast<SIZE_T>(bytes));
        if (base == nullptr) return UR_TR_ERR_IO;
        for (int i = 0; i < nevents; ++i) {
            events[i] = CreateEventA(nullptr, FALSE, FALSE, (os + ".e" + std::to_string(i)).c_str());
            if (events[i] == nullptr) return UR_TR_ERR_IO;
        }
#else
        (void)nevents;
        int fd = shm_open(os.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0) return errno == EEXIST ? UR_TR_ERR_IN_USE : UR_TR_ERR_IO;
        if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
            ::close(fd);
            shm_unlink(os.c_str());
            return UR_TR_ERR_IO;
        }
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            shm_unlink(os.c_str());
            return UR_TR_ERR_IO;
        }
        base = p;
#endif
        return UR_TR_OK;
    }

    int32_t open(const std::string& n, int nevents) {
        name = n;
        std::string os = os_name(n);
#if defined(_WIN32)
        handle = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, os.c_str());
        if (handle == nullptr) return UR_TR_ERR_ADDR;
        base = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, 0);
        if (base == nullptr) return UR_TR_ERR_IO;
        MEMORY_BASIC_INFORMATION mi;
        if (VirtualQuery(base, &mi, sizeof mi) == 0) return UR_TR_ERR_IO;
        size = mi.RegionSize;
        for (int i = 0; i < nevents; ++i) {
            events[i] = OpenEventA(EVENT_ALL_ACCESS, FALSE, (os + ".e" + std::to_string(i)).c_str());
            if (events[i] == nullptr) return UR_TR_ERR_IO;
        }
#else
        (void)nevents;
        int fd = shm_open(os.c_str(), O_RDWR, 0600);
        if (fd < 0) return UR_TR_ERR_ADDR;
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return UR_TR_ERR_IO;
        }
        size = static_cast<uint64_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return UR_TR_ERR_IO;
        base = p;
#endif
        return UR_TR_OK;
    }

    void unlink() const {
#if !defined(_WIN32)
        shm_unlink(os_name(name).c_str());
#endif
    }

    void wake(int event, Side& s) {
#if defined(_WIN32)
        (void)s;
        SetEvent(events[event]);
#else
        (void)event;
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&s.seq), FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
#endif
    }

    void wait(int event, Side& s, uint32_t seen, int32_t ms) {
#if defined(_WIN32)
        (void)s;
        (void)seen;
        WaitForSingleObject(events[event], static_cast<DWORD>(ms));
#else
        (void)event;
        struct timespec ts;
        ts.tv_sec = ms / 1000;
        ts.tv_nsec = static_cast<long>(ms % 1000) * 1000000L;
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&s.seq), FUTEX_WAIT, seen, &ts, nullptr, 0);
#endif
    }
};

void signal_side(Mapping& m, int event, Side& s) {
    s.seq.fetch_add(1, std::memory_order_seq_cst);
    if (s.waiters.load(std::memory_order_seq_cst) != 0) m.wake(event, s);
}

bool slot_ready(uint32_t st) { return (st & (kSlotClaimed | kSlotReady)) == kSlotReady; }

void mark_chan_closed(Mapping& cm, ChanHeader* h, int side) {
    h->closed[side].store(1, std::memory_order_seq_cst);
    for (int r = 0; r < 2; ++r) {
        signal_side(cm, r * 2, h->ring[r].head);
        signal_side(cm, r * 2 + 1, h->ring[r].tail);
    }
}

bool take_slot(ListenSlot& s, uint32_t st, std::string& chan, uint32_t& pid) {
    char name[sizeof s.name];
    std::memcpy(name, s.name, sizeof name);
    pid = s.pid;
    if (!s.state.compare_exchange_strong(st, 0, std::memory_order_seq_cst)) return false;
    chan.assign(name, strnlen(name, sizeof name));
    return true;
}

void close_pending(const std::string& chan) {
    Mapping cm;
    if (cm.open(chan, kChanEvents) == UR_TR_OK && cm.size >= kChanData) {
        auto* ch = static_cast<ChanHeader*>(cm.base);
        if (ch->magic == kChanMagic) mark_chan_closed(cm, ch, 1);
    }
    cm.unlink();
}

bool withdraw_slot(ListenHeader* lh, int slot, uint32_t ticket) {
    uint32_t st = kSlotReady | ticket;
    return lh->slots[slot].state.compare_exchange_strong(st, 0, std::memory_order_seq_cst);
}

template <class Ready, class Gone>
int32_t wait_for(Mapping& m, int event, Side& s, const Deadline& dl, Ready ready, Gone gone) {
    for (;;) {
        if (ready()) return UR_TR_OK;
        if (gone()) return ready() ? UR_TR_OK : UR_TR_ERR_PEER_GONE;
        int32_t ms = dl.slice(kSliceMs);
        if (ms == 0) return UR_TR_ERR_TIMEOUT;
        uint32_t seen = s.seq.load(std::memory_order_seq_cst);
        s.waiters.fetch_add(1, std::memory_order_seq_cst);
        if (!ready()) m.wait(event, s, seen, ms);
        s.waiters.fetch_sub(1, std::memory_order_seq_cst);
    }
}

class ShmConn final : public UrConn {
public:
    ShmConn(Mapping* m, int side) : m_(m), side_(side), h_(static_cast<ChanHeader*>(m->base)) {}

    void set_request(std::string listen_name, int slot, uint32_t ticket) {
        listen_name_ = std::move(listen_name);
        slot_ = slot;
        ticket_ = ticket;
    }

    ~ShmConn() override {
        mark_chan_closed(*m_, h_, side_);
        if (slot_ >= 0 && h_->pid[1].load(std::memory_order_seq_cst) == 0) withdraw_request();
        m_->unlink();
        delete m_;
    }

    bool is_shm() const override { return true; }

    int32_t send(const void* data, uint32_t len, int32_t timeout_ms) override {
        Ring& r = h_->ring[side_];
        uint64_t cap = h_->ring_bytes;
        uint64_t need = (4 + static_cast<uint64_t>(len) + 7) & ~uint64_t(7);
        if (need > cap) return UR_TR_ERR_TOO_BIG;
        if (h_->closed[side_].load()) return UR_TR_ERR_ARG;
        uint64_t head = r.head.pos.load(std::memory_order_relaxed);
        Deadline dl(timeout_ms);
        int32_t rc = wait_for(
            *m_, side_ * 2 + 1, r.tail, dl,
            [&] {
                return h_->pid[1 - side_].load(std::memory_order_seq_cst) != 0 &&
                       cap - (head - r.tail.pos.load(std::memory_order_seq_cst)) >= need;
            },
            [&] { return peer_gone(); });
        if (rc != UR_TR_OK) return rc;
        uint8_t* data_base = ring_data(side_);
        put(data_base, cap, head, &len, 4);
        put(data_base, cap, head + 4, data, len);
        r.head.pos.store(head + need, std::memory_order_seq_cst);
        signal_side(*m_, side_ * 2, r.head);
        return UR_TR_OK;
    }

    int32_t recv(void* buf, uint32_t cap_buf, uint32_t* len, int32_t timeout_ms) override {
        int peer = 1 - side_;
        Ring& r = h_->ring[peer];
        uint64_t cap = h_->ring_bytes;
        uint64_t tail = r.tail.pos.load(std::memory_order_relaxed);
        Deadline dl(timeout_ms);
        int32_t rc = wait_for(
            *m_, peer * 2, r.head, dl, [&] { return r.head.pos.load(std::memory_order_seq_cst) != tail; },
            [&] { return peer_gone(); });
        if (rc != UR_TR_OK) return rc;
        uint8_t* data_base = ring_data(peer);
        uint32_t n = 0;
        get(data_base, cap, tail, &n, 4);
        uint64_t avail = r.head.pos.load(std::memory_order_seq_cst) - tail;
        if (static_cast<uint64_t>(n) + 4 > avail || static_cast<uint64_t>(n) + 4 > cap) return UR_TR_ERR_IO;
        *len = n;
        if (n > cap_buf) return UR_TR_ERR_TOO_BIG;
        get(data_base, cap, tail + 4, buf, n);
        r.tail.pos.store(tail + ((4 + static_cast<uint64_t>(n) + 7) & ~uint64_t(7)), std::memory_order_seq_cst);
        signal_side(*m_, peer * 2 + 1, r.tail);
        return UR_TR_OK;
    }

private:
    void withdraw_request() {
        Mapping lm;
        if (lm.open(listen_name_, kListenEvents) != UR_TR_OK || lm.size < sizeof(ListenHeader)) return;
        auto* lh = static_cast<ListenHeader*>(lm.base);
        if (lh->magic != kListenMagic || lh->layout != kLayout) return;
        ListenSlot& s = lh->slots[slot_];
        if (std::strncmp(s.name, m_->name.c_str(), sizeof s.name) != 0) return;
        if (withdraw_slot(lh, slot_, ticket_)) signal_side(lm, 1, lh->freed);
    }

    bool peer_gone() const {
        int peer = 1 - side_;
        if (h_->closed[peer].load(std::memory_order_seq_cst)) return true;
        uint32_t pid = h_->pid[peer].load(std::memory_order_seq_cst);
        if (pid == 0) pid = h_->expected[peer].load(std::memory_order_seq_cst);
        return !pid_alive(pid);
    }

    uint8_t* ring_data(int ring) const {
        return static_cast<uint8_t*>(m_->base) + kChanData + static_cast<uint64_t>(ring) * h_->ring_bytes;
    }

    static void put(uint8_t* base, uint64_t cap, uint64_t pos, const void* src, uint64_t n) {
        uint64_t off = pos % cap;
        uint64_t first = n < cap - off ? n : cap - off;
        std::memcpy(base + off, src, first);
        if (n > first) std::memcpy(base, static_cast<const uint8_t*>(src) + first, n - first);
    }

    static void get(const uint8_t* base, uint64_t cap, uint64_t pos, void* dst, uint64_t n) {
        uint64_t off = pos % cap;
        uint64_t first = n < cap - off ? n : cap - off;
        std::memcpy(dst, base + off, first);
        if (n > first) std::memcpy(static_cast<uint8_t*>(dst) + first, base, n - first);
    }

    Mapping* m_;
    int side_;
    ChanHeader* h_;
    std::string listen_name_;
    int slot_ = -1;
    uint32_t ticket_ = 0;
};

class ShmListener final : public UrListener {
public:
    ShmListener(Mapping* m, std::string name) : m_(m), name_(std::move(name)), h_(static_cast<ListenHeader*>(m->base)) {}

    ~ShmListener() override {
        h_->closed.store(1, std::memory_order_seq_cst);
        for (ListenSlot& s : h_->slots) {
            uint32_t st = s.state.load(std::memory_order_seq_cst);
            std::string chan;
            uint32_t pid = 0;
            if ((slot_ready(st) || st == kLegacySlotReady) && take_slot(s, st, chan, pid)) close_pending(chan);
        }
        signal_side(*m_, 1, h_->freed);
        m_->unlink();
        delete m_;
    }

    std::string addr() const override { return name_; }

    int32_t accept(int32_t timeout_ms, UrConn** out) override {
        Deadline dl(timeout_ms);
        for (;;) {
            std::string chan;
            uint32_t pid = 0;
            bool taken = false;
            int32_t rc = wait_for(
                *m_, 0, h_->posted, dl,
                [&] {
                    if (taken) return true;
                    for (int i = 0; i < kSlots; ++i) {
                        uint32_t st = h_->slots[i].state.load(std::memory_order_seq_cst);
                        if (slot_ready(st)) {
                            if (take_slot(h_->slots[i], st, chan, pid)) return taken = true;
                            continue;
                        }
                        if (st == kLegacySlotReady) {
                            if (take_slot(h_->slots[i], st, chan, pid)) {
                                close_pending(chan);
                                signal_side(*m_, 1, h_->freed);
                            }
                            continue;
                        }
                        if ((st & kSlotClaimed) && !pid_alive(st & ~kSlotClaimed) &&
                            h_->slots[i].state.compare_exchange_strong(st, 0, std::memory_order_seq_cst))
                            signal_side(*m_, 1, h_->freed);
                    }
                    return false;
                },
                [] { return false; });
            if (rc != UR_TR_OK) return rc;
            signal_side(*m_, 1, h_->freed);
            auto* cm = new (std::nothrow) Mapping();
            if (cm == nullptr) return UR_TR_ERR_IO;
            cm->name = chan;
            if (!pid_alive(pid) || cm->open(chan, kChanEvents) != UR_TR_OK || cm->size < kChanData) {
                cm->unlink();
                delete cm;
                continue;
            }
            auto* ch = static_cast<ChanHeader*>(cm->base);
            uint64_t ring = ch->ring_bytes;
            if (ch->magic != kChanMagic || ch->layout != kLayout || ring < kMinRing || ring > kMaxRing || ring % 4096 != 0 ||
                cm->size < kChanData + 2 * ring) {
                cm->unlink();
                delete cm;
                continue;
            }
            ch->pid[1].store(self_pid(), std::memory_order_seq_cst);
            signal_side(*cm, 1, ch->ring[0].tail);
            cm->unlink();
            *out = new ShmConn(cm, 1);
            return UR_TR_OK;
        }
    }

private:
    Mapping* m_;
    std::string name_;
    ListenHeader* h_;
};

uint64_t ring_size(uint64_t want) {
    uint64_t r = want == 0 ? kDefaultRing : want;
    if (r < kMinRing) r = kMinRing;
    if (r > kMaxRing) r = kMaxRing;
    return (r + 4095) & ~uint64_t(4095);
}

}

int32_t shm_listen(const std::string& name, uint64_t ring_bytes, UrListener** out) {
    if (!valid_shm_name(name)) return UR_TR_ERR_ADDR;
    auto* m = new (std::nothrow) Mapping();
    if (m == nullptr) return UR_TR_ERR_IO;
    int32_t rc = m->create(name, sizeof(ListenHeader), kListenEvents);
#if !defined(_WIN32)
    if (rc == UR_TR_ERR_IN_USE) {
        Mapping old;
        if (old.open(name, 0) == UR_TR_OK && old.size >= sizeof(ListenHeader)) {
            auto* oh = static_cast<ListenHeader*>(old.base);
            bool stale = oh->magic != kListenMagic || oh->closed.load() || !pid_alive(oh->owner.load());
            old.close();
            if (stale) {
                old.unlink();
                rc = m->create(name, sizeof(ListenHeader), kListenEvents);
            }
        }
    }
#endif
    if (rc != UR_TR_OK) {
        delete m;
        return rc;
    }
    auto* h = new (m->base) ListenHeader();
    h->ring_bytes = ring_size(ring_bytes);
    h->layout = kLayout;
    h->owner.store(self_pid(), std::memory_order_seq_cst);
    h->magic = kListenMagic;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *out = new ShmListener(m, name);
    return UR_TR_OK;
}

int32_t shm_connect(const std::string& name, int32_t timeout_ms, UrConn** out) {
    if (!valid_shm_name(name)) return UR_TR_ERR_ADDR;
    static std::atomic<uint32_t> counter{0};
    Deadline dl(timeout_ms);
    Mapping lm;
    for (;;) {
        int32_t rc = lm.open(name, kListenEvents);
        if (rc == UR_TR_OK && lm.size >= sizeof(ListenHeader) && static_cast<ListenHeader*>(lm.base)->magic == kListenMagic) {
            auto* lh = static_cast<ListenHeader*>(lm.base);
            if (!lh->closed.load() && pid_alive(lh->owner.load())) {
                if (lh->layout == kLayout) break;
                lm.close();
                return UR_TR_ERR_VERSION;
            }
        }
        lm.close();
        int32_t ms = dl.slice(kSliceMs);
        if (ms == 0) return UR_TR_ERR_TIMEOUT;
        sleep_ms(ms < 10 ? ms : 10);
    }
    auto* lh = static_cast<ListenHeader*>(lm.base);
    uint64_t ring = lh->ring_bytes;
    std::string chan = name + "-" + std::to_string(self_pid()) + "-" + std::to_string(counter.fetch_add(1));
    auto* cm = new (std::nothrow) Mapping();
    if (cm == nullptr) return UR_TR_ERR_IO;
    int32_t rc = cm->create(chan, kChanData + 2 * ring, kChanEvents);
    if (rc != UR_TR_OK) {
        delete cm;
        return rc;
    }
    auto* ch = new (cm->base) ChanHeader();
    ch->ring_bytes = ring;
    ch->layout = kLayout;
    ch->pid[0].store(self_pid());
    ch->expected[1].store(lh->owner.load());
    ch->magic = kChanMagic;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    int slot = -1;
    rc = wait_for(
        lm, 1, lh->freed, dl,
        [&] {
            if (slot >= 0) return true;
            for (int i = 0; i < kSlots; ++i) {
                uint32_t zero = 0;
                if (lh->slots[i].state.compare_exchange_strong(zero, kSlotClaimed | self_pid(), std::memory_order_seq_cst)) {
                    slot = i;
                    return true;
                }
            }
            return false;
        },
        [&] { return lh->closed.load() != 0 || !pid_alive(lh->owner.load()); });
    if (rc != UR_TR_OK) {
        cm->unlink();
        delete cm;
        return rc;
    }
    ListenSlot& s = lh->slots[slot];
    std::memset(s.name, 0, sizeof s.name);
    std::memcpy(s.name, chan.data(), chan.size());
    s.pid = self_pid();
    uint32_t ticket = static_cast<uint32_t>(lh->posted.pos.fetch_add(1, std::memory_order_seq_cst)) & kTicketMask;
    s.state.store(kSlotReady | ticket, std::memory_order_seq_cst);
    signal_side(lm, 0, lh->posted);
    if (lh->closed.load(std::memory_order_seq_cst) != 0 && withdraw_slot(lh, slot, ticket)) {
        cm->unlink();
        delete cm;
        return UR_TR_ERR_PEER_GONE;
    }
    auto* conn = new ShmConn(cm, 0);
    conn->set_request(name, slot, ticket);
    *out = conn;
    return UR_TR_OK;
}

}
