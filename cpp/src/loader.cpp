#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "uranium/loader.h"
#include "uranium/shard.hpp"
#include "stream_cache.hpp"

namespace {

thread_local std::string g_err;

int32_t fail(int32_t code, const std::string& e) {
    g_err = e;
    return code;
}

constexpr size_t kMaxOpen = 64;

struct BundleRef {
    uint32_t first = 0;
    uint32_t n = 0;
    uint64_t off = 0;
    uint64_t len = 0;
    uint64_t mid_off = 0;
    uint64_t mid_len = 0;
};

struct Item {
    uint64_t id = 0;
    uint32_t file = 0;
    uint32_t mid_file = UR_LOADER_NO_FILE;
    uint32_t n_steps = 0;
    std::vector<BundleRef> bundles;
};

struct Lane {
    std::vector<Item> items;
    uint64_t cursor = 0;
    uint32_t step = 0;
    uint64_t cached_cursor = UINT64_MAX;
    uint32_t cached_bundle = 0;
    std::vector<uint8_t> canon[2];
    std::vector<size_t> at[2];
};

enum class BufState { Free, Ready, Held };

struct Buffer {
    uint8_t* p = nullptr;
    BufState state = BufState::Free;
    int32_t status = 0;
    std::vector<uint64_t> pos;
};

struct Fail {
    int32_t code;
    std::string what;
};

uint64_t align_up(uint64_t v) { return (v + UR_LOADER_ALIGN - 1) / UR_LOADER_ALIGN * UR_LOADER_ALIGN; }

uint64_t arena_offset(uint32_t lanes, uint32_t steps) {
    return align_up(sizeof(UrLoaderHead) + sizeof(UrLoaderRow) * uint64_t(lanes) * steps);
}

class Loader {
public:
    Loader(uint32_t lanes, uint32_t steps, uint32_t step_frames, std::vector<uint8_t*> bufs, uint64_t bytes)
        : lanes_(lanes), steps_(steps), step_frames_(step_frames), need_mid_(step_frames % ur::shard::kGridFrames != 0), bytes_(bytes), streams_(std::min<size_t>(2 * size_t(lanes) + 2, kMaxOpen), open_) {
        lane_.resize(lanes);
        for (uint8_t* p : bufs) {
            Buffer b;
            b.p = p;
            buf_.push_back(std::move(b));
        }
        pos_ = snapshot();
    }

    ~Loader() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    int32_t add_file(const char* path) {
        if (started_) return fail(UR_LOADER_ERR_STATE, "loader already started");
        files_.emplace_back(std::filesystem::path(reinterpret_cast<const char8_t*>(path)));
        return static_cast<int32_t>(files_.size() - 1);
    }

    int32_t add_item(uint32_t lane, uint64_t id, uint32_t file, uint32_t mid_file, uint32_t n_grid, uint32_t n_steps, uint32_t nb,
                     const uint64_t* refs) {
        if (started_) return fail(UR_LOADER_ERR_STATE, "loader already started");
        if (lane >= lanes_ || file >= files_.size() || (nb && !refs)) return fail(UR_LOADER_ERR_ARG, "bad item arguments");
        if (need_mid_ ? mid_file >= files_.size() : (mid_file != UR_LOADER_NO_FILE && mid_file >= files_.size()))
            return fail(UR_LOADER_ERR_ARG, "step length not a multiple of the grid needs the mid file");
        uint64_t lo = n_grid ? (uint64_t(ur::shard::kGridFrames) * (n_grid - 1)) / step_frames_ + 1 : 0;
        uint64_t hi = n_grid ? (uint64_t(ur::shard::kGridFrames) * (n_grid - 1) + (need_mid_ ? ur::shard::kGridFrames - 2 : 0)) / step_frames_ + 1 : 0;
        if (n_steps < lo || n_steps > hi) return fail(UR_LOADER_ERR_ARG, "item steps do not fit its grid steps");
        Item it;
        it.id = id;
        it.file = file;
        it.mid_file = mid_file;
        it.n_steps = n_steps;
        uint32_t next = 0;
        for (uint32_t i = 0; i < nb; ++i) {
            const uint64_t* q = refs + 6 * i;
            BundleRef b{static_cast<uint32_t>(q[0]), static_cast<uint32_t>(q[1]), q[2], q[3], q[4], q[5]};
            if (b.first != next || b.n == 0) return fail(UR_LOADER_ERR_ARG, "bundles must cover steps in order");
            next = b.first + b.n;
            it.bundles.push_back(b);
        }
        if (next != n_grid) return fail(UR_LOADER_ERR_ARG, "bundle steps differ from item steps");
        lane_[lane].items.push_back(std::move(it));
        return 0;
    }

    int32_t seek(const uint64_t* pos, uint32_t n) {
        if (started_) return fail(UR_LOADER_ERR_STATE, "loader already started");
        if (!pos || n != 1 + 2 * lanes_) return fail(UR_LOADER_ERR_ARG, "position size");
        for (uint32_t l = 0; l < lanes_; ++l) {
            uint64_t c = pos[1 + 2 * l], s = pos[2 + 2 * l];
            const auto& items = lane_[l].items;
            bool at_end = c == items.size() && s == 0;
            if (!at_end && (c >= items.size() || s > items[c].n_steps)) return fail(UR_LOADER_ERR_ARG, "position outside lane items");
        }
        batch_ = pos[0];
        for (uint32_t l = 0; l < lanes_; ++l) {
            lane_[l].cursor = pos[1 + 2 * l];
            lane_[l].step = static_cast<uint32_t>(pos[2 + 2 * l]);
            normalize(lane_[l].items, lane_[l].cursor, lane_[l].step);
        }
        pos_ = snapshot();
        return 0;
    }

    int32_t start() {
        if (started_) return fail(UR_LOADER_ERR_STATE, "loader already started");
        started_ = true;
        thread_ = std::thread([this] { run(); });
        return 0;
    }

    int32_t next(uint32_t* out) {
        if (!started_) return fail(UR_LOADER_ERR_STATE, "loader not started");
        std::unique_lock<std::mutex> g(mu_);
        Buffer& b = buf_[take_];
        if (b.state == BufState::Held) return fail(UR_LOADER_ERR_STATE, "every buffer is held: release a batch before the next");
        cv_.wait(g, [&] { return b.state == BufState::Ready; });
        if (b.status != 0) {
            if (b.status < 0) return fail(b.status, err_);
            return UR_LOADER_END;
        }
        b.state = BufState::Held;
        pos_ = b.pos;
        if (out) *out = take_;
        take_ = (take_ + 1) % static_cast<uint32_t>(buf_.size());
        return 0;
    }

    int32_t release(uint32_t i) {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (i >= buf_.size() || buf_[i].state != BufState::Held) return fail(UR_LOADER_ERR_STATE, "buffer not held");
            buf_[i].state = BufState::Free;
        }
        cv_.notify_all();
        return 0;
    }

    int32_t position(uint64_t* out, uint32_t n) {
        std::lock_guard<std::mutex> g(mu_);
        if (!out || n != pos_.size()) return fail(UR_LOADER_ERR_ARG, "position size");
        std::copy(pos_.begin(), pos_.end(), out);
        return 0;
    }

    void open_files(uint64_t* now, uint64_t* peak) const {
        *now = open_.now.load();
        *peak = open_.peak.load();
    }

private:
    static void normalize(const std::vector<Item>& items, uint64_t& cursor, uint32_t& step) {
        while (cursor < items.size() && step >= items[cursor].n_steps) {
            ++cursor;
            step = 0;
        }
    }

    std::vector<uint64_t> snapshot() const {
        std::vector<uint64_t> p(1 + 2 * lanes_);
        p[0] = batch_;
        for (uint32_t l = 0; l < lanes_; ++l) {
            uint64_t cursor = lane_[l].cursor;
            uint32_t step = lane_[l].step;
            normalize(lane_[l].items, cursor, step);
            p[1 + 2 * l] = cursor;
            p[2 + 2 * l] = step;
        }
        return p;
    }

    void run() {
        uint32_t fill = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> g(mu_);
                cv_.wait(g, [&] { return stop_ || buf_[fill].state == BufState::Free; });
                if (stop_) return;
            }
            int32_t status = 0;
            std::string what;
            try {
                status = fill_batch(buf_[fill].p);
            } catch (const Fail& f) {
                status = f.code;
                what = f.what;
            } catch (const std::exception& e) {
                status = UR_LOADER_ERR_INTERNAL;
                what = e.what();
            } catch (...) {
                status = UR_LOADER_ERR_INTERNAL;
                what = "unknown exception";
            }
            {
                std::lock_guard<std::mutex> g(mu_);
                Buffer& b = buf_[fill];
                b.status = status;
                b.pos = snapshot();
                b.state = BufState::Ready;
                if (status < 0) err_ = what;
            }
            cv_.notify_all();
            if (status != 0) return;
            fill = (fill + 1) % static_cast<uint32_t>(buf_.size());
        }
    }

    std::vector<uint8_t> read(uint32_t file, uint64_t off, uint64_t len) {
        std::ifstream* s = streams_.get(file, files_[file]);
        if (!s) throw Fail{UR_LOADER_ERR_IO, "cannot open " + files_[file].string()};
        std::vector<uint8_t> v(len);
        s->clear();
        s->seekg(static_cast<std::streamoff>(off));
        s->read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(len));
        if (!*s || static_cast<uint64_t>(s->gcount()) != len) throw Fail{UR_LOADER_ERR_IO, "short read " + files_[file].string()};
        return v;
    }

    void load_bundle(Lane& ln, const Item& it, uint32_t b) {
        const BundleRef& r = it.bundles[b];
        std::vector<uint8_t> grid = read(it.file, r.off, r.len);
        std::vector<uint8_t> mid;
        if (need_mid_) mid = read(it.mid_file, r.mid_off, r.mid_len);
        std::vector<ur::shard::Obs> v[2];
        std::string err;
        if (!ur::shard::decode_bundle(grid.data(), grid.size(), need_mid_ ? mid.data() : nullptr, mid.size(), v, &err))
            throw Fail{UR_LOADER_ERR_FORMAT, "item " + std::to_string(it.id) + ": " + err};
        for (int k = 0; k < 2; ++k) {
            if (need_mid_ ? (v[k].size() + 2 < 3 * size_t(r.n) || v[k].size() > 3 * size_t(r.n)) : v[k].size() != r.n)
                throw Fail{UR_LOADER_ERR_FORMAT, "item " + std::to_string(it.id) + ": bundle step count differs from index"};
            ln.canon[k].clear();
            ln.at[k].clear();
            for (const ur::shard::Obs& o : v[k]) {
                ln.at[k].push_back(ln.canon[k].size());
                ur::shard::canonical(o, ln.canon[k]);
            }
            ln.at[k].push_back(ln.canon[k].size());
        }
        ln.cached_cursor = ln.cursor;
        ln.cached_bundle = b;
    }

    int32_t fill_batch(uint8_t* p) {
        uint64_t aoff = arena_offset(lanes_, steps_);
        uint64_t cap = bytes_ - aoff;
        auto* head = reinterpret_cast<UrLoaderHead*>(p);
        auto* rows = reinterpret_cast<UrLoaderRow*>(p + sizeof(UrLoaderHead));
        uint8_t* arena = p + aoff;
        std::memset(p, 0, aoff);
        uint64_t used = 0;
        uint32_t valid = 0;
        for (uint32_t l = 0; l < lanes_; ++l) {
            Lane& ln = lane_[l];
            for (uint32_t t = 0; t < steps_; ++t) {
                normalize(ln.items, ln.cursor, ln.step);
                if (ln.cursor >= ln.items.size()) break;
                const Item& it = ln.items[ln.cursor];
                uint64_t f = 1 + uint64_t(step_frames_) * ln.step;
                uint64_t g = (f - 1) / ur::shard::kGridFrames;
                uint32_t b = ln.cached_cursor == ln.cursor ? ln.cached_bundle : 0;
                if (ln.cached_cursor != ln.cursor || g < it.bundles[b].first || g >= uint64_t(it.bundles[b].first) + it.bundles[b].n) {
                    b = 0;
                    while (b < it.bundles.size() && g >= uint64_t(it.bundles[b].first) + it.bundles[b].n) ++b;
                    if (b == it.bundles.size()) throw Fail{UR_LOADER_ERR_FORMAT, "item " + std::to_string(it.id) + ": step past its bundles"};
                    load_bundle(ln, it, b);
                }
                uint64_t base = 1 + uint64_t(ur::shard::kGridFrames) * it.bundles[b].first;
                uint64_t k = need_mid_ ? (f - base) / 2 : g - it.bundles[b].first;
                if (k + 1 >= ln.at[0].size() || k + 1 >= ln.at[1].size())
                    throw Fail{UR_LOADER_ERR_FORMAT, "item " + std::to_string(it.id) + ": frame " + std::to_string(f) + " not stored"};
                for (int v = 0; v < 2; ++v) {
                    uint32_t fv;
                    std::memcpy(&fv, ln.canon[v].data() + ln.at[v][k], 4);
                    if (fv != f) throw Fail{UR_LOADER_ERR_FORMAT, "item " + std::to_string(it.id) + ": frame " + std::to_string(f) + " not stored"};
                }
                UrLoaderRow& r = rows[uint64_t(l) * steps_ + t];
                r.item = it.id;
                r.step = ln.step;
                r.flags = UR_LOADER_ROW_VALID | (ln.step == 0 ? UR_LOADER_ROW_START : 0u);
                for (int v = 0; v < 2; ++v) {
                    size_t a = ln.at[v][k], n = ln.at[v][k + 1] - a;
                    if (used + n > cap)
                        throw Fail{UR_LOADER_ERR_CAP, "batch arena too small: capacity " + std::to_string(cap) + " bytes, row needs more"};
                    std::memcpy(arena + used, ln.canon[v].data() + a, n);
                    r.offset[v] = used;
                    r.size[v] = static_cast<uint32_t>(n);
                    used += n;
                }
                std::memcpy(&r.frame, ln.canon[0].data() + ln.at[0][k], 4);
                ++valid;
                ++ln.step;
            }
        }
        if (valid == 0) return UR_LOADER_END;
        head->batch = batch_++;
        head->arena_used = used;
        head->lanes = lanes_;
        head->steps = steps_;
        head->valid_rows = valid;
        return 0;
    }

    uint32_t lanes_;
    uint32_t steps_;
    uint32_t step_frames_;
    bool need_mid_;
    uint64_t bytes_;
    uint64_t batch_ = 0;
    std::vector<Lane> lane_;
    std::vector<Buffer> buf_;
    std::vector<std::filesystem::path> files_;
    ur::OpenCount open_;
    ur::StreamCache streams_;
    std::vector<uint64_t> pos_;
    std::string err_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
    uint32_t take_ = 0;
    bool started_ = false;
    bool stop_ = false;
};

template <class F>
int32_t guard(F f) {
    try {
        return f();
    } catch (const std::exception& e) {
        return fail(UR_LOADER_ERR_INTERNAL, e.what());
    } catch (...) {
        return fail(UR_LOADER_ERR_INTERNAL, "unknown exception");
    }
}

Loader* as(void* h) { return static_cast<Loader*>(h); }

}

extern "C" {

UR_API int32_t ur_loader_last_error(char* out, uint64_t cap) {
    if (!out || cap == 0) return static_cast<int32_t>(g_err.size());
    size_t n = std::min<size_t>(g_err.size(), static_cast<size_t>(cap - 1));
    std::memcpy(out, g_err.data(), n);
    out[n] = 0;
    return static_cast<int32_t>(n);
}

UR_API uint64_t ur_loader_arena_offset(uint32_t lanes, uint32_t steps) { return arena_offset(lanes, steps); }

UR_API void* ur_loader_new(uint32_t lanes, uint32_t steps, uint32_t step_frames, uint32_t n_buffers, void* const* buffers,
                           uint64_t buffer_bytes) {
    try {
        if (lanes == 0 || steps == 0 || step_frames == 0 || step_frames % 2 != 0 || n_buffers < 2 || !buffers ||
            buffer_bytes <= arena_offset(lanes, steps)) {
            fail(UR_LOADER_ERR_ARG, "bad loader arguments");
            return nullptr;
        }
        std::vector<uint8_t*> bufs;
        for (uint32_t i = 0; i < n_buffers; ++i) {
            if (!buffers[i] || reinterpret_cast<uintptr_t>(buffers[i]) % UR_LOADER_ALIGN) {
                fail(UR_LOADER_ERR_ARG, "buffer missing or not 64-byte aligned");
                return nullptr;
            }
            bufs.push_back(static_cast<uint8_t*>(buffers[i]));
        }
        return new Loader(lanes, steps, step_frames, std::move(bufs), buffer_bytes);
    } catch (...) {
        fail(UR_LOADER_ERR_INTERNAL, "allocation failed");
        return nullptr;
    }
}

UR_API int32_t ur_loader_add_file(void* h, const char* path) {
    return guard([&] { return h && path ? as(h)->add_file(path) : fail(UR_LOADER_ERR_ARG, "bad arguments"); });
}

UR_API int32_t ur_loader_add_item(void* h, uint32_t lane, uint64_t item, uint32_t grid_file, uint32_t mid_file, uint32_t n_grid_steps,
                                  uint32_t n_steps, uint32_t n_bundles, const uint64_t* bundles) {
    return guard([&] {
        return h ? as(h)->add_item(lane, item, grid_file, mid_file, n_grid_steps, n_steps, n_bundles, bundles) : fail(UR_LOADER_ERR_ARG, "no loader");
    });
}

UR_API int32_t ur_loader_seek(void* h, const uint64_t* pos, uint32_t n) {
    return guard([&] { return h ? as(h)->seek(pos, n) : fail(UR_LOADER_ERR_ARG, "no loader"); });
}

UR_API int32_t ur_loader_start(void* h) {
    return guard([&] { return h ? as(h)->start() : fail(UR_LOADER_ERR_ARG, "no loader"); });
}

UR_API int32_t ur_loader_next(void* h, uint32_t* buffer) {
    return guard([&] { return h ? as(h)->next(buffer) : fail(UR_LOADER_ERR_ARG, "no loader"); });
}

UR_API int32_t ur_loader_release(void* h, uint32_t buffer) {
    return guard([&] { return h ? as(h)->release(buffer) : fail(UR_LOADER_ERR_ARG, "no loader"); });
}

UR_API int32_t ur_loader_position(void* h, uint64_t* out, uint32_t n) {
    return guard([&] { return h ? as(h)->position(out, n) : fail(UR_LOADER_ERR_ARG, "no loader"); });
}

UR_API int32_t ur_loader_open_files(void* h, uint64_t* now, uint64_t* peak) {
    return guard([&] {
        if (!h || !now || !peak) return fail(UR_LOADER_ERR_ARG, "bad arguments");
        as(h)->open_files(now, peak);
        return 0;
    });
}

UR_API void ur_loader_free(void* h) { delete as(h); }

}
