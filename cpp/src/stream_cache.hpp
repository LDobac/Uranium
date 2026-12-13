#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

namespace ur {

struct OpenCount {
    std::atomic<uint64_t> now{0};
    std::atomic<uint64_t> peak{0};

    void opened() {
        const uint64_t n = now.fetch_add(1) + 1;
        uint64_t p = peak.load();
        while (n > p && !peak.compare_exchange_weak(p, n)) {
        }
    }

    void closed() { now.fetch_sub(1); }
};

class StreamCache {
public:
    StreamCache(size_t cap, OpenCount& count) : cap_(std::max<size_t>(cap, 1)), count_(count) {}
    StreamCache(const StreamCache&) = delete;
    StreamCache& operator=(const StreamCache&) = delete;
    ~StreamCache() { clear(); }

    std::ifstream* get(uint32_t f, const std::filesystem::path& path) {
        for (size_t i = 0; i < open_.size(); ++i) {
            if (open_[i].f != f) continue;
            std::rotate(open_.begin(), open_.begin() + static_cast<std::ptrdiff_t>(i), open_.begin() + static_cast<std::ptrdiff_t>(i) + 1);
            return open_.front().s.get();
        }
        if (open_.size() >= cap_) {
            open_.pop_back();
            count_.closed();
        }
        auto s = std::make_unique<std::ifstream>(path, std::ios::binary);
        if (!s->is_open() || !*s) return nullptr;
        count_.opened();
        open_.insert(open_.begin(), Entry{f, std::move(s)});
        return open_.front().s.get();
    }

    void drop(uint32_t f) {
        for (size_t i = 0; i < open_.size(); ++i) {
            if (open_[i].f != f) continue;
            open_.erase(open_.begin() + static_cast<std::ptrdiff_t>(i));
            count_.closed();
            return;
        }
    }

    void clear() {
        for (size_t i = 0; i < open_.size(); ++i) count_.closed();
        open_.clear();
    }

private:
    struct Entry {
        uint32_t f;
        std::unique_ptr<std::ifstream> s;
    };

    size_t cap_;
    OpenCount& count_;
    std::vector<Entry> open_;
};

}
