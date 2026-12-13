#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

namespace ur {

class StreamCache {
public:
    explicit StreamCache(size_t cap) : cap_(std::max<size_t>(cap, 1)) {}

    std::ifstream* get(uint32_t f, const std::filesystem::path& path) {
        for (size_t i = 0; i < open_.size(); ++i) {
            if (open_[i].f != f) continue;
            std::rotate(open_.begin(), open_.begin() + static_cast<std::ptrdiff_t>(i), open_.begin() + static_cast<std::ptrdiff_t>(i) + 1);
            return open_.front().s.get();
        }
        if (open_.size() >= cap_) open_.pop_back();
        auto s = std::make_unique<std::ifstream>(path, std::ios::binary);
        if (!*s) return nullptr;
        open_.insert(open_.begin(), Entry{f, std::move(s)});
        return open_.front().s.get();
    }

    void drop(uint32_t f) {
        open_.erase(std::remove_if(open_.begin(), open_.end(), [f](const Entry& e) { return e.f == f; }), open_.end());
    }

    size_t size() const { return open_.size(); }

private:
    struct Entry {
        uint32_t f;
        std::unique_ptr<std::ifstream> s;
    };

    size_t cap_;
    std::vector<Entry> open_;
};

}
