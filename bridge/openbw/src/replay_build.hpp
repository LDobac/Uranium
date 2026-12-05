#pragma once

#include <BWAPI.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "ext0018.hpp"
#include "observe.hpp"
#include "uranium/sha256.hpp"
#include "uranium/shard.hpp"

namespace urb {

class ReplayBuild {
public:
    explicit ReplayBuild(const Vision0018& vis);
    ~ReplayBuild();
    void on_frame();
    void on_end();
    void on_unit_event(uint8_t kind, BWAPI::Unit u);
    void on_nuke(BWAPI::Position p);

private:
    struct Ev {
        uint32_t frame;
        uint8_t view;
        UrEventRec rec;
    };
    bool fail(const std::string& why);
    void observe(int v, uint32_t frame, ur::shard::Obs& o);
    void collect(View& v);
    void dump_units(uint32_t frame);
    void drain();
    void write_gameinfo();
    void write_result();
    std::string path(const char* name) const;

    Vision0018 vis_;
    View views_[2];
    bool active_[2] = {true, true};
    std::string out_dir_;
    std::string mode_;
    bool encode_ = true;
    bool dump_ = false;
    bool failed_ = false;
    bool ended_ = false;
    std::string error_;
    uint32_t max_frames_ = 0;
    uint32_t last_frame_ = 0;
    uint32_t n_obs_ = 0;
    std::unique_ptr<ur::shard::PerspectiveEncoder> enc_;
    struct BundleInfo {
        uint32_t first_step, n_steps;
        uint64_t grid_len, mid_len;
    };
    std::vector<BundleInfo> bundles_;
    std::FILE* grid_ = nullptr;
    std::FILE* mid_ = nullptr;
    std::FILE* units_ = nullptr;
    std::FILE* hashes_[2] = {nullptr, nullptr};
    std::FILE* dumps_[2] = {nullptr, nullptr};
    ur::Sha256 digest_[2];
    std::vector<Ev> events_;
    std::unordered_set<uint32_t> unit_frames_;
    uint32_t unit_dumps_ = 0;
};

}
