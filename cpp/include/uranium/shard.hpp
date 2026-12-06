#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include "uranium/proto.h"

namespace ur::shard {

constexpr uint32_t kBundleSteps = 256;
constexpr uint32_t kGridFrames = 6;
constexpr uint16_t kFormatVersion = 1;
constexpr uint32_t kMagic = 0x31535255u;
constexpr int kLevel = 9;

struct Obs {
    uint32_t frame = 0;
    UrPlayerStateRec state{};
    UrPlayerScoreRec score{};
    std::vector<uint16_t> killed;
    std::vector<uint16_t> dead;
    std::vector<UrUnitRec> units;
    std::vector<UrEffectRec> effects;
    std::vector<uint8_t> vis;
    std::vector<uint8_t> explored;
    std::vector<uint8_t> creep;
    UrPlayerStateRec priv{};
    std::vector<UrTypeCountRec> completed;
    std::vector<UrTypeCountRec> producing;
};

void normalize(Obs& o);
void canonical(const Obs& o, std::vector<uint8_t>& out);
bool parse_canonical(const uint8_t* p, size_t n, Obs& o, size_t* used);

struct Column {
    std::string name;
    std::vector<uint8_t> data;
};

class Columns {
public:
    std::vector<uint8_t>& col(const std::string& name);
    std::vector<Column> all() const { return {cols_.begin(), cols_.end()}; }
    bool empty() const { return cols_.empty(); }
    void clear();

private:
    std::deque<Column> cols_;
    std::map<std::string, size_t> idx_;
};

std::vector<uint8_t> pack(const std::vector<Column>& cols, int level);
bool unpack(const uint8_t* p, size_t n, std::vector<Column>& cols, std::string* err);

void encode_obs(Columns& c, const std::string& prefix, const Obs& o, const Obs* ref);

struct Bundle {
    uint32_t first_step = 0;
    uint32_t n_steps = 0;
    std::vector<uint8_t> grid;
    std::vector<uint8_t> mid;
};

class PerspectiveEncoder {
public:
    explicit PerspectiveEncoder(int level = kLevel, bool encode = true) : level_(level), encode_(encode) {}
    std::string push(const Obs& self, const Obs& opp);
    void finish();
    uint32_t steps() const { return steps_; }
    std::vector<Bundle> ready;

private:
    void flush();

    int level_;
    bool encode_;
    uint32_t last_frame_ = 0;
    uint32_t steps_ = 0;
    uint32_t bundle_first_ = 0;
    Columns grid_;
    Columns mid_;
    Obs last_grid_[2];
    Obs prev_[2];
    bool in_bundle_ = false;
};

bool decode_bundle(const uint8_t* grid, size_t gn, const uint8_t* mid, size_t mn, std::vector<Obs> out[2], std::string* err);

}
