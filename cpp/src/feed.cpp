#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "feat/core.hpp"
#include "feat/detmath.hpp"
#include "layout.hpp"
#include "stream_cache.hpp"
#include "uranium/feed.h"
#include "uranium/proto_codec.hpp"
#include "uranium/shard.hpp"

namespace {

thread_local std::string g_err;

int32_t fail(int32_t code, const std::string& e) {
    g_err = e;
    return code;
}

struct Fail {
    int32_t code;
    std::string what;
};

constexpr uint32_t kRing = UR_LABEL_MAX_DEFER + 1;
constexpr uint32_t kRecordVersion = 1;
constexpr int SELF = 0;
constexpr int ENEMY = 1;
constexpr size_t kKeepFiles = 2;

namespace ch = ur::feat::ch;
constexpr uint32_t kCells = UR_FEAT_CELLS;
constexpr uint32_t kPlane = UR_FEED_PLANE_BYTES;
constexpr uint8_t kStaticCh[UR_FEED_STATIC_CHANNELS] = {ch::HEIGHT_LOW, ch::HEIGHT_HIGH, ch::HEIGHT_VERY_HIGH, ch::WALKABLE, ch::BUILDABLE,
                                                        ch::START_LOC,  ch::BASE_LOC,    ch::CHOKE,            ch::WALL_CANDIDATE, ch::VALID_MAP};
constexpr uint8_t kBitCh[UR_FEED_BIT_CHANNELS] = {ch::VISIBLE_NOW,  ch::EXPLORED,    ch::CREEP,     ch::OWN_BUILDING, ch::ENEMY_BUILDING, ch::HAZARD_STORM,
                                                  ch::HAZARD_SWARM, ch::HAZARD_WEB, ch::HAZARD_NUKE, ch::HAZARD_OTHER, ch::SCANNER};
constexpr uint8_t kCountCh[UR_FEED_COUNT_CHANNELS] = {ch::OWN_GROUND, ch::OWN_AIR, ch::ENEMY_GROUND, ch::ENEMY_AIR};
constexpr uint8_t kAgeCh = ch::LAST_SEEN_AGE;
static_assert(UR_FEAT_SPATIAL == ur::feat::SPATIAL && UR_FEAT_CELLS == ur::feat::CELLS && kCells == kPlane * 8);
static_assert(UR_FEED_STATIC_CHANNELS + UR_FEED_BIT_CHANNELS + UR_FEED_COUNT_CHANNELS + 1 == UR_FEAT_SPATIAL);
static_assert(UR_FEED_STATIC_CHANNELS == ur::feat::STATIC_CHANNELS);

struct CountTable {
    float v[UR_FEED_COUNT_MAX + 1];
    CountTable() {
        v[0] = 0.0f;
        for (uint32_t n = 1; n <= UR_FEED_COUNT_MAX; ++n) v[n] = ur::feat::detmath::ln1pf(static_cast<double>(static_cast<float>(n)));
    }
};

const CountTable& count_table() {
    static const CountTable t;
    return t;
}

constexpr uint32_t kSide = 128;
static_assert(kSide * kSide == kCells);

template <class F>
void block_means(uint32_t blocks, float* out, F line) {
    const uint32_t k = kSide / blocks;
    for (uint32_t by = 0; by < blocks; ++by)
        for (uint32_t bx = 0; bx < blocks; ++bx) {
            double s = 0.0;
            for (uint32_t y = 0; y < k; ++y) s += line((by * k + y) * kSide + bx * k, k);
            out[by * blocks + bx] = static_cast<float>(s / static_cast<double>(k * k));
        }
}

void bit_means(const uint8_t* plane, uint32_t blocks, float* out) {
    block_means(blocks, out, [&](uint32_t at, uint32_t k) {
        int s = 0;
        for (uint32_t b = 0; b < k / 8; ++b) s += std::popcount(plane[at / 8 + b]);
        return static_cast<double>(s);
    });
}

void summary_row(const uint8_t* bits, const uint8_t* count, const float* age, const uint8_t* stat, size_t r, uint32_t blocks, float* out) {
    const size_t cell = size_t(blocks) * blocks;
    const float* table = count_table().v;
    for (uint32_t c = 0; c < UR_FEED_STATIC_CHANNELS; ++c) {
        float* to = out + kStaticCh[c] * cell;
        if (stat) bit_means(stat + size_t(c) * kPlane, blocks, to);
        else std::fill(to, to + cell, 0.0f);
    }
    for (uint32_t c = 0; c < UR_FEED_BIT_CHANNELS; ++c) bit_means(bits + (r * UR_FEED_BIT_CHANNELS + c) * kPlane, blocks, out + kBitCh[c] * cell);
    for (uint32_t c = 0; c < UR_FEED_COUNT_CHANNELS; ++c) {
        const uint8_t* p = count + (r * UR_FEED_COUNT_CHANNELS + c) * kCells;
        block_means(blocks, out + kCountCh[c] * cell, [&](uint32_t at, uint32_t k) {
            double s = 0.0;
            for (uint32_t x = 0; x < k; ++x) s += static_cast<double>(table[p[at + x]]);
            return s;
        });
    }
    const float* a = age + r * kCells;
    block_means(blocks, out + kAgeCh * cell, [&](uint32_t at, uint32_t k) {
        double s = 0.0;
        for (uint32_t x = 0; x < k; ++x) s += static_cast<double>(a[at + x]);
        return s;
    });
}

void pack_bits(const float* plane, uint32_t n, uint8_t* out, const char* what) {
    for (uint32_t i = 0; i < n; i += 8) {
        uint8_t b = 0;
        for (uint32_t k = 0; k < 8; ++k) {
            const float x = plane[i + k];
            if (x == 1.0f) b |= uint8_t(1u << k);
            else if (!(x == 0.0f && !std::signbit(x))) throw Fail{UR_FEED_ERR_FEAT, std::string(what) + " holds a value other than 0 or 1"};
        }
        out[i / 8] = b;
    }
}

void pack_bits(const uint8_t* plane, uint32_t n, uint8_t* out, const char* what) {
    for (uint32_t i = 0; i < n; i += 8) {
        uint8_t b = 0;
        for (uint32_t k = 0; k < 8; ++k) {
            const uint8_t x = plane[i + k];
            if (x == 1) b |= uint8_t(1u << k);
            else if (x != 0) throw Fail{UR_FEED_ERR_FEAT, std::string(what) + " holds a value other than 0 or 1"};
        }
        out[i / 8] = b;
    }
}

void pack_counts(const float* plane, uint8_t* out) {
    const CountTable& t = count_table();
    for (uint32_t i = 0; i < kCells; ++i) {
        const float x = plane[i];
        if (x == 0.0f && !std::signbit(x)) {
            out[i] = 0;
            continue;
        }
        const float* at = std::lower_bound(t.v + 1, t.v + UR_FEED_COUNT_MAX + 1, x);
        if (at == t.v + UR_FEED_COUNT_MAX + 1 || std::memcmp(at, &x, sizeof(float)) != 0)
            throw Fail{UR_FEED_ERR_FEAT, "unit count channel value is not ln(1 + n) for n <= " + std::to_string(UR_FEED_COUNT_MAX)};
        out[i] = static_cast<uint8_t>(at - t.v);
    }
}

using Clock = std::chrono::steady_clock;

uint64_t ns_since(Clock::time_point t) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
}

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
    uint32_t lane = 0;
    uint32_t grid_file = 0;
    uint32_t mid_file = UR_FEED_NO_FILE;
    uint32_t cmd_file = 0;
    uint32_t event_file = 0;
    uint32_t teacher_file = UR_FEED_NO_FILE;
    uint32_t record_file = UR_FEED_NO_FILE;
    uint32_t n_grid = 0;
    uint32_t n_steps = 0;
    uint64_t cmd_off = 0;
    uint64_t cmd_len = 0;
    uint64_t event_off = 0;
    uint64_t event_len = 0;
    uint64_t teacher_off = 0;
    uint64_t teacher_len = 0;
    uint64_t record_off = 0;
    uint64_t record_len = 0;
    std::vector<BundleRef> bundles;
};

struct Game {
    std::vector<uint8_t> gi[2];
    bool has_pre = false;
    std::vector<UrTile> base, chokes, walls;
    std::vector<UrMapResource> res;
    int32_t family = 0;
    uint32_t cutoff = 0;
    uint32_t first_step = 0;
    uint32_t loss_mask = 0;
    uint32_t source = 0;
    bool race_masked = false;
    bool bc_excluded = false;
    uint8_t invalid = UR_FEED_INVALID_UNKNOWN;
    bool unknown_all = false;
    uint8_t sym = 0;
    uint32_t unknown_threshold = 0;
    uint64_t unknown_key = 0;
    uint16_t w = 0;

    bool action_unknown(uint32_t s) const {
        if (unknown_all) return true;
        if (!unknown_threshold) return false;
        uint64_t z = unknown_key ^ (uint64_t(s) * 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return (z >> 32) < unknown_threshold;
    }
    uint16_t h = 0;

    UrMapPre pre() const {
        UrMapPre p{};
        p.base_locs = const_cast<UrTile*>(base.data());
        p.chokes = const_cast<UrTile*>(chokes.data());
        p.wall_candidates = const_cast<UrTile*>(walls.data());
        p.resources = const_cast<UrMapResource*>(res.data());
        p.n_base = static_cast<uint32_t>(base.size());
        p.n_chokes = static_cast<uint32_t>(chokes.size());
        p.n_walls = static_cast<uint32_t>(walls.size());
        p.n_resources = static_cast<uint32_t>(res.size());
        return p;
    }
};

struct ObsBuf {
    std::vector<int32_t> cat, cell, scalar_cat;
    std::vector<float> cont, pos, spatial, scalar;
    std::vector<uint8_t> mask, type_mask, unit_cap, loc, building;
    std::vector<uint32_t> id;
    UrFeatObs rec{};

    void alloc(const UrFeatDims& d, uint32_t n_cap) {
        cat.assign(size_t(n_cap) * UR_FEAT_ENTITY_CAT, 0);
        cont.assign(size_t(n_cap) * UR_FEAT_ENTITY_CONT, 0.0f);
        mask.assign(n_cap, 0);
        cell.assign(n_cap, 0);
        pos.assign(size_t(n_cap) * 2, 0.0f);
        spatial.assign(size_t(UR_FEAT_SPATIAL) * UR_FEAT_CELLS, 0.0f);
        scalar.assign(d.scalar, 0.0f);
        scalar_cat.assign(UR_FEAT_SCALAR_CAT, 0);
        type_mask.assign(d.actions, 0);
        unit_cap.assign(size_t(n_cap) * UR_FEAT_CAPS, 0);
        loc.assign(size_t(UR_FEAT_LOC_CLASSES) * UR_FEAT_CELLS, 0);
        id.assign(n_cap, 0);
        building.assign(n_cap, 0);
        rec = UrFeatObs{};
        rec.entity_cat = cat.data();
        rec.entity_cont = cont.data();
        rec.entity_mask = mask.data();
        rec.entity_cell = cell.data();
        rec.entity_pos = pos.data();
        rec.spatial = spatial.data();
        rec.scalar = scalar.data();
        rec.scalar_cat = scalar_cat.data();
        rec.type_mask = type_mask.data();
        rec.unit_cap = unit_cap.data();
        rec.loc_class_mask = loc.data();
        rec.entity_id = id.data();
        rec.is_building = building.data();
        rec.n_cap = n_cap;
    }
};

void obs_row_bytes(const UrFeatDims& d, uint32_t n_cap, uint64_t* out) {
    const uint64_t n = n_cap;
    const uint64_t v[UR_FEED_OBS_FIELDS] = {n * UR_FEAT_ENTITY_CAT * 4, n * UR_FEAT_ENTITY_CONT * 4, n, n * 4, n * 2 * 4,
                                            uint64_t(UR_FEAT_SPATIAL) * UR_FEAT_CELLS * 4, uint64_t(d.scalar) * 4, uint64_t(UR_FEAT_SCALAR_CAT) * 4,
                                            d.actions, n * UR_FEAT_CAPS, uint64_t(UR_FEAT_LOC_CLASSES) * UR_FEAT_CELLS, n * 4, n};
    std::copy(v, v + UR_FEED_OBS_FIELDS, out);
}

class Files {
public:
    Files(const std::vector<std::filesystem::path>& paths, uint32_t tries, uint32_t retry_ms, std::atomic<uint64_t>& retries, const std::atomic<bool>& stop,
          ur::OpenCount& open)
        : paths_(paths), tries_(std::max<uint32_t>(tries, 1)), retry_ms_(retry_ms), retries_(retries), stop_(stop), s_(kKeepFiles, open) {}

    void close_all() { s_.clear(); }

    void read(uint32_t f, uint64_t off, uint64_t len, std::vector<uint8_t>& v, bool keep = true) {
        if (f >= paths_.size()) throw Fail{UR_FEED_ERR_ARG, "file index out of range"};
        v.resize(len);
        std::string why;
        uint64_t wait = retry_ms_;
        for (uint32_t k = 0; k < tries_; ++k) {
            if (k) {
                retries_ += 1;
                for (uint64_t t = 0; t < wait && !stop_; t += 50) std::this_thread::sleep_for(std::chrono::milliseconds(std::min<uint64_t>(50, wait - t)));
                if (stop_) break;
                wait *= 2;
            }
            if (once(f, off, len, v, why)) {
                if (!keep) s_.drop(f);
                return;
            }
            s_.drop(f);
        }
        throw Fail{UR_FEED_ERR_IO, why + " (" + std::to_string(tries_) + " tries)"};
    }

private:
    bool once(uint32_t f, uint64_t off, uint64_t len, std::vector<uint8_t>& v, std::string& why) {
        std::ifstream* s = s_.get(f, paths_[f]);
        if (!s) {
            why = "cannot open " + paths_[f].string();
            return false;
        }
        s->clear();
        s->seekg(static_cast<std::streamoff>(off));
        s->read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(len));
        if (!*s || static_cast<uint64_t>(s->gcount()) != len) {
            why = "short read " + paths_[f].string();
            return false;
        }
        return true;
    }

    const std::vector<std::filesystem::path>& paths_;
    uint32_t tries_;
    uint32_t retry_ms_;
    std::atomic<uint64_t>& retries_;
    const std::atomic<bool>& stop_;
    ur::StreamCache s_;
};

const ur::shard::Column* find_col(const std::vector<ur::shard::Column>& cols, const char* name) {
    for (const auto& c : cols)
        if (c.name == name) return &c;
    return nullptr;
}

template <class T>
std::vector<T> col_as(const std::vector<ur::shard::Column>& cols, const char* name, const std::string& who) {
    const ur::shard::Column* c = find_col(cols, name);
    if (!c) throw Fail{UR_FEED_ERR_FORMAT, who + ": no column " + name};
    if (c->data.size() % sizeof(T)) throw Fail{UR_FEED_ERR_FORMAT, who + ": column " + name + " size"};
    std::vector<T> v(c->data.size() / sizeof(T));
    if (!v.empty()) std::memcpy(v.data(), c->data.data(), c->data.size());
    return v;
}

struct Worker {
    UrFeat* fe[2] = {nullptr, nullptr};
    ObsBuf scratch[kRing];
    ObsBuf enemy;
    ObsBuf aug;
    std::unique_ptr<Files> files;
    std::vector<uint8_t> grid, mid, blob;
    ur::MsgBuilder msg;

    ~Worker() {
        for (UrFeat* f : fe)
            if (f) ur_feat_free(f);
    }
};

struct Cmds {
    std::vector<uint32_t> frame;
    std::vector<uint8_t> op, tile, queued, unknown;
    std::vector<uint16_t> action, n_sel, x, y;
    std::vector<int32_t> sel, target;

    UrLabelCmds rec() const {
        UrLabelCmds r{};
        r.frame = frame.data();
        r.tile_coords = tile.data();
        r.action = action.data();
        r.n_sel = n_sel.data();
        r.sel = sel.data();
        r.target = target.data();
        r.x = x.data();
        r.y = y.data();
        r.queued = queued.data();
        r.unknown = unknown.data();
        r.n = frame.size();
        r.n_sel_total = sel.size();
        return r;
    }
};

class Pass {
public:
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;
    ~Pass() { w_.files->close_all(); }

    Pass(Worker& w, const Item& it, std::shared_ptr<const Game> g, uint32_t step_frames, bool enemy, const std::vector<uint8_t>& tile_ops)
        : w_(w), it_(it), g_(std::move(g)), sf_(step_frames), enemy_(enemy), who_("item " + std::to_string(it.id)) {
        w_.files->close_all();
        UrMapPre pre = g_->pre();
        uint32_t flags = UR_FEAT_BEGIN_REPLAY_LABELS | (g_->race_masked ? UR_FEAT_BEGIN_ENEMY_RACE_MASKED : 0u);
        int32_t r = ur_feat_begin(w_.fe[SELF], g_->gi[SELF].data(), g_->gi[SELF].size(), g_->has_pre ? &pre : nullptr, g_->family, flags);
        if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, who_ + ": feature begin " + std::to_string(r)};
        if (enemy_) {
            r = ur_feat_begin(w_.fe[ENEMY], g_->gi[ENEMY].data(), g_->gi[ENEMY].size(), g_->has_pre ? &pre : nullptr, g_->family,
                              UR_FEAT_BEGIN_REPLAY_LABELS);
            if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, who_ + ": enemy feature begin " + std::to_string(r)};
        }
        load_cmds(tile_ops, it_.cmd_file, it_.cmd_off, it_.cmd_len, cmds_, "commands", nullptr);
        load_events();
        const uint32_t n = std::max<uint32_t>(it_.n_steps, 1);
        labels_.resize(n);
        UrLabelCmds c = cmds_.rec();
        r = ur_label_steps(w_.fe[SELF], &c, it_.n_steps, sf_, g_->cutoff, nullptr, labels_.data(), &counts_);
        if (r < 0) throw Fail{UR_FEED_ERR_LABEL, who_ + ": label steps " + std::to_string(r)};
        if (it_.teacher_len) {
            std::vector<uint32_t> repeat;
            load_cmds(tile_ops, it_.teacher_file, it_.teacher_off, it_.teacher_len, tcmds_, "teacher commands", &repeat);
            std::vector<uint8_t> drop(n, 0);
            for (uint32_t f : repeat) {
                const uint32_t k = (f ? f - 1 : 0) / sf_;
                if (k < it_.n_steps) drop[k] = 1;
            }
            bc_labels_.resize(n);
            UrLabelCmds tc = tcmds_.rec();
            r = ur_label_steps(w_.fe[SELF], &tc, it_.n_steps, sf_, g_->cutoff, drop.data(), bc_labels_.data(), &tcounts_);
            if (r < 0) throw Fail{UR_FEED_ERR_LABEL, who_ + ": teacher label steps " + std::to_string(r) + " (048-R7)"};
            teacher_ = true;
        }
        split_ = teacher_;
        if (it_.record_len) {
            if (!teacher_) bc_labels_ = labels_;
            split_ = recorded_ = true;
            load_record();
        }
    }

    uint32_t next() const { return next_; }

    const UrLabelValidity& validity() const { return validity_; }

    const UrLabelCounts& counts() const { return counts_; }

    const UrLabelCounts* teacher_counts() const { return teacher_ ? &tcounts_ : nullptr; }

    void step(uint32_t s, UrFeatObs* self_out, UrFeatObs* enemy_out, float* priv, uint32_t priv_cap, UrLabelHost* host, uint32_t* obs_step,
              bool* unknown = nullptr, UrLabelHost* bc = nullptr, uint32_t* bc_obs_step = nullptr) {
        if (s != next_ || s >= it_.n_steps) throw Fail{UR_FEED_ERR_STATE, who_ + ": step " + std::to_string(s) + " after " + std::to_string(next_)};
        const uint32_t frame = 1 + sf_ * s;
        const ur::shard::Obs* o[2];
        obs_at(frame, o);
        const int64_t lo = s ? int64_t(frame) - sf_ : -1;
        const uint32_t slot = s % kRing;
        UrFeatObs* out = self_out ? self_out : &w_.scratch[slot].rec;
        ring_raw_[slot] = raw_frame(*o[SELF], SELF, lo, frame);
        int32_t r = ur_feat_step(w_.fe[SELF], ring_raw_[slot].data(), ring_raw_[slot].size(), out);
        if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, who_ + ": feature step " + std::to_string(r) + " at step " + std::to_string(s)};
        if (out->frame != frame) throw Fail{UR_FEED_ERR_FORMAT, who_ + ": frame " + std::to_string(out->frame) + " is not step " + std::to_string(s)};
        ring_[slot] = *out;
        ring_step_[slot] = s;
        const UrLabelStep& ls = labels_[s];
        const uint32_t src = ls.obs_step;
        UrLabelHost h{};
        resolve(s, ls, h, "label");
        UrLabelHost th{};
        const UrLabelStep& bs = split_ ? bc_labels_[s] : ls;
        if (split_) resolve(s, bs, th, "teacher label");
        const bool unk = g_->action_unknown(s) || (recorded_ && ls.kind == UR_LABEL_KIND_UNKNOWN_ONLY);
        const uint32_t* acting = h.n_acting ? h.acting : nullptr;
        uint32_t n_acting = h.n_acting;
        uint32_t chosen[UR_LABEL_MAX_GROUP];
        if (recorded_) {
            std::copy(ls.sel, ls.sel + ls.n_sel, chosen);
            acting = ls.n_sel ? chosen : nullptr;
            n_acting = ls.n_sel;
        }
        r = unk ? ur_feat_record_unknown(w_.fe[SELF]) : ur_feat_record(w_.fe[SELF], h.record_action, acting, n_acting);
        if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, who_ + ": record " + std::to_string(r)};
        if (unknown) *unknown = unk;
        r = ur_label_tally(&validity_, &bs, split_ ? &th : &h);
        if (r < 0) throw Fail{UR_FEED_ERR_LABEL, who_ + ": tally " + std::to_string(r)};
        if (enemy_) {
            const std::vector<uint8_t>& m = raw_frame(*o[ENEMY], ENEMY, lo, frame);
            UrFeatObs* eo = enemy_out ? enemy_out : &w_.enemy.rec;
            r = ur_feat_step(w_.fe[ENEMY], m.data(), m.size(), eo);
            if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, who_ + ": enemy feature step " + std::to_string(r)};
        }
        if (priv) {
            const std::vector<uint8_t>& m = privileged(*o[SELF]);
            UrFeatPrivileged p{};
            p.summary = priv;
            p.cap = priv_cap;
            r = ur_feat_privileged(w_.fe[SELF], m.data(), m.size(), &p);
            if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, who_ + ": privileged " + std::to_string(r)};
            std::fill(priv + std::min(p.n, priv_cap), priv + priv_cap, 0.0f);
        }
        if (host) *host = h;
        if (obs_step) *obs_step = src;
        if (bc) *bc = split_ ? th : h;
        if (bc_obs_step) *bc_obs_step = bs.obs_step;
        ++next_;
    }

private:
    void resolve(uint32_t s, const UrLabelStep& ls, UrLabelHost& h, const char* what) {
        const uint32_t src = ls.obs_step;
        if (src > s || s - src > UR_LABEL_MAX_DEFER || ring_step_[src % kRing] != src)
            throw Fail{UR_FEED_ERR_LABEL, who_ + ": observation of step " + std::to_string(src) + " is not kept"};
        const UrFeatObs* lab = &ring_[src % kRing];
        if (lab->frame != 1 + sf_ * src) throw Fail{UR_FEED_ERR_LABEL, who_ + ": observation of step " + std::to_string(src) + " is not kept"};
        const std::vector<uint8_t>& raw = ring_raw_[src % kRing];
        int32_t r = ur_label_resolve(w_.fe[SELF], lab, raw.data(), raw.size(), &ls, sf_, &h);
        if (r < 0) throw Fail{UR_FEED_ERR_LABEL, who_ + ": " + what + " resolve " + std::to_string(r) + " at step " + std::to_string(s)};
    }

    void load_cmds(const std::vector<uint8_t>& tile_ops, uint32_t file, uint64_t off, uint64_t len, Cmds& out, const char* what,
                   std::vector<uint32_t>* repeat) {
        w_.files->read(file, off, len, w_.blob, false);
        std::vector<ur::shard::Column> cols;
        std::string err;
        if (!ur::shard::unpack(w_.blob.data(), w_.blob.size(), cols, &err)) throw Fail{UR_FEED_ERR_FORMAT, who_ + ": " + what + " " + err};
        const std::string who = who_ + " " + what;
        out.frame = col_as<uint32_t>(cols, "c.frame", who);
        out.op = col_as<uint8_t>(cols, "c.op", who);
        out.action = col_as<uint16_t>(cols, "c.action", who);
        out.n_sel = col_as<uint16_t>(cols, "c.n_sel", who);
        out.sel = col_as<int32_t>(cols, "c.sel", who);
        out.target = col_as<int32_t>(cols, "c.target", who);
        out.x = col_as<uint16_t>(cols, "c.x", who);
        out.y = col_as<uint16_t>(cols, "c.y", who);
        out.queued = col_as<uint8_t>(cols, "c.queued", who);
        out.unknown = col_as<uint8_t>(cols, "c.unknown", who);
        if (repeat) *repeat = col_as<uint32_t>(cols, "t.repeat_frame", who);
        const size_t n = out.frame.size();
        if (out.op.size() != n || out.action.size() != n || out.n_sel.size() != n || out.target.size() != n || out.x.size() != n ||
            out.y.size() != n || out.queued.size() != n || out.unknown.size() != n)
            throw Fail{UR_FEED_ERR_FORMAT, who + ": command columns differ in length"};
        uint64_t total = 0;
        for (uint16_t k : out.n_sel) total += k;
        if (total != out.sel.size()) throw Fail{UR_FEED_ERR_FORMAT, who + ": c.sel length does not match c.n_sel"};
        out.tile.resize(n);
        for (size_t i = 0; i < n; ++i) out.tile[i] = std::find(tile_ops.begin(), tile_ops.end(), out.op[i]) != tile_ops.end() ? 1 : 0;
    }

    void load_record() {
        w_.files->read(it_.record_file, it_.record_off, it_.record_len, w_.blob, false);
        std::vector<ur::shard::Column> cols;
        std::string err;
        const std::string who = who_ + " decision record";
        if (!ur::shard::unpack(w_.blob.data(), w_.blob.size(), cols, &err)) throw Fail{UR_FEED_ERR_FORMAT, who + " " + err};
        const auto head = col_as<uint32_t>(cols, "r.head", who);
        const auto frame = col_as<uint32_t>(cols, "r.frame", who);
        const auto action = col_as<uint16_t>(cols, "r.action", who);
        const auto queued = col_as<uint8_t>(cols, "r.queued", who);
        const auto n_sel = col_as<uint8_t>(cols, "r.n_sel", who);
        const auto sel = col_as<int32_t>(cols, "r.sel", who);
        const auto target = col_as<int32_t>(cols, "r.target", who);
        const auto loc = col_as<int32_t>(cols, "r.loc", who);
        const size_t n = frame.size();
        if (head.size() != 2 || head[0] != kRecordVersion || head[1] != sf_)
            throw Fail{UR_FEED_ERR_FORMAT, who + ": version or step length differs (048-R6)"};
        if (action.size() != n || queued.size() != n || n_sel.size() != n || target.size() != n || loc.size() != n)
            throw Fail{UR_FEED_ERR_FORMAT, who + ": columns differ in length (048-R6)"};
        for (uint32_t s = 0; s < labels_.size(); ++s) {
            UrLabelStep& ls = labels_[s] = UrLabelStep{};
            ls.kind = UR_LABEL_KIND_UNKNOWN_ONLY;
            ls.target_unit = ls.target_tile = -1;
            ls.obs_step = s;
        }
        size_t at = 0;
        uint32_t last = 0;
        for (size_t i = 0; i < n; ++i) {
            if (frame[i] <= last || (frame[i] - 1) % sf_ || n_sel[i] > UR_LABEL_MAX_GROUP || at + n_sel[i] > sel.size())
                throw Fail{UR_FEED_ERR_FORMAT, who + ": bad decision row " + std::to_string(i) + " (048-R6)"};
            last = frame[i];
            const uint32_t s = (frame[i] - 1) / sf_;
            if (s < it_.n_steps) {
                UrLabelStep& ls = labels_[s];
                ls.kind = action[i] ? UR_LABEL_KIND_CMD : UR_LABEL_KIND_NOOP;
                ls.action = action[i];
                ls.queued = queued[i];
                ls.n_sel = n_sel[i];
                ls.n_raw = 1;
                ls.target_unit = target[i];
                if (loc[i] >= 0) ls.target_tile = (loc[i] / int32_t(UR_FEAT_MAP)) << 16 | loc[i] % int32_t(UR_FEAT_MAP);
                std::copy(sel.begin() + at, sel.begin() + at + n_sel[i], ls.sel);
            }
            at += n_sel[i];
        }
        if (at != sel.size()) throw Fail{UR_FEED_ERR_FORMAT, who + ": r.sel length does not match r.n_sel (048-R6)"};
    }

    void load_events() {
        w_.files->read(it_.event_file, it_.event_off, it_.event_len, w_.blob, false);
        std::vector<ur::shard::Column> cols;
        std::string err;
        if (!ur::shard::unpack(w_.blob.data(), w_.blob.size(), cols, &err)) throw Fail{UR_FEED_ERR_FORMAT, who_ + ": events " + err};
        auto frame = col_as<uint32_t>(cols, "e.frame", who_);
        auto view = col_as<uint8_t>(cols, "e.view", who_);
        auto kind = col_as<uint8_t>(cols, "e.kind", who_);
        auto command = col_as<uint8_t>(cols, "e.command", who_);
        auto unit_type = col_as<uint16_t>(cols, "e.unit_type", who_);
        auto unit = col_as<int32_t>(cols, "e.unit", who_);
        auto x = col_as<int32_t>(cols, "e.x", who_);
        auto y = col_as<int32_t>(cols, "e.y", who_);
        const size_t n = frame.size();
        if (view.size() != n || kind.size() != n || command.size() != n || unit_type.size() != n || unit.size() != n || x.size() != n || y.size() != n)
            throw Fail{UR_FEED_ERR_FORMAT, who_ + ": event columns differ in length (048-R4)"};
        for (size_t i = 0; i < n; ++i) {
            if (view[i] > ENEMY) throw Fail{UR_FEED_ERR_FORMAT, who_ + ": invalid event views (048-R4)"};
            auto& ev = events_[view[i]];
            if (!ev.frame.empty() && frame[i] < ev.frame.back()) throw Fail{UR_FEED_ERR_FORMAT, who_ + ": event column frames out of order (048-R4)"};
            ev.frame.push_back(frame[i]);
            UrEventRec r{};
            r.kind = kind[i];
            r.command = command[i];
            r.unit_type = unit_type[i];
            r.unit = unit[i];
            r.x = x[i];
            r.y = y[i];
            ev.rec.push_back(r);
        }
    }

    void decode(uint32_t b) {
        const BundleRef& r = it_.bundles[b];
        w_.files->read(it_.grid_file, r.off, r.len, w_.grid);
        const bool mid = it_.mid_file != UR_FEED_NO_FILE;
        if (mid) w_.files->read(it_.mid_file, r.mid_off, r.mid_len, w_.mid);
        std::string err;
        for (auto& v : dec_) v.clear();
        if (!ur::shard::decode_bundle(w_.grid.data(), w_.grid.size(), mid ? w_.mid.data() : nullptr, mid ? w_.mid.size() : 0, dec_, &err))
            throw Fail{UR_FEED_ERR_FORMAT, who_ + ": " + err};
        if (dec_[0].size() != dec_[1].size()) throw Fail{UR_FEED_ERR_FORMAT, who_ + ": views differ in observation count"};
        bundle_ = b;
        at_ = 0;
    }

    void obs_at(uint32_t frame, const ur::shard::Obs** o) {
        for (;;) {
            if (bundle_ != UINT32_MAX) {
                while (at_ < dec_[0].size() && dec_[0][at_].frame < frame) ++at_;
                if (at_ < dec_[0].size()) {
                    if (dec_[0][at_].frame != frame || dec_[1][at_].frame != frame)
                        throw Fail{UR_FEED_ERR_FORMAT, who_ + ": cannot reach frame " + std::to_string(frame)};
                    o[0] = &dec_[0][at_];
                    o[1] = &dec_[1][at_];
                    return;
                }
            }
            uint32_t b = bundle_ == UINT32_MAX ? 0 : bundle_ + 1;
            while (b < it_.bundles.size() && 1 + uint64_t(ur::shard::kGridFrames) * (uint64_t(it_.bundles[b].first) + it_.bundles[b].n) <= frame) ++b;
            if (b >= it_.bundles.size()) throw Fail{UR_FEED_ERR_FORMAT, who_ + ": cannot reach frame " + std::to_string(frame)};
            decode(b);
        }
    }

    const std::vector<uint8_t>& raw_frame(const ur::shard::Obs& o, int view, int64_t lo, uint32_t hi) {
        auto& ev = events_[view];
        auto a = lo < 0 ? ev.frame.begin() : std::upper_bound(ev.frame.begin(), ev.frame.end(), static_cast<uint32_t>(lo));
        auto b = std::upper_bound(ev.frame.begin(), ev.frame.end(), hi);
        win_.assign(ev.rec.begin() + (a - ev.frame.begin()), ev.rec.begin() + (b - ev.frame.begin()));
        uint32_t n = win_.empty() ? 0 : ur_events_sort(win_.data(), static_cast<uint32_t>(win_.size()));
        win_.resize(n);
        w_.msg.begin(UR_MSG_RAW_FRAME);
        auto* body = w_.msg.body<UrRawFrameMsg>();
        body->frame = o.frame;
        body->width_tiles = g_->w;
        body->height_tiles = g_->h;
        body->self_state = o.state;
        body->self_score = o.score;
        w_.msg.array(o.units);
        w_.msg.array(win_);
        w_.msg.array(o.effects);
        w_.msg.array(o.vis);
        w_.msg.array(o.explored);
        w_.msg.array(o.creep);
        w_.msg.array(o.killed);
        w_.msg.array(o.dead);
        return w_.msg.finish();
    }

    const std::vector<uint8_t>& privileged(const ur::shard::Obs& o) {
        w_.msg.begin(UR_MSG_PRIVILEGED);
        auto* body = w_.msg.body<UrPrivilegedMsg>();
        body->frame = o.frame;
        body->enemy = o.priv;
        w_.msg.array(o.completed);
        w_.msg.array(o.producing);
        return w_.msg.finish();
    }

    struct Events {
        std::vector<uint32_t> frame;
        std::vector<UrEventRec> rec;
    };

    Worker& w_;
    const Item& it_;
    std::shared_ptr<const Game> g_;
    uint32_t sf_;
    bool enemy_;
    std::string who_;
    Cmds cmds_;
    Cmds tcmds_;
    Events events_[2];
    std::vector<UrEventRec> win_;
    std::vector<UrLabelStep> labels_;
    std::vector<UrLabelStep> bc_labels_;
    bool teacher_ = false;
    bool split_ = false;
    bool recorded_ = false;
    std::vector<ur::shard::Obs> dec_[2];
    uint32_t bundle_ = UINT32_MAX;
    size_t at_ = 0;
    UrFeatObs ring_[kRing] = {};
    uint32_t ring_step_[kRing] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    std::vector<uint8_t> ring_raw_[kRing];
    UrLabelValidity validity_{};
    UrLabelCounts counts_{};
    UrLabelCounts tcounts_{};
    uint32_t next_ = 0;
};

enum class BufState { Free, Ready, Held };

struct Buffer {
    uint8_t* p = nullptr;
    BufState state = BufState::Free;
    uint64_t chunk = 0;
    uint32_t done = 0;
    uint32_t valid = 0;
    int32_t status = 0;
    std::string err;
    std::vector<uint64_t> pos;
    std::vector<uint32_t> n_static;
};

struct LaneState {
    std::vector<uint64_t> items;
    uint64_t cursor = 0;
    uint32_t step = 0;
};

class Feed {
public:
    Feed(const std::string& tables, const UrFeedConfig& c, std::vector<uint8_t*> bufs, std::vector<uint8_t> tile_ops)
        : tables_(tables), c_(c), tile_ops_(std::move(tile_ops)) {
        UrFeat* f = nullptr;
        if (ur_feat_new(tables_.c_str(), &f) != UR_FEAT_OK) throw Fail{UR_FEED_ERR_ARG, "cannot load feature tables " + tables_};
        ur_feat_dims(f, &dims_);
        ur_feat_free(f);
        uint64_t want[UR_FEED_OBS_FIELDS];
        obs_row_bytes(dims_, c_.n_cap, want);
        auto need = [&](uint32_t field, uint64_t bytes, uint64_t rows) {
            if (c_.row_bytes[field] != bytes) throw Fail{UR_FEED_ERR_ARG, "field " + std::to_string(field) + " row size differs from the features"};
            if (c_.offset[field] % UR_FEED_ALIGN || c_.offset[field] + bytes * rows > c_.buffer_bytes)
                throw Fail{UR_FEED_ERR_ARG, "field " + std::to_string(field) + " outside the buffer or not aligned"};
        };
        const uint64_t rows = uint64_t(c_.lanes) * c_.steps;
        need(UR_FEED_F_HEAD, sizeof(UrFeedHead), 1);
        need(UR_FEED_F_ROWS, sizeof(UrFeedRow), rows);
        need(UR_FEED_F_LABEL, sizeof(UrLabelHost), rows);
        need(UR_FEED_F_BC_LABEL, sizeof(UrLabelHost), rows);
        if (compact() && (c_.flags & UR_FEED_ENEMY))
            throw Fail{UR_FEED_ERR_ARG, "compact rows carry no enemy-view features: the world model and belief targets read the enemy view from the shard (K455)"};
        for (uint32_t i = 0; i < UR_FEED_OBS_FIELDS; ++i)
            if (present(UR_FEED_F_SELF + i)) need(UR_FEED_F_SELF + i, want[i], rows);
        if (c_.flags & UR_FEED_ENEMY)
            for (uint32_t i = 0; i < UR_FEED_OBS_FIELDS; ++i) need(UR_FEED_F_ENEMY + i, want[i], rows);
        if (c_.flags & UR_FEED_PRIVILEGED) need(UR_FEED_F_PRIVILEGED, uint64_t(dims_.privileged) * 4, rows);
        if (compact()) {
            need(UR_FEED_F_MAP_BITS, uint64_t(UR_FEED_BIT_CHANNELS) * kPlane, rows);
            need(UR_FEED_F_MAP_COUNT, uint64_t(UR_FEED_COUNT_CHANNELS) * kCells, rows);
            need(UR_FEED_F_MAP_AGE, uint64_t(kCells) * 4, rows);
            need(UR_FEED_F_LOC_BITS, uint64_t(UR_FEAT_LOC_CLASSES) * kPlane, rows);
            need(UR_FEED_F_STATIC, uint64_t(UR_FEED_STATIC_CHANNELS) * kPlane, rows);
        }
        lanes_.resize(c_.lanes);
        for (uint8_t* p : bufs) {
            Buffer b;
            b.p = p;
            b.n_static.assign(c_.lanes, 0);
            buf_.push_back(std::move(b));
        }
    }

    ~Feed() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : threads_)
            if (t.joinable()) t.join();
    }

    int32_t add_file(const char* path) {
        if (started_) return fail(UR_FEED_ERR_STATE, "feed already started");
        files_.emplace_back(std::filesystem::path(reinterpret_cast<const char8_t*>(path)));
        return static_cast<int32_t>(files_.size() - 1);
    }

    int32_t add_items(const UrFeedItem* in, uint64_t n, const uint64_t* refs, uint64_t n_words) {
        if (started_) return fail(UR_FEED_ERR_STATE, "feed already started");
        const bool mid = c_.step_frames % ur::shard::kGridFrames != 0;
        for (uint64_t i = 0; i < n; ++i) {
            const UrFeedItem& q = in[i];
            if (q.id != items_.size()) return fail(UR_FEED_ERR_ARG, "item ids must be 0, 1, 2, ... in order");
            if (q.lane >= c_.lanes || q.grid_file >= files_.size() || q.cmd_file >= files_.size() || q.event_file >= files_.size())
                return fail(UR_FEED_ERR_ARG, "bad item arguments");
            if (mid ? q.mid_file >= files_.size() : q.mid_file != UR_FEED_NO_FILE)
                return fail(UR_FEED_ERR_ARG, "mid file needed exactly when the step length is not a multiple of the grid");
            if (q.teacher_len ? q.teacher_file >= files_.size() : q.teacher_file != UR_FEED_NO_FILE)
                return fail(UR_FEED_ERR_ARG, "teacher file needed exactly when the item has a teacher column (048-R7)");
            if (q.record_len ? q.record_file >= files_.size() : q.record_file != UR_FEED_NO_FILE)
                return fail(UR_FEED_ERR_ARG, "record file needed exactly when the item has a decision record (048-R6)");
            if (q.bundle_at + 6 * uint64_t(q.n_bundles) > n_words) return fail(UR_FEED_ERR_ARG, "bundle words out of range");
            uint64_t lo = q.n_grid ? (uint64_t(ur::shard::kGridFrames) * (q.n_grid - 1)) / c_.step_frames + 1 : 0;
            uint64_t hi = q.n_grid ? (uint64_t(ur::shard::kGridFrames) * (q.n_grid - 1) + (mid ? ur::shard::kGridFrames - 2 : 0)) / c_.step_frames + 1 : 0;
            if (q.n_steps < lo || q.n_steps > hi) return fail(UR_FEED_ERR_ARG, "item steps do not fit its grid steps");
            Item it;
            it.id = q.id;
            it.lane = q.lane;
            it.grid_file = q.grid_file;
            it.mid_file = q.mid_file;
            it.cmd_file = q.cmd_file;
            it.event_file = q.event_file;
            it.n_grid = q.n_grid;
            it.n_steps = q.n_steps;
            it.cmd_off = q.cmd_off;
            it.cmd_len = q.cmd_len;
            it.event_off = q.event_off;
            it.event_len = q.event_len;
            it.teacher_file = q.teacher_file;
            it.teacher_off = q.teacher_off;
            it.teacher_len = q.teacher_len;
            it.record_file = q.record_file;
            it.record_off = q.record_off;
            it.record_len = q.record_len;
            uint32_t next = 0;
            for (uint32_t b = 0; b < q.n_bundles; ++b) {
                const uint64_t* r = refs + q.bundle_at + 6 * uint64_t(b);
                BundleRef br{static_cast<uint32_t>(r[0]), static_cast<uint32_t>(r[1]), r[2], r[3], r[4], r[5]};
                if (br.first != next || br.n == 0) return fail(UR_FEED_ERR_ARG, "bundles must cover steps in order");
                next = br.first + br.n;
                it.bundles.push_back(br);
            }
            if (next != q.n_grid) return fail(UR_FEED_ERR_ARG, "bundle steps differ from item steps");
            lanes_[q.lane].items.push_back(q.id);
            items_.push_back(std::move(it));
        }
        games_.resize(items_.size());
        finished_.resize(items_.size(), 0);
        invalid_.resize(items_.size(), UR_FEED_INVALID_UNKNOWN);
        queued_.resize(items_.size(), 0);
        validity_.resize(items_.size());
        counts_.resize(items_.size());
        tcounts_.resize(items_.size());
        counts_known_.resize(items_.size(), 0);
        return 0;
    }

    int32_t seek(const uint64_t* pos, uint32_t n) {
        if (started_) return fail(UR_FEED_ERR_STATE, "feed already started");
        if (!pos || n != 1 + 2 * c_.lanes) return fail(UR_FEED_ERR_ARG, "position size");
        for (uint32_t l = 0; l < c_.lanes; ++l) {
            uint64_t cur = pos[1 + 2 * l], s = pos[2 + 2 * l];
            const auto& ids = lanes_[l].items;
            bool at_end = cur == ids.size() && s == 0;
            if (!at_end && (cur >= ids.size() || s > items_[ids[cur]].n_steps)) return fail(UR_FEED_ERR_ARG, "position outside lane items");
        }
        chunk0_ = pos[0];
        for (uint32_t l = 0; l < c_.lanes; ++l) {
            lanes_[l].cursor = pos[1 + 2 * l];
            lanes_[l].step = static_cast<uint32_t>(pos[2 + 2 * l]);
            normalize(lanes_[l]);
        }
        return 0;
    }

    int32_t start() {
        if (started_) return fail(UR_FEED_ERR_STATE, "feed already started");
        started_ = true;
        pos_ = snapshot();
        pub_cursor_.assign(c_.lanes, 0);
        for (uint32_t l = 0; l < c_.lanes; ++l) pub_cursor_[l] = lanes_[l].cursor;
        for (size_t i = 0; i < buf_.size(); ++i) buf_[i].chunk = chunk0_ + i;
        take_ = 0;
        const bool prepass = (c_.flags & UR_FEED_PREPASS) != 0;
        threads_.reserve(c_.lanes + c_.prepass_threads);
        for (uint32_t l = 0; l < c_.lanes; ++l) threads_.emplace_back([this, l] { lane_main(l); });
        if (prepass)
            for (uint32_t i = 0; i < c_.prepass_threads; ++i) threads_.emplace_back([this] { prepass_main(); });
        return 0;
    }

    int32_t wanted(uint64_t* out, uint32_t cap) {
        std::lock_guard<std::mutex> g(mu_);
        uint32_t k = 0;
        for (uint32_t l = 0; l < c_.lanes; ++l) {
            const LaneState& ln = lanes_[l];
            const uint64_t cur = pub_cursor_[l];
            for (uint64_t j = cur; j < ln.items.size() && j <= cur + c_.ahead; ++j) {
                uint64_t id = ln.items[j];
                if (games_[id] || finished_[id] || items_[id].n_steps == 0) continue;
                if (k < cap && out) out[k] = id;
                ++k;
            }
        }
        return static_cast<int32_t>(k);
    }

    int32_t prepare(uint64_t id, const UrFeedGame& in) {
        if (id >= items_.size()) return fail(UR_FEED_ERR_ARG, "item out of range");
        auto g = std::make_shared<Game>();
        auto take = [](const void* p, uint64_t n, std::vector<uint8_t>& v) {
            const auto* b = static_cast<const uint8_t*>(p);
            v.assign(b, b + n);
        };
        if (!in.game_info || in.game_info_len < sizeof(UrGameInfoMsg)) return fail(UR_FEED_ERR_ARG, "game info missing");
        take(in.game_info, in.game_info_len, g->gi[SELF]);
        if (c_.flags & UR_FEED_ENEMY) {
            if (!in.enemy_game_info || in.enemy_game_info_len < sizeof(UrGameInfoMsg)) return fail(UR_FEED_ERR_ARG, "enemy game info missing");
            take(in.enemy_game_info, in.enemy_game_info_len, g->gi[ENEMY]);
        }
        const auto* gi = reinterpret_cast<const UrGameInfoMsg*>(g->gi[SELF].data());
        g->w = gi->width_tiles;
        g->h = gi->height_tiles;
        if (in.pre) {
            const UrMapPre& p = *in.pre;
            if ((p.n_base && !p.base_locs) || (p.n_chokes && !p.chokes) || (p.n_walls && !p.wall_candidates) || (p.n_resources && !p.resources))
                return fail(UR_FEED_ERR_ARG, "map precompute arrays missing");
            g->has_pre = true;
            g->base.assign(p.base_locs, p.base_locs + p.n_base);
            g->chokes.assign(p.chokes, p.chokes + p.n_chokes);
            g->walls.assign(p.wall_candidates, p.wall_candidates + p.n_walls);
            g->res.assign(p.resources, p.resources + p.n_resources);
        }
        g->family = in.map_family;
        g->cutoff = in.cutoff_frame;
        g->first_step = in.first_step;
        g->loss_mask = in.loss_mask;
        g->source = in.source;
        g->race_masked = in.race_masked != 0;
        g->bc_excluded = in.bc_excluded != 0;
        if (in.invalid > UR_FEED_INVALID_YES) return fail(UR_FEED_ERR_ARG, "bad invalid state");
        g->invalid = in.invalid;
        g->unknown_all = in.unknown_all != 0;
        if (in.sym > (UR_SYM_FLIP_X | UR_SYM_FLIP_Y)) return fail(UR_FEED_ERR_ARG, "bad symmetry");
        g->sym = in.sym;
        g->unknown_threshold = in.unknown_threshold;
        g->unknown_key = in.unknown_key;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (finished_[id]) return 0;
            if (invalid_[id] == UR_FEED_INVALID_UNKNOWN && g->invalid != UR_FEED_INVALID_UNKNOWN) invalid_[id] = g->invalid;
            games_[id] = g;
            if (needs_prepass(id) && !queued_[id] && c_.prepass_threads > 0) {
                queued_[id] = 1;
                queue_.push_back(id);
            }
        }
        cv_.notify_all();
        return 0;
    }

    int32_t next(uint32_t* out, uint32_t timeout_ms) {
        if (!started_) return fail(UR_FEED_ERR_STATE, "feed not started");
        auto t0 = Clock::now();
        std::unique_lock<std::mutex> g(mu_);
        Buffer& b = buf_[take_];
        if (b.state == BufState::Held) return fail(UR_FEED_ERR_STATE, "every buffer is held: release a chunk before the next");
        bool ok = cv_.wait_for(g, std::chrono::milliseconds(timeout_ms), [&] { return b.state == BufState::Ready || failed_; });
        consumer_wait_ns_ += ns_since(t0);
        if (!ok) return UR_FEED_WAIT;
        if (b.state != BufState::Ready) return fail(fail_code_, fail_what_);
        if (b.status != 0) {
            if (b.status < 0) return fail(b.status, b.err);
            return UR_FEED_END;
        }
        b.state = BufState::Held;
        pos_ = b.pos;
        if (out) *out = take_;
        take_ = (take_ + 1) % static_cast<uint32_t>(buf_.size());
        ++chunks_;
        return 0;
    }

    int32_t release(uint32_t i) {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (i >= buf_.size() || buf_[i].state != BufState::Held) return fail(UR_FEED_ERR_STATE, "buffer not held");
            Buffer& b = buf_[i];
            b.state = BufState::Free;
            b.chunk += buf_.size();
            b.done = 0;
            b.valid = 0;
            b.status = 0;
            b.n_static.assign(c_.lanes, 0);
        }
        cv_.notify_all();
        return 0;
    }

    int32_t position(uint64_t* out, uint32_t n) {
        std::lock_guard<std::mutex> g(mu_);
        if (!out || n != pos_.size()) return fail(UR_FEED_ERR_ARG, "position size");
        std::copy(pos_.begin(), pos_.end(), out);
        return 0;
    }

    int32_t validity(uint64_t id, UrLabelValidity* out) {
        std::lock_guard<std::mutex> g(mu_);
        if (id >= items_.size()) return fail(UR_FEED_ERR_ARG, "item out of range");
        if (out) *out = validity_[id];
        return invalid_[id];
    }

    int32_t counts(uint64_t id, UrLabelCounts* record, UrLabelCounts* teacher) {
        std::lock_guard<std::mutex> g(mu_);
        if (id >= items_.size()) return fail(UR_FEED_ERR_ARG, "item out of range");
        const uint8_t k = counts_known_[id];
        if (record) *record = (k & 1) ? counts_[id] : UrLabelCounts{};
        if (teacher) *teacher = (k & 2) ? tcounts_[id] : UrLabelCounts{};
        return k;
    }

    void stats(UrFeedStats* s) {
        std::lock_guard<std::mutex> g(mu_);
        s->chunks = chunks_;
        s->rows = rows_.load();
        s->items = items_started_.load();
        s->prepass_items = prepass_items_.load();
        s->prepass_steps = prepass_steps_.load();
        s->catch_up_steps = catch_up_steps_.load();
        s->lane_game_wait_ns = lane_game_wait_ns_.load();
        s->lane_buffer_wait_ns = lane_buffer_wait_ns_.load();
        s->consumer_wait_ns = consumer_wait_ns_;
        s->read_retries = read_retries_.load();
    }

    void open_files(uint64_t* now, uint64_t* peak) const {
        *now = open_files_.now.load();
        *peak = open_files_.peak.load();
    }

private:
    void keep_counts(uint64_t id, const Pass& p) {
        counts_[id] = p.counts();
        const UrLabelCounts* t = p.teacher_counts();
        if (t) tcounts_[id] = *t;
        counts_known_[id] = uint8_t(1 | (t ? 2 : 0));
    }

    void normalize(LaneState& ln) {
        while (ln.cursor < ln.items.size() && ln.step >= items_[ln.items[ln.cursor]].n_steps) {
            ++ln.cursor;
            ln.step = 0;
        }
    }

    std::vector<uint64_t> snapshot() {
        std::vector<uint64_t> p(1 + 2 * c_.lanes);
        p[0] = chunk0_;
        for (uint32_t l = 0; l < c_.lanes; ++l) {
            p[1 + 2 * l] = lanes_[l].cursor;
            p[2 + 2 * l] = lanes_[l].step;
        }
        return p;
    }

    bool needs_prepass(uint64_t id) const {
        if (!(c_.flags & UR_FEED_PREPASS) || invalid_[id] != UR_FEED_INVALID_UNKNOWN) return false;
        const auto& g = games_[id];
        return g && !g->bc_excluded;
    }

    std::unique_ptr<Worker> make_worker(bool enemy) {
        auto w = std::make_unique<Worker>();
        for (int v = 0; v < (enemy ? 2 : 1); ++v)
            if (ur_feat_new(tables_.c_str(), &w->fe[v]) != UR_FEAT_OK) throw Fail{UR_FEED_ERR_ARG, "cannot load feature tables"};
        for (auto& s : w->scratch) s.alloc(dims_, c_.n_cap);
        if (enemy) w->enemy.alloc(dims_, c_.n_cap);
        w->aug.alloc(dims_, c_.n_cap);
        w->files = std::make_unique<Files>(files_, c_.read_tries, c_.retry_ms, read_retries_, stop_, open_files_);
        return w;
    }

    UrLabelValidity run_prepass(Worker& w, uint64_t id, std::shared_ptr<const Game> g) {
        const Item& it = items_[id];
        Pass p(w, it, std::move(g), c_.step_frames, false, tile_ops_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            keep_counts(id, p);
        }
        for (uint32_t s = 0; s < it.n_steps; ++s) p.step(s, nullptr, nullptr, nullptr, 0, nullptr, nullptr);
        prepass_items_ += 1;
        prepass_steps_ += it.n_steps;
        return p.validity();
    }

    void store_prepass(uint64_t id, const UrLabelValidity& v) {
        {
            std::lock_guard<std::mutex> g(mu_);
            validity_[id] = v;
            invalid_[id] = v.bc_excluded ? UR_FEED_INVALID_YES : UR_FEED_INVALID_NO;
        }
        cv_.notify_all();
    }

    void prepass_main() {
        std::unique_ptr<Worker> w;
        for (;;) {
            uint64_t id;
            std::shared_ptr<const Game> g;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || failed_ || !queue_.empty(); });
                if (stop_ || failed_) return;
                id = queue_.front();
                queue_.pop_front();
                if (invalid_[id] != UR_FEED_INVALID_UNKNOWN || !games_[id]) continue;
                g = games_[id];
            }
            try {
                if (!w) w = make_worker(false);
                store_prepass(id, run_prepass(*w, id, g));
            } catch (const Fail& f) {
                set_failure(f.code, f.what);
                return;
            } catch (const std::exception& e) {
                set_failure(UR_FEED_ERR_INTERNAL, e.what());
                return;
            }
        }
    }

    void set_failure(int32_t code, const std::string& what) {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (!failed_) {
                failed_ = true;
                fail_code_ = code;
                fail_what_ = what;
                for (Buffer& b : buf_) {
                    if (b.state == BufState::Free) {
                        b.status = code;
                        b.err = what;
                        b.state = BufState::Ready;
                    }
                }
            }
        }
        cv_.notify_all();
    }

    std::shared_ptr<const Game> wait_game(Worker& w, uint64_t id, bool& stopped) {
        auto t0 = Clock::now();
        std::shared_ptr<const Game> g;
        bool inline_prepass = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] {
                if (stop_ || failed_) return true;
                if (!games_[id]) return false;
                if (!needs_prepass(id)) return true;
                if (c_.prepass_threads == 0) return true;
                return false;
            });
            if (stop_ || failed_) {
                stopped = true;
                return nullptr;
            }
            g = games_[id];
            inline_prepass = needs_prepass(id);
        }
        if (inline_prepass) store_prepass(id, run_prepass(w, id, g));
        lane_game_wait_ns_ += ns_since(t0);
        return g;
    }

    void finish_item(uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        finished_[id] = 1;
        games_[id].reset();
    }

    UrFeatObs row_obs(uint8_t* p, uint32_t base, uint64_t r) const {
        auto at = [&](uint32_t i) { return p + c_.offset[base + i] + r * c_.row_bytes[base + i]; };
        UrFeatObs o{};
        o.entity_cat = reinterpret_cast<int32_t*>(at(0));
        o.entity_cont = reinterpret_cast<float*>(at(1));
        o.entity_mask = at(2);
        o.entity_cell = reinterpret_cast<int32_t*>(at(3));
        o.entity_pos = reinterpret_cast<float*>(at(4));
        o.spatial = reinterpret_cast<float*>(at(5));
        o.scalar = reinterpret_cast<float*>(at(6));
        o.scalar_cat = reinterpret_cast<int32_t*>(at(7));
        o.type_mask = at(8);
        o.unit_cap = at(9);
        o.loc_class_mask = at(10);
        o.entity_id = reinterpret_cast<uint32_t*>(at(11));
        o.is_building = at(12);
        o.n_cap = c_.n_cap;
        return o;
    }

    void augment_row(Worker& w, const UrFeatObs& src, UrFeatObs& so, UrFeatObs* eo, UrLabelHost& h, UrLabelHost& bh, uint8_t sym) const {
        if (compact()) {
            so.spatial = w.aug.spatial.data();
            so.loc_class_mask = w.aug.loc.data();
        }
        int32_t r = ur_feat_augment(w.fe[SELF], &src, &so, sym);
        if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, "augment " + std::to_string(r)};
        if (eo) {
            r = ur_feat_augment(w.fe[ENEMY], eo, eo, sym);
            if (r != UR_FEAT_OK) throw Fail{UR_FEED_ERR_FEAT, "enemy augment " + std::to_string(r)};
        }
        for (UrLabelHost* x : {&h, &bh}) {
            if (x->target_loc >= 0) {
                int32_t t = ur_feat_augment_loc(w.fe[SELF], x->action, x->target_loc, so.map_w, so.map_h, sym);
                x->target_loc = t >= 0 ? t : -1;
            }
        }
    }

    void clear_row(uint8_t* p, uint64_t r) const {
        for (uint32_t f = UR_FEED_F_ROWS; f < UR_FEED_FIELDS; ++f)
            if (present(f)) std::memset(p + c_.offset[f] + r * c_.row_bytes[f], 0, c_.row_bytes[f]);
        reinterpret_cast<UrFeedRow*>(p + c_.offset[UR_FEED_F_ROWS])[r].static_slot = UR_FEED_NO_STATIC;
    }

    bool compact() const { return (c_.flags & UR_FEED_COMPACT) != 0; }

    bool present(uint32_t f) const {
        if (f == UR_FEED_F_BC_LABEL) return true;
        if (f >= UR_FEED_F_MAP_BITS) return compact() && f != UR_FEED_F_STATIC;
        if (f == UR_FEED_F_PRIVILEGED) return (c_.flags & UR_FEED_PRIVILEGED) != 0;
        if (f >= UR_FEED_F_ENEMY) return (c_.flags & UR_FEED_ENEMY) != 0;
        if (compact() && (f == UR_FEED_F_SELF + UR_FEED_OBS_SPATIAL || f == UR_FEED_F_SELF + UR_FEED_OBS_LOC)) return false;
        return true;
    }

    struct Current {
        uint64_t id = UINT64_MAX;
        std::shared_ptr<const Game> game;
        std::unique_ptr<Pass> pass;
        bool excluded = false;
        bool invalid = false;
        std::vector<float> static_f32;
        std::vector<uint8_t> static_bits;
    };

    void pack_map(const UrFeatObs& so, uint8_t* p, uint64_t r, Current& cur) const {
        const float* sp = so.spatial;
        const size_t st_n = size_t(UR_FEED_STATIC_CHANNELS) * kCells;
        if (cur.static_f32.empty()) {
            cur.static_f32.resize(st_n);
            cur.static_bits.resize(size_t(UR_FEED_STATIC_CHANNELS) * kPlane);
            for (uint32_t k = 0; k < UR_FEED_STATIC_CHANNELS; ++k) {
                std::memcpy(cur.static_f32.data() + size_t(k) * kCells, sp + size_t(kStaticCh[k]) * kCells, size_t(kCells) * 4);
                pack_bits(sp + size_t(kStaticCh[k]) * kCells, kCells, cur.static_bits.data() + size_t(k) * kPlane, "static map channel");
            }
        } else {
            for (uint32_t k = 0; k < UR_FEED_STATIC_CHANNELS; ++k)
                if (std::memcmp(cur.static_f32.data() + size_t(k) * kCells, sp + size_t(kStaticCh[k]) * kCells, size_t(kCells) * 4) != 0)
                    throw Fail{UR_FEED_ERR_FEAT, "static map channel " + std::to_string(kStaticCh[k]) + " changed within a game"};
        }
        uint8_t* bits = p + c_.offset[UR_FEED_F_MAP_BITS] + r * c_.row_bytes[UR_FEED_F_MAP_BITS];
        for (uint32_t k = 0; k < UR_FEED_BIT_CHANNELS; ++k) pack_bits(sp + size_t(kBitCh[k]) * kCells, kCells, bits + size_t(k) * kPlane, "map bit channel");
        uint8_t* cnt = p + c_.offset[UR_FEED_F_MAP_COUNT] + r * c_.row_bytes[UR_FEED_F_MAP_COUNT];
        for (uint32_t k = 0; k < UR_FEED_COUNT_CHANNELS; ++k) pack_counts(sp + size_t(kCountCh[k]) * kCells, cnt + size_t(k) * kCells);
        std::memcpy(p + c_.offset[UR_FEED_F_MAP_AGE] + r * c_.row_bytes[UR_FEED_F_MAP_AGE], sp + size_t(kAgeCh) * kCells, size_t(kCells) * 4);
        uint8_t* loc = p + c_.offset[UR_FEED_F_LOC_BITS] + r * c_.row_bytes[UR_FEED_F_LOC_BITS];
        for (uint32_t k = 0; k < UR_FEAT_LOC_CLASSES; ++k)
            pack_bits(so.loc_class_mask + size_t(k) * kCells, kCells, loc + size_t(k) * kPlane, "location class mask");
    }

    void compact_static(Buffer& b) const {
        uint8_t* base = b.p + c_.offset[UR_FEED_F_STATIC];
        const uint64_t sb = c_.row_bytes[UR_FEED_F_STATIC];
        auto* rows = reinterpret_cast<UrFeedRow*>(b.p + c_.offset[UR_FEED_F_ROWS]);
        uint32_t at = 0;
        for (uint32_t l = 0; l < c_.lanes; ++l) {
            const uint32_t from = l * c_.steps, n = b.n_static[l];
            if (n && at != from) std::memmove(base + uint64_t(at) * sb, base + uint64_t(from) * sb, uint64_t(n) * sb);
            for (uint32_t t = 0; t < c_.steps; ++t) {
                UrFeedRow& row = rows[uint64_t(l) * c_.steps + t];
                if (row.static_slot != UR_FEED_NO_STATIC) row.static_slot = row.static_slot - from + at;
            }
            at += n;
        }
        reinterpret_cast<UrFeedHead*>(b.p + c_.offset[UR_FEED_F_HEAD])->n_static = at;
    }


    uint32_t fill(Worker& w, uint32_t l, uint8_t* p, Current& cur, bool& stopped, uint32_t& n_static) {
        LaneState& ln = lanes_[l];
        const bool enemy = (c_.flags & UR_FEED_ENEMY) != 0;
        const bool priv = (c_.flags & UR_FEED_PRIVILEGED) != 0;
        auto* rows = reinterpret_cast<UrFeedRow*>(p + c_.offset[UR_FEED_F_ROWS]);
        auto* hosts = reinterpret_cast<UrLabelHost*>(p + c_.offset[UR_FEED_F_LABEL]);
        auto* bc_hosts = reinterpret_cast<UrLabelHost*>(p + c_.offset[UR_FEED_F_BC_LABEL]);
        uint32_t valid = 0;
        uint64_t static_item = UINT64_MAX;
        n_static = 0;
        for (uint32_t t = 0; t < c_.steps; ++t) {
            const uint64_t r = uint64_t(l) * c_.steps + t;
            uint64_t before = ln.cursor;
            normalize(ln);
            for (uint64_t j = before; j < ln.cursor && j < ln.items.size(); ++j)
                if (ln.items[j] != cur.id) finish_item(ln.items[j]);
            if (ln.cursor >= ln.items.size()) {
                if (cur.pass) {
                    finish_item(cur.id);
                    cur = Current{};
                }
                clear_row(p, r);
                continue;
            }
            const uint64_t id = ln.items[ln.cursor];
            if (cur.id != id) {
                if (cur.pass) finish_item(cur.id);
                cur = Current{};
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    pub_cursor_[l] = ln.cursor;
                }
                cv_.notify_all();
                cur.game = wait_game(w, id, stopped);
                if (stopped) return valid;
                cur.id = id;
                cur.pass = std::make_unique<Pass>(w, items_[id], cur.game, c_.step_frames, enemy, tile_ops_);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    cur.invalid = invalid_[id] == UR_FEED_INVALID_YES;
                    keep_counts(id, *cur.pass);
                }
                cur.excluded = cur.game->bc_excluded || cur.invalid;
                items_started_ += 1;
                for (uint32_t s = 0; s < ln.step; ++s) cur.pass->step(s, nullptr, nullptr, nullptr, 0, nullptr, nullptr);
                catch_up_steps_ += ln.step;
            }
            const uint32_t s = ln.step;
            UrFeatObs so = row_obs(p, UR_FEED_F_SELF, r);
            if (compact()) {
                ObsBuf& sc = w.scratch[s % kRing];
                so.spatial = sc.spatial.data();
                so.loc_class_mask = sc.loc.data();
            }
            const uint8_t sym = cur.game->sym;
            UrFeatObs* step_out = sym ? &w.scratch[s % kRing].rec : &so;
            UrFeatObs eo{};
            if (enemy) eo = row_obs(p, UR_FEED_F_ENEMY, r);
            float* pv = priv ? reinterpret_cast<float*>(p + c_.offset[UR_FEED_F_PRIVILEGED] + r * c_.row_bytes[UR_FEED_F_PRIVILEGED]) : nullptr;
            uint32_t src = 0, bc_src = 0;
            bool unk = false;
            cur.pass->step(s, step_out, enemy ? &eo : nullptr, pv, dims_.privileged, &hosts[r], &src, &unk, &bc_hosts[r], &bc_src);
            if (sym) augment_row(w, *step_out, so, enemy ? &eo : nullptr, hosts[r], bc_hosts[r], sym);
            UrFeedRow& row = rows[r];
            row = UrFeedRow{};
            row.item = id;
            row.step = s;
            row.frame = so.frame;
            row.obs_step = src;
            row.bc_obs_step = bc_src;
            const bool train = s >= cur.game->first_step;
            row.flags = UR_FEED_ROW_VALID | (s == 0 ? UR_FEED_ROW_START : 0u) | (train ? UR_FEED_ROW_TRAIN : 0u) |
                        (cur.game->bc_excluded ? UR_FEED_ROW_BC_EXCLUDED : 0u) | (cur.invalid ? UR_FEED_ROW_INVALID_RATIO : 0u) |
                        (unk ? UR_FEED_ROW_ACTION_UNKNOWN : 0u);
            row.loss_mask = cur.game->loss_mask;
            row.source = cur.game->source;
            row.n_self = so.n;
            row.n_enemy = enemy ? eo.n : 0;
            row.map_w = so.map_w;
            row.map_h = so.map_h;
            row.bc_weight = cur.excluded || !train ? 0 : bc_hosts[r].weight;
            row.last_action_unknown = so.last_action_unknown;
            row.enemy_last_action_unknown = enemy ? eo.last_action_unknown : 0;
            row.sym = sym;
            row.static_slot = UR_FEED_NO_STATIC;
            if (compact()) {
                pack_map(so, p, r, cur);
                if (static_item != id) {
                    const uint64_t sb = c_.row_bytes[UR_FEED_F_STATIC];
                    std::memcpy(p + c_.offset[UR_FEED_F_STATIC] + (uint64_t(l) * c_.steps + n_static) * sb, cur.static_bits.data(), sb);
                    static_item = id;
                    ++n_static;
                }
                row.static_slot = l * c_.steps + n_static - 1;
            }
            ++ln.step;
            ++valid;
        }
        rows_ += valid;
        return valid;
    }

    void lane_main(uint32_t l) {
        std::unique_ptr<Worker> w;
        Current cur;
        uint64_t k = chunk0_ + 0;
        try {
            w = make_worker((c_.flags & UR_FEED_ENEMY) != 0);
        } catch (const Fail& f) {
            set_failure(f.code, f.what);
            return;
        }
        for (;; ++k) {
            Buffer* b = nullptr;
            {
                auto t0 = Clock::now();
                std::unique_lock<std::mutex> lk(mu_);
                Buffer& bb = buf_[(k - chunk0_) % buf_.size()];
                cv_.wait(lk, [&] { return stop_ || failed_ || (bb.state == BufState::Free && bb.chunk == k); });
                lane_buffer_wait_ns_ += ns_since(t0);
                if (stop_ || failed_ || (end_ != UINT64_MAX && k > end_)) return;
                b = &bb;
            }
            uint32_t valid = 0, n_static = 0;
            bool stopped = false;
            try {
                valid = fill(*w, l, b->p, cur, stopped, n_static);
            } catch (const Fail& f) {
                set_failure(f.code, f.what);
                return;
            } catch (const std::exception& e) {
                set_failure(UR_FEED_ERR_INTERNAL, e.what());
                return;
            }
            if (stopped) return;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (failed_) return;
                if (b->pos.size() != 1 + 2 * c_.lanes) b->pos.assign(1 + 2 * c_.lanes, 0);
                b->pos[1 + 2 * l] = lanes_[l].cursor;
                b->pos[2 + 2 * l] = lanes_[l].step;
                normalize_pos(b->pos, l);
                b->valid += valid;
                b->n_static[l] = n_static;
                if (++b->done == c_.lanes) {
                    b->pos[0] = k + 1;
                    auto* head = reinterpret_cast<UrFeedHead*>(b->p + c_.offset[UR_FEED_F_HEAD]);
                    *head = UrFeedHead{};
                    head->chunk = k;
                    head->lanes = c_.lanes;
                    head->steps = c_.steps;
                    head->valid_rows = b->valid;
                    if (compact()) compact_static(*b);
                    b->status = b->valid ? 0 : UR_FEED_END;
                    if (!b->valid && end_ == UINT64_MAX) end_ = k;
                    b->state = BufState::Ready;
                }
            }
            cv_.notify_all();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (end_ != UINT64_MAX && k >= end_) return;
            }
        }
    }

    void normalize_pos(std::vector<uint64_t>& pos, uint32_t l) {
        uint64_t c = pos[1 + 2 * l];
        uint64_t s = pos[2 + 2 * l];
        const auto& ids = lanes_[l].items;
        while (c < ids.size() && s >= items_[ids[c]].n_steps) {
            ++c;
            s = 0;
        }
        pos[1 + 2 * l] = c;
        pos[2 + 2 * l] = s;
    }

    std::string tables_;
    UrFeedConfig c_;
    UrFeatDims dims_{};
    std::vector<uint8_t> tile_ops_;
    std::vector<std::filesystem::path> files_;
    std::vector<Item> items_;
    std::vector<LaneState> lanes_;
    std::vector<std::shared_ptr<const Game>> games_;
    std::vector<uint8_t> finished_, invalid_, queued_;
    std::vector<UrLabelValidity> validity_;
    std::vector<UrLabelCounts> counts_, tcounts_;
    std::vector<uint8_t> counts_known_;
    std::deque<uint64_t> queue_;
    std::vector<Buffer> buf_;
    std::vector<std::thread> threads_;
    std::vector<uint64_t> pos_;
    std::vector<uint64_t> pub_cursor_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t chunk0_ = 0;
    uint64_t end_ = UINT64_MAX;
    uint32_t take_ = 0;
    bool started_ = false;
    std::atomic<bool> stop_{false};
    bool failed_ = false;
    int32_t fail_code_ = 0;
    std::string fail_what_;
    uint64_t chunks_ = 0;
    uint64_t consumer_wait_ns_ = 0;
    std::atomic<uint64_t> rows_{0}, items_started_{0}, prepass_items_{0}, prepass_steps_{0}, catch_up_steps_{0}, lane_game_wait_ns_{0},
        lane_buffer_wait_ns_{0}, read_retries_{0};
    ur::OpenCount open_files_;
};

const UrLayoutEntry kFeedLayouts[] = {
    UR_LAYOUT(UrFeedHead, chunk), UR_LAYOUT(UrFeedHead, lanes), UR_LAYOUT(UrFeedHead, steps), UR_LAYOUT(UrFeedHead, valid_rows), UR_LAYOUT(UrFeedHead, n_static),
    UR_LAYOUT(UrFeedRow, item), UR_LAYOUT(UrFeedRow, step), UR_LAYOUT(UrFeedRow, frame), UR_LAYOUT(UrFeedRow, obs_step), UR_LAYOUT(UrFeedRow, flags), UR_LAYOUT(UrFeedRow, loss_mask), UR_LAYOUT(UrFeedRow, n_self), UR_LAYOUT(UrFeedRow, n_enemy), UR_LAYOUT(UrFeedRow, source), UR_LAYOUT(UrFeedRow, map_w), UR_LAYOUT(UrFeedRow, map_h), UR_LAYOUT(UrFeedRow, bc_weight), UR_LAYOUT(UrFeedRow, last_action_unknown), UR_LAYOUT(UrFeedRow, enemy_last_action_unknown), UR_LAYOUT(UrFeedRow, sym), UR_LAYOUT(UrFeedRow, static_slot), UR_LAYOUT(UrFeedRow, bc_obs_step),
    UR_LAYOUT(UrFeedConfig, lanes), UR_LAYOUT(UrFeedConfig, steps), UR_LAYOUT(UrFeedConfig, step_frames), UR_LAYOUT(UrFeedConfig, n_buffers), UR_LAYOUT(UrFeedConfig, prepass_threads), UR_LAYOUT(UrFeedConfig, ahead), UR_LAYOUT(UrFeedConfig, flags), UR_LAYOUT(UrFeedConfig, n_cap), UR_LAYOUT(UrFeedConfig, read_tries), UR_LAYOUT(UrFeedConfig, retry_ms), UR_LAYOUT(UrFeedConfig, buffer_bytes), UR_LAYOUT(UrFeedConfig, offset), UR_LAYOUT(UrFeedConfig, row_bytes),
    UR_LAYOUT(UrFeedItem, id), UR_LAYOUT(UrFeedItem, cmd_off), UR_LAYOUT(UrFeedItem, cmd_len), UR_LAYOUT(UrFeedItem, event_off), UR_LAYOUT(UrFeedItem, event_len), UR_LAYOUT(UrFeedItem, bundle_at), UR_LAYOUT(UrFeedItem, teacher_off), UR_LAYOUT(UrFeedItem, teacher_len), UR_LAYOUT(UrFeedItem, record_off), UR_LAYOUT(UrFeedItem, record_len), UR_LAYOUT(UrFeedItem, lane), UR_LAYOUT(UrFeedItem, grid_file), UR_LAYOUT(UrFeedItem, mid_file), UR_LAYOUT(UrFeedItem, cmd_file), UR_LAYOUT(UrFeedItem, event_file), UR_LAYOUT(UrFeedItem, teacher_file), UR_LAYOUT(UrFeedItem, record_file), UR_LAYOUT(UrFeedItem, n_grid), UR_LAYOUT(UrFeedItem, n_steps), UR_LAYOUT(UrFeedItem, n_bundles),
    UR_LAYOUT(UrFeedGame, game_info), UR_LAYOUT(UrFeedGame, game_info_len), UR_LAYOUT(UrFeedGame, enemy_game_info), UR_LAYOUT(UrFeedGame, enemy_game_info_len), UR_LAYOUT(UrFeedGame, pre), UR_LAYOUT(UrFeedGame, map_family), UR_LAYOUT(UrFeedGame, cutoff_frame), UR_LAYOUT(UrFeedGame, first_step), UR_LAYOUT(UrFeedGame, loss_mask), UR_LAYOUT(UrFeedGame, source), UR_LAYOUT(UrFeedGame, race_masked), UR_LAYOUT(UrFeedGame, bc_excluded), UR_LAYOUT(UrFeedGame, invalid), UR_LAYOUT(UrFeedGame, unknown_all), UR_LAYOUT(UrFeedGame, sym), UR_LAYOUT(UrFeedGame, reserved), UR_LAYOUT(UrFeedGame, unknown_threshold), UR_LAYOUT(UrFeedGame, unknown_key),
    UR_LAYOUT(UrFeedStats, chunks), UR_LAYOUT(UrFeedStats, rows), UR_LAYOUT(UrFeedStats, items), UR_LAYOUT(UrFeedStats, prepass_items), UR_LAYOUT(UrFeedStats, prepass_steps), UR_LAYOUT(UrFeedStats, catch_up_steps), UR_LAYOUT(UrFeedStats, lane_game_wait_ns), UR_LAYOUT(UrFeedStats, lane_buffer_wait_ns), UR_LAYOUT(UrFeedStats, consumer_wait_ns), UR_LAYOUT(UrFeedStats, read_retries),
    UR_LAYOUT(UrFeedMapSpec, static_channels), UR_LAYOUT(UrFeedMapSpec, bit_channels), UR_LAYOUT(UrFeedMapSpec, count_channels), UR_LAYOUT(UrFeedMapSpec, age_channel), UR_LAYOUT(UrFeedMapSpec, reserved), UR_LAYOUT(UrFeedMapSpec, count_table),
};

template <class F>
int32_t guard(F f) {
    try {
        return f();
    } catch (const Fail& e) {
        return fail(e.code, e.what);
    } catch (const std::exception& e) {
        return fail(UR_FEED_ERR_INTERNAL, e.what());
    } catch (...) {
        return fail(UR_FEED_ERR_INTERNAL, "unknown exception");
    }
}

Feed* as(void* h) { return static_cast<Feed*>(h); }

}

extern "C" {

UR_API int32_t ur_feed_last_error(char* out, uint64_t cap) {
    if (!out || cap == 0) return static_cast<int32_t>(g_err.size());
    size_t n = std::min<size_t>(g_err.size(), static_cast<size_t>(cap - 1));
    std::memcpy(out, g_err.data(), n);
    out[n] = 0;
    return static_cast<int32_t>(n);
}

UR_API void* ur_feed_new(const char* tables_dir, const UrFeedConfig* cfg, void* const* buffers, const uint8_t* tile_ops, uint32_t n_tile_ops) {
    try {
        if (!tables_dir || !cfg || !buffers || (n_tile_ops && !tile_ops)) {
            fail(UR_FEED_ERR_ARG, "bad feed arguments");
            return nullptr;
        }
        const UrFeedConfig& c = *cfg;
        if (c.lanes == 0 || c.steps == 0 || c.step_frames == 0 || c.step_frames % 2 != 0 || c.n_buffers < 2 || c.n_cap == 0 ||
            uint64_t(c.steps) * (c.n_buffers - 1) < kRing) {
            fail(UR_FEED_ERR_ARG, "bad feed config (lanes, steps, even step length, 2+ buffers, steps x (buffers - 1) >= 5)");
            return nullptr;
        }
        std::vector<uint8_t*> bufs;
        for (uint32_t i = 0; i < c.n_buffers; ++i) {
            if (!buffers[i] || reinterpret_cast<uintptr_t>(buffers[i]) % UR_FEED_ALIGN) {
                fail(UR_FEED_ERR_ARG, "buffer missing or not 64-byte aligned");
                return nullptr;
            }
            bufs.push_back(static_cast<uint8_t*>(buffers[i]));
        }
        std::vector<uint8_t> ops(tile_ops, tile_ops + n_tile_ops);
        return new Feed(tables_dir, c, std::move(bufs), std::move(ops));
    } catch (const Fail& e) {
        fail(e.code, e.what);
        return nullptr;
    } catch (const std::exception& e) {
        fail(UR_FEED_ERR_INTERNAL, e.what());
        return nullptr;
    }
}

UR_API int32_t ur_feed_add_file(void* h, const char* path) {
    return guard([&] { return h && path ? as(h)->add_file(path) : fail(UR_FEED_ERR_ARG, "bad arguments"); });
}

UR_API int32_t ur_feed_add_items(void* h, const UrFeedItem* items, uint64_t n, const uint64_t* bundles, uint64_t n_bundle_words) {
    return guard([&] {
        return h && (items || !n) && (bundles || !n_bundle_words) ? as(h)->add_items(items, n, bundles, n_bundle_words) : fail(UR_FEED_ERR_ARG, "bad arguments");
    });
}

UR_API int32_t ur_feed_seek(void* h, const uint64_t* pos, uint32_t n) {
    return guard([&] { return h ? as(h)->seek(pos, n) : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_start(void* h) {
    return guard([&] { return h ? as(h)->start() : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_wanted(void* h, uint64_t* out, uint32_t cap) {
    return guard([&] { return h ? as(h)->wanted(out, cap) : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_prepare(void* h, uint64_t item, const UrFeedGame* game) {
    return guard([&] { return h && game ? as(h)->prepare(item, *game) : fail(UR_FEED_ERR_ARG, "bad arguments"); });
}

UR_API int32_t ur_feed_next(void* h, uint32_t* buffer, uint32_t timeout_ms) {
    return guard([&] { return h ? as(h)->next(buffer, timeout_ms) : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_release(void* h, uint32_t buffer) {
    return guard([&] { return h ? as(h)->release(buffer) : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_position(void* h, uint64_t* out, uint32_t n) {
    return guard([&] { return h ? as(h)->position(out, n) : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_validity(void* h, uint64_t item, UrLabelValidity* out) {
    return guard([&] { return h ? as(h)->validity(item, out) : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_counts(void* h, uint64_t item, UrLabelCounts* record, UrLabelCounts* teacher) {
    return guard([&] { return h ? as(h)->counts(item, record, teacher) : fail(UR_FEED_ERR_ARG, "no feed"); });
}

UR_API int32_t ur_feed_stats(void* h, UrFeedStats* out) {
    return guard([&] {
        if (!h || !out) return fail(UR_FEED_ERR_ARG, "bad arguments");
        as(h)->stats(out);
        return 0;
    });
}

UR_API int32_t ur_feed_open_files(void* h, uint64_t* now, uint64_t* peak) {
    return guard([&] {
        if (!h || !now || !peak) return fail(UR_FEED_ERR_ARG, "bad arguments");
        as(h)->open_files(now, peak);
        return 0;
    });
}

UR_API void ur_feed_free(void* h) { delete as(h); }

UR_API int32_t ur_feed_map_spec(UrFeedMapSpec* out) {
    if (!out) return fail(UR_FEED_ERR_ARG, "bad arguments");
    *out = UrFeedMapSpec{};
    std::copy(std::begin(kStaticCh), std::end(kStaticCh), out->static_channels);
    std::copy(std::begin(kBitCh), std::end(kBitCh), out->bit_channels);
    std::copy(std::begin(kCountCh), std::end(kCountCh), out->count_channels);
    out->age_channel = kAgeCh;
    std::copy(std::begin(count_table().v), std::end(count_table().v), out->count_table);
    return 0;
}

UR_API int32_t ur_feed_map_summary(const uint8_t* bits, const uint8_t* count, const float* age, const uint8_t* statics, uint32_t n_static, const uint32_t* slot,
                                   const uint32_t* rows, uint64_t n, uint32_t blocks, uint32_t threads, float* out) {
    return guard([&] {
        if (n == 0) return 0;
        if (!bits || !count || !age || !slot || !rows || !out || (n_static && !statics) || (blocks != 4 && blocks != 8 && blocks != 16))
            return fail(UR_FEED_ERR_ARG, "map summary: bad arguments");
        for (uint64_t i = 0; i < n; ++i)
            if (slot[i] != UR_FEED_NO_STATIC && slot[i] >= n_static) return fail(UR_FEED_ERR_ARG, "map summary: static slot out of range");
        const uint32_t t = static_cast<uint32_t>(std::clamp<uint64_t>(threads, 1u, n));
        auto run = [&](uint32_t k) {
            for (uint64_t i = n * k / t; i < n * (k + 1) / t; ++i)
                summary_row(bits, count, age, slot[i] == UR_FEED_NO_STATIC ? nullptr : statics + size_t(slot[i]) * UR_FEED_STATIC_CHANNELS * kPlane, rows[i], blocks,
                            out + i * UR_FEAT_SPATIAL * blocks * blocks);
        };
        struct Pool {
            std::vector<std::thread> threads;
            ~Pool() {
                for (std::thread& th : threads) th.join();
            }
        } pool;
        pool.threads.reserve(t);
        for (uint32_t k = 1; k < t; ++k) pool.threads.emplace_back(run, k);
        run(0);
        return 0;
    });
}

UR_API uint32_t ur_feed_layout_count(void) { return static_cast<uint32_t>(sizeof(kFeedLayouts) / sizeof(kFeedLayouts[0])); }

UR_API int32_t ur_feed_layout_get(uint32_t index, UrLayoutEntry* out) {
    if (!out || index >= ur_feed_layout_count()) return UR_FEED_ERR_ARG;
    *out = kFeedLayouts[index];
    return 0;
}

}
