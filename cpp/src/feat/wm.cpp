#include "uranium/wm.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <queue>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "../layout.hpp"
#include "session.hpp"
#include "uranium/proto_codec.hpp"
#include "uranium/shard.hpp"

using namespace ur::feat;

struct UrWm {
    std::shared_ptr<const Tables> tables;
    UrFeat label_fe;
};

namespace {

thread_local std::string g_err;

struct Fail {
    int32_t code;
    std::string what;
};

int32_t fail(int32_t code, const std::string& e) {
    g_err = e;
    return code;
}

constexpr uint32_t kDist[UR_WM_DISTANCES] = {1, 8, 32};
constexpr uint32_t kSum[UR_WM_SUMMARIES] = {8, 32};
constexpr uint32_t kMaxDist = 32;
constexpr uint32_t kOppShift = 4;
constexpr int kStartFw = 4;
constexpr int kStartFh = 3;
constexpr int kStartNear = 4;

uint32_t self_scalar_size(const Tables& t) { return scalar_size(t) - static_cast<uint32_t>(t.actions.size()); }

struct Region {
    bool main = false, natural = false;
    int32_t mx = 0, my = 0, nx = 0, ny = 0;
};

struct ActTarget {
    uint8_t kind = 0;
    uint16_t action = 0;
    int32_t a = 0, b = 0;
    int32_t fw = 1, fh = 1;
};

enum TargetKind : uint8_t { kNone = 0, kTile = 1, kPixel = 2, kUnitPending = 3 };

struct Prev {
    std::unordered_map<uint32_t, uint8_t> self, opp;
    int arrive_self = 0, arrive_opp = 0;
    bool any = false;
};

bool is_loaded(const UrUnitRec& u) { return (u.flags & UR_FLAG_LOADED) != 0 || u.loaded_in >= 0; }

bool attack_frame(const UrUnitRec& u) { return (u.flags & (UR_FLAG_ATTACK_FRAME | UR_FLAG_STARTING_ATTACK)) != 0; }

int32_t attack_target(const UrUnitRec& u, bool unit_target) { return unit_target ? u.target : u.order_target; }

const UrUnitRec* find_unit(const std::vector<UrUnitRec>& units, int32_t id) {
    if (id < 0) return nullptr;
    auto it = std::lower_bound(units.begin(), units.end(), static_cast<uint32_t>(id), [](const UrUnitRec& u, uint32_t v) { return u.id < v; });
    return it != units.end() && it->id == static_cast<uint32_t>(id) ? &*it : nullptr;
}

bool sorted_ids(const std::vector<UrUnitRec>& units) {
    for (size_t i = 1; i < units.size(); ++i)
        if (units[i - 1].id >= units[i].id) return false;
    return true;
}

bool near(const Region& r, int32_t x, int32_t y) {
    auto in = [&](int32_t cx, int32_t cy) {
        int64_t dx = int64_t(x) - cx, dy = int64_t(y) - cy;
        return dx * dx + dy * dy <= int64_t(UR_WM_ARRIVE_RADIUS) * UR_WM_ARRIVE_RADIUS;
    };
    return (r.main && in(r.mx, r.my)) || (r.natural && in(r.nx, r.ny));
}

int32_t cell_of_tile(int32_t tx, int32_t ty) {
    return (ty / static_cast<int32_t>(UR_WM_COARSE_BLOCK)) * static_cast<int32_t>(UR_WM_MAP_BLOCKS) + tx / static_cast<int32_t>(UR_WM_COARSE_BLOCK);
}

uint8_t coarse_cell(const ActTarget& tg, int w, int h, uint32_t sym) {
    if (tg.kind == kTile) {
        int x = tg.a, y = tg.b;
        if (sym & UR_SYM_FLIP_X) x = w - x - tg.fw;
        if (sym & UR_SYM_FLIP_Y) y = h - y - tg.fh;
        x = std::clamp(x, 0, std::min(w, MAP) - 1);
        y = std::clamp(y, 0, std::min(h, MAP) - 1);
        return static_cast<uint8_t>(cell_of_tile(x, y));
    }
    if (tg.kind == kPixel) {
        float px = static_cast<float>(tg.a), py = static_cast<float>(tg.b);
        if (sym & UR_SYM_FLIP_X) px = static_cast<float>(w * 32) - px;
        if (sym & UR_SYM_FLIP_Y) py = static_cast<float>(h * 32) - py;
        int32_t c = cell_of_pixel(px, py, w, h);
        return static_cast<uint8_t>(cell_of_tile(c % MAP, c / MAP));
    }
    return static_cast<uint8_t>(UR_WM_COARSE_NONE);
}

std::vector<int64_t> ground_distance(const MapInfo& m, int sx, int sy) {
    const int w = m.width, h = m.height;
    std::vector<int64_t> d(static_cast<size_t>(w) * h, INT64_MAX);
    auto walk = [&](int x, int y) { return x >= 0 && y >= 0 && x < w && y < h && m.walkable[static_cast<size_t>(y) * MAP + x] != 0; };
    if (sx < 0 || sy < 0 || sx >= w || sy >= h) return d;
    using Node = std::tuple<int64_t, int, int>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> q;
    d[static_cast<size_t>(sy) * w + sx] = 0;
    q.emplace(0, sy, sx);
    while (!q.empty()) {
        auto [dist, y, x] = q.top();
        q.pop();
        if (dist != d[static_cast<size_t>(y) * w + x]) continue;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                int nx = x + dx, ny = y + dy;
                if (!walk(nx, ny)) continue;
                if (dx && dy && (!walk(x + dx, y) || !walk(x, y + dy))) continue;
                int64_t nd = dist + (dx && dy ? 14 : 10);
                int64_t& cur = d[static_cast<size_t>(ny) * w + nx];
                if (nd < cur) {
                    cur = nd;
                    q.emplace(nd, ny, nx);
                }
            }
    }
    return d;
}

Region region_of(const MapInfo& m, const std::vector<Tile>& bases, int32_t sx, int32_t sy) {
    Region r;
    if (sx < 0 || sy < 0) return r;
    r.main = true;
    r.mx = sx * 32 + kStartFw * 16;
    r.my = sy * 32 + kStartFh * 16;
    std::vector<int64_t> d = ground_distance(m, sx + kStartFw / 2, sy + kStartFh / 2);
    bool found = false;
    std::tuple<int64_t, int, int> best{};
    for (const Tile& b : bases) {
        bool start = false;
        for (const Tile& s : m.start_locations)
            if (std::abs(int(b.x) - int(s.x)) <= kStartNear && std::abs(int(b.y) - int(s.y)) <= kStartNear) start = true;
        if (start) continue;
        auto at = [&](int x, int y) { return x < m.width && y < m.height ? d[static_cast<size_t>(y) * m.width + x] : INT64_MAX; };
        int64_t bd = at(b.x + kStartFw / 2, b.y + kStartFh / 2);
        if (bd == INT64_MAX)
            for (int dy = 0; dy < kStartFh; ++dy)
                for (int dx = 0; dx < kStartFw; ++dx) bd = std::min(bd, at(b.x + dx, b.y + dy));
        if (bd == INT64_MAX) continue;
        std::tuple<int64_t, int, int> k{bd, b.y, b.x};
        if (!found || k < best) {
            found = true;
            best = k;
        }
    }
    if (found) {
        r.natural = true;
        r.nx = std::get<2>(best) * 32 + kStartFw * 16;
        r.ny = std::get<1>(best) * 32 + kStartFh * 16;
    }
    return r;
}

struct EventRows {
    std::vector<uint32_t> frame;
    std::vector<uint8_t> view;
    std::vector<UrEventRec> rec;
};

template <class T>
std::vector<T> col_of(const std::vector<ur::shard::Column>& cols, const char* name) {
    for (const auto& c : cols)
        if (c.name == name) {
            if (c.data.size() % sizeof(T)) throw Fail{UR_WM_ERR_FORMAT, std::string("event column ") + name + " size"};
            std::vector<T> v(c.data.size() / sizeof(T));
            if (!v.empty()) std::memcpy(v.data(), c.data.data(), c.data.size());
            return v;
        }
    throw Fail{UR_WM_ERR_FORMAT, std::string("no event column ") + name};
}

EventRows decode_events(const void* blob, uint64_t len) {
    std::vector<ur::shard::Column> cols;
    std::string err;
    if (!ur::shard::unpack(static_cast<const uint8_t*>(blob), static_cast<size_t>(len), cols, &err)) throw Fail{UR_WM_ERR_FORMAT, "events: " + err};
    EventRows e;
    e.frame = col_of<uint32_t>(cols, "e.frame");
    e.view = col_of<uint8_t>(cols, "e.view");
    auto kind = col_of<uint8_t>(cols, "e.kind");
    auto command = col_of<uint8_t>(cols, "e.command");
    auto type = col_of<uint16_t>(cols, "e.unit_type");
    auto unit = col_of<int32_t>(cols, "e.unit");
    auto x = col_of<int32_t>(cols, "e.x");
    auto y = col_of<int32_t>(cols, "e.y");
    const size_t n = e.frame.size();
    if (e.view.size() != n || kind.size() != n || command.size() != n || type.size() != n || unit.size() != n || x.size() != n || y.size() != n)
        throw Fail{UR_WM_ERR_FORMAT, "event columns differ in length"};
    EventRows self;
    for (size_t i = 0; i < n; ++i) {
        if (e.view[i] > 1) throw Fail{UR_WM_ERR_FORMAT, "bad event view"};
        if (e.view[i] != 0) continue;
        if (!self.frame.empty() && e.frame[i] < self.frame.back()) throw Fail{UR_WM_ERR_FORMAT, "event frames out of order"};
        self.frame.push_back(e.frame[i]);
        self.rec.push_back(UrEventRec{kind[i], command[i], type[i], unit[i], x[i], y[i]});
    }
    return self;
}

struct ObsBufs {
    std::vector<int32_t> entity_cat, entity_cell, scalar_cat;
    std::vector<float> entity_cont, entity_pos, spatial, scalar;
    std::vector<uint8_t> entity_mask, type_mask, unit_cap, loc_class_mask, is_building;
    std::vector<uint32_t> entity_id;
    UrFeatObs rec{};

    void init(const Tables& t) {
        const size_t n = N_MAX;
        entity_cat.assign(n * ENTITY_CAT, 0);
        entity_cont.assign(n * ENTITY_CONT, 0.0f);
        entity_mask.assign(n, 0);
        entity_cell.assign(n, 0);
        entity_pos.assign(n * 2, 0.0f);
        spatial.assign(static_cast<size_t>(SPATIAL) * CELLS, 0.0f);
        scalar.assign(scalar_size(t), 0.0f);
        scalar_cat.assign(UR_FEAT_SCALAR_CAT, 0);
        type_mask.assign(t.actions.size(), 0);
        unit_cap.assign(n * K, 0);
        loc_class_mask.assign(static_cast<size_t>(L) * CELLS, 0);
        entity_id.assign(n, 0);
        is_building.assign(n, 0);
        rec = UrFeatObs{};
        rec.entity_cat = entity_cat.data();
        rec.entity_cont = entity_cont.data();
        rec.entity_mask = entity_mask.data();
        rec.entity_cell = entity_cell.data();
        rec.entity_pos = entity_pos.data();
        rec.spatial = spatial.data();
        rec.scalar = scalar.data();
        rec.scalar_cat = scalar_cat.data();
        rec.type_mask = type_mask.data();
        rec.unit_cap = unit_cap.data();
        rec.loc_class_mask = loc_class_mask.data();
        rec.entity_id = entity_id.data();
        rec.is_building = is_building.data();
        rec.n_cap = static_cast<uint32_t>(n);
    }
};

void self_state_of(const UrFeat& f, const UrFeatObs& o, int32_t* sc, uint16_t* vis, float* map) {
    const Tables& t = *f.tables;
    const World& w = *f.world;
    if (sc) {
        const UrPlayerStateRec& p = w.frame.self_state;
        int32_t* out = sc;
        *out++ = static_cast<int32_t>(w.frame.frame);
        *out++ = static_cast<int32_t>(w.frame.frame);
        *out++ = std::max(p.minerals, 0);
        *out++ = std::max(p.gas, 0);
        *out++ = p.supply_used;
        *out++ = p.supply_total;
        *out++ = std::min(400, static_cast<int>(p.supply_total));
        for (uint8_t level : p.upgrades) *out++ = level;
        for (int i = 0; i < 47; ++i) *out++ = static_cast<int32_t>((p.tech >> i) & 1u);
        for (int i = 0; i < 47; ++i) *out++ = static_cast<int32_t>((p.researching >> i) & 1u);
        for (int i = 0; i < 63; ++i) *out++ = static_cast<int32_t>((p.upgrading >> i) & 1u);
        std::vector<uint32_t> in_production(t.units.size(), 0);
        for (const Unit& u : w.frame.units) {
            if (u.owner != w.mem.self_player) continue;
            if (!has(u, fl::COMPLETED) && u.type < in_production.size()) ++in_production[u.type];
            for (uint16_t q : u.build_queue)
                if (q < in_production.size()) ++in_production[q];
        }
        for (uint16_t ty : t.terran_types) {
            auto it = w.own_completed.find(ty);
            *out++ = static_cast<int32_t>(it == w.own_completed.end() ? 0 : it->second);
            *out++ = static_cast<int32_t>(in_production[ty]);
        }
        for (uint16_t ty : t.observed_types) {
            auto it = w.mem.enemy_max_seen.find(ty);
            *out++ = static_cast<int32_t>(it == w.mem.enemy_max_seen.end() ? 0 : it->second);
        }
    }
    if (vis) {
        std::unordered_map<uint16_t, uint32_t> counts;
        for (const Unit& u : w.frame.units)
            if (w.mem.is_enemy(u.owner) && t.unit(u.type)) ++counts[u.type];
        uint16_t* out = vis;
        for (uint16_t ty : t.observed_types) {
            auto it = counts.find(ty);
            *out++ = static_cast<uint16_t>(std::min<uint32_t>(it == counts.end() ? 0u : it->second, 65535u));
        }
    }
    if (map) {
        const uint32_t B = UR_WM_COARSE_BLOCK, M = UR_WM_MAP_BLOCKS;
        for (int c = 0; c < SPATIAL; ++c) {
            const float* plane = o.spatial + static_cast<size_t>(c) * CELLS;
            for (uint32_t by = 0; by < M; ++by)
                for (uint32_t bx = 0; bx < M; ++bx) {
                    double s = 0.0;
                    for (uint32_t y = 0; y < B; ++y)
                        for (uint32_t x = 0; x < B; ++x) s += static_cast<double>(plane[(by * B + y) * MAP + bx * B + x]);
                    map[(static_cast<size_t>(c) * M + by) * M + bx] = static_cast<float>(s / static_cast<double>(B * B));
                }
        }
    }
}

void bin_one(const UrWmBinTable& t, uint32_t v, float y, uint16_t& bin, float& w) {
    const uint16_t n = t.n_bins[v];
    if (t.mode[v] == UR_WM_BIN_INT) {
        double r = static_cast<double>(y);
        int64_t i = r <= 0.0 ? 0 : static_cast<int64_t>(r);
        bin = static_cast<uint16_t>(std::min<int64_t>(i, n - 1));
        w = 0.0f;
        return;
    }
    const float* c = t.reps + t.rep_off[v];
    if (!(y > c[0])) {
        bin = 0;
        w = 0.0f;
        return;
    }
    if (!(y < c[n - 1])) {
        bin = static_cast<uint16_t>(n - 1);
        w = 0.0f;
        return;
    }
    const float* hi = std::upper_bound(c, c + n, y);
    uint16_t i = static_cast<uint16_t>(hi - c - 1);
    bin = i;
    w = (y - c[i]) / (c[i + 1] - c[i]);
}

bool table_ok(const UrWmBinTable* t, uint32_t n_values, std::string& why) {
    if (!t) return true;
    if (!t->mode || !t->n_bins || (t->n_reps && !t->reps) || !t->rep_off) {
        why = "bin table pointers missing";
        return false;
    }
    if (t->n_values != n_values) {
        why = "bin table has " + std::to_string(t->n_values) + " values, needs " + std::to_string(n_values);
        return false;
    }
    for (uint32_t v = 0; v < t->n_values; ++v) {
        if (t->n_bins[v] == 0) {
            why = "bin table value " + std::to_string(v) + " has no bins";
            return false;
        }
        if (t->mode[v] == UR_WM_BIN_INT) continue;
        if (t->mode[v] != UR_WM_BIN_REPS || uint64_t(t->rep_off[v]) + t->n_bins[v] > t->n_reps) {
            why = "bin table value " + std::to_string(v) + " mode or representatives out of range";
            return false;
        }
        const float* c = t->reps + t->rep_off[v];
        for (uint16_t i = 1; i < t->n_bins[v]; ++i)
            if (!(c[i] > c[i - 1])) {
                why = "bin table value " + std::to_string(v) + " representatives not increasing";
                return false;
            }
    }
    return true;
}

template <class F>
void parallel(uint64_t n, uint32_t threads, F f) {
    if (n == 0) return;
    uint32_t t = static_cast<uint32_t>(std::clamp<uint64_t>(threads ? threads : 1u, 1u, n));
    std::vector<std::exception_ptr> errs(t);
    auto run = [&](uint32_t k) {
        try {
            for (uint64_t i = n * k / t; i < n * (k + 1) / t; ++i) f(i);
        } catch (...) {
            errs[k] = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    for (uint32_t k = 1; k < t; ++k) pool.emplace_back(run, k);
    run(0);
    for (std::thread& th : pool) th.join();
    for (auto& e : errs)
        if (e) std::rethrow_exception(e);
}

}

struct UrWmGame {
    std::shared_ptr<const Tables> t;
    uint32_t S = 0, n = 0, flags = 0;
    uint8_t result = UR_WM_RESULT_NONE, term_known = 0;
    uint8_t self_id = 0, opp_id = 0;
    int w = 0, h = 0;
    Region region[2];
    std::vector<uint32_t> frames;
    std::vector<uint8_t> bits;
    Prev prev;
    uint32_t next_frame = 1;
    std::vector<int32_t> priv;
    std::vector<uint8_t> have;
    std::vector<UrLabelStep> labels;
    std::vector<ActTarget> target;
    std::vector<std::vector<uint32_t>> lookups;
    std::vector<std::pair<uint32_t, uint32_t>> by_obs;
    std::vector<uint32_t> prefix[8];
    bool finished = false;
    uint32_t n_priv = 0, n_scalar = 0, n_visible = 0, n_actions = 0;
    std::unique_ptr<UrFeat> fe;
    ObsBufs obs;
    EventRows events;
    ur::MsgBuilder msg;
    std::vector<int32_t> scalar;
    std::vector<uint16_t> visible;
    std::vector<float> map;
    std::vector<uint8_t> mask;

    void push(const ur::shard::Obs& s, const ur::shard::Obs& o) {
        if (finished) throw Fail{UR_WM_ERR_STATE, "game already finished"};
        if (s.frame != next_frame || o.frame != next_frame)
            throw Fail{UR_WM_ERR_FORMAT, "frame " + std::to_string(s.frame) + "/" + std::to_string(o.frame) + " pushed, expected " +
                                             std::to_string(next_frame) + " (2-frame observations in order, 035 2.3)"};
        if (!sorted_ids(s.units) || !sorted_ids(o.units)) throw Fail{UR_WM_ERR_FORMAT, "units not in id order at frame " + std::to_string(s.frame)};
        next_frame += 2;
        frames.push_back(s.frame);
        bits.push_back(judge(s, o));
        if (s.frame >= 1 && (s.frame - 1) % S == 0) {
            uint32_t st = (s.frame - 1) / S;
            if (st < n) step(st, s);
        }
    }

    uint8_t judge(const ur::shard::Obs& s, const ur::shard::Obs& o) {
        uint8_t b = 0;
        bool engage = false;
        const bool ut = (flags & UR_WM_ENGAGE_UNIT_TARGET) != 0;
        for (const UrUnitRec& u : s.units) {
            if (u.owner != self_id || !attack_frame(u)) continue;
            const UrUnitRec* v = find_unit(s.units, attack_target(u, ut));
            if (v && v->owner == opp_id) {
                engage = true;
                break;
            }
        }
        for (const UrUnitRec& u : o.units) {
            if (engage) break;
            if (u.owner != opp_id || !attack_frame(u)) continue;
            const UrUnitRec* v = find_unit(o.units, attack_target(u, ut));
            if (v && v->owner == self_id) engage = true;
        }
        if (engage) b |= (1u << UR_WM_EV_ENGAGE) | (1u << (kOppShift + UR_WM_EV_ENGAGE));
        int arrive_self = arrivals(o, opp_id, region[0]);
        int arrive_opp = arrivals(o, self_id, region[1]);
        std::unordered_map<uint32_t, uint8_t> st_self = states(s, self_id), st_opp = states(o, opp_id);
        if (prev.any) {
            if (prev.arrive_self == 0 && arrive_self > 0) b |= 1u << UR_WM_EV_ARRIVE;
            if (prev.arrive_opp == 0 && arrive_opp > 0) b |= 1u << (kOppShift + UR_WM_EV_ARRIVE);
            b |= transitions(prev.self, st_self);
            b |= static_cast<uint8_t>(transitions(prev.opp, st_opp) << kOppShift);
        }
        prev.self = std::move(st_self);
        prev.opp = std::move(st_opp);
        prev.arrive_self = arrive_self;
        prev.arrive_opp = arrive_opp;
        prev.any = true;
        return b;
    }

    int arrivals(const ur::shard::Obs& v, uint8_t owner, const Region& r) const {
        int k = 0;
        for (const UrUnitRec& u : v.units) {
            if (u.owner != owner || is_loaded(u)) continue;
            const UnitType* ty = t->unit(u.type);
            if (!ty || ty->is_building() || ty->is_flyer() || ty->is_worker()) continue;
            if (near(r, u.x, u.y)) ++k;
        }
        return k;
    }

    std::unordered_map<uint32_t, uint8_t> states(const ur::shard::Obs& v, uint8_t owner) const {
        std::unordered_map<uint32_t, uint8_t> m;
        m.reserve(v.units.size() * 2 + 1);
        for (const UrUnitRec& u : v.units) {
            if (u.owner != owner) continue;
            const UnitType* ty = t->unit(u.type);
            uint8_t s = 0;
            if (ty && ty->is_building() && (u.flags & fl::COMPLETED)) s |= 1;
            if (is_loaded(u)) s |= 2;
            s |= ty && ty->is_building() ? 4 : 0;
            m.emplace(u.id, s);
        }
        return m;
    }

    static uint8_t transitions(const std::unordered_map<uint32_t, uint8_t>& before, const std::unordered_map<uint32_t, uint8_t>& now) {
        uint8_t b = 0;
        for (const auto& [id, s] : now) {
            auto it = before.find(id);
            if (it == before.end()) continue;
            if ((s & 4) && (s & 1) && !(it->second & 1)) b |= 1u << UR_WM_EV_COMPLETE;
            if ((s & 2) && !(it->second & 2)) b |= 1u << UR_WM_EV_LOAD;
        }
        return b;
    }

    void step(uint32_t st, const ur::shard::Obs& s) {
        if (have[st]) throw Fail{UR_WM_ERR_FORMAT, "step " + std::to_string(st) + " pushed twice"};
        have[st] = 1;
        int32_t* p = priv.data() + static_cast<size_t>(st) * n_priv;
        *p++ = std::max(s.priv.minerals, 0);
        *p++ = std::max(s.priv.gas, 0);
        *p++ = s.priv.supply_used;
        *p++ = s.priv.supply_total;
        *p++ = std::min(400, static_cast<int>(s.priv.supply_total));
        for (uint8_t level : s.priv.upgrades) *p++ = level;
        for (int i = 0; i < 47; ++i) *p++ = static_cast<int32_t>((s.priv.tech >> i) & 1u);
        auto count = [](const std::vector<UrTypeCountRec>& list, uint16_t ty) {
            for (const UrTypeCountRec& r : list)
                if (r.type == ty) return static_cast<int32_t>(r.count);
            return 0;
        };
        for (uint16_t ty : t->observed_types) {
            *p++ = count(s.completed, ty);
            *p++ = count(s.producing, ty);
        }
        for (uint32_t li : lookups[st]) {
            const UrUnitRec* u = find_unit(s.units, target[li].a);
            if (u) {
                target[li].kind = kPixel;
                target[li].a = u->x;
                target[li].b = u->y;
            } else {
                target[li].kind = kNone;
            }
        }
        if (fe) features(st, s);
    }

    void features(uint32_t st, const ur::shard::Obs& s) {
        const uint32_t frame = s.frame;
        const int64_t lo = st ? int64_t(frame) - S : -1;
        auto a = lo < 0 ? events.frame.begin() : std::upper_bound(events.frame.begin(), events.frame.end(), static_cast<uint32_t>(lo));
        auto z = std::upper_bound(events.frame.begin(), events.frame.end(), frame);
        std::vector<UrEventRec> ev(events.rec.begin() + (a - events.frame.begin()), events.rec.begin() + (z - events.frame.begin()));
        if (!ev.empty()) ev.resize(ur_events_sort(ev.data(), static_cast<uint32_t>(ev.size())));
        msg.begin(UR_MSG_RAW_FRAME);
        UrRawFrameMsg* b = msg.body<UrRawFrameMsg>();
        b->frame = frame;
        b->width_tiles = static_cast<uint16_t>(w);
        b->height_tiles = static_cast<uint16_t>(h);
        b->self_state = s.state;
        b->self_score = s.score;
        msg.array(s.units);
        msg.array(ev);
        msg.array(s.effects);
        msg.array(s.vis);
        msg.array(s.explored);
        msg.array(s.creep);
        msg.array(s.killed);
        msg.array(s.dead);
        const std::vector<uint8_t>& m = msg.finish();
        int32_t r = ur_feat_step(fe.get(), m.data(), m.size(), &obs.rec);
        if (r != UR_FEAT_OK) throw Fail{UR_WM_ERR_FEAT, "feature step " + std::to_string(r) + " at step " + std::to_string(st)};
        self_state_of(*fe, obs.rec, scalar.data() + static_cast<size_t>(st) * n_scalar, visible.data() + static_cast<size_t>(st) * n_visible,
                      map.data() + static_cast<size_t>(st) * UR_WM_MAP_SUMMARY);
        std::copy(obs.type_mask.begin(), obs.type_mask.end(), mask.begin() + static_cast<ptrdiff_t>(st) * n_actions);
    }

    void finish() {
        if (finished) throw Fail{UR_WM_ERR_STATE, "game already finished"};
        for (uint32_t st = 0; st < n; ++st)
            if (!have[st]) throw Fail{UR_WM_ERR_FORMAT, "step " + std::to_string(st) + " observation never pushed"};
        const uint32_t m = n + kMaxDist + 1;
        for (int e = 0; e < 8; ++e) prefix[e].assign(m, 0);
        size_t i = 0;
        uint32_t run[8] = {};
        for (uint32_t st = 0; st < m; ++st) {
            const uint64_t hi = 1 + uint64_t(S) * st;
            while (i < frames.size() && frames[i] <= hi) {
                for (int e = 0; e < 8; ++e) run[e] += (bits[i] >> e) & 1u;
                ++i;
            }
            for (int e = 0; e < 8; ++e) prefix[e][st] = run[e];
        }
        for (uint32_t li = 0; li < labels.size(); ++li)
            if (labels[li].kind == UR_LABEL_KIND_CMD && labels[li].action < n_actions) by_obs.emplace_back(labels[li].obs_step, li);
        std::sort(by_obs.begin(), by_obs.end());
        lookups.clear();
        lookups.shrink_to_fit();
        fe.reset();
        events = EventRows{};
        obs = ObsBufs{};
        prev = Prev{};
        finished = true;
    }
};

namespace {

void build(const UrWm& wm, const UrWmGameSpec& sp, UrWmGame& g) {
    const Tables& t = *wm.tables;
    if (sp.step_frames == 0 || sp.step_frames % 2 != 0) throw Fail{UR_WM_ERR_ARG, "step length must be a positive even frame count (048-R1)"};
    if (sp.n_steps == 0) throw Fail{UR_WM_ERR_ARG, "game has no steps"};
    if (!sp.game_info || !sp.cmds) throw Fail{UR_WM_ERR_ARG, "game_info and commands are required"};
    if (sp.result != UR_WM_RESULT_WIN && sp.result != UR_WM_RESULT_LOSS && sp.result != UR_WM_RESULT_DRAW && sp.result != UR_WM_RESULT_NONE)
        throw Fail{UR_WM_ERR_ARG, "bad result code"};
    g.t = wm.tables;
    g.S = sp.step_frames;
    g.n = sp.n_steps;
    g.flags = sp.flags;
    g.result = sp.result;
    g.term_known = sp.term_known ? 1 : 0;
    g.n_priv = privileged_size(t);
    g.n_scalar = self_scalar_size(t);
    g.n_visible = static_cast<uint32_t>(t.observed_types.size());
    g.n_actions = static_cast<uint32_t>(t.actions.size());
    GameInfo gi;
    if (!decode_game_info(sp.game_info, sp.game_info_len, gi)) throw Fail{UR_WM_ERR_FORMAT, "bad game_info message"};
    Precompute pre;
    const UrMapPre* p = sp.pre;
    if (p && p->n_base && !p->base_locs) throw Fail{UR_WM_ERR_ARG, "map precompute base_locs missing"};
    if (p)
        for (uint32_t i = 0; i < p->n_base; ++i) pre.base_locs.push_back(Tile{p->base_locs[i].x, p->base_locs[i].y});
    MapInfo mi;
    if (!make_map_info(gi, nullptr, 0, mi)) throw Fail{UR_WM_ERR_FORMAT, "bad map size in game_info"};
    g.w = mi.width;
    g.h = mi.height;
    const PlayerInfo *me = nullptr, *enemy = nullptr;
    for (const PlayerInfo& q : gi.players) {
        if (q.is_self) {
            if (me) throw Fail{UR_WM_ERR_FORMAT, "two self players"};
            me = &q;
        }
        if (q.is_enemy) {
            if (enemy) throw Fail{UR_WM_ERR_FORMAT, "two enemy players"};
            enemy = &q;
        }
    }
    if (!me || !enemy) throw Fail{UR_WM_ERR_FORMAT, "game_info needs one self and one enemy player"};
    if (me->id != gi.self_player) throw Fail{UR_WM_ERR_FORMAT, "game_info self player id differs"};
    g.self_id = me->id;
    g.opp_id = enemy->id;
    g.region[0] = region_of(mi, pre.base_locs, me->start_x, me->start_y);
    g.region[1] = region_of(mi, pre.base_locs, enemy->start_x, enemy->start_y);
    g.priv.assign(static_cast<size_t>(g.n) * g.n_priv, 0);
    g.have.assign(g.n, 0);
    g.labels.resize(g.n);
    UrLabelCounts counts{};
    int32_t r = ur_label_steps(&wm.label_fe, sp.cmds, g.n, g.S, 0, nullptr, g.labels.data(), &counts);
    if (r < 0) throw Fail{UR_WM_ERR_LABEL, "label steps " + std::to_string(r)};
    g.target.assign(g.n, ActTarget{});
    g.lookups.assign(g.n, {});
    for (uint32_t i = 0; i < g.n; ++i) {
        const UrLabelStep& ls = g.labels[i];
        ActTarget& tg = g.target[i];
        if (ls.kind != UR_LABEL_KIND_CMD || ls.action >= g.n_actions) continue;
        const Action& a = t.actions[ls.action];
        tg.action = ls.action;
        if (a.target == ur::feat::Target::Loc && ls.target_tile >= 0) {
            tg.kind = kTile;
            tg.a = ls.target_tile & 0xFFFF;
            tg.b = (ls.target_tile >> 16) & 0xFFFF;
            tg.fw = loc_footprint_w(a.loc_class);
            tg.fh = loc_footprint_h(a.loc_class);
        } else if (a.target == ur::feat::Target::Unit && ls.target_unit >= 0) {
            tg.kind = kUnitPending;
            tg.a = ls.target_unit;
            if (ls.obs_step >= g.n) throw Fail{UR_WM_ERR_LABEL, "label observation step past the game"};
            g.lookups[ls.obs_step].push_back(i);
        }
    }
    if (g.flags & UR_WM_SELF_STATE) {
        if (!sp.events) throw Fail{UR_WM_ERR_ARG, "self state needs the event blob"};
        g.events = decode_events(sp.events, sp.events_len);
        g.fe = std::make_unique<UrFeat>();
        g.fe->tables = wm.tables;
        uint32_t fl_begin = UR_FEAT_BEGIN_REPLAY_LABELS;
        r = ur_feat_begin(g.fe.get(), sp.game_info, sp.game_info_len, sp.pre, sp.map_family, fl_begin);
        if (r != UR_FEAT_OK) throw Fail{UR_WM_ERR_FEAT, "feature begin " + std::to_string(r)};
        g.obs.init(t);
        g.scalar.assign(static_cast<size_t>(g.n) * g.n_scalar, 0);
        g.visible.assign(static_cast<size_t>(g.n) * g.n_visible, 0);
        g.map.assign(static_cast<size_t>(g.n) * UR_WM_MAP_SUMMARY, 0.0f);
        g.mask.assign(static_cast<size_t>(g.n) * g.n_actions, 0);
    }
}

void row(const UrWmGame& g, const UrWmRow& rw, uint64_t i, const UrWmBinTable* pb, const UrWmBinTable* sb, const UrWmOut& o) {
    const uint32_t t = rw.step, n = g.n;
    if (t >= n) throw Fail{UR_WM_ERR_ARG, "row " + std::to_string(i) + ": step " + std::to_string(t) + " past the game (" + std::to_string(n) + ")"};
    if (rw.sym & ~(UR_SYM_FLIP_X | UR_SYM_FLIP_Y)) throw Fail{UR_WM_ERR_ARG, "row " + std::to_string(i) + ": bad symmetry"};
    for (uint32_t d = 0; d < UR_WM_DISTANCES; ++d) {
        const uint32_t k = kDist[d];
        if (o.valid) o.valid[i * UR_WM_DISTANCES + d] = t + k <= n - 1 ? 1 : 0;
        if (o.event)
            for (uint32_t e = 0; e < UR_WM_EVENTS; ++e) o.event[(i * UR_WM_DISTANCES + d) * UR_WM_EVENTS + e] = g.prefix[e][t + k] > g.prefix[e][t] ? 1 : 0;
        if (o.term) o.term[i * UR_WM_DISTANCES + d] = t < n - 1 && n - 1 <= t + k ? 1 : 0;
    }
    if (o.term_mask) o.term_mask[i] = g.term_known;
    if (o.result) o.result[i] = g.result;
    if (o.opp_event)
        for (uint32_t e = 0; e < UR_WM_EVENTS; ++e) o.opp_event[i * UR_WM_EVENTS + e] = g.prefix[kOppShift + e][t] > 0 ? 1 : 0;
    const int32_t* pv = g.priv.data() + static_cast<size_t>(t) * g.n_priv;
    if (o.priv) std::copy(pv, pv + g.n_priv, o.priv + i * g.n_priv);
    if (pb && (o.priv_bin || o.priv_w)) {
        for (uint32_t v = 0; v < g.n_priv; ++v) {
            uint16_t b;
            float w;
            bin_one(*pb, v, static_cast<float>(pv[v]), b, w);
            if (o.priv_bin) o.priv_bin[i * g.n_priv + v] = b;
            if (o.priv_w) o.priv_w[i * g.n_priv + v] = w;
        }
    }
    if (o.act_cell) o.act_cell[i] = coarse_cell(g.target[t], g.w, g.h, rw.sym);
    if (o.sum_count || o.sum_cell) {
        for (uint32_t s = 0; s < UR_WM_SUMMARIES; ++s) {
            uint16_t* cnt = o.sum_count ? o.sum_count + (i * UR_WM_SUMMARIES + s) * g.n_actions : nullptr;
            uint16_t* cel = o.sum_cell ? o.sum_cell + (i * UR_WM_SUMMARIES + s) * UR_WM_COARSE : nullptr;
            if (cnt) std::fill_n(cnt, g.n_actions, uint16_t(0));
            if (cel) std::fill_n(cel, UR_WM_COARSE, uint16_t(0));
            auto lo = std::lower_bound(g.by_obs.begin(), g.by_obs.end(), std::make_pair(t, 0u));
            auto hi = std::lower_bound(g.by_obs.begin(), g.by_obs.end(), std::make_pair(t + kSum[s], 0u));
            for (auto it = lo; it != hi; ++it) {
                const ActTarget& tg = g.target[it->second];
                if (cnt && cnt[tg.action] < 65535) ++cnt[tg.action];
                if (cel) {
                    uint8_t c = coarse_cell(tg, g.w, g.h, rw.sym);
                    if (cel[c] < 65535) ++cel[c];
                }
            }
        }
    }
    const bool self = o.self_scalar || o.self_visible || o.self_map || o.self_mask || o.self_bin || o.self_w;
    if (!self) return;
    if (g.scalar.empty()) throw Fail{UR_WM_ERR_STATE, "row " + std::to_string(i) + ": game built without self state"};
    if ((o.self_map || o.self_bin || o.self_w) && rw.sym != 0)
        throw Fail{UR_WM_ERR_ARG, "row " + std::to_string(i) + ": map summary of a flipped view comes from the augmented observation (ur_wm_self_state)"};
    const int32_t* sc = g.scalar.data() + static_cast<size_t>(t) * g.n_scalar;
    const uint16_t* vi = g.visible.data() + static_cast<size_t>(t) * g.n_visible;
    const float* mp = g.map.data() + static_cast<size_t>(t) * UR_WM_MAP_SUMMARY;
    if (o.self_scalar) std::copy(sc, sc + g.n_scalar, o.self_scalar + i * g.n_scalar);
    if (o.self_visible) std::copy(vi, vi + g.n_visible, o.self_visible + i * g.n_visible);
    if (o.self_map) std::copy(mp, mp + UR_WM_MAP_SUMMARY, o.self_map + i * UR_WM_MAP_SUMMARY);
    if (o.self_mask) std::copy(g.mask.begin() + static_cast<ptrdiff_t>(t) * g.n_actions, g.mask.begin() + static_cast<ptrdiff_t>(t + 1) * g.n_actions,
                               o.self_mask + i * g.n_actions);
    if (sb && (o.self_bin || o.self_w)) {
        const uint32_t total = g.n_scalar + g.n_visible + UR_WM_MAP_SUMMARY;
        for (uint32_t v = 0; v < total; ++v) {
            float y = v < g.n_scalar ? static_cast<float>(sc[v])
                      : v < g.n_scalar + g.n_visible ? static_cast<float>(vi[v - g.n_scalar])
                                                     : mp[v - g.n_scalar - g.n_visible];
            uint16_t b;
            float w;
            bin_one(*sb, v, y, b, w);
            if (o.self_bin) o.self_bin[i * total + v] = b;
            if (o.self_w) o.self_w[i * total + v] = w;
        }
    }
}

template <class F>
int32_t guard(F f) {
    try {
        return f();
    } catch (const Fail& e) {
        return fail(e.code, e.what);
    } catch (const std::exception& e) {
        return fail(UR_WM_ERR_INTERNAL, e.what());
    } catch (...) {
        return fail(UR_WM_ERR_INTERNAL, "unknown exception");
    }
}

const UrLayoutEntry kWmLayout[] = {
    UR_LAYOUT(UrWmDims, version), UR_LAYOUT(UrWmDims, events), UR_LAYOUT(UrWmDims, distances), UR_LAYOUT(UrWmDims, summaries),
    UR_LAYOUT(UrWmDims, distance), UR_LAYOUT(UrWmDims, summary), UR_LAYOUT(UrWmDims, actions), UR_LAYOUT(UrWmDims, coarse),
    UR_LAYOUT(UrWmDims, privileged), UR_LAYOUT(UrWmDims, self_scalar), UR_LAYOUT(UrWmDims, self_visible), UR_LAYOUT(UrWmDims, self_map),
    UR_LAYOUT(UrWmDims, self_total), UR_LAYOUT(UrWmDims, reserved),
    UR_LAYOUT(UrWmGameSpec, game_info), UR_LAYOUT(UrWmGameSpec, game_info_len), UR_LAYOUT(UrWmGameSpec, pre), UR_LAYOUT(UrWmGameSpec, cmds),
    UR_LAYOUT(UrWmGameSpec, events), UR_LAYOUT(UrWmGameSpec, events_len), UR_LAYOUT(UrWmGameSpec, map_family),
    UR_LAYOUT(UrWmGameSpec, step_frames), UR_LAYOUT(UrWmGameSpec, n_steps), UR_LAYOUT(UrWmGameSpec, flags), UR_LAYOUT(UrWmGameSpec, result),
    UR_LAYOUT(UrWmGameSpec, term_known), UR_LAYOUT(UrWmGameSpec, reserved),
    UR_LAYOUT(UrWmRegions, main_x), UR_LAYOUT(UrWmRegions, main_y), UR_LAYOUT(UrWmRegions, natural_x), UR_LAYOUT(UrWmRegions, natural_y),
    UR_LAYOUT(UrWmRegions, has_main), UR_LAYOUT(UrWmRegions, has_natural), UR_LAYOUT(UrWmRegions, self_player),
    UR_LAYOUT(UrWmRegions, enemy_player), UR_LAYOUT(UrWmRegions, map_w), UR_LAYOUT(UrWmRegions, map_h), UR_LAYOUT(UrWmRegions, reserved),
    UR_LAYOUT(UrWmRow, game), UR_LAYOUT(UrWmRow, step), UR_LAYOUT(UrWmRow, sym), UR_LAYOUT(UrWmRow, reserved),
    UR_LAYOUT(UrWmBinTable, mode), UR_LAYOUT(UrWmBinTable, n_bins), UR_LAYOUT(UrWmBinTable, rep_off), UR_LAYOUT(UrWmBinTable, reps),
    UR_LAYOUT(UrWmBinTable, n_values), UR_LAYOUT(UrWmBinTable, n_reps),
    UR_LAYOUT(UrWmOut, valid), UR_LAYOUT(UrWmOut, event), UR_LAYOUT(UrWmOut, term), UR_LAYOUT(UrWmOut, term_mask), UR_LAYOUT(UrWmOut, result),
    UR_LAYOUT(UrWmOut, opp_event), UR_LAYOUT(UrWmOut, priv), UR_LAYOUT(UrWmOut, priv_bin), UR_LAYOUT(UrWmOut, priv_w),
    UR_LAYOUT(UrWmOut, act_cell), UR_LAYOUT(UrWmOut, sum_count), UR_LAYOUT(UrWmOut, sum_cell), UR_LAYOUT(UrWmOut, self_scalar),
    UR_LAYOUT(UrWmOut, self_visible), UR_LAYOUT(UrWmOut, self_map), UR_LAYOUT(UrWmOut, self_mask), UR_LAYOUT(UrWmOut, self_bin),
    UR_LAYOUT(UrWmOut, self_w),
};

}

extern "C" {

UR_API int32_t ur_wm_last_error(char* out, uint64_t cap) {
    if (!out || cap == 0) return static_cast<int32_t>(g_err.size());
    size_t n = std::min<size_t>(g_err.size(), static_cast<size_t>(cap - 1));
    std::memcpy(out, g_err.data(), n);
    out[n] = 0;
    return static_cast<int32_t>(n);
}

UR_API int32_t ur_wm_new(const char* tables_dir, UrWm** out) {
    if (!tables_dir || !out) return fail(UR_WM_ERR_ARG, "bad arguments");
    *out = nullptr;
    return guard([&] {
        std::string err;
        auto t = load_tables(tables_dir, err);
        if (!t) return fail(UR_WM_ERR_TABLES, "tables: " + err);
        auto wm = std::make_unique<UrWm>();
        wm->tables = t;
        wm->label_fe.tables = t;
        *out = wm.release();
        return UR_WM_OK;
    });
}

UR_API void ur_wm_free(UrWm* wm) { delete wm; }

UR_API int32_t ur_wm_dims(const UrWm* wm, UrWmDims* out) {
    if (!wm || !out) return fail(UR_WM_ERR_ARG, "bad arguments");
    const Tables& t = *wm->tables;
    *out = UrWmDims{};
    out->version = UR_WM_VERSION;
    out->events = UR_WM_EVENTS;
    out->distances = UR_WM_DISTANCES;
    out->summaries = UR_WM_SUMMARIES;
    for (uint32_t d = 0; d < UR_WM_DISTANCES; ++d) out->distance[d] = kDist[d];
    for (uint32_t s = 0; s < UR_WM_SUMMARIES; ++s) out->summary[s] = kSum[s];
    out->actions = static_cast<uint32_t>(t.actions.size());
    out->coarse = UR_WM_COARSE;
    out->privileged = privileged_size(t);
    out->self_scalar = self_scalar_size(t);
    out->self_visible = static_cast<uint32_t>(t.observed_types.size());
    out->self_map = UR_WM_MAP_SUMMARY;
    out->self_total = out->self_scalar + out->self_visible + out->self_map;
    return UR_WM_OK;
}

UR_API int32_t ur_wm_game_new(const UrWm* wm, const UrWmGameSpec* spec, UrWmGame** out) {
    if (!wm || !spec || !out) return fail(UR_WM_ERR_ARG, "bad arguments");
    *out = nullptr;
    return guard([&] {
        auto g = std::make_unique<UrWmGame>();
        build(*wm, *spec, *g);
        *out = g.release();
        return UR_WM_OK;
    });
}

UR_API int32_t ur_wm_game_push_obs(UrWmGame* g, const void* self_obs, uint64_t self_len, const void* opp_obs, uint64_t opp_len) {
    if (!g || !self_obs || !opp_obs) return fail(UR_WM_ERR_ARG, "bad arguments");
    return guard([&] {
        ur::shard::Obs s, o;
        size_t us = 0, uo = 0;
        if (!ur::shard::parse_canonical(static_cast<const uint8_t*>(self_obs), static_cast<size_t>(self_len), s, &us) || us != self_len ||
            !ur::shard::parse_canonical(static_cast<const uint8_t*>(opp_obs), static_cast<size_t>(opp_len), o, &uo) || uo != opp_len)
            return fail(UR_WM_ERR_FORMAT, "bad canonical observation");
        g->push(s, o);
        return UR_WM_OK;
    });
}

UR_API int32_t ur_wm_game_push_bundle(UrWmGame* g, const void* grid, uint64_t grid_len, const void* mid, uint64_t mid_len) {
    if (!g || !grid || !mid) return fail(UR_WM_ERR_ARG, "bad arguments: the mid file is required (2-frame events, 035 2.3)");
    return guard([&] {
        std::vector<ur::shard::Obs> v[2];
        std::string err;
        if (!ur::shard::decode_bundle(static_cast<const uint8_t*>(grid), static_cast<size_t>(grid_len), static_cast<const uint8_t*>(mid),
                                      static_cast<size_t>(mid_len), v, &err))
            return fail(UR_WM_ERR_FORMAT, "bundle: " + err);
        if (v[0].size() != v[1].size()) return fail(UR_WM_ERR_FORMAT, "bundle views differ in length");
        for (size_t i = 0; i < v[0].size(); ++i) g->push(v[0][i], v[1][i]);
        return UR_WM_OK;
    });
}

UR_API int32_t ur_wm_game_finish(UrWmGame* g) {
    if (!g) return fail(UR_WM_ERR_ARG, "bad arguments");
    return guard([&] {
        g->finish();
        return UR_WM_OK;
    });
}

UR_API void ur_wm_game_free(UrWmGame* g) { delete g; }

UR_API int32_t ur_wm_game_regions(const UrWmGame* g, UrWmRegions* out) {
    if (!g || !out) return fail(UR_WM_ERR_ARG, "bad arguments");
    *out = UrWmRegions{};
    for (int k = 0; k < 2; ++k) {
        const Region& r = g->region[k];
        out->has_main[k] = r.main;
        out->has_natural[k] = r.natural;
        out->main_x[k] = r.mx;
        out->main_y[k] = r.my;
        out->natural_x[k] = r.nx;
        out->natural_y[k] = r.ny;
    }
    out->self_player = g->self_id;
    out->enemy_player = g->opp_id;
    out->map_w = static_cast<uint16_t>(g->w);
    out->map_h = static_cast<uint16_t>(g->h);
    return UR_WM_OK;
}

UR_API int64_t ur_wm_game_frame_events(const UrWmGame* g, uint32_t* frames, uint8_t* bits, uint64_t cap) {
    if (!g) return fail(UR_WM_ERR_ARG, "bad arguments");
    const uint64_t n = g->frames.size();
    if (!frames || !bits || cap < n) return static_cast<int64_t>(n);
    std::copy(g->frames.begin(), g->frames.end(), frames);
    std::copy(g->bits.begin(), g->bits.end(), bits);
    return static_cast<int64_t>(n);
}

UR_API int32_t ur_wm_game_labels(const UrWmGame* g, UrLabelStep* out, uint32_t cap) {
    if (!g) return fail(UR_WM_ERR_ARG, "bad arguments");
    if (!out || cap < g->labels.size()) return static_cast<int32_t>(g->labels.size());
    std::copy(g->labels.begin(), g->labels.end(), out);
    return static_cast<int32_t>(g->labels.size());
}

UR_API int32_t ur_wm_targets(const UrWm* wm, const UrWmGame* const* games, uint32_t n_games, const UrWmRow* rows, uint64_t n_rows,
                             const UrWmBinTable* priv_bins, const UrWmBinTable* self_bins, const UrWmOut* out, uint32_t threads) {
    if (!wm || !out || (n_rows && (!rows || !games))) return fail(UR_WM_ERR_ARG, "bad arguments");
    return guard([&] {
        const Tables& t = *wm->tables;
        std::string why;
        if (!table_ok(priv_bins, privileged_size(t), why)) return fail(UR_WM_ERR_ARG, "privileged " + why);
        if (!table_ok(self_bins, self_scalar_size(t) + static_cast<uint32_t>(t.observed_types.size()) + UR_WM_MAP_SUMMARY, why))
            return fail(UR_WM_ERR_ARG, "self state " + why);
        for (uint32_t k = 0; k < n_games; ++k) {
            if (!games[k] || !games[k]->finished) return fail(UR_WM_ERR_STATE, "game " + std::to_string(k) + " missing or not finished");
            if (games[k]->t != wm->tables) return fail(UR_WM_ERR_ARG, "game " + std::to_string(k) + " built with other tables");
        }
        for (uint64_t i = 0; i < n_rows; ++i)
            if (rows[i].game >= n_games) return fail(UR_WM_ERR_ARG, "row " + std::to_string(i) + ": game index out of range");
        parallel(n_rows, threads, [&](uint64_t i) { row(*games[rows[i].game], rows[i], i, priv_bins, self_bins, *out); });
        return UR_WM_OK;
    });
}

UR_API int32_t ur_wm_self_state(const UrFeat* f, const UrFeatObs* obs, int32_t* scalar, uint16_t* visible, float* map) {
    if (!f || !obs || (map && !obs->spatial)) return fail(UR_WM_ERR_ARG, "bad arguments");
    if (!f->begun || !f->world) return fail(UR_WM_ERR_STATE, "features not stepped");
    if (obs->frame != f->frame.frame) return fail(UR_WM_ERR_ARG, "observation is not the last stepped frame");
    return guard([&] {
        self_state_of(*f, *obs, scalar, visible, map);
        return UR_WM_OK;
    });
}

UR_API int32_t ur_wm_bin(const UrWmBinTable* table, const float* values, uint64_t n_rows, uint16_t* bin, float* w, uint32_t threads) {
    if (!table || (n_rows && (!values || !bin || !w))) return fail(UR_WM_ERR_ARG, "bad arguments");
    return guard([&] {
        std::string why;
        if (!table_ok(table, table->n_values, why)) return fail(UR_WM_ERR_ARG, why);
        const uint64_t nv = table->n_values;
        parallel(n_rows, threads, [&](uint64_t i) {
            for (uint64_t v = 0; v < nv; ++v) bin_one(*table, static_cast<uint32_t>(v), values[i * nv + v], bin[i * nv + v], w[i * nv + v]);
        });
        return UR_WM_OK;
    });
}

UR_API uint32_t ur_wm_layout_count(void) { return static_cast<uint32_t>(sizeof(kWmLayout) / sizeof(kWmLayout[0])); }

UR_API int32_t ur_wm_layout_get(uint32_t index, UrLayoutEntry* out) {
    if (!out || index >= ur_wm_layout_count()) return UR_WM_ERR_ARG;
    *out = kWmLayout[index];
    return UR_WM_OK;
}

}
