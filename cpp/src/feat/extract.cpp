#include <algorithm>
#include <cmath>
#include <cstring>

#include "detmath.hpp"
#include "policy.hpp"
#include "session.hpp"

namespace ur::feat {

namespace {

constexpr float VELOCITY = 256.0f * 8.0f;
constexpr float SPELL_COOLDOWN = 64.0f;
constexpr float STATUS_TIMER = 256.0f;
constexpr float COUNT_LOG = 4.0f;
constexpr float SINCE_SEEN = 2048.0f;

float ratio(int v, int max) { return max > 0 ? std::min(1.0f, static_cast<float>(v) / static_cast<float>(max)) : 0.0f; }

float count_feature(uint32_t n) { return detmath::ln1pf(n) / COUNT_LOG; }

float* scalar(const World& w, float* out) {
    const UrPlayerStateRec& p = w.frame.self_state;
    *out++ = static_cast<float>(w.frame.frame) / 86400.0f;
    *out++ = detmath::ln1pf(w.frame.frame) / 12.0f;
    out = player_features(p, out);
    for (int i = 0; i < 47; ++i) *out++ = static_cast<float>((p.researching >> i) & 1u);
    for (int i = 0; i < 63; ++i) *out++ = static_cast<float>((p.upgrading >> i) & 1u);
    const std::vector<uint32_t> in_production = own_in_production(w);
    for (uint16_t ty : w.t.terran_types) {
        auto it = w.own_completed.find(ty);
        *out++ = count_feature(it == w.own_completed.end() ? 0 : it->second);
        *out++ = count_feature(in_production[ty]);
    }
    for (uint16_t ty : w.t.observed_types) {
        auto it = w.mem.enemy_max_seen.find(ty);
        *out++ = count_feature(it == w.mem.enemy_max_seen.end() ? 0 : it->second);
    }
    std::fill_n(out, w.t.actions.size(), 0.0f);
    if (w.mem.last_action >= 0 && static_cast<size_t>(w.mem.last_action) < w.t.actions.size()) out[w.mem.last_action] = 1.0f;
    return out + w.t.actions.size();
}

void entity(const World& w, const Entity& e, int width, int height, float* f) {
    const Unit& u = e.unit;
    const UnitType& t = *w.ty(u);
    bool inside = e.owner == OWNER_SELF;
    const int values[3] = {u.hp, u.shield, u.energy};
    const int maxes[3] = {t.max_hp, t.max_shields, t.max_energy};
    for (int i = 0; i < 3; ++i) {
        f[i * 2] = ratio(values[i], maxes[i]);
        f[i * 2 + 1] = std::sqrt(static_cast<float>(values[i])) / 16.0f;
    }
    position_features(u.x, u.y, width, height, f + CONT_POS);
    f[CONT_VEL] = u.vx / VELOCITY;
    f[CONT_VEL + 1] = u.vy / VELOCITY;
    f[CONT_ANGLE] = u.angle / 256.0f;
    f[43] = ratio(u.ground_cd, w.t.weapon_cd(t.ground_weapon));
    f[44] = ratio(u.air_cd, w.t.weapon_cd(t.air_weapon));
    f[45] = std::min(1.0f, u.spell_cd / SPELL_COOLDOWN);
    int queue = w.queue_len(u);
    if (inside && !has(u, fl::COMPLETED)) {
        f[46] = 1.0f - ratio(u.remaining_build, t.build_time);
    } else if (inside && queue > 0) {
        const UnitType* first = w.t.unit(u.build_queue[0]);
        f[46] = 1.0f - ratio(u.remaining_train, first ? first->build_time : 0);
    }
    f[47] = inside ? static_cast<float>(queue) / 5.0f : 0.0f;
    const bool bits[12] = {has(u, fl::COMPLETED), has(u, fl::SIEGED), has(u, fl::BURROWED), has(u, fl::CLOAKED),
                           has(u, fl::DETECTED),  has(u, fl::LIFTED), has(u, fl::CARRYING), loaded(u),
                           has(u, fl::IDLE),      has(u, fl::UNDER_ATTACK), u.has_addon != 0, has(u, fl::CONSTRUCTING)};
    for (int i = 0; i < 12; ++i) f[48 + i] = bits[i] ? 1.0f : 0.0f;
    const int timers[7] = {tm::LOCKDOWN, tm::IRRADIATE, tm::MATRIX, tm::STASIS, tm::PLAGUE, tm::ENSNARE, tm::MAELSTROM};
    for (int i = 0; i < 7; ++i) f[60 + i] = std::min(1.0f, u.timers[timers[i]] / STATUS_TIMER);
    f[67] = u.blind ? 1.0f : 0.0f;
    f[68] = u.parasite ? 1.0f : 0.0f;
    f[69] = std::min(1.0f, u.timers[tm::STIM] / STATUS_TIMER);
    f[70] = u.spider_mines / 3.0f;
    f[71] = inside && u.nuke_armed ? 1.0f : 0.0f;
    f[72] = e.remembered ? 1.0f : 0.0f;
    f[73] = static_cast<float>(w.frame.frame > e.seen_frame ? w.frame.frame - e.seen_frame : 0u) / SINCE_SEEN;
    if (t.is_resource() && u.type != w.t.ids.geyser) f[74] = u.resources / 1500.0f;
    else if (t.is_resource() || u.type == w.t.ids.refinery) f[75] = u.resources / 5000.0f;
}

void paint_hazard(const MapInfo& m, float* plane, int cx, int cy, int r) {
    for (int ty = std::max(0, fdiv(cy - r, 32)); ty <= std::min(m.height - 1, fdiv(cy + r, 32)); ++ty)
        for (int tx = std::max(0, fdiv(cx - r, 32)); tx <= std::min(m.width - 1, fdiv(cx + r, 32)); ++tx) {
            int dx = std::clamp(cx, tx * 32, tx * 32 + 31) - cx;
            int dy = std::clamp(cy, ty * 32, ty * 32 + 31) - cy;
            if (dx * dx + dy * dy <= r * r) plane[ty * MAP + tx] = 1.0f;
        }
}

void paint_scan(const MapInfo& m, float* plane, int cx, int cy, int r) {
    for (int ty = std::max(0, fdiv(cy - r, 32)); ty <= std::min(m.height - 1, fdiv(cy + r, 32)); ++ty)
        for (int tx = std::max(0, fdiv(cx - r, 32)); tx <= std::min(m.width - 1, fdiv(cx + r, 32)); ++tx) {
            int dx = tx * 32 + 16 - cx, dy = ty * 32 + 16 - cy;
            if (dx * dx + dy * dy <= r * r + 32 * 32) plane[ty * MAP + tx] = 1.0f;
        }
}

void spatial(const World& w, uint32_t n, float* s) {
    const MapInfo& m = w.map;
    std::copy(m.static_channels.begin(), m.static_channels.end(), s);
    std::fill(s + static_cast<size_t>(STATIC_CHANNELS) * CELLS, s + static_cast<size_t>(SPATIAL) * CELLS, 0.0f);
    float* visible = s + static_cast<size_t>(ch::VISIBLE_NOW) * CELLS;
    float* explored = s + static_cast<size_t>(ch::EXPLORED) * CELLS;
    float* creep = s + static_cast<size_t>(ch::CREEP) * CELLS;
    float* age = s + static_cast<size_t>(ch::LAST_SEEN_AGE) * CELLS;
    uint32_t memo_age = NEVER;
    float memo_value = 1.0f;
    for (int y = 0; y < m.height; ++y)
        for (int x = 0; x < m.width; ++x) {
            int i = y * MAP + x;
            visible[i] = w.frame.visibility.get(x, y) ? 1.0f : 0.0f;
            explored[i] = w.frame.explored.get(x, y) ? 1.0f : 0.0f;
            creep[i] = w.frame.creep.get(x, y) ? 1.0f : 0.0f;
            uint32_t seen = w.mem.last_visible[i];
            uint32_t a = seen == NEVER ? NEVER : (w.frame.frame > seen ? w.frame.frame - seen : 0u);
            if (a != memo_age) {
                memo_age = a;
                memo_value = a == NEVER ? 1.0f : std::min(1.0f, static_cast<float>(detmath::ln(1.0 + a) / detmath::ln(86401.0)));
            }
            age[i] = memo_value;
        }
    std::vector<int> counted;
    for (uint32_t i = 0; i < n; ++i) {
        const Entity& e = w.entities[i];
        const Unit& u = e.unit;
        const UnitType& t = *w.ty(u);
        if (t.is_resource()) continue;
        bool own = e.owner == OWNER_SELF;
        if (t.is_building() && !has(u, fl::LIFTED)) {
            auto [x0, y0] = top_left(u, t);
            float* plane = s + static_cast<size_t>(own ? ch::OWN_BUILDING : ch::ENEMY_BUILDING) * CELLS;
            for (int dy = 0; dy < t.tile_height; ++dy)
                for (int dx = 0; dx < t.tile_width; ++dx)
                    if (m.in_map(x0 + dx, y0 + dy)) plane[(y0 + dy) * MAP + x0 + dx] = 1.0f;
        } else if (!e.remembered && u.loaded_in < 0) {
            bool air = t.is_flyer() || has(u, fl::LIFTED);
            int c = (own ? ch::OWN_GROUND : ch::ENEMY_GROUND) + (air ? 1 : 0);
            int j = c * CELLS + cell_of_pixel(u.x, u.y, m.width, m.height);
            if (s[j] == 0.0f) counted.push_back(j);
            s[j] += 1.0f;
        }
    }
    for (int j : counted) s[j] = detmath::ln1pf(s[j]);
    for (const Effect& ef : w.frame.effects) {
        if (!w.frame.visibility.get(ef.x / 32, ef.y / 32)) continue;
        int c = ch::HAZARD_STORM + std::min(4, static_cast<int>(ef.kind));
        paint_hazard(m, s + static_cast<size_t>(c) * CELLS, ef.x, ef.y, hazard_radius(ef.kind));
    }
    for (const Unit& u : w.frame.units) {
        if (u.owner != w.mem.self_player || u.type != w.t.ids.scanner_sweep) continue;
        const UnitType* t = w.ty(u);
        paint_scan(m, s + static_cast<size_t>(ch::SCANNER) * CELLS, u.x, u.y, std::max(16, t ? t->sight_range : 320));
    }
}

}

std::vector<uint32_t> own_in_production(const World& w) {
    std::vector<uint32_t> n(w.t.units.size(), 0);
    for (const Unit& u : w.frame.units) {
        if (u.owner != w.mem.self_player) continue;
        if (!has(u, fl::COMPLETED) && u.type < n.size()) ++n[u.type];
        for (uint16_t q : u.build_queue)
            if (q < n.size()) ++n[q];
    }
    return n;
}

int32_t cell_of_pixel(float px, float py, int w, int h) {
    auto tile = [](float p, int n) {
        int t = static_cast<int>(std::floor(std::max(p, 0.0f) / 32.0f));
        return std::min(std::min(t, std::max(n, 1) - 1), MAP - 1);
    };
    return tile(py, h) * MAP + tile(px, w);
}

void position_features(float px, float py, int width, int height, float* out) {
    out[0] = px / (static_cast<float>(std::max(width, 1)) * 32.0f);
    out[1] = py / (static_cast<float>(std::max(height, 1)) * 32.0f);
    for (int k = 0; k < 8; ++k)
        for (int axis = 0; axis < 2; ++axis) {
            double a = static_cast<double>(out[axis]) * static_cast<double>(1 << k);
            out[2 + k * 4 + axis * 2] = static_cast<float>(detmath::sin_pi(a));
            out[3 + k * 4 + axis * 2] = static_cast<float>(detmath::cos_pi(a));
        }
}

float* player_features(const UrPlayerStateRec& p, float* out) {
    *out++ = detmath::ln1pf(std::max(p.minerals, 0)) / 10.0f;
    *out++ = detmath::ln1pf(std::max(p.gas, 0)) / 10.0f;
    *out++ = p.supply_used / 400.0f;
    *out++ = p.supply_total / 400.0f;
    *out++ = std::min(400, static_cast<int>(p.supply_total)) / 400.0f;
    for (uint8_t level : p.upgrades) *out++ = level / 3.0f;
    for (int i = 0; i < 47; ++i) *out++ = static_cast<float>((p.tech >> i) & 1u);
    return out;
}

int hazard_radius(EffectKind kind) {
    constexpr int radii[] = {48, 80, 60, 256, 64, 32, 64, 64, 16};
    return radii[static_cast<unsigned>(kind)];
}

bool valid_obs(const UrFeatObs& o) {
    return o.entity_cat && o.entity_cont && o.entity_mask && o.entity_cell && o.entity_pos && o.spatial && o.scalar && o.scalar_cat &&
           o.type_mask && o.unit_cap && o.loc_class_mask && o.entity_id && o.is_building && o.n_cap >= policy::kMinEntityCap;
}

void extract(UrFeat& f, UrFeatObs& o) {
    const World& w = *f.world;
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(w.entities.size(), N_MAX));
    o.n = n;
    o.frame = w.frame.frame;
    o.map_w = static_cast<uint16_t>(w.map.width);
    o.map_h = static_cast<uint16_t>(w.map.height);
    o.last_action_unknown = w.mem.last_action_unknown ? 1 : 0;
    std::memset(o.reserved, 0, sizeof o.reserved);
    std::fill_n(o.entity_cont, static_cast<size_t>(o.n_cap) * ENTITY_CONT, 0.0f);
    f.caps.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        const Entity& e = w.entities[i];
        const Unit& u = e.unit;
        int32_t* cat = o.entity_cat + static_cast<size_t>(i) * ENTITY_CAT;
        cat[0] = u.type;
        cat[1] = e.owner;
        cat[2] = u.order < ORDERS ? u.order : w.t.ids.order_none;
        auto last = w.mem.unit_last_action.find(u.id);
        cat[3] = e.owner == OWNER_SELF && last != w.mem.unit_last_action.end() ? last->second : 0;
        o.entity_cell[i] = cell_of_pixel(u.x, u.y, w.map.width, w.map.height);
        o.entity_pos[i * 2] = u.x;
        o.entity_pos[i * 2 + 1] = u.y;
        o.entity_id[i] = u.id;
        o.is_building[i] = w.ty(u)->is_building() ? 1 : 0;
        o.entity_mask[i] = 1;
        entity(w, e, w.map.width, w.map.height, o.entity_cont + static_cast<size_t>(i) * ENTITY_CONT);
        f.caps[i] = unit_caps(w, e);
        std::copy(f.caps[i].begin(), f.caps[i].end(), o.unit_cap + static_cast<size_t>(i) * K);
    }
    const size_t tail = o.n_cap - n;
    std::fill_n(o.entity_cat + static_cast<size_t>(n) * ENTITY_CAT, tail * ENTITY_CAT, 0);
    std::fill_n(o.entity_mask + n, tail, 0);
    std::fill_n(o.entity_cell + n, tail, 0);
    std::fill_n(o.entity_pos + static_cast<size_t>(n) * 2, tail * 2, 0.0f);
    std::fill_n(o.entity_id + n, tail, 0u);
    std::fill_n(o.is_building + n, tail, 0);
    std::fill_n(o.unit_cap + static_cast<size_t>(n) * K, tail * K, 0);
    f.locs = loc_masks(w);
    f.types = type_mask(w, f.caps, f.locs);
    std::copy(f.locs.begin(), f.locs.end(), o.loc_class_mask);
    std::copy(f.types.begin(), f.types.end(), o.type_mask);
    spatial(w, n, o.spatial);
    scalar(w, o.scalar);
    o.scalar_cat[0] = w.mem.enemy_race;
    o.scalar_cat[1] = w.map.map_family;
    o.scalar_cat[2] = std::clamp(w.map.self_start, 0, 7);
}

uint32_t privileged(const Tables& t, const UrPrivilegedMsg& m, const std::vector<UrTypeCountRec>& completed,
                    const std::vector<UrTypeCountRec>& in_production, float* out) {
    float* p = player_features(m.enemy, out);
    auto count = [](const std::vector<UrTypeCountRec>& list, uint16_t ty) {
        for (const UrTypeCountRec& r : list)
            if (r.type == ty) return static_cast<uint32_t>(r.count);
        return 0u;
    };
    for (uint16_t ty : t.observed_types) {
        *p++ = count_feature(count(completed, ty));
        *p++ = count_feature(count(in_production, ty));
    }
    return static_cast<uint32_t>(p - out);
}

}
