#include <algorithm>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "../layout.hpp"
#include "policy.hpp"
#include "session.hpp"

using namespace ur::feat;

namespace {

template <class T>
concept HasPrivilegedField = requires(T t) { t.privileged; } || requires(T t) { t.summary; } || requires(T t) { t.enemy; };
static_assert(!HasPrivilegedField<UrFeatObs>, "030-AC5: ObsTensors must not carry privileged fields");

template <class T>
bool read_array(const uint8_t* base, uint64_t len, const UrArray& a, std::vector<T>& out) {
    if (a.rec_size < sizeof(T)) return false;
    if (static_cast<uint64_t>(a.off) + static_cast<uint64_t>(a.n) * a.rec_size > len) return false;
    out.resize(a.n);
    for (uint32_t i = 0; i < a.n; ++i) std::memcpy(&out[i], base + a.off + static_cast<size_t>(i) * a.rec_size, sizeof(T));
    return true;
}

std::vector<Tile> tiles(const UrTile* p, uint32_t n) {
    std::vector<Tile> v;
    for (uint32_t i = 0; p && i < n; ++i) v.push_back(Tile{p[i].x, p[i].y});
    return v;
}

bool put_tiles(const std::vector<Tile>& v, UrTile* out, uint32_t cap, uint32_t& n) {
    n = static_cast<uint32_t>(v.size());
    if (v.size() > cap || (!out && !v.empty())) return false;
    for (size_t i = 0; i < v.size(); ++i) out[i] = UrTile{v[i].x, v[i].y};
    return true;
}

std::vector<MapResource> resources_in(const UrMapResource* p, uint32_t n) {
    std::vector<MapResource> v;
    for (uint32_t i = 0; p && i < n; ++i) v.push_back(MapResource{p[i].unit_type, p[i].x, p[i].y, p[i].amount});
    return v;
}

bool put_resources(const std::vector<MapResource>& v, UrMapResource* out, uint32_t cap, uint32_t& n) {
    n = static_cast<uint32_t>(v.size());
    if (v.size() > cap || (!out && !v.empty())) return false;
    for (size_t i = 0; i < v.size(); ++i) out[i] = UrMapResource{v[i].unit_type, v[i].x, v[i].y, 0, v[i].amount};
    return true;
}

bool sym_ok(uint32_t sym) { return (sym & ~(UR_SYM_FLIP_X | UR_SYM_FLIP_Y)) == 0; }

bool map_ok(uint16_t w, uint16_t h) { return w > 0 && h > 0 && w <= MAP && h <= MAP; }

const UrLayoutEntry kFeatLayouts[] = {
    UR_LAYOUT(UrTile, x), UR_LAYOUT(UrTile, y),
    UR_LAYOUT(UrMapResource, unit_type), UR_LAYOUT(UrMapResource, x), UR_LAYOUT(UrMapResource, y), UR_LAYOUT(UrMapResource, reserved),
    UR_LAYOUT(UrMapResource, amount),
    UR_LAYOUT(UrMapPre, base_locs), UR_LAYOUT(UrMapPre, chokes), UR_LAYOUT(UrMapPre, wall_candidates), UR_LAYOUT(UrMapPre, resources),
    UR_LAYOUT(UrMapPre, base_cap), UR_LAYOUT(UrMapPre, choke_cap), UR_LAYOUT(UrMapPre, wall_cap), UR_LAYOUT(UrMapPre, resource_cap),
    UR_LAYOUT(UrMapPre, n_base), UR_LAYOUT(UrMapPre, n_chokes), UR_LAYOUT(UrMapPre, n_walls), UR_LAYOUT(UrMapPre, n_resources),
    UR_LAYOUT(UrFeatDims, schema_version), UR_LAYOUT(UrFeatDims, action_schema_version), UR_LAYOUT(UrFeatDims, n_max),
    UR_LAYOUT(UrFeatDims, entity_cat), UR_LAYOUT(UrFeatDims, entity_cont), UR_LAYOUT(UrFeatDims, spatial), UR_LAYOUT(UrFeatDims, cells),
    UR_LAYOUT(UrFeatDims, scalar), UR_LAYOUT(UrFeatDims, scalar_cat), UR_LAYOUT(UrFeatDims, actions), UR_LAYOUT(UrFeatDims, caps),
    UR_LAYOUT(UrFeatDims, loc_classes), UR_LAYOUT(UrFeatDims, privileged), UR_LAYOUT(UrFeatDims, terran_types),
    UR_LAYOUT(UrFeatDims, observed_types), UR_LAYOUT(UrFeatDims, map_precompute_version),
    UR_LAYOUT(UrFeatObs, entity_cat), UR_LAYOUT(UrFeatObs, entity_cont), UR_LAYOUT(UrFeatObs, entity_mask), UR_LAYOUT(UrFeatObs, entity_cell),
    UR_LAYOUT(UrFeatObs, entity_pos), UR_LAYOUT(UrFeatObs, spatial), UR_LAYOUT(UrFeatObs, scalar), UR_LAYOUT(UrFeatObs, scalar_cat),
    UR_LAYOUT(UrFeatObs, type_mask), UR_LAYOUT(UrFeatObs, unit_cap), UR_LAYOUT(UrFeatObs, loc_class_mask), UR_LAYOUT(UrFeatObs, entity_id),
    UR_LAYOUT(UrFeatObs, is_building), UR_LAYOUT(UrFeatObs, n_cap), UR_LAYOUT(UrFeatObs, n), UR_LAYOUT(UrFeatObs, frame),
    UR_LAYOUT(UrFeatObs, map_w), UR_LAYOUT(UrFeatObs, map_h), UR_LAYOUT(UrFeatObs, last_action_unknown), UR_LAYOUT(UrFeatObs, reserved),
    UR_LAYOUT(UrFeatPrivileged, summary), UR_LAYOUT(UrFeatPrivileged, cap), UR_LAYOUT(UrFeatPrivileged, n), UR_LAYOUT(UrFeatPrivileged, frame),
    UR_LAYOUT(UrFeatPrivileged, reserved),
    UR_LAYOUT(UrFeatAction, action), UR_LAYOUT(UrFeatAction, queued), UR_LAYOUT(UrFeatAction, n_selected), UR_LAYOUT(UrFeatAction, target_unit),
    UR_LAYOUT(UrFeatAction, target_loc), UR_LAYOUT(UrFeatAction, selected),
    UR_LAYOUT(UrFeatCommand, cmd), UR_LAYOUT(UrFeatCommand, has_cmd), UR_LAYOUT(UrFeatCommand, n_units), UR_LAYOUT(UrFeatCommand, units),
};

}

UR_API int32_t ur_feat_new(const char* tables_dir, UrFeat** out) {
    if (!tables_dir || !out) return UR_FEAT_ERR_ARG;
    *out = nullptr;
    try {
        std::string err;
        auto t = load_tables(tables_dir, err);
        if (!t) return UR_FEAT_ERR_TABLES;
        auto f = std::make_unique<UrFeat>();
        f->tables = std::move(t);
        *out = f.release();
        return UR_FEAT_OK;
    } catch (...) {
        return UR_FEAT_ERR_TABLES;
    }
}

UR_API void ur_feat_free(UrFeat* f) { delete f; }

UR_API int32_t ur_feat_dims(const UrFeat* f, UrFeatDims* out) {
    if (!f || !out) return UR_FEAT_ERR_ARG;
    const Tables& t = *f->tables;
    *out = UrFeatDims{};
    out->schema_version = UR_FEAT_SCHEMA_VERSION;
    out->action_schema_version = UR_ACTION_SCHEMA_VERSION;
    out->n_max = N_MAX;
    out->entity_cat = ENTITY_CAT;
    out->entity_cont = ENTITY_CONT;
    out->spatial = SPATIAL;
    out->cells = CELLS;
    out->scalar = scalar_size(t);
    out->scalar_cat = UR_FEAT_SCALAR_CAT;
    out->actions = static_cast<uint32_t>(t.actions.size());
    out->caps = K;
    out->loc_classes = L;
    out->privileged = privileged_size(t);
    out->terran_types = static_cast<uint32_t>(t.terran_types.size());
    out->observed_types = static_cast<uint32_t>(t.observed_types.size());
    out->map_precompute_version = UR_MAP_PRECOMPUTE_VERSION;
    return UR_FEAT_OK;
}

UR_API int32_t ur_feat_begin(UrFeat* f, const void* game_info, uint64_t len, const UrMapPre* pre, int32_t map_family, uint32_t flags) {
    if (!f || !game_info) return UR_FEAT_ERR_ARG;
    try {
        f->begun = false;
        f->world.reset();
        GameInfo gi;
        if (!decode_game_info(game_info, len, gi)) return UR_FEAT_ERR_MSG;
        Precompute p;
        if (pre && ((pre->n_base && !pre->base_locs) || (pre->n_chokes && !pre->chokes) || (pre->n_walls && !pre->wall_candidates) ||
                    (pre->n_resources && !pre->resources)))
            return UR_FEAT_ERR_ARG;
        if (pre) {
            p.base_locs = tiles(pre->base_locs, pre->n_base);
            p.chokes = tiles(pre->chokes, pre->n_chokes);
            p.wall_candidates = tiles(pre->wall_candidates, pre->n_walls);
            p.resources = resources_in(pre->resources, pre->n_resources);
        }
        if (!make_map_info(gi, pre ? &p : nullptr, map_family, f->map)) return UR_FEAT_ERR_MAP;
        memory_init(f->memory, gi, (flags & UR_FEAT_BEGIN_ENEMY_RACE_MASKED) != 0);
        f->memory.replay_labels = (flags & UR_FEAT_BEGIN_REPLAY_LABELS) != 0;
        f->frame = Frame{};
        f->caps.clear();
        f->locs.clear();
        f->types.clear();
        f->begun = true;
        return UR_FEAT_OK;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}

UR_API int32_t ur_feat_step(UrFeat* f, const void* raw_frame, uint64_t len, UrFeatObs* out) {
    if (!f || !raw_frame || !out) return UR_FEAT_ERR_ARG;
    if (!f->begun) return UR_FEAT_ERR_STATE;
    if (out->n_cap < policy::kMinEntityCap) return UR_FEAT_ERR_CAP;
    if (!valid_obs(*out)) return UR_FEAT_ERR_ARG;
    try {
        f->world.reset();
        if (!decode_frame(raw_frame, len, *f->tables, f->frame)) return UR_FEAT_ERR_MSG;
        memory_observe(f->memory, f->frame, *f->tables, f->map);
        f->world = std::make_unique<World>(f->frame, f->memory, f->map, *f->tables);
        extract(*f, *out);
        return UR_FEAT_OK;
    } catch (...) {
        f->world.reset();
        return UR_FEAT_ERR_STATE;
    }
}

UR_API int32_t ur_feat_step_batch(UrFeat* const* fs, const void* const* raw_frames, const uint64_t* lens, UrFeatObs* outs, int32_t* results,
                                  uint32_t n, uint32_t threads) {
    if (n == 0) return UR_FEAT_OK;
    if (!fs || !raw_frames || !lens || !outs || !results) return UR_FEAT_ERR_ARG;
    try {
        std::vector<const UrFeat*> seen;
        for (uint32_t i = 0; i < n; ++i)
            if (fs[i]) seen.push_back(fs[i]);
        std::sort(seen.begin(), seen.end());
        if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) return UR_FEAT_ERR_ARG;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
    auto run = [&](uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; ++i) results[i] = ur_feat_step(fs[i], raw_frames[i], lens[i], &outs[i]);
    };
    uint32_t t = std::clamp<uint32_t>(threads, 1u, n);
    auto lo = [&](uint32_t k) { return static_cast<uint32_t>(uint64_t(n) * k / t); };
    std::vector<std::thread> pool;
    uint32_t k = 1;
    try {
        for (; k < t; ++k) pool.emplace_back(run, lo(k), lo(k + 1));
    } catch (...) {
    }
    run(0, lo(1));
    run(lo(k), n);
    for (std::thread& th : pool) th.join();
    return UR_FEAT_OK;
}

UR_API int32_t ur_feat_record(UrFeat* f, uint16_t action, const uint32_t* units, uint32_t n_units) {
    if (!f || (n_units > 0 && !units)) return UR_FEAT_ERR_ARG;
    if (!f->begun) return UR_FEAT_ERR_STATE;
    if (action >= f->tables->actions.size()) return UR_FEAT_ERR_ARG;
    try {
        f->memory.last_action = action;
        f->memory.last_action_unknown = false;
        for (uint32_t i = 0; i < n_units; ++i) f->memory.unit_last_action[units[i]] = action;
        return UR_FEAT_OK;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}

UR_API int32_t ur_feat_record_unknown(UrFeat* f) {
    if (!f) return UR_FEAT_ERR_ARG;
    if (!f->begun) return UR_FEAT_ERR_STATE;
    if (policy::kUnknownActionZeroOneHot) f->memory.last_action = -1;
    f->memory.last_action_unknown = true;
    if (!policy::kUnknownActionKeepUnitActions) f->memory.unit_last_action.clear();
    return UR_FEAT_OK;
}

UR_API int32_t ur_feat_privileged(const UrFeat* f, const void* msg, uint64_t len, UrFeatPrivileged* out) {
    if (!f || !msg || !out) return UR_FEAT_ERR_ARG;
    const Tables& t = *f->tables;
    if (!out->summary || out->cap < privileged_size(t)) return UR_FEAT_ERR_CAP;
    try {
        if (ur_msg_check(msg, len) != UR_MSG_OK) return UR_FEAT_ERR_MSG;
        UrPrivilegedMsg m;
        std::memcpy(&m, msg, sizeof(UrMsgHeader));
        if (m.header.kind != UR_MSG_PRIVILEGED || len < sizeof m) return UR_FEAT_ERR_MSG;
        std::memcpy(&m, msg, sizeof m);
        const uint8_t* base = static_cast<const uint8_t*>(msg);
        std::vector<UrTypeCountRec> completed, in_production;
        if (!read_array(base, len, m.completed, completed) || !read_array(base, len, m.in_production, in_production)) return UR_FEAT_ERR_MSG;
        out->n = privileged(t, m, completed, in_production, out->summary);
        out->frame = m.frame;
        out->reserved = 0;
        return UR_FEAT_OK;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}

UR_API int32_t ur_feat_augment(const UrFeat* f, const UrFeatObs* src, UrFeatObs* dst, uint32_t sym) {
    if (!f || !src || !dst || !sym_ok(sym) || !valid_obs(*src) || !valid_obs(*dst)) return UR_FEAT_ERR_ARG;
    if (!f->begun) return UR_FEAT_ERR_STATE;
    if (f->map.width != src->map_w || f->map.height != src->map_h) return UR_FEAT_ERR_MAP;
    try {
        return augment_obs(*f, *src, *dst, sym) ? UR_FEAT_OK : UR_FEAT_ERR_ARG;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}

UR_API int32_t ur_feat_augment_loc(const UrFeat* f, uint16_t action, int32_t tile, uint16_t map_w, uint16_t map_h, uint32_t sym) {
    if (!f || !sym_ok(sym) || !map_ok(map_w, map_h) || tile < 0 || tile >= CELLS) return UR_FEAT_ERR_ARG;
    return augment_loc(*f->tables, action, tile, map_w, map_h, sym);
}

UR_API int32_t ur_feat_augment_rect(uint16_t map_w, uint16_t map_h, uint32_t sym, int32_t x, int32_t y, int32_t fw, int32_t fh, int32_t* out_x,
                                    int32_t* out_y) {
    if (!out_x || !out_y || !sym_ok(sym) || !map_ok(map_w, map_h)) return UR_FEAT_ERR_ARG;
    *out_x = (sym & UR_SYM_FLIP_X) ? map_w - x - fw : x;
    *out_y = (sym & UR_SYM_FLIP_Y) ? map_h - y - fh : y;
    return UR_FEAT_OK;
}

UR_API int32_t ur_feat_augment_pixel(uint16_t map_w, uint16_t map_h, uint32_t sym, float x, float y, float* out_x, float* out_y) {
    if (!out_x || !out_y || !sym_ok(sym) || !map_ok(map_w, map_h)) return UR_FEAT_ERR_ARG;
    *out_x = (sym & UR_SYM_FLIP_X) ? static_cast<float>(map_w * 32) - x : x;
    *out_y = (sym & UR_SYM_FLIP_Y) ? static_cast<float>(map_h * 32) - y : y;
    return UR_FEAT_OK;
}

UR_API int32_t ur_feat_augment_grid(uint16_t map_w, uint16_t map_h, uint32_t sym, const float* src, float* dst, uint32_t channels) {
    if (!src || !dst || !sym_ok(sym) || !map_ok(map_w, map_h)) return UR_FEAT_ERR_ARG;
    try {
        std::vector<float> plane(CELLS);
        for (uint32_t c = 0; c < channels; ++c) {
            const float* s = src + static_cast<size_t>(c) * CELLS;
            float* d = dst + static_cast<size_t>(c) * CELLS;
            std::copy(s, s + CELLS, plane.begin());
            std::fill_n(d, CELLS, 0.0f);
            for (int y = 0; y < map_h; ++y)
                for (int x = 0; x < map_w; ++x) {
                    int nx = (sym & UR_SYM_FLIP_X) ? map_w - 1 - x : x;
                    int ny = (sym & UR_SYM_FLIP_Y) ? map_h - 1 - y : y;
                    d[ny * MAP + nx] = plane[y * MAP + x];
                }
        }
        return UR_FEAT_OK;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}

UR_API int32_t ur_map_chk_resources(const UrFeat* f, const void* chk, uint64_t len, UrMapResource* out, uint32_t cap, uint32_t* n) {
    if (!f || (!chk && len) || !n) return UR_FEAT_ERR_ARG;
    try {
        std::vector<MapResource> v;
        if (!chk_resources(*f->tables, static_cast<const uint8_t*>(chk), static_cast<size_t>(len), v)) return UR_FEAT_ERR_MAP;
        return put_resources(v, out, cap, *n) ? UR_FEAT_OK : UR_FEAT_ERR_CAP;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}

UR_API int32_t ur_map_precompute(const UrFeat* f, const void* game_info, uint64_t len, const UrMapResource* resources, uint32_t n_resources,
                                 UrMapPre* out) {
    if (!f || !game_info || !out || (n_resources && !resources)) return UR_FEAT_ERR_ARG;
    try {
        GameInfo gi;
        if (!decode_game_info(game_info, len, gi)) return UR_FEAT_ERR_MSG;
        if (gi.map.w <= 0 || gi.map.h <= 0 || gi.map.w > MAP || gi.map.h > MAP) return UR_FEAT_ERR_MAP;
        Precompute p = precompute(*f->tables, gi.map, resources_in(resources, n_resources));
        bool ok = put_tiles(p.base_locs, out->base_locs, out->base_cap, out->n_base);
        ok = put_tiles(p.chokes, out->chokes, out->choke_cap, out->n_chokes) && ok;
        ok = put_tiles(p.wall_candidates, out->wall_candidates, out->wall_cap, out->n_walls) && ok;
        ok = put_resources(p.resources, out->resources, out->resource_cap, out->n_resources) && ok;
        return ok ? UR_FEAT_OK : UR_FEAT_ERR_CAP;
    } catch (...) {
        return UR_FEAT_ERR_STATE;
    }
}

UR_API uint32_t ur_feat_layout_count(void) { return static_cast<uint32_t>(sizeof(kFeatLayouts) / sizeof(kFeatLayouts[0])); }

UR_API int32_t ur_feat_layout_get(uint32_t index, UrLayoutEntry* out) {
    if (!out || index >= ur_feat_layout_count()) return UR_FEAT_ERR_ARG;
    *out = kFeatLayouts[index];
    return UR_FEAT_OK;
}
