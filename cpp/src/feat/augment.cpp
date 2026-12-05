#include <algorithm>
#include <cmath>
#include <cstring>

#include "session.hpp"

namespace ur::feat {

namespace {

constexpr int START_FW = 4;
constexpr int START_FH = 3;

void rect(int w, int h, uint32_t sym, int x, int y, int fw, int fh, int& ox, int& oy) {
    ox = (sym & UR_SYM_FLIP_X) ? w - x - fw : x;
    oy = (sym & UR_SYM_FLIP_Y) ? h - y - fh : y;
}

float angle(uint32_t sym, float a) {
    int k = static_cast<int>(std::lround(a * 256.0f));
    if (sym & UR_SYM_FLIP_X) k = 128 - k;
    if (sym & UR_SYM_FLIP_Y) k = -k;
    k = ((k % 256) + 256) % 256;
    return static_cast<float>(k) / 256.0f;
}

void permute(int w, int h, uint32_t sym, const float* src, float* dst) {
    std::fill_n(dst, CELLS, 0.0f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int nx, ny;
            rect(w, h, sym, x, y, 1, 1, nx, ny);
            dst[ny * MAP + nx] = src[y * MAP + x];
        }
}

}

int loc_footprint_w(int c) {
    switch (c) {
        case loc::b43: case loc::cc_slot: case loc::landable_4x3: case loc::refinery_slot: return 4;
        case loc::b32: return 3;
        case loc::b22: return 2;
        default: return 1;
    }
}

int loc_footprint_h(int c) {
    switch (c) {
        case loc::b43: case loc::cc_slot: case loc::landable_4x3: return 3;
        case loc::b32: case loc::b22: case loc::refinery_slot: return 2;
        default: return 1;
    }
}

bool augment_obs(const UrFeat& f, const UrFeatObs& src, UrFeatObs& dst, uint32_t sym) {
    const int w = src.map_w, h = src.map_h;
    if (w <= 0 || h <= 0 || w > MAP || h > MAP || src.n > src.n_cap || dst.n_cap < src.n_cap) return false;
    const size_t nc = src.n_cap;
    const size_t actions = f.tables->actions.size();
    const size_t scalar = scalar_size(*f.tables);
    std::memmove(dst.entity_cat, src.entity_cat, nc * ENTITY_CAT * sizeof(int32_t));
    std::memmove(dst.entity_cont, src.entity_cont, nc * ENTITY_CONT * sizeof(float));
    std::memmove(dst.entity_mask, src.entity_mask, nc);
    std::memmove(dst.entity_cell, src.entity_cell, nc * sizeof(int32_t));
    std::memmove(dst.entity_pos, src.entity_pos, nc * 2 * sizeof(float));
    std::memmove(dst.scalar, src.scalar, scalar * sizeof(float));
    std::memmove(dst.scalar_cat, src.scalar_cat, UR_FEAT_SCALAR_CAT * sizeof(int32_t));
    std::memmove(dst.type_mask, src.type_mask, actions);
    std::memmove(dst.unit_cap, src.unit_cap, nc * K);
    std::memmove(dst.entity_id, src.entity_id, nc * sizeof(uint32_t));
    std::memmove(dst.is_building, src.is_building, nc);
    if (dst.n_cap > src.n_cap) {
        const size_t tail = dst.n_cap - nc;
        std::fill_n(dst.entity_cat + nc * ENTITY_CAT, tail * ENTITY_CAT, 0);
        std::fill_n(dst.entity_cont + nc * ENTITY_CONT, tail * ENTITY_CONT, 0.0f);
        std::fill_n(dst.entity_mask + nc, tail, 0);
        std::fill_n(dst.entity_cell + nc, tail, 0);
        std::fill_n(dst.entity_pos + nc * 2, tail * 2, 0.0f);
        std::fill_n(dst.unit_cap + nc * K, tail * K, 0);
        std::fill_n(dst.entity_id + nc, tail, 0u);
        std::fill_n(dst.is_building + nc, tail, 0);
    }
    dst.n = src.n;
    dst.frame = src.frame;
    dst.map_w = src.map_w;
    dst.map_h = src.map_h;
    dst.last_action_unknown = src.last_action_unknown;
    std::memset(dst.reserved, 0, sizeof dst.reserved);
    for (uint32_t i = 0; i < src.n; ++i) {
        float px = src.entity_pos[i * 2], py = src.entity_pos[i * 2 + 1];
        float nx = (sym & UR_SYM_FLIP_X) ? static_cast<float>(w * 32) - px : px;
        float ny = (sym & UR_SYM_FLIP_Y) ? static_cast<float>(h * 32) - py : py;
        dst.entity_pos[i * 2] = nx;
        dst.entity_pos[i * 2 + 1] = ny;
        dst.entity_cell[i] = cell_of_pixel(nx, ny, w, h);
        float* c = dst.entity_cont + static_cast<size_t>(i) * ENTITY_CONT;
        position_features(nx, ny, w, h, c + CONT_POS);
        if (sym & UR_SYM_FLIP_X) c[CONT_VEL] = -c[CONT_VEL];
        if (sym & UR_SYM_FLIP_Y) c[CONT_VEL + 1] = -c[CONT_VEL + 1];
        c[CONT_ANGLE] = angle(sym, c[CONT_ANGLE]);
    }
    std::vector<float> plane(CELLS);
    for (int c = 0; c < SPATIAL; ++c) {
        const float* s = src.spatial + static_cast<size_t>(c) * CELLS;
        std::copy(s, s + CELLS, plane.begin());
        permute(w, h, sym, plane.data(), dst.spatial + static_cast<size_t>(c) * CELLS);
    }
    std::vector<uint8_t> mask(CELLS);
    for (int l = 0; l < L; ++l) {
        const uint8_t* s = src.loc_class_mask + static_cast<size_t>(l) * CELLS;
        std::copy(s, s + CELLS, mask.begin());
        uint8_t* d = dst.loc_class_mask + static_cast<size_t>(l) * CELLS;
        std::fill_n(d, CELLS, 0);
        const int fw = loc_footprint_w(l), fh = loc_footprint_h(l);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                if (!mask[y * MAP + x] || x + fw > w || y + fh > h) continue;
                int nx, ny;
                rect(w, h, sym, x, y, fw, fh, nx, ny);
                d[ny * MAP + nx] = 1;
            }
    }
    const std::vector<Tile>& starts = f.map.start_locations;
    const int i = std::max(0, src.scalar_cat[2]);
    if (static_cast<size_t>(i) < starts.size() && starts[i].x + START_FW <= w && starts[i].y + START_FH <= h) {
        int nx, ny;
        rect(w, h, sym, starts[i].x, starts[i].y, START_FW, START_FH, nx, ny);
        int64_t best_d = -1;
        int best = 0;
        for (size_t j = 0; j < starts.size(); ++j) {
            int64_t dx = static_cast<int64_t>(starts[j].x) - nx, dy = static_cast<int64_t>(starts[j].y) - ny;
            int64_t d = dx * dx + dy * dy;
            if (best_d < 0 || d < best_d) {
                best_d = d;
                best = static_cast<int>(j);
            }
        }
        dst.scalar_cat[2] = std::min(best, 7);
    }
    return true;
}

int32_t augment_loc(const Tables& t, uint16_t action, int32_t tile, int w, int h, uint32_t sym) {
    if (action >= t.actions.size() || tile < 0 || tile >= CELLS) return UR_FEAT_ERR_ARG;
    const Action& a = t.actions[action];
    if (a.target != Target::Loc) return tile;
    const int fw = loc_footprint_w(a.loc_class), fh = loc_footprint_h(a.loc_class);
    const int x = tile % MAP, y = tile / MAP;
    if (x + fw > w || y + fh > h) return UR_FEAT_ERR_MAP;
    int nx, ny;
    rect(w, h, sym, x, y, fw, fh, nx, ny);
    return ny * MAP + nx;
}

}
