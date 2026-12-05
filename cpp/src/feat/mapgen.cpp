#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <tuple>

#include "core.hpp"

namespace ur::feat {

namespace {

constexpr int CLUSTER_TILES = 10;
constexpr int NO_BUILD = 3;
constexpr size_t MIN_RESOURCES = 4;
constexpr int CHOKE_CLEARANCE = 3;
constexpr int CHOKE_REACH = 12;
constexpr int WALL_RADIUS = 4;
constexpr uint16_t CHK_PROP_RESOURCES = 0x10;
constexpr size_t CHK_UNIT_SIZE = 36;

struct Grid {
    int w, h;
    int idx(int x, int y) const { return x >= 0 && y >= 0 && x < w && y < h ? y * w + x : -1; }
};

struct Res {
    int x, y, w, h;
};

uint16_t le16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

}

bool chk_resources(const Tables& t, const uint8_t* chk, size_t len, std::vector<MapResource>& out) {
    out.clear();
    size_t i = 0;
    while (i + 8 <= len) {
        uint32_t size = le32(chk + i + 4);
        size_t body = i + 8;
        size_t end = std::min(len, body + static_cast<size_t>(size));
        if (std::memcmp(chk + i, "UNIT", 4) == 0) {
            if (size % CHK_UNIT_SIZE != 0) return false;
            for (size_t r = body; r + CHK_UNIT_SIZE <= end; r += CHK_UNIT_SIZE) {
                const uint8_t* p = chk + r;
                uint16_t ty = le16(p + 8);
                uint16_t props = le16(p + 14);
                uint32_t amount = (props & CHK_PROP_RESOURCES) ? le32(p + 20) : 0u;
                const UnitType* ut = t.unit(ty);
                if (ut && ut->is_resource()) out.push_back(MapResource{ty, le16(p + 4), le16(p + 6), amount});
            }
        }
        i = body + size;
    }
    return true;
}

Precompute precompute(const Tables& t, const StaticMap& map, const std::vector<MapResource>& resources) {
    const Grid g{map.w, map.h};
    const int n = g.w * g.h;
    std::vector<uint8_t> walkable(n, 0);
    for (int i = 0; i < n; ++i) {
        int x = i % g.w, y = i / g.w;
        bool all = true;
        for (int dy = 0; dy < 4 && all; ++dy)
            for (int dx = 0; dx < 4 && all; ++dx) all = map.walkable.get(x * 4 + dx, y * 4 + dy);
        walkable[i] = all;
    }
    std::vector<Res> res;
    for (const MapResource& r : resources) {
        const UnitType* ut = t.unit(r.unit_type);
        if (!ut) continue;
        res.push_back(Res{(static_cast<int>(r.x) - ut->dims[0]) / 32, (static_cast<int>(r.y) - ut->dims[1]) / 32, ut->tile_width, ut->tile_height});
    }
    std::vector<uint8_t> no_build(n, 0), occupied(n, 0);
    for (const Res& r : res) {
        for (int ty = r.y - NO_BUILD; ty < r.y + r.h + NO_BUILD; ++ty)
            for (int tx = r.x - NO_BUILD; tx < r.x + r.w + NO_BUILD; ++tx)
                if (int i = g.idx(tx, ty); i >= 0) no_build[i] = 1;
        for (int ty = r.y; ty < r.y + r.h; ++ty)
            for (int tx = r.x; tx < r.x + r.w; ++tx)
                if (int i = g.idx(tx, ty); i >= 0) occupied[i] = 1;
    }

    const size_t none = SIZE_MAX;
    std::vector<size_t> cluster(res.size(), none);
    std::vector<std::vector<size_t>> clusters;
    for (size_t i = 0; i < res.size(); ++i) {
        if (cluster[i] != none) continue;
        size_t id = clusters.size();
        std::vector<size_t> members{i};
        cluster[i] = id;
        for (size_t k = 0; k < members.size(); ++k) {
            const Res a = res[members[k]];
            for (size_t j = 0; j < res.size(); ++j) {
                const Res& b = res[j];
                if (cluster[j] == none && std::max(std::abs(a.x - b.x), std::abs(a.y - b.y)) <= CLUSTER_TILES) {
                    cluster[j] = id;
                    members.push_back(j);
                }
            }
        }
        clusters.push_back(std::move(members));
    }
    auto fits = [&](int x, int y) {
        for (int dy = 0; dy < 3; ++dy)
            for (int dx = 0; dx < 4; ++dx) {
                int i = g.idx(x + dx, y + dy);
                if (i < 0 || !map.buildable.get(x + dx, y + dy) || no_build[i]) return false;
            }
        return true;
    };
    Precompute out;
    out.base_locs = map.start_locations;
    for (const std::vector<size_t>& members : clusters) {
        if (members.size() < MIN_RESOURCES) continue;
        int sx = 0, sy = 0;
        for (size_t m : members) {
            sx += res[m].x;
            sy += res[m].y;
        }
        const int cnt = static_cast<int>(members.size());
        const int cx = sx / cnt, cy = sy / cnt;
        bool known = false;
        for (const Tile& b : out.base_locs)
            if (std::abs(static_cast<int>(b.x) - cx) <= CLUSTER_TILES && std::abs(static_cast<int>(b.y) - cy) <= CLUSTER_TILES) known = true;
        if (known) continue;
        bool found = false;
        int64_t best_s = 0;
        int best_x = 0, best_y = 0;
        for (int y = cy - 14; y <= cy + 14; ++y)
            for (int x = cx - 14; x <= cx + 14; ++x) {
                if (!fits(x, y)) continue;
                int64_t score = 0;
                for (size_t m : members) {
                    int64_t dx = x * 2 + 4 - (res[m].x * 2 + res[m].w), dy = y * 2 + 3 - (res[m].y * 2 + res[m].h);
                    score += dx * dx + dy * dy;
                }
                if (!found || std::make_tuple(score, y, x) < std::make_tuple(best_s, best_y, best_x)) {
                    found = true;
                    best_s = score;
                    best_x = x;
                    best_y = y;
                }
            }
        if (found) out.base_locs.push_back(Tile{static_cast<uint16_t>(best_x), static_cast<uint16_t>(best_y)});
    }

    std::vector<int> clear(n, INT_MAX);
    std::deque<int> q;
    for (int i = 0; i < n; ++i)
        if (!walkable[i] || occupied[i]) {
            clear[i] = 0;
            q.push_back(i);
        }
    for (int y = 0; y < g.h; ++y)
        for (int x = 0; x < g.w; ++x) {
            int i = y * g.w + x;
            if ((x == 0 || y == 0 || x == g.w - 1 || y == g.h - 1) && clear[i] != 0) {
                clear[i] = 1;
                q.push_back(i);
            }
        }
    const int nb[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    while (!q.empty()) {
        int i = q.front();
        q.pop_front();
        int x = i % g.w, y = i / g.w;
        for (const auto& d : nb) {
            int j = g.idx(x + d[0], y + d[1]);
            if (j >= 0 && clear[j] > clear[i] + 1) {
                clear[j] = clear[i] + 1;
                q.push_back(j);
            }
        }
    }
    for (int y = 0; y < g.h; ++y)
        for (int x = 0; x < g.w; ++x) {
            const int c = clear[y * g.w + x];
            if (c == 0 || c > CHOKE_CLEARANCE) continue;
            auto wider = [&](int dx, int dy) {
                for (int k = 1; k <= CHOKE_REACH; ++k) {
                    int j = g.idx(x + dx * k, y + dy * k);
                    if (j < 0) return false;
                    if (clear[j] > c + 1) return true;
                    if (clear[j] > 0) continue;
                    return false;
                }
                return false;
            };
            const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
            bool ridge = false;
            for (const auto& d : dirs) {
                int px = -d[1], py = d[0];
                int a = g.idx(x + px, y + py), b = g.idx(x - px, y - py);
                bool mid = (a < 0 || clear[a] <= c) && (b < 0 || clear[b] <= c);
                if (mid && wider(d[0], d[1]) && wider(-d[0], -d[1])) {
                    ridge = true;
                    break;
                }
            }
            if (ridge) out.chokes.push_back(Tile{static_cast<uint16_t>(x), static_cast<uint16_t>(y)});
        }

    for (const Tile& s : map.start_locations) {
        bool any = false;
        std::tuple<int64_t, int, int> best{};
        Tile pick{};
        for (const Tile& c : out.chokes) {
            int64_t dx = static_cast<int>(c.x) - static_cast<int>(s.x), dy = static_cast<int>(c.y) - static_cast<int>(s.y);
            auto key = std::make_tuple(dx * dx + dy * dy, static_cast<int>(c.y), static_cast<int>(c.x));
            if (!any || key < best) {
                any = true;
                best = key;
                pick = c;
            }
        }
        if (!any) continue;
        for (int y = pick.y - WALL_RADIUS; y <= pick.y + WALL_RADIUS; ++y)
            for (int x = pick.x - WALL_RADIUS; x <= pick.x + WALL_RADIUS; ++x) {
                int i = g.idx(x, y);
                if (i >= 0 && map.buildable.get(x, y) && !occupied[i])
                    out.wall_candidates.push_back(Tile{static_cast<uint16_t>(x), static_cast<uint16_t>(y)});
            }
    }
    out.resources = resources;
    return out;
}

}
