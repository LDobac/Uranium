#include <algorithm>
#include <cmath>

#include "t0.hpp"

namespace ur::t0 {

namespace {

void push_chunks(Cmds& cmds, const std::vector<UnitId>& ids, const CmdOrder& o) {
    for (size_t i = 0; i < ids.size(); i += 12) {
        size_t e = std::min(ids.size(), i + 12);
        cmds.push_back(Command::unit_cmd(std::vector<UnitId>(ids.begin() + static_cast<std::ptrdiff_t>(i), ids.begin() + static_cast<std::ptrdiff_t>(e)), o));
    }
}

const UnitState* find_unit(const Mine& mine, UnitId id) {
    for (const UnitState* u : mine)
        if (u->id == id) return u;
    return nullptr;
}

template <class K>
void sort_by(Mine& v, K key) {
    std::stable_sort(v.begin(), v.end(), [&](const UnitState* a, const UnitState* b) { return key(a) < key(b); });
}

}

bool Brain::react_marines_attack() const { return react && react->marines_attack; }

std::optional<int64_t> Brain::react_guard_radius() const {
    if (react && react->marines_attack) return react->p.marine_radius;
    return std::nullopt;
}

Reserved Brain::react_reserved_sites() const {
    Reserved out;
    if (react) {
        if (react->main_site) out.push_back({*react->main_site, BUNKER});
        if (react->natural) out.push_back({*react->natural, CC});
    }
    for (const auto& r : tp_failed_sites()) out.push_back(r);
    return out;
}

std::optional<Branch> Brain::react_branch() const {
    if (react) return react->branch;
    return std::nullopt;
}

std::vector<UnitId> Brain::react_busy() const {
    std::vector<UnitId> out;
    if (react) {
        out.insert(out.end(), react->pulled.begin(), react->pulled.end());
        out.insert(out.end(), react->repairers.begin(), react->repairers.end());
        if (react->harass) out.insert(out.end(), react->harass->guards.begin(), react->harass->guards.end());
        for (const auto& kv : react->resumers) out.push_back(kv.second.first);
    }
    for (UnitId id : tp_gas_crew()) out.push_back(id);
    return out;
}

std::optional<bool> Brain::react_supply_low(const RawFrame& f, size_t depots) const {
    if (!react) return std::nullopt;
    const ReactParams& p = react->p;
    uint32_t used = f.self_state.supply_used;
    if (depots == 0) return used >= 2 * p.first_depot_supply;
    if (depots == 1) return used >= 2 * p.second_depot_supply;
    return std::nullopt;
}

std::optional<std::pair<size_t, bool>> Brain::react_production(const RawFrame& f, const Mine& mine, size_t prod_count) const {
    if (!react) return std::nullopt;
    const ReactState& r = *react;
    bool rax_done = false;
    for (const UnitState* u : mine)
        if (u->unit_type == BARRACKS && done(*u)) rax_done = true;
    size_t cap;
    if (tp) cap = tp_barracks_cap(mine);
    else if (r.branch == Branch::Defence) cap = 2;
    else if (natural_started(mine) || (!r.natural && rax_done)) cap = 3;
    else cap = 1;
    bool ready = prod_count > 0 || static_cast<uint32_t>(f.self_state.supply_used) >= 2 * r.p.barracks_supply;
    return std::pair<size_t, bool>{cap, ready};
}

bool Brain::natural_started(const Mine& mine) const {
    if (!react || !react->natural) return false;
    Tile n = *react->natural;
    for (const UnitState* u : mine)
        if (is_resource_depot(u->unit_type) && building_tile(*u) == n) return true;
    for (const Pending& p : pending)
        if (p.ty == CC && p.tile == n) return true;
    return false;
}

std::vector<Pos> Brain::own_depots(const Mine& mine) {
    std::vector<Pos> out;
    for (const UnitState* u : mine)
        if (is_resource_depot(u->unit_type)) out.push_back(u->pos);
    return out;
}

std::optional<Pos> Brain::home_depot(const Mine& mine) const {
    std::vector<Pos> depots = own_depots(mine);
    if (home) {
        const Pos* best = min_by(depots, [&](const Pos& d) { return std::tuple<int64_t, Pos>{dist2(d, *home), d}; });
        if (best) return *best;
        return std::nullopt;
    }
    if (depots.empty()) return std::nullopt;
    return depots.front();
}

std::vector<Tile> Brain::other_starts() const {
    std::vector<Tile> out;
    for (Tile s : starts)
        if (!(home && depot_center(s) == *home)) out.push_back(s);
    return out;
}

void Brain::react_observe(const RawFrame& f, const Mine& mine) {
    std::vector<Tile> others = other_starts();
    uint8_t m = me;
    std::optional<Pos> scout_pos;
    if (scout)
        if (const UnitState* s = find_unit(mine, *scout)) scout_pos = s->pos;
    std::vector<Pos> known_hatcheries;
    for (const auto& kv : enemy_buildings)
        if (is_resource_depot(kv.second.second)) known_hatcheries.push_back(kv.second.first);
    if (!react) return;
    ReactState& r = *react;
    const ReactParams p = r.p;
    if (!r.enemy_main) {
        for (Tile s : others) {
            bool found = false;
            for (const auto& kv : enemy_buildings)
                if (within(kv.second.first, depot_center(s), p.main_radius)) found = true;
            if (found) {
                r.enemy_main = s;
                r.stats.main_frame = f.frame;
                break;
            }
        }
    }
    std::vector<Pos> depots = own_depots(mine);
    std::vector<Pos> army;
    for (const UnitState& u : f.units)
        if (is_enemy(u, m) && is_army_type(u.unit_type)) army.push_back(u.pos);
    bool contact = false;
    for (Pos a : army)
        for (Pos d : depots)
            if (within(a, d, p.army_radius)) contact = true;
    if (contact) {
        r.last_contact = f.frame;
        if (!r.stats.contact_frame) r.stats.contact_frame = f.frame;
    }
    for (const UnitState& u : f.units) {
        if (!(is_enemy(u, m) && u.unit_type == SPAWNING_POOL)) continue;
        if (!r.stats.pool_seen_frame) r.stats.pool_seen_frame = f.frame;
        if (!u.has(flags::COMPLETED) && !r.stats.pool_start_frame) r.stats.pool_start_frame = pool_start_frame(f.frame, u.hp);
    }
    if (f.frame < p.judge_until) {
        uint32_t lings = 0;
        for (const UnitState& u : f.units)
            if (is_enemy(u, m) && u.unit_type == ZERGLING) ++lings;
        r.stats.lings_max = std::max(r.stats.lings_max, lings);
    }
    if (!r.stats.bunker_frame)
        for (const UnitState* u : mine)
            if (u->unit_type == BUNKER) {
                r.stats.bunker_frame = f.frame;
                break;
            }
    for (const UnitState& u : f.units)
        if (is_enemy(u, m) && u.unit_type == EXTRACTOR) r.extractor_seen = true;
    RuleContext cx{depots, others, scout_pos, known_hatcheries, r.extractor_seen};
    std::vector<RushRule> rules = rush_rules(p, f, m, cx);
    for (RushRule rule : rules) r.stats.rule_frames.emplace(rule, f.frame);
    size_t marines = 0;
    for (const UnitState* u : mine)
        if (u->unit_type == MARINE && u->has(flags::COMPLETED)) ++marines;
    if (r.branch == Branch::Macro) {
        if (!rules.empty() && marines < p.macro_marines_any) {
            RushRule rule = rules.front();
            r.branch = Branch::Defence;
            r.last_contact = f.frame;
            r.stats.defences += 1;
            if (!r.stats.rush_frame) {
                r.stats.rush_frame = f.frame;
                r.stats.rush_rule = rule;
            }
            std::optional<Pos> main;
            if (home)
                if (const Pos* b = min_by(depots, [&](const Pos& d) { return std::tuple<int64_t, Pos>{dist2(d, *home), d}; })) main = *b;
            std::optional<Pos> natural;
            if (r.natural)
                for (Pos d : depots)
                    if (within(d, depot_center(*r.natural), 1)) {
                        natural = d;
                        break;
                    }
            std::optional<std::tuple<int64_t, Pos>> by_army;
            for (Pos a : army)
                for (Pos d : depots) {
                    std::tuple<int64_t, Pos> t{dist2(a, d), d};
                    if (!by_army || t < *by_army) by_army = t;
                }
            if (by_army) r.def_base = std::get<1>(*by_army);
            else if (natural) r.def_base = natural;
            else r.def_base = main;
        }
    } else if ((marines >= p.macro_marines && f.frame >= r.last_contact + p.macro_quiet) || marines >= p.macro_marines_any) {
        r.branch = Branch::Macro;
        if (!r.stats.macro_frame) r.stats.macro_frame = f.frame;
    }
    size_t outside = 0;
    for (const UnitState* u : mine)
        if (u->unit_type == MARINE && u->has(flags::COMPLETED) && !u->loaded_in) ++outside;
    size_t close = 0;
    for (const UnitState& u : f.units) {
        if (!(is_enemy(u, m) && is_ground_army_type(u.unit_type))) continue;
        for (Pos d : depots)
            if (within(u.pos, d, p.marine_radius)) {
                ++close;
                break;
            }
    }
    r.marines_attack = r.branch == Branch::Defence && close > 0 && outside >= p.marine_ratio * close;
    if (r.marines_attack) r.holding.clear();
    r.stats.branch = r.branch;
}

std::optional<ReactStats> Brain::teacher_stats() const {
    if (react) return react->stats;
    return std::nullopt;
}

bool bunker_order_stale(const ReactParams& p, const Pending& q, const RawFrame& f, const Mine& mine) {
    if (q.ty != BUNKER || f.frame < q.issued + p.bunker_order_expiry) return false;
    for (const UnitState* u : mine)
        if (u->unit_type == BUNKER && within(u->pos, bunker_center(q.tile), 10)) return false;
    for (const UnitState* u : mine)
        if (u->id == q.worker && u->order == ORDER_PLACE_BUILDING && (!u->order_pos || within(*u->order_pos, bunker_center(q.tile), 3))) return false;
    return true;
}

bool clear_of_units(const RawFrame& f, Tile t) {
    Pos s = tile_size(BUNKER);
    int32_t x0 = t.x * 32 - 8, y0 = t.y * 32 - 8;
    int32_t x1 = static_cast<uint16_t>(t.x + s.x) * 32 + 8, y1 = static_cast<uint16_t>(t.y + s.y) * 32 + 8;
    for (const UnitState& u : f.units) {
        bool ground = !u.loaded_in && !is_building(u.unit_type) && !is_resource(u.unit_type) && (!type_known(u.unit_type) || !is_flyer_type(u.unit_type));
        int32_t x = u.pos.x, y = u.pos.y;
        if (ground && x >= x0 && x < x1 && y >= y0 && y < y1) return false;
    }
    return true;
}

std::optional<Tile> Brain::bunker_site(const RawFrame& f, Pos center, Pos to, const Reserved& reserved) const {
    if (!react) return std::nullopt;
    const ReactParams& p = react->p;
    int64_t lo = p.bunker_min * TILE, hi = p.bunker_max * TILE;
    int32_t pad = p.bunker_resource_pad;
    Pos near = toward(center, to, static_cast<double>(p.bunker_min + p.bunker_max) / 2.0);
    auto r = placer.find_padded(BUNKER, near, f.units, reserved, static_cast<int32_t>(p.bunker_max) + 2, pad, [&](Tile t) {
        int64_t d2 = dist2(bunker_center(t), center);
        return d2 >= lo * lo && d2 <= hi * hi && clear_of_units(f, t);
    });
    if (r) return r;
    return placer.find_padded(BUNKER, near, f.units, reserved, 2 * static_cast<int32_t>(BUNKER_SEARCH_MAX), pad,
                              [&](Tile t) { return within(bunker_center(t), center, BUNKER_SEARCH_MAX) && clear_of_units(f, t); });
}

std::optional<Tile> Brain::main_bunker_site(const RawFrame& f, Pos center, Pos to, const Reserved& reserved) const {
    if (!react) return std::nullopt;
    const ReactState& r = *react;
    const ReactParams& p = r.p;
    static const std::vector<Tile> empty;
    const std::vector<Tile>& path = r.main_path ? *r.main_path : empty;
    int64_t near = p.path_near * TILE;
    auto tile_center = [](Tile t) { return P(t.x * 32 + 16, t.y * 32 + 16); };
    int32_t reach = static_cast<int32_t>(p.path_near) + 2;
    auto candidates = [&](int64_t lo, int64_t hi) {
        std::set<Tile> seen;
        std::vector<Tile> cands;
        for (Tile pt : path) {
            Pos pc = tile_center(pt);
            std::vector<std::pair<int64_t, Tile>> ring;
            for (int32_t dy = -reach; dy <= reach; ++dy)
                for (int32_t dx = -reach; dx <= reach; ++dx) {
                    int32_t x = static_cast<int32_t>(pt.x) + dx - 1, y = static_cast<int32_t>(pt.y) + dy;
                    if (x < 0 || y < 0) continue;
                    Tile t = P(x, y);
                    Pos c = bunker_center(t);
                    int64_t d2 = dist2(c, center);
                    if (dist2(c, pc) <= near * near && d2 >= lo * lo && d2 <= hi * hi) ring.push_back({dist2(c, pc), t});
                }
            std::sort(ring.begin(), ring.end());
            for (const auto& [_, t] : ring)
                if (seen.insert(t).second) cands.push_back(t);
        }
        return cands;
    };
    auto site = placer.first_fit(BUNKER, candidates(p.path_min * TILE, p.path_max * TILE), f.units, reserved, p.bunker_resource_pad,
                                 [&](Tile t) { return clear_of_units(f, t); });
    if (site) return site;
    return bunker_site(f, center, to, reserved);
}

void Brain::plan_main_path(const RawFrame& f, Pos base) {
    if (!react || react->main_path) return;
    std::vector<Tile> path;
    if (react->natural) {
        Tile n = *react->natural;
        std::set<Tile> solid;
        for (const UnitState& u : f.units) {
            if (!is_resource(u.unit_type)) continue;
            Tile t = building_tile(u);
            Pos s = tile_size(u.unit_type);
            for (int32_t y = t.y; y < t.y + s.y; ++y)
                for (int32_t x = t.x; x < t.x + s.x; ++x) solid.insert(P(x, y));
        }
        Pos nat = depot_center(n);
        path = ground_path(walkable, P(base.x / 32, base.y / 32), P(nat.x / 32, nat.y / 32), solid);
    }
    react->main_path = path;
}

Pos Brain::bunker_facing(Pos center, std::optional<Pos> outer_of) const {
    if (!react) return map_center;
    const ReactState& r = *react;
    std::vector<Pos> far;
    for (Tile t : r.chokes) {
        Pos c = P(t.x * 32 + 16, t.y * 32 + 16);
        if (dist2(c, center) >= (CHOKE_MIN * TILE) * (CHOKE_MIN * TILE)) far.push_back(c);
    }
    auto len = [](Pos a, Pos b) { return static_cast<int64_t>(std::round(std::sqrt(static_cast<double>(dist2(a, b))))); };
    if (outer_of) {
        Pos m = *outer_of;
        std::vector<Pos> outer;
        for (Pos c : far)
            if (dist2(c, m) > dist2(center, m)) outer.push_back(c);
        const Pos* b = min_by(outer, [&](const Pos& c) { return std::tuple<int64_t, Pos>{dist2(c, center), c}; });
        return b ? *b : map_center;
    }
    if (r.natural) {
        Pos via = depot_center(*r.natural);
        const Pos* b = min_by(far, [&](const Pos& c) { return std::tuple<int64_t, int64_t, Pos>{len(center, c) + len(c, via), dist2(c, center), c}; });
        return b ? *b : via;
    }
    const Pos* b = min_by(far, [&](const Pos& c) { return std::tuple<int64_t, Pos>{dist2(c, center), c}; });
    return b ? *b : map_center;
}

std::pair<int32_t, int32_t> Brain::react_build(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds, int32_t& minerals) {
    plan_main_path(f, base);
    if (!react) return {0, 0};
    const ReactParams p = react->p;
    Branch branch = react->branch;
    std::optional<Tile> natural = react->natural;
    bool main_known = react->enemy_main.has_value();
    bool rax_done = false;
    for (const UnitState* u : mine)
        if (u->unit_type == BARRACKS && done(*u)) rax_done = true;
    auto bunker_near = [&](Pos c) {
        for (const UnitState* u : mine)
            if (u->unit_type == BUNKER && within(u->pos, c, 10)) return true;
        for (const Pending& q : pending)
            if (q.ty == BUNKER && within(bunker_center(q.tile), c, 10)) return true;
        return false;
    };
    auto reserved = [&]() {
        Reserved out;
        for (const Pending& q : pending) out.push_back({q.tile, q.ty});
        if (natural) out.push_back({*natural, CC});
        return out;
    };
    if (!react->main_site) {
        Pos to = bunker_facing(base, std::nullopt);
        Reserved res = reserved();
        std::optional<Tile> site = main_bunker_site(f, base, to, res);
        react->main_site = site;
    }
    if (branch == Branch::Defence) {
        auto [dbase, to] = defence_base(mine, base);
        if (bunker_near(dbase)) return {0, 0};
        if (rax_done && minerals >= cost(BUNKER)) {
            Reserved res = reserved();
            std::optional<Tile> site = dbase == base ? main_bunker_site(f, dbase, to, res) : bunker_site(f, dbase, to, res);
            if (site && order_build_at(BUNKER, *site, f, mine, busy, cmds)) {
                minerals -= cost(BUNKER);
                return {0, 0};
            }
        }
        return {cost(BUNKER), 0};
    }
    if (!natural) return {0, 0};
    Tile n = *natural;
    if (!natural_started(mine)) {
        if (!rax_done || tp) return {0, 0};
        bool expand_ok = main_known || f.frame >= p.expand_hold_until;
        if (expand_ok && minerals >= p.expand_minerals && order_build_at(CC, n, f, mine, busy, cmds)) {
            minerals -= cost(CC);
            if (react && !react->stats.expand_frame) react->stats.expand_frame = f.frame;
            return {0, 0};
        }
        return {0, p.expand_minerals};
    }
    Pos nc = depot_center(n);
    bool nat_done = false;
    for (const UnitState* u : mine)
        if (is_resource_depot(u->unit_type) && building_tile(*u) == n && done(*u)) nat_done = true;
    if (nat_done && f.frame >= p.natural_bunker_from && rax_done && !bunker_near(nc) && minerals >= cost(BUNKER)) {
        Pos to = bunker_facing(nc, home);
        Reserved res = reserved();
        if (auto t = bunker_site(f, nc, to, res))
            if (order_build_at(BUNKER, *t, f, mine, busy, cmds)) minerals -= cost(BUNKER);
    }
    return {0, 0};
}

std::pair<Pos, Pos> Brain::defence_base(const Mine& mine, Pos main) const {
    std::vector<Pos> depots = own_depots(mine);
    std::optional<Pos> chosen;
    if (react && react->def_base)
        for (Pos d : depots)
            if (within(d, *react->def_base, 1)) {
                chosen = d;
                break;
            }
    if (chosen && !within(*chosen, main, 1)) return {*chosen, bunker_facing(*chosen, main)};
    return {main, bunker_facing(main, std::nullopt)};
}

bool Brain::order_build_at(uint16_t ty, Tile tile, const RawFrame& f, const Mine& mine, const std::vector<UnitId>& busy, Cmds& cmds) {
    Pos center = P(tile.x * 32 + 16, tile.y * 32 + 16);
    std::vector<UnitId> jobs = react_busy();
    for (const Pending& q : pending) jobs.push_back(q.worker);
    bool rings = tp.has_value();
    const UnitState* worker = nullptr;
    std::tuple<int64_t, UnitId> wk;
    for (const UnitState* u : mine) {
        if (!(u->unit_type == SCV && u->has(flags::COMPLETED) && !u->has(flags::CARRYING) && !u->has(flags::CONSTRUCTING) && !contains(busy, u->id) &&
              !contains(jobs, u->id)))
            continue;
        std::tuple<int64_t, UnitId> key{pick_key(rings, u->pos, center), u->id};
        if (worker == nullptr || key < wk) {
            worker = u;
            wk = key;
        }
    }
    if (!worker) return false;
    cmds.push_back(Command::build(worker->id, ty, tile));
    pending.push_back(Pending{ty, tile, worker->id, f.frame});
    return true;
}

std::vector<UnitId> Brain::react_reserved_marines(const Mine& mine) const {
    std::optional<Branch> b = react_branch();
    if (!b) return {};
    std::vector<UnitId> out;
    if (*b == Branch::Defence && !react_marines_attack()) {
        for (const UnitState* u : mine)
            if (u->unit_type == MARINE) out.push_back(u->id);
        return out;
    }
    for (const auto& [_, ids] : garrison(mine)) out.insert(out.end(), ids.begin(), ids.end());
    return out;
}

std::vector<std::pair<UnitId, std::vector<UnitId>>> Brain::garrison(const Mine& mine) const {
    if (!react) return {};
    const ReactState& r = *react;
    bool rings = tp.has_value();
    std::set<UnitId> taken;
    std::vector<std::pair<UnitId, std::vector<UnitId>>> out;
    Mine bunkers;
    for (const UnitState* u : mine)
        if (u->unit_type == BUNKER && done(*u)) bunkers.push_back(u);
    sort_by(bunkers, [](const UnitState* b) { return b->id; });
    for (const UnitState* b : bunkers) {
        size_t loaded = 0;
        for (const UnitState* u : mine)
            if (u->loaded_in == b->id) ++loaded;
        size_t want = r.p.load_max > loaded ? r.p.load_max - loaded : 0;
        if (want == 0) continue;
        Mine free;
        for (const UnitState* u : mine)
            if (u->unit_type == MARINE && u->has(flags::COMPLETED) && !u->loaded_in && !taken.count(u->id)) free.push_back(u);
        sort_by(free, [&](const UnitState* u) { return std::tuple<int64_t, UnitId>{pick_key(rings, u->pos, b->pos), u->id}; });
        std::vector<UnitId> ids;
        for (size_t i = 0; i < free.size() && i < want; ++i) ids.push_back(free[i]->id);
        taken.insert(ids.begin(), ids.end());
        if (!ids.empty()) out.push_back({b->id, ids});
    }
    return out;
}

void Brain::react_marines(const RawFrame& f, const Mine& mine, Cmds& cmds) {
    bool aligned = tp.has_value();
    if (!react) return;
    ReactState& r = *react;
    std::erase_if(r.holding, [&](UnitId id) {
        for (const UnitState* u : mine)
            if (u->id == id && !u->loaded_in) return false;
        return true;
    });
    uint32_t every = r.p.retarget;
    Branch branch = r.branch;
    std::optional<uint32_t> last = r.last_marines;
    if (!due_on(aligned, last, f.frame, every)) return;
    bool acted = false;
    for (const auto& [bunker, ids] : garrison(mine)) {
        cmds.push_back(Command::unit_cmd(ids, CmdOrder::with_id(Ord::Load, bunker)));
        acted = true;
    }
    if (branch == Branch::Defence && !react_marines_attack()) acted |= hold_marines(mine, cmds);
    if (acted) react->last_marines = f.frame;
}

bool Brain::hold_marines(const Mine& mine, Cmds& cmds) {
    std::optional<Pos> main = home_depot(mine);
    if (!main) main = home;
    if (!main) return false;
    auto [hm, facing] = defence_base(mine, *main);
    std::set<UnitId> loading;
    for (const auto& [_, ids] : garrison(mine)) loading.insert(ids.begin(), ids.end());
    std::optional<Pos> bunker;
    {
        const UnitState* best = nullptr;
        std::tuple<int64_t, UnitId> bk;
        for (const UnitState* u : mine) {
            if (!(u->unit_type == BUNKER && within(u->pos, hm, 10))) continue;
            std::tuple<int64_t, UnitId> k{dist2(u->pos, hm), u->id};
            if (best == nullptr || k < bk) {
                best = u;
                bk = k;
            }
        }
        if (best) bunker = best->pos;
    }
    std::optional<Pos> planned;
    for (const Pending& q : pending)
        if (q.ty == BUNKER && within(bunker_center(q.tile), hm, 10)) {
            planned = bunker_center(q.tile);
            break;
        }
    std::optional<Pos> b = bunker ? bunker : planned;
    Pos spot = b ? toward(*b, hm, 2.0) : toward(hm, facing, 3.0);
    ReactState& r = *react;
    std::vector<UnitId> walk, hold;
    for (const UnitState* m : mine) {
        if (!(m->unit_type == MARINE && m->has(flags::COMPLETED) && !m->loaded_in && !loading.count(m->id))) continue;
        if (within(m->pos, spot, 3)) {
            if (r.holding.insert(m->id).second) hold.push_back(m->id);
        } else {
            r.holding.erase(m->id);
            walk.push_back(m->id);
        }
    }
    push_chunks(cmds, walk, CmdOrder::with_target(Ord::Move, Target::At(spot)));
    push_chunks(cmds, hold, CmdOrder::bare(Ord::Hold));
    return !(walk.empty() && hold.empty());
}

void Brain::react_scouting(const RawFrame& f, const Mine& mine, const Mine& minerals, Cmds& cmds) {
    if (!react) return;
    int64_t look = react->p.scout_look;
    uint32_t look_max = react->p.scout_look_max;
    std::optional<Tile> main = react->enemy_main;
    std::optional<uint32_t> main_frame = react->stats.main_frame;
    bool depot_ordered = false;
    for (const Pending& q : pending)
        if (q.ty == DEPOT) depot_ordered = true;
    for (const UnitState* u : mine)
        if (u->unit_type == DEPOT || u->unit_type == BARRACKS) depot_ordered = true;
    if (!scout_done && depot_ordered) pick_scout(f, mine);
    if (!scout) return;
    UnitId id = *scout;
    const UnitState* s = find_unit(mine, id);
    if (!s) return;
    std::optional<Pos> target;
    if (main) {
        auto tst = tp_scout_target(f, *s, *main);
        if (tst) {
            target = *tst;
        } else {
            Pos c = depot_center(*main);
            bool looked = within(s->pos, c, look) || (main_frame && f.frame >= *main_frame + look_max);
            if (!looked) target = c;
        }
    } else {
        std::optional<std::tuple<int64_t, Pos>> best;
        for (size_t i = 0; i < starts.size() && i < scouted.size(); ++i) {
            if (scouted[i]) continue;
            Pos p = depot_center(starts[i]);
            std::tuple<int64_t, Pos> k{dist2(p, s->pos), p};
            if (!best || k < *best) best = k;
        }
        if (best) target = std::get<1>(*best);
    }
    if (target) {
        Pos p = *target;
        bool settled = tp && s->has(flags::IDLE) && within(s->pos, p, 3);
        if ((due_on(tp.has_value(), scout_order, f.frame, WAVE_PERIOD) || s->has(flags::IDLE)) && !settled) {
            cmds.push_back(Command::unit_cmd({id}, CmdOrder::with_target(Ord::Move, Target::At(p))));
            scout_order = f.frame;
        }
    } else {
        Pos h = home ? *home : s->pos;
        if (const UnitState* m = nearest(h, minerals)) cmds.push_back(Command::unit_cmd({id}, CmdOrder::with_id(Ord::Gather, m->id)));
        scout.reset();
        scout_done = true;
    }
}

void Brain::pick_scout(const RawFrame& f, const Mine& mine) {
    if (!react) return;
    int64_t main_radius = react->p.main_radius;
    bool was_out = react->scout_out;
    std::vector<Pos> others;
    for (Tile t : other_starts()) others.push_back(depot_center(t));
    std::optional<Pos> h = home;
    auto out_of_main = [&](const UnitState* u) { return h && !within(u->pos, *h, SCOUT_AWAY_TILES); };
    auto heading_out = [&](const UnitState* u) {
        if (u->order == ORDER_MOVE && u->order_pos)
            for (Pos c : others)
                if (within(*u->order_pos, c, main_radius)) return true;
        for (Pos c : others)
            if (within(u->pos, c, SCOUT_AWAY_TILES)) return true;
        return false;
    };
    const UnitState* current = scout ? find_unit(mine, *scout) : nullptr;
    if (scout && !current && was_out) {
        scout.reset();
        scout_done = true;
        return;
    }
    bool just_ordered = !due_on(tp.has_value(), scout_order, f.frame, WAVE_PERIOD);
    std::optional<UnitId> keep;
    if (current && (just_ordered || heading_out(current) || out_of_main(current))) keep = current->id;
    std::optional<UnitId> pick = keep;
    if (!pick) {
        std::vector<UnitId> jobs;
        for (const Pending& q : pending) jobs.push_back(q.worker);
        for (UnitId id : react_busy()) jobs.push_back(id);
        const UnitState* best = nullptr;
        for (const UnitState* u : mine) {
            if (!(u->unit_type == SCV && u->has(flags::COMPLETED) && !u->has(flags::CONSTRUCTING) && !contains(jobs, u->id) && heading_out(u))) continue;
            if (best == nullptr || u->id < best->id) best = u;
        }
        if (best) pick = best->id;
    }
    if (!pick) {
        scout.reset();
        pick = free_worker(mine);
    }
    if (pick != keep) scout_order = 0;
    scout = pick;
    bool out = false;
    if (pick)
        if (const UnitState* u = find_unit(mine, *pick)) out = out_of_main(u);
    if (react) react->scout_out = out;
}

void Brain::react_scvs(const RawFrame& f, const Mine& mine, const Mine& minerals, Cmds& cmds) {
    if (!react) return;
    const ReactParams p = react->p;
    Branch branch = react->branch;
    bool rings = tp.has_value();
    std::optional<Pos> hm = home_depot(mine);
    if (!hm) hm = home;
    auto gather_home = [&](const std::vector<UnitId>& ids, Cmds& out) {
        if (ids.empty() || !hm) return;
        if (const UnitState* m = nearest(*hm, minerals)) push_chunks(out, ids, CmdOrder::with_id(Ord::Gather, m->id));
    };
    auto alive = [&](UnitId id) { return find_unit(mine, id) != nullptr; };
    std::erase_if(react->pulled, [&](UnitId id) { return !alive(id); });
    std::erase_if(react->repairers, [&](UnitId id) { return !alive(id); });
    react_harass(f, mine, minerals, cmds);
    react_resume(f, mine, cmds);

    if (branch == Branch::Macro) {
        std::vector<UnitId> ids = react->pulled;
        ids.insert(ids.end(), react->repairers.begin(), react->repairers.end());
        gather_home(ids, cmds);
        react->pulled.clear();
        react->repairers.clear();
        return;
    }
    uint8_t m = me;
    std::vector<Pos> depots = own_depots(mine);
    std::vector<Pos> bunkers;
    for (const UnitState* u : mine)
        if (u->unit_type == BUNKER) bunkers.push_back(u->pos);
    std::vector<Pos> bases = depots;
    for (Pos d : depots) {
        Mine line;
        for (const UnitState* mm : minerals)
            if (within(mm->pos, d, 10)) line.push_back(mm);
        if (!line.empty()) bases.push_back(centroid(line));
    }
    Mine threats;
    for (const UnitState& u : f.units) {
        if (!(is_enemy(u, m) && is_ground_army_type(u.unit_type) && !u.has(flags::BURROWED))) continue;
        bool near = false;
        for (Pos b : bunkers)
            if (within(u.pos, b, p.pull_bunker)) near = true;
        for (Pos b : bases)
            if (within(u.pos, b, p.pull_base)) near = true;
        if (near) threats.push_back(&u);
    }
    Mine scvs;
    for (const UnitState* u : mine)
        if (u->unit_type == SCV && u->has(flags::COMPLETED)) scvs.push_back(u);
    std::vector<UnitId> pulled = react->pulled, repairers = react->repairers;
    std::optional<uint32_t> last_pull = react->last_pull, last_repair = react->last_repair;
    if (rings) {
        std::set<UnitId> bunker_ids;
        for (const UnitState* u : mine)
            if (u->unit_type == BUNKER) bunker_ids.insert(u->id);
        auto repairing = [&](const UnitState* u) { return u->order == ORDER_REPAIR && u->order_target && bunker_ids.count(*u->order_target); };
        bool fresh = !due_on(true, last_repair, f.frame, p.retarget);
        std::erase_if(repairers, [&](UnitId id) {
            const UnitState* u = find_unit(mine, id);
            return !(u && (fresh || repairing(u)));
        });
        for (const UnitState* u : mine)
            if (u->unit_type == SCV && repairing(u) && !contains(repairers, u->id) && !contains(pulled, u->id)) repairers.push_back(u->id);
        std::sort(repairers.begin(), repairers.end());
    }
    std::set<UnitId> others;
    others.insert(react->repairers.begin(), react->repairers.end());
    if (react->harass) others.insert(react->harass->guards.begin(), react->harass->guards.end());
    for (const auto& kv : react->resumers) others.insert(kv.second.first);
    for (const Pending& q : pending) others.insert(q.worker);
    if (scout) others.insert(*scout);
    bool fresh = !due_on(rings, last_pull, f.frame, p.retarget);
    std::set<UnitId> threat_ids;
    for (const UnitState* u : threats) threat_ids.insert(u->id);
    auto attacking = [&](const UnitState* u) { return contains(ATTACK_ORDERS, u->order) && u->order_target && threat_ids.count(*u->order_target); };
    std::erase_if(pulled, [&](UnitId id) {
        const UnitState* u = find_unit(mine, id);
        return !(u && (fresh || attacking(u) || !(u->has(flags::GATHERING) || u->has(flags::CONSTRUCTING))));
    });
    std::vector<UnitId> joined;
    for (const UnitState* u : scvs)
        if (attacking(u) && !others.count(u->id) && !contains(pulled, u->id)) joined.push_back(u->id);
    pulled.insert(pulled.end(), joined.begin(), joined.end());
    bool pull_acted = false;
    if (threats.empty()) {
        std::vector<UnitId> taken = std::move(pulled);
        pulled.clear();
        gather_home(taken, cmds);
    } else if (due_on(rings, last_pull, f.frame, p.retarget)) {
        const std::vector<Pos>& anchors = bunkers.empty() ? depots : bunkers;
        const UnitState* target = nullptr;
        std::tuple<int64_t, UnitId> tk;
        for (const UnitState* u : threats) {
            int64_t best = 0;
            bool any = false;
            for (Pos a : anchors) {
                int64_t d = dist2(u->pos, a);
                if (!any || d < best) best = d;
                any = true;
            }
            std::tuple<int64_t, UnitId> k{best, u->id};
            if (target == nullptr || k < tk) {
                target = u;
                tk = k;
            }
        }
        size_t want = std::min(p.pull_max, scvs.size() > p.pull_keep ? scvs.size() - p.pull_keep : 0);
        std::vector<UnitId> jobs;
        for (const Pending& q : pending) jobs.push_back(q.worker);
        if (scout) jobs.push_back(*scout);
        jobs.insert(jobs.end(), repairers.begin(), repairers.end());
        for (UnitId id : react_busy())
            if (!contains(pulled, id)) jobs.push_back(id);
        Mine free;
        for (const UnitState* u : scvs)
            if (!u->has(flags::CONSTRUCTING) && !contains(jobs, u->id) && !contains(pulled, u->id)) free.push_back(u);
        sort_by(free, [&](const UnitState* u) { return std::tuple<int64_t, UnitId>{pick_key_id(rings, u->pos, target->pos), u->id}; });
        size_t n = want > pulled.size() ? want - pulled.size() : 0;
        for (size_t i = 0; i < free.size() && i < n; ++i) pulled.push_back(free[i]->id);
        if (pulled.size() > want) {
            std::vector<UnitId> extra(pulled.begin() + static_cast<std::ptrdiff_t>(want), pulled.end());
            pulled.resize(want);
            gather_home(extra, cmds);
        }
        if (!pulled.empty()) {
            cmds.push_back(Command::unit_cmd(pulled, CmdOrder::with_target(Ord::Attack, Target::U(target->id))));
            pull_acted = true;
        }
    }
    bool repair_acted = false;
    if (due_on(rings, last_repair, f.frame, p.retarget)) {
        Mine damaged_list;
        for (const UnitState* u : mine)
            if (u->unit_type == BUNKER && done(*u) && u->hp < BUNKER_HP) damaged_list.push_back(u);
        sort_by(damaged_list, [](const UnitState* b) { return std::tuple<uint16_t, UnitId>{b->hp, b->id}; });
        const UnitState* damaged = nullptr;
        for (const UnitState* b : damaged_list)
            if (static_cast<uint32_t>(b->hp) * 100 < static_cast<uint32_t>(BUNKER_HP) * p.repair_below_pct) {
                damaged = b;
                break;
            }
        if (!damaged && !repairers.empty() && !damaged_list.empty()) damaged = damaged_list.front();
        if (damaged) {
            const UnitState* b = damaged;
            std::vector<UnitId> jobs;
            for (const Pending& q : pending) jobs.push_back(q.worker);
            if (scout) jobs.push_back(*scout);
            jobs.insert(jobs.end(), pulled.begin(), pulled.end());
            for (UnitId id : react_busy())
                if (!contains(repairers, id)) jobs.push_back(id);
            Mine free;
            for (const UnitState* u : scvs)
                if (!u->has(flags::CONSTRUCTING) && !contains(jobs, u->id) && !contains(repairers, u->id)) free.push_back(u);
            sort_by(free, [&](const UnitState* u) { return std::tuple<int64_t, UnitId>{pick_key_id(rings, u->pos, b->pos), u->id}; });
            size_t n = p.repairers > repairers.size() ? p.repairers - repairers.size() : 0;
            for (size_t i = 0; i < free.size() && i < n; ++i) repairers.push_back(free[i]->id);
            if (!repairers.empty()) {
                cmds.push_back(Command::unit_cmd(repairers, CmdOrder::with_id(Ord::Repair, b->id)));
                repair_acted = true;
            }
        } else if (!repairers.empty()) {
            std::vector<UnitId> taken = std::move(repairers);
            repairers.clear();
            gather_home(taken, cmds);
            repair_acted = true;
        }
    }
    react->pulled = pulled;
    react->repairers = repairers;
    if (pull_acted) react->last_pull = f.frame;
    if (repair_acted) react->last_repair = f.frame;
}

void Brain::react_harass(const RawFrame& f, const Mine& mine, const Mine& minerals, Cmds& cmds) {
    uint8_t m = me;
    std::vector<UnitId> builders;
    for (const Pending& q : pending) builders.push_back(q.worker);
    bool aligned = tp.has_value();
    if (!react) return;
    const ReactParams p = react->p;
    Mine workers;
    for (const UnitState& u : f.units)
        if (is_enemy(u, m) && is_worker(u.unit_type)) workers.push_back(&u);
    if (react->harass) {
        Harass& h = *react->harass;
        std::erase_if(h.guards, [&](UnitId id) { return find_unit(mine, id) == nullptr; });
        if (const UnitState* b = find_unit(mine, h.builder)) h.at = b->pos;
        const UnitState* target = nullptr;
        for (const UnitState* w : workers)
            if (w->id == h.target) {
                target = w;
                break;
            }
        if (target && !within(target->pos, h.at, p.harass_release)) target = nullptr;
        if (target && !h.guards.empty()) {
            if (due_on(aligned, h.last_order, f.frame, p.retarget)) {
                cmds.push_back(Command::unit_cmd(h.guards, CmdOrder::with_target(Ord::Attack, Target::U(target->id))));
                h.last_order = f.frame;
            }
            return;
        }
        std::vector<UnitId> guards = std::move(h.guards);
        react->harass.reset();
        if (home && !guards.empty())
            if (const UnitState* mm = nearest(*home, minerals)) cmds.push_back(Command::unit_cmd(guards, CmdOrder::with_id(Ord::Gather, mm->id)));
    }
    const UnitState* builder = nullptr;
    const UnitState* worker = nullptr;
    for (const UnitState* b : mine) {
        if (!(b->unit_type == SCV && b->has(flags::UNDER_ATTACK) && (b->has(flags::CONSTRUCTING) || b->order == ORDER_CONSTRUCTING || contains(builders, b->id))))
            continue;
        const UnitState* best = nullptr;
        std::tuple<int64_t, UnitId> bk;
        for (const UnitState* w : workers) {
            if (!within(w->pos, b->pos, p.harass_radius)) continue;
            std::tuple<int64_t, UnitId> k{dist2(w->pos, b->pos), w->id};
            if (best == nullptr || k < bk) {
                best = w;
                bk = k;
            }
        }
        if (best) {
            builder = b;
            worker = best;
            break;
        }
    }
    if (!builder) return;
    std::set<UnitId> jobs;
    for (UnitId id : react_busy()) jobs.insert(id);
    jobs.insert(builders.begin(), builders.end());
    if (scout) jobs.insert(*scout);
    Mine free;
    for (const UnitState* u : mine)
        if (u->unit_type == SCV && u->has(flags::COMPLETED) && u->has(flags::GATHERING) && !u->has(flags::CONSTRUCTING) && !jobs.count(u->id)) free.push_back(u);
    sort_by(free, [&](const UnitState* u) { return std::tuple<int64_t, UnitId>{dist2(u->pos, worker->pos), u->id}; });
    std::vector<UnitId> guards;
    for (size_t i = 0; i < free.size() && i < p.harass_guards; ++i) guards.push_back(free[i]->id);
    if (guards.empty()) return;
    cmds.push_back(Command::unit_cmd(guards, CmdOrder::with_target(Ord::Attack, Target::U(worker->id))));
    react->harass = Harass{guards, worker->id, builder->id, builder->pos, f.frame};
}

void Brain::react_resume(const RawFrame& f, const Mine& mine, Cmds& cmds) {
    std::vector<UnitId> pend;
    for (const Pending& q : pending) pend.push_back(q.worker);
    if (scout) pend.push_back(*scout);
    std::vector<UnitId> busy = react_busy();
    bool rings = tp.has_value();
    if (!react) return;
    ReactState& r = *react;
    uint32_t after = r.p.resume_after;
    Mine unfinished;
    for (const UnitState* u : mine)
        if (is_building(u->unit_type) && !u->has(flags::COMPLETED)) unfinished.push_back(u);
    auto building = [&](UnitId id) {
        for (const UnitState* u : mine)
            if (u->unit_type == SCV && u->order == ORDER_CONSTRUCTING && u->order_target == id) return true;
        return false;
    };
    std::erase_if(r.orphan_since, [&](const auto& kv) {
        for (const UnitState* u : unfinished)
            if (u->id == kv.first && !building(u->id)) return false;
        return true;
    });
    std::erase_if(r.resumers, [&](const auto& kv) { return !(r.orphan_since.count(kv.first) && find_unit(mine, kv.second.first) != nullptr); });
    std::set<UnitId> taken;
    for (const auto& kv : r.resumers) taken.insert(kv.second.first);
    for (const UnitState* b : unfinished) {
        if (building(b->id)) continue;
        uint32_t since = r.orphan_since.emplace(b->id, f.frame).first->second;
        auto it = r.resumers.find(b->id);
        std::optional<uint32_t> last;
        std::optional<UnitId> prev;
        if (it != r.resumers.end()) {
            last = it->second.second;
            prev = it->second.first;
        }
        if (f.frame < since + after || (last && f.frame < *last + after)) continue;
        const UnitState* best = nullptr;
        std::tuple<int64_t, UnitId> bk;
        for (const UnitState* u : mine) {
            if (!(u->unit_type == SCV && u->has(flags::COMPLETED) && !u->has(flags::CONSTRUCTING) && u->order != ORDER_CONSTRUCTING && !contains(pend, u->id)))
                continue;
            if (!(prev == u->id || (!contains(busy, u->id) && !taken.count(u->id)))) continue;
            std::tuple<int64_t, UnitId> k{pick_key(rings, u->pos, b->pos), u->id};
            if (best == nullptr || k < bk) {
                best = u;
                bk = k;
            }
        }
        if (best) {
            cmds.push_back(Command::unit_cmd({best->id}, CmdOrder::with_target(Ord::RightClick, Target::U(b->id))));
            taken.insert(best->id);
            r.resumers[b->id] = {best->id, f.frame};
        }
    }
}

}
