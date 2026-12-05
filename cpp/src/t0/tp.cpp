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

}

void Brain::tp_observe(const RawFrame& f, const Mine& mine) {
    if (!tp) return;
    const TpParams p = tp->p;
    uint8_t m = me;
    std::vector<Tile> others = other_starts();
    std::optional<Pos> scout_pos;
    if (scout)
        if (const UnitState* s = find_unit(mine, *scout)) scout_pos = s->pos;
    std::vector<Pos> depots = own_depots(mine);
    Mine enemies;
    for (const UnitState& u : f.units)
        if (is_enemy(u, m)) enemies.push_back(&u);
    std::optional<Tile> found;
    for (Tile s : others) {
        bool any = false;
        for (const auto& kv : enemy_buildings)
            if (within(kv.second.first, depot_center(s), p.main_radius)) any = true;
        if (any) {
            found = s;
            break;
        }
    }
    std::optional<Pos> hm = home;
    size_t marines = 0;
    for (const UnitState* u : mine)
        if (u->unit_type == MARINE && u->has(flags::COMPLETED)) ++marines;
    size_t tanks = tanks_done(mine);
    TpState& t = *tp;
    if (!t.seen)
        for (const UnitState* u : enemies)
            if (auto r = race_of(u->unit_type)) {
                t.seen = r;
                break;
            }
    Matchup matchup = t.matchup();
    for (const UnitState* u : enemies) {
        if (!(u->unit_type == GATEWAY || u->unit_type == BARRACKS)) continue;
        for (Tile s : others)
            if (within(u->pos, depot_center(s), p.proxy_radius)) t.prod_seen.insert({s, u->unit_type});
    }
    TpContext cx{depots, others, scout_pos, t.prod_seen};
    std::vector<TpRule> rules = tp_rules(p, f, m, cx);
    std::vector<Pos> army;
    for (const UnitState* u : enemies)
        if (is_army_type(u->unit_type)) army.push_back(u->pos);
    bool contact = false;
    for (Pos a : army)
        for (Pos d : depots)
            if (within(a, d, p.army_radius)) contact = true;
    if (!t.stats.bunker_frame)
        for (const UnitState* u : mine)
            if (u->unit_type == BUNKER) {
                t.stats.bunker_frame = f.frame;
                break;
            }
    for (TpRule rule : rules) t.stats.rule_frames.emplace(rule, f.frame);
    ReactState& r = *react;
    if (found && !r.enemy_main) {
        r.enemy_main = found;
        r.stats.main_frame = f.frame;
        t.stats.main_frame = f.frame;
    }
    if (contact) {
        r.last_contact = f.frame;
        if (!t.stats.contact_frame) t.stats.contact_frame = f.frame;
    }
    if (r.branch == Branch::Macro) {
        if (!rules.empty() && tanks < p.macro_tanks_any) {
            TpRule rule = rules.front();
            r.branch = Branch::Defence;
            r.last_contact = f.frame;
            t.stats.defences += 1;
            if (!t.stats.rush_frame) {
                t.stats.rush_frame = f.frame;
                t.stats.rush_rule = rule;
            }
            std::optional<Pos> main;
            if (hm)
                if (const Pos* b = min_by(depots, [&](const Pos& d) { return std::tuple<int64_t, Pos>{dist2(d, *hm), d}; })) main = *b;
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
                    std::tuple<int64_t, Pos> k{dist2(a, d), d};
                    if (!by_army || k < *by_army) by_army = k;
                }
            if (by_army) r.def_base = std::get<1>(*by_army);
            else if (natural) r.def_base = natural;
            else r.def_base = main;
        }
    } else {
        bool calm = marines >= p.macro_marines && tanks >= p.macro_tanks && f.frame >= r.last_contact + p.quiet;
        if (calm || tanks >= p.macro_tanks_any) {
            r.branch = Branch::Macro;
            if (!t.stats.macro_frame) t.stats.macro_frame = f.frame;
        }
    }
    size_t outside = 0;
    for (const UnitState* u : mine)
        if (u->unit_type == MARINE && u->has(flags::COMPLETED) && !u->loaded_in) ++outside;
    size_t close = 0;
    for (const UnitState* u : enemies) {
        if (!is_ground_army_type(u->unit_type)) continue;
        for (Pos d : depots)
            if (within(u->pos, d, r.p.marine_radius)) {
                ++close;
                break;
            }
    }
    bool hold = p.marines_hold_p && matchup == Matchup::Protoss;
    r.marines_attack = r.branch == Branch::Defence && !hold && close > 0 && outside >= r.p.marine_ratio * close;
    if (r.marines_attack) r.holding.clear();
    t.stats.branch = r.branch;
}

std::optional<std::optional<Pos>> Brain::tp_scout_target(const RawFrame& f, const UnitState& s, Tile main) const {
    if (!tp) return std::nullopt;
    const TpParams& p = tp->p;
    if (!tp->stats.main_frame || *tp->stats.main_frame >= p.scout_stay_until) return std::nullopt;
    if (f.frame >= p.scout_stay_until || static_cast<uint32_t>(s.hp) * 100 < SCV_HP * p.scout_hp_pct) return std::optional<Pos>{};
    Pos c = depot_center(main);
    if (f.frame >= p.proxy_from) return std::optional<Pos>{c};
    return std::optional<Pos>{circle_point(c, s.pos, p.scout_circle)};
}

Pos Brain::circle_point(Pos c, Pos pos, int64_t radius) const {
    int64_t r = radius * 32;
    int64_t d = static_cast<int64_t>(std::round(static_cast<double>(r) * 0.70710678118654752440));
    const int64_t offsets[8][2] = {{r, 0}, {d, d}, {0, r}, {-d, d}, {-r, 0}, {-d, -d}, {0, -r}, {d, -d}};
    int64_t k = octant(static_cast<int64_t>(pos.x) - c.x, static_cast<int64_t>(pos.y) - c.y);
    for (int64_t step : {2, 1, 3, 4, 5, 6, 7}) {
        int64_t i = ((k + step) % 8 + 8) % 8;
        int64_t x = static_cast<int64_t>(c.x) + offsets[i][0], y = static_cast<int64_t>(c.y) + offsets[i][1];
        if (x < 0 || y < 0) continue;
        uint16_t ux = static_cast<uint16_t>(x), uy = static_cast<uint16_t>(y);
        if ((ux / 8) < walkable.width && (uy / 8) < walkable.height && walkable.get(ux / 8, uy / 8)) return Pos{ux, uy};
    }
    return c;
}

std::vector<Pos> Brain::stale_cells() const {
    std::vector<std::tuple<uint32_t, uint16_t, uint16_t, Pos>> cells;
    for (uint16_t cy = 0; cy < cells_h; ++cy)
        for (uint16_t cx = 0; cx < cells_w; ++cx) {
            Pos p = P((cx * CELL + CELL / 2) * 32, (cy * CELL + CELL / 2) * 32);
            if (walkable.get(p.x / 8, p.y / 8)) cells.push_back({cell_seen[static_cast<size_t>(cy) * cells_w + cx], cy, cx, p});
        }
    std::sort(cells.begin(), cells.end());
    std::vector<Pos> out;
    for (const auto& c : cells) out.push_back(std::get<3>(c));
    return out;
}

size_t Brain::tanks_done(const Mine& mine) {
    size_t n = 0;
    for (const UnitState* u : mine)
        if (is_tank(u->unit_type) && u->has(flags::COMPLETED)) ++n;
    return n;
}

std::optional<Pos> Brain::tp_tank_spot(const Mine& mine) const {
    if (!tp || !react) return std::nullopt;
    const ReactState& r = *react;
    std::optional<Pos> main = home_depot(mine);
    if (!main) main = home;
    if (!main) return std::nullopt;
    std::optional<Pos> natural;
    if (r.natural)
        for (const UnitState* u : mine)
            if (is_resource_depot(u->unit_type) && building_tile(*u) == *r.natural) {
                natural = u->pos;
                break;
            }
    Pos base = r.branch == Branch::Defence ? defence_base(mine, *main).first : (natural ? *natural : *main);
    std::optional<Pos> built;
    {
        const UnitState* best = nullptr;
        std::tuple<int64_t, UnitId> bk;
        for (const UnitState* u : mine) {
            if (!(u->unit_type == BUNKER && within(u->pos, base, 10))) continue;
            std::tuple<int64_t, UnitId> k{dist2(u->pos, base), u->id};
            if (best == nullptr || k < bk) {
                best = u;
                bk = k;
            }
        }
        if (best) built = best->pos;
    }
    std::optional<Pos> ordered;
    for (const Pending& q : pending)
        if (q.ty == BUNKER && within(bunker_center(q.tile), base, 10)) {
            ordered = bunker_center(q.tile);
            break;
        }
    std::optional<Pos> planned;
    if (r.main_site && within(base, *main, 1)) planned = bunker_center(*r.main_site);
    std::optional<Pos> b = built ? built : ordered ? ordered : planned;
    if (b) return toward(*b, base, tp->p.tank_wait);
    std::optional<Pos> outer;
    if (!within(base, *main, 1)) outer = *main;
    return toward(base, bunker_facing(base, outer), tp->p.tank_wait);
}

void Brain::tp_army(const RawFrame& f, const Mine& mine, const std::vector<UnitId>& kept, Cmds& cmds) {
    if (!tp) return;
    const TpParams p = tp->p;
    std::optional<uint16_t> sieging = tp->order_sieging, unsieging = tp->order_unsieging;
    uint8_t m = me;
    bool researched = (f.self_state.tech & (1ull << TECH_TANK_SIEGE)) != 0;
    std::vector<Pos> enemy_ground;
    for (const UnitState& u : f.units)
        if (is_enemy(u, m) && is_ground_army_type(u.unit_type)) enemy_ground.push_back(u.pos);
    auto near = [&](Pos at, int64_t tiles) {
        for (Pos e : enemy_ground)
            if (within(e, at, tiles)) return true;
        return false;
    };
    Mine tanks;
    for (const UnitState* u : mine)
        if (is_tank(u->unit_type) && u->has(flags::COMPLETED) && !u->loaded_in) tanks.push_back(u);
    TpState& t = *tp;
    std::erase_if(t.quiet, [&](const auto& kv) {
        for (const UnitState* u : tanks)
            if (u->id == kv.first && u->unit_type == SIEGE_TANK_SIEGED) return false;
        return true;
    });
    for (const UnitState* u : tanks) {
        if (u->unit_type != SIEGE_TANK_SIEGED) continue;
        if (near(u->pos, p.unsiege_range)) t.quiet[u->id] = f.frame;
        else t.quiet.emplace(u->id, f.frame);
    }
    std::map<UnitId, uint32_t> quiet = t.quiet;
    Branch branch = react_branch().value_or(Branch::Macro);
    uint32_t marines_all = 0;
    for (const UnitState* u : mine)
        if (u->unit_type == MARINE && u->has(flags::COMPLETED)) ++marines_all;
    uint32_t army_supply = marines_all + 2 * static_cast<uint32_t>(tanks.size());
    bool wave = branch == Branch::Macro &&
                ((tanks.size() >= p.wave_tanks && army_supply >= p.wave_supply) || (f.frame >= p.late_wave_from && army_supply >= p.late_wave_supply));
    if (wave && !tp->stats.wave_frame) tp->stats.wave_frame = f.frame;
    std::vector<Pos> depots = own_depots(mine);
    auto out = [&](const UnitState* u) {
        for (Pos d : depots)
            if (within(u->pos, d, OUT_TILES)) return false;
        return true;
    };
    auto in_group = [&](const UnitState* u) { return wave || out(u); };
    std::optional<Pos> spot = tp_tank_spot(mine);

    std::vector<UnitId> siege, unsiege;
    for (const UnitState* u : tanks) {
        if (u->unit_type == SIEGE_TANK && researched && sieging != u->order && near(u->pos, p.siege_range)) {
            siege.push_back(u->id);
        } else if (u->unit_type == SIEGE_TANK_SIEGED && unsieging != u->order) {
            auto it = quiet.find(u->id);
            bool calm = it != quiet.end() && f.frame >= it->second + p.unsiege_quiet;
            bool to_go = in_group(u) || (spot && !within(u->pos, *spot, 4));
            if (calm && to_go) unsiege.push_back(u->id);
        }
    }
    push_chunks(cmds, siege, CmdOrder::bare(Ord::Siege));
    push_chunks(cmds, unsiege, CmdOrder::bare(Ord::Unsiege));

    if (spot && due_on(true, std::nullopt, f.frame, p.retarget)) {
        Pos s = *spot;
        std::vector<UnitId> home_ids;
        for (const UnitState* u : tanks)
            if (u->unit_type == SIEGE_TANK && !contains(siege, u->id) && sieging != u->order && !in_group(u) && !within(u->pos, s, 4))
                home_ids.push_back(u->id);
        push_chunks(cmds, home_ids, CmdOrder::with_target(Ord::Move, Target::At(s)));
    }

    std::optional<uint32_t> last = tp->last_tanks;
    if (!due_on(true, last, f.frame, p.retarget)) return;
    auto mobile = [&](const UnitState* u) { return u->unit_type == SIEGE_TANK && !contains(siege, u->id) && sieging != u->order; };
    Mine group_tanks;
    for (const UnitState* u : tanks)
        if (in_group(u)) group_tanks.push_back(u);
    Mine group_marines;
    for (const UnitState* u : mine)
        if (u->unit_type == MARINE && u->has(flags::COMPLETED) && !u->loaded_in && !contains(kept, u->id) && in_group(u)) group_marines.push_back(u);
    bool acted = false;
    if (!group_tanks.empty() || !group_marines.empty()) {
        Pos lead = group_tanks.empty() ? centroid(group_marines) : centroid(group_tanks);
        bool any_enemy = false;
        for (const UnitState& u : f.units)
            if (is_enemy(u, m)) any_enemy = true;
        bool all_scouted = true;
        for (bool s : scouted)
            if (!s) all_scouted = false;
        bool hunting = enemy_buildings.empty() && all_scouted && !any_enemy;
        std::vector<Pos> cells = hunting ? stale_cells() : std::vector<Pos>{};
        if (!cells.empty()) {
            std::vector<UnitId> tanks_go;
            for (const UnitState* u : group_tanks)
                if (mobile(u)) tanks_go.push_back(u->id);
            push_chunks(cmds, tanks_go, CmdOrder::with_target(Ord::Attack, Target::At(cells[0])));
            std::vector<UnitId> ids;
            for (const UnitState* u : group_marines) ids.push_back(u->id);
            std::sort(ids.begin(), ids.end());
            for (size_t i = 0, k = 0; i < ids.size(); i += 12, ++k) {
                size_t e = std::min(ids.size(), i + 12);
                cmds.push_back(Command::unit_cmd(std::vector<UnitId>(ids.begin() + static_cast<std::ptrdiff_t>(i), ids.begin() + static_cast<std::ptrdiff_t>(e)),
                                                 CmdOrder::with_target(Ord::Attack, Target::At(cells[k % cells.size()]))));
            }
            acted |= !(tanks_go.empty() && ids.empty());
        } else if (auto tg = attack_target(f, lead)) {
            Pos target = snap(*tg);
            int64_t lead_d = dist2(lead, target);
            int64_t gap = p.group_gap * 32;
            Pos front = snap(toward(lead, target, static_cast<double>(p.group_gap - 2)));
            Mine units;
            for (const UnitState* u : group_tanks)
                if (mobile(u)) units.push_back(u);
            units.insert(units.end(), group_marines.begin(), group_marines.end());
            std::stable_sort(units.begin(), units.end(), [](const UnitState* a, const UnitState* b) { return a->id < b->id; });
            for (size_t i = 0; i < units.size(); i += 12) {
                size_t e = std::min(units.size(), i + 12);
                std::vector<UnitId> wait, go;
                for (size_t j = i; j < e; ++j) {
                    const UnitState* u = units[j];
                    if (dist2(u->pos, lead) > gap * gap && dist2(u->pos, target) < lead_d) wait.push_back(u->id);
                    else go.push_back(u->id);
                }
                if (!go.empty()) cmds.push_back(Command::unit_cmd(go, CmdOrder::with_target(Ord::Attack, Target::At(target))));
                if (!wait.empty()) cmds.push_back(Command::unit_cmd(wait, CmdOrder::with_target(Ord::Attack, Target::At(front))));
            }
            acted |= !units.empty();
        }
    }
    if (acted) tp->last_tanks = f.frame;
}

std::vector<UnitId> Brain::tp_gas_crew() const {
    if (tp) return tp->gas_crew;
    return {};
}

bool Brain::natural_done(const Mine& mine) const {
    if (!react || !react->natural) return false;
    for (const UnitState* u : mine)
        if (is_resource_depot(u->unit_type) && building_tile(*u) == *react->natural && done(*u)) return true;
    return false;
}

void Brain::tp_idle(const RawFrame& f, const Mine& mine) {
    if (!tp) return;
    TpState& t = *tp;
    std::vector<UnitId> idle;
    for (const UnitState* u : mine)
        if (u->unit_type == SCV && u->has(flags::COMPLETED) && u->has(flags::IDLE) && !u->loaded_in) idle.push_back(u->id);
    std::erase_if(t.idle_since, [&](const auto& kv) { return !contains(idle, kv.first); });
    for (UnitId id : idle) t.idle_since.emplace(id, f.frame);
    uint32_t grace = t.p.idle_grace;
    std::map<UnitId, uint32_t> since = t.idle_since;
    std::erase_if(t.failed_sites, [&](const FailedSite& s) { return !(f.frame < s.until); });
    std::vector<FailedSite> failed;
    std::erase_if(pending, [&](const Pending& q) {
        auto it = since.find(q.worker);
        bool is_idle = it != since.end() && f.frame >= it->second + grace;
        if (is_idle) failed.push_back(FailedSite{q.tile, q.ty, f.frame + PENDING_TIMEOUT});
        return is_idle;
    });
    t.failed_sites.insert(t.failed_sites.end(), failed.begin(), failed.end());
}

Reserved Brain::tp_failed_sites() const {
    Reserved out;
    if (tp)
        for (const FailedSite& s : tp->failed_sites) out.push_back({s.tile, s.ty});
    return out;
}

bool Brain::tp_idle_long(UnitId id, uint32_t frame) const {
    if (!tp) return true;
    auto it = tp->idle_since.find(id);
    return it != tp->idle_since.end() && frame >= it->second + tp->p.idle_grace;
}

void Brain::tp_gas(const RawFrame& f, const Mine& mine, Cmds& cmds) {
    if (!tp) return;
    size_t want = tp->p.gas_workers;
    uint32_t every = tp->p.retarget;
    std::optional<uint32_t> last = tp->last_gas;
    const UnitState* refinery = nullptr;
    for (const UnitState* u : mine)
        if (u->unit_type == REFINERY && done(*u) && (refinery == nullptr || u->id < refinery->id)) refinery = u;
    std::vector<UnitId> on_gas;
    for (const UnitState* u : mine)
        if (u->unit_type == SCV && (contains(tp->gas_orders, u->order) || (refinery && u->order_target == refinery->id))) on_gas.push_back(u->id);
    TpState& t = *tp;
    for (UnitId id : on_gas) t.gas_seen[id] = f.frame;
    std::vector<UnitId> minerals;
    for (const UnitState* u : mine)
        if (u->unit_type == SCV && contains(t.mineral_orders, u->order)) minerals.push_back(u->id);
    std::erase_if(t.gas_seen, [&](const auto& kv) {
        return !(contains(on_gas, kv.first) || (f.frame < kv.second + 2 * every && !contains(minerals, kv.first)));
    });
    std::vector<UnitId> crew;
    for (const auto& kv : t.gas_seen) crew.push_back(kv.first);
    t.gas_crew = crew;
    if (refinery) {
        if (t.refinery_since && t.refinery_since->first == refinery->id) {
        } else {
            t.refinery_since = std::pair<UnitId, uint32_t>{refinery->id, f.frame};
        }
    } else {
        t.refinery_since.reset();
    }
    if (!refinery) return;
    bool settled = t.refinery_since && f.frame >= t.refinery_since->second + every;
    if (crew.size() >= want || !settled || !due_on(true, last, f.frame, every)) return;
    std::set<UnitId> jobs;
    for (const Pending& q : pending) jobs.insert(q.worker);
    if (scout) jobs.insert(*scout);
    for (UnitId id : react_busy()) jobs.insert(id);
    Mine free;
    for (const UnitState* u : mine)
        if (u->unit_type == SCV && u->has(flags::COMPLETED) && !u->has(flags::CARRYING) && !u->has(flags::CONSTRUCTING) && !jobs.count(u->id)) free.push_back(u);
    Pos rp = refinery->pos;
    std::stable_sort(free.begin(), free.end(), [&](const UnitState* a, const UnitState* b) {
        return std::tuple<int64_t, UnitId>{pick_key(true, a->pos, rp), a->id} < std::tuple<int64_t, UnitId>{pick_key(true, b->pos, rp), b->id};
    });
    std::vector<UnitId> ids;
    for (size_t i = 0; i < free.size() && i < want - crew.size(); ++i) ids.push_back(free[i]->id);
    if (ids.empty()) return;
    cmds.push_back(Command::unit_cmd(ids, CmdOrder::with_id(Ord::Gather, refinery->id)));
    tp->gas_crew.insert(tp->gas_crew.end(), ids.begin(), ids.end());
    tp->last_gas = f.frame;
}

std::optional<bool> Brain::tp_order_build(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds) {
    Reserved reserved;
    for (const Pending& q : pending) reserved.push_back({q.tile, q.ty});
    for (const auto& r : react_reserved_sites()) reserved.push_back(r);
    std::optional<Tile> tile = place(ty, f, mine, base, reserved);
    if (!tile) return std::nullopt;
    return order_build_at(ty, *tile, f, mine, busy, cmds);
}

std::pair<int32_t, int32_t> Brain::tp_build(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds, int32_t& minerals,
                                            int32_t& gas) {
    if (!tp) return {0, 0};
    const TpParams p = tp->p;
    std::optional<uint32_t> last_shop = tp->last_shop, last_research = tp->last_research;
    Matchup matchup = tp->matchup();
    int32_t hold_all = 0, hold_army = 0;
    auto has = [&](uint16_t ty) {
        for (const UnitState* u : mine)
            if (u->unit_type == ty) return true;
        for (const Pending& q : pending)
            if (q.ty == ty) return true;
        return false;
    };
    bool rax_done = false;
    for (const UnitState* u : mine)
        if (u->unit_type == BARRACKS && done(*u)) rax_done = true;
    uint32_t supply = f.self_state.supply_used;

    if (!has(REFINERY) && has(BARRACKS) && supply >= 2 * p.refinery_supply) {
        if (minerals >= cost(REFINERY)) {
            if (tp_order_build(REFINERY, f, mine, base, busy, cmds) == true) {
                minerals -= cost(REFINERY);
                if (!tp->stats.refinery_frame) tp->stats.refinery_frame = f.frame;
            }
        } else if (place(REFINERY, f, mine, base, {})) {
            hold_all += cost(REFINERY);
        }
    }
    if (!has(FACTORY) && rax_done && gas >= p.factory_gas) {
        if (minerals >= cost(FACTORY)) {
            if (tp_order_build(FACTORY, f, mine, base, busy, cmds) == true) {
                minerals -= cost(FACTORY);
                gas -= gas_cost(FACTORY);
                if (!tp->stats.factory_frame) tp->stats.factory_frame = f.frame;
            }
        } else {
            hold_all += cost(FACTORY);
        }
    }
    const UnitState* factory = nullptr;
    for (const UnitState* u : mine)
        if (u->unit_type == FACTORY && done(*u) && !u->has(flags::LIFTED) && (factory == nullptr || u->id < factory->id)) factory = u;
    bool shop = false;
    for (const UnitState* u : mine)
        if (u->unit_type == MACHINE_SHOP) shop = true;
    if (factory && !factory->has_addon && !shop && !factory->has(flags::TRAINING) && due_on(true, last_shop, f.frame, p.retarget)) {
        if (minerals >= cost(MACHINE_SHOP) && gas >= gas_cost(MACHINE_SHOP)) {
            cmds.push_back(Command::simple(CmdKind::BuildAddon, factory->id, MACHINE_SHOP));
            minerals -= cost(MACHINE_SHOP);
            gas -= gas_cost(MACHINE_SHOP);
            tp->last_shop = f.frame;
            if (!tp->stats.shop_frame) tp->stats.shop_frame = f.frame;
        } else {
            hold_all += cost(MACHINE_SHOP);
        }
    }
    uint64_t bit = 1ull << TECH_TANK_SIEGE;
    bool research_started = ((f.self_state.tech | f.self_state.researching) & bit) != 0;
    const UnitState* shop_done = nullptr;
    for (const UnitState* u : mine)
        if (u->unit_type == MACHINE_SHOP && done(*u) && (shop_done == nullptr || u->id < shop_done->id)) shop_done = u;
    if (shop_done && !research_started && due_on(true, last_research, f.frame, p.retarget)) {
        if (minerals >= 150 && gas >= 150) {
            cmds.push_back(Command::simple(CmdKind::Research, shop_done->id, TECH_TANK_SIEGE));
            minerals -= 150;
            gas -= 150;
            tp->last_research = f.frame;
            if (!tp->stats.siege_frame) tp->stats.siege_frame = f.frame;
        } else {
            hold_all += 150;
        }
    }
    Branch branch = react->branch;
    std::optional<Tile> natural = react->natural;
    uint32_t last_contact = react->last_contact;
    if (natural && !natural_started(mine)) {
        Tile n = *natural;
        size_t tanks = tanks_done(mine);
        bool ready;
        if (branch == Branch::Macro && matchup == Matchup::Protoss) ready = has(FACTORY) && tanks >= p.expand_tanks_p;
        else if (branch == Branch::Macro) ready = tanks >= p.expand_tanks;
        else ready = tanks >= p.expand_tanks && f.frame >= last_contact + p.quiet;
        if (ready) {
            if (minerals >= p.expand_minerals && order_build_at(CC, n, f, mine, busy, cmds)) {
                minerals -= cost(CC);
                if (!tp->stats.expand_frame) tp->stats.expand_frame = f.frame;
            } else if (branch == Branch::Macro && matchup == Matchup::Protoss && f.frame >= p.expand_by) {
                hold_all += p.expand_minerals;
            } else {
                hold_army += p.expand_minerals;
            }
        }
    }
    return {hold_all, hold_army};
}

int32_t Brain::tp_train(const RawFrame& f, const Mine& mine, int32_t& minerals, int32_t& gas, int32_t& supply_free, Cmds& cmds) {
    if (!tp || ((f.self_state.tech | f.self_state.researching) & (1ull << TECH_TANK_SIEGE)) == 0) return 0;
    std::vector<Pos> shops;
    for (const UnitState* u : mine)
        if (u->unit_type == MACHINE_SHOP && done(*u)) shops.push_back(u->pos);
    Mine factories;
    for (const UnitState* u : mine) {
        if (!(u->unit_type == FACTORY && done(*u) && u->has_addon && !u->has(flags::TRAINING) && !u->has(flags::LIFTED))) continue;
        bool near = false;
        for (Pos s : shops)
            if (within(s, u->pos, 4)) near = true;
        if (near) factories.push_back(u);
    }
    std::stable_sort(factories.begin(), factories.end(), [](const UnitState* a, const UnitState* b) { return a->id < b->id; });
    for (const UnitState* fa : factories) {
        if (minerals >= cost(SIEGE_TANK) && gas >= gas_cost(SIEGE_TANK) && supply_free >= supply_cost(SIEGE_TANK)) {
            cmds.push_back(Command::simple(CmdKind::Train, fa->id, SIEGE_TANK));
            minerals -= cost(SIEGE_TANK);
            gas -= gas_cost(SIEGE_TANK);
            supply_free -= supply_cost(SIEGE_TANK);
            if (!tp->stats.tank_frame) tp->stats.tank_frame = f.frame;
        } else if (gas >= gas_cost(SIEGE_TANK) && supply_free >= supply_cost(SIEGE_TANK)) {
            return cost(SIEGE_TANK);
        }
    }
    return 0;
}

std::optional<size_t> Brain::tp_marine_cap(const Mine& mine) const {
    if (!tp) return std::nullopt;
    bool factory = false;
    for (const UnitState* u : mine)
        if (u->unit_type == FACTORY) factory = true;
    for (const Pending& q : pending)
        if (q.ty == FACTORY) factory = true;
    return react_branch() == Branch::Macro && !factory ? tp->p.marines_before_factory : USIZE_MAX;
}

std::optional<size_t> Brain::tp_max_workers(const Mine& mine) const {
    if (!tp) return std::nullopt;
    size_t ccs = 0;
    for (const UnitState* u : mine)
        if (is_resource_depot(u->unit_type) && done(*u)) ++ccs;
    ccs = std::max<size_t>(ccs, 1);
    return std::min(tp->p.scv_per_cc * ccs, tp->p.scv_max);
}

size_t Brain::tp_barracks_cap(const Mine& mine) const {
    if (!tp) return 1;
    size_t macro_cap;
    if (!natural_done(mine)) macro_cap = 1;
    else if (tp->matchup() == Matchup::Protoss) macro_cap = tp->p.barracks_p;
    else macro_cap = tp->p.barracks_t;
    if (react_branch() == Branch::Defence) return std::max(macro_cap, tp->p.barracks_d);
    return macro_cap;
}

}
