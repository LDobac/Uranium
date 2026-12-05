#include <algorithm>
#include <limits>

#include "t0.hpp"

namespace ur::t0 {

namespace {

void push_chunks(Cmds& cmds, const std::vector<UnitId>& ids, const CmdOrder& o) {
    for (size_t i = 0; i < ids.size(); i += 12) {
        size_t e = std::min(ids.size(), i + 12);
        cmds.push_back(Command::unit_cmd(std::vector<UnitId>(ids.begin() + static_cast<std::ptrdiff_t>(i), ids.begin() + static_cast<std::ptrdiff_t>(e)), o));
    }
}

}

Brain::Brain(const GameInfo& info, Kit k, const MapHints& hints) : kit(std::move(k)), placer(info.static_map) {
    me = info.self_player;
    std::optional<Tile> my_start;
    for (const PlayerInfo& p : info.players)
        if (p.is_self) {
            my_start = p.start_tile;
            break;
        }
    starts = info.static_map.start_locations;
    for (Tile s : starts) scouted.push_back(my_start && *my_start == s);
    uint16_t w = info.map_w, h = info.map_h;
    cells_w = static_cast<uint16_t>((w + CELL - 1) / CELL);
    cells_h = static_cast<uint16_t>((h + CELL - 1) / CELL);
    if (my_start) home = depot_center(*my_start);
    map_center = P(w * 16, h * 16);
    if (kit.react) react.emplace(*kit.react, hints, home, starts);
    if (kit.tp) tp.emplace(*kit.tp, info);
    walkable = info.static_map.walkable;
    cell_seen.assign(static_cast<size_t>(cells_w) * cells_h, 0);
}

Brain for_game_hints(const GameInfo& info, Build build, const MapHints& hints) {
    Race race = Race::Terran;
    for (const PlayerInfo& p : info.players)
        if (p.is_self) {
            race = p.race;
            break;
        }
    return Brain(info, Kit::for_build(race, for_lobby(build, info)), hints);
}

std::optional<ReactStats> Brain::react_stats() const {
    if (tp) return std::nullopt;
    return teacher_stats();
}

std::optional<TpStats> Brain::tp_stats() const {
    if (!tp) return std::nullopt;
    return tp->stats;
}

Act Brain::act(const RawFrame& f) {
    Cmds cmds;
    const Kit k = kit;
    update_memory(f);
    Mine mine;
    for (const UnitState& u : f.units)
        if (u.owner == me) mine.push_back(&u);
    auto count = [&](uint16_t ty) {
        size_t n = 0;
        for (const UnitState* u : mine)
            if (u->unit_type == ty) ++n;
        return n;
    };
    auto pending_of = [&](uint16_t ty) {
        size_t n = 0;
        for (const Pending& p : pending)
            if (p.ty == ty) ++n;
        return n;
    };
    Mine minerals_vis;
    for (const UnitState& u : f.units)
        if (is_mineral(u.unit_type)) minerals_vis.push_back(&u);
    std::erase_if(pending, [&](const Pending& p) {
        bool keep = f.frame < p.issued + PENDING_TIMEOUT;
        if (keep)
            for (const UnitState* u : mine)
                if (u->unit_type == p.ty && building_tile(*u) == p.tile) {
                    keep = false;
                    break;
                }
        return !keep;
    });
    if (k.react) std::erase_if(pending, [&](const Pending& p) { return bunker_order_stale(*k.react, p, f, mine); });
    tp_idle(f, mine);

    int32_t minerals = f.self_state.minerals, gas = f.self_state.gas;
    for (const Pending& p : pending) minerals -= cost(p.ty);
    for (const Pending& p : pending) gas -= gas_cost(p.ty);
    int32_t supply_free = static_cast<int32_t>(f.self_state.supply_total) - static_cast<int32_t>(f.self_state.supply_used);
    std::optional<Pos> base;
    if (k.react) base = home_depot(mine);
    else
        for (const UnitState* u : mine)
            if (is_resource_depot(u->unit_type)) {
                base = u->pos;
                break;
            }
    Mine larvae;
    for (const UnitState* u : mine)
        if (u->unit_type == LARVA) larvae.push_back(u);
    size_t prod_count = count(k.production) + pending_of(k.production);
    if (tp) tp_observe(f, mine);
    else react_observe(f, mine);
    std::optional<Branch> branch = react_branch();

    std::erase_if(gas_crew, [&](UnitId id) {
        for (const UnitState* u : mine)
            if (u->id == id) return false;
        return true;
    });
    if (!k.react && scout) {
        bool alive = false;
        for (const UnitState* u : mine)
            if (u->id == *scout) alive = true;
        if (!alive) {
            scout.reset();
            scout_done = true;
        }
    }
    std::optional<UnitId> refinery;
    for (const UnitState* u : mine)
        if (is_refinery(u->unit_type) && done(*u)) {
            refinery = u->id;
            break;
        }
    if (refinery) {
        while (gas_crew.size() < k.gas_workers) {
            std::optional<UnitId> w = free_worker(mine);
            if (!w) break;
            cmds.push_back(Command::unit_cmd({*w}, CmdOrder::with_id(Ord::Gather, *refinery)));
            gas_crew.push_back(*w);
        }
    }
    tp_gas(f, mine, cmds);
    if (k.react) {
        react_scouting(f, mine, minerals_vis, cmds);
        react_scvs(f, mine, minerals_vis, cmds);
    } else {
        if (k.scout && !scout_done && !scout && prod_count > 0) scout = free_worker(mine);
        if (scout) scouting(f, mine, *scout, minerals_vis, cmds);
    }
    std::vector<UnitId> busy;
    for (const Pending& p : pending) busy.push_back(p.worker);
    for (UnitId id : gas_crew) busy.push_back(id);
    if (scout) busy.push_back(*scout);
    for (UnitId id : react_busy()) busy.push_back(id);

    for (const UnitState* w : mine) {
        if (!(w->unit_type == k.worker && w->has(flags::COMPLETED) && w->has(flags::IDLE))) continue;
        bool on_gas = contains(gas_crew, w->id);
        if (contains(busy, w->id) && !on_gas) continue;
        if (!tp_idle_long(w->id, f.frame)) continue;
        if (w->has(flags::CARRYING)) cmds.push_back(Command::unit_cmd({w->id}, CmdOrder::bare(Ord::ReturnCargo)));
        else if (on_gas && refinery) cmds.push_back(Command::unit_cmd({w->id}, CmdOrder::with_id(Ord::Gather, *refinery)));
        else if (const UnitState* m = nearest(w->pos, minerals_vis)) cmds.push_back(Command::unit_cmd({w->id}, CmdOrder::with_id(Ord::Gather, m->id)));
    }

    size_t supply_prod = prod_count + (tp ? count(FACTORY) : 0);
    bool supply_low = f.self_state.supply_total < 400 && supply_free <= 4 + 4 * static_cast<int32_t>(supply_prod);
    if (!k.supply.larva) {
        uint16_t ty = k.supply.ty;
        size_t in_progress = pending_of(ty);
        for (const UnitState* u : mine)
            if (u->unit_type == ty && !u->has(flags::COMPLETED)) ++in_progress;
        size_t depots = count(ty) + pending_of(ty);
        bool low = react_supply_low(f, depots).value_or(supply_low);
        if (low && in_progress == 0 && minerals >= cost(ty) && base) {
            if (order_build(ty, f, mine, *base, busy, cmds)) minerals -= cost(ty);
        }
    } else {
        uint16_t ty = k.supply.ty;
        if (supply_low && f.frame >= last_supply_order + 24 * 16 && minerals >= cost(ty) && !larvae.empty()) {
            const UnitState* l = larvae.back();
            larvae.pop_back();
            cmds.push_back(Command::simple(CmdKind::Train, l->id, ty));
            last_supply_order = f.frame;
            minerals -= cost(ty);
        }
    }

    int32_t hold_all = 0, hold_army = 0;
    if (base) std::tie(hold_all, hold_army) = react_build(f, mine, *base, busy, cmds, minerals);
    if (base && tp) {
        auto [all, army] = tp_build(f, mine, *base, busy, cmds, minerals, gas);
        hold_all += all;
        hold_army += army;
    }

    size_t workers = count(k.worker);
    std::pair<size_t, bool> cr = react_production(f, mine, prod_count)
                                     .value_or(std::pair<size_t, bool>{k.production_cap, workers >= k.production_at_workers[std::min<size_t>(prod_count, 2)]});
    size_t cap = cr.first;
    bool ready = cr.second;
    int32_t budget = prod_count > 0 ? minerals - hold_all : minerals;
    size_t prod_after = prod_count;
    if (prod_count < cap && ready && budget >= cost(k.production)) {
        if (base && order_build(k.production, f, mine, *base, busy, cmds)) {
            minerals -= cost(k.production);
            prod_after += 1;
        }
    }
    int32_t hold_workers = branch == Branch::Defence && prod_after < cap ? cost(k.production) : 0;

    bool prod_ready = false;
    for (const UnitState* u : mine)
        if (u->unit_type == k.production && u->has(flags::COMPLETED)) prod_ready = true;
    bool tech_done = true;
    for (uint16_t ty : k.tech) {
        bool have = false;
        for (const UnitState* u : mine)
            if (u->unit_type == ty && done(*u)) have = true;
        if (have) continue;
        tech_done = false;
        bool started = count(ty) > 0 || pending_of(ty) > 0;
        if (prod_ready && !started) {
            if (minerals >= cost(ty) && gas >= gas_cost(ty) && base && order_tech(ty, f, mine, *base, busy, cmds)) gas -= gas_cost(ty);
            minerals -= cost(ty);
        }
        break;
    }

    bool tech_ready = tech_done;
    if (!tech_ready) {
        tech_ready = true;
        for (uint16_t t : k.tech) {
            if (is_refinery(t)) continue;
            bool have = false;
            for (const UnitState* u : mine)
                if (u->unit_type == t && done(*u)) have = true;
            if (!have) {
                tech_ready = false;
                break;
            }
        }
    }
    std::optional<Special> special = tech_ready ? k.special : std::nullopt;
    size_t army_n = count(k.army);
    size_t army_cap = tp_marine_cap(mine).value_or(k.army_cap);
    size_t max_workers = tp_max_workers(mine).value_or(k.max_workers);
    minerals -= hold_all;
    if (k.supply.larva) {
        while (!larvae.empty()) {
            const UnitState* l = larvae.back();
            larvae.pop_back();
            if (special && special->producer == LARVA) {
                uint16_t sp = special->unit;
                if (count(sp) < special->cap && minerals >= cost(sp) && gas >= gas_cost(sp) && supply_free >= supply_cost(sp)) {
                    cmds.push_back(Command::simple(CmdKind::Train, l->id, sp));
                    minerals -= cost(sp);
                    gas -= gas_cost(sp);
                    supply_free -= supply_cost(sp);
                    continue;
                }
            }
            uint16_t ty;
            if (prod_ready && workers >= std::min<size_t>(k.max_workers, 9) && army_n < k.army_cap) ty = k.army;
            else if (workers < k.max_workers) ty = k.worker;
            else break;
            if (minerals < cost(ty) || supply_free < 2) break;
            cmds.push_back(Command::simple(CmdKind::Train, l->id, ty));
            minerals -= cost(ty);
            supply_free -= 2;
            if (ty == k.army) army_n += 1;
        }
    } else {
        size_t w = workers;
        for (const UnitState* d : mine) {
            if (!(is_resource_depot(d->unit_type) && d->has(flags::COMPLETED) && !d->has(flags::TRAINING) && !d->has(flags::LIFTED))) continue;
            if (w < max_workers && minerals - hold_workers >= 50 && supply_free >= 2) {
                cmds.push_back(Command::simple(CmdKind::Train, d->id, k.worker));
                minerals -= 50;
                supply_free -= 2;
                if (tp) w += 1;
            }
        }
        hold_army += tp_train(f, mine, minerals, gas, supply_free, cmds);
        std::vector<UnitId> used;
        if (special && special->producer != LARVA) {
            uint16_t producer = special->producer, sp = special->unit;
            size_t queued = 0;
            for (const UnitState* u : mine)
                if (u->unit_type == producer)
                    for (uint16_t q : u->build_queue)
                        if (q == sp) ++queued;
            size_t have = count(sp) + queued;
            for (const UnitState* p : mine) {
                if (!(p->unit_type == producer && done(*p) && !p->has(flags::TRAINING) && !p->has(flags::LIFTED))) continue;
                if (have < special->cap && minerals >= cost(sp) && gas >= gas_cost(sp) && supply_free >= supply_cost(sp)) {
                    cmds.push_back(Command::simple(CmdKind::Train, p->id, sp));
                    minerals -= cost(sp);
                    gas -= gas_cost(sp);
                    supply_free -= supply_cost(sp);
                    have += 1;
                    used.push_back(p->id);
                }
            }
        }
        for (const UnitState* p : mine) {
            if (!(p->unit_type == k.production && p->has(flags::COMPLETED) && !p->has(flags::TRAINING) && !p->has(flags::LIFTED) && !contains(used, p->id)))
                continue;
            if (army_n < army_cap && minerals - hold_army >= cost(k.army) && supply_free >= 2) {
                cmds.push_back(Command::simple(CmdKind::Train, p->id, k.army));
                minerals -= cost(k.army);
                supply_free -= 2;
                army_n += 1;
            }
        }
    }

    std::vector<UnitId> kept = react_reserved_marines(mine);
    if (tp) {
        bool guard_on = k.defend && (branch != Branch::Defence || react_marines_attack());
        std::vector<UnitId> owned = kept;
        if (base && guard_on)
            if (auto g = guard_order(f, mine, *base, kept)) owned.insert(owned.end(), g->second.begin(), g->second.end());
        tp_army(f, mine, owned, cmds);
    } else if (k.tactic == Tactic::Waves && branch == Branch::Defence) {
    } else if (k.tactic == Tactic::Waves) {
        Mine army;
        for (const UnitState* u : mine)
            if (u->unit_type == k.attacker && u->has(flags::COMPLETED) && !u->loaded_in && !contains(kept, u->id)) army.push_back(u);
        if (army.size() >= k.first_wave && f.frame >= last_wave + WAVE_PERIOD) {
            Pos from = centroid(army);
            if (auto target = attack_target(f, from)) {
                std::vector<UnitId> ids;
                for (const UnitState* u : army) ids.push_back(u->id);
                push_chunks(cmds, ids, CmdOrder::with_target(Ord::Attack, Target::At(*target)));
                last_wave = f.frame;
            }
        }
    } else {
        if (base) drop_step(f, mine, *base, cmds);
    }
    if (k.defend && (branch != Branch::Defence || react_marines_attack())) {
        if (base) defend(f, mine, *base, kept, cmds);
    }
    react_marines(f, mine, cmds);

    Act a;
    a.cmds = std::move(cmds);
    a.advance_frames = STEP_FRAMES;
    return a;
}

void Brain::update_memory(const RawFrame& f) {
    for (const UnitState& u : f.units)
        if (u.owner != me && is_building(u.unit_type) && !is_neutral_owner(u.owner)) enemy_buildings[u.id] = {u.pos, u.unit_type};
    std::set<UnitId> seen;
    for (const UnitState& u : f.units) seen.insert(u.id);
    std::erase_if(enemy_buildings, [&](const auto& kv) {
        Pos pos = kv.second.first;
        return !(seen.count(kv.first) || !f.visibility.get(pos.x / 32, pos.y / 32));
    });
    for (size_t i = 0; i < starts.size(); ++i)
        if (f.visibility.get(static_cast<uint16_t>(starts[i].x + 2), static_cast<uint16_t>(starts[i].y + 1))) scouted[i] = true;
    for (uint16_t cy = 0; cy < cells_h; ++cy)
        for (uint16_t cx = 0; cx < cells_w; ++cx)
            if (f.visibility.get(static_cast<uint16_t>(cx * CELL + CELL / 2), static_cast<uint16_t>(cy * CELL + CELL / 2)))
                cell_seen[static_cast<size_t>(cy) * cells_w + cx] = f.frame;
}

std::optional<Pos> Brain::attack_target(const RawFrame& f, Pos from) {
    const std::pair<Pos, uint16_t>* best_b = nullptr;
    for (const auto& kv : enemy_buildings)
        if (best_b == nullptr || dist2(kv.second.first, from) < dist2(best_b->first, from)) best_b = &kv.second;
    if (best_b) return best_b->first;
    for (size_t i = 0; i < scouted.size(); ++i)
        if (!scouted[i]) return P(starts[i].x * 32 + 64, starts[i].y * 32 + 48);
    const UnitState* enemy = nullptr;
    for (const UnitState& u : f.units)
        if (u.owner != me && !is_neutral_owner(u.owner) && (enemy == nullptr || dist2(u.pos, from) < dist2(enemy->pos, from))) enemy = &u;
    if (enemy) return enemy->pos;
    std::optional<std::pair<uint32_t, Pos>> best;
    for (uint16_t cy = 0; cy < cells_h; ++cy)
        for (uint16_t cx = 0; cx < cells_w; ++cx) {
            Pos p = P((cx * CELL + CELL / 2) * 32, (cy * CELL + CELL / 2) * 32);
            if (!walkable.get(p.x / 8, p.y / 8)) continue;
            uint32_t seen = cell_seen[static_cast<size_t>(cy) * cells_w + cx];
            if (!best || seen < best->first) best = std::pair<uint32_t, Pos>{seen, p};
        }
    if (best) return best->second;
    return std::nullopt;
}

std::optional<Pos> Brain::drop_target(const RawFrame& f, Pos from) {
    const std::pair<Pos, uint16_t>* best = nullptr;
    for (const auto& kv : enemy_buildings)
        if (is_resource_depot(kv.second.second) && (best == nullptr || dist2(kv.second.first, from) < dist2(best->first, from))) best = &kv.second;
    if (best) return best->first;
    return attack_target(f, from);
}

std::optional<Tile> Brain::place(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const Reserved& reserved) const {
    if (is_refinery(ty)) {
        const UnitState* best = nullptr;
        for (const UnitState& u : f.units) {
            if (u.unit_type != GEYSER) continue;
            Tile bt = building_tile(u);
            bool taken = false;
            for (const auto& r : reserved)
                if (r.first == bt) taken = true;
            if (taken || !(dist2(u.pos, base) < 12 * 32 * 12 * 32)) continue;
            if (best == nullptr || dist2(u.pos, base) < dist2(best->pos, base)) best = &u;
        }
        if (best) return building_tile(*best);
        return std::nullopt;
    }
    if (kit.race == Race::Protoss && ty != PYLON) {
        std::vector<Pos> pylons;
        for (const UnitState* u : mine)
            if (u->unit_type == PYLON && u->has(flags::COMPLETED)) pylons.push_back(u->pos);
        Pos s = tile_size(ty);
        for (Pos py : pylons) {
            auto r = placer.find_where(ty, py, f.units, reserved, 8, [&](Tile t) {
                double cx = static_cast<double>(static_cast<uint16_t>(t.x * 32 + s.x * 16)) - static_cast<double>(py.x);
                double cy = static_cast<double>(static_cast<uint16_t>(t.y * 32 + s.y * 16)) - static_cast<double>(py.y);
                double a = cx / 224.0, b = cy / 128.0;
                double aa = a * a;
                double bb = b * b;
                return aa + bb <= 1.0;
            });
            if (r) return r;
        }
        return std::nullopt;
    }
    if (kit.race == Race::Zerg) {
        Pos s = tile_size(ty);
        return placer.find_where(ty, base, f.units, reserved, 10, [&](Tile t) {
            for (int32_t y = t.y; y < t.y + s.y; ++y)
                for (int32_t x = t.x; x < t.x + s.x; ++x)
                    if (!f.creep.get(x, y)) return false;
            return true;
        });
    }
    return placer.find(ty, base, f.units, reserved);
}

bool Brain::order_build(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds) {
    Reserved reserved;
    for (const Pending& p : pending) reserved.push_back({p.tile, p.ty});
    for (const auto& r : react_reserved_sites()) reserved.push_back(r);
    std::optional<Tile> tile = place(ty, f, mine, base, reserved);
    if (!tile) return false;
    Pos center = P(tile->x * 32 + 16, tile->y * 32 + 16);
    bool skip_constructing = !kit.tech.empty() || kit.tp.has_value();
    const UnitState* worker = nullptr;
    std::tuple<int64_t, UnitId> wk;
    for (const UnitState* u : mine) {
        if (!(u->unit_type == kit.worker && u->has(flags::COMPLETED) && !u->has(flags::CARRYING) && !contains(busy, u->id))) continue;
        if (skip_constructing && u->has(flags::CONSTRUCTING)) continue;
        std::tuple<int64_t, UnitId> key = tp ? std::tuple<int64_t, UnitId>{pick_key(true, u->pos, center), u->id}
                                             : std::tuple<int64_t, UnitId>{dist2(u->pos, center), 0};
        if (worker == nullptr || key < wk) {
            worker = u;
            wk = key;
        }
    }
    if (!worker) return false;
    cmds.push_back(Command::build(worker->id, ty, *tile));
    pending.push_back(Pending{ty, *tile, worker->id, f.frame});
    return true;
}

bool Brain::order_tech(uint16_t ty, const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& busy, Cmds& cmds) {
    if (ty == CONTROL_TOWER) {
        const UnitState* s = nullptr;
        for (const UnitState* u : mine)
            if (u->unit_type == STARPORT && done(*u) && !u->has_addon) {
                s = u;
                break;
            }
        if (!s) return false;
        cmds.push_back(Command::simple(CmdKind::BuildAddon, s->id, ty));
        pending.push_back(Pending{ty, addon_tile(building_tile(*s)), s->id, f.frame});
        return true;
    }
    if (ty != LAIR) return order_build(ty, f, mine, base, busy, cmds);
    const UnitState* h = nullptr;
    for (const UnitState* u : mine)
        if (u->unit_type == HATCHERY && done(*u)) {
            h = u;
            break;
        }
    if (!h) return false;
    cmds.push_back(Command::simple(CmdKind::Morph, h->id, LAIR));
    pending.push_back(Pending{ty, building_tile(*h), h->id, f.frame});
    return true;
}

std::optional<UnitId> Brain::free_worker(const Mine& mine) const {
    std::vector<UnitId> jobs = react_busy();
    auto is_busy = [&](UnitId id) {
        for (const Pending& p : pending)
            if (p.worker == id) return true;
        return contains(gas_crew, id) || scout == id || contains(jobs, id);
    };
    const UnitState* best = nullptr;
    for (const UnitState* u : mine) {
        if (!(u->unit_type == kit.worker && u->has(flags::COMPLETED) && !u->has(flags::CARRYING) && !u->has(flags::CONSTRUCTING) && !is_busy(u->id))) continue;
        if (best == nullptr || u->id < best->id) best = u;
    }
    if (best) return best->id;
    return std::nullopt;
}

void Brain::scouting(const RawFrame& f, const Mine& mine, UnitId id, const Mine& minerals, Cmds& cmds) {
    const UnitState* s = nullptr;
    for (const UnitState* u : mine)
        if (u->id == id) {
            s = u;
            break;
        }
    if (!s) return;
    std::optional<Pos> next;
    for (size_t i = 0; i < starts.size() && i < scouted.size(); ++i) {
        if (scouted[i]) continue;
        Pos p = P(starts[i].x * 32 + 64, starts[i].y * 32 + 48);
        if (!next || dist2(p, s->pos) < dist2(*next, s->pos)) next = p;
    }
    if (next && enemy_buildings.empty()) {
        if (f.frame >= scout_order + WAVE_PERIOD || s->has(flags::IDLE)) {
            cmds.push_back(Command::unit_cmd({id}, CmdOrder::with_target(Ord::Move, Target::At(*next))));
            scout_order = f.frame;
        }
    } else {
        if (const UnitState* m = nearest(s->pos, minerals)) cmds.push_back(Command::unit_cmd({id}, CmdOrder::with_id(Ord::Gather, m->id)));
        scout.reset();
        scout_done = true;
    }
}

void Brain::drop_step(const RawFrame& f, const Mine& mine, Pos base, Cmds& cmds) {
    auto unit = [&](UnitId id) -> const UnitState* {
        for (const UnitState* u : mine)
            if (u->id == id) return u;
        return nullptr;
    };
    for (size_t i = 0; i < drops.size(); ++i) {
        std::erase_if(drops[i].squad, [&](UnitId id) { return unit(id) == nullptr; });
        const Drop& d = drops[i];
        const UnitState* ship = unit(d.ship);
        std::vector<UnitId> squad = d.squad;
        DropPhase phase = d.phase;
        uint32_t last = d.last_order;
        UnitId ship_id = d.ship;
        size_t loaded = 0;
        for (UnitId id : squad) {
            const UnitState* u = unit(id);
            if (u && u->loaded_in == ship_id) ++loaded;
        }
        if ((phase.k == DropPhaseKind::Load || phase.k == DropPhaseKind::Fly) && !ship) {
            drops[i].phase = DropPhase{DropPhaseKind::Fight, 0};
        } else if (phase.k == DropPhaseKind::Load) {
            bool full = loaded == squad.size() && !squad.empty();
            if (full || (f.frame >= phase.since + LOAD_TIMEOUT && loaded >= DROP_SIZE / 2)) {
                if (auto t = drop_target(f, ship->pos)) {
                    CmdOrder o = CmdOrder::at(Ord::UnloadAll, *t);
                    cmds.push_back(Command::unit_cmd({ship->id}, o));
                    drops[i].phase = DropPhase{DropPhaseKind::Fly, 0};
                    drops[i].last_order = f.frame;
                }
            } else if (f.frame >= last + WAVE_PERIOD) {
                std::vector<UnitId> waiting;
                for (UnitId id : squad) {
                    const UnitState* u = unit(id);
                    if (u && !u->loaded_in) waiting.push_back(id);
                }
                if (!waiting.empty()) cmds.push_back(Command::unit_cmd(waiting, CmdOrder::with_id(Ord::Load, ship->id)));
                drops[i].last_order = f.frame;
            }
        } else if (phase.k == DropPhaseKind::Fly) {
            if (loaded == 0) {
                cmds.push_back(Command::unit_cmd({ship->id}, CmdOrder::with_target(Ord::Move, Target::At(base))));
                drops[i].phase = DropPhase{DropPhaseKind::Fight, 0};
            } else if (f.frame >= last + 24 * 10) {
                if (auto t = drop_target(f, ship->pos)) cmds.push_back(Command::unit_cmd({ship->id}, CmdOrder::at(Ord::UnloadAll, *t)));
                drops[i].last_order = f.frame;
            }
        } else {
            Mine out;
            for (UnitId id : squad) {
                const UnitState* u = unit(id);
                if (u && !u->loaded_in) out.push_back(u);
            }
            if (!out.empty() && f.frame >= last + WAVE_PERIOD) {
                if (auto t = attack_target(f, centroid(out))) {
                    std::vector<UnitId> ids;
                    for (const UnitState* u : out) ids.push_back(u->id);
                    cmds.push_back(Command::unit_cmd(ids, CmdOrder::with_target(Ord::Attack, Target::At(*t))));
                }
                drops[i].last_order = f.frame;
            }
        }
    }
    std::erase_if(drops, [](const Drop& d) { return d.squad.empty(); });

    for (const Drop& d : drops)
        if (d.phase.k != DropPhaseKind::Fight) return;
    std::vector<UnitId> ships;
    for (const Drop& d : drops) ships.push_back(d.ship);
    const UnitState* ship = nullptr;
    for (const UnitState* u : mine)
        if (u->unit_type == DROPSHIP && done(*u) && !contains(ships, u->id) && dist2(u->pos, base) < DEFEND_RADIUS * DEFEND_RADIUS) {
            ship = u;
            break;
        }
    if (!ship) return;
    std::vector<UnitId> taken;
    for (const Drop& d : drops) taken.insert(taken.end(), d.squad.begin(), d.squad.end());
    Mine marines;
    for (const UnitState* u : mine)
        if (u->unit_type == MARINE && u->has(flags::COMPLETED) && !u->loaded_in && !contains(taken, u->id)) marines.push_back(u);
    if (marines.size() < DROP_SIZE) return;
    std::stable_sort(marines.begin(), marines.end(), [&](const UnitState* a, const UnitState* b) {
        return std::tuple<int64_t, UnitId>{dist2(a->pos, ship->pos), a->id} < std::tuple<int64_t, UnitId>{dist2(b->pos, ship->pos), b->id};
    });
    std::vector<UnitId> squad;
    for (size_t i = 0; i < DROP_SIZE; ++i) squad.push_back(marines[i]->id);
    cmds.push_back(Command::unit_cmd(squad, CmdOrder::with_id(Ord::Load, ship->id)));
    drops.push_back(Drop{ship->id, squad, DropPhase{DropPhaseKind::Load, f.frame}, f.frame});
}

void Brain::defend(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& kept, Cmds& cmds) {
    auto g = guard_order(f, mine, base, kept);
    if (!g) return;
    push_chunks(cmds, g->second, CmdOrder::with_target(Ord::Attack, Target::At(g->first)));
    last_defend = f.frame;
}

std::optional<std::pair<Pos, std::vector<UnitId>>> Brain::guard_order(const RawFrame& f, const Mine& mine, Pos base, const std::vector<UnitId>& kept) const {
    bool has_react = kit.react.has_value();
    bool has_guard = kit.tactic == Tactic::Drop || kit.attacker != kit.army || has_react;
    if (!has_guard || !due_on(tp.has_value(), last_defend, f.frame, WAVE_PERIOD)) return std::nullopt;
    std::vector<Pos> bases;
    if (has_react) {
        for (const UnitState* u : mine)
            if (is_resource_depot(u->unit_type)) bases.push_back(u->pos);
    } else {
        bases.push_back(base);
    }
    auto near_base = [&](Pos p) {
        int64_t m = std::numeric_limits<int64_t>::max();
        for (Pos b : bases) m = std::min(m, dist2(p, b));
        return m;
    };
    std::optional<int64_t> gr = react_guard_radius();
    int64_t reach = gr ? *gr * 32 : DEFEND_RADIUS;
    const UnitState* threat = nullptr;
    std::tuple<int64_t, UnitId> tk;
    for (const UnitState& u : f.units) {
        if (!(u.owner != me && !is_neutral_owner(u.owner) && near_base(u.pos) < reach * reach)) continue;
        std::tuple<int64_t, UnitId> key{near_base(u.pos), u.id};
        if (threat == nullptr || key < tk) {
            threat = &u;
            tk = key;
        }
    }
    if (!threat) return std::nullopt;
    std::vector<UnitId> on_drop;
    for (const Drop& d : drops) on_drop.insert(on_drop.end(), d.squad.begin(), d.squad.end());
    std::vector<UnitId> guards;
    for (const UnitState* u : mine) {
        if (!(u->unit_type == kit.army && u->has(flags::COMPLETED) && !u->loaded_in && !contains(on_drop, u->id) && !contains(kept, u->id))) continue;
        if (has_react && !(near_base(u->pos) < DEFEND_RADIUS * DEFEND_RADIUS)) continue;
        guards.push_back(u->id);
    }
    return std::pair<Pos, std::vector<UnitId>>{tp ? snap(threat->pos) : threat->pos, guards};
}

}
