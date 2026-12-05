#include <algorithm>
#include <tuple>

#include "core.hpp"

namespace ur::feat {

namespace {

bool is_spell(const World& w, const Unit& u) {
    const UnitType* t = w.ty(u);
    return t == nullptr || t->name.rfind("Spell_", 0) == 0;
}

std::vector<Entity> unseen_resources(const Memory& mem, const MapInfo& map, const Tables& t, const std::unordered_set<uint32_t>& visible) {
    std::map<ResTile, Entity> out;
    for (const auto& [k, r] : mem.resources)
        if (!visible.count(r.unit.id)) out.emplace(k, Entity{r.unit, OWNER_NEUTRAL, true, r.seen_frame});
    std::map<uint16_t, const Unit*> templates;
    for (const auto& [k, r] : mem.resources) templates.emplace(r.unit.type, &r.unit);
    for (size_t i = 0; i < map.resources.size(); ++i) {
        const MapResource& r = map.resources[i];
        auto [ok, k] = resource_tile(t, r.unit_type, r.x, r.y);
        if (!ok || mem.resources.count(k) || mem.resources_gone.count(k) || out.count(k)) continue;
        const UnitType* ut = t.unit(r.unit_type);
        uint16_t max_hp = static_cast<uint16_t>(std::clamp(ut->max_hp, 0, 65535));
        Unit u{};
        u.id = UNSEEN_RESOURCE_ID + static_cast<uint32_t>(i);
        auto tp = templates.find(r.unit_type);
        if (tp != templates.end()) {
            u.owner = tp->second->owner;
            u.hp = tp->second->hp;
            u.shield = tp->second->shield;
            u.energy = tp->second->energy;
        } else {
            u.owner = NEUTRAL_PLAYER;
            u.hp = max_hp;
        }
        u.type = r.unit_type;
        u.x = r.x;
        u.y = r.y;
        u.order = t.ids.order_none;
        u.order_target = UR_ID_NONE;
        u.order_x = UR_ID_NONE;
        u.order_y = UR_ID_NONE;
        u.flags = fl::COMPLETED;
        for (uint16_t& q : u.build_queue) q = t.ids.none;
        u.resources = static_cast<uint16_t>(std::min<uint32_t>(r.amount, 65535u));
        u.loaded_in = UR_ID_NONE;
        out.emplace(k, Entity{u, OWNER_NEUTRAL, true, 0});
    }
    std::vector<Entity> v;
    for (auto& [k, e] : out) v.push_back(e);
    std::stable_sort(v.begin(), v.end(), [](const Entity& a, const Entity& b) { return a.unit.id < b.unit.id; });
    return v;
}

bool seen_as_neutral(const World& w, uint32_t id) {
    for (const Entity& n : w.entities)
        if (n.owner == OWNER_NEUTRAL && n.unit.id == id) return true;
    return false;
}

bool addon_space_free(const World& w, const Unit& u, const UnitType& t) {
    auto [x, y] = top_left(u, t);
    int ax = x + t.tile_width, ay = y + t.tile_height - 2;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            int tx = ax + dx, ty = ay + dy;
            if (!w.map.in_map(tx, ty) || !w.map.buildable[ty * MAP + tx] || w.blocked[ty * MAP + tx]) return false;
        }
    return true;
}

struct Bad {
    std::vector<uint32_t> sum;
    template <class F>
    explicit Bad(F bad) : sum(static_cast<size_t>(MAP + 1) * (MAP + 1), 0) {
        const int s = MAP + 1;
        for (int y = 0; y < MAP; ++y)
            for (int x = 0; x < MAP; ++x)
                sum[(y + 1) * s + x + 1] = (bad(x, y) ? 1u : 0u) + sum[y * s + x + 1] + sum[(y + 1) * s + x] - sum[y * s + x];
    }
    bool clear(int x, int y, int w, int h) const {
        if (x + w > MAP || y + h > MAP) return false;
        const int s = MAP + 1;
        return sum[(y + h) * s + x + w] + sum[y * s + x] - sum[y * s + x + w] - sum[(y + h) * s + x] == 0;
    }
};

bool supply_free(const UrPlayerStateRec& me, const UnitType& t) {
    return t.supply_required == 0 || (static_cast<int>(me.supply_total) - static_cast<int>(me.supply_used) >= t.supply_required &&
                                      static_cast<int>(me.supply_used) + t.supply_required <= 400);
}

int need_addon_for(const World& w, const Action& a) {
    if (a.unit_type < 0) return -1;
    const UnitType* ut = w.t.unit(static_cast<uint32_t>(a.unit_type));
    if (!ut) return -1;
    for (const auto& r : ut->required_units) {
        const UnitType* rt = w.t.unit(static_cast<uint32_t>(r.first));
        if (rt && rt->is_addon() && rt->what_builds == a.producer) return r.first;
    }
    return -1;
}

bool train_supply_ok(const World& w, const Action& a) {
    const UnitType* ut = a.unit_type >= 0 ? w.t.unit(static_cast<uint32_t>(a.unit_type)) : nullptr;
    if (!ut || supply_free(w.frame.self_state, *ut)) return true;
    return !pick_building_candidates(w, a).empty();
}

bool prereq_ok(const World& w, const Action& a) {
    const UrPlayerStateRec& me = w.frame.self_state;
    auto afford = [&](int m, int g) { return me.minerals >= m && me.gas >= g; };
    auto required_ok = [&](int ut, int skip) {
        const UnitType* t = w.t.unit(static_cast<uint32_t>(ut));
        if (!t) return false;
        for (const auto& r : t->required_units)
            if (r.first != skip && !w.has_completed(r.first)) return false;
        return true;
    };
    switch (a.command) {
        case Cmd::Build:
        case Cmd::BuildAddon: {
            const UnitType* t = w.t.unit(static_cast<uint32_t>(a.unit_type));
            return afford(t->minerals, t->gas) && required_ok(a.unit_type, a.command == Cmd::BuildAddon ? t->what_builds : -1000);
        }
        case Cmd::Train: {
            const UnitType* t = w.t.unit(static_cast<uint32_t>(a.unit_type));
            return afford(t->minerals, t->gas) && train_supply_ok(w, a) && required_ok(a.unit_type, -1000);
        }
        case Cmd::Research: {
            const TechType& t = w.t.techs[a.tech];
            return !w.researched(a.tech) && (me.researching & (1ull << a.tech)) == 0 && afford(t.minerals, t.gas);
        }
        case Cmd::Upgrade: {
            const UpgradeType& t = w.t.upgrades[a.upgrade];
            int level = a.upgrade < 63 ? me.upgrades[a.upgrade] : 0;
            int req = level >= 0 && level < 3 ? t.required_units[level] : -1;
            return level < t.max_repeats && (me.upgrading & (1ull << a.upgrade)) == 0 && afford(t.minerals(level + 1), t.gas(level + 1)) &&
                   (req < 0 || w.has_completed(req));
        }
        default: return true;
    }
}

}

World::World(const Frame& f, const Memory& m, const MapInfo& mi, const Tables& tb) : frame(f), mem(m), map(mi), t(tb) {
    std::vector<Entity> own, enemy, neutral;
    std::unordered_set<uint32_t> visible;
    for (const Unit& u : f.units) {
        visible.insert(u.id);
        if (is_spell(*this, u)) continue;
        if (u.owner == m.self_player) own.push_back(Entity{u, OWNER_SELF, false, f.frame});
        else if (m.is_enemy(u.owner)) enemy.push_back(Entity{u, OWNER_ENEMY, false, f.frame});
        else if (ty(u)->is_resource()) neutral.push_back(Entity{u, OWNER_NEUTRAL, false, f.frame});
    }
    entities = std::move(own);
    entities.insert(entities.end(), enemy.begin(), enemy.end());
    for (const auto& [id, r] : m.enemy_buildings)
        if (!visible.count(id)) entities.push_back(Entity{r.unit, OWNER_ENEMY, true, r.seen_frame});
    entities.insert(entities.end(), neutral.begin(), neutral.end());
    std::vector<Entity> unseen = unseen_resources(m, mi, tb, visible);
    entities.insert(entities.end(), unseen.begin(), unseen.end());

    std::vector<const Unit*> own_buildings;
    for (const Unit& u : f.units) {
        if (u.owner != m.self_player) continue;
        const UnitType* ut = ty(u);
        if (has(u, fl::COMPLETED)) ++own_completed[u.type];
        if (u.loaded_in >= 0 && ut) cargo[static_cast<uint32_t>(u.loaded_in)] += ut->space_required;
        if (ut && ut->is_building()) own_buildings.push_back(&u);
    }
    std::map<std::pair<int, int>, uint16_t> addons;
    for (const Unit* u : own_buildings)
        if (ty(*u)->is_addon()) addons.emplace(top_left(*u, *ty(*u)), u->type);
    for (const Unit* b : own_buildings) {
        const UnitType* bt = ty(*b);
        if (bt->is_addon() || !b->has_addon) continue;
        auto [x, y] = top_left(*b, *bt);
        auto it = addons.find({x + bt->tile_width, y + bt->tile_height - 2});
        if (it != addons.end()) addon_of[b->id] = it->second;
    }
    blocked.assign(CELLS, 0);
    auto block = [&](const Unit& u) {
        const UnitType* ut = ty(u);
        if (!ut || !(ut->is_building() || ut->is_resource()) || has(u, fl::LIFTED)) return;
        auto [x, y] = top_left(u, *ut);
        for (int dy = 0; dy < ut->tile_height; ++dy)
            for (int dx = 0; dx < ut->tile_width; ++dx) {
                int tx = x + dx, tyy = y + dy;
                if (tx >= 0 && tyy >= 0 && tx < MAP && tyy < MAP) blocked[tyy * MAP + tx] = 1;
            }
    };
    for (const Entity& e : entities) block(e.unit);
    for (const auto& [k, r] : m.resources) block(r.unit);
    for (const Unit& s : f.units)
        if (s.owner == m.self_player && s.type == tb.ids.silo && s.nuke_armed) nuke_ready = true;
}

bool World::researched(int tech) const {
    bool free = tech >= 0 && static_cast<size_t>(tech) < t.techs.size() && t.techs[tech].minerals == 0;
    return free || (tech >= 0 && tech < 64 && (frame.self_state.tech & (1ull << tech)) != 0);
}

uint16_t World::tech_energy(int tech) const {
    if (tech < 0 || static_cast<size_t>(tech) >= t.techs.size()) return 0;
    return static_cast<uint16_t>(std::max(0, t.techs[tech].energy));
}

bool World::addon_incomplete(const Unit& b) const {
    const UnitType* bt = ty(b);
    if (!bt) return false;
    auto [x, y] = top_left(b, *bt);
    std::pair<int, int> slot{x + bt->tile_width, y + bt->tile_height - 2};
    for (const Unit& a : frame.units) {
        if (a.owner != mem.self_player) continue;
        const UnitType* at = ty(a);
        if (at && at->is_addon() && top_left(a, *at) == slot && !has(a, fl::COMPLETED)) return true;
    }
    return false;
}

bool World::building_addon(const Unit& u) const {
    const UnitType* ut = ty(u);
    return ut && ut->is_building() && has(u, fl::COMPLETED) && (has(u, fl::CONSTRUCTING) || (u.has_addon && addon_incomplete(u)));
}

std::vector<const Unit*> World::producers(int producer, int need_addon, bool research) const {
    std::vector<const Unit*> v;
    for (const Unit& u : frame.units) {
        if (u.owner != mem.self_player || u.type != producer) continue;
        if (!has(u, fl::COMPLETED) || has(u, fl::LIFTED) || disabled(u) || building_addon(u)) continue;
        if (need_addon >= 0) {
            auto it = addon_of.find(u.id);
            if (it == addon_of.end() || it->second != need_addon) continue;
        }
        int q = queue_len(u);
        if (research ? (u.remaining_research != 0 || q != 0) : (q >= 5 || u.remaining_research != 0)) continue;
        v.push_back(&u);
    }
    std::stable_sort(v.begin(), v.end(), [&](const Unit* a, const Unit* b) {
        return std::make_pair(queue_len(*a), a->id) < std::make_pair(queue_len(*b), b->id);
    });
    return v;
}

Caps unit_caps(const World& w, const Entity& e) {
    Caps c{};
    const Unit& u = e.unit;
    const UnitType* tp = w.ty(u);
    if (!tp) return c;
    const UnitType& t = *tp;
    const Ids& ids = w.t.ids;
    bool own = e.owner == OWNER_SELF;
    bool enemy = e.owner == OWNER_ENEMY && !e.remembered;
    bool visible = !e.remembered;
    bool done = has(u, fl::COMPLETED);
    bool ld = loaded(u);
    bool lifted = has(u, fl::LIFTED);
    bool dis = disabled(u);
    uint16_t ty = u.type;
    bool stoppable = own && done && !ld && !dis && ty != ids.spider_mine && ty != ids.nuke;
    bool constructing_scv = ty == ids.scv && u.order == ids.order_constructing;
    bool transitioning = !w.mem.replay_labels && (u.order == ids.order_sieging || u.order == ids.order_unsieging);
    bool in_gas = u.order == ids.order_harvest_gas;
    bool commandable = stoppable && !constructing_scv && !transitioning && !in_gas;
    uint16_t energy = u.energy;
    auto cargo = [&]() {
        auto it = w.cargo.find(u.id);
        return it == w.cargo.end() ? 0 : it->second;
    };
    bool mobile = commandable && !dis && ((!t.is_building() && t.top_speed > 0.0) || lifted) && ty != ids.tank_sieged;
    c[cap::can_move] = mobile;
    c[cap::can_right_click_unit] = mobile || (commandable && !dis && ty == ids.tank_sieged);
    c[cap::can_attack] = commandable && !dis && (t.ground_weapon >= 0 || t.air_weapon >= 0);
    c[cap::can_stop] = stoppable && !in_gas && (!t.is_building() || lifted || ty == ids.turret);
    c[cap::is_worker] = commandable && t.is_worker();
    c[cap::can_be_loaded] = commandable && !t.is_building() && !t.is_flyer() && t.space_required > 0 && t.space_required <= 8;
    c[cap::is_transport_loaded] = commandable && t.space_provided > 0 && cargo() > 0;
    c[cap::can_unload_pos] = commandable && t.space_provided > 0 && !t.is_building() && cargo() > 0;
    auto caster = [&](int tech) { return commandable && !dis && w.researched(tech) && energy >= w.tech_energy(tech); };
    c[cap::can_stim] = commandable && (ty == ids.marine || ty == ids.firebat) && w.researched(ids.tech_stim) && u.hp > 10;
    c[cap::can_siege] = commandable && ty == ids.tank && w.researched(ids.tech_siege);
    c[cap::can_unsiege] = commandable && ty == ids.tank_sieged;
    bool cloaker = (ty == ids.ghost && w.researched(ids.tech_personnel_cloak)) || (ty == ids.wraith && w.researched(ids.tech_cloak_field));
    int cloak_tech = ty == ids.ghost ? ids.tech_personnel_cloak : ids.tech_cloak_field;
    c[cap::can_cloak] = cloaker && !has(u, fl::CLOAKED) && caster(cloak_tech);
    c[cap::can_decloak] = commandable && cloaker && has(u, fl::CLOAKED);
    c[cap::can_lay_mine] = commandable && ty == ids.vulture && w.researched(ids.tech_mines) && u.spider_mines > 0;
    c[cap::can_cast_lockdown] = ty == ids.ghost && caster(ids.tech_lockdown);
    c[cap::can_cast_nuke] = ty == ids.ghost && caster(ids.tech_nuke) && w.nuke_ready;
    c[cap::can_heal] = ty == ids.medic && caster(ids.tech_healing);
    c[cap::can_cast_restoration] = ty == ids.medic && caster(ids.tech_restoration);
    c[cap::can_cast_flare] = ty == ids.medic && caster(ids.tech_flare);
    c[cap::can_cast_matrix] = ty == ids.vessel && caster(ids.tech_matrix);
    c[cap::can_cast_emp] = ty == ids.vessel && caster(ids.tech_emp);
    c[cap::can_cast_irradiate] = ty == ids.vessel && caster(ids.tech_irradiate);
    c[cap::can_cast_yamato] = ty == ids.battlecruiser && caster(ids.tech_yamato);
    bool busy = w.queue_len(u) > 0 || u.remaining_research > 0 || w.building_addon(u);
    bool liftable = t.has(uflag::FLYING_BUILDING);
    c[cap::can_lift] = commandable && liftable && !lifted && !busy;
    c[cap::can_land_noncc] = commandable && lifted && ty != ids.cc;
    c[cap::can_land_cc] = commandable && lifted && ty == ids.cc;
    c[cap::can_rally] = own && !ld && !dis && t.has(uflag::PRODUCES_UNITS) && t.is_building() && !lifted;
    auto addon_ok = [&](uint16_t parent) { return commandable && ty == parent && !lifted && !u.has_addon && !busy && addon_space_free(w, u, t); };
    c[cap::addon_capable_cc] = addon_ok(ids.cc);
    c[cap::addon_capable_factory] = addon_ok(ids.factory);
    c[cap::addon_capable_starport] = addon_ok(ids.starport);
    c[cap::addon_capable_scifac] = addon_ok(ids.science_facility);
    bool own_any = own && !ld && !dis;
    c[cap::can_cancel_construction] = own_any && t.is_building() && !done;
    c[cap::can_cancel_train] = own_any && done && w.queue_len(u) > 0;
    c[cap::can_cancel_research] = own_any && done && u.remaining_research > 0 && u.order == ids.order_research;
    c[cap::can_cancel_upgrade] = own_any && done && u.remaining_research > 0 && u.order == ids.order_upgrade;
    c[cap::can_cancel_addon] = own_any && done && u.has_addon && (w.addon_of.find(u.id) == w.addon_of.end() || w.addon_incomplete(u));

    bool targetable_incomplete = std::find(ids.targetable_incomplete.begin(), ids.targetable_incomplete.end(), ty) != ids.targetable_incomplete.end();
    bool present = visible && (done || t.is_building() || targetable_incomplete) && !ld && !in_gas;
    bool targetable = present && !(has(u, fl::CLOAKED) && !has(u, fl::DETECTED) && e.owner != OWNER_SELF);
    bool own_target = own && present;
    bool hurt = static_cast<int>(u.hp) < t.max_hp;
    bool building = t.is_building();
    bool known_resource = e.remembered && e.owner == OWNER_NEUTRAL && t.is_resource() && u.id < UNSEEN_RESOURCE_ID;
    bool known_building = e.remembered && e.owner == OWNER_ENEMY && building && !lifted && !seen_as_neutral(w, u.id);
    c[cap::attackable_enemy] = ((enemy && targetable) || known_building) && !t.has(uflag::INVINCIBLE);
    c[cap::any_unit] = targetable || known_resource || known_building;
    c[cap::own_unit] = own_target;
    c[cap::target_resource] = (visible || known_resource) && ((t.is_resource() && ty != ids.geyser) || (own && ty == ids.refinery && done));
    c[cap::repairable] = own_target && (t.has(uflag::MECHANICAL) || building) && hurt && done;
    c[cap::lockdownable] = enemy && targetable && t.has(uflag::MECHANICAL) && !building && u.timers[tm::LOCKDOWN] == 0;
    c[cap::healable] = own_target && t.has(uflag::ORGANIC) && !t.is_flyer() && !building && hurt;
    const uint16_t* st = u.timers;
    bool afflicted = st[tm::LOCKDOWN] > 0 || st[tm::IRRADIATE] > 0 || st[tm::PLAGUE] > 0 || st[tm::ENSNARE] > 0 || st[tm::MAELSTROM] > 0 || u.blind ||
                     u.parasite;
    c[cap::restorable] = own_target && !building && afflicted;
    c[cap::flarable] = enemy && targetable && !building && !u.blind;
    c[cap::irradiatable] = targetable && !building;
    c[cap::matrixable] = own_target && !building;
    c[cap::yamato_target] = enemy && targetable;
    int free_space = t.space_provided - cargo();
    c[cap::loadable_transport] = own_target && done && (ty == ids.dropship || ty == ids.bunker) && free_space > 0;
    c[cap::loaded_unit] = own && ld;
    return c;
}

std::vector<uint8_t> loc_masks(const World& w) {
    std::vector<uint8_t> m(static_cast<size_t>(L) * CELLS, 0);
    const MapInfo& map = w.map;
    Bad bad([&](int x, int y) {
        int i = y * MAP + x;
        return !map.in_map(x, y) || !map.buildable[i] || w.blocked[i] || !w.frame.explored.get(x, y) || w.frame.creep.get(x, y);
    });
    std::vector<uint8_t> near_res(CELLS, 0);
    auto mark = [&](const Unit& r) {
        const UnitType* t = w.ty(r);
        if (!t || !t->is_resource()) return;
        auto [x, y] = top_left(r, *t);
        for (int ty = y - 3; ty < y + t->tile_height + 3; ++ty)
            for (int tx = x - 3; tx < x + t->tile_width + 3; ++tx)
                if (map.in_map(tx, ty)) near_res[ty * MAP + tx] = 1;
    };
    for (const Entity& e : w.entities) mark(e.unit);
    for (const auto& [k, r] : w.mem.resources) mark(r.unit);
    Bad near([&](int x, int y) { return near_res[y * MAP + x] != 0; });
    for (int y = 0; y < MAP; ++y)
        for (int x = 0; x < MAP; ++x) {
            int i = y * MAP + x;
            if (!map.in_map(x, y)) continue;
            m[loc::any * CELLS + i] = 1;
            m[loc::walkable * CELLS + i] = map.walkable[i];
            bool f43 = bad.clear(x, y, 4, 3);
            m[loc::b43 * CELLS + i] = f43;
            m[loc::landable_4x3 * CELLS + i] = f43;
            m[loc::b32 * CELLS + i] = bad.clear(x, y, 3, 2);
            m[loc::b22 * CELLS + i] = bad.clear(x, y, 2, 2);
            m[loc::cc_slot * CELLS + i] = f43 && near.clear(x, y, 4, 3);
        }
    for (const Entity& e : w.entities) {
        if (e.unit.type != w.t.ids.geyser) continue;
        auto [x, y] = top_left(e.unit, *w.ty(e.unit));
        if (map.in_map(x, y) && w.frame.explored.get(x, y)) m[loc::refinery_slot * CELLS + y * MAP + x] = 1;
    }
    return m;
}

std::vector<const Unit*> pick_building_candidates(const World& w, const Action& a) {
    if (a.producer < 0) return {};
    if (a.command == Cmd::UnitUseTech) {
        uint16_t need = w.tech_energy(a.tech);
        std::vector<const Unit*> v;
        for (const Unit& u : w.frame.units)
            if (u.owner == w.mem.self_player && u.type == a.producer && has(u, fl::COMPLETED) && !disabled(u) && u.energy >= need) v.push_back(&u);
        std::stable_sort(v.begin(), v.end(), [](const Unit* x, const Unit* y) {
            return x->energy != y->energy ? x->energy > y->energy : x->id < y->id;
        });
        return v;
    }
    bool research = a.command == Cmd::Research || a.command == Cmd::Upgrade;
    std::vector<const Unit*> v = w.producers(a.producer, need_addon_for(w, a), research);
    if (a.unit_type == w.t.ids.nuke)
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Unit* s) { return s->nuke_armed || w.queue_len(*s) != 0; }), v.end());
    if (a.command == Cmd::Train) {
        const UnitType* ut = w.t.unit(static_cast<uint32_t>(a.unit_type));
        if (ut && !supply_free(w.frame.self_state, *ut))
            v.erase(std::remove_if(v.begin(), v.end(), [&](const Unit* s) { return w.queue_len(*s) == 0; }), v.end());
    }
    return v;
}

std::vector<const Unit*> worker_candidates(const World& w) {
    std::vector<const Unit*> v;
    const Ids& ids = w.t.ids;
    for (const Unit& u : w.frame.units) {
        if (u.owner != w.mem.self_player || u.type != ids.scv || !has(u, fl::COMPLETED) || loaded(u) || disabled(u)) continue;
        if (has(u, fl::CONSTRUCTING)) continue;
        if (std::find(ids.orders_uninterruptible.begin(), ids.orders_uninterruptible.end(), u.order) != ids.orders_uninterruptible.end()) continue;
        v.push_back(&u);
    }
    return v;
}

const Unit* pick_worker(const World& w, int tx, int ty) {
    std::vector<const Unit*> scvs = worker_candidates(w);
    auto dist2 = [&](const Unit* u) {
        int64_t dx = static_cast<int64_t>(tx) * 32 + 16 - u->x, dy = static_cast<int64_t>(ty) * 32 + 16 - u->y;
        return dx * dx + dy * dy;
    };
    for (bool carrying : {false, true}) {
        const Unit* best = nullptr;
        for (const Unit* u : scvs) {
            if (has(*u, fl::CARRYING) != carrying) continue;
            if (!best || std::make_pair(dist2(u), u->id) < std::make_pair(dist2(best), best->id)) best = u;
        }
        if (best) return best;
    }
    return nullptr;
}

std::vector<uint8_t> type_mask(const World& w, const std::vector<Caps>& caps, const std::vector<uint8_t>& locs) {
    std::vector<uint8_t> out(w.t.actions.size(), 0);
    auto cap_any = [&](int k, bool own_only) {
        for (size_t i = 0; i < caps.size(); ++i)
            if (caps[i][k] && (!own_only || w.entities[i].owner == OWNER_SELF)) return true;
        return false;
    };
    std::array<bool, L> loc_open{};
    for (int l = 0; l < L; ++l) {
        const uint8_t* m = locs.data() + static_cast<size_t>(l) * CELLS;
        loc_open[l] = std::find(m, m + CELLS, uint8_t{1}) != m + CELLS;
    }
    auto loc_any = [&](int l) { return l >= 0 && l < L && loc_open[l]; };
    bool workers = !worker_candidates(w).empty();
    for (size_t ai = 0; ai < w.t.actions.size(); ++ai) {
        const Action& a = w.t.actions[ai];
        if (a.id == 0) {
            out[ai] = 1;
            continue;
        }
        bool ok = prereq_ok(w, a);
        if (ok && a.uses_select) ok = cap_any(a.select_cap, true);
        if (ok && a.executor == Exec::PickBuilding) ok = !pick_building_candidates(w, a).empty();
        if (ok && a.executor == Exec::PickWorker) ok = workers;
        if (ok && a.target == Target::Unit) ok = cap_any(a.target_cap, false);
        if (ok && a.target == Target::Loc) ok = loc_any(a.loc_class);
        out[ai] = ok;
    }
    return out;
}

}
