#include "tables.hpp"

#include <cctype>
#include <fstream>
#include <locale>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>

namespace ur::feat {

const char* const kCapabilities[50] = {
    "can_move", "can_attack", "is_worker", "can_be_loaded", "is_transport_loaded", "can_stim", "can_siege", "can_unsiege", "can_cloak",
    "can_decloak", "can_lay_mine", "can_cast_lockdown", "can_cast_nuke", "can_heal", "can_cast_restoration", "can_cast_flare",
    "can_cast_matrix", "can_cast_emp", "can_cast_irradiate", "can_cast_yamato", "can_lift", "can_land_noncc", "can_land_cc", "can_rally",
    "addon_capable_cc", "addon_capable_factory", "addon_capable_starport", "addon_capable_scifac", "can_cancel_construction",
    "can_cancel_train", "can_cancel_research", "can_cancel_upgrade", "can_cancel_addon", "attackable_enemy", "any_unit", "own_unit",
    "target_resource", "repairable", "lockdownable", "healable", "restorable", "flarable", "irradiatable", "matrixable", "yamato_target",
    "loadable_transport", "can_right_click_unit", "loaded_unit", "can_stop", "can_unload_pos"};

const char* const kLocClasses[8] = {"any", "walkable", "buildable_4x3", "buildable_3x2", "buildable_2x2", "cc_slot", "refinery_slot",
                                    "landable_4x3"};

int cap_index(const std::string& name) {
    for (int i = 0; i < 50; ++i)
        if (name == kCapabilities[i]) return i;
    return -1;
}

int loc_index(const std::string& name) {
    for (int i = 0; i < 8; ++i)
        if (name == kLocClasses[i]) return i;
    return -1;
}

namespace {

struct Value {
    enum Kind { Int, Float, Str, Bool, Arr } kind = Int;
    int64_t i = 0;
    double f = 0;
    std::string s;
    std::vector<Value> arr;
};

using Row = std::map<std::string, Value>;

struct Doc {
    Row top;
    std::map<std::string, std::vector<Row>> lists;
};

class Parser {
public:
    explicit Parser(const std::string& t) : t_(t) {}

    Doc parse() {
        Doc d;
        Row* cur = &d.top;
        while (skip_ws_lines(), p_ < t_.size()) {
            if (t_[p_] == '[') {
                expect("[[");
                size_t e = t_.find("]]", p_);
                if (e == std::string::npos) fail("unterminated table header");
                std::string name = t_.substr(p_, e - p_);
                p_ = e + 2;
                d.lists[name].emplace_back();
                cur = &d.lists[name].back();
                end_line();
                continue;
            }
            std::string key = ident();
            skip_sp();
            expect("=");
            skip_sp();
            (*cur)[key] = value();
            end_line();
        }
        return d;
    }

private:
    [[noreturn]] void fail(const std::string& m) {
        size_t line = 1;
        for (size_t i = 0; i < p_ && i < t_.size(); ++i)
            if (t_[i] == '\n') ++line;
        throw std::runtime_error("toml line " + std::to_string(line) + ": " + m);
    }
    void skip_sp() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\t')) ++p_;
    }
    void skip_ws_lines() {
        while (p_ < t_.size()) {
            char c = t_[p_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p_;
            else if (c == '#') {
                while (p_ < t_.size() && t_[p_] != '\n') ++p_;
            } else break;
        }
    }
    void end_line() {
        skip_sp();
        if (p_ < t_.size() && t_[p_] == '#')
            while (p_ < t_.size() && t_[p_] != '\n') ++p_;
        if (p_ < t_.size() && t_[p_] == '\r') ++p_;
        if (p_ < t_.size() && t_[p_] != '\n') fail("trailing text");
    }
    void expect(const char* s) {
        size_t n = std::char_traits<char>::length(s);
        if (t_.compare(p_, n, s) != 0) fail(std::string("expected ") + s);
        p_ += n;
    }
    std::string ident() {
        size_t s = p_;
        while (p_ < t_.size() && (isalnum(static_cast<unsigned char>(t_[p_])) || t_[p_] == '_')) ++p_;
        if (s == p_) fail("expected key");
        return t_.substr(s, p_ - s);
    }
    void skip_arr_ws() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\t' || t_[p_] == '\r' || t_[p_] == '\n')) ++p_;
    }
    Value value() {
        Value v;
        if (p_ >= t_.size()) fail("missing value");
        char c = t_[p_];
        if (c == '"') {
            ++p_;
            v.kind = Value::Str;
            while (p_ < t_.size() && t_[p_] != '"') {
                if (t_[p_] == '\\') fail("escapes not supported");
                v.s += t_[p_++];
            }
            expect("\"");
        } else if (c == '[') {
            ++p_;
            v.kind = Value::Arr;
            skip_arr_ws();
            while (p_ < t_.size() && t_[p_] != ']') {
                v.arr.push_back(value());
                skip_arr_ws();
                if (p_ < t_.size() && t_[p_] == ',') {
                    ++p_;
                    skip_arr_ws();
                }
            }
            expect("]");
        } else if (t_.compare(p_, 4, "true") == 0) {
            p_ += 4;
            v.kind = Value::Bool;
            v.i = 1;
        } else if (t_.compare(p_, 5, "false") == 0) {
            p_ += 5;
            v.kind = Value::Bool;
        } else {
            size_t s = p_;
            if (t_[p_] == '-' || t_[p_] == '+') ++p_;
            bool flt = false;
            while (p_ < t_.size() && (isdigit(static_cast<unsigned char>(t_[p_])) || t_[p_] == '.' || t_[p_] == 'e' || t_[p_] == 'E' ||
                                      ((t_[p_] == '-' || t_[p_] == '+') && (t_[p_ - 1] == 'e' || t_[p_ - 1] == 'E')))) {
                if (t_[p_] == '.' || t_[p_] == 'e' || t_[p_] == 'E') flt = true;
                ++p_;
            }
            std::string num = t_.substr(s, p_ - s);
            if (num.empty() || num == "-" || num == "+") fail("bad value");
            if (flt) {
                v.kind = Value::Float;
                std::istringstream is(num);
                is.imbue(std::locale::classic());
                is >> v.f;
            } else {
                v.kind = Value::Int;
                v.i = std::stoll(num);
                v.f = static_cast<double>(v.i);
            }
        }
        return v;
    }

    const std::string& t_;
    size_t p_ = 0;
};

const Value& need(const Row& r, const char* k) {
    auto it = r.find(k);
    if (it == r.end()) throw std::runtime_error(std::string("missing key ") + k);
    return it->second;
}
int geti(const Row& r, const char* k) {
    const Value& v = need(r, k);
    if (v.kind != Value::Int) throw std::runtime_error(std::string("not an integer: ") + k);
    return static_cast<int>(v.i);
}
int geti_or(const Row& r, const char* k, int d) { return r.count(k) ? geti(r, k) : d; }
double getf(const Row& r, const char* k) {
    const Value& v = need(r, k);
    if (v.kind != Value::Int && v.kind != Value::Float) throw std::runtime_error(std::string("not a number: ") + k);
    return v.f;
}
std::string gets(const Row& r, const char* k) {
    const Value& v = need(r, k);
    if (v.kind != Value::Str) throw std::runtime_error(std::string("not a string: ") + k);
    return v.s;
}
bool getb(const Row& r, const char* k) {
    const Value& v = need(r, k);
    if (v.kind != Value::Bool) throw std::runtime_error(std::string("not a bool: ") + k);
    return v.i != 0;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

std::vector<Row> rows_of(const std::string& dir, const std::string& file, const char* list) {
    std::string text = read_file(dir + "/" + file);
    Doc d;
    try {
        d = Parser(text).parse();
    } catch (const std::exception& e) {
        throw std::runtime_error(file + ": " + e.what());
    }
    auto it = d.lists.find(list);
    if (it == d.lists.end()) throw std::runtime_error(file + ": no [[" + std::string(list) + "]]");
    for (size_t i = 0; i < it->second.size(); ++i)
        if (geti(it->second[i], "id") != static_cast<int>(i)) throw std::runtime_error(file + ": ids must be contiguous from 0");
    return it->second;
}

uint32_t flag_bit(const std::string& f) {
    static const std::pair<const char*, uint32_t> kMap[] = {
        {"Building", uflag::BUILDING}, {"Addon", uflag::ADDON}, {"Flyer", uflag::FLYER}, {"Worker", uflag::WORKER},
        {"Subunit", uflag::SUBUNIT}, {"FlyingBuilding", uflag::FLYING_BUILDING}, {"Hero", uflag::HERO},
        {"ResourceContainer", uflag::RESOURCE_CONTAINER}, {"OrganicUnit", uflag::ORGANIC}, {"Invincible", uflag::INVINCIBLE},
        {"Mechanical", uflag::MECHANICAL}, {"ProducesUnits", uflag::PRODUCES_UNITS}};
    for (const auto& [n, b] : kMap)
        if (f == n) return b;
    return 0;
}

Cmd command_of(const std::string& s) {
    static const char* const kNames[] = {"None", "UnitMove", "UnitAttack", "UnitPatrol", "UnitHold", "UnitStop", "UnitRightClick",
                                         "UnitGather", "UnitReturnCargo", "UnitRepair", "Build", "BuildAddon", "Train", "Research",
                                         "Upgrade", "UnitUseTech", "UnitSiege", "UnitUnsiege", "UnitCloak", "UnitDecloak", "UnitLoad",
                                         "UnitUnloadAll", "UnitLift", "UnitLand", "SetRally", "Cancel", "UnitUnload"};
    for (size_t i = 0; i < sizeof(kNames) / sizeof(kNames[0]); ++i)
        if (s == kNames[i]) return static_cast<Cmd>(i);
    throw std::runtime_error("unknown command");
}

int unit_by_name(const Tables& t, const std::string& n) {
    for (const UnitType& u : t.units)
        if (u.name == n) return u.id;
    throw std::runtime_error("unit type " + n);
}

uint16_t tech_by_name(const Tables& t, const std::string& n) {
    for (size_t i = 0; i < t.techs.size(); ++i)
        if (t.techs[i].name == n) return static_cast<uint16_t>(i);
    throw std::runtime_error("tech " + n);
}

uint16_t order_by_name(const Tables& t, const std::string& n) {
    for (size_t i = 0; i < t.orders.size(); ++i)
        if (t.orders[i] == n) return static_cast<uint16_t>(i);
    throw std::runtime_error("order " + n);
}

int producer_type(const Tables& t, const std::string& producer) {
    std::string name = "Terran";
    for (char c : producer) {
        if (c >= 'A' && c <= 'Z') name += '_';
        name += c;
    }
    for (const UnitType& u : t.units)
        if (u.name == name) return u.id;
    return -1;
}

void load_actions(Tables& t, const std::string& dir) {
    std::vector<Row> rows = rows_of(dir, "actions.toml", "action");
    std::set<std::string> names;
    static const char* const kKeys[] = {"id", "name", "group", "uses_select", "max_select", "select_cap", "uses_queued", "target", "target_cap",
                                        "loc_class", "executor", "command", "unit_type", "tech", "upgrade", "producer", "cancel", "self_target"};
    for (const Row& r : rows) {
        Action a;
        a.id = static_cast<uint16_t>(geti(r, "id"));
        a.name = gets(r, "name");
        auto ctx = [&](const std::string& m) { return "action " + std::to_string(a.id) + " `" + a.name + "`: " + m; };
        for (const auto& kv : r) {
            bool known = false;
            for (const char* k : kKeys) known |= kv.first == k;
            if (!known) throw std::runtime_error(ctx("unknown key " + kv.first));
        }
        if (!names.insert(a.name).second) throw std::runtime_error(ctx("duplicate name"));
        a.group = gets(r, "group");
        a.uses_select = getb(r, "uses_select");
        a.max_select = geti(r, "max_select");
        std::string sc = gets(r, "select_cap");
        a.uses_queued = getb(r, "uses_queued");
        std::string tg = gets(r, "target");
        std::string tc = gets(r, "target_cap");
        std::string lc = gets(r, "loc_class");
        std::string ex = gets(r, "executor");
        try {
            a.command = command_of(gets(r, "command"));
        } catch (const std::exception&) {
            throw std::runtime_error(ctx("unknown command"));
        }
        a.unit_type = geti_or(r, "unit_type", -1);
        a.tech = geti_or(r, "tech", -1);
        a.upgrade = geti_or(r, "upgrade", -1);
        a.self_target = r.count("self_target") ? getb(r, "self_target") : false;
        if (tg == "none") a.target = Target::None;
        else if (tg == "unit") a.target = Target::Unit;
        else if (tg == "loc") a.target = Target::Loc;
        else throw std::runtime_error(ctx("bad target"));
        if (ex == "none") a.executor = Exec::None;
        else if (ex == "pick_worker") a.executor = Exec::PickWorker;
        else if (ex == "pick_building") a.executor = Exec::PickBuilding;
        else throw std::runtime_error(ctx("bad executor"));
        if (a.uses_select) {
            if (a.max_select < 1 || a.max_select > 12) throw std::runtime_error(ctx("max_select must be 1..12 (031-R3)"));
            a.select_cap = cap_index(sc);
            if (a.select_cap < 0) throw std::runtime_error(ctx("unknown select_cap"));
        } else if (!sc.empty() || a.max_select != 0) {
            throw std::runtime_error(ctx("select fields without uses_select"));
        }
        if (a.target == Target::Unit) {
            a.target_cap = cap_index(tc);
            if (a.target_cap < 0) throw std::runtime_error(ctx("unknown target_cap"));
        } else if (!tc.empty()) {
            throw std::runtime_error(ctx("target_cap needs target = unit"));
        }
        if (a.target == Target::Loc) {
            a.loc_class = loc_index(lc);
            if (a.loc_class < 0) throw std::runtime_error(ctx("unknown loc_class"));
        } else if (!lc.empty()) {
            throw std::runtime_error(ctx("loc_class needs target = loc"));
        }
        switch (a.command) {
            case Cmd::Build: case Cmd::BuildAddon: case Cmd::Train:
                if (a.unit_type < 0 || !t.unit(static_cast<uint32_t>(a.unit_type))) throw std::runtime_error(ctx("needs unit_type"));
                break;
            case Cmd::Research: case Cmd::UnitUseTech:
                if (a.tech < 0 || static_cast<size_t>(a.tech) >= t.techs.size()) throw std::runtime_error(ctx("needs tech"));
                break;
            case Cmd::Upgrade:
                if (a.upgrade < 0 || static_cast<size_t>(a.upgrade) >= t.upgrades.size()) throw std::runtime_error(ctx("needs upgrade"));
                break;
            case Cmd::Cancel: {
                if (!r.count("cancel")) throw std::runtime_error(ctx("needs cancel"));
                std::string c = gets(r, "cancel");
                static const char* const kCancel[] = {"Construction", "Train", "Research", "Upgrade", "Addon"};
                for (int i = 0; i < 5; ++i)
                    if (c == kCancel[i]) a.cancel = i;
                if (a.cancel < 0) throw std::runtime_error(ctx("bad cancel"));
                break;
            }
            default: break;
        }
        if (r.count("producer")) {
            a.producer = producer_type(t, gets(r, "producer"));
            if (a.producer < 0) throw std::runtime_error(ctx("unknown producer"));
        }
        if (a.executor == Exec::PickBuilding && a.producer < 0) throw std::runtime_error(ctx("needs a producer for pick_building"));
        if (a.executor == Exec::PickWorker && a.command != Cmd::Build) throw std::runtime_error(ctx("needs Build for pick_worker"));
        t.actions.push_back(a);
    }
    if (t.actions.empty() || t.actions[0].name != "NoOp") throw std::runtime_error("action 0 must be NoOp (034-R2)");
}

std::shared_ptr<const Tables> load_uncached(const std::string& dir) {
    auto t = std::make_shared<Tables>();
    for (const Row& r : rows_of(dir, "unit_types.toml", "rows")) {
        UnitType u;
        u.id = geti(r, "id");
        u.name = gets(r, "name");
        u.race = gets(r, "race");
        for (const Value& f : need(r, "flags").arr) u.bits |= flag_bit(f.s);
        u.max_hp = geti(r, "max_hp");
        u.max_shields = geti(r, "max_shields");
        u.max_energy = geti(r, "max_energy");
        u.minerals = geti(r, "minerals");
        u.gas = geti(r, "gas");
        u.build_time = geti(r, "build_time");
        u.supply_required = geti(r, "supply_required");
        u.space_required = geti(r, "space_required");
        u.space_provided = geti(r, "space_provided");
        u.tile_width = geti(r, "tile_width");
        u.tile_height = geti(r, "tile_height");
        const Value& d = need(r, "dimensions");
        if (d.arr.size() != 4) throw std::runtime_error("unit_types.toml: dimensions");
        for (int i = 0; i < 4; ++i) u.dims[i] = static_cast<int>(d.arr[i].i);
        u.what_builds = geti(r, "what_builds");
        for (const Value& p : need(r, "required_units").arr) {
            if (p.arr.size() != 2) throw std::runtime_error("unit_types.toml: required_units");
            u.required_units.emplace_back(static_cast<int>(p.arr[0].i), static_cast<int>(p.arr[1].i));
        }
        u.sight_range = geti(r, "sight_range");
        u.ground_weapon = geti(r, "ground_weapon");
        u.air_weapon = geti(r, "air_weapon");
        u.top_speed = getf(r, "top_speed");
        t->units.push_back(u);
    }
    for (const Row& r : rows_of(dir, "tech_types.toml", "rows")) t->techs.push_back(TechType{gets(r, "name"), geti(r, "minerals"), geti(r, "gas"), geti(r, "energy")});
    for (const Row& r : rows_of(dir, "upgrade_types.toml", "rows")) {
        UpgradeType u;
        u.name = gets(r, "name");
        u.minerals_base = geti(r, "minerals_base");
        u.minerals_factor = geti(r, "minerals_factor");
        u.gas_base = geti(r, "gas_base");
        u.gas_factor = geti(r, "gas_factor");
        u.max_repeats = geti(r, "max_repeats");
        const Value& q = need(r, "required_units");
        for (size_t i = 0; i < 3 && i < q.arr.size(); ++i) u.required_units[i] = static_cast<int>(q.arr[i].i);
        t->upgrades.push_back(u);
    }
    for (const Row& r : rows_of(dir, "weapon_types.toml", "rows")) t->weapon_cooldown.push_back(geti(r, "cooldown"));
    for (const Row& r : rows_of(dir, "order_types.toml", "rows")) t->orders.push_back(gets(r, "name"));
    for (const UnitType& u : t->units) {
        if (!u.is_playable() || u.name == "Terran_Civilian") continue;
        if (u.race == "Terran") t->terran_types.push_back(static_cast<uint16_t>(u.id));
        if (u.name.rfind("Zerg_Broodling", 0) != 0) t->observed_types.push_back(static_cast<uint16_t>(u.id));
    }
    Ids& i = t->ids;
    auto u = [&](const char* n) { return static_cast<uint16_t>(unit_by_name(*t, n)); };
    auto tech = [&](const char* n) { return tech_by_name(*t, n); };
    auto order = [&](const char* n) { return order_by_name(*t, n); };
    i.scv = u("Terran_SCV");
    i.marine = u("Terran_Marine");
    i.firebat = u("Terran_Firebat");
    i.medic = u("Terran_Medic");
    i.ghost = u("Terran_Ghost");
    i.vulture = u("Terran_Vulture");
    i.tank = u("Terran_Siege_Tank_Tank_Mode");
    i.tank_sieged = u("Terran_Siege_Tank_Siege_Mode");
    i.goliath = u("Terran_Goliath");
    i.wraith = u("Terran_Wraith");
    i.dropship = u("Terran_Dropship");
    i.vessel = u("Terran_Science_Vessel");
    i.battlecruiser = u("Terran_Battlecruiser");
    i.spider_mine = u("Terran_Vulture_Spider_Mine");
    i.nuke = u("Terran_Nuclear_Missile");
    i.cc = u("Terran_Command_Center");
    i.comsat = u("Terran_Comsat_Station");
    i.silo = u("Terran_Nuclear_Silo");
    i.bunker = u("Terran_Bunker");
    i.turret = u("Terran_Missile_Turret");
    i.refinery = u("Terran_Refinery");
    i.factory = u("Terran_Factory");
    i.starport = u("Terran_Starport");
    i.science_facility = u("Terran_Science_Facility");
    i.geyser = u("Resource_Vespene_Geyser");
    i.scanner_sweep = u("Spell_Scanner_Sweep");
    i.dark_swarm = u("Spell_Dark_Swarm");
    i.disruption_web = u("Spell_Disruption_Web");
    i.none = u("None");
    i.tech_stim = tech("Stim_Packs");
    i.tech_lockdown = tech("Lockdown");
    i.tech_emp = tech("EMP_Shockwave");
    i.tech_mines = tech("Spider_Mines");
    i.tech_siege = tech("Tank_Siege_Mode");
    i.tech_matrix = tech("Defensive_Matrix");
    i.tech_irradiate = tech("Irradiate");
    i.tech_yamato = tech("Yamato_Gun");
    i.tech_cloak_field = tech("Cloaking_Field");
    i.tech_personnel_cloak = tech("Personnel_Cloaking");
    i.tech_restoration = tech("Restoration");
    i.tech_flare = tech("Optical_Flare");
    i.tech_healing = tech("Healing");
    i.tech_nuke = tech("Nuclear_Strike");
    i.order_research = order("ResearchTech");
    i.order_upgrade = order("Upgrade");
    i.order_constructing = order("ConstructingBuilding");
    i.order_sieging = order("Sieging");
    i.order_unsieging = order("Unsieging");
    i.order_harvest_gas = order("HarvestGas");
    i.order_none = order("None");
    for (const char* n : {"VultureMine", "BuildingLiftOff", "LiftingOff", "HarvestGas", "Harvest3", "Harvest4", "Interrupted", "Sieging",
                          "Unsieging", "NukeTrack", "ResetCollision", "ResetHarvestCollision", "MedicHealToIdle"})
        i.orders_uninterruptible.push_back(order(n));
    for (const char* n : {"Zerg_Egg", "Zerg_Lurker_Egg", "Zerg_Cocoon", "Protoss_Archon", "Protoss_Dark_Archon"})
        i.targetable_incomplete.push_back(u(n));
    load_actions(*t, dir);
    return t;
}

}

std::shared_ptr<const Tables> load_tables(const std::string& dir, std::string& err) {
    static std::mutex mu;
    static std::map<std::string, std::shared_ptr<const Tables>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(dir);
    if (it != cache.end()) return it->second;
    try {
        auto t = load_uncached(dir);
        cache[dir] = t;
        return t;
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

}
