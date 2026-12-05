#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ur::feat {

namespace uflag {
constexpr uint32_t BUILDING = 1u << 0;
constexpr uint32_t ADDON = 1u << 1;
constexpr uint32_t FLYER = 1u << 2;
constexpr uint32_t WORKER = 1u << 3;
constexpr uint32_t SUBUNIT = 1u << 4;
constexpr uint32_t FLYING_BUILDING = 1u << 5;
constexpr uint32_t HERO = 1u << 6;
constexpr uint32_t RESOURCE_CONTAINER = 1u << 7;
constexpr uint32_t ORGANIC = 1u << 8;
constexpr uint32_t INVINCIBLE = 1u << 9;
constexpr uint32_t MECHANICAL = 1u << 10;
constexpr uint32_t PRODUCES_UNITS = 1u << 11;
}

struct UnitType {
    int id = -1;
    std::string name;
    std::string race;
    uint32_t bits = 0;
    int max_hp = 0, max_shields = 0, max_energy = 0;
    int minerals = 0, gas = 0, build_time = 0;
    int supply_required = 0, space_required = 0, space_provided = 0;
    int tile_width = 0, tile_height = 0;
    int dims[4] = {0, 0, 0, 0};
    int what_builds = -1;
    std::vector<std::pair<int, int>> required_units;
    int sight_range = 0;
    int ground_weapon = -1, air_weapon = -1;
    double top_speed = 0;
    bool has(uint32_t b) const { return (bits & b) != 0; }
    bool is_building() const { return has(uflag::BUILDING); }
    bool is_addon() const { return has(uflag::ADDON); }
    bool is_flyer() const { return has(uflag::FLYER); }
    bool is_worker() const { return has(uflag::WORKER); }
    bool is_resource() const { return has(uflag::RESOURCE_CONTAINER); }
    bool is_playable() const { return (race == "Terran" || race == "Zerg" || race == "Protoss") && !has(uflag::HERO) && !has(uflag::SUBUNIT); }
};

struct TechType {
    std::string name;
    int minerals = 0, gas = 0, energy = 0;
};

struct UpgradeType {
    std::string name;
    int minerals_base = 0, minerals_factor = 0, gas_base = 0, gas_factor = 0, max_repeats = 0;
    int required_units[3] = {-1, -1, -1};
    int minerals(int level) const { return minerals_base + (level - 1 > 0 ? level - 1 : 0) * minerals_factor; }
    int gas(int level) const { return gas_base + (level - 1 > 0 ? level - 1 : 0) * gas_factor; }
};

enum class Target : uint8_t { None, Unit, Loc };
enum class Exec : uint8_t { None, PickWorker, PickBuilding };
enum class Cmd : uint8_t {
    None, UnitMove, UnitAttack, UnitPatrol, UnitHold, UnitStop, UnitRightClick, UnitGather, UnitReturnCargo, UnitRepair, Build, BuildAddon,
    Train, Research, Upgrade, UnitUseTech, UnitSiege, UnitUnsiege, UnitCloak, UnitDecloak, UnitLoad, UnitUnloadAll, UnitLift, UnitLand,
    SetRally, Cancel, UnitUnload
};

struct Action {
    uint16_t id = 0;
    std::string name;
    std::string group;
    bool uses_select = false;
    int max_select = 0;
    int select_cap = -1;
    bool uses_queued = false;
    Target target = Target::None;
    int target_cap = -1;
    int loc_class = -1;
    Exec executor = Exec::None;
    Cmd command = Cmd::None;
    int unit_type = -1, tech = -1, upgrade = -1;
    int producer = -1;
    int cancel = -1;
    bool self_target = false;
};

extern const char* const kCapabilities[50];
extern const char* const kLocClasses[8];
int cap_index(const std::string& name);
int loc_index(const std::string& name);

struct Ids {
    uint16_t scv, marine, firebat, medic, ghost, vulture, tank, tank_sieged, goliath, wraith, dropship, vessel, battlecruiser, spider_mine, nuke,
        cc, comsat, silo, bunker, turret, refinery, factory, starport, science_facility, geyser, scanner_sweep, dark_swarm, disruption_web, none;
    uint16_t tech_stim, tech_lockdown, tech_emp, tech_mines, tech_siege, tech_matrix, tech_irradiate, tech_yamato, tech_cloak_field,
        tech_personnel_cloak, tech_restoration, tech_flare, tech_healing, tech_nuke;
    uint16_t order_research, order_upgrade, order_constructing, order_sieging, order_unsieging, order_harvest_gas, order_none;
    std::vector<uint16_t> orders_uninterruptible;
    std::vector<uint16_t> targetable_incomplete;
};

struct Tables {
    std::vector<UnitType> units;
    std::vector<TechType> techs;
    std::vector<UpgradeType> upgrades;
    std::vector<int> weapon_cooldown;
    std::vector<std::string> orders;
    std::vector<Action> actions;
    std::vector<uint16_t> terran_types;
    std::vector<uint16_t> observed_types;
    Ids ids{};
    const UnitType* unit(uint32_t id) const { return id < units.size() && units[id].id >= 0 ? &units[id] : nullptr; }
    int weapon_cd(int id) const { return id >= 0 && static_cast<size_t>(id) < weapon_cooldown.size() ? weapon_cooldown[id] : 0; }
};

std::shared_ptr<const Tables> load_tables(const std::string& dir, std::string& err);

}
