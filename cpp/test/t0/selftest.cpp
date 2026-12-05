#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "t0_test.hpp"
#include "testkit.hpp"
#include "uranium/t0.h"

namespace ur::t0::kit {

namespace {

struct Fail : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check(bool ok, const std::string& what) {
    if (!ok) throw Fail(what);
}

std::vector<Tile> builds(const Act& a, uint16_t ty) {
    std::vector<Tile> out;
    for (const Command& c : a.cmds)
        if (c.kind == CmdKind::Build && c.type == ty) out.push_back(c.tile);
    return out;
}

size_t trains(const Act& a, uint16_t ty) {
    size_t n = 0;
    for (const Command& c : a.cmds)
        if (c.kind == CmdKind::Train && c.type == ty) ++n;
    return n;
}

std::vector<std::vector<UnitId>> unit_orders(const Act& a, const std::function<bool(const CmdOrder&)>& pick) {
    std::vector<std::vector<UnitId>> out;
    for (const Command& c : a.cmds)
        if (c.kind == CmdKind::Unit && pick(c.order)) out.push_back(c.units);
    return out;
}

std::set<UnitId> ordered(const Act& a, const std::function<bool(const CmdOrder&)>& pick) {
    std::set<UnitId> out;
    for (const auto& v : unit_orders(a, pick)) out.insert(v.begin(), v.end());
    return out;
}

std::vector<size_t> lens(const std::vector<std::vector<UnitId>>& v) {
    std::vector<size_t> out;
    for (const auto& x : v) out.push_back(x.size());
    return out;
}

size_t total(const std::vector<std::vector<UnitId>>& v) {
    size_t n = 0;
    for (const auto& x : v) n += x.size();
    return n;
}

bool has_cmd(const Act& a, const Command& c) { return contains(a.cmds, c); }

auto is_order(Ord k) {
    return [k](const CmdOrder& o) { return o.k == k; };
}

auto eq_order(CmdOrder want) {
    return [want](const CmdOrder& o) { return o == want; };
}

CmdOrder attack_unit(UnitId id) { return CmdOrder::with_target(Ord::Attack, Target::U(id)); }
CmdOrder attack_pos(Pos p) { return CmdOrder::with_target(Ord::Attack, Target::At(p)); }
CmdOrder move_pos(Pos p) { return CmdOrder::with_target(Ord::Move, Target::At(p)); }

Mine refs(const std::vector<UnitState>& v) {
    Mine out;
    for (const UnitState& u : v) out.push_back(&u);
    return out;
}

Branch branch(const Brain& b) { return *b.react_branch(); }

Brain tp_teacher_vs(Race enemy) {
    GameInfo i = info(enemy);
    return Brain(i, Kit::for_build(Race::Terran, for_lobby(Build::TerranTp, i)), hints());
}

Brain tp_teacher() { return tp_teacher_vs(Race::Protoss); }

RawFrame tp_frame(uint32_t n, std::vector<UnitState> units, int32_t minerals, uint16_t supply_used) {
    return frame(n, std::move(units), minerals, supply_used, 200);
}

RawFrame with_gas(RawFrame f, int32_t g) {
    f.self_state.gas = g;
    return f;
}

RawFrame sieging(RawFrame f, bool researched, bool researching) {
    uint64_t bit = 1ull << TECH_TANK_SIEGE;
    f.self_state.tech = researched ? bit : 0;
    f.self_state.researching = researching ? bit : 0;
    return f;
}

UnitState building(UnitId id, uint16_t ty, Pos pos) { return with_flags(flags::BEING_CONSTRUCTED, unit(id, ty, pos)); }

const Pos GEYSER_AT = P(10 * 32 + 64 + 7 * 32, 10 * 32 + 48 - 3 * 32);
const Pos FACTORY_AT = P(10 * 32 + 64 + 320, 10 * 32 + 48 + 96);
UnitState geyser() { return owned(11, unit(5, GEYSER, GEYSER_AT)); }
UnitState factory() { return unit(8, FACTORY, FACTORY_AT); }
UnitState shop() { return unit(9, MACHINE_SHOP, P(FACTORY_AT.x + 96, FACTORY_AT.y + 16)); }

std::string tile_str(const std::vector<Tile>& v) {
    std::string s = "[";
    for (Tile t : v) s += "(" + std::to_string(t.x) + "," + std::to_string(t.y) + ")";
    return s + "]";
}

struct Case {
    const char* name;
    void (*run)();
};

void golden_digest_021_ac4() {
    check(golden_frame(8).units.size() == 6, "golden frame 8 units");
    check(fnv1a64("") == 0xcbf29ce484222325ull, "fnv empty");
}

void geometry_and_keys_022_ac3() {
    Pos at{1000, 1000};
    check(pick_key(true, P(1060, 1000), at) == pick_key(true, P(1066, 1000), at), "rings same");
    check(pick_key(true, P(1060, 1000), at) < pick_key(true, P(1200, 1000), at), "rings order");
    check(pick_key(false, P(1060, 1000), at) == 3600, "plain key");
    check(snap(P(1000, 1010)) == snap(P(1006, 1004)), "snap same");
    check(snap(P(1000, 1010)) == P(7 * 128 + 64, 7 * 128 + 64), "snap value");
    for (int64_t dy = -300; dy <= 300; dy += 7)
        for (int64_t dx = -300; dx <= 300; dx += 5) {
            double a = std::atan2(static_cast<double>(dy), static_cast<double>(dx));
            int64_t k = static_cast<int64_t>(std::round(a / 0.78539816339744830962));
            check(octant(dx, dy) == k, "octant " + std::to_string(dx) + "," + std::to_string(dy));
        }
    check(octant(-5, 0) == 4 && octant(0, 0) == 0 && octant(0, 5) == 2 && octant(0, -5) == -2, "octant axes");
}

int64_t atan2_octant(int64_t dx, int64_t dy) {
    double a = std::atan2(static_cast<double>(dy), static_cast<double>(dx));
    return static_cast<int64_t>(std::round(a / 0.78539816339744830962));
}

void octant_matches_atan2_at_boundaries_062_r7() {
    const int64_t pell[][2] = {{2, 1}, {5, 2}, {12, 5}, {29, 12}, {70, 29}, {169, 70}, {408, 169}, {985, 408}, {2378, 985}, {5741, 2378}};
    for (const auto& q : pell)
        for (int64_t scale = 1; q[0] * scale <= 9000; scale *= 3)
            for (int64_t ex = -1; ex <= 1; ++ex)
                for (int64_t ey = -1; ey <= 1; ++ey)
                    for (int sx = -1; sx <= 1; sx += 2)
                        for (int sy = -1; sy <= 1; sy += 2)
                            for (int swap = 0; swap < 2; ++swap) {
                                int64_t a = q[0] * scale + ex, b = q[1] * scale + ey;
                                int64_t dx = sx * (swap ? b : a), dy = sy * (swap ? a : b);
                                check(octant(dx, dy) == atan2_octant(dx, dy), "octant " + std::to_string(dx) + "," + std::to_string(dy));
                            }
    for (int64_t dy = -64; dy <= 64; ++dy)
        for (int64_t dx = -64; dx <= 64; ++dx)
            check(octant(dx, dy) == atan2_octant(dx, dy), "octant " + std::to_string(dx) + "," + std::to_string(dy));
    for (int64_t v : {1, 7, 255, 8191, 65535})
        check(octant(-v, 0) == 4 && octant(v, 0) == 0 && octant(0, v) == 2 && octant(0, -v) == -2 && octant(-v, -v) == -3 && octant(-v, v) == 3,
              "octant axes and diagonals " + std::to_string(v));
}

void cadences_on_game_clock_windows_022_ac3() {
    check(due_on(true, std::nullopt, 97, 48), "first observation of window");
    check(!due_on(true, std::nullopt, 105, 48), "not the first observation");
    check(!due_on(true, 97u, 100, 48), "same window");
    check(due_on(true, 97u, 145, 48), "next window");
    check(!due_on(false, 100u, 144, 48), "44 frames after");
    check(due_on(false, 100u, 148, 48), "48 frames after");
}

std::vector<RushRule> at_rules(const ReactParams& p, uint32_t n, std::vector<UnitState> units, const RuleContext& cx) {
    return rush_rules(p, frame(n, std::move(units), 0, 0), 0, cx);
}

using RR = std::vector<RushRule>;

void rush_rules_021_r8() {
    ReactParams p;
    RuleContext cx{{home()}, {THEIRS}, std::nullopt, {}, false};
    auto at = [&](uint32_t n, std::vector<UnitState> u) { return at_rules(p, n, std::move(u), cx); };
    Pos far = depot_center(Tile{60, 60});
    auto bld = [&](UnitId id, uint16_t hp) { return with_flags(flags::BEING_CONSTRUCTED, with_hp(hp, enemy(id, SPAWNING_POOL, far))); };
    check(pool_start_frame(2600, 188) == 2400 && pool_start_frame(2600, 187) == 2401 && pool_start_frame(100, 750) == 0, "pool start 2600");
    check(pool_start_frame(2480, 188) == 2280 && pool_start_frame(2480, 187) == 2281, "pool start 2480");
    check(at(2480, {bld(9, 188)}) == RR{RushRule::PoolStart}, "pool start 188");
    check(at(2480, {bld(9, 187)}).empty(), "pool start 187");
    check(at(2600, {bld(9, 188)}).empty(), "started at 1:40");
    check(p.pool_done_before == p.pool_start_max + 1200, "pool_done_before");
    check(at(3479, {enemy(9, SPAWNING_POOL, far)}) == RR{RushRule::PoolDone}, "pool done 3479");
    check(at(3480, {enemy(9, SPAWNING_POOL, far)}).empty(), "pool done 3480");
    check(at(3576, {enemy(9, SPAWNING_POOL, far)}).empty(), "muta pool 2:29");
    UnitState finished = with_hp(750, enemy(9, SPAWNING_POOL, far));
    check(at(3480, {finished}).empty(), "finished 3480");
    check(at(3000, {finished}) == RR{RushRule::PoolDone}, "finished 3000");
    auto lings = [&](uint32_t n) {
        std::vector<UnitState> v;
        for (uint32_t i = 0; i < n; ++i) v.push_back(enemy(30 + i, ZERGLING, far));
        return v;
    };
    check(at(4079, lings(2)) == RR{RushRule::Lings}, "lings 2 4079");
    check(at(4079, lings(1)).empty(), "lings 1");
    check(at(4080, lings(2)).empty(), "lings 2 4080");
    check(at(4319, lings(6)) == RR{RushRule::Lings}, "lings 6 4319");
    check(at(4319, lings(5)).empty(), "lings 5");
    check(at(4320, lings(6)).empty(), "lings 6 4320");
    auto near = [&](UnitId id, uint16_t ty) { return enemy(id, ty, P(home().x + 19 * 32, home().y + id)); };
    check(at(9000, {near(9, HYDRALISK), near(10, ZERGLING)}) == RR{RushRule::Army}, "army 2");
    check(at(9000, {near(9, ZERGLING)}).empty(), "army 1");
    check(at(9000, {near(9, ZERGLING), enemy(10, ZERGLING, P(home().x + 21 * 32, home().y))}).empty(), "army far");
    check(at(9000, {near(9, OVERLORD), near(10, DRONE), near(11, ZERGLING)}).empty(), "army non-combat");
    check(at(11520, {near(9, ZERGLING), near(10, ZERGLING)}).empty(), "after 8:00");
    Pos main = depot_center(THEIRS);
    std::vector<UnitState> v = {enemy(9, HATCHERY, main), with_flags(flags::BEING_CONSTRUCTED, with_hp(700, enemy(10, SPAWNING_POOL, P(main.x + 160, main.y))))};
    for (uint32_t i = 0; i < 6; ++i) v.push_back(enemy(20 + i, DRONE, P(main.x - 100, main.y + i * 8)));
    std::vector<Pos> known = {main};
    std::vector<Pos> two = {main, depot_center(NATURAL)};
    auto scout_at = [&](uint16_t tiles) { return std::optional<Pos>(P(main.x - tiles * 32, main.y)); };
    auto one = [&](uint32_t n, std::vector<UnitState> u, std::optional<Pos> sc, const std::vector<Pos>& k, bool ext) {
        return rush_rules(p, frame(n, std::move(u), 0, 0), 0, RuleContext{{home()}, {THEIRS}, sc, k, ext});
    };
    check(one(4000, v, scout_at(3), known, false) == RR{RushRule::Drones}, "drones");
    check(one(4000, v, scout_at(4), known, false).empty(), "scout 4 tiles away");
    check(one(4000, v, std::nullopt, known, false).empty(), "no scout");
    check(one(4000, v, scout_at(3), two, false).empty(), "a second hatchery");
    check(one(5040, v, scout_at(3), known, false).empty(), "after 3:30");
    std::vector<UnitState> seven = v;
    seven.push_back(enemy(40, DRONE, P(main.x - 100, main.y + 90)));
    check(one(4000, seven, scout_at(3), known, false).empty(), "7 drones");
    check(one(4000, {v[0]}, scout_at(3), known, false).empty(), "no pool");
    std::vector<UnitState> w = {enemy(9, HATCHERY, main), enemy(10, SPAWNING_POOL, P(main.x + 160, main.y))};
    for (uint32_t i = 0; i < 12; ++i) w.push_back(enemy(20 + i, DRONE, P(main.x - 100, main.y + i * 8)));
    check(one(3600, w, scout_at(3), known, false) == RR{RushRule::OneBase}, "one base 3600");
    check(one(5759, w, scout_at(3), known, false) == RR{RushRule::OneBase}, "one base 5759");
    check(one(3599, w, scout_at(3), known, false).empty(), "before 2:30");
    check(one(3479, w, scout_at(3), known, false) == RR{RushRule::PoolDone}, "before 2:25");
    check(one(5760, w, scout_at(3), known, false).empty(), "from 4:00");
    check(one(4000, w, scout_at(4), known, false).empty(), "one base scout 4");
    check(one(4000, w, std::nullopt, known, false).empty(), "one base no scout");
    check(one(4000, w, scout_at(3), two, false).empty(), "one base second hatchery");
    check(one(4000, w, scout_at(3), known, true).empty(), "extractor seen");
    check(one(4000, v, scout_at(3), known, false) == RR{RushRule::Drones}, "unfinished pool: drones only");
    check(one(4000, {w[0]}, scout_at(3), known, false).empty(), "one base no pool");
}

void one_base_rule_remembers_extractors_021_r8() {
    Pos main = depot_center(THEIRS);
    auto scout_units = [&]() {
        std::vector<UnitState> u = base(12);
        u.push_back(with_flags(flags::COMPLETED | flags::MOVING, unit(150, SCV, P(main.x - 64, main.y))));
        u.push_back(enemy(9, HATCHERY, main));
        u.push_back(enemy(10, SPAWNING_POOL, P(main.x + 160, main.y)));
        return u;
    };
    Brain b = react_teacher();
    b.scout = 150;
    b.scout_done = false;
    std::vector<UnitState> first = scout_units();
    first.push_back(enemy(11, EXTRACTOR, P(main.x + 200, main.y + 200)));
    b.act(frame(3500, first, 0, 24));
    b.act(frame(3700, scout_units(), 0, 24));
    check(!b.teacher_stats()->rule_frames.count(RushRule::OneBase), "extractor remembered");
    Brain c = react_teacher();
    c.scout = 150;
    c.act(frame(3700, scout_units(), 0, 24));
    auto rf = c.teacher_stats()->rule_frames;
    check(rf.count(RushRule::OneBase) && rf[RushRule::OneBase] == 3700, "one base at 3700");
    check(branch(c) == Branch::Defence, "defence");
}

void defence_at_the_natural_and_record_021_r8() {
    Brain b = react_teacher();
    Pos nat = depot_center(NATURAL);
    std::vector<UnitState> units = base(16);
    units.push_back(unit(4, CC, nat));
    units.push_back(with_flags(flags::BEING_CONSTRUCTED, with_hp(300, enemy(70, SPAWNING_POOL, depot_center(Tile{60, 60})))));
    b.act(frame(3000, units, 0, 40));
    check(branch(b) == Branch::Macro, "macro after late pool");
    units.push_back(enemy(90, ZERGLING, P(nat.x, nat.y + 8 * 32)));
    units.push_back(enemy(91, ZERGLING, P(nat.x + 20, nat.y + 8 * 32)));
    Act act = b.act(frame(6000, units, 100, 40));
    check(branch(b) == Branch::Defence, "defence");
    std::vector<Tile> t = builds(act, BUNKER);
    check(t.size() == 1, "one bunker " + debug_cmds(act.cmds));
    check(within(bunker_center(t[0]), nat, 10) && bunker_center(t[0]).y > nat.y, "bunker at the natural " + tile_str(t));
    ReactStats s = *b.teacher_stats();
    check(s.pool_start_frame == 2600u && s.pool_seen_frame == 3000u && s.lings_max == 2 && s.contact_frame == 6000u && s.rush_rule == RushRule::Army,
          "stats");
    check(s.rule_frames.count(RushRule::Army) && s.rule_frames[RushRule::Army] == 6000, "army rule frame");
}

void defence_base_fallbacks_021_r8() {
    Pos nat = depot_center(NATURAL);
    std::vector<UnitState> units = base(16);
    units.push_back(unit(4, CC, nat));
    Brain b = react_teacher();
    std::vector<UnitState> u = units;
    u.push_back(enemy(70, SPAWNING_POOL, depot_center(Tile{60, 60})));
    Act act = b.act(frame(3000, u, 100, 40));
    check(b.teacher_stats()->rush_rule == RushRule::PoolDone, "pool done");
    std::vector<Tile> t = builds(act, BUNKER);
    check(t.size() == 1 && within(bunker_center(t[0]), nat, 10) && !within(bunker_center(t[0]), home(), 10), "natural bunker " + tile_str(t));
    Brain c = react_teacher();
    u = units;
    u.push_back(enemy(90, ZERGLING, P(home().x + 5 * 32, home().y - 3 * 32)));
    u.push_back(enemy(91, ZERGLING, P(home().x + 6 * 32, home().y - 3 * 32)));
    act = c.act(frame(6000, u, 100, 40));
    check(c.teacher_stats()->rush_rule == RushRule::Army, "army");
    t = builds(act, BUNKER);
    check(t.size() == 1 && within(bunker_center(t[0]), home(), 10), "main bunker " + tile_str(t));
}

std::vector<UnitState> marines_at(uint32_t n, int dx, int dy, int step) {
    std::vector<UnitState> v;
    for (uint32_t i = 0; i < n; ++i) v.push_back(unit(200 + i, MARINE, P(home().x + dx, home().y + dy + step * static_cast<int>(i))));
    return v;
}

std::vector<UnitState> plus(std::vector<UnitState> a, const std::vector<UnitState>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void branch_switches_021_r8() {
    Brain b = react_teacher();
    b.act(frame(2000, base(12), 0, 24));
    check(branch(b) == Branch::Macro, "macro");
    std::vector<UnitState> units = base(12);
    units.push_back(enemy(90, ZERGLING, depot_center(Tile{60, 60})));
    units.push_back(enemy(91, ZERGLING, depot_center(Tile{60, 60})));
    Act act = b.act(frame(2008, units, 100, 24));
    check(branch(b) == Branch::Defence, "defence");
    std::vector<Tile> bunker = builds(act, BUNKER);
    check(bunker.size() == 1, "bunker " + debug_cmds(act.cmds));
    Pos c = bunker_center(bunker[0]);
    double d = std::sqrt(static_cast<double>(dist2(c, home()))) / 32.0;
    check(d >= 5.0 && d <= 7.0 && static_cast<int64_t>(c.y) - home().y > 0, "bunker distance " + tile_str(bunker));
    b.act(frame(2008 + 1400, plus(base(12), marines_at(7, 100, 0, 4)), 0, 40));
    check(branch(b) == Branch::Defence, "7 marines");
    std::vector<UnitState> u = plus(base(12), marines_at(8, 100, 0, 4));
    b.act(frame(2008 + 1439, u, 0, 40));
    check(branch(b) == Branch::Defence, "59.96 s");
    b.act(frame(2008 + 1440, u, 0, 40));
    check(branch(b) == Branch::Macro, "60 s");
    u.push_back(enemy(92, ZERGLING, P(home().x + 300, home().y)));
    u.push_back(enemy(93, ZERGLING, P(home().x + 330, home().y)));
    b.act(frame(5000, u, 0, 40));
    check(branch(b) == Branch::Defence, "defence again");
    ReactStats s = *b.teacher_stats();
    check(s.rush_frame == 2008u && s.rush_rule == RushRule::Lings && s.defences == 2 && s.macro_frame == 3448u && s.branch == Branch::Defence, "stats");
}

void bunker_site_skips_units_in_the_way_021_r8() {
    Brain b = react_teacher();
    RawFrame f = frame(3000, base(10), 0, 40);
    Pos to = b.bunker_facing(home(), std::nullopt);
    std::optional<Tile> first = b.bunker_site(f, home(), to, {});
    check(first.has_value(), "first site");
    f.units.push_back(with_flags(flags::COMPLETED, unit(300, OVERLORD, bunker_center(*first))));
    check(b.bunker_site(f, home(), to, {}) == first, "a flyer does not block");
    f.units.push_back(enemy(301, ZERGLING, bunker_center(*first)));
    std::optional<Tile> second = b.bunker_site(f, home(), to, {});
    check(second.has_value() && second != first, "second site");
    double d = std::sqrt(static_cast<double>(dist2(bunker_center(*second), home()))) / 32.0;
    check(d >= 4.0 && d <= 6.0, "second distance");
    check(clear_of_units(f, *second) && !clear_of_units(f, *first), "clear_of_units");
}

void macro_expands_to_the_natural_021_r8() {
    Brain b = react_teacher();
    std::vector<UnitState> units = base(14);
    units.push_back(enemy(80, HATCHERY, depot_center(THEIRS)));
    Act act = b.act(frame(3000, units, 350, 30));
    check(b.react->enemy_main.has_value(), "main found");
    check(builds(act, CC).empty() && trains(act, MARINE) == 0, "hold minerals " + debug_cmds(act.cmds));
    std::vector<UnitState> own;
    for (const UnitState& u : units)
        if (u.owner == 0) own.push_back(u);
    act = b.act(frame(3008, own, 400, 30));
    check(builds(act, CC) == std::vector<Tile>{NATURAL}, "expand " + debug_cmds(act.cmds));
    check(b.teacher_stats()->expand_frame == 3008u, "expand frame");
    Brain c = react_teacher();
    act = c.act(frame(5279, base(14), 600, 30));
    check(builds(act, CC).empty() && builds(act, BUNKER).empty(), "before 3:40 " + debug_cmds(act.cmds));
    act = c.act(frame(5280, base(14), 600, 30));
    check(builds(act, CC) == std::vector<Tile>{NATURAL}, "3:40 " + debug_cmds(act.cmds));
}

void natural_bunker_not_before_four_minutes_021_r8() {
    std::vector<UnitState> units = base(16);
    units.push_back(unit(4, CC, depot_center(NATURAL)));
    Brain b = react_teacher();
    Act act = b.act(frame(5759, units, 500, 40));
    check(builds(act, BUNKER).empty(), "5759 " + debug_cmds(act.cmds));
    act = b.act(frame(5760, units, 500, 40));
    std::vector<Tile> t = builds(act, BUNKER);
    check(t.size() == 1, "5760 " + debug_cmds(act.cmds));
    check(bunker_center(t[0]).y > depot_center(NATURAL).y, "south " + tile_str(t));
    Brain c = react_teacher();
    units.back().flags = flags::BEING_CONSTRUCTED;
    act = c.act(frame(6000, units, 500, 40));
    check(builds(act, BUNKER).empty(), "unfinished natural " + debug_cmds(act.cmds));
}

void defence_loads_four_and_holds_the_rest_021_r8() {
    Brain b = react_teacher();
    std::vector<UnitState> units = base(12);
    Pos bunker = P(home().x + 5 * 32, home().y);
    units.push_back(with_hp(BUNKER_HP, unit(5, BUNKER, bunker)));
    for (uint32_t i = 0; i < 6; ++i) units.push_back(unit(200 + i, MARINE, P(home().x + 40, home().y + 100 + 8 * i)));
    units.push_back(enemy(90, ZERGLING, depot_center(Tile{60, 60})));
    units.push_back(enemy(91, ZERGLING, depot_center(Tile{60, 60})));
    Act act = b.act(frame(3000, units, 0, 40));
    check(branch(b) == Branch::Defence, "defence");
    check(lens(unit_orders(act, eq_order(CmdOrder::with_id(Ord::Load, 5)))) == std::vector<size_t>{4}, "load 4 " + debug_cmds(act.cmds));
    check(total(unit_orders(act, is_order(Ord::Move))) == 2, "walk 2 " + debug_cmds(act.cmds));
    Pos spot = toward(bunker, home(), 2.0);
    for (UnitState& u : units)
        if (u.unit_type == MARINE) u.pos = spot;
    int k = 0;
    for (UnitState& u : units)
        if (u.unit_type == MARINE && k < 2) {
            u.loaded_in = 5;
            ++k;
        }
    act = b.act(frame(3048, units, 0, 40));
    size_t loads = total(unit_orders(act, eq_order(CmdOrder::with_id(Ord::Load, 5))));
    size_t holds = total(unit_orders(act, is_order(Ord::Hold)));
    check(loads == 2 && holds == 2, "load 2 hold 2 " + debug_cmds(act.cmds));
    check(unit_orders(act, [](const CmdOrder& o) { return o.k == Ord::Attack && !o.target.is_unit; }).empty(), "no waves in D");
}

void defence_pulls_repairs_and_releases_scvs_021_r8() {
    Brain b = react_teacher();
    b.scout_done = true;
    std::vector<UnitState> units = base(20);
    Pos bunker = P(home().x + 5 * 32, home().y + 64);
    units.push_back(with_hp(300, unit(5, BUNKER, bunker)));
    units.push_back(enemy(90, ZERGLING, P(bunker.x, bunker.y + 64)));
    units.push_back(enemy(91, ZERGLING, P(home().x - 150, home().y + 40)));
    units.push_back(enemy(92, ZERGLING, P(home().x + 2 * 32, home().y + 6 * 32 - 20)));
    Act act = b.act(frame(3000, units, 0, 40));
    check(branch(b) == Branch::Defence, "defence");
    std::vector<std::pair<std::vector<UnitId>, UnitId>> attack;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Unit && c.order.k == Ord::Attack && c.order.target.is_unit) attack.push_back({c.units, c.order.target.unit});
    check(attack.size() == 1, "one pull " + debug_cmds(act.cmds));
    check(attack[0].first.size() == 6 && attack[0].second == 90, "min(6, 20 - 4) onto the zergling nearest the bunker");
    auto repair = unit_orders(act, eq_order(CmdOrder::with_id(Ord::Repair, 5)));
    check(lens(repair) == std::vector<size_t>{2}, "repair 2 " + debug_cmds(act.cmds));
    for (UnitId id : repair[0]) check(!contains(attack[0].first, id), "repairers not pulled");
    std::vector<UnitId> pulled = attack[0].first;
    for (const auto& g : unit_orders(act, is_order(Ord::Gather)))
        for (UnitId id : g) check(!contains(pulled, id), "pulled not gathering");
    std::vector<UnitState> away;
    for (const UnitState& u : units)
        if (u.owner != 1 || u.id == 92) away.push_back(u);
    for (UnitState& u : away)
        if (u.unit_type == BUNKER) u.hp = BUNKER_HP;
    act = b.act(frame(3008, away, 0, 40));
    check(contains(unit_orders(act, is_order(Ord::Gather)), pulled), "pulled gather " + debug_cmds(act.cmds));
    check(unit_orders(act, [](const CmdOrder& o) { return o.k == Ord::Attack && o.target.is_unit; }).empty(), "no chase");
    for (UnitId id : b.react_busy()) check(!contains(pulled, id), "pulled released");
    act = b.act(frame(3048, away, 0, 40));
    check(contains(unit_orders(act, is_order(Ord::Gather)), repair[0]), "repairers gather " + debug_cmds(act.cmds));
    check(b.react_busy().empty(), "none busy");

    Brain c = react_teacher();
    c.scout_done = true;
    std::vector<UnitState> u = base(20);
    u.push_back(enemy(93, ZERGLING, P(home().x + 6 * 32, home().y)));
    u.push_back(enemy(94, ZERGLING, P(home().x + 6 * 32, home().y + 10)));
    act = c.act(frame(3000, u, 0, 40));
    check(branch(c) == Branch::Defence, "defence c");
    check(unit_orders(act, [](const CmdOrder& o) { return o.k == Ord::Attack && o.target.is_unit; }).empty(), "no pull at 6 tiles");
    for (UnitState& x : u)
        if (x.id == 93) x.pos = P(home().x + 5 * 32 - 4, home().y);
    act = c.act(frame(3048, u, 0, 40));
    check(lens(unit_orders(act, eq_order(attack_unit(93)))) == std::vector<size_t>{6}, "pull 6 " + debug_cmds(act.cmds));
}

RawFrame defence_frame(uint32_t n, std::vector<UnitState> extra, int32_t minerals) {
    std::vector<UnitState> units = base(12);
    units.push_back(enemy(90, ZERGLING, depot_center(Tile{60, 60})));
    units.push_back(enemy(91, ZERGLING, depot_center(Tile{60, 60})));
    units.insert(units.end(), extra.begin(), extra.end());
    return frame(n, units, minerals, 24);
}

void bunker_order_expires_without_a_bunker_041_r22() {
    ReactParams p;
    check(p.bunker_order_expiry == 144, "expiry");
    Brain b = react_teacher();
    b.scout_done = true;
    Act act = b.act(defence_frame(2008, {}, 100));
    check(branch(b) == Branch::Defence, "defence");
    std::vector<Tile> site = builds(act, BUNKER);
    check(site.size() == 1, "site " + debug_cmds(act.cmds));
    UnitId worker = 0;
    for (const Pending& q : b.pending)
        if (q.ty == BUNKER) {
            worker = q.worker;
            break;
        }
    act = b.act(defence_frame(2008 + 143, {}, 100));
    check(builds(act, BUNKER).empty(), "143 frames: still ordered");
    Brain walking = react_teacher();
    walking.scout_done = true;
    walking.act(defence_frame(2008, {}, 100));
    RawFrame f = defence_frame(2008 + 144, {}, 100);
    for (UnitState& u : f.units)
        if (u.id == worker) u.order = ORDER_PLACE_BUILDING;
    check(builds(walking.act(f), BUNKER).empty(), "the builder walks to the site");
    Brain elsewhere = react_teacher();
    elsewhere.scout_done = true;
    elsewhere.act(defence_frame(2008, {}, 100));
    f = defence_frame(2008 + 144, {}, 100);
    for (UnitState& u : f.units)
        if (u.id == worker) {
            u.order = ORDER_PLACE_BUILDING;
            u.order_pos = Pos{10, 10};
        }
    check(builds(elsewhere.act(f), BUNKER).size() == 1, "placing something else: ordered again");
    Brain started = react_teacher();
    started.scout_done = true;
    started.act(defence_frame(2008, {}, 100));
    Pos nearp = P(bunker_center(site[0]).x + 32, bunker_center(site[0]).y);
    act = started.act(defence_frame(2008 + 144, {with_flags(flags::BEING_CONSTRUCTED, unit(60, BUNKER, nearp))}, 100));
    check(builds(act, BUNKER).empty(), "started");
    bool any = false;
    for (const Pending& q : started.pending)
        if (q.ty == BUNKER) any = true;
    check(any, "pending kept");
    act = b.act(defence_frame(2008 + 144, {}, 100));
    check(builds(act, BUNKER).size() == 1, "expired: ordered again " + debug_cmds(act.cmds));
    for (const Pending& q : b.pending)
        if (q.ty == BUNKER) check(q.issued == 2152, "issued 2152");
    check(!bunker_order_stale(p, Pending{DEPOT, Tile{0, 0}, 1, 0}, defence_frame(10000, {}, 0), {}), "depot never stale");
}

void lifted_buildings_train_nothing_041_r22() {
    Brain b = react_teacher();
    b.scout_done = true;
    Act act = b.act(frame(3000, base(12), 1000, 24));
    check(trains(act, SCV) == 1 && trains(act, MARINE) == 1, "trains " + debug_cmds(act.cmds));
    std::vector<UnitState> units = base(12);
    for (UnitState& u : units)
        if (u.unit_type == CC || u.unit_type == BARRACKS) u.flags |= flags::LIFTED;
    Brain c = react_teacher();
    act = c.act(frame(3000, units, 1000, 24));
    check(trains(act, SCV) == 0 && trains(act, MARINE) == 0, "lifted " + debug_cmds(act.cmds));
}

void scout_is_chosen_again_from_each_observation_041_r22() {
    auto start = [](Brain& b) {
        b.act(dark(frame(508, cc_only(9), 200, 18)));
        b.act(dark(frame(516, cc_only(9), 100, 18)));
        check(b.scout.has_value(), "scout");
        return *b.scout;
    };
    auto with = [](uint32_t n, const std::function<void(UnitState&)>& fn) {
        std::vector<UnitState> u = cc_only(9);
        for (UnitState& x : u) fn(x);
        return dark(frame(n, u, 100, 18));
    };
    auto moves = [](const Act& a) { return unit_orders(a, eq_order(move_pos(depot_center(THEIRS)))); };
    {
        Brain b = react_teacher();
        UnitId s = start(b);
        auto walking = [s](UnitState& u) {
            if (u.id == s) {
                u.order = ORDER_MOVE;
                u.order_pos = depot_center(THEIRS);
                u.flags = flags::COMPLETED;
            }
        };
        for (uint32_t n : {524u, 564u, 600u, 700u}) {
            Act act = b.act(with(n, walking));
            check(b.scout == s, "same scout frame " + std::to_string(n));
            for (const auto& m : moves(act)) check(m == std::vector<UnitId>{s}, "moves the scout only");
        }
    }
    {
        Brain b = react_teacher();
        UnitId s = start(b);
        auto mining = [s](UnitState& u) {
            if (u.id == s) u.flags = flags::COMPLETED | flags::GATHERING | flags::CARRYING;
        };
        b.act(with(524, mining));
        check(b.scout == s, "within 48 frames of the order");
        Act act = b.act(with(564, mining));
        check(b.scout.has_value() && *b.scout != s, "new scout");
        UnitId t = *b.scout;
        check(moves(act) == std::vector<std::vector<UnitId>>{{t}}, "the new scout is ordered at once");
        auto model_scout = [&](UnitState& u) {
            mining(u);
            if (u.id == 108) {
                u.order = ORDER_MOVE;
                u.order_pos = depot_center(THEIRS);
                u.flags = flags::COMPLETED;
            }
        };
        act = b.act(with(620, model_scout));
        check(b.scout == 108u, "taken over by 108");
        check(moves(act) == std::vector<std::vector<UnitId>>{{108}}, "108 moves " + debug_cmds(act.cmds));
    }
    {
        Brain b = react_teacher();
        UnitId s = start(b);
        std::vector<UnitState> u = cc_only(9);
        std::erase_if(u, [s](const UnitState& x) { return x.id == s; });
        b.act(dark(frame(530, u, 100, 18)));
        check(b.scout.has_value() && *b.scout != s && !b.scout_done, "died in main: chosen again");
        UnitId t = *b.scout;
        auto far = [t](UnitState& x) {
            if (x.id == t) {
                x.pos = Pos{2000, 2000};
                x.flags = flags::COMPLETED;
            }
        };
        b.act(with(540, far));
        u = cc_only(9);
        std::erase_if(u, [t](const UnitState& x) { return x.id == t; });
        b.act(dark(frame(548, u, 100, 18)));
        check(!b.scout && b.scout_done, "died out of main: done");
    }
}

void pulled_scvs_are_chosen_again_from_each_observation_041_r22() {
    struct Setup {
        Brain b;
        std::vector<UnitState> units;
        std::vector<UnitId> first;
    };
    auto setup = []() {
        Brain b = react_teacher();
        b.scout_done = true;
        std::vector<UnitState> units = base(20);
        Pos bunker = P(home().x + 5 * 32, home().y + 64);
        units.push_back(with_hp(BUNKER_HP, unit(5, BUNKER, bunker)));
        units.push_back(enemy(90, ZERGLING, P(bunker.x, bunker.y + 64)));
        units.push_back(enemy(91, ZERGLING, P(bunker.x + 40, bunker.y + 70)));
        Act act = b.act(frame(3000, units, 0, 40));
        auto first = unit_orders(act, eq_order(attack_unit(90)));
        check(lens(first) == std::vector<size_t>{6}, "first pull " + debug_cmds(act.cmds));
        return Setup{std::move(b), units, first[0]};
    };
    auto attack_at = [](const Act& a) { return unit_orders(a, eq_order(attack_unit(90))); };
    {
        Setup s = setup();
        for (UnitState& u : s.units)
            if (contains(s.first, u.id)) {
                u.order = 10;
                u.order_target = 90;
                u.flags = flags::COMPLETED;
            }
        Act act = s.b.act(frame(3048, s.units, 0, 40));
        check(attack_at(act) == std::vector<std::vector<UnitId>>{s.first}, "same pull " + debug_cmds(act.cmds));
    }
    {
        Setup s = setup();
        for (UnitState& u : s.units) {
            if (contains(s.first, u.id)) {
                u.pos = P(home().x - 300, home().y);
                u.flags = flags::COMPLETED | flags::GATHERING;
            } else if (u.id == 100 || u.id == 101) {
                u.order = 10;
                u.order_target = 90;
                u.flags = flags::COMPLETED;
            }
        }
        Act act = s.b.act(frame(3008, s.units, 0, 40));
        check(attack_at(act).empty(), "no order within 48");
        std::vector<UnitId> busy = s.b.react_busy();
        for (UnitId id : s.first) check(contains(busy, id), "still busy");
        act = s.b.act(frame(3048, s.units, 0, 40));
        auto now = attack_at(act);
        check(now.size() == 1 && now[0].size() == 6, "six " + debug_cmds(act.cmds));
        check(contains(now[0], 100u) && contains(now[0], 101u), "taken over");
        for (UnitId id : now[0]) check(!contains(s.first, id), "the mining ones are dropped");
    }
}

void main_bunker_faces_out_of_the_main_021_r8() {
    MapHints h{{OURS, THEIRS, NATURAL}, {Tile{13, 12}, Tile{12, 13}, Tile{10, 20}}};
    Brain b(info(), Kit::for_build(Race::Terran, Build::TerranReact), h);
    check(b.bunker_facing(home(), std::nullopt) == P(10 * 32 + 16, 20 * 32 + 16), "faces the far choke");
    std::optional<Tile> t = b.bunker_site(frame(3000, base(10), 0, 40), home(), b.bunker_facing(home(), std::nullopt), {});
    check(t && bunker_center(*t).y > home().y + 3 * 32, "south, toward the natural");
    MapHints h2{{OURS, THEIRS, NATURAL}, {Tile{13, 12}}};
    Brain c(info(), Kit::for_build(Race::Terran, Build::TerranReact), h2);
    check(c.bunker_facing(home(), std::nullopt) == depot_center(NATURAL), "faces the natural");
}

void main_bunker_site_is_kept_free_021_r8() {
    Brain b = react_teacher();
    std::vector<UnitState> units = base(12);
    b.act(frame(100, units, 0, 24));
    check(b.react->main_site.has_value(), "planned");
    Tile site = *b.react->main_site;
    RawFrame f = frame(200, units, 2000, 24);
    Mine mine;
    for (const UnitState& u : f.units)
        if (u.owner == 0) mine.push_back(&u);
    Cmds cmds;
    for (uint16_t ty : {DEPOT, BARRACKS, DEPOT, BARRACKS, DEPOT, BARRACKS, DEPOT, DEPOT}) check(b.order_build(ty, f, mine, home(), {}, cmds), "ordered");
    int32_t bx = site.x, by = site.y;
    for (const Pending& p : b.pending) {
        Pos s = tile_size(p.ty);
        int32_t x = p.tile.x, y = p.tile.y;
        check(x + s.x <= bx || bx + 3 <= x || y + s.y <= by || by + 2 <= y, "covers the bunker site");
        check(p.tile != NATURAL, "not on the natural");
    }
    std::vector<UnitState> u = units;
    u.push_back(enemy(90, ZERGLING, depot_center(Tile{60, 60})));
    u.push_back(enemy(91, ZERGLING, depot_center(Tile{60, 60})));
    Act act = b.act(frame(3000, u, 100, 24));
    check(builds(act, BUNKER) == std::vector<Tile>{site}, "bunker on the site " + debug_cmds(act.cmds));
}

void fallback_bunker_site_stays_within_nine_tiles_021_r8() {
    Brain b = react_teacher();
    RawFrame f = frame(3000, base(10), 0, 40);
    int32_t hx = home().x / 32, hy = home().y / 32;
    UnitId id = 400;
    for (int32_t y = hy - 8; y <= hy + 8; ++y)
        for (int32_t x = hx - 8; x <= hx + 8; ++x) {
            int32_t d2 = (x - hx) * (x - hx) + (y - hy) * (y - hy);
            if (x >= 0 && y >= 0 && d2 >= 9 && d2 <= 49) f.units.push_back(enemy(id++, ZERGLING, P(x * 32 + 16, y * 32 + 16)));
        }
    if (auto t = b.bunker_site(f, home(), b.bunker_facing(home(), std::nullopt), {})) check(within(bunker_center(*t), home(), BUNKER_SEARCH_MAX), "within 9");
    std::erase_if(f.units, [](const UnitState& u) { return !(u.owner != 1 || dist2(u.pos, home()) < 5 * 5 * 32 * 32); });
    auto t = b.bunker_site(f, home(), b.bunker_facing(home(), std::nullopt), {});
    check(t.has_value(), "a site beyond 5 tiles");
    check(within(bunker_center(*t), home(), BUNKER_SEARCH_MAX), "within 9 b");
}

void no_bunker_before_four_minutes_without_rush_evidence_021_r8() {
    Brain b = react_teacher();
    size_t bunkers = 0;
    bool expanded = false;
    for (uint32_t n = 8; n <= 5760; n += 8) {
        uint32_t scvs = std::min<uint32_t>(4 + n / 300, 22);
        std::vector<UnitState> u = n < 1600 ? cc_only(scvs, 4) : base(scvs);
        if (n >= 2800 && n < 3100) {
            Pos m = depot_center(THEIRS);
            u.push_back(enemy(80, HATCHERY, m));
            for (uint32_t i = 0; i < 10; ++i) u.push_back(enemy(81 + i, DRONE, P(m.x - 100, m.y + 8 * i)));
        }
        if (n >= 4000) u.push_back(enemy(95, OVERLORD, P(home().x + 64, home().y + 64)));
        Act act = b.act(frame(n, u, 450, static_cast<uint16_t>(2 * scvs)));
        bunkers += builds(act, BUNKER).size();
        expanded |= contains(builds(act, CC), NATURAL);
    }
    check(bunkers == 0 && branch(b) == Branch::Macro, "no bunker, macro");
    check(expanded, "expanded");
}

void opening_and_scout_021_r8() {
    Brain b = react_teacher();
    Act act = b.act(dark(frame(500, cc_only(8), 200, 16)));
    check(builds(act, DEPOT).empty(), "8 supply");
    check(!b.scout, "no scout before the first depot order");
    act = b.act(dark(frame(508, cc_only(9), 200, 18)));
    check(builds(act, DEPOT).size() == 1, "9 supply");
    UnitId builder = b.pending[0].worker;
    act = b.act(dark(frame(516, cc_only(9), 100, 18)));
    check(b.scout.has_value() && *b.scout != builder, "scout not the builder");
    check(has_cmd(act, Command::unit_cmd({*b.scout}, move_pos(depot_center(THEIRS)))), "scout moves " + debug_cmds(act.cmds));
    std::vector<UnitState> units = cc_only(10);
    units.push_back(unit(6, DEPOT, P(home().x, home().y - 160)));
    check(builds(react_teacher().act(frame(1500, units, 200, 20)), BARRACKS).empty(), "10 supply");
    check(builds(react_teacher().act(dark(frame(1500, units, 200, 22))), BARRACKS).size() == 1, "11 supply");
    units.push_back(with_flags(flags::BEING_CONSTRUCTED, unit(2, BARRACKS, P(home().x + 200, home().y + 160))));
    check(builds(react_teacher().act(frame(1600, units, 200, 28)), DEPOT).empty(), "14 supply");
    check(builds(react_teacher().act(frame(1600, units, 200, 30)), DEPOT).size() == 1, "15 supply");
}

void same_observations_same_commands_021_r8() {
    auto script = []() {
        Brain b = react_teacher();
        std::vector<std::vector<Command>> out;
        std::vector<std::vector<UnitState>> extras = {{}, {enemy(90, ZERGLING, P(home().x + 100, home().y)), enemy(91, ZERGLING, P(home().x + 130, home().y))}, {}};
        for (size_t i = 0; i < extras.size(); ++i) {
            std::vector<UnitState> u = plus(base(12), extras[i]);
            u = plus(u, marines_at(5, 50, 0, 6));
            out.push_back(b.act(frame(3000 + 48 * static_cast<uint32_t>(i), u, 300, 40)).cmds);
        }
        return out;
    };
    auto a = script(), c = script();
    check(a == c, "same commands");
    bool any = false;
    for (const auto& v : a)
        for (const Command& x : v)
            if (x.kind == CmdKind::Unit && x.order.k == Ord::Attack && x.order.target.is_unit) any = true;
    check(any, "a pull happens");
}

GameInfo walled_info() {
    GameInfo i = info();
    for (int y = 17; y <= 18; ++y)
        for (int x = 0; x < 128; ++x) {
            if (x >= 24 && x <= 27) continue;
            i.static_map.buildable.set(x, y, false);
            for (int c = 0; c < 16; ++c) i.static_map.walkable.set(x * 4 + c % 4, y * 4 + c / 4, false);
        }
    return i;
}

void main_bunker_site_on_the_ground_path_021_r8() {
    GameInfo i = walled_info();
    std::set<Tile> solid;
    std::vector<Tile> path = ground_path(i.static_map.walkable, Tile{12, 11}, Tile{12, 27}, solid);
    check(!path.empty() && path.front() == Tile{12, 11} && path.back() == Tile{12, 27}, "ends");
    bool through = false;
    for (Tile t : path)
        if (t.y >= 17 && t.y <= 18 && t.x >= 24 && t.x <= 27) through = true;
    check(through, "through the gap");
    for (size_t k = 1; k < path.size(); ++k) {
        int dx = path[k - 1].x - path[k].x, dy = path[k - 1].y - path[k].y;
        check(dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1, "steps");
    }
    for (Tile t : path) check(!(t.y >= 17 && t.y <= 18) || (t.x >= 24 && t.x <= 27), "no wall crossing");
    std::set<Tile> all;
    for (uint16_t x = 24; x <= 27; ++x)
        for (uint16_t y = 17; y <= 18; ++y) all.insert(Tile{x, y});
    check(ground_path(i.static_map.walkable, Tile{12, 11}, Tile{12, 27}, all).empty(), "blocked");
    Brain b(i, Kit::for_build(Race::Terran, Build::TerranReact), hints());
    b.act(frame(100, cc_only(10), 0, 20));
    check(b.react->main_path && b.react->main_site, "planned");
    std::vector<Tile> mp = *b.react->main_path;
    Tile site = *b.react->main_site;
    Pos c = bunker_center(site);
    double d = std::sqrt(static_cast<double>(dist2(c, home()))) / 32.0;
    check(d >= 5.0 && d <= 7.0, "5..7 tiles");
    bool on = false;
    for (Tile t : mp)
        if (within(c, P(t.x * 32 + 16, t.y * 32 + 16), 2)) on = true;
    check(on, "on the path");
    check(c.x > home().x, "toward the ramp (east)");
}

void defence_marines_attack_or_hold_021_r8() {
    auto run = [](uint32_t marines) {
        Brain b = react_teacher();
        b.scout_done = true;
        std::vector<UnitState> u = plus(base(12), marines_at(marines, 100, 100, 4));
        u.push_back(enemy(90, ZERGLING, P(home().x + 8 * 32, home().y)));
        u.push_back(enemy(91, ZERGLING, P(home().x + 8 * 32, home().y + 20)));
        Act act = b.act(frame(3000, u, 0, 40));
        check(branch(b) == Branch::Defence, "defence");
        size_t attack = total(unit_orders(act, [](const CmdOrder& o) { return o.k == Ord::Attack && !o.target.is_unit; }));
        size_t walk = 0;
        for (const auto& v : unit_orders(act, is_order(Ord::Move)))
            for (UnitId id : v)
                if (id >= 200) ++walk;
        return std::tuple<size_t, size_t, bool>{attack, walk, b.react_marines_attack()};
    };
    check(run(4) == std::tuple<size_t, size_t, bool>{4, 0, true}, "4 marines vs 2 zerglings: attack");
    check(run(3) == std::tuple<size_t, size_t, bool>{0, 3, false}, "3 marines vs 2 zerglings: hold");
}

void macro_return_at_twelve_marines_021_r8() {
    auto at = [](Brain& b, uint32_t n, uint32_t marines) {
        std::vector<UnitState> u = plus(base(12), marines_at(marines, 100, 0, 4));
        u.push_back(enemy(90, ZERGLING, P(home().x + 9 * 32, home().y)));
        u.push_back(enemy(91, ZERGLING, P(home().x + 9 * 32, home().y + 20)));
        b.act(frame(n, u, 0, 40));
        return branch(b);
    };
    Brain b = react_teacher();
    b.scout_done = true;
    check(at(b, 3000, 2) == Branch::Defence, "2 marines");
    check(at(b, 3048, 11) == Branch::Defence, "11 marines under contact");
    check(at(b, 3096, 12) == Branch::Macro, "12 marines whatever the contact");
    check(at(b, 3144, 12) == Branch::Macro, "R with 12 marines keeps M");
    check(b.teacher_stats()->macro_frame == 3096u, "macro frame");
    check(at(b, 3192, 11) == Branch::Defence, "fewer than 12 again");
}

void construction_resumes_without_a_builder_021_r8() {
    Brain b = react_teacher();
    b.scout_done = true;
    Pos rax = P(home().x + 7 * 32, home().y - 4 * 32);
    std::vector<UnitState> u = base(12);
    u.push_back(with_flags(flags::BEING_CONSTRUCTED, with_hp(900, unit(50, BARRACKS, rax))));
    auto right_click = [](const Act& a) { return unit_orders(a, eq_order(CmdOrder::with_target(Ord::RightClick, Target::U(50)))); };
    check(right_click(b.act(frame(3000, u, 0, 30))).empty(), "3000");
    check(right_click(b.act(frame(3047, u, 0, 30))).empty(), "3047");
    Act act = b.act(frame(3048, u, 0, 30));
    const UnitState* nb = nullptr;
    for (const UnitState& x : u)
        if (x.unit_type == SCV && (nb == nullptr || std::tuple<int64_t, UnitId>{dist2(x.pos, rax), x.id} < std::tuple<int64_t, UnitId>{dist2(nb->pos, rax), nb->id}))
            nb = &x;
    UnitId nearest_id = nb->id;
    check(right_click(act) == std::vector<std::vector<UnitId>>{{nearest_id}}, "resume " + debug_cmds(act.cmds));
    check(contains(b.react_busy(), nearest_id), "busy");
    check(right_click(b.act(frame(3090, u, 0, 30))).empty(), "3090");
    check(right_click(b.act(frame(3096, u, 0, 30))) == std::vector<std::vector<UnitId>>{{nearest_id}}, "3096");
    for (UnitState& x : u)
        if (x.id == nearest_id) {
            x.order = ORDER_CONSTRUCTING;
            x.order_target = 50;
            x.flags = flags::COMPLETED | flags::CONSTRUCTING;
        }
    check(right_click(b.act(frame(3200, u, 0, 30))).empty(), "3200");
    check(b.react->resumers.empty() && !contains(b.react_busy(), nearest_id), "released");
}

void builder_harassed_by_a_worker_021_r8() {
    Brain b = react_teacher();
    b.scout_done = true;
    std::vector<UnitState> u = base(12);
    for (UnitState& x : u)
        if (x.unit_type == SCV) x.flags = flags::COMPLETED | flags::GATHERING;
    Pos at = P(home().x + 6 * 32, home().y - 3 * 32);
    u.push_back(with_flags(flags::COMPLETED | flags::CONSTRUCTING | flags::UNDER_ATTACK, unit(99, SCV, at)));
    u.push_back(enemy(80, DRONE, P(at.x + 40, at.y)));
    Act act = b.act(frame(1500, u, 0, 24));
    check(branch(b) == Branch::Macro, "macro");
    auto guards = unit_orders(act, eq_order(attack_unit(80)));
    check(lens(guards) == std::vector<size_t>{2}, "two guards " + debug_cmds(act.cmds));
    check(!contains(guards[0], 99u), "not the builder");
    for (UnitState& x : u)
        if (x.id == 80) x.pos = P(at.x + 5 * 32, at.y);
    b.act(frame(1548, u, 0, 24));
    check(contains(b.react_busy(), guards[0][0]), "still guarding");
    for (UnitState& x : u)
        if (x.id == 80) x.pos = P(at.x + 7 * 32, at.y);
    act = b.act(frame(1556, u, 0, 24));
    check(contains(unit_orders(act, is_order(Ord::Gather)), guards[0]), "back to minerals " + debug_cmds(act.cmds));
    check(b.react_busy().empty(), "released");
}

void build_id_021_r8() {
    Build t = Build::TerranReact;
    check(std::string(build_name(t)) == "terran_react" && std::string(build_id_tag(t)) == "react" && build_race(t) == Race::Terran && needs_map_hints(t),
          "names");
    check(Kit::for_build(Race::Terran, t).react.has_value(), "terran react");
    check(!Kit::for_build(Race::Zerg, t).react.has_value(), "zerg no react");
    check(!Kit::terran().react && !Kit::terran_drop().react && !needs_map_hints(Build::TerranDrop), "others");
}

PlayerInfo player(uint8_t id, Race r, std::optional<Tile> start, bool self, bool en) {
    PlayerInfo p;
    p.id = id;
    p.race = r;
    p.start_tile = start;
    p.is_self = self;
    p.is_enemy = en;
    return p;
}

StaticMap open_map(uint16_t w, uint16_t h) {
    StaticMap m;
    m.width_tiles = w;
    m.height_tiles = h;
    m.walkable = BitGrid::make(static_cast<uint16_t>(w * 4), static_cast<uint16_t>(h * 4));
    m.buildable = BitGrid::filled(w, h);
    return m;
}

UnitState at_tile(uint16_t ty, Tile t) {
    Pos s = tile_size(ty);
    UnitState u;
    u.unit_type = ty;
    u.pos = P(t.x * 32 + s.x * 16, t.y * 32 + s.y * 16);
    return u;
}

void placement_avoids_cc_and_minerals_021_r8() {
    Placer p(open_map(64, 64));
    std::vector<UnitState> units = {at_tile(CC, Tile{30, 30}), at_tile(176, Tile{30, 25})};
    auto t = p.find(DEPOT, P(30 * 32 + 64, 30 * 32 + 48), units, {});
    check(t.has_value(), "found");
    auto overlaps = [&](int x0, int y0, int w, int h, int pad) {
        int lo_x = std::max(0, x0 - pad), lo_y = std::max(0, y0 - pad);
        return t->x + 3 > lo_x && t->x < x0 + w + pad && t->y + 2 > lo_y && t->y < y0 + h + pad;
    };
    check(!overlaps(30, 30, 4, 3, 1), "cc");
    check(!overlaps(30, 25, 2, 1, 3), "minerals");
}

void reserved_footprints_are_respected_021_r8() {
    Placer p(open_map(64, 64));
    auto first = p.find(BARRACKS, Pos{1000, 1000}, {}, {});
    auto second = p.find(BARRACKS, Pos{1000, 1000}, {}, {{*first, BARRACKS}});
    check(first && second && *first != *second, "different");
}

void starport_keeps_addon_slot_free_050_r8() {
    Placer p(open_map(64, 64));
    auto t = p.find(STARPORT, Pos{1000, 1000}, {}, {});
    auto next = p.find(BARRACKS, Pos{1000, 1000}, {at_tile(STARPORT, *t)}, {});
    Tile a = addon_tile(*t);
    bool hits = next->x < a.x + 2 && next->x + 4 > a.x && next->y < a.y + 2 && next->y + 3 > a.y;
    check(!hits, "addon slot free");
}

void resource_pad_021_r8() {
    Placer p(open_map(64, 64));
    std::vector<UnitState> units = {at_tile(GEYSER, Tile{30, 30})};
    Tile site{30, 33};
    auto yes = [](Tile) { return true; };
    check(!p.first_fit(BUNKER, {site}, units, {}, RESOURCE_PAD, yes), "pad 3");
    check(p.first_fit(BUNKER, {site}, units, {}, 1, yes) == site, "pad 1");
    check(!p.first_fit(BUNKER, {Tile{30, 32}}, units, {}, 1, yes), "no gap");
}

void building_tile_inverts_center_021_r8() {
    check(building_tile(at_tile(BARRACKS, Tile{10, 20})) == Tile{10, 20}, "barracks");
    check(building_tile(at_tile(DEPOT, Tile{5, 7})) == Tile{5, 7}, "depot");
}

TpStats tp_stats_of(const Brain& b) { return *b.tp_stats(); }

using TR = std::vector<TpRule>;

std::vector<UnitState> tp_cc_only(uint32_t scvs) { return cc_only(scvs, 10); }

void rush_rules_022_r4() {
    TpParams p;
    std::vector<Pos> depots = {home()};
    std::vector<Tile> others = {THEIRS};
    std::set<std::pair<Tile, uint16_t>> none;
    auto at = [&](uint32_t n, std::vector<UnitState> u) { return tp_rules(p, tp_frame(n, std::move(u), 0, 0), 0, TpContext{depots, others, std::nullopt, none}); };
    Pos far = depot_center(Tile{60, 60});
    auto many = [&](uint16_t ty, uint32_t k) {
        std::vector<UnitState> v;
        for (uint32_t i = 0; i < k; ++i) v.push_back(enemy(30 + i, ty, P(far.x, far.y + 8 * i)));
        return v;
    };
    std::vector<UnitState> gates = {enemy(20, GATEWAY, far), owned(1, building(21, GATEWAY, P(far.x + 160, far.y)))};
    check(at(3839, gates) == TR{TpRule::Gates}, "gates 3839");
    check(at(3840, gates).empty(), "gates 3840");
    check(at(3000, {gates[0]}).empty(), "one gate");
    check(at(5039, many(ZEALOT, 2)) == TR{TpRule::Zealots}, "zealots");
    check(at(5040, many(ZEALOT, 2)).empty(), "zealots 5040");
    check(at(4000, many(ZEALOT, 1)).empty(), "one zealot");
    std::vector<UnitState> rax = {enemy(20, BARRACKS, far), owned(1, building(21, BARRACKS, P(far.x + 160, far.y)))};
    check(at(3839, rax) == TR{TpRule::Rax}, "rax");
    check(at(3840, rax).empty(), "rax 3840");
    check(at(3000, {rax[0]}).empty(), "one rax");
    check(at(5039, many(MARINE, 4)) == TR{TpRule::Marines}, "marines");
    check(at(5040, many(MARINE, 4)).empty(), "marines 5040");
    check(at(4000, many(MARINE, 3)).empty(), "3 marines");
    auto near = [&](UnitId id, uint16_t ty) { return enemy(id, ty, P(home().x + 19 * 32, home().y + id)); };
    check(at(9000, {near(9, ZEALOT), near(10, DRAGOON)}) == TR{TpRule::Army}, "army");
    check(at(9000, {near(9, MARINE), near(10, MARINE)}) == TR{TpRule::Army}, "army marines");
    check(at(9000, {near(9, ZEALOT)}).empty(), "army 1");
    check(at(9000, {near(9, ZEALOT), enemy(10, ZEALOT, P(home().x + 21 * 32, home().y))}).empty(), "army far");
    check(at(9000, {near(9, PROBE), near(10, SCV), near(11, ZEALOT), near(12, PYLON)}).empty(), "army workers");
    check(at(11520, {near(9, ZEALOT), near(10, ZEALOT)}).empty(), "after 8:00");
    Pos main = depot_center(THEIRS);
    auto scout_at = [&](uint16_t tiles) { return std::optional<Pos>(P(main.x - tiles * 32, main.y)); };
    auto proxy = [&](uint32_t n, uint16_t depot, std::optional<Pos> sc, const std::set<std::pair<Tile, uint16_t>>& seen) {
        return tp_rules(p, tp_frame(n, {enemy(40, depot, main)}, 0, 0), 0, TpContext{depots, others, sc, seen});
    };
    check(proxy(3600, NEXUS, scout_at(3), none) == TR{TpRule::ProxyGate}, "proxy gate 3600");
    check(proxy(5039, NEXUS, scout_at(3), none) == TR{TpRule::ProxyGate}, "proxy gate 5039");
    check(proxy(3599, NEXUS, scout_at(3), none).empty(), "before 2:30");
    check(proxy(5040, NEXUS, scout_at(3), none).empty(), "from 3:30");
    check(proxy(4000, NEXUS, scout_at(4), none).empty(), "scout 4 tiles away");
    check(proxy(4000, NEXUS, std::nullopt, none).empty(), "no scout");
    std::set<std::pair<Tile, uint16_t>> gate_seen = {{THEIRS, GATEWAY}};
    check(proxy(4000, NEXUS, scout_at(3), gate_seen).empty(), "a gateway seen there");
    check(proxy(3600, CC, scout_at(3), none) == TR{TpRule::ProxyRax}, "proxy rax");
    check(proxy(3599, CC, scout_at(3), none).empty(), "proxy rax 3599");
    check(proxy(5040, CC, scout_at(3), none).empty(), "proxy rax 5040");
    check(proxy(4000, CC, scout_at(4), none).empty(), "proxy rax scout 4");
    check(proxy(4000, CC, scout_at(3), {{THEIRS, BARRACKS}}).empty(), "rax seen");
    check(proxy(4000, CC, scout_at(3), gate_seen) == TR{TpRule::ProxyRax}, "a gateway is no barracks");
}

void proxy_rule_remembers_gateways_022_r4() {
    Pos main = depot_center(THEIRS);
    auto scout_units = [&](std::vector<UnitState> extra) {
        std::vector<UnitState> u = base(12);
        u.push_back(with_flags(flags::COMPLETED | flags::MOVING, unit(150, SCV, P(main.x - 64, main.y))));
        u.push_back(enemy(9, NEXUS, main));
        return plus(u, extra);
    };
    Brain b = tp_teacher();
    b.scout = 150;
    b.act(tp_frame(3000, scout_units({enemy(11, GATEWAY, P(main.x + 200, main.y + 100))}), 0, 24));
    b.act(tp_frame(3700, scout_units({}), 0, 24));
    check(!tp_stats_of(b).rule_frames.count(TpRule::ProxyGate), "gateway remembered");
    check(branch(b) == Branch::Macro, "macro");
    Brain c = tp_teacher();
    c.scout = 150;
    c.act(tp_frame(3700, scout_units({}), 0, 24));
    auto rf = tp_stats_of(c).rule_frames;
    check(rf.count(TpRule::ProxyGate) && rf[TpRule::ProxyGate] == 3700, "proxy gate frame");
    check(branch(c) == Branch::Defence && tp_stats_of(c).rush_rule == TpRule::ProxyGate, "defence");
}

void opening_022_r3() {
    check(builds(tp_teacher().act(dark(tp_frame(500, tp_cc_only(8), 200, 16))), DEPOT).empty(), "8 supply");
    check(builds(tp_teacher().act(dark(tp_frame(508, tp_cc_only(9), 200, 18))), DEPOT).size() == 1, "9 supply");
    std::vector<UnitState> u = tp_cc_only(10);
    u.push_back(unit(6, DEPOT, P(home().x, home().y - 160)));
    check(builds(tp_teacher().act(dark(tp_frame(1500, u, 200, 20))), BARRACKS).empty(), "10 supply");
    check(builds(tp_teacher().act(dark(tp_frame(1500, u, 200, 22))), BARRACKS).size() == 1, "11 supply");
    u.push_back(building(2, BARRACKS, P(home().x + 200, home().y + 160)));
    u.push_back(geyser());
    Act act = tp_teacher().act(dark(tp_frame(2000, u, 200, 22)));
    check(builds(act, REFINERY).empty(), "11 supply refinery " + debug_cmds(act.cmds));
    Brain b = tp_teacher();
    act = b.act(dark(tp_frame(2000, u, 200, 24)));
    check(builds(act, REFINERY) == std::vector<Tile>{building_tile(geyser())}, "12 supply refinery " + debug_cmds(act.cmds));
    check(tp_stats_of(b).refinery_frame == 2000u, "refinery frame");
    check(builds(act, DEPOT).empty(), "the second depot waits for 15");
    check(builds(tp_teacher().act(dark(tp_frame(2000, u, 200, 30))), DEPOT).size() == 1, "15 supply");

    std::vector<UnitState> w = base(14);
    w.push_back(unit(5, REFINERY, GEYSER_AT));
    check(builds(tp_teacher().act(with_gas(tp_frame(2400, w, 300, 30), 99)), FACTORY).empty(), "gas 99");
    Brain c = tp_teacher();
    act = c.act(with_gas(tp_frame(2400, w, 300, 30), 100));
    check(builds(act, FACTORY).size() == 1, "factory " + debug_cmds(act.cmds));
    check(tp_stats_of(c).factory_frame == 2400u, "factory frame");
    std::vector<UnitState> v = w;
    v.push_back(building(8, FACTORY, FACTORY_AT));
    act = tp_teacher().act(with_gas(tp_frame(3024, v, 100, 30), 100));
    for (const Command& x : act.cmds) check(x.kind != CmdKind::BuildAddon, "no addon on unfinished factory");
    v = w;
    v.push_back(factory());
    Brain d = tp_teacher();
    act = d.act(with_gas(tp_frame(3024, v, 100, 30), 100));
    check(has_cmd(act, Command::simple(CmdKind::BuildAddon, 8, MACHINE_SHOP)), "shop " + debug_cmds(act.cmds));
    check(tp_stats_of(d).shop_frame == 3024u, "shop frame");
    v = w;
    UnitState fa = factory();
    fa.has_addon = true;
    v.push_back(fa);
    v.push_back(building(9, MACHINE_SHOP, shop().pos));
    act = tp_teacher().act(with_gas(tp_frame(3504, v, 200, 30), 200));
    for (const Command& x : act.cmds) check(x.kind != CmdKind::Research, "no research on unfinished shop");
    v.back() = shop();
    Brain e = tp_teacher();
    act = e.act(with_gas(tp_frame(3504, v, 200, 30), 200));
    check(has_cmd(act, Command::simple(CmdKind::Research, 9, TECH_TANK_SIEGE)), "research " + debug_cmds(act.cmds));
    check(trains(act, SIEGE_TANK) == 0, "tanks after the research order");
    check(tp_stats_of(e).siege_frame == 3504u, "siege frame");
    act = tp_teacher().act(sieging(with_gas(tp_frame(3504, v, 200, 30), 200), false, true));
    for (const Command& x : act.cmds) check(x.kind != CmdKind::Research, "researching: no research");
    Brain g = tp_teacher();
    act = g.act(sieging(with_gas(tp_frame(3600, v, 300, 30), 200), false, true));
    check(has_cmd(act, Command::simple(CmdKind::Train, 8, SIEGE_TANK)), "tank " + debug_cmds(act.cmds));
    check(tp_stats_of(g).tank_frame == 3600u, "tank frame");

    check(trains(tp_teacher().act(tp_frame(2400, plus(base(14), marines_at(4, 100, 0, 4)), 1000, 36)), MARINE) == 0, "4 marines before factory");
    check(trains(tp_teacher().act(tp_frame(2400, plus(base(14), marines_at(3, 100, 0, 4)), 1000, 34)), MARINE) == 1, "3 marines");
    std::vector<UnitState> m = plus(base(14), marines_at(4, 100, 0, 4));
    m.push_back(factory());
    check(trains(tp_teacher().act(tp_frame(3000, m, 1000, 36)), MARINE) == 1, "factory: marines again");
}

void no_main_bunker_without_rush_evidence_022_r5() {
    Brain b = tp_teacher();
    size_t bunkers = 0;
    bool expanded = false;
    for (uint32_t n = 8; n <= 8640; n += 8) {
        uint32_t scvs = std::min<uint32_t>(4 + n / 300, 22);
        std::vector<UnitState> u = n < 1600 ? tp_cc_only(scvs) : base(scvs);
        if (n >= 2400) u.push_back(building(8, FACTORY, FACTORY_AT));
        if (n >= 7200)
            for (uint32_t i = 0; i < 3; ++i) u.push_back(unit(300 + i, SIEGE_TANK, P(home().x + 60, home().y + 100 + 8 * i)));
        if (n >= 2800 && n < 3100) {
            Pos m = depot_center(THEIRS);
            u.push_back(enemy(80, NEXUS, m));
            u.push_back(enemy(81, GATEWAY, P(m.x + 200, m.y + 100)));
            for (uint32_t i = 0; i < 8; ++i) u.push_back(enemy(82 + i, PROBE, P(m.x - 100, m.y + 8 * i)));
        }
        if (n >= 4000) u.push_back(enemy(95, PROBE, P(home().x + 64, home().y + 64)));
        Act act = b.act(with_gas(tp_frame(n, u, 600, static_cast<uint16_t>(2 * scvs)), n >= 1600 ? 150 : 0));
        bunkers += builds(act, BUNKER).size();
        expanded |= contains(builds(act, CC), NATURAL);
    }
    TpStats s = tp_stats_of(b);
    check(bunkers == 0 && branch(b) == Branch::Macro && !s.rush_frame, "no bunker");
    check(expanded && s.expand_frame && s.factory_frame && *s.factory_frame < *s.expand_frame, "expanded after factory");
}

void rush_switches_to_defence_022_r6() {
    struct C {
        Race race;
        uint16_t ty;
        uint32_t k;
        TpRule rule;
    };
    for (C c : {C{Race::Protoss, ZEALOT, 2, TpRule::Zealots}, C{Race::Terran, MARINE, 4, TpRule::Marines}}) {
        Brain b = tp_teacher_vs(c.race);
        std::vector<UnitState> u = base(12);
        for (uint32_t i = 0; i < c.k; ++i) u.push_back(enemy(90 + i, c.ty, depot_center(P(60, 60 + i))));
        Act act = b.act(tp_frame(3000, u, 250, 30));
        check(branch(b) == Branch::Defence, "defence");
        std::vector<Tile> bunker = builds(act, BUNKER);
        check(bunker.size() == 1, "bunker " + debug_cmds(act.cmds));
        Pos cc = bunker_center(bunker[0]);
        double d = std::sqrt(static_cast<double>(dist2(cc, home()))) / 32.0;
        check(d >= 5.0 && d <= 7.0 && static_cast<int64_t>(cc.y) - home().y > 0, "bunker distance");
        check(builds(act, BARRACKS).size() == 1, "the second barracks " + debug_cmds(act.cmds));
        TpStats s = tp_stats_of(b);
        check(s.rush_frame == 3000u && s.rush_rule == c.rule && s.defences == 1 && s.branch == Branch::Defence, "stats");
    }
}

std::vector<UnitState> tp_army(uint32_t marines, uint32_t tanks) {
    std::vector<UnitState> u = base(12);
    for (uint32_t i = 0; i < marines; ++i) u.push_back(unit(200 + i, MARINE, P(home().x + 100, home().y + 4 * i)));
    for (uint32_t i = 0; i < tanks; ++i) u.push_back(unit(300 + i, SIEGE_TANK, P(home().x + 60, home().y + 100 + 8 * i)));
    return u;
}

void defence_returns_to_macro_022_r6() {
    auto zealots = [](std::vector<UnitState> u) {
        u.push_back(enemy(90, ZEALOT, P(home().x + 9 * 32, home().y)));
        u.push_back(enemy(91, ZEALOT, P(home().x + 9 * 32, home().y + 20)));
        return u;
    };
    Brain b = tp_teacher();
    b.act(tp_frame(6000, zealots(tp_army(2, 0)), 0, 40));
    check(branch(b) == Branch::Defence, "army");
    b.act(tp_frame(6000 + 1439, tp_army(8, 2), 0, 40));
    check(branch(b) == Branch::Defence, "59.96 s");
    b.act(tp_frame(6000 + 1440, tp_army(7, 2), 0, 40));
    check(branch(b) == Branch::Defence, "7 marines");
    b.act(tp_frame(6000 + 1440, tp_army(8, 1), 0, 40));
    check(branch(b) == Branch::Defence, "1 tank");
    std::vector<UnitState> loaded = tp_army(8, 2);
    int k = 0;
    for (UnitState& u : loaded)
        if (u.unit_type == MARINE && k < 4) {
            u.loaded_in = 77;
            ++k;
        }
    b.act(tp_frame(6000 + 1440, loaded, 0, 40));
    check(branch(b) == Branch::Macro, "8 marines (4 loaded), 2 tanks, 60 s");
    check(tp_stats_of(b).macro_frame == 7440u, "macro frame");
    Brain c = tp_teacher();
    c.act(tp_frame(6000, zealots(tp_army(0, 3)), 0, 40));
    check(branch(c) == Branch::Defence, "3 tanks defence");
    c.act(tp_frame(6048, zealots(tp_army(0, 4)), 0, 40));
    check(branch(c) == Branch::Macro, "4 tanks");
    c.act(tp_frame(6096, zealots(tp_army(0, 4)), 0, 40));
    check(branch(c) == Branch::Macro && tp_stats_of(c).defences == 1, "R with 4 tanks keeps M");
}

std::vector<UnitState> tanks_at(uint32_t k) {
    std::vector<UnitState> v;
    for (uint32_t i = 0; i < k; ++i) v.push_back(unit(300 + i, SIEGE_TANK, P(home().x + 60, home().y + 100 + 8 * i)));
    return v;
}

void natural_expansion_022_r5() {
    auto with = [](std::vector<UnitState> extra) { return plus(base(16), extra); };
    auto fac_tanks = [](uint32_t k) { return plus({factory()}, tanks_at(k)); };
    check(builds(tp_teacher().act(tp_frame(3000, with(tanks_at(3)), 400, 40)), CC).empty(), "no factory");
    check(builds(tp_teacher().act(tp_frame(5000, with(fac_tanks(2)), 400, 40)), CC).empty(), "2 tanks");
    Brain b = tp_teacher();
    Act act = b.act(tp_frame(5000, with(fac_tanks(3)), 400, 40));
    check(builds(act, CC) == std::vector<Tile>{NATURAL}, "expand " + debug_cmds(act.cmds));
    check(tp_stats_of(b).expand_frame == 5000u, "expand frame");
    check(builds(tp_teacher().act(tp_frame(5000, with(fac_tanks(3)), 399, 40)), CC).empty(), "399 minerals");
    TpParams first;
    first.expand_tanks_p = 0;
    Kit k = Kit::terran_tp();
    k.tp = first;
    k.react = first.react_params();
    Brain d0(info(Race::Protoss), k, hints());
    check(builds(d0.act(tp_frame(3000, with({building(8, FACTORY, FACTORY_AT)}), 400, 40)), CC) == std::vector<Tile>{NATURAL}, "expand_tanks_p 0");
    check(trains(tp_teacher().act(tp_frame(5759, with(fac_tanks(3)), 399, 40)), SCV) == 1, "SCV before expand_by");
    check(trains(tp_teacher().act(tp_frame(5760, with(fac_tanks(3)), 399, 40)), SCV) == 0, "hold for CC");
    act = tp_teacher_vs(Race::Terran).act(tp_frame(5000, with(plus({factory()}, tanks_at(1))), 400, 40));
    check(builds(act, CC).empty(), "TvT 1 tank");
    act = tp_teacher_vs(Race::Terran).act(tp_frame(5000, with(plus({factory()}, tanks_at(2))), 400, 40));
    check(builds(act, CC) == std::vector<Tile>{NATURAL}, "TvT 2 tanks");
    Brain d = tp_teacher();
    std::vector<UnitState> u = with(tanks_at(2));
    u.push_back(enemy(90, ZEALOT, P(home().x + 9 * 32, home().y)));
    u.push_back(enemy(91, ZEALOT, P(home().x + 9 * 32, home().y + 20)));
    act = d.act(tp_frame(6000, u, 400, 40));
    check(branch(d) == Branch::Defence && builds(act, CC).empty(), "defence no CC");
    check(builds(d.act(tp_frame(7439, with(tanks_at(2)), 650, 40)), CC).empty(), "7439");
    check(builds(d.act(tp_frame(7440, with(tanks_at(2)), 650, 40)), CC) == std::vector<Tile>{NATURAL}, "7440");
    check(branch(d) == Branch::Defence, "no marines: still D");
}

void siege_rule_022_r7() {
    Pos tank_at = P(home().x + 15 * 32, home().y);
    auto at = [&](uint32_t n, UnitState tank, std::vector<UnitState> extra, bool researched) {
        Brain b = tp_teacher();
        std::vector<UnitState> u = base(12);
        u.push_back(tank);
        return b.act(sieging(tp_frame(n, plus(u, extra), 0, 40), researched, false));
    };
    auto siege = [](const Act& a) { return ordered(a, is_order(Ord::Siege)); };
    UnitState tank = unit(300, SIEGE_TANK, tank_at);
    check(siege(at(6000, tank, {enemy(90, ZEALOT, P(tank_at.x + 11 * 32, tank_at.y))}, true)) == std::set<UnitId>{300}, "siege at 11");
    check(siege(at(6000, tank, {enemy(90, ZEALOT, P(tank_at.x + 12 * 32, tank_at.y))}, true)).empty(), "12 tiles");
    check(siege(at(6000, tank, {enemy(90, PROBE, P(tank_at.x + 5 * 32, tank_at.y))}, true)).empty(), "a worker");
    check(siege(at(6000, tank, {enemy(90, ZEALOT, P(tank_at.x + 5 * 32, tank_at.y))}, false)).empty(), "not researched");
    UnitState sieged = unit(300, SIEGE_TANK_SIEGED, tank_at);
    auto run = [&](Brain& b, uint32_t n, std::vector<UnitState> extra) {
        std::vector<UnitState> u = base(12);
        u.push_back(sieged);
        return b.act(sieging(tp_frame(n, plus(u, extra), 0, 40), true, false));
    };
    auto unsiege = [](const Act& a) { return ordered(a, is_order(Ord::Unsiege)); };
    Brain b = tp_teacher();
    check(unsiege(run(b, 6000, {})).empty(), "6000");
    check(unsiege(run(b, 6239, {})).empty(), "6239");
    check(unsiege(run(b, 6240, {})) == std::set<UnitId>{300}, "6240");
    Brain c = tp_teacher();
    run(c, 6000, {});
    run(c, 6100, {enemy(90, ZEALOT, P(tank_at.x + 13 * 32, tank_at.y))});
    check(unsiege(run(c, 6240, {})).empty(), "quiet reset");
    check(unsiege(run(c, 6340, {})) == std::set<UnitId>{300}, "6340");
    Brain d = tp_teacher();
    std::vector<UnitState> plain = base(12);
    d.act(tp_frame(5000, plain, 0, 40));
    std::optional<Pos> spot = d.tp_tank_spot(refs(plain));
    check(spot.has_value(), "spot");
    std::vector<UnitState> u = base(12);
    u.push_back(unit(301, SIEGE_TANK_SIEGED, *spot));
    d.act(sieging(tp_frame(6000, u, 0, 40), true, false));
    check(unsiege(d.act(sieging(tp_frame(6480, u, 0, 40), true, false))).empty(), "at the spot: stays");
}

void tanks_wait_behind_the_bunker_022_r6() {
    Brain b = tp_teacher();
    std::vector<UnitState> u = base(12);
    Pos bunker = P(home().x + 5 * 32, home().y + 64);
    u.push_back(with_hp(350, unit(60, BUNKER, bunker)));
    u.push_back(unit(300, SIEGE_TANK, P(home().x - 6 * 32, home().y - 4 * 32)));
    u.push_back(enemy(90, ZEALOT, depot_center(Tile{60, 60})));
    u.push_back(enemy(91, ZEALOT, depot_center(Tile{60, 61})));
    Act act = b.act(tp_frame(3024, u, 0, 40));
    check(branch(b) == Branch::Defence, "defence");
    Pos spot = toward(bunker, home(), 3.0);
    check(has_cmd(act, Command::unit_cmd({300}, move_pos(spot))), "tank moves " + debug_cmds(act.cmds));
}

std::vector<UnitState> wave_army(uint32_t marines, uint32_t tanks) {
    std::vector<UnitState> u = base(20);
    for (uint32_t i = 0; i < marines; ++i) u.push_back(unit(200 + i, MARINE, P(home().x + 100 + 4 * (i % 8), home().y + 100 + 4 * (i / 8))));
    for (uint32_t i = 0; i < tanks; ++i) u.push_back(unit(300 + i, SIEGE_TANK, P(home().x + 80, home().y + 120 + 8 * i)));
    return u;
}

void wave_condition_022_r8() {
    auto attackers = [](uint32_t n, uint32_t marines, uint32_t tanks) {
        Brain b = tp_teacher();
        Act act = b.act(sieging(tp_frame(n, wave_army(marines, tanks), 0, 120), true, false));
        return std::pair<size_t, std::optional<uint32_t>>{ordered(act, [](const CmdOrder& o) { return o.k == Ord::Attack && !o.target.is_unit; }).size(),
                                                          tp_stats_of(b).wave_frame};
    };
    using R = std::pair<size_t, std::optional<uint32_t>>;
    check(attackers(9024, 32, 4) == R{36, 9024u}, "wave");
    check(attackers(9024, 31, 4) == R{0, std::nullopt}, "39 supply");
    check(attackers(9024, 34, 3) == R{0, std::nullopt}, "3 tanks");
    check(attackers(17280, 20, 0) == R{20, 17280u}, "late wave");
    check(attackers(17279, 20, 0) == R{0, std::nullopt}, "before 12:00");
    check(attackers(17280, 19, 0) == R{0, std::nullopt}, "19 supply");
    Brain b = tp_teacher();
    std::vector<UnitState> u = wave_army(32, 4);
    Pos target = depot_center(THEIRS);
    u.push_back(enemy(80, NEXUS, target));
    for (UnitState& x : u)
        if (x.id == 200) x.pos = P(home().x + 30 * 32, home().y + 30 * 32);
    Act act = b.act(sieging(tp_frame(9024, u, 0, 120), true, false));
    Pos goal = snap(target);
    Pos lead = P(home().x + 80, home().y + 120 + 12);
    Pos front = snap(toward(lead, goal, 6.0));
    check(ordered(act, eq_order(attack_pos(front))).count(200), "200 waits at the front " + debug_cmds(act.cmds));
    check(ordered(act, eq_order(attack_pos(goal))).count(300), "300 goes");
}

void hunting_squads_022_r8() {
    std::vector<UnitState> u = wave_army(32, 4);
    Brain b = tp_teacher();
    b.act(sieging(tp_frame(9024, u, 0, 120), true, false));
    Act act = b.act(sieging(dark(tp_frame(9072, u, 0, 120)), true, false));
    std::vector<Pos> cells = b.stale_cells();
    auto to = [&](UnitId id) -> std::optional<Pos> {
        for (const Command& c : act.cmds)
            if (c.kind == CmdKind::Unit && c.order.k == Ord::Attack && !c.order.target.is_unit && contains(c.units, id)) return c.order.target.pos;
        return std::nullopt;
    };
    check(cells.size() >= 3, "cells");
    check(to(300) == cells[0] && to(200) == cells[0] && to(212) == cells[1] && to(224) == cells[2], "squads " + debug_cmds(act.cmds));
}

void home_guard_owns_marines_during_an_attack_022_r8() {
    std::vector<UnitState> u = wave_army(32, 4);
    Pos zealot = P(home().x + 15 * 32, home().y);
    u.push_back(enemy(90, ZEALOT, zealot));
    Pos target = depot_center(THEIRS);
    u.push_back(enemy(80, NEXUS, target));
    Brain b = tp_teacher();
    Act act = b.act(sieging(tp_frame(9024, u, 0, 120), true, false));
    check(tp_stats_of(b).wave_frame == 9024u, "wave");
    std::map<UnitId, std::vector<CmdOrder>> orders;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Unit)
            for (UnitId id : c.units) orders[id].push_back(c.order);
    for (UnitId id = 200; id < 232; ++id)
        check(orders.count(id) && orders[id] == std::vector<CmdOrder>{attack_pos(snap(zealot))}, "marine " + std::to_string(id) + " " + debug_cmds(act.cmds));
    for (UnitId id = 300; id < 304; ++id) check(orders.count(id) && orders[id] == std::vector<CmdOrder>{attack_pos(snap(target))}, "tank " + std::to_string(id));
}

void defence_marines_hold_vs_protoss_022_r6() {
    auto run = [](Race race, uint16_t ty) {
        Brain b = tp_teacher_vs(race);
        b.scout_done = true;
        std::vector<UnitState> u = plus(base(12), marines_at(6, 100, 100, 4));
        u.push_back(enemy(90, ty, P(home().x + 8 * 32, home().y)));
        u.push_back(enemy(91, ty, P(home().x + 8 * 32, home().y + 20)));
        b.act(tp_frame(6000, u, 0, 40));
        return std::pair<Branch, bool>{branch(b), b.react_marines_attack()};
    };
    check(run(Race::Protoss, ZEALOT) == std::pair<Branch, bool>{Branch::Defence, false}, "PvT hold");
    check(run(Race::Terran, MARINE) == std::pair<Branch, bool>{Branch::Defence, true}, "TvT attack");
}

void damaged_bunker_gets_repairers_022_r6() {
    TpParams tp;
    tp.repairers = 5;
    Kit k = Kit::terran_tp();
    k.react = tp.react_params();
    k.tp = tp;
    Brain b(info(Race::Protoss), k, hints());
    b.scout_done = true;
    std::vector<UnitState> u = base(20);
    Pos bunker = P(home().x + 5 * 32, home().y + 64);
    u.push_back(with_hp(120, unit(60, BUNKER, bunker)));
    for (uint32_t i = 0; i < 5; ++i) u.push_back(enemy(90 + i, ZEALOT, P(bunker.x + 40, bunker.y + 10 * i)));
    Act act = b.act(tp_frame(7008, u, 100, 40));
    check(branch(b) == Branch::Defence, "defence");
    check(ordered(act, eq_order(CmdOrder::with_id(Ord::Repair, 60))).size() == 5, "5 repairers " + debug_cmds(act.cmds));
}

void scout_stays_in_the_enemy_main_022_r3() {
    Pos main = depot_center(THEIRS);
    auto units = [&](uint16_t hp) {
        std::vector<UnitState> u = base(12);
        u.push_back(with_flags(flags::COMPLETED | flags::MOVING, with_hp(hp, unit(150, SCV, P(main.x - 5 * 32, main.y)))));
        u.push_back(enemy(9, NEXUS, main));
        return u;
    };
    auto moves = [](const Act& a) {
        std::vector<Pos> out;
        for (const Command& c : a.cmds)
            if (c.kind == CmdKind::Unit && c.order.k == Ord::Move && !c.order.target.is_unit && c.units == std::vector<UnitId>{150}) out.push_back(c.order.target.pos);
        return out;
    };
    auto gathers = [](const Act& a) { return ordered(a, is_order(Ord::Gather)).count(150) > 0; };
    Brain b = tp_teacher();
    b.scout = 150;
    Act act = b.act(tp_frame(2400, units(60), 0, 30));
    std::vector<Pos> m = moves(act);
    check(m.size() == 1, "one move " + debug_cmds(act.cmds));
    double d = std::sqrt(static_cast<double>(dist2(m[0], main))) / 32.0;
    check(d >= 5.5 && d <= 6.5, "circling 6 tiles out");
    act = b.act(tp_frame(3600, units(60), 0, 30));
    check(moves(act) == std::vector<Pos>{main}, "from 2:30 at the nexus");
    act = b.act(tp_frame(3840, units(60), 0, 30));
    check(gathers(act) && b.scout_done, "2:40");
    Brain c = tp_teacher();
    c.scout = 150;
    c.act(tp_frame(2400, units(30), 0, 30));
    check(!c.scout_done, "30 HP is half");
    act = c.act(tp_frame(2448, units(29), 0, 30));
    check(gathers(act) && c.scout_done, "29 HP");
}

void shadow_fixups_022_r9() {
    auto rush = [](uint32_t n) {
        std::vector<UnitState> u = base(12);
        for (UnitState& x : u)
            if (x.unit_type == SCV) x.flags = flags::COMPLETED | flags::GATHERING;
        u.push_back(enemy(90, ZEALOT, depot_center(Tile{60, 60})));
        u.push_back(enemy(91, ZEALOT, depot_center(Tile{60, 61})));
        return tp_frame(n, u, 100, 30);
    };
    Brain b = tp_teacher();
    b.scout_done = true;
    check(builds(b.act(rush(3000)), BUNKER).size() == 1, "bunker 3000");
    check(builds(b.act(rush(3143)), BUNKER).empty(), "3143");
    check(builds(b.act(rush(3144)), BUNKER).size() == 1, "3144");

    std::vector<UnitState> u = base(14);
    UnitState fa = factory();
    fa.has_addon = true;
    fa.flags = flags::COMPLETED | flags::LIFTED;
    u.push_back(fa);
    u.push_back(shop());
    check(trains(tp_teacher().act(sieging(with_gas(tp_frame(4000, u, 500, 30), 300), true, false)), SIEGE_TANK) == 0, "lifted factory");

    std::vector<UnitState> w = base(14);
    w.push_back(unit(5, REFINERY, GEYSER_AT));
    Brain g = tp_teacher();
    g.scout_done = true;
    auto crew = [](const Act& a) { return ordered(a, eq_order(CmdOrder::with_id(Ord::Gather, 5))); };
    check(crew(g.act(tp_frame(3000, w, 0, 30))).empty(), "just complete");
    check(crew(g.act(tp_frame(3024, w, 0, 30))).empty(), "complete 24 frames");
    std::set<UnitId> first = crew(g.act(tp_frame(3072, w, 0, 30)));
    check(first.size() == 3, "three");
    check(crew(g.act(tp_frame(3080, w, 0, 30))).empty(), "not a window start");
    check(crew(g.act(tp_frame(3120, w, 0, 30))) == first, "not on gas: chosen again");
    for (UnitState& x : w)
        if (first.count(x.id)) x.order = ORDER_HARVEST_GAS;
    check(crew(g.act(tp_frame(3216, w, 0, 30))).empty(), "three on gas");
    check(g.tp_gas_crew().size() == 3, "crew 3");
    UnitId one = *first.begin();
    std::vector<UnitState> leaving = w;
    for (UnitState& x : leaving)
        if (x.id == one) x.order = 0;
    check(crew(g.act(tp_frame(3264, leaving, 0, 30))).empty(), "leaving the refinery");
    std::vector<UnitState> away;
    for (const UnitState& x : w)
        if (x.id != one) away.push_back(x);
    check(crew(g.act(tp_frame(3272, away, 0, 30))).empty(), "out of sight");
    check(g.tp_gas_crew().size() == 3, "crew still 3");
    for (UnitState& x : w)
        if (x.id == one) x.order = ORDER_MINING_MINERALS;
    std::set<UnitId> sent = crew(g.act(tp_frame(3312, w, 0, 30)));
    check(g.tp_gas_crew().size() == 3 && sent.size() == 1, "mining minerals: replaced");
}

void idle_scvs_from_the_observation_022_ac3() {
    auto gathers = [](const Act& a) { return ordered(a, is_order(Ord::Gather)); };
    Brain b = tp_teacher();
    b.scout_done = true;
    std::vector<UnitState> u = base(12);
    for (UnitState& x : u)
        if (x.unit_type == SCV) x.flags = flags::COMPLETED | flags::GATHERING;
    for (UnitState& x : u)
        if (x.id == 100) x.flags = flags::COMPLETED | flags::IDLE;
    check(!gathers(b.act(tp_frame(3000, u, 0, 40))).count(100), "just idle");
    check(!gathers(b.act(tp_frame(3008, u, 0, 40))).count(100), "idle 8");
    check(gathers(b.act(tp_frame(3016, u, 0, 40))).count(100), "idle 16 frames");
    GameInfo zi = info(Race::Zerg);
    Brain r(zi, Kit::for_build(Race::Terran, for_lobby(Build::TerranTp, zi)), hints());
    r.scout_done = true;
    check(gathers(r.act(tp_frame(3000, u, 0, 40))).count(100), "021-R8: at once");

    auto depot = [](const Brain& x) {
        std::vector<std::pair<UnitId, uint32_t>> out;
        for (const Pending& q : x.pending)
            if (q.ty == DEPOT) out.push_back({q.worker, q.issued});
        return out;
    };
    Brain d = tp_teacher();
    d.scout_done = true;
    std::vector<UnitState> v = base(12);
    for (UnitState& x : v)
        if (x.unit_type == SCV) x.flags = flags::COMPLETED | flags::GATHERING;
    RawFrame f = tp_frame(3000, v, 200, 40);
    f.self_state.supply_total = 40;
    d.act(f);
    auto first = depot(d);
    check(first.size() == 1, "a depot ordered");
    UnitId w = first[0].first;
    auto at = [&](uint32_t n, uint32_t fl) {
        std::vector<UnitState> vv = v;
        for (UnitState& x : vv)
            if (x.id == w) x.flags = fl;
        RawFrame ff = tp_frame(n, vv, 200, 40);
        ff.self_state.supply_total = 40;
        return ff;
    };
    d.act(at(3008, flags::COMPLETED | flags::IDLE));
    d.act(at(3016, flags::COMPLETED | flags::IDLE));
    check(depot(d) == first, "idle 8 frames: kept");
    Tile site{};
    for (const Pending& q : d.pending)
        if (q.ty == DEPOT) {
            site = q.tile;
            break;
        }
    d.act(at(3024, flags::COMPLETED | flags::IDLE));
    for (const auto& [_, issued] : depot(d)) check(issued == 3024, "idle 16 frames: ordered again");
    for (const Pending& q : d.pending)
        if (q.ty == DEPOT) check(q.tile != site, "new site");
    check(d.tp_failed_sites() == Reserved{{site, DEPOT}}, "failed site");
    Brain e = tp_teacher();
    e.scout_done = true;
    e.act(f);
    for (uint32_t n : {3008u, 3016u, 3024u, 3032u}) e.act(at(n, flags::COMPLETED | flags::MOVING));
    check(depot(e) == first, "walking: kept");
}

void scout_circle_waypoints_are_fixed_022_ac3() {
    Brain b = tp_teacher();
    Pos c = depot_center(THEIRS);
    auto around = [&](int dx, int dy) { return P(c.x + dx, c.y + dy); };
    Pos p = b.circle_point(c, around(-150, 10), 6);
    check(p == b.circle_point(c, around(-146, 14), 6), "2 frames later");
    check(p == around(0, -192), "west of the start: a quarter turn on is north");
    double d = std::sqrt(static_cast<double>(dist2(b.circle_point(c, around(100, 100), 6), c))) / 32.0;
    check(d >= 5.9 && d <= 6.1, "6 tiles");
}

void settled_scout_is_not_ordered_again_022_ac3() {
    Pos main = depot_center(THEIRS);
    auto units = [&](uint16_t dx) {
        std::vector<UnitState> u = base(12);
        u.push_back(unit(150, SCV, P(main.x - dx, main.y)));
        u.push_back(enemy(9, NEXUS, main));
        return u;
    };
    auto moves = [](const Act& a) { return ordered(a, is_order(Ord::Move)).count(150) > 0; };
    Brain b = tp_teacher();
    b.scout = 150;
    b.act(tp_frame(2400, units(5 * 32), 0, 30));
    check(!moves(b.act(tp_frame(3700, units(2 * 32), 0, 30))), "idle 2 tiles from the depot");
    Brain c = tp_teacher();
    c.scout = 150;
    c.act(tp_frame(2400, units(5 * 32), 0, 30));
    check(moves(c.act(tp_frame(3700, units(5 * 32), 0, 30))), "idle 5 tiles away");
}

void repairers_and_tank_moves_from_the_observation_022_ac3() {
    Brain b = tp_teacher();
    b.scout_done = true;
    Pos bunker = P(home().x + 5 * 32, home().y + 64);
    auto scene = [&](std::vector<UnitId> repairing) {
        std::vector<UnitState> u = base(20);
        for (UnitState& x : u)
            if (x.unit_type == SCV) x.flags = flags::COMPLETED | flags::GATHERING;
        u.push_back(with_hp(120, unit(60, BUNKER, bunker)));
        for (uint32_t i = 0; i < 5; ++i) u.push_back(enemy(90 + i, ZEALOT, P(bunker.x + 40, bunker.y + 10 * i)));
        for (UnitState& x : u)
            if (contains(repairing, x.id)) {
                x.order = ORDER_REPAIR;
                x.order_target = 60;
            }
        return u;
    };
    Act act = b.act(tp_frame(7008, scene({}), 100, 40));
    check(ordered(act, eq_order(CmdOrder::with_id(Ord::Repair, 60))).size() == 2, "two repairers " + debug_cmds(act.cmds));
    act = b.act(tp_frame(7056, scene({110, 111}), 100, 40));
    check(ordered(act, eq_order(CmdOrder::with_id(Ord::Repair, 60))) == std::set<UnitId>{110, 111}, "observed repairers " + debug_cmds(act.cmds));

    Brain t = tp_teacher();
    t.scout_done = true;
    Pos tank_at = P(home().x - 6 * 32, home().y - 4 * 32);
    auto tank = [&](uint16_t order, std::optional<Pos> to) {
        UnitState u = unit(300, SIEGE_TANK, tank_at);
        u.order = order;
        u.order_pos = to;
        return u;
    };
    t.act(tp_frame(6000, plus(base(12), {tank(0, std::nullopt)}), 0, 40));
    std::vector<UnitState> b12 = base(12);
    std::optional<Pos> spot = t.tp_tank_spot(refs(b12));
    check(spot.has_value(), "spot");
    auto moved = [&](const Act& a) { return ordered(a, eq_order(move_pos(*spot))).count(300) > 0; };
    check(moved(t.act(tp_frame(6048, plus(base(12), {tank(0, std::nullopt)}), 0, 40))), "a window start");
    check(!moved(t.act(tp_frame(6056, plus(base(12), {tank(6, spot)}), 0, 40))), "not a window start");
    check(moved(t.act(tp_frame(6096, plus(base(12), {tank(6, spot)}), 0, 40))), "next window, still away");
}

void lobby_race_picks_the_teacher_022_r2() {
    struct C {
        Race race;
        bool tp;
    };
    for (C c : {C{Race::Zerg, false}, C{Race::Terran, true}, C{Race::Protoss, true}, C{Race::Random, true}, C{Race::Unknown, true}}) {
        Brain b = for_game_hints(info(c.race), Build::TerranTp, hints());
        check(b.tp_stats().has_value() == c.tp && b.react_stats().has_value() == !c.tp, "teacher by lobby race");
    }
    check(for_lobby(Build::TerranTp, info(Race::Zerg)) == Build::TerranReact, "TvZ react");
    check(for_lobby(Build::TerranReact, info(Race::Protoss)) == Build::TerranReact, "react stays");
    Brain b = tp_teacher_vs(Race::Random);
    check(b.tp->matchup() == Matchup::Terran, "random: terran until seen");
    std::vector<UnitState> u = base(12);
    u.push_back(enemy(80, PROBE, depot_center(Tile{60, 60})));
    b.act(tp_frame(1000, u, 0, 24));
    check(b.tp->matchup() == Matchup::Protoss, "probe seen");
}

void build_id_022_r1() {
    Build t = Build::TerranTp;
    check(std::string(build_name(t)) == "terran_tp" && std::string(build_id_tag(t)) == "tp" && build_race(t) == Race::Terran && needs_map_hints(t), "names");
    Kit k = Kit::for_build(Race::Terran, t);
    check(k.tp.has_value() && k.react.has_value(), "tp kit");
    check(!Kit::for_build(Race::Zerg, t).tp, "zerg no tp");
    check(!Kit::terran_react().tp, "react no tp");
}

std::vector<std::vector<Command>> tp_scenes() {
    std::vector<std::vector<Command>> out;
    auto run = [&](Brain& b, const RawFrame& f) { out.push_back(b.act(f).cmds); };
    Brain b = tp_teacher();
    run(b, dark(tp_frame(1, tp_cc_only(4), 50, 8)));
    run(b, dark(tp_frame(508, tp_cc_only(9), 200, 18)));
    run(b, dark(tp_frame(516, tp_cc_only(9), 100, 18)));
    std::vector<UnitState> u = tp_cc_only(10);
    u.push_back(unit(6, DEPOT, P(home().x, home().y - 160)));
    Brain t1 = tp_teacher();
    run(t1, dark(tp_frame(1500, u, 200, 22)));
    u = tp_cc_only(12);
    u.push_back(unit(6, DEPOT, P(home().x, home().y - 160)));
    u.push_back(building(2, BARRACKS, P(home().x + 200, home().y + 160)));
    u.push_back(geyser());
    Brain t2 = tp_teacher();
    run(t2, dark(tp_frame(2000, u, 300, 24)));
    u = base(12);
    for (uint32_t i = 0; i < 2; ++i) u.push_back(enemy(90 + i, ZEALOT, depot_center(P(60, 60 + i))));
    Brain t3 = tp_teacher();
    run(t3, tp_frame(3000, u, 400, 30));
    u = base(14);
    u.push_back(unit(5, REFINERY, GEYSER_AT));
    Brain t4 = tp_teacher();
    run(t4, with_gas(tp_frame(2400, u, 300, 30), 100));
    u.push_back(factory());
    Brain t5 = tp_teacher();
    run(t5, with_gas(tp_frame(3024, u, 100, 30), 100));
    u.pop_back();
    UnitState fa = factory();
    fa.has_addon = true;
    u.push_back(fa);
    u.push_back(shop());
    Brain t6 = tp_teacher();
    run(t6, with_gas(tp_frame(3504, u, 200, 30), 200));
    Brain t7 = tp_teacher();
    run(t7, sieging(with_gas(tp_frame(3600, u, 300, 30), 200), false, true));
    Brain d = tp_teacher();
    Pos bunker = P(home().x + 5 * 32, home().y + 64);
    u = base(20);
    u.push_back(with_hp(300, unit(60, BUNKER, bunker)));
    for (uint32_t i = 0; i < 6; ++i) u.push_back(unit(200 + i, MARINE, P(home().x + 40, home().y + 100 + 8 * i)));
    u.push_back(unit(300, SIEGE_TANK, P(home().x + 2 * 32, home().y + 3 * 32)));
    u.push_back(enemy(90, ZEALOT, P(bunker.x, bunker.y + 64)));
    u.push_back(enemy(91, ZEALOT, P(bunker.x + 20, bunker.y + 64)));
    run(d, sieging(tp_frame(4032, u, 0, 60), true, false));
    Brain h = tp_teacher();
    u = base(12);
    u.push_back(with_hp(350, unit(60, BUNKER, bunker)));
    Pos spot = toward(bunker, home(), 2.0);
    for (uint32_t i = 0; i < 7; ++i) u.push_back(unit(200 + i, MARINE, P(spot.x, spot.y + i)));
    for (uint32_t i = 0; i < 4; ++i) u.push_back(enemy(90 + i, ZEALOT, P(home().x + 8 * 32, home().y - 3 * 32 + 20 * i)));
    int k = 0;
    for (UnitState& x : u)
        if (x.unit_type == MARINE && k < 4) {
            x.loaded_in = 60;
            ++k;
        }
    run(h, tp_frame(4032, u, 0, 60));
    Brain w = tp_teacher();
    u = wave_army(32, 3);
    u.push_back(unit(303, SIEGE_TANK_SIEGED, P(home().x + 80, home().y + 160)));
    run(w, sieging(tp_frame(9024, u, 0, 120), true, false));
    run(w, sieging(tp_frame(9264, u, 0, 120), true, false));
    return out;
}

void same_observations_same_commands_022_r1() { check(tp_scenes() == tp_scenes(), "same commands"); }

GameInfo small_info(Race race) {
    GameInfo g;
    g.map_w = 64;
    g.map_h = 64;
    g.players = {player(0, race, Tile{4, 4}, true, false), player(1, Race::Zerg, std::nullopt, false, true)};
    g.static_map = open_map(64, 64);
    g.static_map.walkable = BitGrid::filled(256, 256);
    g.static_map.start_locations = {Tile{4, 4}, Tile{56, 56}};
    return g;
}

UnitState su(UnitId id, uint16_t ty, Pos pos) {
    UnitState u = unit(id, ty, pos);
    u.hp = 0;
    return u;
}

RawFrame small_frame(std::vector<UnitState> units, int32_t minerals, bool creep_all) {
    RawFrame f;
    f.frame = 100;
    f.self_state.minerals = minerals;
    f.self_state.supply_used = 8;
    f.self_state.supply_total = 18;
    f.units = std::move(units);
    f.visibility = BitGrid::filled(64, 64);
    f.creep = creep_all ? BitGrid::filled(64, 64) : BitGrid::make(64, 64);
    return f;
}

Brain std_brain(Race race, Kit k) { return Brain(small_info(race), std::move(k), MapHints{}); }

void race_dispatch_and_worker_training_021_r1() {
    Brain z = for_game_hints(small_info(Race::Zerg), Build::Standard, MapHints{});
    Act act = z.act(small_frame({su(1, HATCHERY, Pos{200, 200}), su(2, LARVA, Pos{220, 220})}, 50, true));
    check(has_cmd(act, Command::simple(CmdKind::Train, 2, DRONE)), "drone " + debug_cmds(act.cmds));
    Brain p = for_game_hints(small_info(Race::Protoss), Build::Standard, MapHints{});
    act = p.act(small_frame({su(1, NEXUS, Pos{200, 200})}, 50, false));
    check(has_cmd(act, Command::simple(CmdKind::Train, 1, PROBE)), "probe " + debug_cmds(act.cmds));
}

void protoss_gateway_goes_inside_pylon_power_021_r1() {
    std::vector<UnitState> units = {su(1, NEXUS, Pos{400, 400}), su(2, PYLON, Pos{700, 400})};
    for (UnitId i = 10; i < 23; ++i) units.push_back(su(i, PROBE, Pos{420, 460}));
    Brain p = std_brain(Race::Protoss, Kit::protoss());
    Act act = p.act(small_frame(units, 400, false));
    std::optional<Tile> gw;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Build && c.type == GATEWAY) gw = c.tile;
    check(gw.has_value(), "gateway ordered");
    double cx = gw->x * 32.0 + 64.0 - 700.0, cy = gw->y * 32.0 + 48.0 - 400.0;
    check((cx / 224.0) * (cx / 224.0) + (cy / 128.0) * (cy / 128.0) <= 1.0, "inside pylon power");
}

void hunting_targets_stalest_cell_when_nothing_known_021_r1() {
    Brain b = std_brain(Race::Terran, Kit::terran());
    for (size_t i = 0; i < b.scouted.size(); ++i) b.scouted[i] = true;
    RawFrame f = small_frame({}, 0, false);
    f.visibility = BitGrid::make(64, 64);
    for (uint32_t& c : b.cell_seen) c = 100;
    b.cell_seen.back() = 0;
    auto t = b.attack_target(f, Pos{0, 0});
    check(t && t->x / 32 / CELL == 7 && t->y / 32 / CELL == 7, "stalest cell");
}

void scenario_needs_its_race_050_r8() {
    check(Kit::for_build(Race::Zerg, Build::ZergMuta).attacker == MUTALISK, "muta");
    check(Kit::for_build(Race::Terran, Build::TerranDrop).tactic == Tactic::Drop, "drop");
    Kit k = Kit::for_build(Race::Protoss, Build::ZergRush);
    check(k.race == Race::Protoss && k.army == ZEALOT && k.attacker == ZEALOT && k.tech.empty(), "rush as protoss");
    k = Kit::for_build(Race::Zerg, Build::Standard);
    check(k.first_wave == 12 && k.army_cap == USIZE_MAX && !k.special, "zerg standard");
}

void zerg_rush_pools_at_five_drones_050_r8() {
    std::vector<UnitState> units = {su(1, HATCHERY, Pos{400, 400})};
    for (UnitId i = 10; i < 15; ++i) units.push_back(su(i, DRONE, Pos{420, 460}));
    auto pool = [](const Act& a) {
        for (const Command& c : a.cmds)
            if (c.kind == CmdKind::Build && c.type == SPAWNING_POOL) return true;
        return false;
    };
    Brain rush = std_brain(Race::Zerg, Kit::zerg_rush());
    Act act = rush.act(small_frame(units, 200, true));
    check(pool(act), "rush pools " + debug_cmds(act.cmds));
    Brain st = std_brain(Race::Zerg, Kit::zerg());
    act = st.act(small_frame(units, 200, true));
    check(!pool(act), "standard waits " + debug_cmds(act.cmds));
}

void drop_builds_refinery_on_geyser_then_gas_crew_050_r8() {
    UnitState g = owned(11, su(5, GEYSER, Pos{560, 400}));
    std::vector<UnitState> units = {su(1, CC, Pos{400, 400}), su(2, BARRACKS, Pos{400, 560}), g};
    for (UnitId i = 10; i < 22; ++i) units.push_back(su(i, SCV, Pos{420, 460}));
    Brain b = std_brain(Race::Terran, Kit::terran_drop());
    Act act = b.act(small_frame(units, 100, false));
    std::optional<Tile> tile;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Build && c.type == REFINERY) tile = c.tile;
    check(tile == building_tile(g), "refinery on geyser " + debug_cmds(act.cmds));
    units[2] = su(5, REFINERY, Pos{560, 400});
    act = b.act(small_frame(units, 0, false));
    std::set<UnitId> gas;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Unit && c.order == CmdOrder::with_id(Ord::Gather, 5)) gas.insert(c.units[0]);
    check(gas == std::set<UnitId>{10, 11, 12}, "gas crew " + debug_cmds(act.cmds));
    act = b.act(small_frame(units, 0, false));
    size_t regather = 0;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Unit && c.order == CmdOrder::with_id(Ord::Gather, 5)) ++regather;
    check(regather == 3, "idle gas workers return to gas " + debug_cmds(act.cmds));
}

void muta_morphs_lair_then_spire_then_mutas_050_r8() {
    std::vector<UnitState> units = {su(1, HATCHERY, Pos{400, 400}), su(2, SPAWNING_POOL, Pos{300, 300}), su(3, EXTRACTOR, Pos{560, 400}),
                                    su(4, LARVA, Pos{420, 420})};
    for (UnitId i = 10; i < 26; ++i) units.push_back(su(i, DRONE, Pos{420, 460}));
    Brain b = std_brain(Race::Zerg, Kit::zerg_muta());
    RawFrame f = small_frame(units, 150, true);
    f.self_state.gas = 100;
    Act act = b.act(f);
    check(has_cmd(act, Command::simple(CmdKind::Morph, 1, LAIR)), "lair " + debug_cmds(act.cmds));
    check(trains(act, ZERGLING) + trains(act, DRONE) == 0, "no larva spend");
    units[0] = su(1, LAIR, Pos{400, 400});
    f = small_frame(units, 200, true);
    f.self_state.gas = 150;
    f.frame = 200;
    act = b.act(f);
    bool spire = false;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Build && c.type == SPIRE) spire = true;
    check(spire, "spire " + debug_cmds(act.cmds));
    units.push_back(su(6, SPIRE, Pos{300, 400}));
    Brain c = std_brain(Race::Zerg, Kit::zerg_muta());
    f = small_frame(units, 100, true);
    f.self_state.gas = 100;
    f.frame = 300;
    act = c.act(f);
    check(trains(act, MUTALISK) == 1, "muta " + debug_cmds(act.cmds));
    std::vector<UnitState> v = {su(1, LAIR, Pos{400, 400}), su(2, SPAWNING_POOL, Pos{300, 300}), su(4, LARVA, Pos{420, 420}), su(6, SPIRE, Pos{300, 400})};
    for (UnitId i = 10; i < 26; ++i) v.push_back(su(i, DRONE, Pos{420, 460}));
    v.push_back(owned(11, su(5, GEYSER, Pos{560, 400})));
    Brain d = std_brain(Race::Zerg, Kit::zerg_muta());
    f = small_frame(v, 150, true);
    f.self_state.gas = 100;
    act = d.act(f);
    bool extractor = false;
    for (const Command& x : act.cmds)
        if (x.kind == CmdKind::Build && x.type == EXTRACTOR) extractor = true;
    check(extractor, "extractor " + debug_cmds(act.cmds));
    check(trains(act, MUTALISK) == 1, "muta without extractor");
}

void dark_templar_before_zealots_050_r8() {
    std::vector<UnitState> units = {su(1, NEXUS, Pos{400, 400}),           su(2, PYLON, Pos{600, 400}),   su(3, GATEWAY, Pos{600, 500}),
                                    su(4, ASSIMILATOR, Pos{560, 300}),     su(5, CYBERNETICS_CORE, Pos{700, 300}), su(6, CITADEL, Pos{700, 500}),
                                    su(7, TEMPLAR_ARCHIVES, Pos{800, 400})};
    for (UnitId i = 10; i < 30; ++i) units.push_back(su(i, PROBE, Pos{420, 460}));
    Brain b = std_brain(Race::Protoss, Kit::protoss_dt());
    RawFrame f = small_frame(units, 300, false);
    f.self_state.gas = 100;
    Act act = b.act(f);
    check(trains(act, DARK_TEMPLAR) == 1 && trains(act, ZEALOT) == 0, "dt first " + debug_cmds(act.cmds));
    units[6].flags = flags::BEING_CONSTRUCTED;
    for (UnitId i = 40; i < 43; ++i) units.push_back(su(i, ZEALOT, Pos{500, 500}));
    f = small_frame(units, 300, false);
    f.self_state.gas = 100;
    act = b.act(f);
    check(trains(act, DARK_TEMPLAR) == 0 && trains(act, ZEALOT) == 0, "archives unfinished " + debug_cmds(act.cmds));
}

void drop_loads_marines_and_unloads_on_enemy_main_050_r8() {
    std::vector<UnitState> units = {su(1, CC, Pos{400, 400}), su(2, DROPSHIP, Pos{450, 450}), owned(1, su(99, CC, P(56 * 32 + 64, 56 * 32 + 48)))};
    for (UnitId i = 10; i < 20; ++i) units.push_back(su(i, MARINE, Pos{460, 460}));
    Brain b = std_brain(Race::Terran, Kit::terran_drop());
    Act act = b.act(small_frame(units, 0, false));
    std::optional<std::vector<UnitId>> squad;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Unit && c.order == CmdOrder::with_id(Ord::Load, 2)) {
            squad = c.units;
            break;
        }
    check(squad && squad->size() == DROP_SIZE, "squad " + debug_cmds(act.cmds));
    for (UnitState& u : units)
        if (contains(*squad, u.id)) u.loaded_in = 2;
    RawFrame f = small_frame(units, 0, false);
    f.frame = 116;
    act = b.act(f);
    check(has_cmd(act, Command::unit_cmd({2}, CmdOrder::at(Ord::UnloadAll, P(56 * 32 + 64, 56 * 32 + 48)))), "unload " + debug_cmds(act.cmds));
    for (UnitState& u : units) u.loaded_in.reset();
    f = small_frame(units, 0, false);
    f.frame = 200;
    act = b.act(f);
    check(has_cmd(act, Command::unit_cmd({2}, move_pos(Pos{400, 400}))), "ship home " + debug_cmds(act.cmds));
    RawFrame f2 = f;
    f2.frame = 260;
    act = b.act(f2);
    bool attack = false;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Unit && c.order.k == Ord::Attack && c.units.size() == DROP_SIZE) attack = true;
    check(attack, "squad attacks " + debug_cmds(act.cmds));
}

void guard_defends_base_but_standard_kit_has_none_050_r8() {
    std::vector<UnitState> units = {su(1, NEXUS, Pos{400, 400}), owned(1, su(99, ZERGLING, Pos{500, 500}))};
    for (UnitId i = 40; i < 43; ++i) units.push_back(su(i, ZEALOT, Pos{420, 420}));
    Brain dt = std_brain(Race::Protoss, Kit::protoss_dt());
    Act act = dt.act(small_frame(units, 0, false));
    check(has_cmd(act, Command::unit_cmd({40, 41, 42}, attack_pos(Pos{500, 500}))), "guard " + debug_cmds(act.cmds));
    Brain st = std_brain(Race::Protoss, Kit::protoss());
    act = st.act(small_frame(units, 0, false));
    for (const Command& c : act.cmds) check(!(c.kind == CmdKind::Unit && c.order.k == Ord::Attack), "standard: no guard");
}

void drop_adds_control_tower_before_dropships_050_r8() {
    std::vector<UnitState> units = {su(1, CC, Pos{400, 400}), su(2, BARRACKS, Pos{400, 560}), su(3, REFINERY, Pos{560, 400}), su(4, FACTORY, Pos{700, 560}),
                                    su(5, STARPORT, Pos{800, 400})};
    for (UnitId i = 10; i < 30; ++i) units.push_back(su(i, SCV, Pos{420, 460}));
    Brain b = std_brain(Race::Terran, Kit::terran_drop());
    RawFrame f = small_frame(units, 300, false);
    f.self_state.gas = 200;
    Act act = b.act(f);
    check(has_cmd(act, Command::simple(CmdKind::BuildAddon, 5, CONTROL_TOWER)), "tower " + debug_cmds(act.cmds));
    check(trains(act, DROPSHIP) == 0, "no dropship yet");
    units[4].has_addon = true;
    units.push_back(su(6, CONTROL_TOWER, Pos{800 + 64 + 32, 400 + 16}));
    Brain c = std_brain(Race::Terran, Kit::terran_drop());
    f = small_frame(units, 300, false);
    f.self_state.gas = 200;
    act = c.act(f);
    check(trains(act, DROPSHIP) == 1, "dropship " + debug_cmds(act.cmds));
}

void constructing_scv_is_not_picked_to_build_050_r8() {
    UnitState g = owned(11, su(5, GEYSER, Pos{560, 400}));
    UnitState busy = with_flags(flags::COMPLETED | flags::CONSTRUCTING, su(10, SCV, Pos{560, 420}));
    std::vector<UnitState> units = {su(1, CC, Pos{400, 400}), su(2, BARRACKS, Pos{400, 560}), g, busy};
    for (UnitId i = 11; i < 22; ++i) units.push_back(su(i, SCV, Pos{300, 300}));
    Brain b = std_brain(Race::Terran, Kit::terran_drop());
    Act act = b.act(small_frame(units, 100, false));
    std::optional<UnitId> builder;
    for (const Command& c : act.cmds)
        if (c.kind == CmdKind::Build && c.type == REFINERY) builder = c.unit;
    check(builder && *builder != 10, "not the constructing SCV " + debug_cmds(act.cmds));
}

void drop_scout_walks_to_unscouted_start_050_r8() {
    std::vector<UnitState> units = {su(1, CC, Pos{400, 400}), su(2, BARRACKS, Pos{400, 560})};
    for (UnitId i = 10; i < 20; ++i) units.push_back(su(i, SCV, Pos{420, 460}));
    Brain b = std_brain(Race::Terran, Kit::terran_drop());
    RawFrame f = small_frame(units, 0, false);
    f.visibility = BitGrid::make(64, 64);
    Act act = b.act(f);
    check(has_cmd(act, Command::unit_cmd({10}, move_pos(P(56 * 32 + 64, 56 * 32 + 48)))), "scout " + debug_cmds(act.cmds));
}

const Case kCases[] = {
    {"rush_rules_022_r4", rush_rules_022_r4},
    {"proxy_rule_remembers_gateways_022_r4", proxy_rule_remembers_gateways_022_r4},
    {"opening_022_r3", opening_022_r3},
    {"no_main_bunker_without_rush_evidence_022_r5", no_main_bunker_without_rush_evidence_022_r5},
    {"rush_switches_to_defence_022_r6", rush_switches_to_defence_022_r6},
    {"defence_returns_to_macro_022_r6", defence_returns_to_macro_022_r6},
    {"natural_expansion_022_r5", natural_expansion_022_r5},
    {"siege_rule_022_r7", siege_rule_022_r7},
    {"tanks_wait_behind_the_bunker_022_r6", tanks_wait_behind_the_bunker_022_r6},
    {"wave_condition_022_r8", wave_condition_022_r8},
    {"hunting_squads_022_r8", hunting_squads_022_r8},
    {"home_guard_owns_marines_during_an_attack_022_r8", home_guard_owns_marines_during_an_attack_022_r8},
    {"defence_marines_hold_vs_protoss_022_r6", defence_marines_hold_vs_protoss_022_r6},
    {"damaged_bunker_gets_repairers_022_r6", damaged_bunker_gets_repairers_022_r6},
    {"scout_stays_in_the_enemy_main_022_r3", scout_stays_in_the_enemy_main_022_r3},
    {"shadow_fixups_022_r9", shadow_fixups_022_r9},
    {"idle_scvs_from_the_observation_022_ac3", idle_scvs_from_the_observation_022_ac3},
    {"scout_circle_waypoints_are_fixed_022_ac3", scout_circle_waypoints_are_fixed_022_ac3},
    {"settled_scout_is_not_ordered_again_022_ac3", settled_scout_is_not_ordered_again_022_ac3},
    {"repairers_and_tank_moves_from_the_observation_022_ac3", repairers_and_tank_moves_from_the_observation_022_ac3},
    {"lobby_race_picks_the_teacher_022_r2", lobby_race_picks_the_teacher_022_r2},
    {"build_id_022_r1", build_id_022_r1},
    {"same_observations_same_commands_022_r1", same_observations_same_commands_022_r1},
    {"race_dispatch_and_worker_training_021_r1", race_dispatch_and_worker_training_021_r1},
    {"protoss_gateway_goes_inside_pylon_power_021_r1", protoss_gateway_goes_inside_pylon_power_021_r1},
    {"hunting_targets_stalest_cell_when_nothing_known_021_r1", hunting_targets_stalest_cell_when_nothing_known_021_r1},
    {"scenario_needs_its_race_050_r8", scenario_needs_its_race_050_r8},
    {"zerg_rush_pools_at_five_drones_050_r8", zerg_rush_pools_at_five_drones_050_r8},
    {"drop_builds_refinery_on_geyser_then_gas_crew_050_r8", drop_builds_refinery_on_geyser_then_gas_crew_050_r8},
    {"muta_morphs_lair_then_spire_then_mutas_050_r8", muta_morphs_lair_then_spire_then_mutas_050_r8},
    {"dark_templar_before_zealots_050_r8", dark_templar_before_zealots_050_r8},
    {"drop_loads_marines_and_unloads_on_enemy_main_050_r8", drop_loads_marines_and_unloads_on_enemy_main_050_r8},
    {"guard_defends_base_but_standard_kit_has_none_050_r8", guard_defends_base_but_standard_kit_has_none_050_r8},
    {"drop_adds_control_tower_before_dropships_050_r8", drop_adds_control_tower_before_dropships_050_r8},
    {"constructing_scv_is_not_picked_to_build_050_r8", constructing_scv_is_not_picked_to_build_050_r8},
    {"drop_scout_walks_to_unscouted_start_050_r8", drop_scout_walks_to_unscouted_start_050_r8},
    {"golden_frame_kit_021_ac4", golden_digest_021_ac4},
    {"rush_rules_021_r8", rush_rules_021_r8},
    {"one_base_rule_remembers_extractors_021_r8", one_base_rule_remembers_extractors_021_r8},
    {"defence_at_the_natural_and_record_021_r8", defence_at_the_natural_and_record_021_r8},
    {"defence_base_fallbacks_021_r8", defence_base_fallbacks_021_r8},
    {"branch_switches_021_r8", branch_switches_021_r8},
    {"bunker_site_skips_units_in_the_way_021_r8", bunker_site_skips_units_in_the_way_021_r8},
    {"macro_expands_to_the_natural_021_r8", macro_expands_to_the_natural_021_r8},
    {"natural_bunker_not_before_four_minutes_021_r8", natural_bunker_not_before_four_minutes_021_r8},
    {"defence_loads_four_and_holds_the_rest_021_r8", defence_loads_four_and_holds_the_rest_021_r8},
    {"defence_pulls_repairs_and_releases_scvs_021_r8", defence_pulls_repairs_and_releases_scvs_021_r8},
    {"bunker_order_expires_without_a_bunker_041_r22", bunker_order_expires_without_a_bunker_041_r22},
    {"lifted_buildings_train_nothing_041_r22", lifted_buildings_train_nothing_041_r22},
    {"scout_is_chosen_again_from_each_observation_041_r22", scout_is_chosen_again_from_each_observation_041_r22},
    {"pulled_scvs_are_chosen_again_from_each_observation_041_r22", pulled_scvs_are_chosen_again_from_each_observation_041_r22},
    {"main_bunker_faces_out_of_the_main_021_r8", main_bunker_faces_out_of_the_main_021_r8},
    {"main_bunker_site_is_kept_free_021_r8", main_bunker_site_is_kept_free_021_r8},
    {"fallback_bunker_site_stays_within_nine_tiles_021_r8", fallback_bunker_site_stays_within_nine_tiles_021_r8},
    {"no_bunker_before_four_minutes_without_rush_evidence_021_r8", no_bunker_before_four_minutes_without_rush_evidence_021_r8},
    {"opening_and_scout_021_r8", opening_and_scout_021_r8},
    {"same_observations_same_commands_021_r8", same_observations_same_commands_021_r8},
    {"main_bunker_site_on_the_ground_path_021_r8", main_bunker_site_on_the_ground_path_021_r8},
    {"defence_marines_attack_or_hold_021_r8", defence_marines_attack_or_hold_021_r8},
    {"macro_return_at_twelve_marines_021_r8", macro_return_at_twelve_marines_021_r8},
    {"construction_resumes_without_a_builder_021_r8", construction_resumes_without_a_builder_021_r8},
    {"builder_harassed_by_a_worker_021_r8", builder_harassed_by_a_worker_021_r8},
    {"build_id_021_r8", build_id_021_r8},
    {"placement_avoids_cc_and_minerals_021_r8", placement_avoids_cc_and_minerals_021_r8},
    {"reserved_footprints_are_respected_021_r8", reserved_footprints_are_respected_021_r8},
    {"starport_keeps_addon_slot_free_050_r8", starport_keeps_addon_slot_free_050_r8},
    {"resource_pad_021_r8", resource_pad_021_r8},
    {"building_tile_inverts_center_021_r8", building_tile_inverts_center_021_r8},
    {"geometry_and_keys_022_ac3", geometry_and_keys_022_ac3},
    {"octant_matches_atan2_at_boundaries_062_r7", octant_matches_atan2_at_boundaries_062_r7},
    {"cadences_on_game_clock_windows_022_ac3", cadences_on_game_clock_windows_022_ac3},
};

}

}

extern "C" {

UR_API uint32_t ur_t0_selftest_count(void) { return static_cast<uint32_t>(sizeof(ur::t0::kit::kCases) / sizeof(ur::t0::kit::kCases[0])); }

UR_API const char* ur_t0_selftest_name(uint32_t index) { return index < ur_t0_selftest_count() ? ur::t0::kit::kCases[index].name : nullptr; }

UR_API int32_t ur_t0_selftest_run(uint32_t index, char* msg, uint64_t cap) {
    if (index >= ur_t0_selftest_count()) return UR_T0_ERR_ARG;
    std::string err;
    try {
        ur::t0::kit::kCases[index].run();
        return 0;
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "unknown exception";
    }
    if (msg != nullptr && cap > 0) {
        size_t n = std::min<size_t>(err.size(), static_cast<size_t>(cap - 1));
        std::memcpy(msg, err.data(), n);
        msg[n] = 0;
    }
    return 1;
}

}
