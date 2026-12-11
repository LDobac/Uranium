#include "observe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace BWAPI;

namespace urb {

bool View::tile_visible(int x, int y) const {
    if (mode == VisionMode::PerPlayer) return vis->tile_visible(x, y, me);
    return Broodwar->isVisible(x, y);
}

bool View::tile_explored(int x, int y) const {
    if (mode == VisionMode::PerPlayer) return vis->tile_explored(x, y, me);
    return Broodwar->isExplored(x, y);
}

bool View::detected(Unit u) const {
    if (mode == VisionMode::PerPlayer) return vis->detected_by(u, me);
    return u->isDetected();
}

bool View::sees(Unit u) const {
    if (!u->exists() || !u->getPlayer()) return false;
    if (u->getPlayer() == me) return true;
    if (!u->isVisible(me)) return false;
    TilePosition tp = u->getTilePosition();
    bool any = false;
    for (int y = tp.y; y < tp.y + u->getType().tileHeight() && !any; ++y)
        for (int x = tp.x; x < tp.x + u->getType().tileWidth() && !any; ++x) any = tile_visible(x, y);
    if (!any) return false;
    if ((u->isCloaked() || u->isBurrowed()) && !detected(u)) return false;
    return true;
}

bool View::event_visible(uint8_t kind, Unit u) const {
    if (kind != UR_EV_DESTROY && kind != UR_EV_EVADE) return sees(u);
    return u->getPlayer() == me || u->isVisible(me);
}

int32_t View::id_or_none(Unit u) const { return u && observed.count(u) ? u->getReplayID() : UR_ID_NONE; }

void fill_score(Player p, UrPlayerScoreRec& s, std::vector<uint16_t>& killed, std::vector<uint16_t>& dead) {
    auto u = [](int v) { return (uint32_t)std::max(0, v); };
    s.unit_score = u(p->getUnitScore());
    s.kill_score = u(p->getKillScore());
    s.building_score = u(p->getBuildingScore());
    s.razing_score = u(p->getRazingScore());
    s.gathered_minerals = u(p->gatheredMinerals());
    s.gathered_gas = u(p->gatheredGas());
    s.spent_minerals = u(p->spentMinerals());
    s.spent_gas = u(p->spentGas());
    s.repaired_minerals = u(p->repairedMinerals());
    s.repaired_gas = u(p->repairedGas());
    killed.assign(UR_UNIT_TYPE_COUNT, 0);
    dead.assign(UR_UNIT_TYPE_COUNT, 0);
    for (int t = 0; t < UR_UNIT_TYPE_COUNT; ++t) {
        killed[t] = (uint16_t)std::min(65535, std::max(0, p->killedUnitCount(UnitType(t))));
        dead[t] = (uint16_t)std::min(65535, std::max(0, p->deadUnitCount(UnitType(t))));
    }
}

void fill_player_state(Player p, UrPlayerStateRec& s) {
    std::memset(&s, 0, sizeof s);
    s.minerals = p->minerals();
    s.gas = p->gas();
    s.supply_used = (uint16_t)p->supplyUsed(p->getRace());
    s.supply_total = (uint16_t)p->supplyTotal(p->getRace());
    for (int i = 0; i < 63; ++i) s.upgrades[i] = (uint8_t)p->getUpgradeLevel(UpgradeType(i));
    for (int i = 0; i < 47; ++i) {
        if (p->hasResearched(TechType(i))) s.tech |= 1ull << i;
        if (p->isResearching(TechType(i))) s.researching |= 1ull << i;
    }
    for (int i = 0; i < 63; ++i)
        if (p->isUpgrading(UpgradeType(i))) s.upgrading |= 1ull << i;
}

namespace {

uint32_t unit_flags(const View& v, Unit u) {
    uint32_t f = 0;
    auto set = [&](bool b, int bit) {
        if (b) f |= 1u << bit;
    };
    set(u->isCompleted(), 0);
    set(u->isConstructing(), 1);
    set(u->isSieged(), 2);
    set(u->isBurrowed(), 3);
    set(u->isCloaked(), 4);
    set(v.detected(u), 5);
    set(u->isLifted(), 6);
    set(u->isStimmed(), 7);
    set(u->isCarryingMinerals() || u->isCarryingGas(), 8);
    set(u->isLoaded(), 9);
    set(u->isIdle(), 10);
    set(u->isUnderAttack(), 11);
    set(u->isGatheringMinerals() || u->isGatheringGas(), 12);
    set(u->isTraining(), 13);
    set(u->isBeingConstructed(), 14);
    set(u->isMoving(), 15);
    set(u->isAttackFrame(), 16);
    set(u->isStartingAttack(), 17);
    set(u->isHallucination(), 18);
    return f;
}

int32_t build_unit_id(const View& v, Unit u) {
    if (!u->isBeingConstructed() || !u->getType().isBuilding()) return v.id_or_none(u->getBuildUnit());
    int32_t best = UR_ID_NONE;
    for (Unit s : v.observed) {
        if (s->getOrder() != Orders::ConstructingBuilding || s->getOrderTarget() != u) continue;
        int32_t id = s->getReplayID();
        if (best == UR_ID_NONE || id < best) best = id;
    }
    return best != UR_ID_NONE ? best : v.id_or_none(u->getBuildUnit());
}

bool valid_pos(Position p) { return p.isValid() && p != Positions::None && p != Positions::Unknown && p != Positions::Invalid; }

}

void fill_unit(const View& v, Unit u, UrUnitRec& o) {
    std::memset(&o, 0, sizeof o);
    o.id = (uint32_t)u->getReplayID();
    o.owner = (uint8_t)u->getPlayer()->getID();
    o.type = (uint16_t)u->getType().getID();
    Position p = u->getPosition();
    o.x = (uint16_t)std::max(0, p.x);
    o.y = (uint16_t)std::max(0, p.y);
    o.vx = (int16_t)std::lround(u->getVelocityX() * 256.0);
    o.vy = (int16_t)std::lround(u->getVelocityY() * 256.0);
    o.angle = (uint8_t)((int)std::lround(u->getAngle() * 256.0 / (2 * 3.14159265358979)) & 0xFF);
    o.hp = (uint16_t)std::max(0, u->getHitPoints());
    o.shield = (uint16_t)std::max(0, u->getShields());
    o.energy = (uint16_t)std::max(0, u->getEnergy());
    o.order = (uint16_t)u->getOrder().getID();
    o.order_target = v.id_or_none(u->getOrderTarget());
    Position op = u->getOrderTargetPosition();
    o.order_x = op.isValid() && op != Positions::None ? op.x : UR_ID_NONE;
    o.order_y = op.isValid() && op != Positions::None ? op.y : UR_ID_NONE;
    o.ground_cd = (uint8_t)std::min(255, u->getGroundWeaponCooldown());
    o.air_cd = (uint8_t)std::min(255, u->getAirWeaponCooldown());
    o.spell_cd = (uint8_t)std::min(255, u->getSpellCooldown());
    o.spider_mines = (uint8_t)u->getSpiderMineCount();
    o.flags = unit_flags(v, u);
    int i = 0;
    for (UnitType t : u->getTrainingQueue()) {
        if (i == 5) break;
        o.build_queue[i++] = (uint16_t)t.getID();
    }
    for (; i < 5; ++i) o.build_queue[i] = (uint16_t)UnitTypes::None.getID();
    o.remaining_train = (uint16_t)u->getRemainingTrainTime();
    o.remaining_build = (uint16_t)u->getRemainingBuildTime();
    o.remaining_research = (uint16_t)std::max(u->getRemainingResearchTime(), u->getRemainingUpgradeTime());
    o.resources = (uint16_t)std::max(0, u->getResources());
    o.loaded_in = v.id_or_none(u->getTransport());
    int t[8] = {u->getLockdownTimer(), u->getIrradiateTimer(), u->getDefenseMatrixTimer(), u->getStasisTimer(),
                u->getPlagueTimer(),   u->getEnsnareTimer(),   u->getMaelstromTimer(),     u->getStimTimer()};
    for (int k = 0; k < 8; ++k) o.timers[k] = (uint16_t)std::max(0, t[k]);
    o.blind = u->isBlind();
    o.parasite = u->isParasited();
    o.nuke_armed = u->hasNuke();
    o.has_addon = u->getAddon() != nullptr;
    o.kill_count = (uint16_t)std::min(65535, std::max(0, u->getKillCount()));
    o.build_type = (uint16_t)u->getBuildType().getID();
    o.secondary_order = (uint8_t)u->getSecondaryOrder().getID();
    o.order_timer = (uint8_t)std::min(255, std::max(0, u->getOrderTimer()));
    o.acid_spores = (uint8_t)std::min(255, std::max(0, u->getAcidSporeCount()));
    o.interceptors = (uint8_t)std::min(255, std::max(0, u->getInterceptorCount()));
    o.scarabs = (uint8_t)std::min(255, std::max(0, u->getScarabCount()));
    Position rp = u->getRallyPosition();
    bool rally = valid_pos(rp);
    o.rally_x = rally ? (uint16_t)rp.x : (uint16_t)UR_POS_NONE;
    o.rally_y = rally ? (uint16_t)rp.y : (uint16_t)UR_POS_NONE;
    o.target = v.id_or_none(u->getTarget());
    o.build_unit = build_unit_id(v, u);
    o.addon = v.id_or_none(u->getAddon());
    o.nydus_exit = v.id_or_none(u->getNydusExit());
    o.hatchery = v.id_or_none(u->getHatchery());
    o.power_up = v.id_or_none(u->getPowerUp());
    if (u->getPlayer() != v.me) {
        for (uint16_t& q : o.build_queue) q = (uint16_t)UnitTypes::None.getID();
        o.remaining_train = 0;
        o.remaining_build = 0;
        o.remaining_research = 0;
        o.build_type = (uint16_t)UnitTypes::None.getID();
        o.rally_x = (uint16_t)UR_POS_NONE;
        o.rally_y = (uint16_t)UR_POS_NONE;
        o.loaded_in = UR_ID_NONE;
        o.nuke_armed = 0;
        o.flags &= ~(UR_FLAG_HALLUCINATION | UR_FLAG_LOADED);
    }
}

void fill_grids(const View& v, std::vector<uint8_t>& visible, std::vector<uint8_t>& explored, std::vector<uint8_t>& creep) {
    int w = Broodwar->mapWidth(), h = Broodwar->mapHeight();
    size_t tiles = (size_t)w * h;
    visible.resize(tiles);
    explored.resize(tiles);
    creep.resize(tiles);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            size_t i = (size_t)y * w + x;
            visible[i] = v.tile_visible(x, y);
            explored[i] = v.tile_explored(x, y);
            creep[i] = visible[i] && Broodwar->hasCreep(x, y);
        }
}

void fill_effects(const View& v, std::vector<UrEffectRec>& out) {
    out.clear();
    for (Bullet b : Broodwar->getBullets()) {
        Position p = b->getPosition();
        TilePosition tp(p);
        if (!b->isVisible(v.me) || !tp.isValid() || !v.tile_visible(tp.x, tp.y)) continue;
        UrEffectRec e{};
        e.bullet_type = (uint16_t)b->getType().getID();
        e.x = (uint16_t)std::max(0, p.x);
        e.y = (uint16_t)std::max(0, p.y);
        e.remaining = b->getRemoveTimer();
        e.owner = b->getPlayer() ? b->getPlayer()->getID() : UR_ID_NONE;
        e.source = v.id_or_none(b->getSource());
        e.target = v.id_or_none(b->getTarget());
        Position t = b->getTargetPosition();
        bool tv = valid_pos(t);
        e.target_x = tv ? (uint16_t)t.x : (uint16_t)UR_POS_NONE;
        e.target_y = tv ? (uint16_t)t.y : (uint16_t)UR_POS_NONE;
        e.vx = (int16_t)std::max(-32768L, std::min(32767L, std::lround(b->getVelocityX() * 256.0)));
        e.vy = (int16_t)std::max(-32768L, std::min(32767L, std::lround(b->getVelocityY() * 256.0)));
        e.angle = (uint8_t)((int)std::lround(b->getAngle() * 256.0 / (2 * 3.14159265358979)) & 0xFF);
        out.push_back(e);
    }
    for (Position p : Broodwar->getNukeDots()) {
        TilePosition tp(p);
        if (!tp.isValid() || !v.tile_visible(tp.x, tp.y)) continue;
        UrEffectRec e{};
        e.bullet_type = 0xFFFF;
        e.x = (uint16_t)p.x;
        e.y = (uint16_t)p.y;
        e.remaining = UR_ID_NONE;
        e.owner = UR_ID_NONE;
        e.source = UR_ID_NONE;
        e.target = UR_ID_NONE;
        e.target_x = (uint16_t)UR_POS_NONE;
        e.target_y = (uint16_t)UR_POS_NONE;
        out.push_back(e);
    }
}

void fill_type_counts(Player p, std::vector<UrTypeCountRec>& completed, std::vector<UrTypeCountRec>& producing) {
    std::vector<uint16_t> c(UnitTypes::allUnitTypes().size() + 1, 0), q(c.size(), 0);
    for (Unit u : p->getUnits()) {
        int t = u->getType().getID();
        if (t < 0 || (size_t)t >= c.size()) continue;
        (u->isCompleted() ? c : q)[t]++;
        for (UnitType x : u->getTrainingQueue())
            if (x.getID() >= 0 && (size_t)x.getID() < q.size()) q[x.getID()]++;
    }
    completed.clear();
    producing.clear();
    for (size_t t = 0; t < c.size(); ++t) {
        if (c[t]) completed.push_back(UrTypeCountRec{(uint16_t)t, c[t]});
        if (q[t]) producing.push_back(UrTypeCountRec{(uint16_t)t, q[t]});
    }
}

StaticInfo static_info(Player me) {
    int w = Broodwar->mapWidth(), h = Broodwar->mapHeight();
    size_t tiles = (size_t)w * h;
    StaticInfo info;
    info.walkable.resize((size_t)w * 4 * h * 4);
    info.buildable.resize(tiles);
    info.ground_height.resize(tiles);
    for (int y = 0; y < h * 4; ++y)
        for (int x = 0; x < w * 4; ++x) info.walkable[(size_t)y * w * 4 + x] = Broodwar->isWalkable(x, y);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            info.buildable[(size_t)y * w + x] = Broodwar->isBuildable(x, y, false);
            info.ground_height[(size_t)y * w + x] = (uint8_t)Broodwar->getGroundHeight(x, y);
        }
    for (TilePosition t : Broodwar->getStartLocations()) {
        info.starts.push_back((uint16_t)t.x);
        info.starts.push_back((uint16_t)t.y);
    }
    for (Player p : Broodwar->getPlayers()) {
        if (p->isNeutral()) continue;
        UrPlayerRec o{};
        o.id = (uint8_t)p->getID();
        o.race = (uint8_t)p->getRace().getID();
        o.is_self = p == me;
        o.is_enemy = me->isEnemy(p);
        TilePosition s = p->getStartLocation();
        bool known = s.isValid() && s != TilePositions::None && s != TilePositions::Unknown;
        o.start_x = known ? s.x : UR_ID_NONE;
        o.start_y = known ? s.y : UR_ID_NONE;
        std::strncpy(o.name, p->getName().c_str(), sizeof o.name - 1);
        info.players.push_back(o);
    }
    info.map_name = Broodwar->mapName();
    info.map_path = Broodwar->mapPathName();
    info.width = (uint16_t)w;
    info.height = (uint16_t)h;
    info.self_id = (uint8_t)me->getID();
    return info;
}

}
