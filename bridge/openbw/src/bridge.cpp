#include <BWAPI.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ext0018.hpp"
#include "session.hpp"

using namespace BWAPI;

#define UR_NONE UR_ID_NONE

namespace {

int32_t uid(Unit u) { return u->getReplayID(); }
Player g_me = nullptr, g_enemy = nullptr;
urb::Vision0018 g_vis;

std::unordered_map<int32_t, Unit> g_units;
std::unordered_set<Unit> g_observed;

int32_t id_or_none(Unit u) { return u && g_observed.count(u) ? uid(u) : UR_NONE; }
Unit find_unit(int32_t id) {
  auto it = g_units.find(id);
  return it == g_units.end() ? nullptr : it->second;
}

std::unordered_map<int32_t, Unit> g_resources;
Unit find_target(int32_t id) {
  if (id == UR_NONE) return nullptr;
  if (Unit u = find_unit(id)) return u;
  auto it = g_resources.find(id);
  return it == g_resources.end() ? nullptr : it->second;
}
std::unordered_map<int32_t, Position> g_resource_pos;
bool is_map_resource(Unit u) {
  UnitType t = u->getType();
  return u->getPlayer() && u->getPlayer()->isNeutral() && (t.isMineralField() || t == UnitTypes::Resource_Vespene_Geyser);
}
struct Seen {
  Position pos;
  UnitType type;
};
std::unordered_map<int32_t, Seen> g_enemy_building_seen;
const Seen* ghost_of(int32_t id) {
  if (id == UR_NONE || find_unit(id)) return nullptr;
  auto it = g_enemy_building_seen.find(id);
  return it == g_enemy_building_seen.end() ? nullptr : &it->second;
}

UrEventRec ev(uint8_t kind, int32_t unit, int32_t x, int32_t y, uint16_t type = 0xFFFF, uint8_t command = 0) {
  return UrEventRec{kind, command, type, unit, x, y};
}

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
  for (int i = 0; i < 63 && i < 64; ++i)
    if (p->isUpgrading(UpgradeType(i))) s.upgrading |= 1ull << i;
}

uint32_t unit_flags(Unit u) {
  uint32_t f = 0;
  auto set = [&](bool b, int bit) { if (b) f |= 1u << bit; };
  set(u->isCompleted(), 0);
  set(u->isConstructing(), 1);
  set(u->isSieged(), 2);
  set(u->isBurrowed(), 3);
  set(u->isCloaked(), 4);
  set(u->isDetected(), 5);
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

void fill_unit(Unit u, UrUnitRec& o) {
  std::memset(&o, 0, sizeof o);
  o.id = (uint32_t)uid(u);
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
  o.order_target = id_or_none(u->getOrderTarget());
  Position op = u->getOrderTargetPosition();
  o.order_x = op.isValid() && op != Positions::None ? op.x : UR_NONE;
  o.order_y = op.isValid() && op != Positions::None ? op.y : UR_NONE;
  o.ground_cd = (uint8_t)std::min(255, u->getGroundWeaponCooldown());
  o.air_cd = (uint8_t)std::min(255, u->getAirWeaponCooldown());
  o.spell_cd = (uint8_t)std::min(255, u->getSpellCooldown());
  o.spider_mines = (uint8_t)u->getSpiderMineCount();
  o.flags = unit_flags(u);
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
  o.loaded_in = id_or_none(u->getTransport());
  int t[8] = {u->getLockdownTimer(), u->getIrradiateTimer(), u->getDefenseMatrixTimer(), u->getStasisTimer(),
              u->getPlagueTimer(), u->getEnsnareTimer(), u->getMaelstromTimer(), u->getStimTimer()};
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
  bool rally = rp.isValid() && rp != Positions::None && rp != Positions::Unknown && rp != Positions::Invalid;
  o.rally_x = rally ? (uint16_t)rp.x : (uint16_t)UR_POS_NONE;
  o.rally_y = rally ? (uint16_t)rp.y : (uint16_t)UR_POS_NONE;
  o.target = id_or_none(u->getTarget());
  o.build_unit = id_or_none(u->getBuildUnit());
  o.addon = id_or_none(u->getAddon());
  o.nydus_exit = id_or_none(u->getNydusExit());
  o.hatchery = id_or_none(u->getHatchery());
  o.power_up = id_or_none(u->getPowerUp());
  if (u->getPlayer() != g_me) {
    for (uint16_t& q : o.build_queue) q = (uint16_t)UnitTypes::None.getID();
    o.remaining_train = 0;
    o.remaining_build = 0;
    o.remaining_research = 0;
    o.build_type = (uint16_t)UnitTypes::None.getID();
    o.rally_x = (uint16_t)UR_POS_NONE;
    o.rally_y = (uint16_t)UR_POS_NONE;
    o.loaded_in = UR_NONE;
    o.nuke_armed = 0;
    o.flags &= ~(UR_FLAG_HALLUCINATION | UR_FLAG_LOADED);
  }
}

bool visible_to_self(Unit u) {
  Player self = g_me;
  if (!u->exists() || !u->getPlayer()) return false;
  if (u->getPlayer() == self) return true;
  if (!u->isVisible(self)) return false;
  TilePosition tp = u->getTilePosition();
  bool any = false;
  for (int y = tp.y; y < tp.y + u->getType().tileHeight() && !any; ++y)
    for (int x = tp.x; x < tp.x + u->getType().tileWidth() && !any; ++x) any = Broodwar->isVisible(x, y);
  if (!any) return false;
  if ((u->isCloaked() || u->isBurrowed()) && !u->isDetected()) return false;
  return true;
}

Position pos(const UrCmdRec& c) { return Position(c.x, c.y); }

UnitCommand unit_command(Unit u, const UrCmdRec& c, Unit t) {
  bool q = c.queued != 0;
  Position p = pos(c);
  switch (c.order) {
    case UR_ORD_MOVE: return t ? UnitCommand::follow(nullptr, t, q) : UnitCommand::move(nullptr, p, q);
    case UR_ORD_ATTACK:
      if (t) return UnitCommand::attack(nullptr, t, q);
      if (u && !u->canAttackMove() && u->canMove()) return UnitCommand::move(nullptr, p, q);
      return UnitCommand::attack(nullptr, p, q);
    case UR_ORD_PATROL: return UnitCommand::patrol(nullptr, p, q);
    case UR_ORD_HOLD: return UnitCommand::holdPosition(nullptr, q);
    case UR_ORD_STOP: return UnitCommand::stop(nullptr, q);
    case UR_ORD_RIGHT_CLICK:
      if (!t) return UnitCommand::rightClick(nullptr, p, q);
      if (u && t->getPlayer() && g_me->isEnemy(t->getPlayer()) && !u->canAttackUnit(t)) {
        if (u->getType() == UnitTypes::Terran_Medic && u->canAttackMove()) return UnitCommand::attack(nullptr, t->getPosition(), q);
        if (u->canFollow(t)) return UnitCommand::follow(nullptr, t, q);
      }
      return UnitCommand::rightClick(nullptr, t, q);
    case UR_ORD_SIEGE: return UnitCommand::siege(nullptr);
    case UR_ORD_UNSIEGE: return UnitCommand::unsiege(nullptr);
    case UR_ORD_CLOAK: return UnitCommand::cloak(nullptr);
    case UR_ORD_DECLOAK: return UnitCommand::decloak(nullptr);
    case UR_ORD_BURROW: return UnitCommand::burrow(nullptr);
    case UR_ORD_UNBURROW: return UnitCommand::unburrow(nullptr);
    case UR_ORD_LIFT: return UnitCommand::lift(nullptr);
    case UR_ORD_LAND: return UnitCommand::land(nullptr, TilePosition(c.x, c.y));
    case UR_ORD_LOAD: return UnitCommand::load(nullptr, t, q);
    case UR_ORD_UNLOAD_ALL: return c.x == UR_NONE ? UnitCommand::unloadAll(nullptr, q) : UnitCommand::unloadAll(nullptr, p, q);
    case UR_ORD_REPAIR: return UnitCommand::repair(nullptr, t, q);
    case UR_ORD_GATHER: return UnitCommand::gather(nullptr, t, q);
    case UR_ORD_RETURN_CARGO: return UnitCommand::returnCargo(nullptr, q);
    case UR_ORD_USE_TECH:
      if (t) return UnitCommand::useTech(nullptr, TechType(c.type), t);
      if (c.x != UR_NONE) return UnitCommand::useTech(nullptr, TechType(c.type), p);
      return UnitCommand::useTech(nullptr, TechType(c.type));
    case UR_ORD_UNLOAD: return UnitCommand::unload(nullptr, t);
  }
  return UnitCommand();
}

bool needs_unit(uint8_t o) { return o == UR_ORD_LOAD || o == UR_ORD_REPAIR || o == UR_ORD_GATHER || o == UR_ORD_UNLOAD; }
bool needs_unit_or_pos(uint8_t o) { return o == UR_ORD_MOVE || o == UR_ORD_ATTACK || o == UR_ORD_RIGHT_CLICK; }
bool needs_pos(uint8_t o) { return o == UR_ORD_PATROL || o == UR_ORD_LAND; }

bool exec_units(const UrCmdRec& c_in, const int32_t* pool, int32_t index, std::vector<UrEventRec>& rejected) {
  UrCmdRec c = c_in;
  bool ghost = false;
  UnitCommand ghost_cmd;
  if (const Seen* s = ghost_of(c.target_unit)) {
    ghost = c.order == UR_ORD_ATTACK || c.order == UR_ORD_RIGHT_CLICK;
    if (!ghost && c.order != UR_ORD_MOVE) return Broodwar->setLastError(Errors::Unit_Does_Not_Exist);
    c.target_unit = UR_NONE;
    c.x = s->pos.x;
    c.y = s->pos.y;
    ghost_cmd = UnitCommand(nullptr, c.order == UR_ORD_ATTACK ? UnitCommandTypes::Attack_Unit : UnitCommandTypes::Right_Click_Unit,
                            nullptr, c.x, c.y, (s->type.getID() << 1) | (c.queued ? 1 : 0));
  }
  Unit t = find_target(c.target_unit);
  auto gone = g_resource_pos.find(c.target_unit);
  if (c.target_unit != UR_NONE && !t && gone != g_resource_pos.end() &&
      (c.order == UR_ORD_MOVE || c.order == UR_ORD_RIGHT_CLICK || c.order == UR_ORD_GATHER)) {
    c.order = UR_ORD_MOVE;
    c.target_unit = UR_NONE;
    c.x = gone->second.x;
    c.y = gone->second.y;
  }
  if ((c.target_unit != UR_NONE || needs_unit(c.order)) && !t) return Broodwar->setLastError(Errors::Unit_Does_Not_Exist);
  if ((needs_unit_or_pos(c.order) && !t && c.x == UR_NONE) || (needs_pos(c.order) && c.x == UR_NONE))
    return Broodwar->setLastError(Errors::Invalid_Parameter);
  std::vector<std::pair<UnitCommand, Unitset>> groups;
  Error first = Errors::None;
  bool accepted = false;
  auto reject = [&](int32_t id, Unit u, const UnitCommand& cmd, Error e) {
    if (first == Errors::None) first = e;
    rejected.push_back(ev(UR_EV_UNIT_REJECTED, id, index, e.getID(), u ? (uint16_t)u->getType().getID() : 0xFFFF, (uint8_t)cmd.type.getID()));
  };
  for (uint32_t i = 0; i < c.n_units; ++i) {
    int32_t id = pool[c.units_offset + i];
    Unit u = find_unit(id);
    if (!u) {
      reject(id, nullptr, ghost ? ghost_cmd : unit_command(nullptr, c, t), Errors::Unit_Does_Not_Exist);
      continue;
    }
    UnitCommand cmd = ghost ? ghost_cmd : unit_command(u, c, t);
    if (u->canIssueCommandGrouped(cmd)) {
      auto g = std::find_if(groups.begin(), groups.end(), [&](const std::pair<UnitCommand, Unitset>& x) { return x.first == cmd; });
      if (g == groups.end()) {
        groups.emplace_back(cmd, Unitset());
        g = groups.end() - 1;
      }
      g->second.insert(u);
      accepted = true;
      continue;
    }
    cmd.unit = u;
    if (u->issueCommand(cmd)) accepted = true;
    else reject(id, u, cmd, Broodwar->getLastError());
  }
  for (auto& g : groups) {
    g.first.unit = *g.second.begin();
    Broodwar->issueCommand(g.second, g.first);
  }
  return Broodwar->setLastError(accepted ? Errors::None : first == Errors::None ? Errors::Unit_Does_Not_Exist : first);
}

bool exec(const UrCmdRec& c, const int32_t* pool, int32_t index, std::vector<UrEventRec>& rejected) {
  if (c.kind == UR_CMD_UNIT) return exec_units(c, pool, index, rejected);
  Unit u = find_unit(c.unit);
  if (!u) return Broodwar->setLastError(Errors::Unit_Does_Not_Exist);
  switch (c.kind) {
    case UR_CMD_BUILD: return u->build(UnitType(c.type), TilePosition(c.x, c.y));
    case UR_CMD_BUILD_ADDON: return u->buildAddon(UnitType(c.type));
    case UR_CMD_TRAIN: return u->train(UnitType(c.type));
    case UR_CMD_MORPH: return u->morph(UnitType(c.type));
    case UR_CMD_RESEARCH: return u->research(TechType(c.type));
    case UR_CMD_UPGRADE: return u->upgrade(UpgradeType(c.type));
    case UR_CMD_SET_RALLY: {
      if (const Seen* s = ghost_of(c.target_unit)) return u->setRallyPoint(s->pos);
      Unit t = find_target(c.target_unit);
      auto gone = g_resource_pos.find(c.target_unit);
      if (c.target_unit != UR_NONE && !t && gone != g_resource_pos.end()) return u->setRallyPoint(gone->second);
      if (c.target_unit != UR_NONE && !t) return Broodwar->setLastError(Errors::Unit_Does_Not_Exist);
      if (!t && c.x == UR_NONE) return Broodwar->setLastError(Errors::Invalid_Parameter);
      return t ? u->setRallyPoint(t) : u->setRallyPoint(pos(c));
    }
    case UR_CMD_CANCEL:
      switch (c.cancel_kind) {
        case UR_CANCEL_CONSTRUCTION: return u->cancelConstruction();
        case UR_CANCEL_TRAIN: return u->cancelTrain();
        case UR_CANCEL_RESEARCH: return u->cancelResearch();
        case UR_CANCEL_UPGRADE: return u->cancelUpgrade();
        case UR_CANCEL_ADDON: return u->cancelAddon();
        case UR_CANCEL_MORPH: return u->cancelMorph();
      }
  }
  return false;
}

class UraniumModule : public AIModule {
 public:
  void onStart() override {
    g_units.clear();
    g_observed.clear();
    g_resources.clear();
    g_resource_pos.clear();
    g_enemy_building_seen.clear();
    privileged_ = urb::env("URANIUM_PRIVILEGED") == "1";
    g_vis = urb::resolve_vision_0018();
    check_0018_ = urb::env("URANIUM_BRIDGE_CHECK_0018") == "1";
    if (check_0018_ && !g_vis.ok()) urb::log("0018 check: BWAPI without patch 0018");
    if (Broodwar->isReplay()) {
      urb::log("011-R10: replay build mode runs in the replay build tool (048), not in the game session");
      fail_ = true;
      return;
    }
    g_me = Broodwar->self();
    g_enemy = Broodwar->enemy();
    Broodwar->enableFlag(Flag::CompleteMapInformation);
    Broodwar->setLocalSpeed(0);
    Broodwar->setFrameSkip(0);
    max_frames_ = (uint32_t)urb::env_u64("URANIUM_MAX_FRAMES", 86400);

    int w = Broodwar->mapWidth(), h = Broodwar->mapHeight();
    tiles_ = (size_t)w * h;
    urb::StaticInfo info;
    info.walkable.resize((size_t)w * 4 * h * 4);
    info.buildable.resize(tiles_);
    info.ground_height.resize(tiles_);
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
      o.is_self = p == g_me;
      o.is_enemy = g_me->isEnemy(p);
      TilePosition s = p->getStartLocation();
      bool known = s.isValid() && s != TilePositions::None && s != TilePositions::Unknown;
      o.start_x = known ? s.x : UR_NONE;
      o.start_y = known ? s.y : UR_NONE;
      std::strncpy(o.name, p->getName().c_str(), sizeof o.name - 1);
      info.players.push_back(o);
    }
    info.map_name = Broodwar->mapName();
    info.map_path = Broodwar->mapPathName();
    info.width = (uint16_t)w;
    info.height = (uint16_t)h;
    info.self_id = (uint8_t)g_me->getID();
    if (!session_.start(info)) fail_ = true;
  }

  void onFrame() override {
    if (fail_ || done_) {
      if (!left_) { Broodwar->leaveGame(); left_ = true; }
      return;
    }
    int frame = Broodwar->getFrameCount();
    if ((uint32_t)frame >= max_frames_) {
      time_limit_ = true;
      done_ = true;
      Broodwar->leaveGame();
      left_ = true;
      return;
    }
    if (surrender_at_ >= 0) {
      if (frame >= surrender_at_) {
        self_left_ = true;
        done_ = true;
        Broodwar->leaveGame();
        left_ = true;
      }
      return;
    }
    if (g_enemy) {
      enemy_buildings_.clear();
      for (Unit u : g_enemy->getUnits())
        if (u->getType().isBuilding()) enemy_buildings_.push_back(u);
    }
    if ((uint32_t)frame < session_.next_frame()) return;
    step(frame);
  }

  void onPlayerLeft(Player p) override {
    if (p != g_enemy) return;
    for (Unit u : enemy_buildings_)
      if (u->exists()) { enemy_left_ = true; break; }
  }

  void onEnd(bool isWinner) override {
    if (Broodwar->isReplay()) return;
    int32_t winner = UR_NONE;
    uint8_t reason = UR_END_ELIMINATION;
    if (enemy_left_) reason = UR_END_SURRENDER;
    if (time_limit_) reason = UR_END_TIME_LIMIT_DRAW;
    else if (isWinner) winner = g_me->getID();
    else if (g_enemy && !g_enemy->isDefeated()) winner = g_enemy->getID();
    if (self_left_) {
      reason = UR_END_SURRENDER;
      winner = g_enemy ? g_enemy->getID() : UR_NONE;
    }
    int frame = Broodwar->getFrameCount();
    if (check_0018_)
      urb::log("0018 check: units " + std::to_string(chk_units_) + " mismatch " + std::to_string(chk_unit_bad_) + ", tiles " +
               std::to_string(chk_tiles_) + " mismatch " + std::to_string(chk_tile_bad_));
    if (fail_) {
      session_.end(winner, reason, (uint32_t)frame, nullptr);
      return;
    }
    observe(frame);
    session_.end(winner, reason, (uint32_t)frame, &obs_);
    obs_.events.clear();
  }

  void onUnitCreate(Unit u) override { event(UR_EV_CREATE, u); }
  void onUnitDestroy(Unit u) override { event(UR_EV_DESTROY, u); }
  void onUnitMorph(Unit u) override { event(UR_EV_MORPH, u); }
  void onUnitDiscover(Unit u) override { event(UR_EV_DISCOVER, u); }
  void onUnitEvade(Unit u) override { event(UR_EV_EVADE, u); }
  void onNukeDetect(Position p) override {
    if (p == Positions::Unknown) return;
    obs_.events.push_back(ev(UR_EV_NUKE, UR_NONE, p.x, p.y));
  }

 private:
  void event(uint8_t kind, Unit u) {
    if (kind != UR_EV_DESTROY && kind != UR_EV_EVADE && !visible_to_self(u)) return;
    if ((kind == UR_EV_DESTROY || kind == UR_EV_EVADE) && u->getPlayer() != g_me && !u->isVisible(g_me)) return;
    obs_.events.push_back(ev(kind, uid(u), UR_NONE, UR_NONE));
  }

  void observe(int frame) {
    obs_.units.clear();
    g_units.clear();
    g_observed.clear();
    g_resources.clear();
    for (Unit u : Broodwar->getAllUnits()) {
      if (u->exists() && is_map_resource(u)) {
        g_resources[uid(u)] = u;
        g_resource_pos[uid(u)] = u->getPosition();
      }
      if (!visible_to_self(u)) continue;
      g_units[uid(u)] = u;
      g_observed.insert(u);
      if (g_me->isEnemy(u->getPlayer()) && u->getType().isBuilding()) g_enemy_building_seen[uid(u)] = Seen{u->getPosition(), u->getType()};
      else g_enemy_building_seen.erase(uid(u));
    }
    for (Unit u : Broodwar->getAllUnits()) {
      if (!g_observed.count(u)) continue;
      obs_.units.emplace_back();
      fill_unit(u, obs_.units.back());
    }
    int w = Broodwar->mapWidth(), h = Broodwar->mapHeight();
    obs_.visible.resize(tiles_);
    obs_.explored.resize(tiles_);
    obs_.creep.resize(tiles_);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        size_t i = (size_t)y * w + x;
        obs_.visible[i] = Broodwar->isVisible(x, y);
        obs_.explored[i] = Broodwar->isExplored(x, y);
        obs_.creep[i] = obs_.visible[i] && Broodwar->hasCreep(x, y);
      }
    obs_.effects.clear();
    for (Bullet b : Broodwar->getBullets()) {
      Position p = b->getPosition();
      if (!b->isVisible(g_me) || !Broodwar->isVisible(TilePosition(p))) continue;
      UrEffectRec e{};
      e.bullet_type = (uint16_t)b->getType().getID();
      e.x = (uint16_t)std::max(0, p.x);
      e.y = (uint16_t)std::max(0, p.y);
      e.remaining = b->getRemoveTimer();
      e.owner = b->getPlayer() ? b->getPlayer()->getID() : UR_NONE;
      e.source = id_or_none(b->getSource());
      e.target = id_or_none(b->getTarget());
      Position tp = b->getTargetPosition();
      bool tv = tp.isValid() && tp != Positions::None && tp != Positions::Unknown && tp != Positions::Invalid;
      e.target_x = tv ? (uint16_t)tp.x : (uint16_t)UR_POS_NONE;
      e.target_y = tv ? (uint16_t)tp.y : (uint16_t)UR_POS_NONE;
      e.vx = (int16_t)std::max(-32768L, std::min(32767L, std::lround(b->getVelocityX() * 256.0)));
      e.vy = (int16_t)std::max(-32768L, std::min(32767L, std::lround(b->getVelocityY() * 256.0)));
      e.angle = (uint8_t)((int)std::lround(b->getAngle() * 256.0 / (2 * 3.14159265358979)) & 0xFF);
      obs_.effects.push_back(e);
    }
    for (Position p : Broodwar->getNukeDots()) {
      if (!Broodwar->isVisible(TilePosition(p))) continue;
      UrEffectRec e{};
      e.bullet_type = 0xFFFF;
      e.x = (uint16_t)p.x;
      e.y = (uint16_t)p.y;
      e.remaining = UR_NONE;
      e.owner = UR_NONE;
      e.source = UR_NONE;
      e.target = UR_NONE;
      e.target_x = (uint16_t)UR_POS_NONE;
      e.target_y = (uint16_t)UR_POS_NONE;
      obs_.effects.push_back(e);
    }
    obs_.frame = (uint32_t)frame;
    if (check_0018_ && g_vis.ok()) check_0018(w, h);
    fill_player_state(g_me, obs_.self_state);
    fill_score(g_me, obs_.self_score, obs_.killed_counts, obs_.dead_counts);
  }

  void step(int frame) {
    observe(frame);
    bool priv = privileged_ && g_enemy;
    if (priv) fill_privileged();
    urb::Act act;
    bool ok = session_.step(obs_, priv ? &priv_ : nullptr, act);
    obs_.events.clear();
    if (!ok) {
      fail_ = true;
      return;
    }
    if (act.surrender) {
      if (!act.chat.empty()) Broodwar->sendText("%s", act.chat.c_str());
      surrender_at_ = frame + (int)urb::kSurrenderLeaveFrames;
      return;
    }
    for (uint32_t i = 0; i < act.cmds.size(); ++i) {
      if (!exec(act.cmds[i], act.pool.data(), (int32_t)i, obs_.events))
        obs_.events.push_back(ev(UR_EV_CMD_FAILED, (int32_t)i, Broodwar->getLastError().getID(), UR_NONE));
    }
  }

  void check_0018(int w, int h) {
    const void* me = g_me;
    for (Unit u : Broodwar->getAllUnits()) {
      if (!u->exists() || u->getPlayer() == g_me || !u->isVisible(g_me)) continue;
      ++chk_units_;
      if (u->isDetected() != g_vis.detected_by(u, me)) ++chk_unit_bad_;
    }
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        ++chk_tiles_;
        if (Broodwar->isVisible(x, y) != g_vis.tile_visible(x, y, me) || Broodwar->isExplored(x, y) != g_vis.tile_explored(x, y, me))
          ++chk_tile_bad_;
      }
  }

  void fill_privileged() {
    fill_player_state(g_enemy, priv_.enemy);
    completed_.assign(UnitTypes::allUnitTypes().size() + 1, 0);
    producing_.assign(completed_.size(), 0);
    for (Unit u : g_enemy->getUnits()) {
      int t = u->getType().getID();
      if (t < 0 || (size_t)t >= completed_.size()) continue;
      (u->isCompleted() ? completed_ : producing_)[t]++;
      for (UnitType q : u->getTrainingQueue())
        if (q.getID() >= 0 && (size_t)q.getID() < producing_.size()) producing_[q.getID()]++;
    }
    priv_.completed.clear();
    priv_.in_production.clear();
    for (size_t t = 0; t < completed_.size(); ++t) {
      if (completed_[t]) priv_.completed.push_back(UrTypeCountRec{(uint16_t)t, completed_[t]});
      if (producing_[t]) priv_.in_production.push_back(UrTypeCountRec{(uint16_t)t, producing_[t]});
    }
  }

  bool check_0018_ = false;
  uint64_t chk_units_ = 0, chk_unit_bad_ = 0, chk_tiles_ = 0, chk_tile_bad_ = 0;
  urb::Session session_;
  urb::Observation obs_;
  urb::PrivilegedObs priv_;
  bool fail_ = false, done_ = false, left_ = false, time_limit_ = false, privileged_ = false;
  bool enemy_left_ = false;
  int surrender_at_ = -1;
  bool self_left_ = false;
  std::vector<Unit> enemy_buildings_;
  uint32_t max_frames_ = 86400;
  size_t tiles_ = 0;
  std::vector<uint16_t> completed_, producing_;
};

}

#ifdef _MSC_VER
#define UR_EXPORT extern "C" __declspec(dllexport)
#else
#define UR_EXPORT extern "C" __attribute__((visibility("default")))
#endif
UR_EXPORT void gameInit(Game* game) { BroodwarPtr = game; }
UR_EXPORT AIModule* newAIModule() { return new UraniumModule(); }
