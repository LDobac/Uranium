#pragma once

#include <BWAPI.h>

#include <cstdint>
#include <unordered_set>
#include <vector>

#include "ext0018.hpp"
#include "session.hpp"
#include "uranium/proto.h"

namespace urb {

enum class VisionMode { Game, PerPlayer };

struct View {
    BWAPI::Player me = nullptr;
    BWAPI::Player enemy = nullptr;
    VisionMode mode = VisionMode::Game;
    const Vision0018* vis = nullptr;
    std::unordered_set<BWAPI::Unit> observed;

    bool tile_visible(int x, int y) const;
    bool tile_explored(int x, int y) const;
    bool detected(BWAPI::Unit u) const;
    bool sees(BWAPI::Unit u) const;
    bool event_visible(uint8_t kind, BWAPI::Unit u) const;
    int32_t id_or_none(BWAPI::Unit u) const;
};

void fill_score(BWAPI::Player p, UrPlayerScoreRec& s, std::vector<uint16_t>& killed, std::vector<uint16_t>& dead);
void fill_player_state(BWAPI::Player p, UrPlayerStateRec& s);
void fill_unit(const View& v, BWAPI::Unit u, UrUnitRec& o);
void fill_grids(const View& v, std::vector<uint8_t>& visible, std::vector<uint8_t>& explored, std::vector<uint8_t>& creep);
void fill_effects(const View& v, std::vector<UrEffectRec>& out);
void fill_type_counts(BWAPI::Player p, std::vector<UrTypeCountRec>& completed, std::vector<UrTypeCountRec>& producing);
StaticInfo static_info(BWAPI::Player me);

}
