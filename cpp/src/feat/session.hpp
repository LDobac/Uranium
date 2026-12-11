#pragma once

#include "core.hpp"

struct UrFeat {
    std::shared_ptr<const ur::feat::Tables> tables;
    ur::feat::MapInfo map;
    ur::feat::Memory memory;
    ur::feat::Frame frame;
    std::unique_ptr<ur::feat::World> world;
    std::vector<ur::feat::Caps> caps;
    std::vector<uint8_t> locs, types;
    bool begun = false;
};

namespace ur::feat {

inline uint32_t scalar_size(const Tables& t) {
    return static_cast<uint32_t>(227 + 2 * t.terran_types.size() + t.observed_types.size() + t.actions.size());
}
inline uint32_t privileged_size(const Tables& t) { return static_cast<uint32_t>(115 + 2 * t.observed_types.size()); }

void extract(UrFeat& f, UrFeatObs& out);
bool valid_obs(const UrFeatObs& o);
float* player_features(const UrPlayerStateRec& p, float* out);
std::vector<uint32_t> own_in_production(const World& w);
uint32_t privileged(const Tables& t, const UrPrivilegedMsg& m, const std::vector<UrTypeCountRec>& completed,
                    const std::vector<UrTypeCountRec>& in_production, float* out);

int loc_footprint_w(int loc_class);
int loc_footprint_h(int loc_class);
bool augment_obs(const UrFeat& f, const UrFeatObs& src, UrFeatObs& dst, uint32_t sym);
int32_t augment_loc(const Tables& t, uint16_t action, int32_t tile, int w, int h, uint32_t sym);

}
