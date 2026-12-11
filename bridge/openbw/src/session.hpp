#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "uranium/proto.h"
#include "uranium/proto_codec.hpp"
#include "uranium/transport.h"

namespace urb {

constexpr uint32_t kSurrenderLeaveFrames = 24;
constexpr uint32_t kLiveObsLag = 1;
constexpr size_t kSelectMax = 12;

struct StaticInfo {
    std::string map_name;
    std::string map_path;
    std::string map_hash_hex;
    uint16_t width = 0;
    uint16_t height = 0;
    std::vector<uint8_t> walkable;
    std::vector<uint8_t> buildable;
    std::vector<uint8_t> ground_height;
    std::vector<uint16_t> starts;
    std::vector<UrPlayerRec> players;
    uint8_t self_id = 0;
};

struct Observation {
    uint32_t frame = 0;
    UrPlayerStateRec self_state{};
    UrPlayerScoreRec self_score{};
    std::vector<uint16_t> killed_counts;
    std::vector<uint16_t> dead_counts;
    std::vector<UrUnitRec> units;
    std::vector<uint8_t> visible;
    std::vector<uint8_t> explored;
    std::vector<uint8_t> creep;
    std::vector<UrEventRec> events;
    std::vector<UrEffectRec> effects;
};

struct PrivilegedObs {
    UrPlayerStateRec enemy{};
    std::vector<UrTypeCountRec> completed;
    std::vector<UrTypeCountRec> in_production;
};

struct Act {
    std::vector<UrCmdRec> cmds;
    std::vector<int32_t> pool;
    uint32_t advance_frames = 1;
    bool surrender = false;
    std::string chat;
};

bool hex_hash(const std::string& s, std::array<uint8_t, 32>& out);
std::string env(const char* name);
uint64_t env_u64(const char* name, uint64_t fallback);
void log(const std::string& msg);

std::string surrender_check(uint32_t n_cmds, const std::string& chat);
std::string parse_act(const std::vector<uint8_t>& msg, Act& out);
void sort_events(std::vector<UrEventRec>& ev);
void sort_effects(std::vector<UrEffectRec>& ef);
const std::vector<uint8_t>& encode_frame(ur::MsgBuilder& b, uint16_t w, uint16_t h, const Observation& o);

class Session {
public:
    ~Session();
    bool start(const StaticInfo& info);
    bool step(const Observation& obs, const PrivilegedObs* priv, Act& act);
    void end(int32_t winner, uint8_t reason, uint32_t frame, const Observation* last);
    uint32_t next_frame() const { return next_frame_; }

private:
    bool send(const std::vector<uint8_t>& m);

    UrConn* conn_ = nullptr;
    uint16_t w_ = 0;
    uint16_t h_ = 0;
    uint32_t next_frame_ = 1;
    ur::MsgBuilder b_;
    std::vector<uint8_t> in_;
    int64_t started_us_ = 0;
    int64_t in_bridge_us_ = 0;
    int64_t agent_wait_us_ = 0;
    std::vector<double> serialize_us_;
    uint32_t observations_ = 0;
};

}
