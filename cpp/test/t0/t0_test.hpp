#pragma once

#include <string>

#include "../../src/t0/t0.hpp"
#include "t0_test.h"

namespace ur::t0 {

std::string debug_cmds(const std::vector<Command>& cmds);
uint64_t fnv1a64(const std::string& s);
std::vector<uint8_t> encode_game_info(const GameInfo& info);
std::vector<uint8_t> encode_raw_frame(const RawFrame& f, uint16_t w, uint16_t h);

}
