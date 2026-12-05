#pragma once

#include <cstdint>
#include <tuple>

#include "uranium/proto.h"

namespace ur::feat::policy {

constexpr bool kUnknownActionZeroOneHot = true;
constexpr bool kUnknownActionKeepUnitActions = true;

constexpr uint16_t kBulletEmpMissile = 151;
constexpr uint16_t kBulletPsionicStorm = 157;
constexpr uint16_t kBulletPlagueCloud = 168;
constexpr uint16_t kBulletEnsnare = 170;
constexpr uint16_t kBulletNukeDot = 0xFFFF;

inline auto unit_order_key(const UrUnitRec& u) { return std::make_tuple(u.id, u.owner, u.type, u.x, u.y); }

constexpr uint32_t kMinEntityCap = 512;

}
