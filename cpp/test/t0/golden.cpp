#include "t0_test.hpp"
#include "testkit.hpp"

namespace ur::t0 {

namespace kit {

RawFrame golden_frame(uint32_t n) {
    Pos h = home();
    uint32_t scvs = std::min<uint32_t>(4 + n / 300, 22);
    std::vector<UnitState> u = n < 1600 ? cc_only(scvs, 4) : base(scvs);
    if (n >= 2800 && n < 3100) {
        Pos m = depot_center(THEIRS);
        u.push_back(enemy(80, HATCHERY, m));
        u.push_back(enemy(81, SPAWNING_POOL, P(m.x + 160, m.y)));
    }
    if (n >= 4000 && n < 5000) {
        u.push_back(with_hp(250, unit(60, BUNKER, P(h.x + 5 * 32, h.y + 64))));
        for (uint32_t i = 0; i < 6; ++i) u.push_back(unit(200 + i, MARINE, P(h.x + 40, h.y + 100 + 8 * i)));
        for (uint32_t i = 0; i < 4; ++i) u.push_back(enemy(90 + i, ZERGLING, P(h.x + 5 * 32 + 10 * i, h.y + 128)));
    }
    if (n % 96 == 0) {
        int k = 0;
        for (UnitState& x : u)
            if (x.unit_type == SCV && k < 2) {
                x.flags = flags::COMPLETED | flags::IDLE | flags::CARRYING;
                ++k;
            }
    }
    return frame(n, std::move(u), 120 + static_cast<int32_t>(n % 400), static_cast<uint16_t>(2 * scvs));
}

}

namespace {

uint64_t golden(bool via_messages) {
    GameInfo gi = kit::info();
    if (via_messages) {
        std::vector<uint8_t> m = encode_game_info(gi);
        GameInfo back;
        if (!decode_game_info(m.data(), m.size(), back)) return 0;
        gi = back;
    }
    Brain b(gi, Kit::for_build(Race::Terran, Build::TerranReact), kit::hints());
    std::string out;
    for (uint32_t n = 8; n <= 7200; n += 8) {
        RawFrame f = kit::golden_frame(n);
        if (via_messages) {
            std::vector<uint8_t> m = encode_raw_frame(f, 128, 128);
            RawFrame back;
            if (!decode_raw_frame(m.data(), m.size(), back)) return 0;
            f = back;
        }
        Act a = b.act(f);
        if (n != 8) out += '\n';
        out += std::to_string(n);
        out += ' ';
        out += debug_cmds(a.cmds);
    }
    return fnv1a64(out);
}

}

}

using ur::t0::golden;

extern "C" {

UR_API uint64_t ur_t0_golden_digest(int32_t via_messages) {
    try {
        return golden(via_messages != 0);
    } catch (...) {
        return 0;
    }
}

}
