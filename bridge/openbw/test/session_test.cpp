#include <algorithm>
#include <cstdio>
#include <string>

#include "../src/session.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

std::string repeat(const std::string& s, int n) {
    std::string r;
    for (int i = 0; i < n; ++i) r += s;
    return r;
}

std::vector<uint8_t> act_msg(const std::vector<UrCmdRec>& cmds, const std::vector<int32_t>& pool, uint8_t surrender,
                             const std::string& chat, uint32_t advance) {
    ur::MsgBuilder b;
    b.begin(UR_MSG_ACT);
    b.body<UrActMsg>()->advance_frames = advance;
    b.body<UrActMsg>()->surrender = surrender;
    b.array(cmds);
    b.array(pool);
    b.array(chat.data(), static_cast<uint32_t>(chat.size()), 1);
    return b.finish();
}

void surrender_010_ac8() {
    check(urb::surrender_check(0, "gg").empty(), "gg");
    check(urb::surrender_check(0, "").empty(), "empty chat");
    check(urb::surrender_check(0, repeat("\xea\xb0\x80", 26)).empty(), "78 bytes");
    check(!urb::surrender_check(0, repeat("\xea\xb0\x80", 27)).empty(), "81 bytes");
    check(urb::surrender_check(0, std::string(79, 'a')).empty(), "79 bytes");
    check(!urb::surrender_check(0, std::string(80, 'a')).empty(), "80 bytes");
    check(!urb::surrender_check(1, "gg").empty(), "commands with surrender");
    urb::Act a;
    check(urb::parse_act(act_msg({}, {}, 1, "gg", 6), a).empty() && a.surrender && a.chat == "gg", "surrender act");
    UrCmdRec stop{};
    stop.kind = UR_CMD_UNIT;
    stop.order = UR_ORD_STOP;
    stop.n_units = 1;
    check(!urb::parse_act(act_msg({stop}, {5}, 1, "gg", 6), a).empty(), "surrender with a command");
    check(!urb::parse_act(act_msg({}, {}, 0, "gg", 6), a).empty(), "chat without surrender");
}

void act_parse_011_r24() {
    UrCmdRec c{};
    c.kind = UR_CMD_UNIT;
    c.order = UR_ORD_ATTACK;
    c.n_units = 2;
    c.units_offset = 1;
    urb::Act a;
    check(urb::parse_act(act_msg({c}, {9, 7, 8}, 0, "", 8), a).empty(), "valid act");
    check(a.advance_frames == 8 && a.cmds.size() == 1 && a.pool.size() == 3, "act fields");
    check(urb::parse_act(act_msg({}, {}, 0, "", 0), a).empty() && a.advance_frames == 1, "advance at least 1");
    c.units_offset = 2;
    check(!urb::parse_act(act_msg({c}, {9, 7, 8}, 0, "", 8), a).empty(), "pool overrun");
    c.units_offset = 0;
    c.n_units = 13;
    check(!urb::parse_act(act_msg({c}, std::vector<int32_t>(13, 1), 0, "", 8), a).empty(), "13 units");
    c.n_units = 1;
    c.kind = 9;
    check(!urb::parse_act(act_msg({c}, {1}, 0, "", 8), a).empty(), "unknown kind");
    std::vector<uint8_t> bad = act_msg({}, {}, 0, "", 8);
    bad[4] = 5;
    check(!urb::parse_act(bad, a).empty(), "old protocol version");
}

void event_order_010_r14() {
    std::vector<UrEventRec> ev = {
        {UR_EV_UNIT_REJECTED, 0, 0xFFFF, 42, 3, 0}, {UR_EV_CMD_FAILED, 0, 0xFFFF, 9, 1, -1}, {UR_EV_UNIT_REJECTED, 0, 0xFFFF, 1, 3, 0},
        {UR_EV_CREATE, 0, 0xFFFF, 5, -1, -1},       {UR_EV_CREATE, 0, 0xFFFF, -1, -1, -1},  {UR_EV_UNIT_REJECTED, 0, 1, 7, 3, 0},
    };
    urb::sort_events(ev);
    check(ev.size() == 5, "negative unit dropped");
    check(ev[0].kind == UR_EV_CREATE && ev[1].kind == UR_EV_CMD_FAILED, "kind order");
    check(ev[2].unit == 1 && ev[3].unit == 7 && ev[4].unit == 42, "rejected by cmd index then unit");
}

void frame_order_independent_010_r1() {
    urb::Observation a;
    a.frame = 7;
    for (int i = 0; i < 6; ++i) {
        UrEffectRec e{};
        e.bullet_type = static_cast<uint16_t>(i % 2);
        e.x = static_cast<uint16_t>(100 - i);
        e.source = i;
        a.effects.push_back(e);
        UrUnitRec u{};
        u.id = static_cast<uint32_t>(10 - i);
        a.units.push_back(u);
    }
    a.visible.assign(16, 1);
    a.explored.assign(16, 1);
    a.creep.assign(16, 0);
    urb::Observation b = a;
    std::reverse(b.effects.begin(), b.effects.end());
    std::reverse(b.units.begin(), b.units.end());
    ur::MsgBuilder m1, m2;
    std::vector<uint8_t> x = urb::encode_frame(m1, 4, 4, a);
    std::vector<uint8_t> y = urb::encode_frame(m2, 4, 4, b);
    check(x == y, "frame bytes independent of unit and effect order");
}

void map_hash_hex_022_r9() {
    std::array<uint8_t, 32> h{};
    std::string ok(64, '0');
    ok[0] = 'a';
    ok[63] = 'f';
    check(urb::hex_hash(ok, h) && h[0] == 0xa0 && h[31] == 0x0f, "lowercase hex map hash parsed");
    check(!urb::hex_hash(std::string(63, '0'), h), "short map hash rejected");
    std::string bad = ok;
    bad[5] = 'G';
    check(!urb::hex_hash(bad, h), "non-hex map hash rejected");
}

}

int main() {
    surrender_010_ac8();
    act_parse_011_r24();
    event_order_010_r14();
    frame_order_independent_010_r1();
    map_hash_hex_022_r9();
    if (failures == 0) std::printf("ok\n");
    return failures == 0 ? 0 : 1;
}
