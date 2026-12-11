#include "replay_session.hpp"

#include <cstdio>
#include <cstdlib>

using namespace BWAPI;

namespace urb {
namespace {

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if ((unsigned char)c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", (unsigned char)c);
            o += b;
            continue;
        }
        o += c;
    }
    return o + "\"";
}

int64_t env_i64(const char* name, int64_t fallback) {
    std::string v = env(name);
    if (v.empty()) return fallback;
    char* end = nullptr;
    long long x = std::strtoll(v.c_str(), &end, 10);
    return end && *end == 0 ? static_cast<int64_t>(x) : fallback;
}

}

bool ReplaySession::fail(const std::string& why) {
    if (!failed_) {
        failed_ = true;
        error_ = why;
        log("replay session: " + why);
    }
    return false;
}

ReplaySession::ReplaySession(const Vision0018& vis) : vis_(vis) {
    out_dir_ = env("URANIUM_BUILD_OUT");
    shift_ = env_i64("URANIUM_REPLAY_SHIFT", 0);
    max_frames_ = (uint32_t)env_u64("URANIUM_MAX_FRAMES", 0);
    Broodwar->enableFlag(Flag::CompleteMapInformation);
    Broodwar->setLocalSpeed(0);
    Broodwar->setFrameSkip(0);
    if (out_dir_.empty()) {
        fail("URANIUM_BUILD_OUT not set");
        return;
    }
    if (!vis_.ok()) {
        fail("011-R25: BWAPI without patch 0018");
        return;
    }
    Player me = env("URANIUM_REPLAY_PERSPECTIVE").empty() ? nullptr : Broodwar->getPlayer((int)env_u64("URANIUM_REPLAY_PERSPECTIVE", 255));
    Player enemy = env("URANIUM_REPLAY_ENEMY").empty() ? nullptr : Broodwar->getPlayer((int)env_u64("URANIUM_REPLAY_ENEMY", 255));
    if (!me || !enemy || me == enemy) {
        fail("011-R10: URANIUM_REPLAY_PERSPECTIVE and URANIUM_REPLAY_ENEMY must be two player slots");
        return;
    }
    view_.me = me;
    view_.enemy = enemy;
    view_.mode = VisionMode::PerPlayer;
    view_.vis = &vis_;
    StaticInfo info = static_info(me);
    info.map_hash_hex = env("URANIUM_REPLAY_MAP_HASH");
    if (!session_.start(info)) {
        fail("agent session start failed");
        return;
    }
    started_ = true;
}

ReplaySession::~ReplaySession() { on_end(); }

void ReplaySession::observe(uint32_t live_frame) {
    view_.observed.clear();
    for (Unit u : Broodwar->getAllUnits())
        if (view_.sees(u)) view_.observed.insert(u);
    obs_.units.clear();
    for (Unit u : Broodwar->getAllUnits()) {
        if (!view_.observed.count(u)) continue;
        obs_.units.emplace_back();
        fill_unit(view_, u, obs_.units.back());
    }
    fill_grids(view_, obs_.visible, obs_.explored, obs_.creep);
    fill_effects(view_, obs_.effects);
    obs_.frame = live_frame;
    fill_player_state(view_.me, obs_.self_state);
    fill_score(view_.me, obs_.self_score, obs_.killed_counts, obs_.dead_counts);
}

void ReplaySession::on_frame() {
    if (ended_) return;
    if (failed_) {
        Broodwar->leaveGame();
        on_end();
        return;
    }
    uint32_t r = (uint32_t)Broodwar->getFrameCount();
    if (time_up_) {
        Broodwar->leaveGame();
        on_end();
        return;
    }
    if (max_frames_ && (int64_t)r - shift_ + (int64_t)kLiveObsLag >= (int64_t)max_frames_) {
        time_up_ = true;
        last_frame_ = r;
        return;
    }
    last_frame_ = r;
    int64_t target = (int64_t)session_.next_frame() + shift_;
    if ((int64_t)r < target) return;
    observe(session_.next_frame());
    Act act;
    bool ok = session_.step(obs_, nullptr, act);
    obs_.events.clear();
    if (!ok) {
        fail("agent step failed at replay frame " + std::to_string(r));
        return;
    }
    ++observations_;
}

void ReplaySession::on_unit_event(uint8_t kind, Unit u) {
    if (failed_ || ended_ || !view_.me) return;
    if (!view_.event_visible(kind, u)) return;
    obs_.events.push_back(UrEventRec{kind, 0, 0xFFFF, u->getReplayID(), UR_ID_NONE, UR_ID_NONE});
}

void ReplaySession::on_nuke(Position p) {
    if (failed_ || ended_ || !view_.me || p == Positions::Unknown) return;
    obs_.events.push_back(UrEventRec{UR_EV_NUKE, 0, 0xFFFF, UR_ID_NONE, p.x, p.y});
}

void ReplaySession::write_result(uint32_t end_frame) {
    if (out_dir_.empty()) return;
    std::string j = "{";
    j += "\"ok\": " + std::string(failed_ ? "false" : "true");
    j += ", \"error\": " + json_str(error_);
    j += ", \"shift\": " + std::to_string(shift_);
    j += ", \"perspective\": " + std::to_string(view_.me ? view_.me->getID() : -1);
    j += ", \"enemy\": " + std::to_string(view_.enemy ? view_.enemy->getID() : -1);
    j += ", \"end_frame\": " + std::to_string(last_frame_);
    j += ", \"game_end_frame\": " + std::to_string(end_frame);
    j += ", \"observations\": " + std::to_string(observations_);
    j += "}\n";
    std::string tmp = out_dir_ + "/result.json.tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = std::fwrite(j.data(), 1, j.size(), f) == j.size();
    if (std::fclose(f) == 0 && ok) std::rename(tmp.c_str(), (out_dir_ + "/result.json").c_str());
}

void ReplaySession::on_end() {
    if (ended_) return;
    ended_ = true;
    uint32_t end_frame = (uint32_t)Broodwar->getFrameCount();
    if (started_) {
        int32_t winner = UR_ID_NONE;
        Player me = view_.me, enemy = view_.enemy;
        if (enemy->isDefeated() && !me->isDefeated()) winner = me->getID();
        else if (me->isDefeated() && !enemy->isDefeated()) winner = enemy->getID();
        int64_t live = (int64_t)end_frame - shift_;
        uint32_t sent = live > 0 ? (uint32_t)live : 0;
        if (failed_) {
            session_.end(winner, UR_END_ELIMINATION, sent, nullptr);
        } else {
            observe(sent);
            session_.end(winner, UR_END_ELIMINATION, sent, &obs_);
            obs_.events.clear();
        }
    }
    write_result(end_frame);
}

}
