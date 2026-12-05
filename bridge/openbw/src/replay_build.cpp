#include "replay_build.hpp"

#include <algorithm>
#include <cstring>

#include "session.hpp"
#include "uranium/proto_codec.hpp"

using namespace BWAPI;

namespace urb {
namespace {

uint64_t fnv64(const std::vector<uint8_t>& b) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint8_t x : b) {
        h ^= x;
        h *= 0x100000001b3ull;
    }
    return h;
}

std::string hex(const std::array<uint8_t, 32>& d) {
    static const char* k = "0123456789abcdef";
    std::string s;
    for (uint8_t x : d) {
        s += k[x >> 4];
        s += k[x & 15];
    }
    return s;
}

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

template <class T>
void put(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof v);
}

bool write_all(const std::string& path, const std::vector<uint8_t>& b) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = b.empty() || std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return std::fclose(f) == 0 && ok;
}

}

std::string ReplayBuild::path(const char* name) const { return out_dir_ + "/" + name; }

bool ReplayBuild::fail(const std::string& why) {
    if (!failed_) {
        failed_ = true;
        error_ = why;
        log("replay build: " + why);
    }
    return false;
}

ReplayBuild::ReplayBuild(const Vision0018& vis) : vis_(vis) {
    out_dir_ = env("URANIUM_BUILD_OUT");
    mode_ = env("URANIUM_BUILD_VIEWS");
    if (mode_.empty()) mode_ = "both";
    encode_ = env("URANIUM_BUILD_ENCODE") != "0";
    dump_ = env("URANIUM_BUILD_DUMP") == "1";
    max_frames_ = (uint32_t)env_u64("URANIUM_MAX_FRAMES", 0);
    if (out_dir_.empty()) {
        fail("URANIUM_BUILD_OUT not set");
        return;
    }
    Broodwar->enableFlag(Flag::CompleteMapInformation);
    Broodwar->setLocalSpeed(0);
    Broodwar->setFrameSkip(0);
    std::string ps = env("URANIUM_REPLAY_PERSPECTIVE");
    Player me = ps.empty() ? nullptr : Broodwar->getPlayer((int)env_u64("URANIUM_REPLAY_PERSPECTIVE", 255));
    if (!me) {
        fail("011-R10: URANIUM_REPLAY_PERSPECTIVE is not a player slot");
        return;
    }
    Player enemy = nullptr;
    if (!env("URANIUM_REPLAY_ENEMY").empty()) enemy = Broodwar->getPlayer((int)env_u64("URANIUM_REPLAY_ENEMY", 255));
    else
        for (Player p : Broodwar->getPlayers())
            if (p != me && !p->isNeutral() && !p->getUnits().empty() && (!enemy || p->getID() < enemy->getID())) enemy = p;
    if (!enemy || enemy == me) {
        fail("011-R10: no enemy player");
        return;
    }
    views_[0].me = me;
    views_[0].enemy = enemy;
    views_[1].me = enemy;
    views_[1].enemy = me;
    if (mode_ == "both") {
        if (!vis_.ok()) {
            fail("011-R25: BWAPI without patch 0018");
            return;
        }
        for (View& v : views_) {
            v.mode = VisionMode::PerPlayer;
            v.vis = &vis_;
        }
        enc_ = std::make_unique<ur::shard::PerspectiveEncoder>(ur::shard::kLevel, encode_);
    } else if (mode_ == "self" || mode_ == "opp") {
        int keep = mode_ == "self" ? 0 : 1;
        active_[1 - keep] = false;
        encode_ = false;
        for (Player p : Broodwar->getPlayers()) Broodwar->setVision(p, p == views_[keep].me);
    } else {
        fail("URANIUM_BUILD_VIEWS must be both, self or opp");
        return;
    }
    std::string frames = env("URANIUM_BUILD_UNIT_FRAMES");
    if (!frames.empty()) {
        std::FILE* f = std::fopen(frames.c_str(), "rb");
        if (!f) {
            fail("cannot read " + frames);
            return;
        }
        uint32_t x;
        while (std::fread(&x, 4, 1, f) == 1) unit_frames_.insert(x);
        std::fclose(f);
    }
    auto open = [&](const char* name) {
        std::FILE* f = std::fopen(path(name).c_str(), "wb");
        if (!f) fail(std::string("cannot write ") + name);
        return f;
    };
    if (enc_ && encode_) {
        grid_ = open("grid.bin");
        mid_ = open("mid.bin");
    }
    units_ = open("units.bin");
    static const char* hn[2] = {"hashes_s.bin", "hashes_o.bin"};
    static const char* dn[2] = {"dump_s.bin", "dump_o.bin"};
    for (int v = 0; v < 2; ++v) {
        if (!active_[v]) continue;
        hashes_[v] = open(hn[v]);
        if (dump_) dumps_[v] = open(dn[v]);
    }
    write_gameinfo();
}

ReplayBuild::~ReplayBuild() { on_end(); }

void ReplayBuild::write_gameinfo() {
    std::vector<uint8_t> b;
    int w = Broodwar->mapWidth(), h = Broodwar->mapHeight();
    put(b, (uint16_t)w);
    put(b, (uint16_t)h);
    std::string name = Broodwar->mapName();
    put(b, (uint32_t)name.size());
    b.insert(b.end(), name.begin(), name.end());
    for (int y = 0; y < h * 4; ++y)
        for (int x = 0; x < w * 4; ++x) b.push_back(Broodwar->isWalkable(x, y));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) b.push_back(Broodwar->isBuildable(x, y, false));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) b.push_back((uint8_t)Broodwar->getGroundHeight(x, y));
    auto starts = Broodwar->getStartLocations();
    put(b, (uint32_t)starts.size());
    for (TilePosition t : starts) {
        put(b, (uint16_t)t.x);
        put(b, (uint16_t)t.y);
    }
    std::vector<UrPlayerRec> players;
    for (Player p : Broodwar->getPlayers()) {
        if (p != views_[0].me && p != views_[0].enemy) continue;
        UrPlayerRec o{};
        o.id = (uint8_t)p->getID();
        o.race = (uint8_t)p->getRace().getID();
        o.is_self = p == views_[0].me;
        o.is_enemy = p == views_[0].enemy;
        TilePosition s = p->getStartLocation();
        bool known = s.isValid() && s != TilePositions::None && s != TilePositions::Unknown;
        o.start_x = known ? s.x : UR_ID_NONE;
        o.start_y = known ? s.y : UR_ID_NONE;
        std::strncpy(o.name, p->getName().c_str(), sizeof o.name - 1);
        players.push_back(o);
    }
    std::sort(players.begin(), players.end(), [](const UrPlayerRec& a, const UrPlayerRec& b) { return a.id < b.id; });
    put(b, (uint32_t)players.size());
    for (const UrPlayerRec& p : players) put(b, p);
    if (!write_all(path("gameinfo.bin"), b)) fail("cannot write gameinfo.bin");
}

void ReplayBuild::collect(View& v) {
    v.observed.clear();
    for (Unit u : Broodwar->getAllUnits())
        if (v.sees(u)) v.observed.insert(u);
}

void ReplayBuild::observe(int vi, uint32_t frame, ur::shard::Obs& o) {
    View& v = views_[vi];
    collect(v);
    o = ur::shard::Obs{};
    o.frame = frame;
    fill_player_state(v.me, o.state);
    fill_score(v.me, o.score, o.killed, o.dead);
    for (Unit u : Broodwar->getAllUnits()) {
        if (!v.observed.count(u)) continue;
        o.units.emplace_back();
        fill_unit(v, u, o.units.back());
    }
    fill_effects(v, o.effects);
    sort_effects(o.effects);
    std::vector<uint8_t> vis, exp, creep;
    fill_grids(v, vis, exp, creep);
    ur::pack_bits(vis.data(), vis.size(), o.vis);
    ur::pack_bits(exp.data(), exp.size(), o.explored);
    ur::pack_bits(creep.data(), creep.size(), o.creep);
    fill_player_state(v.enemy, o.priv);
    fill_type_counts(v.enemy, o.completed, o.producing);
    ur::shard::normalize(o);
}

void ReplayBuild::dump_units(uint32_t frame) {
    View& v = views_[0];
    collect(v);
    std::vector<UrUnitRec> own;
    for (Unit u : Broodwar->getAllUnits()) {
        if (!v.observed.count(u)) continue;
        own.emplace_back();
        fill_unit(v, u, own.back());
    }
    std::sort(own.begin(), own.end(), [](const UrUnitRec& a, const UrUnitRec& b) { return a.id < b.id; });
    uint32_t head[4] = {frame, (uint32_t)v.me->supplyUsed(v.me->getRace()), (uint32_t)v.enemy->supplyUsed(v.enemy->getRace()),
                        (uint32_t)own.size()};
    if (std::fwrite(head, 4, 4, units_) != 4 ||
        (!own.empty() && std::fwrite(own.data(), sizeof(UrUnitRec), own.size(), units_) != own.size()))
        fail("units write failed");
    ++unit_dumps_;
}

void ReplayBuild::drain() {
    for (ur::shard::Bundle& b : enc_->ready) {
        if (encode_) {
            if (std::fwrite(b.grid.data(), 1, b.grid.size(), grid_) != b.grid.size() ||
                std::fwrite(b.mid.data(), 1, b.mid.size(), mid_) != b.mid.size())
                fail("bundle write failed");
        }
        bundles_.push_back(BundleInfo{b.first_step, b.n_steps, b.grid.size(), b.mid.size()});
    }
    enc_->ready.clear();
}

void ReplayBuild::on_frame() {
    if (ended_) return;
    if (failed_) {
        Broodwar->leaveGame();
        on_end();
        return;
    }
    uint32_t f = (uint32_t)Broodwar->getFrameCount();
    if (max_frames_ && f >= max_frames_) {
        Broodwar->leaveGame();
        on_end();
        return;
    }
    last_frame_ = f;
    if (unit_frames_.count(f)) dump_units(f);
    if (f % 2 == 0) return;
    ur::shard::Obs o[2];
    std::vector<uint8_t> canon;
    for (int v = 0; v < 2; ++v) {
        if (!active_[v]) continue;
        observe(v, f, o[v]);
        canon.clear();
        ur::shard::canonical(o[v], canon);
        uint64_t h = fnv64(canon);
        if (std::fwrite(&h, 8, 1, hashes_[v]) != 1) fail("hashes write failed");
        digest_[v].update(canon.data(), canon.size());
        if (dumps_[v] && std::fwrite(canon.data(), 1, canon.size(), dumps_[v]) != canon.size()) fail("dump write failed");
    }
    if (enc_) {
        std::string e = enc_->push(o[0], o[1]);
        if (!e.empty()) {
            fail("048-R1: " + e);
            return;
        }
        drain();
    }
    ++n_obs_;
}

void ReplayBuild::on_unit_event(uint8_t kind, Unit u) {
    if (failed_ || ended_) return;
    uint32_t f = (uint32_t)Broodwar->getFrameCount();
    for (int v = 0; v < 2; ++v)
        if (active_[v] && views_[v].event_visible(kind, u))
            events_.push_back(Ev{f, (uint8_t)v, UrEventRec{kind, 0, 0xFFFF, u->getReplayID(), UR_ID_NONE, UR_ID_NONE}});
}

void ReplayBuild::on_nuke(Position p) {
    if (failed_ || ended_ || p == Positions::Unknown) return;
    uint32_t f = (uint32_t)Broodwar->getFrameCount();
    TilePosition t(p);
    for (int v = 0; v < 2; ++v)
        if (active_[v] && t.isValid() && views_[v].tile_visible(t.x, t.y))
            events_.push_back(Ev{f, (uint8_t)v, UrEventRec{UR_EV_NUKE, 0, 0xFFFF, UR_ID_NONE, p.x, p.y}});
}

void ReplayBuild::on_end() {
    if (ended_) return;
    ended_ = true;
    uint32_t end_frame = (uint32_t)Broodwar->getFrameCount();
    if (enc_ && !failed_) {
        enc_->finish();
        drain();
    }
    std::vector<Ev> sorted;
    std::stable_sort(events_.begin(), events_.end(), [](const Ev& a, const Ev& b) { return a.frame != b.frame ? a.frame < b.frame : a.view < b.view; });
    for (size_t i = 0; i < events_.size();) {
        size_t j = i;
        std::vector<UrEventRec> g;
        while (j < events_.size() && events_[j].frame == events_[i].frame && events_[j].view == events_[i].view) g.push_back(events_[j++].rec);
        sort_events(g);
        for (const UrEventRec& r : g) sorted.push_back(Ev{events_[i].frame, events_[i].view, r});
        i = j;
    }
    ur::shard::Columns c;
    ur::Sha256 ed[2];
    uint32_t ne[2] = {0, 0};
    for (const Ev& e : sorted) {
        auto add = [&](const char* n, const void* p, size_t k) {
            std::vector<uint8_t>& d = c.col(n);
            const uint8_t* b = static_cast<const uint8_t*>(p);
            d.insert(d.end(), b, b + k);
        };
        add("e.frame", &e.frame, 4);
        add("e.view", &e.view, 1);
        add("e.kind", &e.rec.kind, 1);
        add("e.command", &e.rec.command, 1);
        add("e.unit_type", &e.rec.unit_type, 2);
        add("e.unit", &e.rec.unit, 4);
        add("e.x", &e.rec.x, 4);
        add("e.y", &e.rec.y, 4);
        ed[e.view].update(&e.frame, 4);
        ed[e.view].update(&e.rec, sizeof e.rec);
        ++ne[e.view];
    }
    if (enc_ && encode_ && !failed_) {
        for (const char* n : {"e.frame", "e.view", "e.kind", "e.command", "e.unit_type", "e.unit", "e.x", "e.y"}) c.col(n);
        if (!write_all(path("event.bin"), ur::shard::pack(c.all(), ur::shard::kLevel))) fail("cannot write event.bin");
    }
    for (std::FILE** f : {&grid_, &mid_, &units_, &hashes_[0], &hashes_[1], &dumps_[0], &dumps_[1]})
        if (*f) {
            if (std::fclose(*f) != 0) fail("file close failed");
            *f = nullptr;
        }
    int32_t winner = UR_ID_NONE;
    Player me = views_[0].me, enemy = views_[0].enemy;
    if (me && enemy) {
        if (enemy->isDefeated() && !me->isDefeated()) winner = me->getID();
        else if (me->isDefeated() && !enemy->isDefeated()) winner = enemy->getID();
    }
    std::string j = "{";
    j += "\"ok\": " + std::string(failed_ ? "false" : "true");
    j += ", \"error\": " + json_str(error_);
    j += ", \"views\": " + json_str(mode_);
    j += ", \"encode\": " + std::string(encode_ ? "true" : "false");
    j += ", \"perspective\": " + std::to_string(me ? me->getID() : -1);
    j += ", \"enemy\": " + std::to_string(enemy ? enemy->getID() : -1);
    j += ", \"end_frame\": " + std::to_string(last_frame_);
    j += ", \"game_end_frame\": " + std::to_string(end_frame);
    j += ", \"winner\": " + std::to_string(winner);
    j += ", \"observations\": " + std::to_string(n_obs_);
    j += ", \"steps\": " + std::to_string(enc_ ? enc_->steps() : 0);
    j += ", \"unit_dumps\": " + std::to_string(unit_dumps_);
    j += ", \"bundles\": [";
    for (size_t i = 0; i < bundles_.size(); ++i) {
        const BundleInfo& b = bundles_[i];
        j += (i ? ", " : "") + std::string("[") + std::to_string(b.first_step) + ", " + std::to_string(b.n_steps) + ", " +
             std::to_string(b.grid_len) + ", " + std::to_string(b.mid_len) + "]";
    }
    j += "]";
    static const char* vn[2] = {"s", "o"};
    for (int v = 0; v < 2; ++v) {
        if (!active_[v]) continue;
        j += std::string(", \"digest_") + vn[v] + "\": \"" + hex(digest_[v].finish()) + "\"";
        j += std::string(", \"events_digest_") + vn[v] + "\": \"" + hex(ed[v].finish()) + "\"";
        j += std::string(", \"events_") + vn[v] + "\": " + std::to_string(ne[v]);
    }
    j += "}\n";
    std::string tmp = path("result.json.tmp");
    std::vector<uint8_t> jb(j.begin(), j.end());
    if (write_all(tmp, jb)) std::rename(tmp.c_str(), path("result.json").c_str());
}

}
