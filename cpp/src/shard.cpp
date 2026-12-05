#include "uranium/shard.hpp"

#include <zstd.h>

#include <algorithm>
#include <cstring>

namespace ur::shard {
namespace {

struct Field {
    const char* name;
    uint32_t offset;
    uint32_t elem;
    uint32_t count;
};

#define UR_F(T, F, E) Field{#F, static_cast<uint32_t>(offsetof(T, F)), E, static_cast<uint32_t>(sizeof(static_cast<T*>(nullptr)->F) / E)}

const Field kState[] = {
    UR_F(UrPlayerStateRec, minerals, 4),
    UR_F(UrPlayerStateRec, gas, 4),
    UR_F(UrPlayerStateRec, supply_used, 2),
    UR_F(UrPlayerStateRec, supply_total, 2),
    UR_F(UrPlayerStateRec, upgrades, 1),
    UR_F(UrPlayerStateRec, tech, 8),
    UR_F(UrPlayerStateRec, researching, 8),
    UR_F(UrPlayerStateRec, upgrading, 8),
};

const Field kScore[] = {
    UR_F(UrPlayerScoreRec, unit_score, 4),
    UR_F(UrPlayerScoreRec, kill_score, 4),
    UR_F(UrPlayerScoreRec, building_score, 4),
    UR_F(UrPlayerScoreRec, razing_score, 4),
    UR_F(UrPlayerScoreRec, gathered_minerals, 4),
    UR_F(UrPlayerScoreRec, gathered_gas, 4),
    UR_F(UrPlayerScoreRec, spent_minerals, 4),
    UR_F(UrPlayerScoreRec, spent_gas, 4),
    UR_F(UrPlayerScoreRec, repaired_minerals, 4),
    UR_F(UrPlayerScoreRec, repaired_gas, 4),
};

const Field kUnit[] = {
    UR_F(UrUnitRec, owner, 1),
    UR_F(UrUnitRec, angle, 1),
    UR_F(UrUnitRec, type, 2),
    UR_F(UrUnitRec, x, 2),
    UR_F(UrUnitRec, y, 2),
    UR_F(UrUnitRec, vx, 2),
    UR_F(UrUnitRec, vy, 2),
    UR_F(UrUnitRec, hp, 2),
    UR_F(UrUnitRec, shield, 2),
    UR_F(UrUnitRec, energy, 2),
    UR_F(UrUnitRec, order, 2),
    UR_F(UrUnitRec, order_target, 4),
    UR_F(UrUnitRec, order_x, 4),
    UR_F(UrUnitRec, order_y, 4),
    UR_F(UrUnitRec, ground_cd, 1),
    UR_F(UrUnitRec, air_cd, 1),
    UR_F(UrUnitRec, spell_cd, 1),
    UR_F(UrUnitRec, spider_mines, 1),
    UR_F(UrUnitRec, flags, 4),
    UR_F(UrUnitRec, build_queue, 2),
    UR_F(UrUnitRec, remaining_train, 2),
    UR_F(UrUnitRec, remaining_build, 2),
    UR_F(UrUnitRec, remaining_research, 2),
    UR_F(UrUnitRec, resources, 2),
    UR_F(UrUnitRec, loaded_in, 4),
    UR_F(UrUnitRec, timers, 2),
    UR_F(UrUnitRec, blind, 1),
    UR_F(UrUnitRec, parasite, 1),
    UR_F(UrUnitRec, nuke_armed, 1),
    UR_F(UrUnitRec, has_addon, 1),
    UR_F(UrUnitRec, kill_count, 2),
    UR_F(UrUnitRec, build_type, 2),
    UR_F(UrUnitRec, secondary_order, 1),
    UR_F(UrUnitRec, order_timer, 1),
    UR_F(UrUnitRec, acid_spores, 1),
    UR_F(UrUnitRec, interceptors, 1),
    UR_F(UrUnitRec, scarabs, 1),
    UR_F(UrUnitRec, rally_x, 2),
    UR_F(UrUnitRec, rally_y, 2),
    UR_F(UrUnitRec, target, 4),
    UR_F(UrUnitRec, build_unit, 4),
    UR_F(UrUnitRec, addon, 4),
    UR_F(UrUnitRec, nydus_exit, 4),
    UR_F(UrUnitRec, hatchery, 4),
    UR_F(UrUnitRec, power_up, 4),
};

const Field kEffect[] = {
    UR_F(UrEffectRec, bullet_type, 2),
    UR_F(UrEffectRec, x, 2),
    UR_F(UrEffectRec, y, 2),
    UR_F(UrEffectRec, remaining, 4),
    UR_F(UrEffectRec, owner, 4),
    UR_F(UrEffectRec, source, 4),
    UR_F(UrEffectRec, target, 4),
    UR_F(UrEffectRec, target_x, 2),
    UR_F(UrEffectRec, target_y, 2),
    UR_F(UrEffectRec, vx, 2),
    UR_F(UrEffectRec, vy, 2),
    UR_F(UrEffectRec, angle, 1),
};

const Field kTypeCount[] = {
    UR_F(UrTypeCountRec, type, 2),
    UR_F(UrTypeCountRec, count, 2),
};

#undef UR_F

uint64_t load(const uint8_t* p, uint32_t w) {
    uint64_t v = 0;
    std::memcpy(&v, p, w);
    return v;
}

void store(uint8_t* p, uint64_t v, uint32_t w) { std::memcpy(p, &v, w); }

void put(std::vector<uint8_t>& out, const uint8_t* cur, const uint8_t* ref, uint32_t elem, uint32_t count) {
    size_t at = out.size();
    out.resize(at + size_t(elem) * count);
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t v = load(cur + size_t(i) * elem, elem);
        if (ref) v -= load(ref + size_t(i) * elem, elem);
        store(out.data() + at + size_t(i) * elem, v, elem);
    }
}

using Outs = std::vector<std::vector<uint8_t>*>;

template <size_t N>
Outs outs(Columns& c, const std::string& p, const Field (&fs)[N]) {
    Outs o;
    for (const Field& f : fs) o.push_back(&c.col(p + f.name));
    return o;
}

template <class T, size_t N>
void put_rec(const Outs& o, const Field (&fs)[N], const T& cur, const T* ref) {
    for (size_t i = 0; i < N; ++i) {
        const Field& f = fs[i];
        const uint8_t* a = reinterpret_cast<const uint8_t*>(&cur) + f.offset;
        const uint8_t* b = ref ? reinterpret_cast<const uint8_t*>(ref) + f.offset : nullptr;
        put(*o[i], a, b, f.elem, f.count);
    }
}

void put_u(std::vector<uint8_t>& out, uint64_t cur, const uint64_t* ref, uint32_t w) {
    uint64_t v = cur - (ref ? *ref : 0);
    size_t at = out.size();
    out.resize(at + w);
    store(out.data() + at, v, w);
}

void put_bits(std::vector<uint8_t>& out, const std::vector<uint8_t>& cur, const std::vector<uint8_t>* ref) {
    size_t at = out.size();
    out.insert(out.end(), cur.begin(), cur.end());
    if (ref && ref->size() == cur.size())
        for (size_t i = 0; i < cur.size(); ++i) out[at + i] ^= (*ref)[i];
}

class Reader {
public:
    explicit Reader(const std::vector<Column>& cols) {
        for (const Column& c : cols) m_[c.name] = Cur{&c.data, 0, c.name};
    }
    bool get(const std::string& name, uint8_t* dst, const uint8_t* ref, uint32_t elem, uint32_t count) {
        return get(cur(name), dst, ref, elem, count);
    }
    bool bits(const std::string& name, std::vector<uint8_t>& dst, size_t n, const std::vector<uint8_t>* ref) {
        Cur& c = cur(name);
        if (!c.data || c.pos + n > c.data->size()) return fail(name);
        dst.assign(c.data->begin() + c.pos, c.data->begin() + c.pos + n);
        if (ref && ref->size() == n)
            for (size_t i = 0; i < n; ++i) dst[i] ^= (*ref)[i];
        c.pos += n;
        return true;
    }
    struct Cur {
        const std::vector<uint8_t>* data = nullptr;
        size_t pos = 0;
        std::string name;
    };
    using Curs = std::vector<Cur*>;
    template <size_t N>
    Curs curs(const std::string& p, const Field (&fs)[N]) {
        Curs o;
        for (const Field& f : fs) o.push_back(&cur(p + f.name));
        return o;
    }
    bool get(Cur& c, uint8_t* dst, const uint8_t* ref, uint32_t elem, uint32_t count) {
        size_t n = size_t(elem) * count;
        if (!c.data || c.pos + n > c.data->size()) return fail(c.name);
        const uint8_t* src = c.data->data() + c.pos;
        if (!ref) {
            std::memcpy(dst, src, n);
        } else {
            for (uint32_t i = 0; i < count; ++i) store(dst + size_t(i) * elem, load(src + size_t(i) * elem, elem) + load(ref + size_t(i) * elem, elem), elem);
        }
        c.pos += n;
        return true;
    }
    template <class T, size_t N>
    bool rec(const Curs& cs, const Field (&fs)[N], T& out, const T* ref) {
        for (size_t i = 0; i < N; ++i) {
            const Field& f = fs[i];
            uint8_t* a = reinterpret_cast<uint8_t*>(&out) + f.offset;
            const uint8_t* b = ref ? reinterpret_cast<const uint8_t*>(ref) + f.offset : nullptr;
            if (!get(*cs[i], a, b, f.elem, f.count)) return false;
        }
        return true;
    }
    template <class T, size_t N>
    bool rec(const std::string& p, const Field (&fs)[N], T& out, const T* ref) {
        return rec(curs(p, fs), fs, out, ref);
    }
    bool u(const std::string& name, uint64_t& v, const uint64_t* ref, uint32_t w) {
        uint8_t b[8] = {};
        if (!get(name, b, nullptr, w, 1)) return false;
        v = load(b, w) + (ref ? *ref : 0);
        if (w < 8) v &= (uint64_t(1) << (8 * w)) - 1;
        return true;
    }
    size_t size(const std::string& name) {
        Cur& c = cur(name);
        return c.data ? c.data->size() : 0;
    }
    bool done() const {
        for (const auto& [k, c] : m_)
            if (c.data && c.pos != c.data->size()) return false;
        return true;
    }
    std::string missing;

    Cur& cur(const std::string& name) {
        Cur& c = m_[name];
        if (c.name.empty()) c.name = name;
        return c;
    }

private:
    bool fail(const std::string& name) {
        missing = name;
        return false;
    }
    std::map<std::string, Cur> m_;
};

bool decode_obs(Reader& r, const std::string& p, const Obs* ref, size_t grid_bytes, Obs& o) {
    uint64_t frame = 0, nu = 0, ne = 0;
    uint64_t rf = ref ? ref->frame : 0, ru = ref ? ref->units.size() : 0, re = ref ? ref->effects.size() : 0;
    if (!r.u(p + "f.frame", frame, ref ? &rf : nullptr, 4) || !r.u(p + "f.n_units", nu, ref ? &ru : nullptr, 2) ||
        !r.u(p + "f.n_effects", ne, ref ? &re : nullptr, 2))
        return false;
    o = Obs{};
    o.frame = static_cast<uint32_t>(frame);
    if (!r.rec(p + "f.", kState, o.state, ref ? &ref->state : nullptr)) return false;
    if (!r.rec(p + "f.", kScore, o.score, ref ? &ref->score : nullptr)) return false;
    o.killed.assign(UR_UNIT_TYPE_COUNT, 0);
    o.dead.assign(UR_UNIT_TYPE_COUNT, 0);
    bool kref = ref && ref->killed.size() == UR_UNIT_TYPE_COUNT && ref->dead.size() == UR_UNIT_TYPE_COUNT;
    if (!r.get(p + "k.killed_counts", reinterpret_cast<uint8_t*>(o.killed.data()), kref ? reinterpret_cast<const uint8_t*>(ref->killed.data()) : nullptr,
               2, UR_UNIT_TYPE_COUNT) ||
        !r.get(p + "k.dead_counts", reinterpret_cast<uint8_t*>(o.dead.data()), kref ? reinterpret_cast<const uint8_t*>(ref->dead.data()) : nullptr, 2,
               UR_UNIT_TYPE_COUNT))
        return false;
    if (!r.bits(p + "g.vis", o.vis, grid_bytes, ref ? &ref->vis : nullptr) ||
        !r.bits(p + "g.explored", o.explored, grid_bytes, ref ? &ref->explored : nullptr) ||
        !r.bits(p + "g.creep", o.creep, grid_bytes, ref ? &ref->creep : nullptr))
        return false;
    o.units.resize(nu);
    uint64_t prev = 0;
    size_t j = 0;
    Reader::Curs uc = r.curs(p + "u.", kUnit), xc = r.curs(p + "x.", kEffect);
    Reader::Cur& idc = r.cur(p + "u.id");
    for (UrUnitRec& u : o.units) {
        uint8_t ib[4];
        if (!r.get(idc, ib, nullptr, 4, 1)) return false;
        uint32_t d;
        std::memcpy(&d, ib, 4);
        uint64_t id = (prev + d) & 0xFFFFFFFFull;
        prev = id;
        u.id = static_cast<uint32_t>(id);
        const UrUnitRec* ru2 = nullptr;
        if (ref) {
            while (j < ref->units.size() && ref->units[j].id < u.id) ++j;
            if (j < ref->units.size() && ref->units[j].id == u.id) ru2 = &ref->units[j];
        }
        if (!r.rec(uc, kUnit, u, ru2)) return false;
    }
    o.effects.resize(ne);
    for (UrEffectRec& e : o.effects)
        if (!r.rec(xc, kEffect, e, static_cast<const UrEffectRec*>(nullptr))) return false;
    if (!r.rec(p + "p.", kState, o.priv, ref ? &ref->priv : nullptr)) return false;
    uint64_t nc = 0, nq = 0, rc = ref ? ref->completed.size() : 0, rq = ref ? ref->producing.size() : 0;
    if (!r.u(p + "p.n_completed", nc, ref ? &rc : nullptr, 2) || !r.u(p + "p.n_in_production", nq, ref ? &rq : nullptr, 2)) return false;
    o.completed.resize(nc);
    o.producing.resize(nq);
    Reader::Curs cc = r.curs(p + "p.c.", kTypeCount), qc = r.curs(p + "p.q.", kTypeCount);
    for (UrTypeCountRec& t : o.completed)
        if (!r.rec(cc, kTypeCount, t, static_cast<const UrTypeCountRec*>(nullptr))) return false;
    for (UrTypeCountRec& t : o.producing)
        if (!r.rec(qc, kTypeCount, t, static_cast<const UrTypeCountRec*>(nullptr))) return false;
    return true;
}

void append(std::vector<uint8_t>& out, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

void append_u32(std::vector<uint8_t>& out, uint64_t v) {
    uint32_t x = static_cast<uint32_t>(v);
    append(out, &x, 4);
}

template <class T>
bool take(const uint8_t*& p, const uint8_t* end, T* dst, size_t n) {
    size_t b = sizeof(T) * n;
    if (size_t(end - p) < b) return false;
    if (b) std::memcpy(dst, p, b);
    p += b;
    return true;
}

}

void normalize(Obs& o) {
    std::memset(o.state.reserved, 0, sizeof o.state.reserved);
    std::memset(o.priv.reserved, 0, sizeof o.priv.reserved);
    for (UrUnitRec& u : o.units) {
        u.reserved = 0;
        u.reserved2 = 0;
        u.reserved3 = 0;
    }
    for (UrEffectRec& e : o.effects) {
        e.reserved = 0;
        std::memset(e.reserved2, 0, sizeof e.reserved2);
    }
    std::stable_sort(o.units.begin(), o.units.end(), [](const UrUnitRec& a, const UrUnitRec& b) { return a.id < b.id; });
    o.killed.resize(UR_UNIT_TYPE_COUNT, 0);
    o.dead.resize(UR_UNIT_TYPE_COUNT, 0);
}

void canonical(const Obs& o, std::vector<uint8_t>& out) {
    append_u32(out, o.frame);
    append_u32(out, o.units.size());
    append_u32(out, o.effects.size());
    append_u32(out, o.completed.size());
    append_u32(out, o.producing.size());
    append_u32(out, o.vis.size());
    append(out, &o.state, sizeof o.state);
    append(out, &o.score, sizeof o.score);
    append(out, o.killed.data(), 2 * o.killed.size());
    append(out, o.dead.data(), 2 * o.dead.size());
    append(out, o.units.data(), sizeof(UrUnitRec) * o.units.size());
    append(out, o.effects.data(), sizeof(UrEffectRec) * o.effects.size());
    append(out, o.vis.data(), o.vis.size());
    append(out, o.explored.data(), o.explored.size());
    append(out, o.creep.data(), o.creep.size());
    append(out, &o.priv, sizeof o.priv);
    append(out, o.completed.data(), sizeof(UrTypeCountRec) * o.completed.size());
    append(out, o.producing.data(), sizeof(UrTypeCountRec) * o.producing.size());
}

bool parse_canonical(const uint8_t* p, size_t n, Obs& o, size_t* used) {
    const uint8_t* s = p;
    const uint8_t* end = p + n;
    uint32_t h[6];
    if (!take(p, end, h, 6)) return false;
    uint64_t need = sizeof o.state + sizeof o.score + 4ull * UR_UNIT_TYPE_COUNT + sizeof(UrUnitRec) * uint64_t(h[1]) +
                    sizeof(UrEffectRec) * uint64_t(h[2]) + sizeof(UrTypeCountRec) * (uint64_t(h[3]) + h[4]) + 3ull * h[5] + sizeof o.priv;
    if (need > uint64_t(end - p)) return false;
    o = Obs{};
    o.frame = h[0];
    o.units.resize(h[1]);
    o.effects.resize(h[2]);
    o.completed.resize(h[3]);
    o.producing.resize(h[4]);
    o.vis.resize(h[5]);
    o.explored.resize(h[5]);
    o.creep.resize(h[5]);
    o.killed.resize(UR_UNIT_TYPE_COUNT);
    o.dead.resize(UR_UNIT_TYPE_COUNT);
    bool ok = take(p, end, &o.state, 1) && take(p, end, &o.score, 1) && take(p, end, o.killed.data(), o.killed.size()) &&
              take(p, end, o.dead.data(), o.dead.size()) && take(p, end, o.units.data(), o.units.size()) &&
              take(p, end, o.effects.data(), o.effects.size()) && take(p, end, o.vis.data(), o.vis.size()) &&
              take(p, end, o.explored.data(), o.explored.size()) && take(p, end, o.creep.data(), o.creep.size()) &&
              take(p, end, &o.priv, 1) && take(p, end, o.completed.data(), o.completed.size()) &&
              take(p, end, o.producing.data(), o.producing.size());
    if (used) *used = size_t(p - s);
    return ok;
}

std::vector<uint8_t>& Columns::col(const std::string& name) {
    auto it = idx_.find(name);
    if (it != idx_.end()) return cols_[it->second].data;
    idx_[name] = cols_.size();
    cols_.push_back(Column{name, {}});
    return cols_.back().data;
}

void Columns::clear() {
    cols_.clear();
    idx_.clear();
}

std::vector<uint8_t> pack(const std::vector<Column>& cols, int level) {
    std::vector<uint8_t> head, body;
    uint32_t magic = kMagic;
    uint16_t version = kFormatVersion, n = static_cast<uint16_t>(cols.size());
    append(head, &magic, 4);
    append(head, &version, 2);
    append(head, &n, 2);
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_contentSizeFlag, 1);
    std::vector<uint8_t> tmp;
    for (const Column& c : cols) {
        uint8_t nl = static_cast<uint8_t>(c.name.size());
        uint64_t raw = c.data.size(), comp = 0;
        if (raw) {
            tmp.resize(ZSTD_compressBound(raw));
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
            size_t r = ZSTD_compress2(cctx, tmp.data(), tmp.size(), c.data.data(), raw);
            if (ZSTD_isError(r)) {
                ZSTD_freeCCtx(cctx);
                return {};
            }
            comp = r;
            append(body, tmp.data(), r);
        }
        append(head, &nl, 1);
        append(head, c.name.data(), nl);
        append(head, &raw, 8);
        append(head, &comp, 8);
    }
    ZSTD_freeCCtx(cctx);
    head.insert(head.end(), body.begin(), body.end());
    return head;
}

bool unpack(const uint8_t* p, size_t n, std::vector<Column>& cols, std::string* err) {
    auto fail = [&](const std::string& e) {
        if (err) *err = e;
        return false;
    };
    const uint8_t* end = p + n;
    uint32_t magic;
    uint16_t version, nc;
    if (!take(p, end, &magic, 1) || !take(p, end, &version, 1) || !take(p, end, &nc, 1)) return fail("short header");
    if (magic != kMagic) return fail("bad magic");
    if (version != kFormatVersion) return fail("format version " + std::to_string(version));
    cols.assign(nc, Column{});
    std::vector<uint64_t> comp(nc), raws(nc);
    for (uint16_t i = 0; i < nc; ++i) {
        uint8_t nl;
        if (!take(p, end, &nl, 1) || size_t(end - p) < nl) return fail("short column table");
        cols[i].name.assign(reinterpret_cast<const char*>(p), nl);
        p += nl;
        uint64_t raw;
        if (!take(p, end, &raw, 1) || !take(p, end, &comp[i], 1)) return fail("short column table");
        raws[i] = raw;
    }
    for (uint16_t i = 0; i < nc; ++i) {
        if (uint64_t(end - p) < comp[i]) return fail("short column " + cols[i].name);
        if (comp[i]) {
            unsigned long long fs = ZSTD_getFrameContentSize(p, comp[i]);
            if (fs != raws[i]) return fail("column " + cols[i].name + ": frame content size differs from table");
            cols[i].data.resize(raws[i]);
            size_t r = ZSTD_decompress(cols[i].data.data(), cols[i].data.size(), p, comp[i]);
            if (ZSTD_isError(r) || r != cols[i].data.size()) return fail("column " + cols[i].name + ": " + ZSTD_getErrorName(r));
        } else if (raws[i]) {
            return fail("column " + cols[i].name + " has no data");
        }
        p += comp[i];
    }
    if (p != end) return fail("trailing bytes");
    return true;
}

void encode_obs(Columns& c, const std::string& p, const Obs& o, const Obs* ref) {
    uint64_t rf = ref ? ref->frame : 0, ru = ref ? ref->units.size() : 0, re = ref ? ref->effects.size() : 0;
    put_u(c.col(p + "f.frame"), o.frame, ref ? &rf : nullptr, 4);
    put_u(c.col(p + "f.n_units"), o.units.size(), ref ? &ru : nullptr, 2);
    put_u(c.col(p + "f.n_effects"), o.effects.size(), ref ? &re : nullptr, 2);
    put_rec(outs(c, p + "f.", kState), kState, o.state, ref ? &ref->state : nullptr);
    put_rec(outs(c, p + "f.", kScore), kScore, o.score, ref ? &ref->score : nullptr);
    bool kref = ref && ref->killed.size() == o.killed.size() && ref->dead.size() == o.dead.size();
    put(c.col(p + "k.killed_counts"), reinterpret_cast<const uint8_t*>(o.killed.data()),
        kref ? reinterpret_cast<const uint8_t*>(ref->killed.data()) : nullptr, 2, static_cast<uint32_t>(o.killed.size()));
    put(c.col(p + "k.dead_counts"), reinterpret_cast<const uint8_t*>(o.dead.data()),
        kref ? reinterpret_cast<const uint8_t*>(ref->dead.data()) : nullptr, 2, static_cast<uint32_t>(o.dead.size()));
    put_bits(c.col(p + "g.vis"), o.vis, ref ? &ref->vis : nullptr);
    put_bits(c.col(p + "g.explored"), o.explored, ref ? &ref->explored : nullptr);
    put_bits(c.col(p + "g.creep"), o.creep, ref ? &ref->creep : nullptr);
    std::vector<uint8_t>& idc = c.col(p + "u.id");
    Outs uo = outs(c, p + "u.", kUnit), xo = outs(c, p + "x.", kEffect);
    uint64_t prev = 0;
    size_t j = 0;
    for (const UrUnitRec& u : o.units) {
        put_u(idc, u.id, &prev, 4);
        prev = u.id;
        const UrUnitRec* ru2 = nullptr;
        if (ref) {
            while (j < ref->units.size() && ref->units[j].id < u.id) ++j;
            if (j < ref->units.size() && ref->units[j].id == u.id) ru2 = &ref->units[j];
        }
        put_rec(uo, kUnit, u, ru2);
    }
    for (const UrEffectRec& e : o.effects) put_rec(xo, kEffect, e, static_cast<const UrEffectRec*>(nullptr));
    put_rec(outs(c, p + "p.", kState), kState, o.priv, ref ? &ref->priv : nullptr);
    uint64_t rc = ref ? ref->completed.size() : 0, rq = ref ? ref->producing.size() : 0;
    put_u(c.col(p + "p.n_completed"), o.completed.size(), ref ? &rc : nullptr, 2);
    put_u(c.col(p + "p.n_in_production"), o.producing.size(), ref ? &rq : nullptr, 2);
    Outs co = outs(c, p + "p.c.", kTypeCount), qo = outs(c, p + "p.q.", kTypeCount);
    for (const UrTypeCountRec& t : o.completed) put_rec(co, kTypeCount, t, static_cast<const UrTypeCountRec*>(nullptr));
    for (const UrTypeCountRec& t : o.producing) put_rec(qo, kTypeCount, t, static_cast<const UrTypeCountRec*>(nullptr));
}

std::string PerspectiveEncoder::push(const Obs& self, const Obs& opp) {
    const Obs* v[2] = {&self, &opp};
    uint32_t f = self.frame;
    if (opp.frame != f) return "views at different frames";
    if (f % 2 != 1) return "even frame " + std::to_string(f);
    if (last_frame_ == 0 ? f != 1 : f != last_frame_ + 2) return "frame " + std::to_string(f) + " after " + std::to_string(last_frame_);
    for (const Obs* o : v)
        if (o->vis.size() != o->explored.size() || o->vis.size() != o->creep.size() || o->killed.size() != UR_UNIT_TYPE_COUNT ||
            o->dead.size() != UR_UNIT_TYPE_COUNT)
            return "bad observation sizes";
    last_frame_ = f;
    static const std::string pre[2] = {"s.", "o."};
    if ((f - 1) % kStepFrames == 0) {
        uint32_t step = (f - 1) / kStepFrames;
        if (in_bundle_ && step % kBundleSteps == 0) flush();
        bool first = !in_bundle_;
        if (first) {
            in_bundle_ = true;
            bundle_first_ = step;
        }
        for (int i = 0; i < 2; ++i) {
            if (encode_) encode_obs(grid_, pre[i], *v[i], first ? nullptr : &last_grid_[i]);
            last_grid_[i] = *v[i];
            prev_[i] = *v[i];
        }
        steps_ = step + 1;
    } else {
        for (int i = 0; i < 2; ++i) {
            if (encode_) encode_obs(mid_, pre[i], *v[i], &prev_[i]);
            prev_[i] = *v[i];
        }
    }
    return "";
}

void PerspectiveEncoder::flush() {
    if (!in_bundle_) return;
    Bundle b;
    b.first_step = bundle_first_;
    b.n_steps = steps_ - bundle_first_;
    if (encode_) {
        b.grid = pack(grid_.all(), level_);
        b.mid = pack(mid_.all(), level_);
    }
    grid_.clear();
    mid_.clear();
    in_bundle_ = false;
    ready.push_back(std::move(b));
}

void PerspectiveEncoder::finish() { flush(); }

bool decode_bundle(const uint8_t* grid, size_t gn, const uint8_t* mid, size_t mn, std::vector<Obs> out[2], std::string* err) {
    std::vector<Column> gc, mc;
    if (!unpack(grid, gn, gc, err)) return false;
    if (mid && !unpack(mid, mn, mc, err)) return false;
    static const std::string pre[2] = {"s.", "o."};
    Reader gr(gc), mr(mc);
    for (int v = 0; v < 2; ++v) {
        out[v].clear();
        size_t ng = gr.size(pre[v] + "f.frame") / 4, nm = mid ? mr.size(pre[v] + "f.frame") / 4 : 0;
        size_t gb = ng ? gr.size(pre[v] + "g.vis") / ng : 0, mb = nm ? mr.size(pre[v] + "g.vis") / nm : 0;
        std::vector<Obs> g(ng), m(nm);
        for (size_t i = 0; i < ng; ++i)
            if (!decode_obs(gr, pre[v], i ? &g[i - 1] : nullptr, gb, g[i])) {
                if (err) *err = "grid column " + gr.missing;
                return false;
            }
        size_t j = 0;
        for (size_t i = 0; i < ng && j < nm; ++i)
            for (int k = 0; k < 2 && j < nm; ++k, ++j)
                if (!decode_obs(mr, pre[v], k == 0 ? &g[i] : &m[j - 1], mb, m[j])) {
                    if (err) *err = "mid column " + mr.missing;
                    return false;
                }
        if (j != nm) {
            if (err) *err = "mid observations without grid step";
            return false;
        }
        size_t a = 0, b = 0;
        out[v].reserve(ng + nm);
        while (a < ng || b < nm) {
            if (b >= nm || (a < ng && g[a].frame < m[b].frame)) out[v].push_back(std::move(g[a++]));
            else out[v].push_back(std::move(m[b++]));
        }
    }
    if (!gr.done() || (mid && !mr.done())) {
        if (err) *err = "unread column bytes";
        return false;
    }
    return true;
}

}
