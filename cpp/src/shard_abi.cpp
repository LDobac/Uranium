#include <algorithm>
#include <cstring>
#include <exception>
#include <string>

#include "uranium/shard.h"
#include "uranium/shard.hpp"

namespace {

thread_local std::string g_err;

int32_t fail(int32_t code, const std::string& e) {
    g_err = e;
    return code;
}

int64_t copy_out(const std::vector<uint8_t>& v, void* out, uint64_t cap) {
    if (!out) return static_cast<int64_t>(v.size());
    if (cap < v.size()) return fail(UR_SHARD_ERR_CAP, "buffer too small");
    if (!v.empty()) std::memcpy(out, v.data(), v.size());
    return static_cast<int64_t>(v.size());
}

template <class F>
auto guard(F f) -> decltype(f()) {
    try {
        return f();
    } catch (const std::exception& e) {
        return fail(UR_SHARD_ERR_INTERNAL, e.what());
    } catch (...) {
        return fail(UR_SHARD_ERR_INTERNAL, "unknown exception");
    }
}

struct Unpacked {
    std::vector<ur::shard::Column> cols;
};

struct Decoded {
    std::vector<uint8_t> canon[2];
    uint32_t n[2] = {0, 0};
};

}

extern "C" {

UR_API int32_t ur_shard_last_error(char* out, uint64_t cap) {
    if (!out || cap == 0) return static_cast<int32_t>(g_err.size());
    size_t n = std::min<size_t>(g_err.size(), static_cast<size_t>(cap - 1));
    std::memcpy(out, g_err.data(), n);
    out[n] = 0;
    return static_cast<int32_t>(n);
}

UR_API int64_t ur_shard_pack(const char* const* names, const void* const* data, const uint64_t* sizes, uint32_t n, int32_t level, void* out,
                             uint64_t cap) {
    return guard([&]() -> int64_t {
        if (n > 0xFFFF || (n && (!names || !data || !sizes))) return fail(UR_SHARD_ERR_ARG, "bad arguments");
        std::vector<ur::shard::Column> cols(n);
        for (uint32_t i = 0; i < n; ++i) {
            cols[i].name = names[i];
            if (cols[i].name.size() > 255) return fail(UR_SHARD_ERR_ARG, "column name too long");
            const uint8_t* p = static_cast<const uint8_t*>(data[i]);
            if (sizes[i]) cols[i].data.assign(p, p + sizes[i]);
        }
        std::vector<uint8_t> b = ur::shard::pack(cols, level);
        if (b.empty()) return fail(UR_SHARD_ERR_INPUT, "compression failed");
        return copy_out(b, out, cap);
    });
}

UR_API int32_t ur_shard_unpack_open(const void* blob, uint64_t n, void** out) {
    return guard([&]() -> int32_t {
        if (!out || (!blob && n)) return fail(UR_SHARD_ERR_ARG, "bad arguments");
        auto* u = new Unpacked;
        std::string e;
        if (!ur::shard::unpack(static_cast<const uint8_t*>(blob), n, u->cols, &e)) {
            delete u;
            return fail(UR_SHARD_ERR_FORMAT, e);
        }
        *out = u;
        return 0;
    });
}

UR_API int32_t ur_shard_unpack_count(void* h) {
    if (!h) return fail(UR_SHARD_ERR_ARG, "no handle");
    return static_cast<int32_t>(static_cast<Unpacked*>(h)->cols.size());
}

UR_API int64_t ur_shard_unpack_col(void* h, uint32_t index, char* name, uint64_t name_cap, void* out, uint64_t cap) {
    return guard([&]() -> int64_t {
        auto* u = static_cast<Unpacked*>(h);
        if (!u || index >= u->cols.size()) return fail(UR_SHARD_ERR_ARG, "column index");
        const ur::shard::Column& c = u->cols[index];
        if (name && name_cap) {
            size_t k = std::min<size_t>(c.name.size(), static_cast<size_t>(name_cap - 1));
            std::memcpy(name, c.name.data(), k);
            name[k] = 0;
        }
        return copy_out(c.data, out, cap);
    });
}

UR_API void ur_shard_unpack_free(void* h) { delete static_cast<Unpacked*>(h); }

UR_API void* ur_shard_enc_new(int32_t level) {
    try {
        return new ur::shard::PerspectiveEncoder(level, true);
    } catch (...) {
        fail(UR_SHARD_ERR_INTERNAL, "allocation failed");
        return nullptr;
    }
}

UR_API int32_t ur_shard_enc_push(void* enc, const void* self_obs, uint64_t self_len, const void* opp_obs, uint64_t opp_len) {
    return guard([&]() -> int32_t {
        if (!enc) return fail(UR_SHARD_ERR_ARG, "no encoder");
        ur::shard::Obs o[2];
        const void* p[2] = {self_obs, opp_obs};
        uint64_t n[2] = {self_len, opp_len};
        for (int i = 0; i < 2; ++i) {
            size_t used = 0;
            if (!p[i] || !ur::shard::parse_canonical(static_cast<const uint8_t*>(p[i]), n[i], o[i], &used) || used != n[i])
                return fail(UR_SHARD_ERR_INPUT, "bad observation bytes");
            ur::shard::normalize(o[i]);
        }
        std::string e = static_cast<ur::shard::PerspectiveEncoder*>(enc)->push(o[0], o[1]);
        if (!e.empty()) return fail(UR_SHARD_ERR_INPUT, e);
        return 0;
    });
}

UR_API int32_t ur_shard_enc_finish(void* enc) {
    return guard([&]() -> int32_t {
        if (!enc) return fail(UR_SHARD_ERR_ARG, "no encoder");
        static_cast<ur::shard::PerspectiveEncoder*>(enc)->finish();
        return 0;
    });
}

UR_API uint32_t ur_shard_enc_bundles(void* enc) {
    return enc ? static_cast<uint32_t>(static_cast<ur::shard::PerspectiveEncoder*>(enc)->ready.size()) : 0;
}

UR_API int32_t ur_shard_enc_bundle_steps(void* enc, uint32_t index, uint32_t* first_step, uint32_t* n_steps) {
    auto* e = static_cast<ur::shard::PerspectiveEncoder*>(enc);
    if (!e || index >= e->ready.size()) return fail(UR_SHARD_ERR_ARG, "bundle index");
    if (first_step) *first_step = e->ready[index].first_step;
    if (n_steps) *n_steps = e->ready[index].n_steps;
    return 0;
}

UR_API int64_t ur_shard_enc_bundle(void* enc, uint32_t index, uint32_t kind, void* out, uint64_t cap) {
    return guard([&]() -> int64_t {
        auto* e = static_cast<ur::shard::PerspectiveEncoder*>(enc);
        if (!e || index >= e->ready.size() || kind > 1) return fail(UR_SHARD_ERR_ARG, "bundle index");
        return copy_out(kind == 0 ? e->ready[index].grid : e->ready[index].mid, out, cap);
    });
}

UR_API void ur_shard_enc_free(void* enc) { delete static_cast<ur::shard::PerspectiveEncoder*>(enc); }

UR_API int32_t ur_shard_dec_open(const void* grid, uint64_t grid_len, const void* mid, uint64_t mid_len, void** out) {
    return guard([&]() -> int32_t {
        if (!grid || !out) return fail(UR_SHARD_ERR_ARG, "bad arguments");
        std::vector<ur::shard::Obs> v[2];
        std::string e;
        if (!ur::shard::decode_bundle(static_cast<const uint8_t*>(grid), grid_len, static_cast<const uint8_t*>(mid), mid_len, v, &e))
            return fail(UR_SHARD_ERR_FORMAT, e);
        auto* d = new Decoded;
        for (int i = 0; i < 2; ++i) {
            for (const ur::shard::Obs& o : v[i]) ur::shard::canonical(o, d->canon[i]);
            d->n[i] = static_cast<uint32_t>(v[i].size());
        }
        *out = d;
        return 0;
    });
}

UR_API int64_t ur_shard_dec_view(void* h, uint32_t view, void* out, uint64_t cap, uint32_t* n_obs) {
    auto* d = static_cast<Decoded*>(h);
    if (!d || view > 1) return fail(UR_SHARD_ERR_ARG, "bad arguments");
    if (n_obs) *n_obs = d->n[view];
    return copy_out(d->canon[view], out, cap);
}

UR_API void ur_shard_dec_free(void* h) { delete static_cast<Decoded*>(h); }

}
