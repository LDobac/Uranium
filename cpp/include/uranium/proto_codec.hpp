#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "uranium/proto.h"

namespace ur {

struct MsgSchema {
    uint32_t kind;
    uint32_t body;
    uint32_t n_arrays;
    uint32_t min_rec[8];
};

const MsgSchema* msg_schema(uint32_t kind);

inline UrArray* msg_arrays(void* body, const MsgSchema& s) {
    return reinterpret_cast<UrArray*>(static_cast<uint8_t*>(body) + s.body - 16u * s.n_arrays);
}

class MsgBuilder {
public:
    void begin(uint32_t kind) {
        schema_ = msg_schema(kind);
        buf_.assign(schema_->body, 0);
        next_ = 0;
        ur_msg_header_init(reinterpret_cast<UrMsgHeader*>(buf_.data()), kind, 0);
    }

    template <class T>
    T* body() {
        return reinterpret_cast<T*>(buf_.data());
    }

    void array(const void* data, uint32_t n, uint32_t rec_size) {
        size_t off = (buf_.size() + 7) & ~size_t(7);
        size_t bytes = static_cast<size_t>(n) * rec_size;
        buf_.resize(off + bytes, 0);
        if (bytes) std::memcpy(buf_.data() + off, data, bytes);
        UrArray* a = msg_arrays(buf_.data(), *schema_) + next_++;
        a->off = static_cast<uint32_t>(off);
        a->n = n;
        a->rec_size = rec_size;
        a->reserved = 0;
    }

    template <class T>
    void array(const std::vector<T>& v) {
        array(v.data(), static_cast<uint32_t>(v.size()), static_cast<uint32_t>(sizeof(T)));
    }

    const std::vector<uint8_t>& finish() {
        while (next_ < schema_->n_arrays) array(nullptr, 0, schema_->min_rec[next_]);
        reinterpret_cast<UrMsgHeader*>(buf_.data())->size = static_cast<uint32_t>(buf_.size());
        return buf_;
    }

private:
    const MsgSchema* schema_ = nullptr;
    std::vector<uint8_t> buf_;
    uint32_t next_ = 0;
};

inline void pack_bits(const uint8_t* bytes, size_t n, std::vector<uint8_t>& out) {
    out.assign((n + 7) / 8, 0);
    for (size_t i = 0; i < n; ++i)
        if (bytes[i]) out[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
}

}
