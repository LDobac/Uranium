#include "uranium/pkware.h"

#include <array>
#include <cstdint>

namespace {

constexpr int kMaxBits = 13;
constexpr int kEndLength = 519;

struct Huffman {
    std::array<int16_t, kMaxBits + 1> count{};
    std::array<int16_t, 256> symbol{};
};

template <size_t N>
Huffman build(const uint8_t (&packed)[N]) {
    std::array<uint8_t, 256> len{};
    int n = 0;
    for (uint8_t b : packed)
        for (int r = (b >> 4) + 1; r > 0; --r) len[n++] = b & 15;
    Huffman h;
    for (int s = 0; s < n; ++s) h.count[len[s]]++;
    std::array<int16_t, kMaxBits + 2> offs{};
    for (int l = 1; l <= kMaxBits; ++l) offs[l + 1] = static_cast<int16_t>(offs[l] + h.count[l]);
    for (int s = 0; s < n; ++s)
        if (len[s] != 0) h.symbol[offs[len[s]]++] = static_cast<int16_t>(s);
    return h;
}

constexpr uint8_t kLitPacked[] = {
    11, 124, 8, 7, 28, 7, 188, 13, 76, 4, 10, 8, 12, 10, 12, 10, 8, 23, 8, 9, 7, 6, 7, 8, 7, 6, 55, 8, 23, 24, 12, 11,
    7, 9, 11, 12, 6, 7, 22, 5, 7, 24, 6, 11, 9, 6, 7, 22, 7, 11, 38, 7, 9, 8, 25, 11, 8, 11, 9, 12, 8, 12, 5, 38,
    5, 38, 5, 11, 7, 5, 6, 21, 6, 10, 53, 8, 7, 24, 10, 27, 44, 253, 253, 253, 252, 252, 252, 13, 12, 45, 12, 45, 12, 61,
    12, 45, 44, 173};
constexpr uint8_t kLenPacked[] = {2, 35, 36, 53, 38, 23};
constexpr uint8_t kDistPacked[] = {2, 20, 53, 230, 247, 151, 248};
constexpr int16_t kLenBase[16] = {3, 2, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 40, 72, 136, 264};
constexpr uint8_t kLenExtra[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8};

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    uint32_t buf = 0;
    int have = 0;
    bool fail = false;

    uint32_t bits(int need) {
        while (have < need) {
            if (p == end) {
                fail = true;
                return 0;
            }
            buf |= static_cast<uint32_t>(*p++) << have;
            have += 8;
        }
        uint32_t v = buf & ((1u << need) - 1u);
        buf >>= need;
        have -= need;
        return v;
    }
};

int decode(Reader& r, const Huffman& h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
        code |= static_cast<int>(r.bits(1) ^ 1u);
        if (r.fail) return UR_PKWARE_ERR_INPUT_END;
        int count = h.count[len];
        if (code - first < count) return h.symbol[index + (code - first)];
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    return UR_PKWARE_ERR_CODE;
}

}

extern "C" UR_API int64_t ur_pkware_explode(void* dst, uint64_t dst_cap, const void* src, uint64_t src_size) {
    static const Huffman lit = build(kLitPacked);
    static const Huffman len = build(kLenPacked);
    static const Huffman dist = build(kDistPacked);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(dst);
    if (src_size < 2) return UR_PKWARE_ERR_INPUT_END;
    int coded = s[0];
    int dict = s[1];
    if (coded > 1 || dict < 4 || dict > 6) return UR_PKWARE_ERR_HEADER;
    Reader r{s + 2, s + src_size};
    uint64_t out = 0;
    for (;;) {
        uint32_t is_match = r.bits(1);
        if (r.fail) return UR_PKWARE_ERR_INPUT_END;
        if (is_match) {
            int sym = decode(r, len);
            if (sym < 0) return sym;
            int n = kLenBase[sym] + static_cast<int>(r.bits(kLenExtra[sym]));
            if (r.fail) return UR_PKWARE_ERR_INPUT_END;
            if (n == kEndLength) break;
            int dsym = decode(r, dist);
            if (dsym < 0) return dsym;
            int dbits = n == 2 ? 2 : dict;
            uint64_t back = (static_cast<uint64_t>(dsym) << dbits) + r.bits(dbits) + 1;
            if (r.fail) return UR_PKWARE_ERR_INPUT_END;
            if (back > out) return UR_PKWARE_ERR_DISTANCE;
            if (static_cast<uint64_t>(n) > dst_cap - out) return UR_PKWARE_ERR_OUTPUT_FULL;
            for (int i = 0; i < n; ++i) d[out + i] = d[out + i - back];
            out += static_cast<uint64_t>(n);
        } else {
            int sym = coded ? decode(r, lit) : static_cast<int>(r.bits(8));
            if (sym < 0) return sym;
            if (r.fail) return UR_PKWARE_ERR_INPUT_END;
            if (out >= dst_cap) return UR_PKWARE_ERR_OUTPUT_FULL;
            d[out++] = static_cast<uint8_t>(sym);
        }
    }
    return static_cast<int64_t>(out);
}
