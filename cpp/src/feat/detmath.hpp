#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ur::feat::detmath {

inline double ln(double x) {
    if (!(x > 0)) return x == 0 ? -HUGE_VAL : NAN;
    uint64_t b;
    std::memcpy(&b, &x, 8);
    int e = static_cast<int>((b >> 52) & 0x7FF);
    if (e == 0) return NAN;
    e -= 1023;
    b = (b & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
    double m;
    std::memcpy(&m, &b, 8);
    if (m > 1.4142135623730951) {
        m *= 0.5;
        e += 1;
    }
    double s = (m - 1.0) / (m + 1.0);
    double s2 = s * s;
    double p = 1.0 / 25.0;
    p = p * s2 + 1.0 / 23.0;
    p = p * s2 + 1.0 / 21.0;
    p = p * s2 + 1.0 / 19.0;
    p = p * s2 + 1.0 / 17.0;
    p = p * s2 + 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    p = p * s2 + 1.0;
    double lm = 2.0 * s * p;
    const double ln2_hi = 6.93147180369123816490e-01;
    const double ln2_lo = 1.90821492927058770002e-10;
    return static_cast<double>(e) * ln2_hi + (lm + static_cast<double>(e) * ln2_lo);
}

inline float ln1pf(double v) { return static_cast<float>(ln(1.0 + v)); }

inline double sin_pi(double t) {
    double r = t - 2.0 * std::floor(t * 0.5 + 0.5);
    if (r > 0.5) r = 1.0 - r;
    else if (r < -0.5) r = -1.0 - r;
    const double pi = 3.14159265358979311600e+00;
    double x = pi * r;
    double x2 = x * x;
    double p = -1.0 / 51090942171709440000.0;
    p = p * x2 + 1.0 / 121645100408832000.0;
    p = p * x2 - 1.0 / 355687428096000.0;
    p = p * x2 + 1.0 / 1307674368000.0;
    p = p * x2 - 1.0 / 6227020800.0;
    p = p * x2 + 1.0 / 39916800.0;
    p = p * x2 - 1.0 / 362880.0;
    p = p * x2 + 1.0 / 5040.0;
    p = p * x2 - 1.0 / 120.0;
    p = p * x2 + 1.0 / 6.0;
    return x - x * x2 * p;
}

inline double cos_pi(double t) { return sin_pi(t + 0.5); }

}
