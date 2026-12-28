#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#define TENSOR_CORE
#include <cuda_bf16.h>
#include <mma.h>
#endif

namespace {

constexpr int D = 512;
constexpr int H = 8;
constexpr int DH = D / H;
constexpr int F = 4 * D;
constexpr int MAX_SLOTS = 64;
constexpr int W = 32;
constexpr int NW = 8;
constexpr int WG = W * NW;
constexpr int WIDE = 32;
constexpr int NV = 16;
constexpr int ROW_NP = 8;
constexpr int ROW_RT = 2;
constexpr int ROW_MAX = 2;
constexpr float EPS = 1e-5f;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define LANE
constexpr int RT_MAX = 16;
__device__ __forceinline__ float lane(float v, int j) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), j)); }
#else
constexpr int RT_MAX = 8;
#endif

enum Out { QKV, ATTN_OUT, FFN_IN, FFN_OUT, LOGITS };

__global__ void __launch_bounds__(WG) transpose_kernel(const float* __restrict__ w, float* __restrict__ out, int O, int I) {
  __shared__ float tile[W][W];
  const int o0 = blockIdx.x * W, i0 = blockIdx.y * W;
#pragma unroll
  for (int t = threadIdx.x; t < W * W; t += WG) tile[t / W][t % W] = w[(size_t)(o0 + t / W) * I + i0 + t % W];
  __syncthreads();
#pragma unroll
  for (int t = threadIdx.x; t < W * W; t += WG) out[(size_t)(i0 + t / W) * O + o0 + t % W] = tile[t % W][t / W];
}

template <Out KIND>
__device__ __forceinline__ void put(float y, int rw, int o, int O, const float* res, const float* add, float* out, float* kc, float* vc, int t, int slots) {
  if (KIND == QKV) {
    const int h = (o % D) / DH, d = o % DH;
    if (o < D) out[(size_t)rw * D + o] = y;
    else if (o < 2 * D) kc[(((size_t)rw * H + h) * DH + d) * slots + t] = y;
    else vc[(((size_t)rw * H + h) * slots + t) * DH + d] = y;
  } else if (KIND == ATTN_OUT) {
    y += res[(size_t)rw * D + o];
    if (add) y += add[(size_t)rw * D + o];
    out[(size_t)rw * D + o] = y;
  } else if (KIND == FFN_IN) {
    out[(size_t)rw * F + o] = 0.5f * y * (1.f + erff(y * 0.70710678118654752440f));
  } else if (KIND == FFN_OUT) {
    out[(size_t)rw * D + o] = y + res[(size_t)rw * D + o];
  } else {
    out[(size_t)rw * O + o] = y;
  }
}

template <int NP, int I, bool NORM, Out KIND, int RT>
__global__ void __launch_bounds__(NP * W) linear_kernel(const float* __restrict__ x, const float* __restrict__ w, int stride, const float* __restrict__ b, int O,
                                                       const float* __restrict__ lw, const float* __restrict__ lb, const float* __restrict__ res,
                                                       const float* __restrict__ add, float* __restrict__ out, float* __restrict__ kc, float* __restrict__ vc,
                                                       int R, int t, int slots) {
  constexpr int IC = I / NP;
  __shared__ float4 xs[NP][W][RT / 4];
  float(*part)[RT][W] = reinterpret_cast<float(*)[RT][W]>(xs);
  __shared__ float mean[RT];
  __shared__ float inv[RT];
  const int wi = threadIdx.x / W, l = threadIdx.x % W;
  const int o = blockIdx.x * W + l, r0 = blockIdx.y * RT, rn = min(RT, R - r0);
  const bool col = o < O;
  if (NORM) {
    constexpr int HALF = (RT + NP - 1) / NP;
    float vals[HALF][I / W], m[HALF];
#pragma unroll
    for (int e = 0; e < HALF; ++e) {
      const int r = wi + e * NP;
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < I / W; ++k) {
        vals[e][k] = r < rn ? x[(size_t)(r0 + r) * I + k * W + l] : 0.f;
        s += vals[e][k];
      }
      part[wi][e][l] = s;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < HALF; ++e) {
      m[e] = 0.f;
#pragma unroll 8
      for (int k = 0; k < W; ++k) m[e] += part[wi][e][k];
      m[e] *= 1.f / I;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < HALF; ++e) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < I / W; ++k) s += (vals[e][k] - m[e]) * (vals[e][k] - m[e]);
      part[wi][e][l] = s;
    }
    __syncthreads();
    if (l == 0) {
#pragma unroll
      for (int e = 0; e < HALF; ++e) {
        const int r = wi + e * NP;
        if (r >= RT) continue;
        float v = 0.f;
#pragma unroll 8
        for (int k = 0; k < W; ++k) v += part[wi][e][k];
        mean[r] = m[e];
        inv[r] = 1.f / sqrtf(v * (1.f / I) + EPS);
      }
    }
    __syncthreads();
  }
  float acc[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) acc[r] = 0.f;
  for (int c = 0; c < IC; c += W) {
    const int i0 = wi * IC + c;
    const float gw = NORM ? lw[i0 + l] : 1.f, gb = NORM ? lb[i0 + l] : 0.f;
    float v[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      v[r] = r < rn ? x[(size_t)(r0 + r) * I + i0 + l] : 0.f;
      if (NORM) v[r] = (v[r] - mean[r]) * inv[r] * gw + gb;
    }
#ifdef LANE
    if constexpr (RT > 8) {
      const float* wp = w + (size_t)i0 * stride + min(o, O - 1);
#pragma unroll
      for (int j = 0; j < W; ++j) {
        const float a = wp[(size_t)j * stride];
#pragma unroll
        for (int r = 0; r < RT; ++r) acc[r] += lane(v[r], j) * a;
      }
      continue;
    }
#endif
#pragma unroll
    for (int r = 0; r < RT; r += 4) xs[wi][l][r / 4] = make_float4(v[r], v[r + 1], v[r + 2], v[r + 3]);
    __syncthreads();
    if (col) {
#pragma unroll 8
      for (int j = 0; j < W; ++j) {
        const float a = w[(size_t)(i0 + j) * stride + o];
#pragma unroll
        for (int r = 0; r < RT; r += 4) {
          const float4 q = xs[wi][j][r / 4];
          acc[r] += q.x * a;
          acc[r + 1] += q.y * a;
          acc[r + 2] += q.z * a;
          acc[r + 3] += q.w * a;
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) part[wi][r][l] = acc[r];
  __syncthreads();
  for (int r = wi; col && r < rn; r += NP) {
    const int rw = r0 + r;
    float y = 0.f;
#pragma unroll 8
    for (int p = 0; p < NP; ++p) y += part[p][r][l];
    y += b[o];
    put<KIND>(y, rw, o, O, res, add, out, kc, vc, t, slots);
  }
}

template <int I, bool NORM, Out KIND>
__global__ void __launch_bounds__(ROW_NP * W) row_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int O, const float* __restrict__ lw,
                                                    const float* __restrict__ lb, const float* __restrict__ res, const float* __restrict__ add, float* __restrict__ out,
                                                    float* __restrict__ kc, float* __restrict__ vc, int R, int t, int slots) {
  constexpr int NP = ROW_NP, RT = ROW_RT, TC = 512, TILE = RT * TC / 4, SUMS = NP * RT * W / 4, SIZE = TILE > SUMS ? TILE : SUMS;
  static_assert(I % TC == 0 && (!NORM || I == TC) && RT <= NP);
  __shared__ float4 buf[SIZE];
  __shared__ float stat[RT][2];
  float* part = reinterpret_cast<float*>(buf);
  const int id = threadIdx.x, wi = id / W, l = id % W, r0 = blockIdx.y * RT, rn = min(RT, R - r0), o = blockIdx.x * NP + wi;
  const float* xp = x + (size_t)r0 * I;
  if (NORM) {
    const bool on = wi < rn;
    const float* row = xp + (size_t)(on ? wi : 0) * I + l;
    float v[I / W], s = 0.f, m = 0.f;
#pragma unroll
    for (int k = 0; k < I / W; ++k) s += v[k] = row[k * W];
    part[id] = s;
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < W; ++k) m += part[wi * W + k];
    m *= 1.f / I;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int k = 0; k < I / W; ++k) s += (v[k] - m) * (v[k] - m);
    part[id] = s;
    __syncthreads();
    if (l == 0 && on) {
      s = 0.f;
#pragma unroll 8
      for (int k = 0; k < W; ++k) s += part[wi * W + k];
      stat[wi][0] = m;
      stat[wi][1] = 1.f / sqrtf(s * (1.f / I) + EPS);
    }
    __syncthreads();
  }
  float acc[RT] = {};
  const float* wp = w + (size_t)o * I + l * 4;
  for (int c = 0; c < I; c += TC) {
    for (int j = id; j < TILE; j += NP * W) {
      const int r = j / (TC / 4), k = j % (TC / 4);
      float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
      if (r < rn) {
        q = reinterpret_cast<const float4*>(xp + (size_t)r * I + c)[k];
        if (NORM) {
          const float4 g = reinterpret_cast<const float4*>(lw)[k], h = reinterpret_cast<const float4*>(lb)[k];
          const float m = stat[r][0], v = stat[r][1];
          q = make_float4((q.x - m) * v * g.x + h.x, (q.y - m) * v * g.y + h.y, (q.z - m) * v * g.z + h.z, (q.w - m) * v * g.w + h.w);
        }
      }
      buf[j] = q;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < TC; s += W * 4) {
      const float4 a = *reinterpret_cast<const float4*>(wp + c + s);
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const float4 q = buf[r * (TC / 4) + s / 4 + l];
        acc[r] = fmaf(q.w, a.w, fmaf(q.z, a.z, fmaf(q.y, a.y, fmaf(q.x, a.x, acc[r]))));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) part[(wi * RT + r) * W + l] = acc[r];
  __syncthreads();
  if (l < rn) {
    const float* s = part + (wi * RT + l) * W;
    float y = b[o];
#pragma unroll 8
    for (int j = 0; j < W; ++j) y += s[j];
    put<KIND>(y, r0 + l, o, O, res, add, out, kc, vc, t, slots);
  }
}

__global__ void __launch_bounds__(WG) attn_kernel(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc, float* __restrict__ out, int t, int slots) {
  __shared__ float qs[NW][DH];
  __shared__ float ps[NW][MAX_SLOTS];
  const int h = threadIdx.x / W, l = threadIdx.x % W;
  const size_t rh = (size_t)blockIdx.x * H + h;
  const int n = t + 1;
#pragma unroll
  for (int d = l; d < DH; d += W) qs[h][d] = q[rh * DH + d];
  __syncthreads();
  const float scale = 1.f / sqrtf((float)DH);
#pragma unroll
  for (int j = l; j < MAX_SLOTS; j += W) {
    if (j >= n) continue;
    float s = 0.f;
#pragma unroll 8
    for (int d = 0; d < DH; ++d) s += qs[h][d] * kc[(rh * DH + d) * slots + j];
    ps[h][j] = s * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int j = 0; j < n; ++j) m = fmaxf(m, ps[h][j]);
  __syncthreads();
#pragma unroll
  for (int j = l; j < MAX_SLOTS; j += W)
    if (j < n) ps[h][j] = expf(ps[h][j] - m);
  __syncthreads();
  float z = 0.f, a[DH / W];
#pragma unroll
  for (int k = 0; k < DH / W; ++k) a[k] = 0.f;
  for (int j = 0; j < n; ++j) {
    const float p = ps[h][j];
    z += p;
#pragma unroll
    for (int k = 0; k < DH / W; ++k) a[k] += p * vc[(rh * slots + j) * DH + k * W + l];
  }
#pragma unroll
  for (int k = 0; k < DH / W; ++k) out[rh * DH + k * W + l] = a[k] / z;
}

#ifdef TENSOR_CORE
using bf = __nv_bfloat16;

constexpr int TR = 32;
constexpr int TF = 16;
constexpr int TB = 8;

template <int I, int OW, int KG, bool NORM, Out KIND>
__global__ void __launch_bounds__(OW * KG * 2 * W) linear_tc(const float* __restrict__ x, const bf* __restrict__ xb, const bf* __restrict__ w, const float* __restrict__ b, int O,
                                                            const float* __restrict__ lw, const float* __restrict__ lb, const float* __restrict__ res,
                                                            const float* __restrict__ add, float* __restrict__ out, bf* __restrict__ outb, float* __restrict__ kc,
                                                            float* __restrict__ vc, int R, int t, int slots) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  constexpr int THREADS = OW * KG * 2 * W, OT = OW * TF, KF = I / TF / KG;
  __shared__ __align__(32) bf xs[NORM ? TR * I : 1];
  __shared__ __align__(32) float acc[KG][OT * TR];
  const int id = threadIdx.x, o0 = blockIdx.x * OT, r0 = blockIdx.y * TR;
  if constexpr (NORM) {
    constexpr int PER = THREADS / TR, Q = I / 4 / PER;
    float(*part)[PER] = reinterpret_cast<float(*)[PER]>(acc[0]);
    const int r = id / PER, c = id % PER;
    const bool on = r0 + r < R;
    const float4* row = reinterpret_cast<const float4*>(x + (size_t)(r0 + r) * I);
    float4 v[Q];
#pragma unroll
    for (int i = 0; i < Q; ++i) v[i] = on ? row[c + i * PER] : make_float4(0.f, 0.f, 0.f, 0.f);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < Q; ++i) s += v[i].x + v[i].y + v[i].z + v[i].w;
    part[r][c] = s;
    __syncthreads();
    float mean = 0.f;
#pragma unroll
    for (int k = 0; k < PER; ++k) mean += part[r][k];
    mean *= 1.f / I;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      v[i] = make_float4(v[i].x - mean, v[i].y - mean, v[i].z - mean, v[i].w - mean);
      s += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
    part[r][c] = s;
    __syncthreads();
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < PER; ++k) var += part[r][k];
    const float inv = 1.f / sqrtf(var * (1.f / I) + EPS);
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      const int at = c + i * PER;
      const float4 g = reinterpret_cast<const float4*>(lw)[at], h = reinterpret_cast<const float4*>(lb)[at];
      bf* to = xs + r * I + at * 4;
      to[0] = __float2bfloat16(v[i].x * inv * g.x + h.x);
      to[1] = __float2bfloat16(v[i].y * inv * g.y + h.y);
      to[2] = __float2bfloat16(v[i].z * inv * g.z + h.z);
      to[3] = __float2bfloat16(v[i].w * inv * g.w + h.w);
    }
    __syncthreads();
  }
  const int wi = id / W, ow = wi % OW, rw = wi / OW % 2, kg = wi / (OW * 2);
  const bf* wp = w + (size_t)(o0 + ow * TF) * I + kg * KF * TF;
  const bf* xp = (NORM ? xs + (size_t)(rw * TF) * I : xb + (size_t)(r0 + rw * TF) * I) + kg * KF * TF;
  wmma::fragment<wmma::accumulator, TF, TF, TF, float> c;
  wmma::fill_fragment(c, 0.f);
  for (int k0 = 0; k0 < KF; k0 += TB) {
    wmma::fragment<wmma::matrix_a, TF, TF, TF, bf, wmma::row_major> fa[TB];
    wmma::fragment<wmma::matrix_b, TF, TF, TF, bf, wmma::col_major> fb[TB];
#pragma unroll
    for (int k = 0; k < TB; ++k) {
      wmma::load_matrix_sync(fa[k], wp + (k0 + k) * TF, I);
      wmma::load_matrix_sync(fb[k], xp + (k0 + k) * TF, I);
    }
#pragma unroll
    for (int k = 0; k < TB; ++k) wmma::mma_sync(c, fa[k], fb[k], c);
  }
  __syncthreads();
  wmma::store_matrix_sync(acc[kg] + ow * TF * TR + rw * TF, c, TR, wmma::mem_row_major);
  __syncthreads();
#pragma unroll
  for (int e = id; e < OT * TR; e += THREADS) {
    const int oi = e % OT, r = e / OT, o = o0 + oi, rw = r0 + r;
    if (rw >= R) continue;
    float y = b[o];
#pragma unroll
    for (int g = 0; g < KG; ++g) y += acc[g][oi * TR + r];
    if (KIND == QKV) {
      const int h = (o % D) / DH, d = o % DH;
      if (o < D) out[(size_t)rw * D + o] = y;
      else if (o < 2 * D) kc[(((size_t)rw * H + h) * DH + d) * slots + t] = y;
      else vc[(((size_t)rw * H + h) * slots + t) * DH + d] = y;
    } else if (KIND == ATTN_OUT) {
      y += res[(size_t)rw * D + o];
      if (add) y += add[(size_t)rw * D + o];
      out[(size_t)rw * D + o] = y;
    } else if (KIND == FFN_IN) {
      outb[(size_t)rw * F + o] = __float2bfloat16(0.5f * y * (1.f + erff(y * 0.70710678118654752440f)));
    } else {
      out[(size_t)rw * D + o] = y + res[(size_t)rw * D + o];
    }
  }
#endif
}

__global__ void __launch_bounds__(WG) attn_tc(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc, bf* __restrict__ out, int t, int slots) {
  __shared__ float qs[NW][DH];
  __shared__ float ps[NW][MAX_SLOTS];
  const int h = threadIdx.x / W, l = threadIdx.x % W;
  const size_t rh = (size_t)blockIdx.x * H + h;
  const int n = t + 1;
#pragma unroll
  for (int d = l; d < DH; d += W) qs[h][d] = q[rh * DH + d];
  __syncthreads();
  const float scale = 1.f / sqrtf((float)DH);
  float p[MAX_SLOTS / W], m = -INFINITY;
#pragma unroll
  for (int i = 0; i < MAX_SLOTS / W; ++i) {
    const int j = l + i * W;
    p[i] = -INFINITY;
    if (j >= n) continue;
    float s = 0.f;
#pragma unroll
    for (int d0 = 0; d0 < DH; d0 += W) {
      float k[W];
#pragma unroll
      for (int d = 0; d < W; ++d) k[d] = kc[(rh * DH + d0 + d) * slots + j];
#pragma unroll
      for (int d = 0; d < W; ++d) s += qs[h][d0 + d] * k[d];
    }
    p[i] = s * scale;
    m = fmaxf(m, p[i]);
  }
#pragma unroll
  for (int s = W / 2; s > 0; s /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
#pragma unroll
  for (int i = 0; i < MAX_SLOTS / W; ++i) ps[h][l + i * W] = l + i * W < n ? expf(p[i] - m) : 0.f;
  __syncthreads();
  float z = 0.f, a[DH / W];
#pragma unroll
  for (int k = 0; k < DH / W; ++k) a[k] = 0.f;
  for (int j0 = 0; j0 < n; j0 += NW) {
    float v[NW][DH / W];
#pragma unroll
    for (int j = 0; j < NW; ++j)
#pragma unroll
      for (int k = 0; k < DH / W; ++k) v[j][k] = vc[(rh * slots + j0 + j) * DH + k * W + l];
#pragma unroll
    for (int j = 0; j < NW; ++j) {
      const float g = ps[h][j0 + j];
      if (j0 + j >= n) continue;
      z += g;
#pragma unroll
      for (int k = 0; k < DH / W; ++k) a[k] += g * v[j][k];
    }
  }
#pragma unroll
  for (int k = 0; k < DH / W; ++k) out[rh * DH + k * W + l] = __float2bfloat16(a[k] / z);
}
#endif

__global__ void __launch_bounds__(WG) pick_kernel(const float* __restrict__ logits, const float* __restrict__ noise, const int* __restrict__ off, const int* __restrict__ bins,
                                                 const float* __restrict__ emb, const float* __restrict__ pos, int64_t* __restrict__ out, float* __restrict__ x,
                                                 int a, int nv, int bmax, int C, int V, float itemp) {
  __shared__ float sc[NW][W];
  __shared__ int ix[NW][W];
  __shared__ int cols[NV];
  const int wi = threadIdx.x / W, l = threadIdx.x % W, r = blockIdx.x;
  const int c0 = off[a];
  for (int v0 = 0; v0 < nv; v0 += NW) {
    const int v = v0 + wi;
    if (v < nv) {
      const int nb = bins[a + v], c = off[a + v] - c0;
      float best = -INFINITY;
      int at = 0;
      for (int j = l; j < nb; j += W) {
        float s = logits[(size_t)r * C + c + j];
        if (noise) s = s * itemp - logf(-logf(noise[((size_t)r * nv + v) * bmax + j]));
        if (s > best) {
          best = s;
          at = j;
        }
      }
      sc[wi][l] = best;
      ix[wi][l] = at;
    }
    __syncthreads();
    if (v < nv && l == 0) {
      float best = sc[wi][0];
      int at = ix[wi][0];
      for (int k = 1; k < W; ++k)
        if (sc[wi][k] > best || (sc[wi][k] == best && ix[wi][k] < at)) {
          best = sc[wi][k];
          at = ix[wi][k];
        }
      out[(size_t)r * V + a + v] = at;
      cols[v] = off[a + v] + at;
    }
    __syncthreads();
  }
  if (!pos) return;
#pragma unroll
  for (int d = threadIdx.x; d < D; d += WG) {
    float s = 0.f;
    for (int v = 0; v < nv; ++v) s += emb[(size_t)cols[v] * D + d];
    x[(size_t)r * D + d] = s + pos[d];
  }
}

void check(const torch::Tensor& t, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat && t.is_contiguous() && t.sizes() == shape, name, ": contiguous f32 GPU tensor of shape ", shape, ", got ", t.sizes());
}

constexpr int BLOCK_TENSORS = 12;
constexpr int BLOCK_LINEARS = 4;

struct Loop {
  std::vector<const float*> blocks, adds, head;
  const float *emb, *pos, *noise;
  const int *offs, *bins;
  std::vector<std::tuple<int64_t, int64_t, int64_t>> ranges;
  float *x, *q, *y, *z, *f, *kc, *vc, *lg;
#ifdef TENSOR_CORE
  std::vector<const bf*> weights;
  bf *zb, *fb;
#endif
  int64_t* out;
  int64_t R, B, V, bmax, width, slots;
  bool few;
  float itemp;
};

#ifdef TENSOR_CORE
void block_tc(const Loop& A, int64_t b, int64_t t, float* kp, float* vp, cudaStream_t stream) {
  const int R = A.R;
  const unsigned rows = (R + TR - 1) / TR;
  const float* const* p = &A.blocks[b * BLOCK_TENSORS];
  const bf* const* w = &A.weights[b * BLOCK_LINEARS];
  const float* no = nullptr;
  const bf* nob = nullptr;
  float* none = nullptr;
  bf* noneb = nullptr;
  linear_tc<D, 2, 1, true, QKV><<<dim3(3 * D / (2 * TF), rows), 4 * W, 0, stream>>>(A.x, nob, w[0], p[3], 3 * D, p[0], p[1], no, no, A.q, noneb, kp, vp, R, t, A.slots);
  attn_tc<<<R, WG, 0, stream>>>(A.q, kp, vp, A.zb, t, A.slots);
  linear_tc<D, 2, 1, false, ATTN_OUT><<<dim3(D / (2 * TF), rows), 4 * W, 0, stream>>>(no, A.zb, w[1], p[5], D, no, no, A.x, A.adds.empty() ? no : A.adds[b], A.y, noneb, none, none, R, t, A.slots);
  linear_tc<D, 2, 1, true, FFN_IN><<<dim3(F / (2 * TF), rows), 4 * W, 0, stream>>>(A.y, nob, w[2], p[9], F, p[6], p[7], no, no, none, A.fb, none, none, R, t, A.slots);
  linear_tc<F, 1, 4, false, FFN_OUT><<<dim3(D / TF, rows), 8 * W, 0, stream>>>(no, A.fb, w[3], p[11], D, no, no, A.y, no, A.x, noneb, none, none, R, t, A.slots);
}
#endif

void block_rows(const Loop& A, int64_t b, int64_t t, float* kp, float* vp, cudaStream_t stream) {
  const int R = A.R;
  const unsigned rows = (R + ROW_RT - 1) / ROW_RT;
  const float* const* p = &A.blocks[b * BLOCK_TENSORS];
  const float* no = nullptr;
  float* none = nullptr;
  row_kernel<D, true, QKV><<<dim3(3 * D / ROW_NP, rows), ROW_NP * W, 0, stream>>>(A.x, p[2], p[3], 3 * D, p[0], p[1], no, no, A.q, kp, vp, R, t, A.slots);
  attn_kernel<<<R, WG, 0, stream>>>(A.q, kp, vp, A.z, t, A.slots);
  row_kernel<D, false, ATTN_OUT><<<dim3(D / ROW_NP, rows), ROW_NP * W, 0, stream>>>(A.z, p[4], p[5], D, no, no, A.x, A.adds.empty() ? no : A.adds[b], A.y, none, none, R, t, A.slots);
  row_kernel<D, true, FFN_IN><<<dim3(F / ROW_NP, rows), ROW_NP * W, 0, stream>>>(A.y, p[8], p[9], F, p[6], p[7], no, no, A.f, none, none, R, t, A.slots);
  row_kernel<F, false, FFN_OUT><<<dim3(D / ROW_NP, rows), ROW_NP * W, 0, stream>>>(A.f, p[10], p[11], D, no, no, A.y, no, A.x, none, none, R, t, A.slots);
}

template <int RT>
void token_loop(const Loop& A, cudaStream_t stream) {
  const unsigned rows = (A.R + RT - 1) / RT;
  const int R = A.R;
  const int64_t T = A.ranges.size(), cache = A.R * D * A.slots;
  const float* no = nullptr;
  float* none = nullptr;
  int64_t c0 = 0;
  for (int64_t t = 0; t < T; ++t) {
    const auto [a, b1, C] = A.ranges[t];
    for (int64_t b = 0; b < A.B; ++b) {
      const float* const* p = &A.blocks[b * BLOCK_TENSORS];
      float *kp = A.kc + b * cache, *vp = A.vc + b * cache;
#ifdef TENSOR_CORE
      if (!A.weights.empty()) {
        block_tc(A, b, t, kp, vp, stream);
        continue;
      }
#endif
      if (A.few) {
        block_rows(A, b, t, kp, vp, stream);
        continue;
      }
      linear_kernel<NW, D, true, QKV, RT><<<dim3(3 * D / W, rows), WG, 0, stream>>>(A.x, p[2], 3 * D, p[3], 3 * D, p[0], p[1], no, no, A.q, kp, vp, R, t, A.slots);
      attn_kernel<<<R, WG, 0, stream>>>(A.q, kp, vp, A.z, t, A.slots);
      linear_kernel<NW, D, false, ATTN_OUT, RT><<<dim3(D / W, rows), WG, 0, stream>>>(A.z, p[4], D, p[5], D, no, no, A.x, A.adds.empty() ? no : A.adds[b], A.y, none, none, R, t, A.slots);
      linear_kernel<NW, D, true, FFN_IN, RT><<<dim3(F / W, rows), WG, 0, stream>>>(A.y, p[8], F, p[9], F, p[6], p[7], no, no, A.f, none, none, R, t, A.slots);
      linear_kernel<WIDE, F, false, FFN_OUT, RT><<<dim3(D / W, rows), WIDE * W, 0, stream>>>(A.f, p[10], D, p[11], D, no, no, A.y, no, A.x, none, none, R, t, A.slots);
    }
    linear_kernel<NW, D, true, LOGITS, RT><<<dim3((C + W - 1) / W, rows), WG, 0, stream>>>(A.x, A.head[2] + c0, A.width, A.head[3] + c0, C, A.head[0], A.head[1], no, no, A.lg, none, none, R, t, A.slots);
    pick_kernel<<<R, WG, 0, stream>>>(A.lg, A.noise ? A.noise + A.R * a * A.bmax : no, A.offs, A.bins, A.emb, t + 1 < T ? A.pos + (t + 1) * D : no, A.out, A.x, a, b1 - a, A.bmax, C,
                                      A.V, A.itemp);
    c0 += C;
  }
}

}

torch::Tensor belief_loop(torch::Tensor x0, std::vector<torch::Tensor> blocks, std::vector<torch::Tensor> adds, std::vector<torch::Tensor> head, torch::Tensor emb, torch::Tensor pos,
                          torch::Tensor offs, torch::Tensor bins, std::vector<std::tuple<int64_t, int64_t, int64_t>> ranges, std::optional<torch::Tensor> noise, int64_t bmax, double temp, std::vector<torch::Tensor> weights) {
  const c10::cuda::CUDAGuard guard(x0.device());
  const int64_t R = x0.size(0), T = ranges.size(), V = bins.numel(), B = blocks.size() / BLOCK_TENSORS;
  check(x0, {R, D}, "x0");
  TORCH_CHECK(R > 0 && B > 0 && blocks.size() == (size_t)(B * BLOCK_TENSORS), "blocks: ", BLOCK_TENSORS, " tensors per block");
  TORCH_CHECK(adds.empty() || adds.size() == (size_t)B, "adds: none or one per block");
  TORCH_CHECK(T > 0 && T <= MAX_SLOTS, "tokens: at most ", MAX_SLOTS);
  for (int64_t b = 0; b < B; ++b) {
    const auto* p = &blocks[b * BLOCK_TENSORS];
    check(p[0], {D}, "ln1.weight"), check(p[1], {D}, "ln1.bias"), check(p[3], {3 * D}, "qkv.bias"), check(p[5], {D}, "o.bias");
    check(p[6], {D}, "ln2.weight"), check(p[7], {D}, "ln2.bias"), check(p[9], {F}, "l1.bias"), check(p[11], {D}, "l2.bias");
    if (weights.empty()) check(p[2], {3 * D, D}, "qkv.weight"), check(p[4], {D, D}, "o.weight"), check(p[8], {F, D}, "l1.weight"), check(p[10], {D, F}, "l2.weight");
    if (!adds.empty()) check(adds[b], {R, D}, "add");
  }
#ifdef TENSOR_CORE
  if (!weights.empty()) {
    TORCH_CHECK(weights.size() == (size_t)(B * BLOCK_LINEARS) && at::cuda::getCurrentDeviceProperties()->major >= 8, "weights: ", BLOCK_LINEARS, " bf16 tensors per block on sm80+");
    const std::vector<std::vector<int64_t>> shapes = {{3 * D, D}, {D, D}, {F, D}, {D, F}};
    for (size_t i = 0; i < weights.size(); ++i) {
      const auto& g = weights[i];
      TORCH_CHECK(g.is_cuda() && g.scalar_type() == torch::kBFloat16 && g.is_contiguous() && g.sizes() == shapes[i % BLOCK_LINEARS], "weights: contiguous bf16 GPU tensors, got ", g.sizes());
      TORCH_CHECK(reinterpret_cast<uintptr_t>(g.data_ptr()) % 32 == 0, "weights: 32-byte alignment");
    }
  }
#else
  TORCH_CHECK(weights.empty(), "weights: the tensor core path is CUDA only");
#endif
  TORCH_CHECK(head.size() == 4, "head: ln weight, ln bias, out weight, out bias");
  const int64_t width = head[3].numel();
  check(head[0], {D}, "ln.weight"), check(head[1], {D}, "ln.bias"), check(head[2], {D, width}, "out.weight"), check(head[3], {width}, "out.bias");
  check(emb, {width, D}, "emb"), check(pos, {T, D}, "pos");
  TORCH_CHECK(offs.is_cuda() && offs.scalar_type() == torch::kInt && offs.is_contiguous() && offs.numel() == V, "offs: contiguous i32 [values]");
  TORCH_CHECK(bins.is_cuda() && bins.scalar_type() == torch::kInt && bins.is_contiguous(), "bins: contiguous i32 [values]");
  if (noise) check(*noise, {R * V * bmax}, "noise");
  int64_t cmax = 0;
  for (const auto& [a, b, c] : ranges) {
    TORCH_CHECK(a >= 0 && b > a && b <= V && b - a <= NV && c > 0, "range");
    cmax = std::max(cmax, c);
  }
  auto x = x0.clone();
  auto q = torch::empty({R, D}, x0.options()), y = torch::empty({R, D}, x0.options()), z = torch::empty({R, D}, x0.options()), f = torch::empty({R, F}, x0.options());
  const int64_t slots = (T + 15) / 16 * 16;
  auto kc = torch::empty({B, R * D * slots}, x0.options()), vc = torch::empty({B, R * D * slots}, x0.options());
  auto lg = torch::empty({R * cmax}, x0.options());
  auto out = torch::empty({R, V}, x0.options().dtype(torch::kLong));
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int64_t BLOCK_WEIGHTS = (int64_t)D * (3 * D + D + F + F);
  const bool few = weights.empty() && x0.size(0) <= ROW_MAX;
  auto packed = torch::empty({weights.empty() && !few ? B * BLOCK_WEIGHTS : 0}, x0.options());
  auto P = [](const torch::Tensor& t) { return t.data_ptr<float>(); };
  Loop A;
  A.few = few;
  float* w = P(packed);
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].dim() == 1 || !weights.empty() || few) {
      A.blocks.push_back(P(blocks[i]));
      continue;
    }
    const int O = blocks[i].size(0), I = blocks[i].size(1);
    transpose_kernel<<<dim3(O / W, I / W), WG, 0, stream>>>(P(blocks[i]), w, O, I);
    A.blocks.push_back(w);
    w += (int64_t)O * I;
  }
#ifdef TENSOR_CORE
  const int64_t rows = weights.empty() ? 0 : (R + TR - 1) / TR * TR;
  auto zb = torch::empty({rows, D}, x0.options().dtype(torch::kBFloat16)), fb = torch::empty({rows, F}, x0.options().dtype(torch::kBFloat16));
  for (const auto& g : weights) A.weights.push_back(reinterpret_cast<const bf*>(g.data_ptr()));
  A.zb = reinterpret_cast<bf*>(zb.data_ptr()), A.fb = reinterpret_cast<bf*>(fb.data_ptr());
#endif
  for (const auto& t : adds) A.adds.push_back(P(t));
  for (const auto& t : head) A.head.push_back(P(t));
  A.emb = P(emb), A.pos = P(pos), A.noise = noise ? P(*noise) : nullptr;
  A.offs = offs.data_ptr<int>(), A.bins = bins.data_ptr<int>(), A.ranges = ranges;
  A.x = P(x), A.q = P(q), A.y = P(y), A.z = P(z), A.f = P(f), A.kc = P(kc), A.vc = P(vc), A.lg = P(lg), A.out = out.data_ptr<int64_t>();
  A.R = R, A.B = B, A.V = V, A.bmax = bmax, A.width = width, A.slots = slots, A.itemp = noise ? (float)(1.0 / temp) : 1.f;
  if (R <= 24 || at::cuda::getCurrentDeviceProperties()->warpSize != W) token_loop<8>(A, stream);
  else token_loop<RT_MAX>(A, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sample", &belief_loop, "fused belief token loop, no gradient");
}
