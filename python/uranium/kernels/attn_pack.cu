#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define URANIUM_LANES
#endif

namespace {

constexpr int DH = 32;
constexpr int BQ = 64;
constexpr int BK = 64;
constexpr int NB_MAX = 64;
constexpr int NORM = 384;
constexpr float MASKED = -1e9f;

struct Tile {
  int token, n, first, pair;
};

__global__ void __launch_bounds__(BQ) live_kernel(const Tile* __restrict__ tiles, const bool* __restrict__ mask, Tile* __restrict__ out) {
  __shared__ int last;
  Tile c = tiles[blockIdx.x];
  if (threadIdx.x == 0) last = 0;
  __syncthreads();
  int m = 0;
  for (int j = threadIdx.x; j < c.n; j += BQ)
    if (mask[c.token + j]) m = j + 1;
  atomicMax(&last, m);
  __syncthreads();
  if (threadIdx.x == 0) {
    c.n = last;
    out[blockIdx.x] = c;
  }
}

__global__ void __launch_bounds__(BQ) bucket_kernel(const Tile* __restrict__ tiles, const float* __restrict__ pos, const int64_t* __restrict__ owner, uint8_t* __restrict__ out, int buckets) {
  const Tile c = tiles[blockIdx.x];
  for (int i = c.first; i < min(c.first + BQ, c.n); ++i) {
    const float x = pos[(size_t)(c.token + i) * 2], y = pos[(size_t)(c.token + i) * 2 + 1];
    const int64_t who = owner[c.token + i];
    for (int j = threadIdx.x; j < c.n; j += BQ) {
      const float dx = x - pos[(size_t)(c.token + j) * 2], dy = y - pos[(size_t)(c.token + j) * 2 + 1];
      const int d = min(max((int)floorf(log2f(sqrtf(dx * dx + dy * dy) + 1.f)), 0), buckets - 1);
      out[(size_t)c.pair + (size_t)i * c.n + j] = (who == owner[c.token + j] ? buckets : 0) + d;
    }
  }
}

template <typename scalar_t>
__global__ void __launch_bounds__(BQ) fwd_kernel(const Tile* __restrict__ tiles, const scalar_t* __restrict__ q, const scalar_t* __restrict__ k, const scalar_t* __restrict__ v,
                                                const uint8_t* __restrict__ bucket, const float* __restrict__ table, const bool* __restrict__ key_ok, scalar_t* __restrict__ out, int H, int NB,
                                                float scale) {
  const Tile c = tiles[blockIdx.x];
  const int h = blockIdx.y, id = threadIdx.x, i = c.first + id, D = H * DH;
  const bool row = i < c.n;
  __shared__ float ks[BK][DH];
  __shared__ float vs[BK][DH];
  __shared__ float tab[NB_MAX];
  __shared__ bool ok[BK];
  __shared__ uint8_t bk[BQ][BK + 4];
  for (int t = id; t < NB; t += BQ) tab[t] = table[t * H + h];
  const scalar_t* qp = q + (size_t)(c.token + i) * D + h * DH;
  float qr[DH], o[DH];
  float m = -INFINITY, l = 0.f;
#pragma unroll
  for (int d = 0; d < DH; ++d) {
    qr[d] = row ? static_cast<float>(qp[d]) : 0.f;
    o[d] = 0.f;
  }
  for (int j0 = 0; j0 < c.n; j0 += BK) {
    __syncthreads();
    const int jn = min(BK, c.n - j0), in = min(BQ, c.n - c.first);
#pragma unroll
    for (int t = id; t < BK * DH; t += BQ) {
      const int jj = t / DH, d = t % DH;
      if (jj >= jn) continue;
      const size_t at = (size_t)(c.token + j0 + jj) * D + h * DH + d;
      ks[jj][d] = static_cast<float>(k[at]);
      vs[jj][d] = static_cast<float>(v[at]);
    }
    if (id < jn) {
      ok[id] = key_ok[c.token + j0 + id];
      for (int ii = 0; ii < in; ++ii) bk[ii][id] = bucket[(size_t)c.pair + (size_t)(c.first + ii) * c.n + j0 + id];
    }
    __syncthreads();
    if (!row) continue;
    for (int jj = 0; jj < jn; ++jj) {
      float s = MASKED;
      if (ok[jj]) {
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < DH; ++d) dot += qr[d] * ks[jj][d];
        s = dot * scale + tab[bk[id][jj]];
      }
      const float mn = fmaxf(m, s), corr = expf(m - mn), p = expf(s - mn);
      l = l * corr + p;
#pragma unroll
      for (int d = 0; d < DH; ++d) o[d] = o[d] * corr + p * vs[jj][d];
      m = mn;
    }
  }
  if (row) {
    const float inv = 1.f / l;
    scalar_t* op = out + (size_t)(c.token + i) * D + h * DH;
#pragma unroll
    for (int d = 0; d < DH; ++d) op[d] = static_cast<scalar_t>(o[d] * inv);
  }
}
__global__ void __launch_bounds__(32) norm_kernel(const float* __restrict__ x, const float* __restrict__ f, const float* __restrict__ fb, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ sum,
                                                 float* __restrict__ out, float eps) {
  constexpr int V = NORM / 32;
  __shared__ float buf[32];
  const int id = threadIdx.x;
  const size_t row = (size_t)blockIdx.x * V * 32;
  float a[V], part[2] = {0.f, 0.f}, stat[2];
#pragma unroll
  for (int i = 0; i < V; ++i) {
    const int at = i * 32 + id;
    a[i] = x[row + at];
    if (f) a[i] += f[row + at] + fb[at];
    part[0] += a[i];
  }
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    buf[id] = part[pass];
    __syncthreads();
#pragma unroll
    for (int m = 16; m > 0; m /= 2) {
      if (id < m) buf[id] += buf[id + m];
      __syncthreads();
    }
    stat[pass] = buf[0] / (V * 32);
    __syncthreads();
    if (pass == 0) {
#pragma unroll
      for (int i = 0; i < V; ++i) part[1] += (a[i] - stat[0]) * (a[i] - stat[0]);
    }
  }
  const float inv = 1.f / sqrtf(stat[1] + eps);
#pragma unroll
  for (int i = 0; i < V; ++i) {
    const int at = i * 32 + id;
    if (sum) sum[row + at] = a[i];
    out[row + at] = (a[i] - stat[0]) * inv * w[at] + b[at];
  }
}

__global__ void __launch_bounds__(256) gelu_kernel(float* __restrict__ u, const float* __restrict__ b, int64_t n, int O) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const float y = u[i] + b[i % O];
  u[i] = 0.5f * y * (1.f + erff(y * 0.70710678118654752440f));
}

#ifdef URANIUM_LANES
__device__ __forceinline__ float lane(float v, int j) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), j)); }

__global__ void __launch_bounds__(32) lane_kernel(const Tile* __restrict__ tiles, const float* __restrict__ qkv, const float* __restrict__ bias, const uint8_t* __restrict__ bucket, const float* __restrict__ table,
                                                 const bool* __restrict__ key_ok, float* __restrict__ out, int H, int NB, float scale, int width) {
  constexpr int RQ = BQ / 32, C = 8;
  const Tile c = tiles[blockIdx.x];
  const int h = blockIdx.y, id = threadIdx.x, D = H * DH, in = c.n - c.first, keys = in > 0 ? c.n : 0;
  const size_t S = 3 * D;
  const float* base = qkv + c.token * S + h * DH;
  const float* bh = bias + h * DH;
  const float* tab = table + h * NB;
  const float kb = bh[D + id], vb = bh[2 * D + id];
  const uint8_t* bp[RQ];
  float q[RQ][DH], o[RQ][DH], m[RQ], sum[RQ];
#pragma unroll
  for (int r = 0; r < RQ; ++r) {
    const int i = id * RQ + r, row = c.first + (i < in ? i : 0);
    bp[r] = bucket + (size_t)c.pair + row;
    m[r] = -INFINITY, sum[r] = 0.f;
#pragma unroll
    for (int d = 0; d < DH; ++d) q[r][d] = base[row * S + d] + bh[d], o[r][d] = 0.f;
  }
  for (int j0 = 0; j0 < keys; j0 += C) {
    float k[C], v[C], s[RQ][C], mx[RQ];
#pragma unroll
    for (int j = 0; j < C; ++j) {
      const int jj = min(j0 + j, c.n - 1);
      const bool live = j0 + j < c.n, ok = key_ok[c.token + jj];
      k[j] = base[jj * S + D + id] + kb, v[j] = base[jj * S + 2 * D + id] + vb;
#pragma unroll
      for (int r = 0; r < RQ; ++r) s[r][j] = !live ? -INFINITY : ok ? tab[bp[r][(size_t)jj * c.n]] : MASKED;
    }
#pragma unroll
    for (int r = 0; r < RQ; ++r) mx[r] = m[r];
#pragma unroll
    for (int j = 0; j < C; ++j) {
      float dot[RQ];
#pragma unroll
      for (int r = 0; r < RQ; ++r) dot[r] = 0.f;
#pragma unroll
      for (int d = 0; d < DH; ++d) {
        const float a = lane(k[j], d);
#pragma unroll
        for (int r = 0; r < RQ; ++r) dot[r] = fmaf(q[r][d], a, dot[r]);
      }
#pragma unroll
      for (int r = 0; r < RQ; ++r) {
        s[r][j] = s[r][j] <= MASKED ? s[r][j] : dot[r] * scale + s[r][j];
        mx[r] = fmaxf(mx[r], s[r][j]);
      }
    }
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
      const float corr = expf(m[r] - mx[r]);
      sum[r] *= corr, m[r] = mx[r];
#pragma unroll
      for (int j = 0; j < C; ++j) s[r][j] = expf(s[r][j] - m[r]), sum[r] += s[r][j];
#pragma unroll
      for (int d = 0; d < DH; ++d) o[r][d] *= corr;
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
#pragma unroll
      for (int d = 0; d < DH; ++d) {
        const float a = lane(v[j], d);
#pragma unroll
        for (int r = 0; r < RQ; ++r) o[r][d] = fmaf(s[r][j], a, o[r][d]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RQ; ++r) {
    const int i = id * RQ + r;
    if (i >= in) continue;
    const float inv = 1.f / sum[r];
    float* op = out + (size_t)(c.token + c.first + i) * D + h * DH;
#pragma unroll
    for (int d = 0; d < DH; ++d) op[d] = o[r][d] * inv;
  }
  for (int i = max(in, 0) + id; i < min(BQ, width - c.first); i += 32) {
    float* op = out + (size_t)(c.token + c.first + i) * D + h * DH;
#pragma unroll
    for (int d = 0; d < DH; ++d) op[d] = 0.f;
  }
}
#endif

void check(const torch::Tensor& t, torch::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape, name, ": contiguous GPU ", type, " of shape ", shape, ", got ", t.scalar_type(), " ", t.sizes());
}

int64_t check_tiles(const torch::Tensor& t) {
  TORCH_CHECK(t.dim() == 2 && t.size(0) > 0, "tiles: [T, 4]");
  check(t, torch::kInt, {t.size(0), 4}, "tiles");
  return t.size(0);
}

const Tile* tiles_of(const torch::Tensor& t) { return reinterpret_cast<const Tile*>(t.data_ptr<int>()); }

}

torch::Tensor pack_live(torch::Tensor tiles, torch::Tensor mask) {
  const c10::cuda::CUDAGuard guard(tiles.device());
  const int64_t T = check_tiles(tiles);
  check(mask, torch::kBool, {mask.numel()}, "mask");
  auto out = torch::empty_like(tiles);
  live_kernel<<<T, BQ, 0, at::cuda::getCurrentCUDAStream()>>>(tiles_of(tiles), mask.data_ptr<bool>(), reinterpret_cast<Tile*>(out.data_ptr<int>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor pack_buckets(torch::Tensor tiles, torch::Tensor pos, torch::Tensor owner, int64_t pairs, int64_t buckets) {
  const c10::cuda::CUDAGuard guard(tiles.device());
  const int64_t T = check_tiles(tiles), M = owner.numel();
  check(pos, torch::kFloat, {M, 2}, "pos"), check(owner, torch::kLong, {M}, "owner");
  TORCH_CHECK(buckets > 0 && 2 * buckets <= NB_MAX, "buckets");
  auto out = torch::empty({pairs}, pos.options().dtype(torch::kUInt8));
  bucket_kernel<<<T, BQ, 0, at::cuda::getCurrentCUDAStream()>>>(tiles_of(tiles), pos.data_ptr<float>(), owner.data_ptr<int64_t>(), out.data_ptr<uint8_t>(), buckets);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor pack_attention(torch::Tensor tiles, torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bucket, torch::Tensor table, torch::Tensor key_ok, double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int64_t T = check_tiles(tiles), M = q.size(0), H = table.size(1), NB = table.size(0);
  TORCH_CHECK(NB <= NB_MAX, "table: at most ", NB_MAX, " rows");
  check(q, q.scalar_type(), {M, H * DH}, "q"), check(k, q.scalar_type(), {M, H * DH}, "k"), check(v, q.scalar_type(), {M, H * DH}, "v");
  check(table, torch::kFloat, {NB, H}, "table"), check(key_ok, torch::kBool, {M}, "key_ok"), check(bucket, torch::kUInt8, {bucket.numel()}, "bucket");
  auto out = torch::empty_like(q);
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, q.scalar_type(), "pack_attention", [&] {
    fwd_kernel<scalar_t><<<dim3(T, H), BQ, 0, stream>>>(tiles_of(tiles), q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(), bucket.data_ptr<uint8_t>(), table.data_ptr<float>(),
                                                       key_ok.data_ptr<bool>(), out.data_ptr<scalar_t>(), H, NB, (float)scale);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

bool pack_lanes() {
#ifdef URANIUM_LANES
  return at::cuda::getCurrentDeviceProperties()->warpSize == 32;
#else
  return false;
#endif
}

torch::Tensor pack_lane_attention(torch::Tensor tiles, torch::Tensor qkv, torch::Tensor bias, torch::Tensor bucket, torch::Tensor table, torch::Tensor key_ok, double scale, int64_t width) {
  TORCH_CHECK(pack_lanes(), "lane attention needs a HIP device with 32 lanes per wave");
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int64_t T = check_tiles(tiles), M = qkv.size(0), H = table.size(0), NB = table.size(1);
  check(qkv, torch::kFloat, {M, 3 * H * DH}, "qkv"), check(bias, torch::kFloat, {3 * H * DH}, "bias"), check(table, torch::kFloat, {H, NB}, "table");
  check(key_ok, torch::kBool, {M}, "key_ok"), check(bucket, torch::kUInt8, {bucket.numel()}, "bucket");
  auto out = torch::empty({M, H * DH}, qkv.options());
#ifdef URANIUM_LANES
  lane_kernel<<<dim3(T, H), 32, 0, at::cuda::getCurrentCUDAStream()>>>(tiles_of(tiles), qkv.data_ptr<float>(), bias.data_ptr<float>(), bucket.data_ptr<uint8_t>(), table.data_ptr<float>(), key_ok.data_ptr<bool>(),
                                                                       out.data_ptr<float>(), H, NB, (float)scale, width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> pack_add_norm(torch::Tensor x, std::optional<torch::Tensor> f, std::optional<torch::Tensor> fb, torch::Tensor w, torch::Tensor b, double eps, bool keep) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t M = x.size(0);
  TORCH_CHECK(M > 0 && f.has_value() == fb.has_value(), "add_norm: rows and an addend with its bias");
  check(x, torch::kFloat, {M, NORM}, "x"), check(w, torch::kFloat, {NORM}, "w"), check(b, torch::kFloat, {NORM}, "b");
  if (f) check(*f, torch::kFloat, {M, NORM}, "f"), check(*fb, torch::kFloat, {NORM}, "fb");
  auto out = torch::empty_like(x), sum = f && keep ? torch::empty_like(x) : x;
  norm_kernel<<<M, 32, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), f ? f->data_ptr<float>() : nullptr, fb ? fb->data_ptr<float>() : nullptr, w.data_ptr<float>(),
                                                                                                     b.data_ptr<float>(), f && keep ? sum.data_ptr<float>() : nullptr, out.data_ptr<float>(), (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {sum, out};
}

torch::Tensor pack_gelu_(torch::Tensor u, torch::Tensor b) {
  const c10::cuda::CUDAGuard guard(u.device());
  TORCH_CHECK(u.dim() == 2 && u.numel() > 0, "u: [M, O]");
  check(u, torch::kFloat, {u.size(0), u.size(1)}, "u"), check(b, torch::kFloat, {u.size(1)}, "b");
  gelu_kernel<<<(u.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(u.data_ptr<float>(), b.data_ptr<float>(), u.numel(), u.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return u;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("live", &pack_live, "tiles with the live length of each row");
  m.def("buckets", &pack_buckets, "distance and owner buckets of packed rows");
  m.def("attention", &pack_attention, "fused attention with the distance bias over packed rows, no gradient");
  m.def("lanes", &pack_lanes, "true where lane_attention runs");
  m.def("lane_attention", &pack_lane_attention, "attention over one q, k, v product without its bias, f32, HIP");
  m.def("add_norm", &pack_add_norm, "x + f + bias and its layer norm");
  m.def("gelu_", &pack_gelu_, "in-place gelu(u + bias)");
}
