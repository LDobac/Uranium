#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int KD = 64;
constexpr int WG = 256;
constexpr int G = 16;
constexpr float MASKED = -1e9f;

struct Sum {
  static __device__ __forceinline__ float join(float a, float b) { return a + b; }
};

struct Max {
  static __device__ __forceinline__ float join(float a, float b) { return fmaxf(a, b); }
};

template <typename Op>
__device__ __forceinline__ float reduce(float v, float* buf, float* mid) {
  const int id = threadIdx.x;
  buf[id] = v;
  __syncthreads();
  if (id < G) {
    float s = buf[id * G];
#pragma unroll
    for (int k = 1; k < G; ++k) s = Op::join(s, buf[id * G + k]);
    mid[id] = s;
  }
  __syncthreads();
  float s = mid[0];
#pragma unroll
  for (int k = 1; k < G; ++k) s = Op::join(s, mid[k]);
  __syncthreads();
  return s;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void __launch_bounds__(WG) select_kernel(const float* __restrict__ keys, const float* __restrict__ endk, const float* __restrict__ q0, const bool* __restrict__ base,
                                                    const bool* __restrict__ building, const bool* __restrict__ uses, const int64_t* __restrict__ limit, const float* __restrict__ noise,
                                                    const float* __restrict__ wx, const float* __restrict__ bx, const float* __restrict__ wh, const float* __restrict__ bh,
                                                    int64_t* __restrict__ chosen, bool* __restrict__ units, float* __restrict__ sums, float* __restrict__ count,
                                                    float* __restrict__ logp, float* __restrict__ ent, int B, int N, int K, float itemp) {
  __shared__ float buf[WG];
  __shared__ int at[WG];
  __shared__ float mid[G];
  __shared__ __align__(16) float q[KD];
  __shared__ float key[KD];
  __shared__ float gx[3 * KD];
  __shared__ float gh[3 * KD];
  const int id = threadIdx.x, r = blockIdx.x;
  const float* kr = keys + (size_t)r * N * KD;
  const int64_t most = limit[r];
  if (id < KD) q[id] = q0[(size_t)r * KD + id];
  for (int j = id; j < N; j += WG) units[(size_t)r * N + j] = false;
  __syncthreads();
  bool ended = !uses[r], first_building = false;
  float lsum = 0.f, esum = 0.f, taken = 0.f, total = 0.f;
  int k = 0;
  for (; k < K && !ended && most > k; ++k) {
    float has = 0.f;
    if (k == 0) {
      for (int j = id; j < N; j += WG) has = base[(size_t)r * N + j] ? 1.f : has;
      has = reduce<Max>(has, buf, mid);
    }
    const bool end_ok = k > 0 || has == 0.f;
    constexpr int ROUNDS = 8;
    float s[ROUNDS];
    float m = -INFINITY;
#pragma unroll
    for (int c = 0; c < ROUNDS; ++c) {
      const int j = c * WG + id;
      s[c] = -INFINITY;
      if (j > N) continue;
      bool ok = end_ok;
      if (j < N) {
        const size_t u = (size_t)r * N + j;
        ok = base[u] && !units[u] && (k == 0 || (!building[u] && !first_building));
      }
      float v = MASKED;
      if (ok) {
        const float* p = j < N ? kr + (size_t)j * KD : endk;
        v = 0.f;
#pragma unroll 16
        for (int d = 0; d < KD; ++d) v += p[d] * q[d];
      }
      s[c] = v;
      m = fmaxf(m, v);
    }
    const int passes = itemp == 1.f ? 1 : 2;
    for (int p = 0; p < passes; ++p) {
      m = reduce<Max>(m, buf, mid);
      float z = 0.f;
#pragma unroll
      for (int c = 0; c < ROUNDS; ++c)
        if (c * WG + id <= N) z += expf(s[c] - m);
      const float lse = m + logf(reduce<Sum>(z, buf, mid));
      const float mul = p + 1 < passes ? itemp : 1.f;
      m = -INFINITY;
#pragma unroll
      for (int c = 0; c < ROUNDS; ++c)
        if (c * WG + id <= N) {
          s[c] = (s[c] - lse) * mul;
          m = fmaxf(m, s[c]);
        }
    }
    float best = -INFINITY, e = 0.f;
    int bi = N;
#pragma unroll
    for (int c = 0; c < ROUNDS; ++c) {
      const int j = c * WG + id;
      if (j > N) continue;
      e -= expf(s[c]) * s[c];
      const float v = noise ? s[c] - logf(-logf(noise[((size_t)k * B + r) * (N + 1) + j])) : s[c];
      if (v > best) {
        best = v;
        bi = j;
      }
    }
    esum += reduce<Sum>(e, buf, mid);
    const float top = reduce<Max>(best, buf, mid);
    at[id] = best == top ? bi : N + 1;
    __syncthreads();
    int pick = N + 1;
    for (int g = 0; g < WG; ++g) pick = min(pick, at[g]);
    __syncthreads();
    if (pick % WG == id) mid[0] = s[pick / WG];
    __syncthreads();
    lsum += mid[0];
    const bool is_end = pick == N;
    const float* p = is_end ? endk : kr + (size_t)pick * KD;
    if (id < KD) {
      key[id] = p[id];
      if (!is_end) total += p[id];
    }
    if (id == 0) chosen[(size_t)r * K + k] = pick;
    if (!is_end) {
      taken += 1.f;
      if (id == pick % WG) units[(size_t)r * N + pick] = true;
      if (k == 0) first_building = building[(size_t)r * N + pick];
    }
    ended = is_end;
    __syncthreads();
    if (ended) {
      ++k;
      break;
    }
    if (id < 3 * KD) {
      float a = bx[id], b = bh[id];
#pragma unroll 16
      for (int d = 0; d < KD; ++d) {
        a += wx[(size_t)id * KD + d] * key[d];
        b += wh[(size_t)id * KD + d] * q[d];
      }
      gx[id] = a;
      gh[id] = b;
    }
    __syncthreads();
    if (id < KD) {
      const float reset = sigmoid(gx[id] + gh[id]), z = sigmoid(gx[KD + id] + gh[KD + id]);
      const float cand = tanhf(gx[2 * KD + id] + reset * gh[2 * KD + id]);
      q[id] = z * q[id] + (1.f - z) * cand;
    }
    __syncthreads();
  }
  if (id < KD) sums[(size_t)r * KD + id] = total;
  if (id == 0) {
    for (; k < K; ++k) chosen[(size_t)r * K + k] = N;
    count[r] = taken;
    logp[r] = lsum;
    ent[r] = esum;
  }
}

void check(const torch::Tensor& t, torch::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape, name, ": contiguous GPU ", type, " of shape ", shape, ", got ", t.scalar_type(), " ", t.sizes());
}

}

std::vector<torch::Tensor> select_loop(torch::Tensor keys, torch::Tensor endk, torch::Tensor q0, torch::Tensor base, torch::Tensor building, torch::Tensor uses, torch::Tensor limit,
                                       std::optional<torch::Tensor> noise, torch::Tensor wx, torch::Tensor bx, torch::Tensor wh, torch::Tensor bh, int64_t K, double temp) {
  const c10::cuda::CUDAGuard guard(keys.device());
  TORCH_CHECK(keys.dim() == 3, "keys: [B, N, 64]");
  const int64_t B = keys.size(0), N = keys.size(1);
  TORCH_CHECK(B > 0 && N > 0 && N < 8 * WG && K > 0, "select: 0 < N < ", 8 * WG);
  const auto f = torch::kFloat, o = torch::kBool;
  check(keys, f, {B, N, KD}, "keys"), check(endk, f, {KD}, "end key"), check(q0, f, {B, KD}, "query"), check(base, o, {B, N}, "base"), check(building, o, {B, N}, "building");
  check(uses, o, {B}, "uses_select"), check(limit, torch::kLong, {B}, "max_select");
  check(wx, f, {3 * KD, KD}, "x.weight"), check(bx, f, {3 * KD}, "x.bias"), check(wh, f, {3 * KD, KD}, "h.weight"), check(bh, f, {3 * KD}, "h.bias");
  if (noise) check(*noise, f, {K * B * (N + 1)}, "noise");
  const auto opt = keys.options();
  auto chosen = torch::empty({B, K}, opt.dtype(torch::kLong)), units = torch::empty({B, N}, opt.dtype(o));
  auto sums = torch::empty({B, KD}, opt), count = torch::empty({B}, opt), logp = torch::empty({B}, opt), ent = torch::empty({B}, opt);
  const float itemp = temp <= 0 || std::abs(temp - 1.0) < 1e-6 ? 1.f : (float)(1.0 / temp);
  auto P = [](const torch::Tensor& t) { return t.data_ptr<float>(); };
  select_kernel<<<B, WG, 0, at::cuda::getCurrentCUDAStream()>>>(P(keys), P(endk), P(q0), base.data_ptr<bool>(), building.data_ptr<bool>(), uses.data_ptr<bool>(), limit.data_ptr<int64_t>(),
                                                               noise ? P(*noise) : nullptr, P(wx), P(bx), P(wh), P(bh), chosen.data_ptr<int64_t>(), units.data_ptr<bool>(), P(sums),
                                                               P(count), P(logp), P(ent), B, N, K, itemp);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {chosen, units, sums, count, logp, ent};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select", &select_loop, "fused autoregressive unit selection, no gradient");
}
