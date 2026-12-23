#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int T = 256;
constexpr int DH = 32;
constexpr int NP = T / DH;
constexpr int MAX_WIDTH = 512;
constexpr int MAX_UNITS = 2048;
constexpr float MASKED = -1e9f;

__device__ __forceinline__ float larger(float a, float b) { return b > a || b != b ? b : a; }

template <bool MAX>
__device__ __forceinline__ float reduce(float* buf, int id, float v) {
  buf[id] = v;
  __syncthreads();
  for (int m = T / 2; m > 0; m /= 2) {
    if (id < m) buf[id] = MAX ? larger(buf[id], buf[id + m]) : buf[id] + buf[id + m];
    __syncthreads();
  }
  const float s = buf[0];
  __syncthreads();
  return s;
}

__global__ void __launch_bounds__(T) bypass_kernel(const float* __restrict__ q, const float* __restrict__ e, const bool* __restrict__ mask, const float* __restrict__ kw, const float* __restrict__ kb,
                                                   const float* __restrict__ vw, const float* __restrict__ vb, float* __restrict__ out, int N, int D, float scale) {
  __shared__ float buf[T];
  __shared__ float vec[MAX_WIDTH];
  __shared__ float wt[MAX_UNITS];
  const int id = threadIdx.x, first = blockIdx.x * DH;
  const size_t r = blockIdx.y, at = r * gridDim.x * DH + first;
  const float* ep = e + r * N * D;
  const bool* ok = mask + r * N;
  const float *kp = kw + (size_t)first * D, *vp = vw + (size_t)first * D;
  float shift = 0.f;
  for (int i = 0; i < DH; ++i) shift += q[at + i] * kb[first + i];
  for (int j = id; j < D; j += T) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < DH; ++i) a += q[at + i] * kp[(size_t)i * D + j];
    vec[j] = a;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int n = id; n < N; n += T) {
    float s = MASKED;
    if (ok[n]) {
      const float* p = ep + (size_t)n * D;
      s = shift;
#pragma unroll 16
      for (int j = 0; j < D; ++j) s += p[j] * vec[j];
      s *= scale;
    }
    wt[n] = s;
    m = larger(m, s);
  }
  m = reduce<true>(buf, id, m);
  const bool any = m != MASKED;
  float z = 0.f;
  for (int n = id; n < N; n += T) z += expf(wt[n] - m);
  z = reduce<false>(buf, id, z);
  for (int n = id; n < N; n += T) wt[n] = any && ok[n] ? expf(wt[n] - m) / z : 0.f;
  __syncthreads();
  float c[MAX_WIDTH / T];
#pragma unroll
  for (int k = 0; k < MAX_WIDTH / T; ++k) c[k] = 0.f;
  for (int n = 0; n < N; ++n) {
    const float a = wt[n];
    if (a == 0.f) continue;
#pragma unroll
    for (int k = 0; k < MAX_WIDTH / T; ++k)
      if (k * T + id < D) c[k] += a * ep[(size_t)n * D + k * T + id];
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < MAX_WIDTH / T; ++k)
    if (k * T + id < D) vec[k * T + id] = c[k];
  __syncthreads();
  const int i = id % DH;
  float a = 0.f;
  for (int j = id / DH; j < D; j += NP) a += vp[(size_t)i * D + j] * vec[j];
  buf[id] = a;
  __syncthreads();
  if (id < DH) {
    float y = any ? vb[first + i] : 0.f;
#pragma unroll
    for (int p = 0; p < NP; ++p) y += buf[p * DH + i];
    out[at + i] = y;
  }
}

void check(const torch::Tensor& t, torch::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape, name, ": contiguous GPU ", type, " of shape ", shape, ", got ", t.scalar_type(), " ", t.sizes());
}

}

torch::Tensor bypass_attend(torch::Tensor q, torch::Tensor e, torch::Tensor mask, torch::Tensor kw, torch::Tensor kb, torch::Tensor vw, torch::Tensor vb) {
  const c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.dim() == 2 && e.dim() == 3 && e.numel() > 0, "q: [B, width], e: [B, N, D]");
  const int64_t B = q.size(0), O = q.size(1), N = e.size(1), D = e.size(2);
  TORCH_CHECK(O > 0 && O % DH == 0 && N <= MAX_UNITS && D <= MAX_WIDTH, "bypass: heads of width ", DH, ", at most ", MAX_UNITS, " units of width ", MAX_WIDTH);
  check(q, torch::kFloat, {B, O}, "q"), check(e, torch::kFloat, {B, N, D}, "e"), check(mask, torch::kBool, {B, N}, "mask");
  check(kw, torch::kFloat, {O, D}, "k.weight"), check(kb, torch::kFloat, {O}, "k.bias"), check(vw, torch::kFloat, {O, D}, "v.weight"), check(vb, torch::kFloat, {O}, "v.bias");
  auto out = torch::empty_like(q);
  auto P = [](const torch::Tensor& t) { return t.data_ptr<float>(); };
  bypass_kernel<<<dim3(O / DH, B), T, 0, at::cuda::getCurrentCUDAStream()>>>(P(q), P(e), mask.data_ptr<bool>(), P(kw), P(kb), P(vw), P(vb), P(out), N, D, 1.f / sqrtf((float)DH));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attend", &bypass_attend, "bypass attention of one act step, query folded into the key weights, no gradient");
}
