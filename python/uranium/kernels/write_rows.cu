#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {

constexpr int BLOCK = 256;
constexpr int W = 32;
constexpr int OB = BLOCK / W;
constexpr int MAX_ROWS = 8;
constexpr int GROUPS = BLOCK / 2;

using bf = __nv_bfloat16;

__device__ __forceinline__ float wide(bf v) { return __bfloat162float(v); }
__device__ __forceinline__ float wide(float v) { return v; }
__device__ __forceinline__ void put(bf* to, float v) { *to = __float2bfloat16(v); }
__device__ __forceinline__ void put(float* to, float v) { *to = v; }

template <typename T>
struct Vec {
  static constexpr int N = 16 / sizeof(T);
  union {
    uint4 raw;
    T v[N];
  };
  __device__ __forceinline__ explicit Vec(const T* from) : raw(*reinterpret_cast<const uint4*>(from)) {}
};

__device__ __forceinline__ int active(const bool* on, int B, int* at) {
  int m = 0;
  for (int r = 0; r < B; ++r)
    if (on[r]) at[m++] = r;
  return m;
}

template <typename T>
__global__ void __launch_bounds__(BLOCK) forward_kernel(const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ b, const bool* __restrict__ on, T* __restrict__ y,
                                                       int B, int I, int O) {
  constexpr int N = Vec<T>::N;
  const int l = threadIdx.x % W, o = blockIdx.x * OB + threadIdx.x / W;
  if (o >= O) return;
  int at[MAX_ROWS];
  const int m = active(on, B, at);
  if (l < B && !on[l]) put(y + (size_t)l * O + o, 0.f);
  if (m == 0) return;
  float acc[MAX_ROWS] = {};
  for (int i = l * N; i < I; i += W * N) {
    const Vec<T> a(w + (size_t)o * I + i);
    for (int r = 0; r < m; ++r) {
      const Vec<T> v(x + (size_t)at[r] * I + i);
#pragma unroll
      for (int k = 0; k < N; ++k) acc[r] += wide(a.v[k]) * wide(v.v[k]);
    }
  }
  for (int r = 0; r < m; ++r) {
    float s = acc[r];
#pragma unroll
    for (int k = W / 2; k > 0; k /= 2) s += __shfl_xor_sync(0xffffffffu, s, k);
    if (l == 0) put(y + (size_t)at[r] * O + o, s + wide(b[o]));
  }
}

template <typename T>
__global__ void __launch_bounds__(BLOCK) backward_kernel(const T* __restrict__ dy, const T* __restrict__ w, const bool* __restrict__ on, T* __restrict__ dx, int B, int I, int O) {
  constexpr int N = Vec<T>::N, C = 2 * N, Q = 16;
  __shared__ float part[GROUPS][C];
  const int t = threadIdx.x, g = t / 2, c = t % 2, i0 = blockIdx.x * C;
  int at[MAX_ROWS];
  const int m = active(on, B, at);
  if (t < B * C && !on[t / C]) put(dx + (size_t)(t / C) * I + i0 + t % C, 0.f);
  if (m == 0) return;
  float acc[MAX_ROWS][N] = {};
  for (int o = g; o < O; o += GROUPS) {
    const Vec<T> a(w + (size_t)o * I + i0 + c * N);
    for (int r = 0; r < m; ++r) {
      const float d = wide(dy[(size_t)at[r] * O + o]);
#pragma unroll
      for (int k = 0; k < N; ++k) acc[r][k] += d * wide(a.v[k]);
    }
  }
  for (int r = 0; r < m; ++r) {
#pragma unroll
    for (int k = 0; k < N; ++k) part[g][c * N + k] = acc[r][k];
    __syncthreads();
    const int col = t % C, q = t / C;
    float s = 0.f;
    if (q < Q)
#pragma unroll
      for (int k = 0; k < GROUPS / Q; ++k) s += part[q + k * Q][col];
    __syncthreads();
    if (q < Q) part[q][col] = s;
    __syncthreads();
    if (q == 0) {
      s = 0.f;
#pragma unroll
      for (int k = 0; k < Q; ++k) s += part[k][col];
      put(dx + (size_t)at[r] * I + i0 + col, s);
    }
    __syncthreads();
  }
}

void check(const torch::Tensor& t, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape, name, ": contiguous GPU tensor of shape ", shape, ", got ", t.sizes());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 || type == torch::kBool, name, ": 16-byte alignment");
}

void sizes(const torch::Tensor& w, int64_t B) {
  const int64_t n = 16 / w.element_size();
  TORCH_CHECK(w.dim() == 2 && B > 0 && B <= MAX_ROWS && w.size(1) % (2 * n) == 0, "write_rows: weight ", w.sizes(), ", ", B, " rows");
}

template <typename F>
void typed(at::ScalarType t, F f) {
  if (t == torch::kBFloat16) f(bf{});
  else if (t == torch::kFloat) f(float{});
  else TORCH_CHECK(false, "write_rows: bf16 or f32, got ", t);
}

}

torch::Tensor forward(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor on) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t B = x.size(0), I = w.size(1), O = w.size(0);
  sizes(w, B);
  const auto type = w.scalar_type();
  check(x, type, {B, I}, "x"), check(w, type, {O, I}, "w"), check(b, type, {O}, "b"), check(on, torch::kBool, {B}, "on");
  auto y = torch::empty({B, O}, x.options());
  typed(type, [&](auto z) {
    using T = decltype(z);
    auto p = [](const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); };
    forward_kernel<T><<<(unsigned)((O + OB - 1) / OB), BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(p(x), p(w), p(b), on.data_ptr<bool>(), p(y), B, I, O);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return y;
}

torch::Tensor backward(torch::Tensor dy, torch::Tensor w, torch::Tensor on) {
  const c10::cuda::CUDAGuard guard(dy.device());
  const int64_t B = dy.size(0), I = w.size(1), O = w.size(0);
  sizes(w, B);
  const auto type = w.scalar_type();
  check(dy, type, {B, O}, "dy"), check(w, type, {O, I}, "w"), check(on, torch::kBool, {B}, "on");
  auto dx = torch::empty({B, I}, dy.options());
  typed(type, [&](auto z) {
    using T = decltype(z);
    auto p = [](const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); };
    backward_kernel<T><<<(unsigned)(I / (2 * Vec<T>::N)), BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(p(dy), p(w), on.data_ptr<bool>(), p(dx), B, I, O);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return dx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "x w^T + b for the rows that are on, zero for the others");
  m.def("backward", &backward, "dy w for the rows that are on, zero for the others");
}
