#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int T = 256;
constexpr int PER = 16;
constexpr int COPY = 8;
constexpr int CH = 32;

struct Part {
  float mean, m2;
};

__device__ __forceinline__ float block_sum(float* buf, int id, float v) {
  buf[id] = v;
  __syncthreads();
  for (int m = T / 2; m > 0; m /= 2) {
    if (id < m) buf[id] += buf[id + m];
    __syncthreads();
  }
  const float s = buf[0];
  __syncthreads();
  return s;
}

__global__ void __launch_bounds__(T) stat_kernel(const float* __restrict__ x, Part* __restrict__ out, int64_t size, int per) {
  __shared__ float buf[T];
  const int id = threadIdx.x;
  const float* p = x + (size_t)blockIdx.y * size + (size_t)blockIdx.x * per * T + id;
  float a[PER], s = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i)
    if (i < per) a[i] = p[(size_t)i * T], s += a[i];
  const float mean = block_sum(buf, id, s) / (per * T);
  s = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i)
    if (i < per) s += (a[i] - mean) * (a[i] - mean);
  const float m2 = block_sum(buf, id, s);
  if (id == 0) out[(size_t)blockIdx.y * gridDim.x + blockIdx.x] = {mean, m2};
}

__global__ void __launch_bounds__(T) apply_kernel(const float* x, const Part* __restrict__ part, const float* __restrict__ w, const float* __restrict__ b, float* out, int per, int gc, int hw, int groups,
                                                 float eps) {
  const int id = threadIdx.x, g = blockIdx.y, parts = gridDim.x, c0 = g % groups * gc;
  const int64_t size = (int64_t)gc * hw;
  const Part* p = part + (size_t)g * parts;
  float mean = 0.f, m2 = 0.f;
  for (int i = 0; i < parts; ++i) mean += p[i].mean;
  mean /= parts;
  for (int i = 0; i < parts; ++i) m2 += p[i].m2 + (p[i].mean - mean) * (p[i].mean - mean) * (per * T);
  const float inv = 1.f / sqrtf(m2 / size + eps);
  for (int i = 0; i < per; ++i) {
    const int64_t at = ((int64_t)blockIdx.x * per + i) * T + id;
    const int c = c0 + (int)(at / hw);
    const float y = (x[g * size + at] - mean) * inv * w[c] + b[c];
    out[g * size + at] = y <= 0.f ? 0.f : y;
  }
}

__global__ void __launch_bounds__(T) copy_kernel(const float* __restrict__ sp, float* __restrict__ out, int c0, int hw) {
  const int64_t have = (int64_t)c0 * hw, all = (int64_t)(c0 + CH) * hw;
  for (int i = 0; i < COPY; ++i) {
    const int64_t at = ((int64_t)blockIdx.x * COPY + i) * T + threadIdx.x;
    if (at >= all) return;
    out[blockIdx.y * all + at] = at < have ? sp[blockIdx.y * have + at] : 0.f;
  }
}

__global__ void __launch_bounds__(CH) mean_kernel(const float* __restrict__ v, const int64_t* __restrict__ cell, const bool* __restrict__ mask, float* __restrict__ out, int n, int c0, int hw) {
  const int id = threadIdx.x, i = blockIdx.x;
  const size_t row = (size_t)blockIdx.y * n;
  const bool* ok = mask + row;
  if (!ok[i]) return;
  const int64_t c = cell[row + i];
  for (int j = 0; j < i; ++j)
    if (ok[j] && cell[row + j] == c) return;
  float s = v[(row + i) * CH + id];
  int k = 1;
  for (int j = i + 1; j < n; ++j)
    if (ok[j] && cell[row + j] == c) s += v[(row + j) * CH + id], ++k;
  out[((size_t)blockIdx.y * (c0 + CH) + c0 + id) * hw + c] = s / k;
}

void check(const torch::Tensor& t, torch::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape, name, ": contiguous GPU ", type, " of shape ", shape, ", got ", t.scalar_type(), " ", t.sizes());
}

}

torch::Tensor spatial_norm_relu(torch::Tensor x, torch::Tensor w, torch::Tensor b, int64_t groups, double eps, bool inplace) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.dim() == 4 && x.numel() > 0 && groups > 0 && x.size(1) % groups == 0, "x: [B, C, H, W] and a divisor of C");
  const int64_t B = x.size(0), C = x.size(1), hw = x.size(2) * x.size(3), gc = C / groups, size = gc * hw, per = std::min<int64_t>(PER, size / T);
  TORCH_CHECK(per > 0 && size % (per * T) == 0, "group of ", size, " values does not split into blocks");
  check(x, torch::kFloat, {B, C, x.size(2), x.size(3)}, "x"), check(w, torch::kFloat, {C}, "w"), check(b, torch::kFloat, {C}, "b");
  const dim3 grid(size / (per * T), B * groups);
  auto part = torch::empty({(int64_t)grid.x * grid.y, 2}, x.options()), out = inplace ? x : torch::empty_like(x);
  const auto stream = at::cuda::getCurrentCUDAStream();
  stat_kernel<<<grid, T, 0, stream>>>(x.data_ptr<float>(), (Part*)part.data_ptr<float>(), size, per);
  apply_kernel<<<grid, T, 0, stream>>>(x.data_ptr<float>(), (Part*)part.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), per, gc, hw, groups, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor spatial_front(torch::Tensor sp, torch::Tensor v, torch::Tensor cell, torch::Tensor mask) {
  const c10::cuda::CUDAGuard guard(sp.device());
  TORCH_CHECK(sp.dim() == 4 && v.dim() == 3 && sp.numel() > 0 && v.numel() > 0, "sp: [B, C, H, W], v: [B, N, 32]");
  const int64_t B = sp.size(0), C = sp.size(1), hw = sp.size(2) * sp.size(3), N = v.size(1);
  check(sp, torch::kFloat, {B, C, sp.size(2), sp.size(3)}, "sp"), check(v, torch::kFloat, {B, N, CH}, "v");
  check(cell, torch::kLong, {B, N}, "cell"), check(mask, torch::kBool, {B, N}, "mask");
  auto out = torch::empty({B, C + CH, sp.size(2), sp.size(3)}, sp.options());
  const auto stream = at::cuda::getCurrentCUDAStream();
  copy_kernel<<<dim3(((C + CH) * hw + COPY * T - 1) / (COPY * T), B), T, 0, stream>>>(sp.data_ptr<float>(), out.data_ptr<float>(), C, hw);
  mean_kernel<<<dim3(N, B), CH, 0, stream>>>(v.data_ptr<float>(), cell.data_ptr<int64_t>(), mask.data_ptr<bool>(), out.data_ptr<float>(), N, C, hw);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("norm_relu", &spatial_norm_relu, "relu(group_norm(x)), f32, no gradient");
  m.def("front", &spatial_front, "map channels followed by the per-cell mean of unit vectors");
}
