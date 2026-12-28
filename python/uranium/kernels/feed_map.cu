#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int BLOCK = 256;
constexpr int MAX_CHANNELS = 32;

enum Kind { STATIC, BITS, COUNT, AGE };

struct Channels {
  int kind[MAX_CHANNELS];
  int at[MAX_CHANNELS];
};

__global__ void __launch_bounds__(BLOCK) expand_kernel(const uint8_t* __restrict__ bits, const uint8_t* __restrict__ count, const float* __restrict__ age,
                                                      const uint8_t* __restrict__ stat, const int64_t* __restrict__ slot, const float* __restrict__ table,
                                                      float* __restrict__ out, Channels ch, int C, int cells, int n_bits, int n_count, int n_static, int64_t none) {
  const int c = blockIdx.x;
  const int64_t r = blockIdx.y;
  const int plane = cells / 8, kind = ch.kind[c], at = ch.at[c];
  const int64_t s = kind == STATIC ? slot[r] : 0;
  const uint8_t* b = kind == BITS ? bits + (r * n_bits + at) * plane : kind == STATIC && s != none ? stat + (s * n_static + at) * plane : nullptr;
  const uint8_t* n = kind == COUNT ? count + (r * n_count + at) * cells : nullptr;
  float4* to = reinterpret_cast<float4*>(out + (r * C + c) * cells);
  for (int i = threadIdx.x; i < cells / 4; i += BLOCK) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (kind == AGE) {
      v = reinterpret_cast<const float4*>(age + r * cells)[i];
    } else if (n) {
      const uchar4 k = reinterpret_cast<const uchar4*>(n)[i];
      v = make_float4(table[k.x], table[k.y], table[k.z], table[k.w]);
    } else if (b) {
      const int k = b[i / 2] >> (i % 2 * 4);
      v = make_float4(k & 1, k >> 1 & 1, k >> 2 & 1, k >> 3 & 1);
    }
    to[i] = v;
  }
}

__global__ void __launch_bounds__(BLOCK) unpack_kernel(const uint8_t* __restrict__ bits, uint8_t* __restrict__ out, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * BLOCK + threadIdx.x;
  if (i >= n) return;
  const unsigned b = bits[i];
  const auto four = [](unsigned k) { return (k & 1) | (k & 2) << 7 | (k & 4) << 14 | (k & 8) << 21; };
  reinterpret_cast<uint2*>(out)[i] = make_uint2(four(b & 15), four(b >> 4));
}

void check(const torch::Tensor& t, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape, name, ": contiguous GPU tensor of shape ", shape, ", got ", t.sizes());
}

}

torch::Tensor expand(torch::Tensor bits, torch::Tensor count, torch::Tensor age, torch::Tensor stat, torch::Tensor slot, torch::Tensor table, std::vector<int64_t> kind,
                     std::vector<int64_t> at, int64_t none) {
  const c10::cuda::CUDAGuard guard(bits.device());
  TORCH_CHECK(bits.dim() == 3 && count.dim() == 4 && stat.dim() == 3, "feed_map: bits [N, B, bytes], count [N, K, M, M], static [S, T, bytes]");
  const int64_t N = bits.size(0), M = count.size(3), cells = M * M, C = kind.size();
  TORCH_CHECK(cells % (4 * BLOCK) == 0 && bits.size(2) == cells / 8 && C > 0 && C <= MAX_CHANNELS && at.size() == (size_t)C, "feed_map: map side ", M, ", ", C, " channels");
  check(bits, torch::kByte, {N, bits.size(1), cells / 8}, "bits"), check(count, torch::kByte, {N, count.size(1), M, M}, "count"), check(age, torch::kFloat, {N, M, M}, "age");
  check(stat, torch::kByte, {stat.size(0), stat.size(1), cells / 8}, "static"), check(slot, torch::kLong, {N}, "slot"), check(table, torch::kFloat, {256}, "table");
  Channels ch{};
  for (int64_t c = 0; c < C; ++c) {
    const int64_t top[] = {stat.size(1), bits.size(1), count.size(1), 1};
    TORCH_CHECK(kind[c] >= STATIC && kind[c] <= AGE && at[c] >= 0 && at[c] < top[kind[c]], "feed_map: channel ", c);
    ch.kind[c] = kind[c], ch.at[c] = at[c];
  }
  auto out = torch::empty({N, C, M, M}, age.options());
  if (N == 0) return out;
  constexpr int64_t ROWS = 32768;
  for (int64_t r = 0; r < N; r += ROWS) {
    const unsigned rows = std::min(ROWS, N - r);
    expand_kernel<<<dim3(C, rows), BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        bits.data_ptr<uint8_t>() + r * bits.size(1) * cells / 8, count.data_ptr<uint8_t>() + r * count.size(1) * cells, age.data_ptr<float>() + r * cells, stat.data_ptr<uint8_t>(),
        slot.data_ptr<int64_t>() + r, table.data_ptr<float>(), out.data_ptr<float>() + r * C * cells, ch, C, cells, bits.size(1), count.size(1), stat.size(1), none);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

torch::Tensor unpack(torch::Tensor bits) {
  const c10::cuda::CUDAGuard guard(bits.device());
  TORCH_CHECK(bits.is_cuda() && bits.scalar_type() == torch::kByte && bits.is_contiguous(), "bits: contiguous u8 GPU tensor");
  auto shape = bits.sizes().vec();
  shape.back() *= 8;
  auto out = torch::empty(shape, bits.options());
  const int64_t n = bits.numel();
  if (n == 0) return out;
  unpack_kernel<<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(bits.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("expand", &expand, "map planes from the compact row");
  m.def("unpack", &unpack, "bits to 0/1 bytes, low bit first");
}
