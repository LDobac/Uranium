#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/PhiloxUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <curand_kernel.h>

namespace {

constexpr int BLOCK = 256;
constexpr int UNROLL = 4;

template <int VEC>
__global__ void __launch_bounds__(BLOCK) mask_kernel(const int64_t* __restrict__ order, bool* __restrict__ out, int64_t total, int64_t rows, int64_t used, int64_t line,
                                                    int64_t span, int64_t layer_step, float p, at::PhiloxCudaState rng) {
  const int64_t v = (int64_t)blockIdx.x * BLOCK + threadIdx.x;
  if (v >= total) return;
  auto [seed, offset] = at::cuda::philox::unpack(rng);
  const int64_t q = v % used, row = v / used, at = order[row % rows] * line + q;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, at % span, offset + row / rows * layer_step + at / span * VEC, &state);
  bool* to = out + v * VEC;
#pragma unroll
  for (int k = 0; k < VEC / UNROLL; ++k) {
    const float4 u = curand_uniform4(&state);
    *reinterpret_cast<uchar4*>(to + k * UNROLL) = make_uchar4(u.x < p, u.y < p, u.z < p, u.w < p);
  }
}

}

std::vector<torch::Tensor> drop_mask(torch::Tensor order, std::vector<int64_t> widths, int64_t n, int64_t c, double drop, int64_t layers, int64_t vec) {
  const c10::cuda::CUDAGuard guard(order.device());
  TORCH_CHECK(order.is_cuda() && order.scalar_type() == torch::kLong && order.dim() == 1 && order.is_contiguous(), "order: contiguous i64 GPU row index");
  const int64_t R = order.numel(), G = widths.size();
  TORCH_CHECK(R > 0 && G > 0 && R % G == 0 && n > 0 && c > 0 && c % 8 == 0 && layers > 0 && drop > 0 && drop < 1 && (vec == 4 || vec == 8), "drop_mask: bad arguments");
  const int64_t nelem = R * n * c, size = R / G;
  TORCH_CHECK(nelem <= std::numeric_limits<int32_t>::max(), "drop_mask: ", nelem, " elements do not fit 32-bit indexing");
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  const int64_t grid = std::min<int64_t>((int64_t)prop->multiProcessorCount * (prop->maxThreadsPerMultiProcessor / BLOCK), (nelem + BLOCK - 1) / BLOCK);
  const int64_t step = ((nelem - 1) / (BLOCK * grid * UNROLL) + 1) * UNROLL;
  auto gen = at::cuda::detail::getDefaultCUDAGenerator();
  at::PhiloxCudaState rng;
  {
    std::lock_guard<std::mutex> lock(gen.mutex());
    rng = at::check_generator<at::CUDAGeneratorImpl>(gen)->philox_cuda_state(step * layers);
  }
  const float p = (float)(1. - drop);
  auto stream = at::cuda::getCurrentCUDAStream();
  std::vector<torch::Tensor> out;
  for (int64_t g = 0; g < G; ++g) {
    const int64_t k = widths[g];
    TORCH_CHECK(k > 0 && k <= n, "drop_mask: width ", k, " of ", n);
    auto m = torch::empty({layers, size, k, c}, order.options().dtype(torch::kBool));
    const int64_t total = m.numel() / vec;
    const auto* o = order.data_ptr<int64_t>() + g * size;
    const unsigned blocks = (total + BLOCK - 1) / BLOCK;
    if (vec == 8) mask_kernel<8><<<blocks, BLOCK, 0, stream>>>(o, m.data_ptr<bool>(), total, size, k * c / vec, n * c / vec, BLOCK * grid, step, p, rng);
    else mask_kernel<4><<<blocks, BLOCK, 0, stream>>>(o, m.data_ptr<bool>(), total, size, k * c / vec, n * c / vec, BLOCK * grid, step, p, rng);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    out.push_back(m);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("masks", &drop_mask, "dropout keep masks of the rows and columns in use, the bits F.dropout draws on ones");
}
