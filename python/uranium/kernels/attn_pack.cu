#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int DH = 32;
constexpr int BQ = 64;
constexpr int BK = 64;
constexpr int NB_MAX = 64;
constexpr float MASKED = -1e9f;

struct Tile {
  int token, n, first, pair;
};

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("buckets", &pack_buckets, "distance and owner buckets of packed rows");
  m.def("attention", &pack_attention, "fused attention with the distance bias over packed rows, no gradient");
}
