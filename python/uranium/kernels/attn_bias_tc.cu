#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <mma.h>

namespace {

using bf = __nv_bfloat16;

constexpr int DH = 32;
constexpr int BQ = 64;
constexpr int BK = 64;
constexpr int NB_MAX = 64;
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;
constexpr int ROWS = 16;
constexpr int LDT = DH + 8;
constexpr int LDS = BK + 4;
constexpr int LDP = BK + 8;
constexpr int BUF = ROWS * LDP;
constexpr int BSB = BK + 4;
constexpr int COLS = BK / 2;
constexpr float MASKED = -1e9f;
constexpr unsigned FULL = 0xffffffffu;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using namespace nvcuda;
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, bf, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, bf, wmma::col_major> FragBT;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, bf, wmma::row_major> FragB;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragC;

__device__ __forceinline__ void stage_rows(bf* dst, const bf* src, int r0, int N, int lane) {
  for (int t = lane; t < ROWS * DH; t += 32) {
    const int rr = t / DH, d = t % DH, i = r0 + rr;
    dst[rr * LDT + d] = i < N ? src[(size_t)i * DH + d] : __float2bfloat16(0.f);
  }
}

__device__ __forceinline__ void load_tile(bf* dst, const bf* src, int r0, int N) {
  for (int t = threadIdx.x; t < BK * DH; t += THREADS) {
    const int rr = t / DH, d = t % DH, i = r0 + rr;
    dst[rr * LDT + d] = i < N ? src[(size_t)i * DH + d] : __float2bfloat16(0.f);
  }
}

__device__ __forceinline__ void rows_times_tile_t(float* buf, const FragA* a, const bf* tile) {
#pragma unroll
  for (int n = 0; n < BK / 16; ++n) {
    FragC c;
    wmma::fill_fragment(c, 0.f);
#pragma unroll
    for (int kk = 0; kk < DH / 16; ++kk) {
      FragBT b;
      wmma::load_matrix_sync(b, tile + n * 16 * LDT + kk * 16, LDT);
      wmma::mma_sync(c, a[kk], b, c);
    }
    wmma::store_matrix_sync(buf + n * 16, c, LDS, wmma::mem_row_major);
  }
}

__device__ __forceinline__ void split_store(bf* hi, bf* lo, int r, int hf, const float* x) {
#pragma unroll
  for (int t = 0; t < COLS; ++t) {
    const int c = hf + 2 * t;
    const bf h = __float2bfloat16(x[t]);
    hi[r * LDP + c] = h;
    lo[r * LDP + c] = __float2bfloat16(x[t] - __bfloat162float(h));
  }
}

__device__ __forceinline__ void split_times_tile(FragC* acc, const bf* hi, const bf* lo, const bf* tile) {
#pragma unroll
  for (int n = 0; n < DH / 16; ++n) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      FragB b;
      wmma::load_matrix_sync(b, tile + kk * 16 * LDT + n * 16, LDT);
      FragA a;
      wmma::load_matrix_sync(a, hi + kk * 16, LDP);
      wmma::mma_sync(acc[n], a, b, acc[n]);
      wmma::load_matrix_sync(a, lo + kk * 16, LDP);
      wmma::mma_sync(acc[n], a, b, acc[n]);
    }
  }
}
#endif

__global__ void __launch_bounds__(THREADS) fwd_tc(const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
                                                  const uint8_t* __restrict__ bucket, const float* __restrict__ table, const bool* __restrict__ key_ok,
                                                  bf* __restrict__ out, float* __restrict__ stats, int H, int N, int NB, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int i0 = blockIdx.x * BQ;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 2, hf = lane % 2;
  const int i = i0 + w * ROWS + r;
  __shared__ __align__(32) bf ks[BK * LDT];
  __shared__ __align__(32) bf vs[BK * LDT];
  __shared__ __align__(32) float bufs[WARPS * BUF];
  __shared__ uint8_t bk[BQ * BSB];
  __shared__ float tab[NB_MAX];
  __shared__ bool ok[BK];
  float* buf = bufs + w * BUF;
  bf* ph = reinterpret_cast<bf*>(buf);
  bf* pl = ph + ROWS * LDP;
  for (int t = threadIdx.x; t < NB; t += THREADS) tab[t] = table[t * H + h];
  const size_t base = (size_t)bh * N * DH;
  stage_rows(ph, q + base, i0 + w * ROWS, N, lane);
  __syncwarp();
  FragA qa[DH / 16];
#pragma unroll
  for (int kk = 0; kk < DH / 16; ++kk) wmma::load_matrix_sync(qa[kk], ph + kk * 16, LDT);
  float o[DH / 2];
#pragma unroll
  for (int d = 0; d < DH / 2; ++d) o[d] = 0.f;
  float m = -INFINITY, l = 0.f;
  for (int j0 = 0; j0 < N; j0 += BK) {
    __syncthreads();
    load_tile(ks, k + base, j0, N);
    load_tile(vs, v + base, j0, N);
    for (int t = threadIdx.x; t < BK; t += THREADS) ok[t] = j0 + t < N && key_ok[(size_t)b * N + j0 + t];
    for (int t = threadIdx.x; t < BQ * BK; t += THREADS) {
      const int ii = t / BK, jj = t % BK;
      bk[ii * BSB + jj] = (i0 + ii < N && j0 + jj < N) ? bucket[((size_t)b * N + i0 + ii) * N + j0 + jj] : 0;
    }
    __syncthreads();
    rows_times_tile_t(buf, qa, ks);
    __syncwarp();
    const int jn = min(BK, N - j0);
    const uint8_t* bkr = bk + (w * ROWS + r) * BSB;
    float p[COLS];
    float mx = -INFINITY;
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      const int c = hf + 2 * t;
      float s = -INFINITY;
      if (c < jn) s = ok[c] ? buf[r * LDS + c] * scale + tab[bkr[c]] : MASKED;
      p[t] = s;
      mx = fmaxf(mx, s);
    }
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
    const float mn = fmaxf(m, mx), corr = expf(m - mn);
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      p[t] = hf + 2 * t < jn ? expf(p[t] - mn) : 0.f;
      sum += p[t];
    }
    sum += __shfl_xor_sync(FULL, sum, 1);
    l = l * corr + sum;
    m = mn;
    __syncwarp();
    split_store(ph, pl, r, hf, p);
    __syncwarp();
    FragC pv[DH / 16];
#pragma unroll
    for (int n = 0; n < DH / 16; ++n) wmma::fill_fragment(pv[n], 0.f);
    split_times_tile(pv, ph, pl, vs);
    __syncwarp();
#pragma unroll
    for (int n = 0; n < DH / 16; ++n) wmma::store_matrix_sync(buf + n * 16, pv[n], LDS, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int d = 0; d < DH / 2; ++d) o[d] = o[d] * corr + buf[r * LDS + hf * (DH / 2) + d];
  }
  if (i < N) {
    const float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < DH / 2; ++d) out[base + (size_t)i * DH + hf * (DH / 2) + d] = __float2bfloat16(o[d] * inv);
    if (hf == 0) {
      stats[((size_t)bh * N + i) * 2] = m;
      stats[((size_t)bh * N + i) * 2 + 1] = inv;
    }
  }
#else
  __trap();
#endif
}

__global__ void __launch_bounds__(THREADS) bwd_q_tc(const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
                                                    const uint8_t* __restrict__ bucket, const float* __restrict__ table, const bool* __restrict__ key_ok,
                                                    const bf* __restrict__ dout, const float* __restrict__ stats, const float* __restrict__ delta,
                                                    bf* __restrict__ dq, float* __restrict__ dtab_part, int H, int N, int NB, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int i0 = blockIdx.x * BQ;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 2, hf = lane % 2;
  const int i = i0 + w * ROWS + r;
  const bool row = i < N;
  __shared__ __align__(32) bf ks[BK * LDT];
  __shared__ __align__(32) bf vs[BK * LDT];
  __shared__ __align__(32) float bufs[WARPS * BUF];
  __shared__ float tab[NB_MAX];
  __shared__ bool ok[BK];
  extern __shared__ float slots[];
  float* buf = bufs + w * BUF;
  bf* ph = reinterpret_cast<bf*>(buf);
  bf* pl = ph + ROWS * LDP;
  for (int t = threadIdx.x; t < NB; t += THREADS) tab[t] = table[t * H + h];
  for (int t = threadIdx.x; t < NB * THREADS; t += THREADS) slots[t] = 0.f;
  float* mine = slots + threadIdx.x;
  const size_t base = (size_t)bh * N * DH;
  stage_rows(ph, q + base, i0 + w * ROWS, N, lane);
  __syncwarp();
  FragA qa[DH / 16], da[DH / 16];
#pragma unroll
  for (int kk = 0; kk < DH / 16; ++kk) wmma::load_matrix_sync(qa[kk], ph + kk * 16, LDT);
  __syncwarp();
  stage_rows(ph, dout + base, i0 + w * ROWS, N, lane);
  __syncwarp();
#pragma unroll
  for (int kk = 0; kk < DH / 16; ++kk) wmma::load_matrix_sync(da[kk], ph + kk * 16, LDT);
  const float M = row ? stats[((size_t)bh * N + i) * 2] : 0.f, LI = row ? stats[((size_t)bh * N + i) * 2 + 1] : 0.f;
  const float D = row ? delta[(size_t)bh * N + i] : 0.f;
  const uint8_t* brow = bucket + ((size_t)b * N + (row ? i : 0)) * N;
  FragC dqc[DH / 16];
#pragma unroll
  for (int n = 0; n < DH / 16; ++n) wmma::fill_fragment(dqc[n], 0.f);
  for (int j0 = 0; j0 < N; j0 += BK) {
    __syncthreads();
    load_tile(ks, k + base, j0, N);
    load_tile(vs, v + base, j0, N);
    for (int t = threadIdx.x; t < BK; t += THREADS) ok[t] = j0 + t < N && key_ok[(size_t)b * N + j0 + t];
    __syncthreads();
    rows_times_tile_t(buf, qa, ks);
    __syncwarp();
    const int jn = min(BK, N - j0);
    float p[COLS];
    int bu[COLS];
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      const int c = hf + 2 * t;
      const bool live = row && c < jn && ok[c];
      bu[t] = live ? brow[j0 + c] : 0;
      p[t] = live ? expf(buf[r * LDS + c] * scale + tab[bu[t]] - M) * LI : 0.f;
    }
    __syncwarp();
    rows_times_tile_t(buf, da, vs);
    __syncwarp();
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      const int c = hf + 2 * t;
      if (row && c < jn && ok[c]) {
        const float ds = p[t] * (buf[r * LDS + c] - D);
        if (bu[t] < NB) mine[bu[t] * THREADS] += ds;
        p[t] = ds;
      } else {
        p[t] = 0.f;
      }
    }
    __syncwarp();
    split_store(ph, pl, r, hf, p);
    __syncwarp();
    split_times_tile(dqc, ph, pl, ks);
  }
  __syncwarp();
#pragma unroll
  for (int n = 0; n < DH / 16; ++n) wmma::store_matrix_sync(buf + n * 16, dqc[n], LDS, wmma::mem_row_major);
  __syncwarp();
  if (row) {
#pragma unroll
    for (int d = 0; d < DH / 2; ++d) dq[base + (size_t)i * DH + hf * (DH / 2) + d] = __float2bfloat16(buf[r * LDS + hf * (DH / 2) + d] * scale);
  }
  __syncthreads();
  float* red = bufs;
  for (int t = 0; t < NB; ++t) {
    float s = mine[t * THREADS];
#pragma unroll
    for (int o = 16; o > 0; o /= 2) s += __shfl_xor_sync(FULL, s, o);
    if (lane == 0) red[w * NB_MAX + t] = s;
  }
  __syncthreads();
  for (int t = threadIdx.x; t < NB; t += THREADS) {
    float s = 0.f;
#pragma unroll
    for (int u = 0; u < WARPS; ++u) s += red[u * NB_MAX + t];
    dtab_part[((size_t)blockIdx.x * gridDim.y + bh) * NB + t] = s;
  }
#else
  __trap();
#endif
}

__global__ void __launch_bounds__(THREADS) bwd_kv_tc(const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
                                                     const uint8_t* __restrict__ bucket, const float* __restrict__ table, const bool* __restrict__ key_ok,
                                                     const bf* __restrict__ dout, const float* __restrict__ stats, const float* __restrict__ delta,
                                                     bf* __restrict__ dk, bf* __restrict__ dv, int H, int N, int NB, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int j0 = blockIdx.x * BQ;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 2, hf = lane % 2;
  const int j = j0 + w * ROWS + r;
  const bool col = j < N;
  const bool okj = col && key_ok[(size_t)b * N + j];
  __shared__ __align__(32) bf qs[BK * LDT];
  __shared__ __align__(32) bf dos[BK * LDT];
  __shared__ __align__(32) float bufs[WARPS * BUF];
  __shared__ uint8_t bk[BK * BSB];
  __shared__ float ms[BK];
  __shared__ float li[BK];
  __shared__ float dl[BK];
  __shared__ float tab[NB_MAX];
  float* buf = bufs + w * BUF;
  bf* ph = reinterpret_cast<bf*>(buf);
  bf* pl = ph + ROWS * LDP;
  for (int t = threadIdx.x; t < NB; t += THREADS) tab[t] = table[t * H + h];
  const size_t base = (size_t)bh * N * DH;
  stage_rows(ph, k + base, j0 + w * ROWS, N, lane);
  __syncwarp();
  FragA ka[DH / 16], va[DH / 16];
#pragma unroll
  for (int kk = 0; kk < DH / 16; ++kk) wmma::load_matrix_sync(ka[kk], ph + kk * 16, LDT);
  __syncwarp();
  stage_rows(ph, v + base, j0 + w * ROWS, N, lane);
  __syncwarp();
#pragma unroll
  for (int kk = 0; kk < DH / 16; ++kk) wmma::load_matrix_sync(va[kk], ph + kk * 16, LDT);
  FragC dkc[DH / 16], dvc[DH / 16];
#pragma unroll
  for (int n = 0; n < DH / 16; ++n) {
    wmma::fill_fragment(dkc[n], 0.f);
    wmma::fill_fragment(dvc[n], 0.f);
  }
  const int jl = w * ROWS + r;
  for (int i0 = 0; i0 < N; i0 += BK) {
    __syncthreads();
    load_tile(qs, q + base, i0, N);
    load_tile(dos, dout + base, i0, N);
    for (int t = threadIdx.x; t < BK; t += THREADS) {
      const int i = i0 + t;
      ms[t] = i < N ? stats[((size_t)bh * N + i) * 2] : 0.f;
      li[t] = i < N ? stats[((size_t)bh * N + i) * 2 + 1] : 0.f;
      dl[t] = i < N ? delta[(size_t)bh * N + i] : 0.f;
    }
    for (int t = threadIdx.x; t < BK * BQ; t += THREADS) {
      const int ii = t / BQ, jj = t % BQ;
      bk[ii * BSB + jj] = (i0 + ii < N && j0 + jj < N) ? bucket[((size_t)b * N + i0 + ii) * N + j0 + jj] : 0;
    }
    __syncthreads();
    rows_times_tile_t(buf, ka, qs);
    __syncwarp();
    const int in = min(BK, N - i0);
    float p[COLS];
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      const int c = hf + 2 * t;
      float x = 0.f;
      if (c < in) {
        const float s = okj ? buf[r * LDS + c] * scale + tab[bk[c * BSB + jl]] : MASKED;
        x = expf(s - ms[c]) * li[c];
      }
      p[t] = x;
    }
    __syncwarp();
    split_store(ph, pl, r, hf, p);
    __syncwarp();
    split_times_tile(dvc, ph, pl, dos);
    __syncwarp();
    rows_times_tile_t(buf, va, dos);
    __syncwarp();
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      const int c = hf + 2 * t;
      p[t] = (okj && c < in) ? p[t] * (buf[r * LDS + c] - dl[c]) : 0.f;
    }
    __syncwarp();
    split_store(ph, pl, r, hf, p);
    __syncwarp();
    split_times_tile(dkc, ph, pl, qs);
  }
  __syncwarp();
#pragma unroll
  for (int n = 0; n < DH / 16; ++n) wmma::store_matrix_sync(buf + n * 16, dkc[n], LDS, wmma::mem_row_major);
  __syncwarp();
  if (col) {
#pragma unroll
    for (int d = 0; d < DH / 2; ++d) dk[base + (size_t)j * DH + hf * (DH / 2) + d] = __float2bfloat16(buf[r * LDS + hf * (DH / 2) + d] * scale);
  }
  __syncwarp();
#pragma unroll
  for (int n = 0; n < DH / 16; ++n) wmma::store_matrix_sync(buf + n * 16, dvc[n], LDS, wmma::mem_row_major);
  __syncwarp();
  if (col) {
#pragma unroll
    for (int d = 0; d < DH / 2; ++d) dv[base + (size_t)j * DH + hf * (DH / 2) + d] = __float2bfloat16(buf[r * LDS + hf * (DH / 2) + d]);
  }
#else
  __trap();
#endif
}

void check(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& bucket, const torch::Tensor& table, const torch::Tensor& key_ok) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dim() == 4 && q.size(3) == DH && q.scalar_type() == torch::kBFloat16, "q: contiguous bf16 [B, H, N, 32] on the GPU");
  TORCH_CHECK(k.is_contiguous() && k.sizes() == q.sizes() && k.scalar_type() == q.scalar_type(), "k: like q");
  TORCH_CHECK(v.is_contiguous() && v.sizes() == q.sizes() && v.scalar_type() == q.scalar_type(), "v: like q");
  TORCH_CHECK(at::cuda::getDeviceProperties(q.get_device())->major >= 8, "attn_bias_tc needs bf16 tensor cores (sm80+)");
  const auto B = q.size(0), N = q.size(2);
  TORCH_CHECK(bucket.scalar_type() == torch::kUInt8 && bucket.is_contiguous() && bucket.sizes() == torch::IntArrayRef({B, N, N}), "bucket: contiguous uint8 [B, N, N], values below the table rows");
  TORCH_CHECK(table.scalar_type() == torch::kFloat && table.is_contiguous() && table.dim() == 2 && table.size(0) <= NB_MAX && table.size(1) == q.size(1), "table: f32 [NB <= 64, H]");
  TORCH_CHECK(key_ok.scalar_type() == torch::kBool && key_ok.is_contiguous() && key_ok.sizes() == torch::IntArrayRef({B, N}), "key_ok: contiguous bool [B, N]");
  for (const auto* x : {&k, &v, &bucket, &table, &key_ok}) TORCH_CHECK(x->device() == q.device(), "attn_bias_tc: all inputs on the device of q");
}

const bf* ptr(const torch::Tensor& x) { return reinterpret_cast<const bf*>(x.data_ptr<at::BFloat16>()); }
bf* mut(torch::Tensor& x) { return reinterpret_cast<bf*>(x.data_ptr<at::BFloat16>()); }

}

std::vector<torch::Tensor> attn_bias_tc_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bucket, torch::Tensor table, torch::Tensor key_ok, double scale) {
  check(q, k, v, bucket, table, key_ok);
  const c10::cuda::CUDAGuard guard(q.device());
  const int B = q.size(0), H = q.size(1), N = q.size(2), NB = table.size(0);
  auto out = torch::empty_like(q);
  auto stats = torch::empty({B, H, N, 2}, q.options().dtype(torch::kFloat));
  const dim3 grid((N + BQ - 1) / BQ, B * H);
  fwd_tc<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(ptr(q), ptr(k), ptr(v), bucket.data_ptr<uint8_t>(), table.data_ptr<float>(), key_ok.data_ptr<bool>(),
                                                                 mut(out), stats.data_ptr<float>(), H, N, NB, (float)scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, stats};
}

std::vector<torch::Tensor> attn_bias_tc_bwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bucket, torch::Tensor table, torch::Tensor key_ok,
                                            torch::Tensor dout, torch::Tensor stats, torch::Tensor delta, double scale) {
  check(q, k, v, bucket, table, key_ok);
  TORCH_CHECK(dout.is_contiguous() && dout.sizes() == q.sizes() && dout.scalar_type() == q.scalar_type(), "dout: like q");
  TORCH_CHECK(stats.is_contiguous() && stats.scalar_type() == torch::kFloat && stats.sizes() == torch::IntArrayRef({q.size(0), q.size(1), q.size(2), 2}), "stats: contiguous f32 [B, H, N, 2]");
  TORCH_CHECK(delta.is_contiguous() && delta.scalar_type() == torch::kFloat && delta.sizes() == torch::IntArrayRef({q.size(0), q.size(1), q.size(2)}), "delta: contiguous f32 [B, H, N]");
  for (const auto* x : {&dout, &stats, &delta}) TORCH_CHECK(x->device() == q.device(), "attn_bias_tc: all inputs on the device of q");
  const c10::cuda::CUDAGuard guard(q.device());
  const int B = q.size(0), H = q.size(1), N = q.size(2), NB = table.size(0);
  auto dq = torch::empty_like(q), dk = torch::empty_like(q), dv = torch::empty_like(q);
  const dim3 grid((N + BQ - 1) / BQ, B * H);
  auto part = torch::empty({(long)grid.x, (long)B * H, NB}, q.options().dtype(torch::kFloat));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int dyn = NB * THREADS * (int)sizeof(float);
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, bwd_q_tc));
  if (attr.sharedSizeBytes + dyn > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(bwd_q_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  bwd_q_tc<<<grid, THREADS, dyn, stream>>>(ptr(q), ptr(k), ptr(v), bucket.data_ptr<uint8_t>(), table.data_ptr<float>(), key_ok.data_ptr<bool>(), ptr(dout),
                                           stats.data_ptr<float>(), delta.data_ptr<float>(), mut(dq), part.data_ptr<float>(), H, N, NB, (float)scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  bwd_kv_tc<<<grid, THREADS, 0, stream>>>(ptr(q), ptr(k), ptr(v), bucket.data_ptr<uint8_t>(), table.data_ptr<float>(), key_ok.data_ptr<bool>(), ptr(dout),
                                          stats.data_ptr<float>(), delta.data_ptr<float>(), mut(dk), mut(dv), H, N, NB, (float)scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto dtable = part.view({(long)grid.x, B, H, NB}).sum({0, 1}).t().contiguous();
  return {dq, dk, dv, dtable};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &attn_bias_tc_fwd, "fused attention with the gathered distance bias on bf16 tensor cores, forward (training only, CUDA sm80+)");
  m.def("bwd", &attn_bias_tc_bwd, "fused attention with the gathered distance bias on bf16 tensor cores, backward (training only, CUDA sm80+)");
}
