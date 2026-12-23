#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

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

struct Loop {
  std::vector<const float*> blocks, adds, head;
  const float *emb, *pos, *noise;
  const int *offs, *bins;
  std::vector<std::tuple<int64_t, int64_t, int64_t>> ranges;
  float *x, *q, *y, *z, *f, *kc, *vc, *lg;
  int64_t* out;
  int64_t R, B, V, bmax, width, slots;
  float itemp;
};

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
                          torch::Tensor offs, torch::Tensor bins, std::vector<std::tuple<int64_t, int64_t, int64_t>> ranges, std::optional<torch::Tensor> noise, int64_t bmax, double temp) {
  const c10::cuda::CUDAGuard guard(x0.device());
  const int64_t R = x0.size(0), T = ranges.size(), V = bins.numel(), B = blocks.size() / BLOCK_TENSORS;
  check(x0, {R, D}, "x0");
  TORCH_CHECK(R > 0 && B > 0 && blocks.size() == (size_t)(B * BLOCK_TENSORS), "blocks: ", BLOCK_TENSORS, " tensors per block");
  TORCH_CHECK(adds.empty() || adds.size() == (size_t)B, "adds: none or one per block");
  TORCH_CHECK(T > 0 && T <= MAX_SLOTS, "tokens: at most ", MAX_SLOTS);
  for (int64_t b = 0; b < B; ++b) {
    const auto* p = &blocks[b * BLOCK_TENSORS];
    check(p[0], {D}, "ln1.weight"), check(p[1], {D}, "ln1.bias"), check(p[2], {3 * D, D}, "qkv.weight"), check(p[3], {3 * D}, "qkv.bias");
    check(p[4], {D, D}, "o.weight"), check(p[5], {D}, "o.bias"), check(p[6], {D}, "ln2.weight"), check(p[7], {D}, "ln2.bias");
    check(p[8], {F, D}, "l1.weight"), check(p[9], {F}, "l1.bias"), check(p[10], {D, F}, "l2.weight"), check(p[11], {D}, "l2.bias");
    if (!adds.empty()) check(adds[b], {R, D}, "add");
  }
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
  auto packed = torch::empty({B * BLOCK_WEIGHTS}, x0.options());
  auto P = [](const torch::Tensor& t) { return t.data_ptr<float>(); };
  Loop A;
  float* w = P(packed);
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].dim() == 1) {
      A.blocks.push_back(P(blocks[i]));
      continue;
    }
    const int O = blocks[i].size(0), I = blocks[i].size(1);
    transpose_kernel<<<dim3(O / W, I / W), WG, 0, stream>>>(P(blocks[i]), w, O, I);
    A.blocks.push_back(w);
    w += (int64_t)O * I;
  }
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
