#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <vector>

namespace {

constexpr int W = 32;
constexpr int DH = 64;
constexpr int MAX_TOKENS = 128;
constexpr int NG = 256;
constexpr float MASKED = -1e9f;

template <int NP, int RT>
__global__ void __launch_bounds__(NP * W) pad_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, const float* __restrict__ res, float* __restrict__ out, int R, int I, int O,
                                                       bool gelu) {
  __shared__ float4 xs[NP][RT][W / 4];
  float(*part)[RT][W] = reinterpret_cast<float(*)[RT][W]>(xs);
  const int wi = threadIdx.x / W, l = threadIdx.x % W, IC = (I + NP * W - 1) / (NP * W) * W;
  const int o = blockIdx.x * W + l, r0 = blockIdx.y * RT, rn = min(RT, R - r0);
  float acc[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) acc[r] = 0.f;
  const float* wp = w + (size_t)o * I + wi * IC;
  const float* xp = x + (size_t)r0 * I + wi * IC;
  for (int c = 0; c < IC; c += W) {
    const int have = I - wi * IC - c;
    const bool in = l < have;
#pragma unroll
    for (int r = 0; r < RT; ++r) part[wi][r][l] = r < rn && in ? xp[(size_t)r * I + c + l] : 0.f;
    __syncthreads();
#pragma unroll 2
    for (int j = 0; j < W; j += 4) {
      float4 a;
      const float* p = wp + c + j;
      a.x = j < have ? p[0] : 0.f, a.y = j + 1 < have ? p[1] : 0.f, a.z = j + 2 < have ? p[2] : 0.f, a.w = j + 3 < have ? p[3] : 0.f;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const float4 q = xs[wi][r][j / 4];
        acc[r] = fmaf(q.w, a.w, fmaf(q.z, a.z, fmaf(q.y, a.y, fmaf(q.x, a.x, acc[r]))));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) part[wi][r][l] = acc[r];
  __syncthreads();
  for (int r = wi; r < rn; r += NP) {
    float y = b ? b[o] : 0.f;
#pragma unroll 8
    for (int p = 0; p < NP; ++p) y += part[p][r][l];
    if (gelu) y = 0.5f * y * (1.f + erff(y * 0.70710678118654752440f));
    if (res) y += res[(size_t)(r0 + r) * O + o];
    out[(size_t)(r0 + r) * O + o] = y;
  }
}

template <int NP, int RT, int OP, int TC>
__global__ void __launch_bounds__(NP * W) row_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, const float* __restrict__ res, float* __restrict__ out, int R, int I, int O,
                                                    bool gelu) {
  constexpr int TILE = RT * TC / 4, SUMS = NP * RT * W / 4, SIZE = TILE > SUMS ? TILE : SUMS, FIT = SIZE / SUMS, PASS = FIT < OP ? FIT : OP;
  static_assert(OP % PASS == 0);
  __shared__ float4 buf[SIZE];
  float* part = reinterpret_cast<float*>(buf);
  const int id = threadIdx.x, wi = id / W, l = id % W, r0 = blockIdx.y * RT, rn = min(RT, R - r0), o0 = (blockIdx.x * NP + wi) * OP;
  float acc[OP][RT];
#pragma unroll
  for (int p = 0; p < OP; ++p)
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[p][r] = 0.f;
  const float* xp = x + (size_t)r0 * I;
  const float* wp = w + (size_t)o0 * I + l * 4;
  for (int c = 0; c < I; c += TC) {
    const int nc = min(TC, I - c);
    for (int j = id; j < TILE; j += NP * W) {
      const int r = j / (TC / 4), k = j % (TC / 4) * 4;
      buf[j] = r < rn && k < nc ? *reinterpret_cast<const float4*>(xp + (size_t)r * I + c + k) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    for (int s = 0; s < nc; s += W * 4) {
      float4 a[OP];
#pragma unroll
      for (int p = 0; p < OP; ++p) a[p] = *reinterpret_cast<const float4*>(wp + (size_t)p * I + c + s);
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const float4 q = buf[r * (TC / 4) + s / 4 + l];
#pragma unroll
        for (int p = 0; p < OP; ++p) acc[p][r] = fmaf(q.w, a[p].w, fmaf(q.z, a[p].z, fmaf(q.y, a[p].y, fmaf(q.x, a[p].x, acc[p][r]))));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int p0 = 0; p0 < OP; p0 += PASS) {
#pragma unroll
    for (int p = 0; p < PASS; ++p)
#pragma unroll
      for (int r = 0; r < RT; ++r) part[((wi * PASS + p) * RT + r) * W + l] = acc[p0 + p][r];
    __syncthreads();
    for (int m = l; m < PASS * RT; m += W) {
      const int r = m % RT, o = o0 + p0 + m / RT;
      if (r >= rn) continue;
      const size_t at = (size_t)(r0 + r) * O + o;
      const float* s = part + (wi * PASS * RT + m) * W;
      float y = b ? b[o] : 0.f;
#pragma unroll 8
      for (int j = 0; j < W; ++j) y += s[j];
      if (gelu) y = 0.5f * y * (1.f + erff(y * 0.70710678118654752440f));
      if (res) y += res[at];
      out[at] = y;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(NG) norm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, const float* __restrict__ shift, float* __restrict__ out, float* __restrict__ moved,
                                                 int N, float eps) {
  __shared__ float buf[NG];
  __shared__ float stat[2];
  const int id = threadIdx.x;
  const float* xp = x + (size_t)blockIdx.x * N;
  for (int pass = 0; pass < 2; ++pass) {
    float s = 0.f;
    for (int i = id; i < N; i += NG) {
      const float v = pass ? xp[i] - stat[0] : xp[i];
      s += pass ? v * v : v;
    }
    buf[id] = s;
    __syncthreads();
    if (id < W) {
      s = 0.f;
#pragma unroll
      for (int j = 0; j < NG; j += W) s += buf[j + id];
      buf[id] = s;
    }
    __syncthreads();
    if (id == 0) {
      s = 0.f;
#pragma unroll 8
      for (int j = 0; j < W; ++j) s += buf[j];
      stat[pass] = s / N;
    }
    __syncthreads();
  }
  const float inv = 1.f / sqrtf(stat[1] + eps);
  for (int i = id; i < N; i += NG) {
    const float y = (xp[i] - stat[0]) * inv * w[i] + b[i];
    out[(size_t)blockIdx.x * N + i] = y;
    if (moved) moved[(size_t)blockIdx.x * N + i] = y + shift[i];
  }
}

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

__global__ void __launch_bounds__(NG) gru_kernel(const float* __restrict__ y, const float* __restrict__ h, float* __restrict__ out, int N) {
  const size_t r = blockIdx.y;
  const int i = blockIdx.x * NG + threadIdx.x;
  if (i >= N) return;
  const float* yp = y + r * 3 * N;
  const float reset = sigmoid(yp[i]), cand = tanhf(reset * yp[N + i]), update = sigmoid(yp[2 * N + i] - 1.f);
  out[r * N + i] = update * cand + (1.f - update) * h[r * N + i];
}

template <int HB, int PT>
__global__ void __launch_bounds__(HB * PT * W) attend_kernel(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc, const float* __restrict__ pk, const float* __restrict__ pv,
                                                            const float* __restrict__ ek, const float* __restrict__ ev, const int64_t* __restrict__ rows, const int64_t* __restrict__ count, float* __restrict__ out, int LV,
                                                            int T, int H, int every, float scale) {
  constexpr int NL = PT * W;
  __shared__ float4 qs[HB][DH / 4];
  __shared__ float ps[HB][MAX_TOKENS + 1];
  __shared__ float buf[HB][PT * DH];
  __shared__ float stat[HB][2];
  const int hi = threadIdx.x / NL, id = threadIdx.x % NL, wi = id / W, l = id % W, h = blockIdx.y * HB + hi, D = H * DH;
  const size_t r = blockIdx.x, src = rows ? rows[r] : r;
  const int64_t wc = count[src] / every;
  const int written = (int)min(wc, (int64_t)T), slot = ev ? (int)(wc % T) : -1, newest = (int)((wc + (ev ? 1 : 0) - 1 + T) % T);
  const float* kp = kc + src * LV * T * D + h * DH;
  const float* vp = vc + src * LV * T * D + h * DH;
  float* qf = reinterpret_cast<float*>(qs[hi]);
  for (int d = id; d < DH; d += NL) qf[d] = q[r * D + h * DH + d];
  __syncthreads();
  float m = MASKED;
  for (int t = id; t < T; t += NL) {
    float s = MASKED;
    if (t < written && t != slot) {
      const float4* a = reinterpret_cast<const float4*>(kp + (size_t)t * D);
      const float4* p = reinterpret_cast<const float4*>(pk + (size_t)((newest - t + T) % T) * D + h * DH);
      float st = 0.f, sp = 0.f;
#pragma unroll
      for (int d = 0; d < DH / 4; ++d) {
        const float4 c = qs[hi][d], u = a[d], g = p[d];
        st += c.x * u.x + c.y * u.y + c.z * u.z + c.w * u.w;
        sp += c.x * g.x + c.y * g.y + c.z * g.z + c.w * g.w;
      }
      s = (st + sp) * scale;
    }
    ps[hi][t] = s;
    m = fmaxf(m, s);
  }
  if (ek) {
    float s = 0.f;
    for (int d = id; d < DH; d += NL) s += qf[d] * (ek[r * D + h * DH + d] + pk[h * DH + d]);
    buf[hi][id] = s;
    __syncthreads();
    if (id == 0) {
      s = 0.f;
#pragma unroll 8
      for (int j = 0; j < NL; ++j) s += buf[hi][j];
      ps[hi][T] = s * scale;
    }
    __syncthreads();
    m = fmaxf(m, ps[hi][T]);
  }
  __syncthreads();
  buf[hi][id] = m;
  __syncthreads();
  if (id == 0) {
#pragma unroll 8
    for (int j = 0; j < NL; ++j) m = fmaxf(m, buf[hi][j]);
    stat[hi][0] = m;
  }
  __syncthreads();
  m = stat[hi][0];
  float z = id == 0 && ek ? expf(ps[hi][T] - m) : 0.f;
  for (int t = id; t < T; t += NL) z += expf(ps[hi][t] - m);
  buf[hi][id] = z;
  __syncthreads();
  if (id == 0) {
    z = 0.f;
#pragma unroll 8
    for (int j = 0; j < NL; ++j) z += buf[hi][j];
    stat[hi][1] = 1.f / z;
  }
  __syncthreads();
  const float inv = stat[hi][1];
  float o[DH / W] = {};
  for (int t = wi; t < written; t += PT) {
    if (t == slot) continue;
    const float p = expf(ps[hi][t] - m) * inv;
    const float* a = vp + (size_t)t * D + l;
    const float* g = pv + (size_t)((newest - t + T) % T) * D + h * DH + l;
#pragma unroll
    for (int e = 0; e < DH / W; ++e) o[e] += p * (a[e * W] + g[e * W]);
  }
  if (ek && wi == 0) {
    const float p = expf(ps[hi][T] - m) * inv;
#pragma unroll
    for (int e = 0; e < DH / W; ++e) o[e] += p * (ev[r * D + h * DH + e * W + l] + pv[h * DH + e * W + l]);
  }
  if (PT > 1) {
#pragma unroll
    for (int e = 0; e < DH / W; ++e) buf[hi][wi * DH + e * W + l] = o[e];
    __syncthreads();
    if (wi) return;
#pragma unroll
    for (int p = 1; p < PT; ++p)
#pragma unroll
      for (int e = 0; e < DH / W; ++e) o[e] += buf[hi][p * DH + e * W + l];
  }
#pragma unroll
  for (int e = 0; e < DH / W; ++e) out[r * D + h * DH + e * W + l] = o[e];
}

using Tensor = torch::Tensor;
using Weights = std::vector<Tensor>;

void check(const Tensor& t, torch::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape, name, ": contiguous GPU ", type, " of shape ", shape, ", got ", t.scalar_type(), " ", t.sizes());
}

const float* ptr(const Tensor& t) { return t.data_ptr<float>(); }

template <int NP, int RT>
void launch_pad(const Tensor& x, const Tensor& w, const float* b, const float* res, float* out, bool gelu) {
  const int R = x.size(0), I = x.size(1), O = w.size(0);
  pad_kernel<NP, RT><<<dim3(O / W, (R + RT - 1) / RT), NP * W, 0, at::cuda::getCurrentCUDAStream()>>>(ptr(x), ptr(w), b, res, out, R, I, O, gelu);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int NP, int RT, int OP, int TC>
void launch_row(const Tensor& x, const Tensor& w, const float* b, const float* res, float* out, bool gelu) {
  const int R = x.size(0), I = x.size(1), O = w.size(0);
  row_kernel<NP, RT, OP, TC><<<dim3(O / (NP * OP), (R + RT - 1) / RT), NP * W, 0, at::cuda::getCurrentCUDAStream()>>>(ptr(x), ptr(w), b, res, out, R, I, O, gelu);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Tensor dense(const Tensor& x, const Tensor& w, const Tensor* b = nullptr, const Tensor* res = nullptr, bool gelu = false) {
  const int64_t R = x.size(0), I = x.size(1), O = w.size(0);
  check(w, torch::kFloat, {O, I}, "weight");
  if (b) check(*b, torch::kFloat, {O}, "bias");
  if (res) check(*res, torch::kFloat, {R, O}, "residual");
  TORCH_CHECK(O % W == 0, "linear layer ", I, " -> ", O, " is not supported");
  auto out = torch::empty({R, O}, x.options());
  const float *bp = b ? ptr(*b) : nullptr, *rp = res ? ptr(*res) : nullptr;
  float* op = out.data_ptr<float>();
  const bool wide = I * O >= (int64_t)1 << 25;
  if (I % 128 != 0 && R <= 2) launch_pad<32, 2>(x, w, bp, rp, op, gelu);
  else if (I % 128 != 0) launch_pad<16, 8>(x, w, bp, rp, op, gelu);
  else if (R <= 2 && wide) launch_row<2, 2, 2, 1024>(x, w, bp, rp, op, gelu);
  else if (R <= 2 && (I <= 1024 || O <= 512)) launch_row<16, 2, 1, 1024>(x, w, bp, rp, op, gelu);
  else if (R <= 2) launch_row<8, 2, 4, 1024>(x, w, bp, rp, op, gelu);
  else if (R > 16) launch_row<8, 16, 4, 128>(x, w, bp, rp, op, gelu);
  else if (R <= 8 || !wide) launch_row<8, 16, 2, 512>(x, w, bp, rp, op, gelu);
  else launch_row<16, 16, 2, 256>(x, w, bp, rp, op, gelu);
  return out;
}

Tensor normalize(const Tensor& x, const Tensor& w, const Tensor& b, double eps, const Tensor* shift = nullptr, Tensor* moved = nullptr) {
  const int64_t R = x.size(0), N = x.size(1);
  check(w, torch::kFloat, {N}, "norm weight"), check(b, torch::kFloat, {N}, "norm bias");
  auto out = torch::empty_like(x);
  if (moved) *moved = torch::empty_like(x);
  norm_kernel<<<R, NG, 0, at::cuda::getCurrentCUDAStream()>>>(ptr(x), ptr(w), ptr(b), shift ? ptr(*shift) : nullptr, out.data_ptr<float>(), moved ? moved->data_ptr<float>() : nullptr, N, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

struct Memory {
  Tensor k, v, pk, pv, count, rows;
  int64_t levels, tokens, d;
  int every;
};

template <int HB, int PT>
void launch_attend(const Memory& m, int64_t level, int64_t heads, const Tensor& q, const Tensor* ek, const Tensor* ev, float* out) {
  TORCH_CHECK(m.d == heads * DH && heads % HB == 0, "memory attention: head width must be ", DH);
  const int64_t R = q.size(0), at = level * m.tokens * m.d;
  attend_kernel<HB, PT><<<dim3(R, heads / HB), HB * PT * W, 0, at::cuda::getCurrentCUDAStream()>>>(ptr(q), ptr(m.k) + at, ptr(m.v) + at, ptr(m.pk) + at, ptr(m.pv) + at, ek ? ptr(*ek) : nullptr, ev ? ptr(*ev) : nullptr,
                                                                                                 m.rows.defined() ? m.rows.data_ptr<int64_t>() : nullptr, m.count.data_ptr<int64_t>(), out, m.levels, m.tokens, heads,
                                                                                                 m.every, 1.f / sqrtf((float)DH));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Tensor attend(const Memory& m, int64_t level, int64_t heads, const Tensor& q, const Tensor* ek, const Tensor* ev) {
  auto out = torch::empty_like(q);
  float* p = out.data_ptr<float>();
  if (q.size(0) <= 4) launch_attend<1, 4>(m, level, heads, q, ek, ev, p);
  else launch_attend<2, 2>(m, level, heads, q, ek, ev, p);
  return out;
}

Memory memory(const Tensor& k, const Tensor& v, const Tensor& pk, const Tensor& pv, const Tensor& count, c10::optional<Tensor> rows, int64_t every) {
  TORCH_CHECK(k.dim() == 4, "k: [B, levels, tokens, d]");
  const int64_t B = k.size(0), LV = k.size(1), T = k.size(2), D = k.size(3);
  TORCH_CHECK(T % W == 0 && T <= MAX_TOKENS && every > 0, "memory tokens");
  check(k, torch::kFloat, {B, LV, T, D}, "k"), check(v, torch::kFloat, {B, LV, T, D}, "v");
  check(pk, torch::kFloat, {LV, T, D}, "pk"), check(pv, torch::kFloat, {LV, T, D}, "pv"), check(count, torch::kLong, {B}, "n");
  if (rows) check(*rows, torch::kLong, {rows->size(0)}, "rows");
  return {k, v, pk, pv, count, rows ? *rows : Tensor(), LV, T, D, (int)every};
}

}

std::vector<Tensor> read_step(Tensor x, Tensor g, Tensor k, Tensor v, Tensor pk, Tensor pv, Tensor n, c10::optional<Tensor> rows, Weights w, int64_t every, int64_t heads, double inp_eps, double gru_eps) {
  const c10::cuda::CUDAGuard guard(g.device());
  const Memory m = memory(k, v, pk, pv, n, rows, every);
  const int64_t B = rows ? rows->size(0) : n.size(0), N = g.size(1);
  TORCH_CHECK(w.size() == 11 && x.dim() == 2 && x.size(0) == B, "read_step inputs");
  check(x, torch::kFloat, {B, x.size(1)}, "x"), check(g, torch::kFloat, {B, N}, "g");
  const Tensor r = dense(attend(m, m.levels - 1, heads, dense(g, w[0], &w[1]), nullptr, nullptr), w[2], &w[3]);
  Tensor u = dense(torch::cat({x, r}, 1), w[4], &w[5]);
  if (w[6].defined() && w[6].numel()) u = normalize(u, w[6], w[7], inp_eps);
  const Tensor y = normalize(dense(torch::cat({g, u}, 1), w[8]), w[9], w[10], gru_eps);
  check(y, torch::kFloat, {B, 3 * N}, "gru output");
  auto out = torch::empty_like(g);
  gru_kernel<<<dim3((N + NG - 1) / NG, B), NG, 0, at::cuda::getCurrentCUDAStream()>>>(ptr(y), ptr(g), out.data_ptr<float>(), N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {r, u, out};
}

std::vector<Tensor> write_step(Tensor g, Tensor k, Tensor v, Tensor pk, Tensor pv, Tensor n, c10::optional<Tensor> rows, Tensor pos0, std::vector<Weights> layers, Weights last, int64_t every, int64_t heads, double eps) {
  const c10::cuda::CUDAGuard guard(g.device());
  const Memory m = memory(k, v, pk, pv, n, rows, every);
  const int64_t R = rows ? rows->size(0) : n.size(0);
  TORCH_CHECK((int64_t)layers.size() + 1 == m.levels && last.size() == 8, "write_step weights");
  check(g, torch::kFloat, {R, g.size(1)}, "g"), check(pos0, torch::kFloat, {m.d}, "pos0");
  Tensor h = dense(g, last[0], &last[1]);
  Weights hs{h}, ks, vs;
  for (size_t i = 0; i < layers.size(); ++i) {
    const Weights& w = layers[i];
    TORCH_CHECK(w.size() == 16, "write_step layer weights");
    Tensor moved;
    const Tensor y = normalize(h, w[0], w[1], eps, &pos0, &moved);
    const Tensor kn = dense(y, w[4], &w[5]), vn = dense(y, w[6], &w[7]);
    h = dense(attend(m, i, heads, dense(moved, w[2], &w[3]), &kn, &vn), w[8], &w[9], &h);
    h = dense(dense(normalize(h, w[10], w[11], eps), w[12], &w[13], nullptr, true), w[14], &w[15], &h);
    hs.push_back(h), ks.push_back(kn), vs.push_back(vn);
  }
  const Tensor y = normalize(h, last[2], last[3], eps);
  ks.push_back(dense(y, last[4], &last[5])), vs.push_back(dense(y, last[6], &last[7]));
  return {torch::stack(hs, 1), torch::stack(ks, 1), torch::stack(vs, 1)};
}

torch::Tensor dense_step(torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> b) {
  const c10::cuda::CUDAGuard guard(x.device());
  check(x, torch::kFloat, {x.size(0), w.size(1)}, "x");
  return dense(x, w, b ? &*b : nullptr);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("read_step", &read_step, "memory read, core input and GRU of one act step, no gradient");
  m.def("write_step", &write_step, "new memory token of the due rows, no gradient");
  m.def("dense", &dense_step, "linear layer of a few rows, no gradient");
}
