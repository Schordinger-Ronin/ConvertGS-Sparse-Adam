// Use the Stage 1 forward passes, no approximation of the support rule.
// Loss, visible-only adjoint, and sparse parameter update share one stream.
#include <cuda_runtime.h>

#include "../j6/measure.cu"
struct Tune {
  float xy, scale, rot, opacity, dc, rest, weight, wrest;
  float l1, l2, ssim, charb, b1, b2, eps, decay;
};
// 11-tap separable Gaussian, sigma 1.5. SSIM is computed on the sampled grid.
__constant__ float blur42[11] = {0.00102838008448f, 0.00759875813524f, 0.0360007721284f, 0.10936068951f,
                                 0.21300553771f,    0.26601172486f,    0.21300553771f,   0.10936068951f,
                                 0.0360007721284f,  0.00759875813524f, 0.00102838008448f};
__device__ inline V3 cross3(V3 a, V3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ inline V3 xyz4(float4 a) { return {a.x, a.y, a.z}; }
__device__ inline float4 p4(V3 a, float w) { return make_float4(a.x, a.y, a.z, w); }
__device__ inline float4 sum4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ inline float4 prod4(float4 a, float b) {
  return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}
__device__ inline void zero4(float4& a) { a = make_float4(0.f, 0.f, 0.f, 0.f); }
__global__ void normalize42(const float4* im, float* rgb, int p, float bg) {
  int i = idx1();
  if (i >= p) return;
  float4 a = im[i];
  float t = 1.f / (a.w + bg);
  rgb[i] = a.x * t;
  rgb[p + i] = a.y * t;
  rgb[2 * p + i] = a.z * t;
}
// PLANAR buffer: [5,3,H,W] for horizontal preblur, [3,3,H,W] for partials.
__global__ void horizontal42(const float* rgb, const half* target, float* temp, int w, int h) {
  const int i = idx1(), n = w * h * 3;
  if (i >= n) return;
  int x = i % w;
  float m[5] = {};
#pragma unroll
  for (int k = -5; k <= 5; k++) {
    if ((unsigned)(x + k) >= (unsigned)w) continue;
    float l = blur42[k + 5], a = sat(rgb[i + k], 0.f, 1.f), b = __half2float(target[i + k]);
    m[0] += l * a;
    m[1] += l * b;
    m[2] += l * a * a;
    m[3] += l * a * b;
    m[4] += l * b * b;
  }
#pragma unroll
  for (int j = 0; j < 5; j++) temp[i + n * j] = m[j];
}
__global__ void vertical42(const float* temp, float* partial, int w, int h, float* report) {
  const int i = idx1(), n = w * h * 3;
  float ss = 0.f;
  if (i < n) {
    int y = (i / w) % h;
    float m[5] = {};
#pragma unroll
    for (int k = -5; k <= 5; k++) {
      if ((unsigned)(y + k) >= (unsigned)h) continue;
#pragma unroll
      for (int j = 0; j < 5; j++) m[j] += blur42[k + 5] * temp[i + n * j + k * w];
    }
    float x = m[0], b = m[1], A = 2 * x * b + .0001f, B = 2 * (m[3] - x * b), C = x * x + b * b + .0001f,
          D = m[2] + m[4] - x * x - b * b + .0009f;
    B += .0009f;
    float inv = 1.f / (C * D);
    ss = A * B * inv;
    partial[i] = b * (B - A) * inv + x * ss * (C - D) * inv;
    partial[i + n] = -ss / D;
    partial[i + n * 2] = A * inv;
  }
  if (report) {
    float v = sumWarp(i < n ? 1.f - ss : 0.f);
    if (!(i & 31)) atomicAdd(report + 1, v / (float)n);
  }
}
__global__ void blurvert42(const float* input, float* dst, int w, int h) {
  const int i = idx1();
  if (i >= 9 * w * h) return;
  int y = i / w % h;
  float v = 0.f;
#pragma unroll
  for (int k = -5; k <= 5; k++)
    if ((unsigned)(y + k) < (unsigned)h) v += input[i + k * w] * blur42[k + 5];
  dst[i] = v;
}
__global__ void end42(Tune t, const float* temp, const float4* im, const float* rgb, const half* gt,
                      float4* adj, int w, int h, float bg, float* report) {
  int i = idx1(), p = w * h, n = 3 * p;
  float total = 0.f, sq = 0.f, db = 0.f;
  if (i < p) {
    int x = i % w;
    float grad[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      int a = i + j * p;
      float raw = rgb[a], z = sat(raw, 0.f, 1.f), y = __half2float(gt[a]), d = z + .02f * (raw - z) - y;
      float ch = sqrtf(d * d + t.charb * t.charb);
      float l = t.l1 * d / fmaxf(1.e-20f, ch) + 2.f * t.l2 * d;
      if (t.ssim != 0.f) {
        float f[3] = {};
#pragma unroll
        for (int k = -5; k <= 5; k++) {
          if ((unsigned)(x + k) >= (unsigned)w) continue;
#pragma unroll
          for (int b = 0; b < 3; b++) f[b] += temp[a + k + b * n] * blur42[k + 5];
        }
        grad[j] = raw == z ? l - 2 * t.ssim * (f[0] + z * f[1] + y * f[2]) : .02f * l;
      } else
        grad[j] = raw == z ? l : .02f * l;
      total += t.l1 * ch + t.l2 * d * d;
      sq += (z - y) * (z - y);
    }
    float4 a = im[i];
    float inv = 1.f / (a.w + bg);
    // Backpropagate I=N/D through both RGB numerator N and scalar denominator D.
    V3 da = read3(grad) * inv;
    db = -d3(da, un(a)) * inv;
    adj[i] = p4(da, db);
  }
  if (report) {
    total = sumWarp(total);
    db = sumWarp(db);
    sq = sumWarp(sq);
    if (!(i & 31)) {
      atomicAdd(report, total / n);
      atomicAdd(report + 2, db);
      atomicAdd(report + 4, sq / n);
    }
  }
}
struct Raw42 {
  V3 x, s;
  float logit;
  float step;
  float4 q;
};
static_assert(sizeof(Raw42) == 48);
struct Moments {
  Raw42 m, v;
};
struct SHmom {
  float4 m, v;
};
struct Buffer42 {
  Loc* geo;
  float4* sh;
  const Item* items;
  const int2* jobs;
  const int* count;
  Raw42* raw;
  Moments* state;
  SHmom* shstate;
  const float2* units;
  const float* grad;
  float* output;
  float4* shout;
};
// Each active splat has a local step count. The epsilon is added before bias correction.
__device__ inline float scalar42(float& m, float& v, float g, float b1, float b2, float norm, float eps) {
  m = b1 * m + (1 - b1) * g;
  v = b2 * v + (1 - b2) * (g * g);
  return norm * m / (sqrtf(v) + eps);
}
__device__ inline V3 adam42(V3& m, V3& v, V3 g, Tune t, float norm) {
  return {scalar42(m.x, v.x, g.x, t.b1, t.b2, norm, t.eps),
          scalar42(m.y, v.y, g.y, t.b1, t.b2, norm, t.eps),
          scalar42(m.z, v.z, g.z, t.b1, t.b2, norm, t.eps)};
}
__device__ inline float4 adam442(float4& m, float4& v, float4 g, Tune t, float norm) {
  return {
      scalar42(m.x, v.x, g.x, t.b1, t.b2, norm, t.eps), scalar42(m.y, v.y, g.y, t.b1, t.b2, norm, t.eps),
      scalar42(m.z, v.z, g.z, t.b1, t.b2, norm, t.eps), scalar42(m.w, v.w, g.w, t.b1, t.b2, norm, t.eps)};
}
__device__ inline float bias42(Tune t, float step) {
  return sqrtf(1.f - powf(t.b2, step)) / (1.f - powf(t.b1, step));
}
__device__ inline Loc loc42(Raw42 r) {
  float w = r.q.x, x = r.q.y, y = r.q.z, z = r.q.w;
  V3 a = {1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)};
  V3 b = {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)};
  V3 c = {2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)};
  return {r.x, a * expf(r.s.x), b * expf(r.s.y), c * expf(r.s.z), 1.f / (1.f + expf(-r.logit))};
}
__device__ inline V3 clipped_col(const Item& e, const float* g) {
  return {e.col.x > 0 ? g[0] : 0.f, e.col.y > 0 ? g[1] : 0.f, e.col.z > 0 ? g[2] : 0.f};
}
