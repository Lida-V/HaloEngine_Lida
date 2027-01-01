// 大気の光の散乱から空の色を計算する。
// SPDX-FileCopyrightText: 2022 Fernando García Liñán
// SPDX-FileCopyrightText: 2011-2025 Blender Authors
// SPDX-FileCopyrightText: 2026 Lida（C++ の書き直しと計算の並列化）
// SPDX-License-Identifier: MIT
// 元：Blender の intern/sky/source/sky_multiple_scattering.cpp（MIT）。著作権表示と条文は LICENSES/MIT-sky.txt。
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
#include "halo_api.h"

namespace {
constexpr float PI = 3.14159265f, EARTH = 6371.f, THICK = 100.f, TOP = EARTH + THICK;
constexpr int NX = 256, NY = 64, STEPS = 64;
struct F4 { float v[4]; };                       // 630・560・490・430 nm
template <class F> inline F4 each(F f) { F4 r; for (int i = 0; i < 4; i++) r.v[i] = f(i); return r; }
inline F4 mix(const F4& a, const F4& b, float t) { return each([&](int i) { return a.v[i] + (b.v[i] - a.v[i]) * t; }); }
constexpr float SUN[4] = {1.679f, 1.828f, 1.986f, 1.307f}, RAY[4] = {6.605e-3f, 1.067e-2f, 1.842e-2f, 3.156e-2f};
constexpr float OZONE[4] = {3.472e-25f, 3.914e-25f, 1.349e-25f, 11.03e-27f};
constexpr float DUST_A[4] = {2.8722e-24f, 4.6168e-24f, 7.9706e-24f, 1.3578e-23f}, DUST_S[4] = {1.5908e-22f, 1.7711e-22f, 2.0942e-22f, 2.4033e-22f};
constexpr float XYZ[4][3] = {{53.386917738564668f, 22.981337506691025f, 0.f}, {43.904844466369358f, 71.347795700053394f, .10250686796574131f}, {1.6137278251608962f, 18.422960591455485f, 31.742921188390806f}, {20.762668673810577f, 2.3614213523314368f, 110.48009643252140f}};
struct P3 { float x, y, z; };
inline float len(P3 a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
inline float hit(P3 o, P3 d, float r) {          // 球までの距離。当たらなければ負
  float b = o.x * d.x + o.y * d.y + o.z * d.z, c = o.x * o.x + o.y * o.y + o.z * o.z - r * r; if (c > 0 && b > 0) return -1;
  float q = b * b - c; if (q < 0) return -1; q = std::sqrt(q); return q > -b ? -b + q : -b - q;
}
struct Air {
  float air, dust, ozone; std::vector<F4> lut = std::vector<F4>(NX * NY);
  void at(float h, F4& sr, F4& sd, F4& ext) const {
    float dd = 1.3681e20f * (std::exp(-h / .73f) + 2e6f / 1.3681e20f) * dust, lh = std::log(std::max(h, 1e-4f)), q = lh - 3.22261f;
    float oz = 334.5f * 3.78547397e20f * std::exp(-q * q * 5.55555555f - lh) * ozone, r = std::exp(-.07771971f * std::pow(h, 1.16364243f)) * air;
    for (int i = 0; i < 4; i++) { sr.v[i] = RAY[i] * r; sd.v[i] = DUST_S[i] * dd; ext.v[i] = sr.v[i] + sd.v[i] + DUST_A[i] * dd + OZONE[i] * oz; }
  }
  F4 through(float c, float nh) const {          // 高さ nh から太陽（天頂との角の余弦 c）までに残る光
    P3 d{-std::sqrt(std::max(0.f, 1 - c * c)), 0, c}, o{0, 0, EARTH + THICK * nh}; float t = std::max(hit(o, d, TOP), 0.f) / STEPS; F4 s{}, a, b, e;
    for (int k = 0; k < STEPS; k++) { float u = (k + .5f) * t; at(std::max(len({o.x + d.x * u, 0, o.z + d.z * u}) - EARTH, 0.f), a, b, e); for (int i = 0; i < 4; i++) s.v[i] += e.v[i] * t; }
    return each([&](int i) { return std::exp(-s.v[i]); });
  }
  void prepare() { for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) lut[y * NX + x] = through(x / float(NX - 1) * 2 - 1, y / float(NY - 1)); }
  F4 look(float c, float nh) const {
    float x = (NX - 1) * std::clamp(c * .5f + .5f, 0.f, 1.f), y = (NY - 1) * std::clamp(nh, 0.f, 1.f); int a = (int)x, b = (int)y, a2 = std::min(a + 1, NX - 1), b2 = std::min(b + 1, NY - 1);
    return mix(mix(lut[b * NX + a], lut[b * NX + a2], x - a), mix(lut[b2 * NX + a], lut[b2 * NX + a2], x - a), y - b);
  }
  F4 many(float c, float nh, float d) const {    // 地面の照り返しと、大気の中で何度も散った光（近似）
    float om = 2 * PI * (1 - std::sqrt(std::max(0.f, 1 - EARTH / d * (EARTH / d)))); F4 g = look(c, 0), u = look(1, 0), w = look(1, nh); static const float K[4] = {.217f, .347f, .594f, 1.f}; float m = .02f / (1 + 5 * std::exp(-17.92f * c));
    return each([&](int i) { return K[i] * m + om / (4 * PI) * (.3f / PI) * g.v[i] * (u.v[i] / w.v[i]) * c; });
  }
  F4 scatter(P3 s, P3 o, P3 d, float td) const {
    float c = -(d.x * s.x + d.y * s.y + d.z * s.z), pr = 3 / (16 * PI) * (1 + c * c), q = 1 + .64f + 1.6f * c, pd = (1 - .64f) / (4 * PI * q * std::sqrt(q)), dt = td / STEPS; F4 L{}, T{{1, 1, 1, 1}}, sr, sd, e;
    for (int k = 0; k < STEPS; k++) {
      float t = (k + .5f) * dt; P3 x{o.x + d.x * t, o.y + d.y * t, o.z + d.z * t}; float r = len(x), h = std::max(r - EARTH, 0.f), cs = (x.x * s.x + x.y * s.y + x.z * s.z) / r; at(h, sr, sd, e); F4 a = look(cs, h / THICK), m = many(cs, h / THICK, r);
      for (int i = 0; i < 4; i++) { float S = SUN[i] * (sr.v[i] * (pr * a.v[i] + m.v[i]) + sd.v[i] * (pd * a.v[i] + m.v[i])), st = std::exp(-dt * e.v[i]); L.v[i] += T.v[i] * (S - S * st) / std::max(e.v[i], 1e-7f); T.v[i] *= st; }
    }
    return L;
  }
};
void rgb(const F4& L, float* o) {                 // 波長ごとの強さ → XYZ → 線形の sRGB
  float a[3] = {}; for (int i = 0; i < 4; i++) for (int k = 0; k < 3; k++) a[k] += XYZ[i][k] * L.v[i];
  o[0] = std::max(0.f, 3.2404542f * a[0] - 1.5371385f * a[1] - .4985314f * a[2]); o[1] = std::max(0.f, -.9692660f * a[0] + 1.8760108f * a[1] + .0415560f * a[2]); o[2] = std::max(0.f, .0556434f * a[0] - .2040259f * a[1] + 1.0572252f * a[2]);
}
}

// px (h,w,4)：横は太陽からの方位 0〜180度、縦は −90〜90度（地平線の近くを細かく）。sun：太陽の光の色
API void ha_sky(int w, int h, float pitch, float air, float dust, float ozone, float* px, float* sun) {
  Air A{air, dust, ozone}; A.prepare(); P3 s{std::cos(pitch), 0, std::sin(pitch)}, o{0, 0, EARTH + .002f}; F4 q = A.through(std::sin(pitch), .002f / THICK); rgb(each([&](int i) { return SUN[i] * q.v[i]; }), sun);
  int n = std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8); std::vector<std::thread> th;
  for (int k = 0; k < n; k++) th.emplace_back([&, k] {
    for (int y = k; y < h; y += n) for (int x = 0; x < w; x++) {
      float az = PI * (x + .5f) / w, l = (y + .5f) / h * 2 - 1, e = std::copysign(l * l, l) * PI / 2; P3 d{std::cos(e) * std::cos(az), std::cos(e) * std::sin(az), std::sin(e)};
      float g = hit(o, d, EARTH), t = hit(o, d, TOP); float* p = px + ((size_t)y * w + x) * 4; rgb(A.scatter(s, o, d, g < 0 ? t : g), p); p[3] = 1;
    }
  });
  for (auto& t : th) t.join();
}
