// Copyright (c) 2026 Lida
// x86 以外のCPU（Apple Silicon など）用。エンジンの計算が使う命令だけを、clang のベクトル型で書く。
// 1つずつの足し算・掛け算は元の命令と同じ順番・同じ丸め。x86 でも、このフォルダを先に読ませれば同じ答えかを試せる。
#pragma once
#include <cstring>
typedef float __m128 __attribute__((vector_size(16), aligned(16)));
typedef double __m128d __attribute__((vector_size(16), aligned(16)));
typedef long long halo_mask __attribute__((vector_size(16), aligned(16)));
#define HALO_V static inline __attribute__((always_inline))
#define _MM_SHUFFLE(d, c, b, a) (((d) << 6) | ((c) << 4) | ((b) << 2) | (a))
HALO_V __m128 _mm_set1_ps(float v) { return {v, v, v, v}; }
HALO_V __m128 _mm_set_ps(float d, float c, float b, float a) { return {a, b, c, d}; }
HALO_V __m128 _mm_loadu_ps(const float* p) { __m128 v; std::memcpy(&v, p, 16); return v; }
HALO_V __m128 _mm_load_ps(const float* p) { return _mm_loadu_ps(p); }
HALO_V void _mm_storeu_ps(float* p, __m128 v) { std::memcpy(p, &v, 16); }
HALO_V __m128 _mm_add_ps(__m128 a, __m128 b) { return a + b; }
HALO_V __m128 _mm_mul_ps(__m128 a, __m128 b) { return a * b; }
HALO_V float _mm_cvtss_f32(__m128 a) { return a[0]; }
#define _mm_shuffle_ps(a, b, k) __builtin_shufflevector(a, b, (k) & 3, ((k) >> 2) & 3, 4 + (((k) >> 4) & 3), 4 + (((k) >> 6) & 3))
HALO_V __m128d _mm_set1_pd(double v) { return {v, v}; }
HALO_V __m128d _mm_loadu_pd(const double* p) { __m128d v; std::memcpy(&v, p, 16); return v; }
HALO_V __m128d _mm_load_pd(const double* p) { return _mm_loadu_pd(p); }
HALO_V __m128d _mm_add_pd(__m128d a, __m128d b) { return a + b; }
HALO_V __m128d _mm_sub_pd(__m128d a, __m128d b) { return a - b; }
HALO_V __m128d _mm_mul_pd(__m128d a, __m128d b) { return a * b; }
HALO_V double _mm_cvtsd_f64(__m128d a) { return a[0]; }
HALO_V __m128d _mm_min_pd(__m128d a, __m128d b) { return {a[0] < b[0] ? a[0] : b[0], a[1] < b[1] ? a[1] : b[1]}; }
HALO_V __m128d _mm_min_sd(__m128d a, __m128d b) { return {a[0] < b[0] ? a[0] : b[0], a[1]}; }
HALO_V __m128d _mm_unpackhi_pd(__m128d a, __m128d b) { return {a[1], b[1]}; }
HALO_V __m128d _mm_cmplt_pd(__m128d a, __m128d b) { return (__m128d)(halo_mask)(a < b); }
HALO_V __m128d _mm_or_pd(__m128d a, __m128d b) { return (__m128d)((halo_mask)a | (halo_mask)b); }
HALO_V int _mm_movemask_pd(__m128d a) { halo_mask m = (halo_mask)a; return (m[0] < 0 ? 1 : 0) | (m[1] < 0 ? 2 : 0); }
#undef HALO_V
