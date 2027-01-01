// Copyright (c) 2026 Lida
// 立体音響の実時間部分（halo/acoustics/hearing）。状態は呼び出し側の配列に置き、ここには残さない。
// 同じ式の NumPy 版が engine.py にあり、試験で照合する。加算の順を幅16で固定し、命令の違いで結果が変わらないようにする。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define HH_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define HH_AVX
#else
#include <cpuid.h>
#define HH_AVX __attribute__((target("avx")))
#endif
#endif

namespace {
constexpr int N = 256, BINS = 129, TAPS = 192, FACES = 6, LINES = 32, MAXN = 400, LEAD = 8;
constexpr float PI2 = 6.28318530717958647692f;

float dot_plain(const float* a, const float* b) {
    float s[16] = {};
    for (int k = 0; k < TAPS; k += 16)
        for (int j = 0; j < 16; ++j) s[j] += a[k + j] * b[k + j];
    for (int j = 0; j < 8; ++j) s[j] += s[j + 8];
    for (int j = 0; j < 4; ++j) s[j] += s[j + 4];
    return (s[0] + s[2]) + (s[1] + s[3]);
}

#ifdef HH_X86
HH_AVX void dots_avx(const float* x, const float* h, float* y, int n) {
    for (int i = 0; i < n; ++i) {
        const float* a = x + i;
        __m256 p = _mm256_setzero_ps(), q = p;
        for (int k = 0; k < TAPS; k += 16) {
            p = _mm256_add_ps(p, _mm256_mul_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(h + k)));
            q = _mm256_add_ps(q, _mm256_mul_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(h + k + 8)));
        }
        p = _mm256_add_ps(p, q);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        y[i] = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
    }
    _mm256_zeroupper();
}
bool has_avx() {
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 1);
    return (r[2] & (1 << 28)) && (r[2] & (1 << 27)) && (_xgetbv(0) & 6) == 6;
#else
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 28)) || !(c & (1u << 27))) return false;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return (a & 6) == 6;
#endif
}
#endif

// h は後ろから前へ並べ替えた応答。x[i..i+TAPS-1] の最後が今の標本。
void fir(const float* x, const float* h, float* y, int n) {
#ifdef HH_X86
    static const bool avx = has_avx();
    if (avx) { dots_avx(x, h, y, n); return; }
#endif
    for (int i = 0; i < n; ++i) y[i] = dot_plain(x + i, h);
}

struct Twiddle {
    float c[N / 2], s[N / 2];
    int rev[N];
    Twiddle() {
        for (int i = 0; i < N / 2; ++i) { c[i] = float(std::cos(6.283185307179586 * i / N)); s[i] = float(std::sin(6.283185307179586 * i / N)); }
        for (int i = 0; i < N; ++i) { int r = 0; for (int b = 0; b < 8; ++b) r |= ((i >> b) & 1) << (7 - b); rev[i] = r; }
    }
};

void inverse(float* re, float* im) {
    static const Twiddle t;
    for (int i = 0; i < N; ++i) if (t.rev[i] > i) { std::swap(re[i], re[t.rev[i]]); std::swap(im[i], im[t.rev[i]]); }
    for (int half = 1; half < N; half *= 2) {
        int step = N / (2 * half);
        for (int a = 0; a < N; a += 2 * half)
            for (int j = 0; j < half; ++j) {
                float c = t.c[j * step], s = t.s[j * step];
                int u = a + j, v = u + half;
                float x = re[v] * c - im[v] * s, y = re[v] * s + im[v] * c;
                re[v] = re[u] - x; im[v] = im[u] - y;
                re[u] += x; im[u] += y;
            }
    }
}

inline float at(const float* x, int64_t n, int64_t i) { return i >= 0 && i < n ? x[i] : 0.f; }

inline float cubic(const float* x, int64_t n, double q) {
    double f = std::floor(q);
    int64_t i = int64_t(f);
    float t = float(q - f);
    float a = at(x, n, i - 1), b = at(x, n, i), c = at(x, n, i + 1), d = at(x, n, i + 2);
    return b + .5f * t * (c - a + t * (2.f * a - 5.f * b + 4.f * c - d + t * (3.f * (b - c) + d - a)));
}

// 位置 q = q0 + step*i の整数部が i と同じだけ進む間をまとめる。fn(始め, 終わり, 整数のずれ)
template <class F> void runs(double q0, double step, int n, F fn) {
    double slip = step - 1.;
    int i = 0;
    while (i < n) {
        double o = std::floor(q0 + slip * i);
        int j = n;
        if (slip != 0.) {
            double end = slip > 0. ? (o + 1. - q0) / slip : (o - q0) / slip;
            j = end >= n ? n : std::max(i + 1, int(slip > 0. ? std::ceil(end) : std::floor(end) + 1.));
        }
        fn(i, std::min(j, n), int64_t(o));
        i = j;
    }
}

// 読み出し位置を直線で進め、4点の3次補間で dry を作る。
void read(const float* x, int64_t len, double q0, double step, float* out, int n) {
    runs(q0, step, n, [&](int i, int j, int64_t o) {
        float base = float(q0 - double(o)), slip = float(step - 1.);
        if (o + i < 1 || o + j + 2 >= len) {
            for (; i < j; ++i) out[i] = cubic(x, len, q0 + step * i);
            return;
        }
        const float* p = x + o;
        for (; i < j; ++i) {
            float t = base + slip * float(i), a = p[i - 1], b = p[i], c = p[i + 1], d = p[i + 2];
            out[i] = b + .5f * t * (c - a + t * (2.f * a - 5.f * b + 4.f * c - d + t * (3.f * (b - c) + d - a)));
        }
    });
}

// q0 から1標本ごとに step 進む位置を直線補間で読み、g0→g1 で足す。止まっている音は最も近い標本を使う。
void tap(const float* x, int64_t len, double q0, double step, float g0, float g1, float* out, int n) {
    if (g0 == 0.f && g1 == 0.f) return;
    if (q0 + step * n < -1 || q0 > double(len)) return;
    float dg = (g1 - g0) / n;
    if (step == 1.) q0 = std::floor(q0 + .5);
    runs(q0, step, n, [&](int i, int j, int64_t o) {
        i = int(std::max<int64_t>(i, -1 - o));
        j = int(std::min<int64_t>(j, len - o));
        const float* p = x + o;
        float base = float(q0 - double(o)), slip = float(step - 1.);
        auto edge = [&](int k) { float a0 = at(x, len, o + k), b0 = at(x, len, o + k + 1); out[k] += (a0 + (base + slip * float(k)) * (b0 - a0)) * (g0 + dg * float(k)); };
        if (i < j && o + i < 0) edge(i++);
        bool last = i < j && o + j == len;
        if (last) --j;
        for (; i < j; ++i) out[i] += (p[i] + (base + slip * float(i)) * (p[i + 1] - p[i])) * (g0 + dg * float(i));
        if (last) edge(i);
    });
}

// 16音ずつの組を分け合う。組の区切りと足す順は固定なので、働く数が変わっても結果は同じ。
// 作った後は消さない（DLLを閉じる途中でスレッドを待つと止まるため）。
struct Team {
    std::mutex m, one;
    std::condition_variable wake, idle;
    std::function<void(int)> job;
    int next = 0, total = 0, busy = 0;
    explicit Team(int extra) { for (int i = 0; i < extra; ++i) std::thread([this] { work(); }).detach(); }
    void work() {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        std::unique_lock<std::mutex> l(m);
        for (;;) {
            wake.wait(l, [this] { return next < total; });
            take(l);
        }
    }
    void take(std::unique_lock<std::mutex>& l) {
        while (next < total) {
            int i = next++;
            ++busy;
            l.unlock();
            job(i);
            l.lock();
            if (!--busy && next >= total) idle.notify_all();
        }
    }
    void run(int n, std::function<void(int)> f) {
        std::lock_guard<std::mutex> only(one);
        std::unique_lock<std::mutex> l(m);
        job = std::move(f); next = 0; total = n;
        wake.notify_all();
        take(l);
        idle.wait(l, [this] { return !busy; });
        total = next = 0;
    }
};

void share(int count, const std::function<void(int, int)>& f) {
    constexpr int each = 16;
    int groups = (count + each - 1) / each;
    auto part = [&](int g) { f(g * each, std::min(count, (g + 1) * each)); };
    int extra = std::min(5, int(std::thread::hardware_concurrency()) / 2 - 1);
    if (groups < 3 || extra < 1) { for (int g = 0; g < groups; ++g) part(g); return; }
    static Team* team = new Team(extra);
    team->run(groups, part);
}
}

#if defined(_WIN32)
#define HH_API extern "C" __declspec(dllexport)
#else
#define HH_API extern "C" __attribute__((visibility("default")))
#endif

// 番号の並び row（仰角・方位の4点、近さの4点×両耳、係数）から応答を作る。
// index (V,12): 表の4点, 左耳の近さ4点, 右耳の近さ4点   weight (V,12)
// coef (V,6): 音量, 空気 m, 遮り, 近さの強さ, 左の遅れ, 右の遅れ
HH_API void hh_responses_v1(int count, const int32_t* slot, const int32_t* index, const float* weight, const float* coef,
                            const float* table, const float* close, const float* basis, float* ir) {
    share(count, [=](int from, int to) { for (int v = from; v < to; ++v) {
        const int32_t* id = index + 12 * v;
        const float* w = weight + 12 * v;
        const float* k = coef + 6 * v;
        float re[N], im[N], L[2][2 * BINS];
        for (int e = 0; e < 2; ++e) {
            float* a = L[e];
            for (int j = 0; j < 2 * BINS; ++j) a[j] = k[1] * basis[j] + k[2] * basis[2 * BINS + j];
            for (int c = 0; c < 4; ++c) {
                const float* t = table + (size_t(id[c]) * 2 + e) * 2 * BINS;
                float g = w[c];
                if (g != 0.f) for (int j = 0; j < 2 * BINS; ++j) a[j] += g * t[j];
                const float* t2 = close + size_t(id[4 + 4 * e + c]) * 2 * BINS;
                float g2 = w[4 + 4 * e + c] * k[3];
                if (g2 != 0.f) for (int j = 0; j < 2 * BINS; ++j) a[j] += g2 * t2[j];
            }
        }
        float H[2][2][BINS];
        for (int e = 0; e < 2; ++e) {
            float turn = -PI2 / N * (k[4 + e] + LEAD);
            for (int j = 0; j < BINS; ++j) {
                float m = k[0] * std::exp(L[e][2 * j]), p = L[e][2 * j + 1] + turn * j;
                H[e][0][j] = m * std::cos(p);
                H[e][1][j] = m * std::sin(p);
            }
            H[e][1][0] = H[e][1][BINS - 1] = 0.f;
        }
        // 左を実部、右を虚部に入れて1回の逆変換で両耳を得る。
        for (int j = 0; j < BINS; ++j) { re[j] = H[0][0][j] - H[1][1][j]; im[j] = H[0][1][j] + H[1][0][j]; }
        for (int j = 1; j < BINS - 1; ++j) { re[N - j] = H[0][0][j] + H[1][1][j]; im[N - j] = H[1][0][j] - H[0][1][j]; }
        inverse(re, im);
        float* out = ir + size_t(slot[v]) * 2 * TAPS;
        for (int i = 0; i < TAPS; ++i) {
            float g = i >= TAPS - 24 ? float(TAPS - i) / 25.f : 1.f;
            g /= N;
            out[TAPS - 1 - i] = re[i] * g;
            out[2 * TAPS - 1 - i] = im[i] * g;
        }
    } });
}

namespace {
struct Buses { float direct[2][MAXN], wide[2][MAXN], early[2][MAXN], late[MAXN]; };

void voices(int from, int to, int n, const int32_t* slot, const float* const* wave, const int64_t* size, const double* pos,
                         const int32_t* flags, const float* old_ir, const float* new_ir, const float* old_early, const float* new_early,
                         const float* old_send, const float* new_send, Buses& o) {
    float dry[MAXN + TAPS], a[MAXN], b[MAXN];
    for (int v = from; v < to; ++v) {
        size_t s = size_t(slot[v]);
        const float* x = wave[v];
        int64_t len = size[v];
        double p0 = pos[3 * v], p1 = pos[3 * v + 1], before = pos[3 * v + 2], step = (p1 - p0) / n;
        bool fade = flags[v] & 1, jump = flags[v] & 2;
        // 音がまだ届いていない・全部読み終えた区間は飛ばす。
        if (p1 > 0 && p0 - TAPS * before < double(len) + 2) {
            float* now = dry + TAPS - 1;
            bool whole = p0 == std::floor(p0);
            if (whole && step == 1. && before == 1.) {
                int64_t i0 = int64_t(p0) - (TAPS - 1);
                for (int i = 0; i < n + TAPS - 1; ++i) dry[i] = at(x, len, i0 + i);
            } else {
                read(x, len, p0 - before * (TAPS - 1), before, dry, TAPS - 1);
                read(x, len, p0, step, now, n);
            }
            for (int e = 0; e < 2; ++e) {
                const float* h = new_ir + (s * 2 + e) * TAPS;
                fir(dry, h, a, n);
                if (fade) {
                    fir(dry, old_ir + (s * 2 + e) * TAPS, b, n);
                    for (int i = 0; i < n; ++i) { float w = float(i) / n; o.direct[e][i] += b[i] + w * (a[i] - b[i]); }
                } else for (int i = 0; i < n; ++i) o.direct[e][i] += a[i];
            }
            const float *u = old_send + 3 * s, *w = new_send + 3 * s;
            float d0 = (w[0] - u[0]) / n;
            if (u[0] != 0.f || w[0] != 0.f) for (int i = 0; i < n; ++i) o.late[i] += now[i] * (u[0] + d0 * i);
            for (int e = 0; e < 2; ++e) {
                float g = u[1 + e], dg = (w[1 + e] - g) / n;
                if (g != 0.f || dg != 0.f) for (int i = 0; i < n; ++i) o.wide[e][i] += now[i] * (g + dg * i);
            }
        }
        for (int e = 0; e < 2; ++e) {
            for (int j = 0; j < FACES; ++j) {
                const float *u = old_early + (s * FACES + j) * 4, *w = new_early + (s * FACES + j) * 4;
                double qu = p0 - double(u[e]), qw = p0 - double(w[e]);
                if (jump) {
                    tap(x, len, qu, step, u[2 + e], 0.f, o.early[e], n);
                    tap(x, len, qw, step, 0.f, w[2 + e], o.early[e], n);
                } else tap(x, len, qu, u[e] == w[e] ? step : (p1 - double(w[e]) - qu) / n, u[2 + e], w[2 + e], o.early[e], n);
            }
        }
    }
}
}

// 音ごとの直接音・広がり・初期反射・後期残響への送り。bus (n,2)×3 と (n) へ足す。
// at (V,3): 読み出し位置の始め・終わり、直前の1標本の進み   fade 1: 応答が変わった   jump 1: 反射をつなぎ替える
// tail (V,2,6): [送り, 広がり左, 広がり右, 予備…] の前と今
HH_API void hh_voices_v1(int count, int n, const int32_t* slot, const float* const* wave, const int64_t* size, const double* pos,
                         const int32_t* flags, const float* old_ir, const float* new_ir, const float* old_early, const float* new_early,
                         const float* old_send, const float* new_send,
                         float* direct, float* wide, float* early, float* late) {
    if (n < 1 || n > MAXN || count < 1 || count > 4096) return;
    int groups = (count + 15) / 16;
    static thread_local std::vector<Buses> kept;
    if (int(kept.size()) < groups) kept.resize(size_t(groups));
    Buses* all = kept.data();
    std::memset(all, 0, sizeof(Buses) * size_t(groups));
    share(count, [=](int from, int to) {
        voices(from, to, n, slot, wave, size, pos, flags, old_ir, new_ir, old_early, new_early, old_send, new_send, all[from / 16]);
    });
    for (int g = 0; g < groups; ++g)
        for (int i = 0; i < n; ++i) {
            for (int e = 0; e < 2; ++e) {
                direct[2 * i + e] += all[g].direct[e][i];
                wide[2 * i + e] += all[g].wide[e][i];
                early[2 * i + e] += all[g].early[e][i];
            }
            late[i] += all[g].late[i];
        }
}

// 疎な並びの畳み込み。x は過去 m 標本に続けて n 標本（1標本おきに stride 個）。out[i] += Σ amp·x[m-lag+i]
HH_API void hh_taps_v1(int n, const float* x, int m, int count, const int32_t* lag, const float* amp, int stride, float* out) {
    for (int k = 0; k < count; ++k) {
        const float* p = x + ptrdiff_t(m - lag[k]) * stride;
        float g = amp[k];
        if (stride == 1) for (int i = 0; i < n; ++i) out[i] += g * p[i];
        else for (int i = 0; i < n; ++i) out[i * stride] += g * p[i * stride];
    }
}

// 32本の遅延線。line は (32, room) の輪、cursor は次に書く位置。n は最短の線より短いこと。
// filter (32,5) の2次フィルタ、state (32,2)。out (n,2) に足す。
HH_API int hh_late_v1(int n, const float* in, int room, float* line, int64_t cursor, const int32_t* length, const float* filter,
                      float* state, const double* rate, const double* phase, float depth, const float* sign, float gain, float* out) {
    if (n < 1 || n > MAXN || (room & (room - 1))) return 0;
    static thread_local float y[LINES][MAXN];
    int64_t mask = room - 1;
    for (int k = 0; k < LINES; ++k) {
        const float* ring = line + size_t(k) * room;
        if (length[k] - depth - 3 < n || length[k] + depth + 3 >= room) return 0;
        const float* f = filter + 5 * k;
        float z0 = state[2 * k], z1 = state[2 * k + 1];
        // ゆらぎの正弦は絶対時刻の8標本ごとに求め、間は直線。区切り方で結果は変わらない。
        double s0 = 0, s1 = 0;
        int64_t cell = -1;
        for (int i = 0; i < n; ++i) {
            int64_t now = cursor + i;
            if (now >> 3 != cell) {
                cell = now >> 3;
                s0 = std::sin(phase[k] + rate[k] * double(cell * 8));
                s1 = std::sin(phase[k] + rate[k] * double(cell * 8 + 8));
            }
            double q = double(now - length[k]) + depth * (s0 + (s1 - s0) * double(now & 7) * .125);
            double fl = std::floor(q);
            int64_t j = int64_t(fl);
            float t = float(q - fl), a = ring[(j - 1) & mask], b = ring[j & mask], c = ring[(j + 1) & mask], d = ring[(j + 2) & mask];
            float x = b + .5f * t * (c - a + t * (2.f * a - 5.f * b + 4.f * c - d + t * (3.f * (b - c) + d - a)));
            float o = f[0] * x + z0;
            z0 = f[1] * x - f[3] * o + z1;
            z1 = f[2] * x - f[4] * o;
            y[k][i] = o;
        }
        state[2 * k] = z0; state[2 * k + 1] = z1;
    }
    for (int i = 0; i < n; ++i) {
        float v[LINES], l = 0.f, r = 0.f;
        for (int k = 0; k < LINES; ++k) {
            v[k] = y[k][i];
            l += sign[LINES + k] * v[k];
            r += sign[2 * LINES + k] * v[k];
        }
        out[2 * i] += gain * l;
        out[2 * i + 1] += gain * r;
        for (int h = 1; h < LINES; h *= 2)
            for (int a = 0; a < LINES; a += 2 * h)
                for (int j = a; j < a + h; ++j) { float p = v[j], q = v[j + h]; v[j] = p + q; v[j + h] = p - q; }
        int64_t at_ = (cursor + i) & mask;
        for (int k = 0; k < LINES; ++k) line[size_t(k) * room + at_] = .17677669529663687f * (v[k] + sign[5 * LINES + k] * in[i]);
    }
    return 1;
}
