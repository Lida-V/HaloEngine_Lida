// Copyright (c) 2026 Lida
// 面の検査の高速版（halo/move/audit.py の scan）。表情・骨で動かした頂点と、面のつぶれ・伸び・頂点の跳びを1コマ分まとめて数える。
// 足し算の順番と桁（float / double）は Python 版に合わせてある。スレッドは呼ぶ側（Python）で分ける（hq_dress だけは中で分ける）。
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

struct Part {
    int32_t nv, nt;
    const float* rest;        // nv*3
    const int32_t* tri;       // nt*3
    const float* w;           // nv*4  無ければ null（骨で動かない）
    const int32_t* j;         // nv*4
    const uint8_t* loose;     // nv    重みが無く、骨に付いて行かない点
    const double* area;       // nt    元の面積×2。小さい面は NaN
    const double* length;     // nt*3  元の辺の長さ。短い辺は NaN
    const uint8_t* used;      // nv    面に使われている点
};

struct Result {
    double collapse, stretch, spike;              // いちばん悪い値
    int32_t collapse_at, stretch_at, spike_at;    // 面・面・点の番号
    int32_t collapsed, stretched, spiked, finite; // 数
};

// 1つの部品の1コマ。keys は表情の差（nv*3 の float）を nk 個、value はその強さ。M は骨の行列 nb*12（double）。
// x へ動かした頂点（double）を書く。x1・x2 は1つ前・2つ前のコマの頂点（無ければ null）。
extern "C" __declspec(dllexport) int hq_frame(const Part* p, int32_t nk, const float* const* keys, const float* value, const double* M,
                                              double* x, const double* x1, const double* x2, double offset2, Result* r) {
    const int32_t n = p->nv;
    std::vector<float> v;
    const float* s = p->rest;
    if (nk > 0) {
        v.assign(p->rest, p->rest + size_t(n) * 3);
        for (int32_t k = 0; k < nk; ++k) {
            const float* d = keys[k];
            const float a = value[k];
            for (size_t i = 0, m = size_t(n) * 3; i < m; ++i) v[i] += d[i] * a;
        }
        s = v.data();
    }
    bool finite = true;
    for (int32_t i = 0; i < n; ++i) {
        const float* q = s + size_t(i) * 3;
        double* o = x + size_t(i) * 3;
        if (!p->w || p->loose[i]) {
            o[0] = q[0]; o[1] = q[1]; o[2] = q[2];
        } else {
            double t[12] = {0};
            for (int c = 0; c < 4; ++c) {
                const float w = p->w[size_t(i) * 4 + c];
                if (w == 0.f) continue;
                const double* b = M + size_t(p->j[size_t(i) * 4 + c]) * 12;
                for (int e = 0; e < 12; ++e) t[e] += double(w) * b[e];
            }
            const double a = q[0], b = q[1], c = q[2];
            for (int e = 0; e < 3; ++e) o[e] = ((t[e * 4] * a + t[e * 4 + 1] * b) + t[e * 4 + 2] * c) + t[e * 4 + 3];
        }
        if (!(std::isfinite(o[0]) && std::isfinite(o[1]) && std::isfinite(o[2]))) finite = false;
    }
    std::memset(r, 0, sizeof(*r));
    r->finite = finite;
    r->collapse = r->stretch = r->spike = 0.;
    r->collapse_at = r->stretch_at = r->spike_at = -1;
    if (!finite) return 0;
    double low = std::numeric_limits<double>::infinity(), high = -low;
    auto n2 = [](double a, double b, double c) { return (a * a + b * b) + c * c; };
    for (int32_t f = 0; f < p->nt; ++f) {
        const int32_t* t = p->tri + size_t(f) * 3;
        const double *A = x + size_t(t[0]) * 3, *B = x + size_t(t[1]) * 3, *C = x + size_t(t[2]) * 3;
        const double a0 = B[0] - A[0], a1 = B[1] - A[1], a2 = B[2] - A[2], b0 = C[0] - A[0], b1 = C[1] - A[1], b2 = C[2] - A[2];
        double ratio = 1.;
        if (!std::isnan(p->area[f])) ratio = std::sqrt(n2(a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0)) / p->area[f];
        if (ratio < low) { low = ratio; r->collapse_at = f; }
        if (ratio < .1) ++r->collapsed;
        const double* L = p->length + size_t(f) * 3;
        double most = -std::numeric_limits<double>::infinity();
        const double e[3] = {n2(a0, a1, a2), n2(b0, b1, b2), n2(b0 - a0, b1 - a1, b2 - a2)};
        for (int k = 0; k < 3; ++k) {
            const double q = std::isnan(L[k]) ? 1. : std::sqrt(e[k]) / L[k];
            if (q > most) most = q;
        }
        if (most > high) { high = most; r->stretch_at = f; }
        if (most > 2.5) ++r->stretched;
    }
    r->collapse = low; r->stretch = high;
    if (x1 && x2) {
        double far = 0.;
        for (int32_t i = 0; i < n; ++i) {
            if (!p->used[i]) continue;
            const double *a = x2 + size_t(i) * 3, *b = x1 + size_t(i) * 3, *c = x + size_t(i) * 3;
            const double d = n2(b[0] - (a[0] + c[0]) * .5, b[1] - (a[1] + c[1]) * .5, b[2] - (a[2] + c[2]) * .5);
            if (d > offset2 && n2(c[0] - a[0], c[1] - a[1], c[2] - a[2]) < d) {
                ++r->spiked;
                const double q = std::sqrt(d);
                if (q > far) { far = q; r->spike_at = i; }
            }
        }
        r->spike = far;
    }
    return 0;
}

// 動かした頂点だけ。NumPy 版（Surface.vertices）と桁も足す順番も同じ。x は nv*3 の float。戻り値は、全部が有限なら 1
// kind は表情ごとの計算の桁。0: 差も強さも32ビット、1: 差が64ビット、2: 差は32ビットで強さが64ビット。1・2 は64ビットで足してから32ビットへ丸める
// ids があれば、差は動く点（count 個）だけ
template <class D, class R> static void add(float* x, const D* d, R a, const int32_t* ids, int32_t count) {
    if (!ids) {
        for (size_t i = 0, m = size_t(count) * 3; i < m; ++i) x[i] = float(R(x[i]) + R(d[i]) * a);
        return;
    }
    for (int32_t i = 0; i < count; ++i) {
        float* o = x + size_t(ids[i]) * 3;
        const D* q = d + size_t(i) * 3;
        for (int e = 0; e < 3; ++e) o[e] = float(R(o[e]) + R(q[e]) * a);
    }
}

extern "C" __declspec(dllexport) int hq_move(const Part* p, int32_t nk, const void* const* keys, const int32_t* const* ids, const int32_t* count,
                                             const double* value, const uint8_t* kind, const float* M, float* x) {
    const int32_t n = p->nv;
    std::memcpy(x, p->rest, size_t(n) * 12);
    for (int32_t k = 0; k < nk; ++k) {
        if (kind[k] == 0) add(x, static_cast<const float*>(keys[k]), float(value[k]), ids[k], count[k]);
        else if (kind[k] == 1) add(x, static_cast<const double*>(keys[k]), value[k], ids[k], count[k]);
        else add(x, static_cast<const float*>(keys[k]), value[k], ids[k], count[k]);
    }
    bool finite = true;
    for (int32_t i = 0; i < n; ++i) {
        float* o = x + size_t(i) * 3;
        if (p->w && !p->loose[i]) {
            float t[12] = {0};
            for (int c = 0; c < 4; ++c) {
                const float w = p->w[size_t(i) * 4 + c];
                if (w == 0.f) continue;
                const float* b = M + size_t(p->j[size_t(i) * 4 + c]) * 12;
                for (int e = 0; e < 12; ++e) t[e] += w * b[e];
            }
            const float a = o[0], b = o[1], c = o[2];
            for (int e = 0; e < 3; ++e) o[e] = ((t[e * 4] * a + t[e * 4 + 1] * b) + t[e * 4 + 2] * c) + t[e * 4 + 3];
        }
        if (!(std::isfinite(o[0]) && std::isfinite(o[1]) && std::isfinite(o[2]))) finite = false;
    }
    return finite;
}

// 頂点 v（nv*3 の float）での、つぶれた面と伸びた面の数の合計。NumPy 版（Surface.measure）と同じ32ビットで、同じ順に計算する
// wide: 元の面積・長さが64ビット。割り算と比べるのも64ビットで行う
extern "C" __declspec(dllexport) int32_t hq_count(const Part* p, const float* v, int32_t wide) {
    int32_t n = 0;
    auto n2 = [](float a, float b, float c) { const float x = a * a, y = b * b, z = c * c; const float s = x + y; return s + z; };
    for (int32_t f = 0; f < p->nt; ++f) {
        const int32_t* t = p->tri + size_t(f) * 3;
        const float *A = v + size_t(t[0]) * 3, *B = v + size_t(t[1]) * 3, *C = v + size_t(t[2]) * 3;
        const float a0 = B[0] - A[0], a1 = B[1] - A[1], a2 = B[2] - A[2], b0 = C[0] - A[0], b1 = C[1] - A[1], b2 = C[2] - A[2];
        const float m0 = a1 * b2, k0 = a2 * b1, m1 = a2 * b0, k1 = a0 * b2, m2 = a0 * b1, k2 = a1 * b0;
        if (!std::isnan(p->area[f])) {
            const float now = std::sqrt(n2(m0 - k0, m1 - k1, m2 - k2));
            n += wide ? double(now) / p->area[f] < .1 : now / float(p->area[f]) < .1f;
        }
        const float e[3] = {n2(a0, a1, a2), n2(b0, b1, b2), n2(b0 - a0, b1 - a1, b2 - a2)};
        const double* L = p->length + size_t(f) * 3;
        bool far = false;
        for (int c = 0; c < 3; ++c)
            if (!std::isnan(L[c]) && (wide ? double(std::sqrt(e[c])) / L[c] > 2.5 : std::sqrt(e[c]) / float(L[c]) > 2.5f)) far = true;
        n += far;
    }
    return n;
}

// 描画へ渡す1部品の仕事。動かした頂点と、なめらかな向き（geom.normals と同じ値）を、描画の頂点の並びへ直接書く
struct Dress {
    const Part* p;
    const void* const* keys;
    const int32_t* const* ids;
    const int32_t* count;
    const double* value;
    const uint8_t* kind;
    const float* M;
    const int32_t* tri;       // nt*3  描く面の全部（検査用の tri は、つぶれた面を除いていることがある）
    const int32_t* weld;      // nv    同じ位置とみなす点の番号
    char* out;                // 頂点の並び。先頭から 位置・陰影の向き・形の向き（どれも float 3つ）
    int32_t nk, nt, groups, stride, finite, pad;
};

static void dress(Dress& d) {
    const int32_t n = d.p->nv, nt = d.nt;
    std::vector<float> x(size_t(n) * 3), c(size_t(nt) * 3);
    d.finite = hq_move(d.p, d.nk, d.keys, d.ids, d.count, d.value, d.kind, d.M, x.data());
    if (!d.finite) return;
    for (int32_t f = 0; f < nt; ++f) {
        const int32_t* t = d.tri + size_t(f) * 3;
        const float *A = x.data() + size_t(t[0]) * 3, *B = x.data() + size_t(t[1]) * 3, *C = x.data() + size_t(t[2]) * 3;
        const float a0 = B[0] - A[0], a1 = B[1] - A[1], a2 = B[2] - A[2], b0 = C[0] - A[0], b1 = C[1] - A[1], b2 = C[2] - A[2];
        const float m0 = a1 * b2, k0 = a2 * b1, m1 = a2 * b0, k1 = a0 * b2, m2 = a0 * b1, k2 = a1 * b0;
        float* o = c.data() + size_t(f) * 3;
        o[0] = m0 - k0; o[1] = m1 - k1; o[2] = m2 - k2;
    }
    std::vector<double> N(size_t(d.groups) * 3, 0.);
    for (int e = 0; e < 3; ++e)                       // 面の1つ目の角を全部、2つ目を全部…の順に足す。順を変えると最後の桁が変わる
        for (int32_t f = 0; f < nt; ++f) {
            double* q = N.data() + size_t(d.weld[d.tri[size_t(f) * 3 + e]]) * 3;
            const float* o = c.data() + size_t(f) * 3;
            q[0] += o[0]; q[1] += o[1]; q[2] += o[2];
        }
    for (int32_t g = 0; g < d.groups; ++g) {
        double* q = N.data() + size_t(g) * 3;
        const double r = std::sqrt((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]), s = r > 1e-12 ? r : 1e-12;
        q[0] /= s; q[1] /= s; q[2] /= s;
    }
    for (int32_t i = 0; i < n; ++i) {
        const double* q = N.data() + size_t(d.weld[i]) * 3;
        const float v[9] = {x[size_t(i) * 3], x[size_t(i) * 3 + 1], x[size_t(i) * 3 + 2], float(q[0]), float(q[1]), float(q[2]), float(q[0]), float(q[1]), float(q[2])};
        std::memcpy(d.out + size_t(i) * d.stride, v, sizeof v);
    }
}

// 部品ごとに並べて計算する。重い部品から渡すと、待ちが少ない
extern "C" __declspec(dllexport) void hq_dress(Dress* jobs, int32_t count, int32_t threads) {
    std::atomic<int32_t> next{0};
    auto work = [&] { for (int32_t i; (i = next++) < count;) dress(jobs[i]); };
    std::vector<std::thread> pool;
    for (int32_t i = 1; i < threads && i < count; ++i) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}

extern "C" __declspec(dllexport) int hq_version() { return 6; }
