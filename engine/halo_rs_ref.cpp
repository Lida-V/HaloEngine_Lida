// RS08・RS03 の比較用。halo_rs.rs と同じ計算順・同じ接続。製品では使わない。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using std::max;
using std::min;

API uint32_t hrs_abi() { return 1; }

static uint8_t direct_gamma(double linear) {
    return (uint8_t)std::nearbyint(255.0 * std::pow(min(max(linear, 0.0), 1.0), 1.0 / 2.2));
}

static int64_t raster(const double* q, const double* nrm, size_t count, const int64_t* tri, const int64_t* mat,
                      size_t m, const double* colors, size_t materials, const double* light, size_t size,
                      double* depth, uint8_t* rgb) {
    for (size_t i = 0; i < m * 3; i++) if (tri[i] < 0 || (size_t)tri[i] >= count) return -1;
    for (size_t i = 0; i < m; i++) if (mat[i] < 0 || (size_t)mat[i] >= materials) return -1;
    for (size_t i = 0; i < count * 3; i++) if (!std::isfinite(q[i]) || !std::isfinite(nrm[i])) return -1;
    for (size_t i = 0; i < materials * 3; i++) if (!std::isfinite(colors[i])) return -1;
    for (int i = 0; i < 3; i++) if (!std::isfinite(light[i])) return -1;
    const size_t total = size * size;
    std::vector<int64_t> owner(total, -1);
    // RS08のRust版と同じ区間幅。丸め境界を含む区間は直接計算する。
    static constexpr size_t N = 8192;
    static const auto levels = [] {
        std::array<uint8_t, N + 1> table{};
        for (size_t i = 0; i <= N; ++i) table[i] = direct_gamma((double)i / N);
        return table;
    }();
    auto encode = [](double x) {
        if (0.0 <= x && x < 1.0) {
            const size_t i = (size_t)(x * N);
            if (levels[i] == levels[i + 1]) return levels[i];
        }
        return direct_gamma(x);
    };
    std::fill_n(depth, total, -std::numeric_limits<double>::infinity());
    for (size_t k = 0; k < m; k++) {
        const double *a = q + tri[k * 3] * 3, *b = q + tri[k * 3 + 1] * 3, *c = q + tri[k * 3 + 2] * 3;
        auto low = [&](int j) { return max(std::ceil(min(min(a[j], b[j]), c[j])), 0.0); };
        auto high = [&](int j) { return min(std::floor(max(max(a[j], b[j]), c[j])) + 1.0, (double)size); };
        const double x0 = low(0), y0 = low(1), x1 = high(0), y1 = high(1);
        const double dx = b[0] - a[0], dy = b[1] - a[1], ex = c[0] - a[0], ey = c[1] - a[1];
        const double det = dx * ey - dy * ex;
        if (std::fabs(det) < 1e-12 || x1 <= x0 || y1 <= y0) continue;
        for (size_t y = (size_t)y0; y < (size_t)y1; y++) {
            const double py = (double)y - a[1];
            for (size_t x = (size_t)x0; x < (size_t)x1; x++) {
                const double px = (double)x - a[0];
                const double u = (px * ey - py * ex) / det, w = (dx * py - dy * px) / det, v = 1.0 - u - w;
                if (v < -1e-9 || u < -1e-9 || w < -1e-9) continue;
                const double z = (a[2] == b[2] && b[2] == c[2]) ? a[2] : v * a[2] + u * b[2] + w * c[2];
                const size_t i = y * size + x;
                if (z > depth[i]) { depth[i] = z; owner[i] = (int64_t)k; }
            }
        }
    }
    std::memset(rgb, 240, total * 6);
    uint8_t* clay = rgb + total * 3;
    const double gray[3] = {.67, .7, .75};
    // Rustと同じ8枠。材質と明るさの全ビットが同じときだけ色を再利用する。
    struct Entry {
        int64_t material = -1;
        uint64_t bits = 0;
        uint8_t paint[3] = {}, plain[3] = {};
    } recent[8];
    int64_t covered = 0;
    for (size_t i = 0; i < total; i++) {
        const int64_t k = owner[i];
        if (k < 0) continue;
        covered++;
        const double *a = nrm + tri[k * 3] * 3, *b = nrm + tri[k * 3 + 1] * 3, *c = nrm + tri[k * 3 + 2] * 3;
        // 面番号だけを保存し、最前面の画素でのみ係数を再計算する。
        const double *p = q + tri[k * 3] * 3, *s = q + tri[k * 3 + 1] * 3, *t = q + tri[k * 3 + 2] * 3;
        const double dx = s[0] - p[0], dy = s[1] - p[1], ex = t[0] - p[0], ey = t[1] - p[1];
        const double det = dx * ey - dy * ex;
        const double px = (double)(i % size) - p[0], py = (double)(i / size) - p[1];
        const double u = (px * ey - py * ex) / det, w = (dx * py - dy * px) / det, v = 1.0 - u - w;
        double n[3];
        for (int j = 0; j < 3; j++) n[j] = v * a[j] + u * b[j] + w * c[j];
        const double len = max(std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]), 1e-12);
        const double dot = n[0] / len * light[0] + n[1] / len * light[1] + n[2] / len * light[2];
        const double shade = .23 + .77 * min(max(dot, 0.0), 1.0);
        uint64_t bits;
        std::memcpy(&bits, &shade, sizeof(bits));
        Entry& e = recent[bits & 7];
        if (e.material != mat[k] || e.bits != bits) {
            e.material = mat[k];
            e.bits = bits;
            const double* color = colors + e.material * 3;
            for (int j = 0; j < 3; j++) {
                e.paint[j] = encode(shade * color[j]);
                e.plain[j] = encode(shade * gray[j]);
            }
        }
        std::memcpy(rgb + i * 3, e.paint, 3);
        std::memcpy(clay + i * 3, e.plain, 3);
    }
    return covered;
}

API int64_t hrs_raster(const double* q, const double* n, size_t count, const int64_t* tri, const int64_t* mat,
                       size_t m, const double* colors, size_t materials, const double* light, size_t size,
                       double* depth, uint8_t* rgb) {
    try { return raster(q, n, count, tri, mat, m, colors, materials, light, size, depth, rgb); }
    catch (...) { return -9; }
}

static size_t root(std::vector<size_t>& p, size_t i) {
    while (p[i] != i) { p[i] = p[p[i]]; i = p[i]; }
    return i;
}
static void join(std::vector<size_t>& p, size_t a, size_t b) {
    a = root(p, a); b = root(p, b); p[max(a, b)] = min(a, b);
}
struct Key { int64_t a, b; bool operator==(const Key& o) const { return a == o.a && b == o.b; } };
struct Hash { size_t operator()(const Key& k) const {
    uint64_t h = (uint64_t)k.a * 0x9E3779B97F4A7C15ull ^ ((uint64_t)k.b + 0x7F4A7C15ull) * 0xC2B2AE3D27D4EB4Full;
    return (size_t)(h ^ (h >> 29)); } };
struct Edge { size_t first, count; bool same; };

static int64_t topology(const int64_t* start, size_t faces, const int64_t* corner, size_t n, size_t ids,
                        int64_t* out, size_t capacity, int64_t* counts) {
    if (start[0] != 0 || start[faces] != (int64_t)n || ids > n) return -1;
    for (size_t f = 0; f < faces; f++) if (start[f + 1] < start[f] || start[f + 1] - start[f] < 3) return -1;
    for (size_t i = 0; i < n; i++) if (corner[i] < 0 || (size_t)corner[i] >= ids) return -1;
    std::vector<size_t> next(n), parent(n);
    std::iota(parent.begin(), parent.end(), size_t(0));
    for (size_t f = 0; f < faces; f++) {
        const size_t a = (size_t)start[f], b = (size_t)start[f + 1];
        for (size_t j = a; j < b; j++) {
            next[j] = j + 1 == b ? a : j + 1;
            for (size_t k = a; k < j; k++) if (corner[k] == corner[j]) join(parent, k, j);
        }
    }
    std::unordered_map<Key, size_t, Hash> lookup;
    lookup.reserve(n);
    std::vector<Edge> edges;
    edges.reserve(n);
    for (size_t j = 0; j < n; j++) {
        const int64_t a = corner[j], b = corner[next[j]];
        auto hit = lookup.emplace(Key{min(a, b), max(a, b)}, edges.size());
        if (hit.second) { edges.push_back({j, 1, false}); continue; }
        Edge& e = edges[hit.first->second];
        const bool same = corner[e.first] == a;
        if (++e.count == 2) e.same = same;
        join(parent, e.first, same ? j : next[j]);
        join(parent, next[e.first], same ? next[j] : j);
        if (a == b) join(parent, e.first, next[e.first]);
    }
    std::vector<size_t> group(ids, SIZE_MAX);
    std::vector<char> split(ids, 0);
    for (size_t j = 0; j < n; j++) {
        const size_t r = root(parent, j), v = (size_t)corner[j];
        if (group[v] == SIZE_MAX) group[v] = r; else if (group[v] != r) split[v] = 1;
    }
    std::vector<int64_t> found[3];
    for (const Edge& e : edges) {
        for (size_t j : {e.first, next[e.first]}) {
            char& s = split[(size_t)corner[j]];
            if (s) { s = 0; found[0].push_back((int64_t)j); }
        }
        if (e.count > 2) found[1].push_back((int64_t)e.first);
        else if (e.count == 2 && e.same) found[2].push_back((int64_t)e.first);
    }
    size_t at = 0;
    for (int i = 0; i < 3; i++) { counts[i] = (int64_t)found[i].size(); at += found[i].size(); }
    if (at > capacity) return -2;
    for (auto& row : found) out = std::copy(row.begin(), row.end(), out);
    return (int64_t)edges.size();
}

API int64_t hrs_topology(const int64_t* start, size_t faces, const int64_t* corner, size_t corners, size_t ids,
                         int64_t* out, size_t capacity, int64_t* counts) {
    try { return topology(start, faces, corner, corners, ids, out, capacity, counts); }
    catch (...) { return -9; }
}
