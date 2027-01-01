// 髪とスカートの揺れの内側の計算。準備（場・列・当たりの太さ）は halo/move/sway.py と surface.py が行い、ここは1カット分を回す。
// Copyright (c) 2026 Lida
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>
#include "halo_api.h"

namespace {
struct V { double x, y, z; };
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double len(V a) { return std::sqrt(dot(a, a)); }
inline V at(const double* p) { return {p[0], p[1], p[2]}; }
inline V unit(V a) { return a * (1 / std::max(len(a), 1e-12)); }
inline double clip(double v, double a, double b) { return std::min(std::max(v, a), b); }
inline double ss(double a, double b, double x) { double t = clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
struct M3 { double m[9]; };
inline M3 mat(const double* p) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = p[i]; return r; }
inline V operator*(const M3& a, V v) { auto m = a.m; return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z, m[6] * v.x + m[7] * v.y + m[8] * v.z}; }
inline V tmul(V v, const M3& a) { auto m = a.m; return {v.x * m[0] + v.y * m[3] + v.z * m[6], v.x * m[1] + v.y * m[4] + v.z * m[7], v.x * m[2] + v.y * m[5] + v.z * m[8]}; }   // 横ベクトル × 行列
inline M3 operator*(const M3& a, const M3& b) { M3 r; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r.m[i * 3 + j] = a.m[i * 3] * b.m[j] + a.m[i * 3 + 1] * b.m[3 + j] + a.m[i * 3 + 2] * b.m[6 + j]; return r; }
inline M3 between(V a, V b) {   // a → b の最小の回転
  a = a * (1 / (len(a) + 1e-12)); b = b * (1 / (len(b) + 1e-12)); double x = a.y * b.z - a.z * b.y, y = a.z * b.x - a.x * b.z, z = a.x * b.y - a.y * b.x, k = 1 / std::max(1 + dot(a, b), 1e-6);
  return {{1 - (y * y + z * z) * k, -z + x * y * k, y + x * z * k, z + x * y * k, 1 - (x * x + z * z) * k, -x + y * z * k, -y + x * z * k, x + y * z * k, 1 - (x * x + y * y) * k}}; }
inline M3 rot_axis(V ax, double ang) {
  ax = unit(ax); double c = std::cos(ang), s = std::sin(ang), t = 1. - c;
  return {{c + ax.x * ax.x * t, ax.x * ax.y * t - ax.z * s, ax.x * ax.z * t + ax.y * s,
           ax.y * ax.x * t + ax.z * s, c + ax.y * ax.y * t, ax.y * ax.z * t - ax.x * s,
           ax.z * ax.x * t - ax.y * s, ax.z * ax.y * t + ax.x * s, c + ax.z * ax.z * t}}; }
inline M3 partial_tilt(const M3& R, double f) {   // R = tiltR * yawR と分解し、tiltR^f * yawR を返す
  V up{R.m[2], R.m[5], R.m[8]}; double tilt = std::acos(clip(up.z, -1., 1.));
  if (tilt < 1e-6 || f >= 1.) return R;
  V ax{-up.y, up.x, 0.}; if (len(ax) < 1e-6) ax = {R.m[1], R.m[4], R.m[7]};
  return rot_axis(ax, tilt * (f - 1.)) * R; }
constexpr double CELL = .008, U2[2] = {1.6, 1.}, PI_D = 3.14159265358979323846;
constexpr double HAIR_OMEGA_MAX = 29.0;   // D29: 髪1関節の秒あたり角速度上限 rad/s（振れ幅>=80%と急跳ね抑制の両立）
constexpr double HAIR_SMOOTH_SIGMA = 0.036; // D29: 動画のみスパイク選択的ガウスならし σ（秒）
inline M3 trans3(const M3& a) { auto m = a.m; return {{m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]}}; }
inline V slerp_dir(V a, V b, double k) {
  double ang = std::acos(clip(dot(a, b), -1., 1.));
  if (ang < 1e-6 || k >= 1.) return b;
  if (k <= 0.) return a;
  double sn = std::max(std::sin(ang), 1e-6);
  return unit((a * std::sin((1. - k) * ang) + b * std::sin(k * ang)) * (1. / sn)); }
inline V clamp_ang_vel(V prev_u, V cur_u, double max_ang) {
  double ang = std::acos(clip(dot(prev_u, cur_u), -1., 1.));
  double knee = 0.80 * max_ang;
  if (ang <= knee || max_ang <= 1e-6) return cur_u;
  double span = max_ang - knee;
  double lim = knee + span * std::tanh((ang - knee) / span);
  return slerp_dir(prev_u, cur_u, lim / ang); }
}

// 引数の並び。sway.py の _native と必ずそろえる
struct SwayArgs {
  int N, M, F, s0, s1, pre, sub, caps, link, guard, fields, spots, wall, fps;
  const int *ok, *hair, *fbase, *fsx, *fsy, *trunk;
  const double *A, *B, *root, *drive, *W, *vec, *u0, *hang, *ln, *back, *air, *ride, *wind, *share, *linkW, *linkDen, *R0, *bmax, *v0;
  const double *gD, *gP, *mid, *flat, *lo, *n, *H, *far, *half, *head, *eye, *chin, *edge, *near_, *off, *lever, *home, *lim, *side, *reach, *grav, *floor_z, *imp, *follow;
  const int* turn;
  double g9;
  double* out;
};

namespace {
struct Sway {
  const SwayArgs& a; int N, M, C, nf, ns; std::vector<M3> d, dp; std::vector<V> p, c; std::vector<V> move; double fps;
  Sway(const SwayArgs& s) : a(s), N(s.N), M(s.M), C(s.caps), nf(s.fields), ns(s.spots), d(nf + 1), dp(nf + 1), p(nf + 1), c(nf + 1), move(s.N), fps(s.fps) {}

  double dist(int f, V q) const {   // 場 f での距離。箱の外は 0.1
    const double *l = a.lo + f * 3, *n = a.n + f * 3; double g[3] = {(q.x - l[0]) * (1 / CELL), (q.y - l[1]) * (1 / CELL), (q.z - l[2]) * (1 / CELL)};
    for (int k = 0; k < 3; k++) if (!(g[k] >= 0 && g[k] <= n[k])) return .1;
    int i = (int)g[0], j = (int)g[1], k = (int)g[2], sx = a.fsx[f], sy = a.fsy[f]; double x = g[0] - i, y = g[1] - j, z = g[2] - k; const double* v = a.flat + a.fbase[f] + (long long)i * sx + (long long)j * sy + k;
    double v00 = v[0] * (1 - x) + v[sx] * x, v01 = v[1] * (1 - x) + v[sx + 1] * x, v10 = v[sy] * (1 - x) + v[sx + sy] * x, v11 = v[sy + 1] * (1 - x) + v[sx + sy + 1] * x;
    return (v00 * (1 - y) + v10 * y) * (1 - z) + (v01 * (1 - y) + v11 * y) * z; }
  V away(int f, V q) const {
    V g{dist(f, {q.x + CELL, q.y, q.z}) - dist(f, {q.x - CELL, q.y, q.z}), dist(f, {q.x, q.y + CELL, q.z}) - dist(f, {q.x, q.y - CELL, q.z}), dist(f, {q.x, q.y, q.z + CELL}) - dist(f, {q.x, q.y, q.z - CELL})};
    return unit(g + V{1e-9, 1e-9, 1e-9}); }
  void bones(int fa, int fr, double u, V cs) {   // コマの間の、当たる骨の姿勢（最後が頭）
    int F = a.F; for (int k = 0; k <= nf; k++) {
      const double *D0 = a.gD + ((size_t)k * F + fa) * 9, *D1 = a.gD + ((size_t)k * F + fr) * 9; for (int i = 0; i < 9; i++) d[k].m[i] = D0[i] * (1 - u) + D1[i] * u;
      p[k] = at(a.gP + ((size_t)k * F + fa) * 3) * (1 - u) + at(a.gP + ((size_t)k * F + fr) * 3) * u + cs; if (k == nf) break;
      dp[k] = d[k]; if (a.turn[k]) for (int r = 0; r < 3; r++) std::swap(dp[k].m[r * 3 + 1], dp[k].m[r * 3 + 2]);
      c[k] = p[k] + d[k] * at(a.mid + k * 3); } }

  // 節 m の先 x を動かす量を move に入れる。動かす物が無ければ false
  bool push(int m, const std::vector<V>& hd, const std::vector<V>& x, const std::vector<M3>& R, std::vector<V>* trap_guide = nullptr) {
    bool hit = false; std::fill(move.begin(), move.end(), V{0, 0, 0});
    if (trap_guide) std::fill(trap_guide->begin(), trap_guide->end(), V{0, 0, 0});
    for (int f = 0; f < nf; f++) {
      double mn = DBL_MAX; for (int i = 0; i < N; i++) if (a.hair[i * M + m]) { V e = x[i] - c[f]; mn = std::min(mn, dot(e, e)); }
      if (mn > a.far[f]) continue; V hf = at(a.H + f * 3);
      for (int i = 0; i < N; i++) if (a.hair[i * M + m]) {
        V e = x[i] - c[f]; double rr = a.half[f] + a.reach[m * N + i]; if (dot(e, e) > rr * rr) continue;   // 届かない組は引かない
        auto local = [&](V v) { return tmul(v - p[f], dp[f]) + hf; }; const double* ed = a.edge + ((size_t)m * nf + f) * ns * N; const double* ne = a.near_ + ((size_t)m * nf + f) * 2 * N;
        double e1 = -DBL_MAX, e2 = -DBL_MAX; int j1 = 0, j2 = 0; V q1{}, q2{};
        for (int s = 0; s < ns; s++) { V q = local(hd[i] + R[i] * at(a.off + (((size_t)m * ns + s) * N + i) * 3)); double h = ed[s * N + i] - dist(f, q); if (h > e1) { e1 = h; j1 = s; q1 = q; } }
        for (int s = 0; s < 2; s++) { V q = local(s ? x[i] : (hd[i] + x[i]) * .5); double h = ne[s * N + i] - dist(f, q); if (h > e2) { e2 = h; j2 = s; q2 = q; } }
        auto way = [&](V q, double h, int s) { V w = away(f, q); if (a.trunk[f]) { double t = clip((h - .02) / .02, 0, 1); w = unit(w * (1 - t) + at(a.home + (((size_t)m * ns + s) * N + i) * 3) * t + V{1e-9, 1e-9, 1e-9}); } return dp[f] * w; };   // 奥へ入った点は、近い面ではなく、休止でいた側へ戻す
        V w1{}, w2{}; if (e1 > 0) w1 = way(q1, e1, j1); if (e2 > 0) w2 = way(q2, e2, 0);
        if (trap_guide && (e1 > 0 || e2 > 0)) {
          // 胴体（および肩/上腕）の逆側に引っ掛かった毛束を、側面回りに home 側へ滑らせる接線方向を重み付きで記録
          // home 側へ戻るほど滑らかに 0 へ収束させ、休止位置のオーバーシュートを防ぐ
          int sg_idx = (e1 >= e2) ? j1 : 0;
          V ql = (e1 >= e2) ? q1 : q2;
          V aw = away(f, ql);
          V hm_l = unit(at(a.home + (((size_t)m * ns + sg_idx) * N + i) * 3) + V{1e-9, 1e-9, 1e-9});
          if (a.turn[f]) std::swap(hm_l.y, hm_l.z);   // turn=true の場は y,z 入替座標
          double align = dot(aw, hm_l);
          double w_trap = 0.;
          if (a.trunk[f] && align < 0.25) w_trap = clip((0.25 - align) / 0.65, 0., 1.);
          else if (!a.trunk[f] && a.turn[f] && align < 0.05) w_trap = clip((0.05 - align) / 0.55, 0., 1.);
          if (w_trap > 1e-3) {
            V side_l = hm_l - aw * align;
            if (len(side_l) < 0.25) {
              double sy = (ql.y >= hf.y) ? 1.0 : -1.0;
              side_l = V{0., sy, 0.};
            }
            (*trap_guide)[i] = (*trap_guide)[i] + (dp[f] * unit(side_l)) * w_trap;
          }
        }
        // D24-7: lever の過緩和（最大2.0）による静止境界チャタリングを防ぐため、1回の押し出しゲインを制限
        if (e1 > 0) { hit = true; double lv = std::min(a.lever[((size_t)m * ns + j1) * N + i], 1.05); double much = e1 * lv; move[i] = move[i] + w1 * std::max(much - std::max(dot(move[i], w1), 0.), 0.); }   // すでに押した量のうち同じ向きの分は差し引く
        if (e2 > 0) { hit = true; move[i] = move[i] + w2 * (e2 * std::min(U2[j2], 1.0)); } } }
    if (a.wall) {   // 顔の前へ回り込まない
      V hh = at(a.head), ey = at(a.eye), ch = at(a.chin), ax{d[nf].m[1], d[nf].m[4], d[nf].m[7]};
      for (int i = 0; i < N; i++) if (a.hair[i * M + m]) {
        double be = -DBL_MAX; int bj = 0;
        for (int s = 0; s < 2; s++) { V q = tmul((s ? x[i] : (hd[i] + x[i]) * .5) - p[nf], d[nf]) + hh; double l = a.lim[((size_t)m * 2 + s) * N + i] * ss(ey.x - .07, ey.x - .035, q.x) * ss(ch.z - .11, ch.z - .01, q.z) * (1 - ss(ey.z + .02, ey.z + .06, q.z)), h = l > 0 ? l - q.y * a.side[((size_t)m * 2 + s) * N + i] : 0; if (h > be) { be = h; bj = s; } }
        if (be > 0) { hit = true; move[i] = move[i] + ax * (a.side[((size_t)m * 2 + bj) * N + i] * be * U2[bj]); } } }
    return hit; }

  // state があれば、前の続き（位置と速さ）から、コマ s0 → s0+1 の1つだけを進める。fresh なら落ち着かせてから state へ残す
  void run(double* state = nullptr, bool fresh = true) {
    int F = a.F, fn = a.s1 - a.s0; double dt = 1. / (fps * a.sub); size_t NM = (size_t)N * M;
    std::vector<V> cur(NM), vel(NM), nxt(NM), nrm(NM), push_disp(NM), fix(N * (size_t)(M + 1)), va(N), a0(N), b0(N), hd(N), hd_prev(N), x(N), x0(N), rest(N), rest_o(N), rest_dir(NM), dv(N), Ac(C), ab(C), prev_u(NM); std::vector<double> inv(C), tilt_w(N); std::vector<M3> R(N), Rh(N), Rh_prev(N), Rs(NM), Rn(N); bool first = true; V vm{0, 0, 0}; for (int i = 0; i < N; i++) vm = vm + at(a.v0 + i * 3); vm = vm * (1. / N); bool go = state && !fresh;
    for (int i = 0; i < N; i++) { Rh_prev[i] = mat(a.drive + ((size_t)i * F + a.s0) * 9); }
    if (go) { first = false; for (size_t q = 0; q < NM; q++) { cur[q] = at(state + q * 3); vel[q] = at(state + (NM + q) * 3); } }
    for (int f = go ? 1 : -a.pre; f < (go ? 2 : fn); f++) {
      int fr = a.s0 + std::max(f, 0), fa = std::max(a.s0, a.s0 + f - 1); double k0 = f <= 0 ? (f - 1) / fps : 0, k1 = f <= 0 ? f / fps : 0; V W = at(a.W + (f + a.pre) * 3), imp = a.imp ? at(a.imp + (f + a.pre) * 3) : V{0, 0, 0};
      for (int i = 0; i < N; i++) { V v = at(a.v0 + i * 3); a0[i] = at(a.root + ((size_t)i * F + fa) * 3) + v * k0; b0[i] = at(a.root + ((size_t)i * F + fr) * 3) + v * k1; va[i] = (b0[i] - a0[i]) * fps; hd_prev[i] = a0[i]; }
      for (int j = 0; j < a.sub; j++) {
        double u = (double)(j + 1) / a.sub; V cs = vm * k0 + vm * (k1 - k0) * u; double fz = a.floor_z ? a.floor_z[fa] * (1 - u) + a.floor_z[fr] * u : .012;
        for (int k = 0; k < C; k++) { V A0 = at(a.A + ((size_t)fa * C + k) * 3), A1 = at(a.A + ((size_t)fr * C + k) * 3), B0 = at(a.B + ((size_t)fa * C + k) * 3), B1 = at(a.B + ((size_t)fr * C + k) * 3); Ac[k] = A0 + (A1 - A0) * u + cs; ab[k] = B0 + (B1 - B0) * u + cs - Ac[k]; inv[k] = 1 / std::max(dot(ab[k], ab[k]), 1e-9); }
        for (int i = 0; i < N; i++) { hd[i] = a0[i] + (b0[i] - a0[i]) * u; R[i] = Rh[i] = mat(a.drive + ((size_t)i * F + fr) * 9); tilt_w[i] = a.follow ? ss(5. * PI_D / 180., 12. * PI_D / 180., std::acos(clip(Rh[i].m[8], -1., 1.))) : 0.; }
        if (first) { first = false; for (int i = 0; i < N; i++) { Rh_prev[i] = Rh[i]; hd_prev[i] = hd[i]; V s = hd[i]; for (int m = 0; m < M; m++) { s = s + R[i] * at(a.vec + (i * M + m) * 3); cur[i * M + m] = s; vel[i * M + m] = va[i]; } } }
        // D29: 直前サブステップの方向を現頭座標系へ移して角速度制限に使う（直前ルート位置 hd_prev を使用）
        for (int i = 0; i < N; i++) {
          M3 dR = Rh[i] * trans3(Rh_prev[i]);
          V p0 = hd_prev[i];
          for (int m = 0; m < M; m++) {
            int q = i * M + m;
            if (a.ok[q]) prev_u[q] = unit(dR * unit(cur[q] - p0));
            else prev_u[q] = Rh[i] * at(a.u0 + q * 3);
            p0 = cur[q];
          }
        }
        if (a.guard) bones(fa, fr, u, cs);
        std::fill(nrm.begin(), nrm.end(), V{0, 0, 0}); std::fill(push_disp.begin(), push_disp.end(), V{0, 0, 0}); std::fill(fix.begin(), fix.end(), V{0, 0, 0});
        for (int m = 0; m < M; m++) {
          auto pull = [&](int i) { V y = x[i] - hd[i]; x[i] = hd[i] + y * (a.ln[i * M + m] / std::max(len(y), 1e-9)); };
          auto keep_floor = [&](int i, int q) {
            if (x[i].z >= fz) return false;
            V bef = x[i];
            x[i].z = fz; nrm[q] = nrm[q] + V{0, 0, 1};
            double dz = fz - hd[i].z, L = a.ln[q];
            if (std::fabs(dz) < L) {
              double hx = x[i].x - hd[i].x, hy = x[i].y - hd[i].y, h0 = std::hypot(hx, hy), h1 = std::sqrt(std::max(L * L - dz * dz, 0.));
              if (h0 > 1e-6) { double s = h1 / h0; x[i].x = hd[i].x + hx * s; x[i].y = hd[i].y + hy * s; }
              else { x[i].x = hd[i].x + h1; }
            } else { pull(i); }
            push_disp[q] = push_disp[q] + (x[i] - bef);
            return true; };
          for (int i = 0; i < N; i++) {
            int q = i * M + m; V u0q = at(a.u0 + q * 3), hq = at(a.hang + q * 3);
            rest_o[i] = R[i] * u0q; V hm = R[i] * hq; rest[i] = rest_o[i];
            if (a.follow && tilt_w[i] > 0. && a.hair[q]) {
              double fq = a.follow[q], mix = tilt_w[i] * (1. - fq);
              if (mix > 1e-6) {
                M3 Rf = partial_tilt(Rh[i], fq); double fk = 0.25 + 0.75 * fq;
                V u_vert = unit((Rf * u0q) * fk + V{0., 0., -1.} * (1. - fk));
                V h_t = (Rf * hq) * fk;
                rest[i] = unit(rest_o[i] * (1. - mix) + u_vert * mix);
                hm = hm * (1. - mix) + h_t * mix;
              }
            }
            rest_dir[q] = rest[i];
            double gv = a.grav ? a.grav[i] : 1.;
            V ac = W * a.wind[i] + imp + rest[i] * a.back[q] + (V{0, 0, -1} - hm) * (a.g9 * gv) + (va[i] * a.ride[i] - vel[q]) * a.air[i];   // 作った形は、重さとつり合った形とみなす
            x[i] = x0[i] = cur[q] + vel[q] * dt + ac * (dt * dt); pull(i); if (a.ok[q]) fix[i * (size_t)(M + 1) + m] = x[i] - x0[i]; }
          bool act = false; for (int i = 0; i < N && !act; i++) for (int k = 0; k < C; k++) if (a.R0[((size_t)i * M + m) * C + k] > 0) { act = true; break; }
          std::vector<V> pre_cap(N); if (act) for (int i = 0; i < N; i++) pre_cap[i] = x[i];
          for (int r = 0; r < (act ? 3 : 1); r++) {
            bool any = false;
            if (act) for (int i = 0; i < N; i++) {
              double best = 0, bl = 0; V bd{};
              const double* radius = a.R0 + ((size_t)i * M + m) * C;
              for (int k = 0; k < C; k++) {
                // 無効な組と接触しない組は距離の平方根まで求めない。
                if (radius[k] <= 0) continue;
                V pa = x[i] - Ac[k];
                double t = clip(dot(pa, ab[k]) * inv[k], 0, 1);
                V e = pa - ab[k] * t;
                double l2 = dot(e,e);
                if (l2 > radius[k]*radius[k]) continue;
                double l = std::sqrt(l2), h = radius[k] - l;
                if (h > best) { best = h; bl = l; bd = e; }
              }
              if (best > 0) { any = true; V w = bd * (1 / std::max(bl, 1e-6)); nrm[i * M + m] = nrm[i * M + m] + w; x[i] = x[i] + w * best; } }
            bool hf = false; for (int i = 0; i < N; i++) if (a.ok[i * M + m] && keep_floor(i, i * M + m)) hf = true;
            if (!any && !hf) break;
            if (any) for (int i = 0; i < N; i++) { if (a.ok[i * M + m] && !keep_floor(i, i * M + m)) pull(i); } }
          if (act) for (int i = 0; i < N; i++) { int q = i * M + m; if (a.ok[q]) push_disp[q] = push_disp[q] + (x[i] - pre_cap[i]); }
          for (int i = 0; i < N; i++) { V y = x[i] - hd[i]; dv[i] = y * (1 / (len(y) + 1e-12)) - rest[i]; }
          for (int i = 0; i < N; i++) {
            V y = dv[i]; if (a.link) {
              double sh = a.share[i];
              if (a.follow && a.hair[i * M + m] && tilt_w[i] > 0.) sh *= (1. - tilt_w[i]);   // D24: 傾頭時は背面押し出しの隣列伝播を抑える
              if (sh > 1e-6) { V s{0, 0, 0}; for (int k = 0; k < N; k++) if (a.linkW[i * N + k] != 0 && a.ok[k * M + m]) s = s + dv[k] * a.linkW[i * N + k]; y = y * (1 - sh) + s * (sh / a.linkDen[m * N + i]); } }   // となりの列と、休止からのずれをそろえる
            y = rest[i] + y; y = y * (1 / (len(y) + 1e-12)); double ang = std::acos(clip(dot(y, rest[i]), -1, 1)), k = std::min(1., a.bmax[i * M + m] / std::max(ang, 1e-6));
            if (k < 1) { double sn = std::max(std::sin(ang), 1e-6); y = (rest[i] * std::sin((1 - k) * ang) + y * std::sin(k * ang)) * (1 / sn); }   // 曲がりの上限
            if (a.hair[i * M + m]) y = clamp_ang_vel(prev_u[i * M + m], y, HAIR_OMEGA_MAX * dt);   // D29: 秒あたり角速度の滑らか上限
            x[i] = hd[i] + y * a.ln[i * M + m]; }
          if (a.guard) {
            std::vector<V> pre_g(N), trap_g(N); for (int i = 0; i < N; i++) pre_g[i] = x[i];
            for (int r = 0; r < 3; r++) {
              for (int i = 0; i < N; i++) if (a.hair[i * M + m]) Rn[i] = between(rest_o[i], x[i] - hd[i]) * R[i];
              if (!push(m, hd, x, Rn, r == 0 ? &trap_g : nullptr)) break;
              double relax = 0.58;
              for (int i = 0; i < N; i++) {
                V e = move[i] * relax;
                if (std::max({std::fabs(e.x), std::fabs(e.y), std::fabs(e.z)}) > 1e-6) nrm[i * M + m] = nrm[i * M + m] + unit(e);
                x[i] = x[i] + e;
                // D24-5: 直立低速復帰中（頭傾き<18° かつ 根元速さ<0.35m/s）のみ、逆側〜側面の後ろ髪を側面回りへ重み付きで滑らせる
                if (r == 0 && a.hair[i * M + m] && Rh[i].m[8] > 0.94 && len(va[i]) < 0.35) {
                  double g_mag = std::min(len(trap_g[i]), 1.0);
                  if (g_mag > 1e-3) x[i] = x[i] + unit(trap_g[i]) * (1.05 * g_mag * dt);
                }
                pull(i);
              } }
            for (int i = 0; i < N; i++) { int q = i * M + m; if (a.hair[q]) push_disp[q] = push_disp[q] + (x[i] - pre_g[i]); } }
          for (int i = 0; i < N; i++) { int q = i * M + m; if (!a.ok[q]) x[i] = hd[i]; else { keep_floor(i, q); R[i] = between(rest_o[i], x[i] - hd[i]) * R[i]; } nxt[q] = x[i]; Rs[q] = R[i]; hd[i] = x[i]; } }
        for (int i = 0; i < N; i++) {
          for (int m = 0; m < M; m++) {   // 先を長さへ引き戻した分＋押し出し変位は速度注入から除き、接触時はdt不変の減衰で静止安定化
            int q = i * M + m; double h = len(nrm[q]); V un = nrm[q] * (1 / std::max(h, 1e-9));
            V v = (nxt[q] - cur[q] - fix[i * (size_t)(M + 1) + m + 1] * .92 - push_disp[q] * (a.hair[q] ? 1.0 : .0)) * (1 / dt) - va[i];
            if (a.hair[q]) {
              if (h > 0) {
                v = v - un * std::max(dot(v, un), 0.);
                v = v * std::exp(-26.8 * dt);   // 120Hz で 0.80 と等価な dt 不変減衰
              }
            } else {
              v = v - un * std::max(dot(v, un), 0.);
              if (h > 0) v = v * .80;
            }
            double vmax = a.hair[q] ? std::min(6., std::max(2.4, HAIR_OMEGA_MAX * a.ln[q])) : 6.;
            vel[q] = v * std::min(1., vmax / std::max(len(v), 1e-9)) + va[i];
          } }
        for (int i = 0; i < N; i++) hd_prev[i] = a0[i] + (b0[i] - a0[i]) * u;
        Rh_prev = Rh; cur.swap(nxt); }
      if (f >= 0) for (size_t q = 0; q < NM; q++) std::copy(Rs[q].m, Rs[q].m + 9, a.out + (q * F + fr) * 9); }
    // D29: 動画のみ、カット (s0, s1) 内でスパイク選択的（適応型）に髪の方向を頭座標系で時間ならしし、当たりを再適用する
    // 滑らかな山谷（2次差分角が小さいコマ）は無変更で通過させて振れ幅を保ち、急折れスパイクのみガウス平滑へ寄せる
    if (!state && fn >= 3) {
      double sig = HAIR_SMOOTH_SIGMA * fps;
      int hw = std::max(1, (int)std::ceil(2.5 * sig));
      std::vector<double> kw(2 * hw + 1); double ksum = 0.;
      for (int d = -hw; d <= hw; d++) { kw[d + hw] = std::exp(-0.5 * (d * d) / std::max(sig * sig, 1e-6)); ksum += kw[d + hw]; }
      for (double& v : kw) v /= ksum;
      double s_fps = clip(24.0 / std::max(fps, 1.0), 0.25, 1.5);
      double th_lo = 0.062 * s_fps;   // ~3.5° @24fps
      double th_hi = 0.175 * s_fps;   // ~10.0° @24fps
      std::vector<V> raw_rel(NM * (size_t)fn), sm_rel(NM * (size_t)fn);
      std::vector<double> err_buf(fn), sw_buf(fn), sw_eff(fn), med_tmp;
      std::vector<char> dirty(fn, 0);
      med_tmp.reserve(7);
      std::vector<bool> has_hair(M, false);
      for (int i = 0; i < N; i++) for (int m = 0; m < M; m++) {
        int q = i * M + m; if (!a.hair[q]) continue;
        has_hair[m] = true; V u0q = at(a.u0 + q * 3);
        for (int f = 0; f < fn; f++) {
          int fr = a.s0 + f; M3 Rq = mat(a.out + ((size_t)q * F + fr) * 9), Rhq = mat(a.drive + ((size_t)i * F + fr) * 9);
          raw_rel[(size_t)q * fn + f] = unit(tmul(Rq * u0q, Rhq)); } }
      bool any_dirty = false;
      for (int i = 0; i < N; i++) for (int m = 0; m < M; m++) {
        int q = i * M + m; if (!a.hair[q]) continue;
        std::fill(err_buf.begin(), err_buf.end(), 0.);
        std::fill(sw_buf.begin(), sw_buf.end(), 0.);
        for (int f = 1; f < fn - 1; f++) {
          V mid_d = unit(raw_rel[(size_t)q * fn + f - 1] + raw_rel[(size_t)q * fn + f + 1]);
          err_buf[f] = std::acos(clip(dot(raw_rel[(size_t)q * fn + f], mid_d), -1., 1.));
        }
        // 局所中央値比で「滑らかな運動の山谷」と「孤立急折れスパイク」を分離する
        for (int f = 1; f < fn - 1; f++) {
          med_tmp.clear();
          for (int d = -3; d <= 3; d++) {
            int ff = std::min(std::max(f + d, 0), fn - 1);
            med_tmp.push_back(err_buf[ff]);
          }
          std::nth_element(med_tmp.begin(), med_tmp.begin() + med_tmp.size() / 2, med_tmp.end());
          double med = med_tmp[med_tmp.size() / 2];
          double spike_ratio = err_buf[f] / std::max(med, 1e-4);
          double w_abs = ss(th_lo, th_hi, err_buf[f]);
          double w_rel = ss(1.25, 2.0, spike_ratio);
          sw_buf[f] = std::max(ss(th_hi * 0.90, th_hi * 1.45, err_buf[f]), w_abs * w_rel);
        }
        for (int f = 0; f < fn; f++) {
          double w = sw_buf[f];
          if (f > 0) w = std::max(w, 0.55 * sw_buf[f - 1]);
          if (f + 1 < fn) w = std::max(w, 0.55 * sw_buf[f + 1]);
          sw_eff[f] = w;
        }
        for (int f = 0; f < fn; f++) {
          double w = sw_eff[f];
          V r0 = raw_rel[(size_t)q * fn + f];
          if (w <= 1e-4) { sm_rel[(size_t)q * fn + f] = r0; continue; }
          dirty[f] = 1; any_dirty = true;
          V acc{0., 0., 0.};
          for (int d = -hw; d <= hw; d++) { int ff = std::min(std::max(f + d, 0), fn - 1); acc = acc + raw_rel[(size_t)q * fn + ff] * kw[d + hw]; }
          sm_rel[(size_t)q * fn + f] = slerp_dir(r0, unit(acc), w); } }
      // 静止時などスパイクが一切無いフレームは再衝突を飛ばし、動画と Live の完全一致を保つ
      if (any_dirty) for (int f = 0; f < fn; f++) {
        if (!dirty[f]) continue;
        int fr = a.s0 + f; double fz = a.floor_z ? a.floor_z[fr] : .012;
        for (int k = 0; k < C; k++) { Ac[k] = at(a.A + ((size_t)fr * C + k) * 3); ab[k] = at(a.B + ((size_t)fr * C + k) * 3) - Ac[k]; inv[k] = 1 / std::max(dot(ab[k], ab[k]), 1e-9); }
        for (int i = 0; i < N; i++) { hd[i] = at(a.root + ((size_t)i * F + fr) * 3); R[i] = Rh[i] = mat(a.drive + ((size_t)i * F + fr) * 9); }
        if (a.guard) bones(fr, fr, 1., V{0., 0., 0.});
        for (int m = 0; m < M; m++) {
          auto pull = [&](int i) { V y = x[i] - hd[i]; x[i] = hd[i] + y * (a.ln[i * M + m] / std::max(len(y), 1e-9)); };
          auto keep_floor = [&](int i, int q) {
            if (x[i].z >= fz) return false;
            x[i].z = fz; double dz = fz - hd[i].z, L = a.ln[q];
            if (std::fabs(dz) < L) {
              double hx = x[i].x - hd[i].x, hy = x[i].y - hd[i].y, h0 = std::hypot(hx, hy), h1 = std::sqrt(std::max(L * L - dz * dz, 0.));
              if (h0 > 1e-6) { double s = h1 / h0; x[i].x = hd[i].x + hx * s; x[i].y = hd[i].y + hy * s; }
              else { x[i].x = hd[i].x + h1; }
            } else { pull(i); }
            return true; };
          for (int i = 0; i < N; i++) {
            int q = i * M + m; rest_o[i] = R[i] * at(a.u0 + q * 3);
            if (!a.ok[q]) { x[i] = hd[i]; continue; }
            if (a.hair[q]) x[i] = hd[i] + (Rh[i] * sm_rel[(size_t)q * fn + f]) * a.ln[q];
            else x[i] = hd[i] + (mat(a.out + ((size_t)q * F + fr) * 9) * at(a.u0 + q * 3)) * a.ln[q]; }
          if (has_hair[m]) {
            bool act = false; for (int i = 0; i < N && !act; i++) if (a.hair[i * M + m]) for (int k = 0; k < C; k++) if (a.R0[((size_t)i * M + m) * C + k] > 0) { act = true; break; }
            for (int r = 0; r < (act ? 3 : 1); r++) {
              bool any = false;
              if (act) for (int i = 0; i < N; i++) if (a.hair[i * M + m]) {
                double best = -DBL_MAX, bl = 0; V bd{}; for (int k = 0; k < C; k++) { V pa = x[i] - Ac[k]; double t = clip(dot(pa, ab[k]) * inv[k], 0, 1); V e = pa - ab[k] * t; double l = len(e), h = a.R0[((size_t)i * M + m) * C + k] - l; if (h > best) { best = h; bl = l; bd = e; } }
                if (best > 0) { any = true; V w = bd * (1 / std::max(bl, 1e-6)); x[i] = x[i] + w * best; } }
              bool hf = false; for (int i = 0; i < N; i++) if (a.hair[i * M + m] && keep_floor(i, i * M + m)) hf = true;
              if (!any && !hf) break;
              if (any) for (int i = 0; i < N; i++) if (a.hair[i * M + m] && !keep_floor(i, i * M + m)) pull(i); }
            if (a.guard) for (int r = 0; r < 3; r++) {
              for (int i = 0; i < N; i++) if (a.hair[i * M + m]) Rn[i] = between(rest_o[i], x[i] - hd[i]) * R[i];
              if (!push(m, hd, x, Rn)) break;
              for (int i = 0; i < N; i++) if (a.hair[i * M + m]) { x[i] = x[i] + move[i] * 0.58; pull(i); } } }
          for (int i = 0; i < N; i++) {
            int q = i * M + m; if (!a.ok[q]) { x[i] = hd[i]; continue; }
            if (a.hair[q]) {
              keep_floor(i, q);
              // 再衝突後の単発急跳ねを抑える（前コマ方向から 34° @24fps を大きく超える場合のみ滑らかに制限）
              if (f > 0) {
                int fr_p = a.s0 + f - 1;
                V prev_world = Rh[i] * unit(tmul(mat(a.out + ((size_t)q * F + fr_p) * 9) * at(a.u0 + q * 3), mat(a.drive + ((size_t)i * F + fr_p) * 9)));
                V cur_world = unit(x[i] - hd[i]);
                double max_snap = 0.58 * s_fps;  // ~33.2° @24fps
                if (std::acos(clip(dot(prev_world, cur_world), -1., 1.)) > max_snap) {
                  x[i] = hd[i] + clamp_ang_vel(prev_world, cur_world, max_snap) * a.ln[q];
                }
              }
              R[i] = between(rest_o[i], x[i] - hd[i]) * R[i]; std::copy(R[i].m, R[i].m + 9, a.out + ((size_t)q * F + fr) * 9); }
            else R[i] = mat(a.out + ((size_t)q * F + fr) * 9);
            hd[i] = x[i]; } } } }
    if (state) for (size_t q = 0; q < NM; q++) { double* c = state + q * 3; double* w = c + NM * 3; c[0] = cur[q].x; c[1] = cur[q].y; c[2] = cur[q].z; w[0] = vel[q].x; w[1] = vel[q].y; w[2] = vel[q].z; } }
};
}

API int hs_size() { return (int)sizeof(SwayArgs); }
API void hs_sway(const SwayArgs* a) { Sway(*a).run(); }
API void hs_live(const SwayArgs* a, double fps, double* state, int fresh) { Sway s(*a); s.fps = fps; s.run(state, fresh != 0); }
#include "live_pose.inl"
