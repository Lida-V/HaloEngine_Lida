// Copyright (c) 2026 Lida
// 面の木（光線・最近点）。halo_core.cpp と halo_calc.cpp が同じ物を読む。
struct V3 { double x, y, z; };
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
struct Node { double lo[3], hi[3]; int a, b; };   // b>0: 葉（a から b 枚）、b<0: 子は a と -b
struct Tree { std::vector<V3> p; std::vector<int> t, order; std::vector<Node> n; };

static int build(Tree& T, std::vector<V3>& c, int s, int e) {
  Node n; for (int k = 0; k < 3; k++) { n.lo[k] = 1e30; n.hi[k] = -1e30; }
  for (int i = s; i < e; i++) for (int j = 0; j < 3; j++) {
    const double* q = &T.p[T.t[T.order[i] * 3 + j]].x;
    for (int k = 0; k < 3; k++) { n.lo[k] = std::min(n.lo[k], q[k]); n.hi[k] = std::max(n.hi[k], q[k]); }
  }
  int id = (int)T.n.size(); T.n.push_back(n);
  if (e - s <= 4) { T.n[id].a = s; T.n[id].b = e - s; return id; }
  int ax = 0; double w = -1;
  for (int k = 0; k < 3; k++) if (n.hi[k] - n.lo[k] > w) { w = n.hi[k] - n.lo[k]; ax = k; }
  int m = (s + e) / 2;
  std::nth_element(T.order.begin() + s, T.order.begin() + m, T.order.begin() + e, [&](int a, int b) { return (&c[a].x)[ax] < (&c[b].x)[ax]; });
  int l = build(T, c, s, m), r = build(T, c, m, e);
  T.n[id].a = l; T.n[id].b = -r; return id;
}

API void* ht_new(int np, const double* p, int nt, const int* t) {
  auto T = new Tree; T->p.resize(np); memcpy(T->p.data(), p, (size_t)np * 24);
  T->t.assign(t, t + (size_t)nt * 3); T->order.resize(nt); std::iota(T->order.begin(), T->order.end(), 0);
  std::vector<V3> c(nt);
  for (int i = 0; i < nt; i++) c[i] = (T->p[t[i * 3]] + T->p[t[i * 3 + 1]] + T->p[t[i * 3 + 2]]) * (1 / 3.);
  T->n.reserve(nt); if (nt) build(*T, c, 0, nt); return T;
}
API void ht_free(void* h) { delete (Tree*)h; }

#if defined(_WIN32)
// Windows スレッドプールで並列実行（毎回 std::thread を作らず、DLL 終了時のデッドロックも回避）
template <class F>
static void par(int n, F f) {
  if (n <= 0) return;
  int k = std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
  if (n < 1024 || k == 1) { for (int j = 0; j < n; j++) f(j); return; }
  struct Task { F* fn; int lo, hi; };
  std::vector<Task> tasks(k);
  std::vector<PTP_WORK> works(k, nullptr);
  auto cb = [](PTP_CALLBACK_INSTANCE, PVOID ctx, PTP_WORK) {
    auto* t = (Task*)ctx;
    for (int j = t->lo; j < t->hi; j++) (*t->fn)(j);
  };
  for (int i = 0; i < k; i++) {
    tasks[i] = {&f, (int)((long long)n * i / k), (int)((long long)n * (i + 1) / k)};
    if (tasks[i].lo >= tasks[i].hi) continue;
    works[i] = CreateThreadpoolWork(cb, &tasks[i], nullptr);
    if (works[i]) SubmitThreadpoolWork(works[i]);
    else for (int j = tasks[i].lo; j < tasks[i].hi; j++) f(j);
  }
  for (auto w : works) if (w) { WaitForThreadpoolWorkCallbacks(w, FALSE); CloseThreadpoolWork(w); }
}
#else
// 件数が少ないときはその場で計算する。スレッドを作れないときも、その分を呼び出し側で計算する。
template <class F>
static void par(int n, F f) {
  if (n <= 0) return;
  int k = std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
  if (n < 1024 || k == 1) { for (int j = 0; j < n; j++) f(j); return; }
  auto run = [&](int i) { for (int j = (int)((long long)n * i / k), e = (int)((long long)n * (i + 1) / k); j < e; j++) f(j); };
  std::vector<std::thread> th; th.reserve(k);
  for (int i = 1; i < k; i++) {
    try { th.emplace_back(run, i); } catch (...) { run(i); }
  }
  run(0);
  for (auto& t : th) t.join();
}
#endif

static bool hitBox(const Node& q, const V3& O, const V3& D, const double iv[3], double best, double& tnear) {
  double a = 0, b = best;
  const double* o = &O.x;
  const double* d = &D.x;
  for (int k = 0; k < 3; k++) {
    if (d[k] == 0.0) {  // +0.0 と -0.0 を同一扱い
      if (!(o[k] >= q.lo[k] - 1e-12 && o[k] <= q.hi[k] + 1e-12)) return false;
      continue;
    }
    double u = (q.lo[k] - o[k]) * iv[k], v = (q.hi[k] - o[k]) * iv[k];
    if (u > v) std::swap(u, v);
    if (u > a) a = u;
    if (v < b) b = v;
    if (a > b + 1e-12) return false;
  }
  tnear = a;
  return a <= b + 1e-12;
}

API void ht_ray(void* h, int n, const double* o, const double* d, double maxd, double* dist, int* tri) {   // 当たらなければ dist = inf, tri = -1
  auto& T = *(Tree*)h;
  par(n, [=, &T](int i) {
    V3 O{o[i * 3], o[i * 3 + 1], o[i * 3 + 2]}, D{d[i * 3], d[i * 3 + 1], d[i * 3 + 2]};
    double best = maxd; int hit = -1;
    int st[256], sp = 0; std::vector<int> spill;
    auto push = [&](int idx) { if (sp < 256) st[sp++] = idx; else spill.push_back(idx); };
    auto pop = [&]() { if (!spill.empty()) { int x = spill.back(); spill.pop_back(); return x; } return st[--sp]; };
    auto has = [&]() { return sp > 0 || !spill.empty(); };
    if (!T.n.empty()) push(0);
    double iv[3] = {D.x == 0.0 ? INFINITY : 1.0 / D.x, D.y == 0.0 ? INFINITY : 1.0 / D.y, D.z == 0.0 ? INFINITY : 1.0 / D.z};
    while (has()) {
      auto& q = T.n[pop()];
      double tn;
      if (!hitBox(q, O, D, iv, best, tn)) continue;
      if (q.b <= 0) {
        double tl, tr;
        bool hl = hitBox(T.n[q.a], O, D, iv, best, tl);
        bool hr = hitBox(T.n[-q.b], O, D, iv, best, tr);
        if (hl && hr) {
          if (tl < tr) { push(-q.b); push(q.a); }
          else { push(q.a); push(-q.b); }
        } else if (hl) push(q.a);
        else if (hr) push(-q.b);
        continue;
      }
      for (int j = q.a; j < q.a + q.b; j++) {
        int t = T.order[j];
        V3 A = T.p[T.t[t * 3]], e1 = T.p[T.t[t * 3 + 1]] - A, e2 = T.p[T.t[t * 3 + 2]] - A, P = cross(D, e2);
        double det = dot(e1, P); if (fabs(det) < 1e-16) continue;
        V3 s = O - A; double u = dot(s, P) / det; if (u < -1e-9 || u > 1 + 1e-9) continue;
        V3 Q = cross(s, e1); double v = dot(D, Q) / det; if (v < -1e-9 || u + v > 1 + 1e-9) continue;
        double r = dot(e2, Q) / det; if (r > 1e-9 && r < best) { best = r; hit = t; }
      }
    }
    dist[i] = hit < 0 ? INFINITY : best; tri[i] = hit;
  });
}

API void ht_near(void* h, int n, const double* x, double* pt, int* tri) {   // いちばん近い面の点
  auto& T = *(Tree*)h;
  par(n, [=, &T](int i) {
    V3 X{x[i * 3], x[i * 3 + 1], x[i * 3 + 2]}, B{}; double best = 1e30; int hit = -1;
    int st[256], sp = 0; std::vector<int> spill;
    auto push = [&](int idx) { if (sp < 256) st[sp++] = idx; else spill.push_back(idx); };
    auto pop = [&]() { if (!spill.empty()) { int x = spill.back(); spill.pop_back(); return x; } return st[--sp]; };
    auto has = [&]() { return sp > 0 || !spill.empty(); };
    if (!T.n.empty()) push(0);
    auto box = [&](const Node& q) {
      double s = 0;
      for (int k = 0; k < 3; k++) { double v = std::max(std::max(q.lo[k] - (&X.x)[k], (&X.x)[k] - q.hi[k]), 0.); s += v * v; }
      return s;
    };
    while (has()) {
      auto& q = T.n[pop()];
      if (box(q) >= best) continue;
      if (q.b <= 0) {
        double u = box(T.n[q.a]), v = box(T.n[-q.b]);
        if (u < v) { if (v < best) push(-q.b); if (u < best) push(q.a); }
        else { if (u < best) push(q.a); if (v < best) push(-q.b); }
        continue;
      }
      for (int j = q.a; j < q.a + q.b; j++) {
        int t = T.order[j];
        V3 a = T.p[T.t[t * 3]], b = T.p[T.t[t * 3 + 1]], c = T.p[T.t[t * 3 + 2]], ab = b - a, ac = c - a, ap = X - a, r;
        double d1 = dot(ab, ap), d2 = dot(ac, ap); V3 bp = X - b, cp = X - c;
        double d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
        double vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
        if (d1 <= 0 && d2 <= 0) r = a;
        else if (d3 >= 0 && d4 <= d3) r = b;
        else if (vc <= 0 && d1 >= 0 && d3 <= 0) r = a + ab * (d1 / (d1 - d3));
        else if (d6 >= 0 && d5 <= d6) r = c;
        else if (vb <= 0 && d2 >= 0 && d6 <= 0) r = a + ac * (d2 / (d2 - d6));
        else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) r = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        else { double k = 1 / (va + vb + vc); r = a + ab * (vb * k) + ac * (vc * k); }
        V3 e = X - r; double s = dot(e, e); if (s < best) { best = s; B = r; hit = t; }
      }
    }
    pt[i * 3] = B.x; pt[i * 3 + 1] = B.y; pt[i * 3 + 2] = B.z; tri[i] = hit;
  });
}
