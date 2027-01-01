// 表情・補正の形と法線。動く点のまわりだけを計算し直す。準備は halo/core/render.py の pose() が行う。
// Copyright (c) 2026 Lida
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <atomic>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <vector>
#include "halo_api.h"

namespace {
struct Vtx { float p[3], n[3], sn[3], uv[2], c[4], ink, w[4]; uint8_t j[4]; };   // halo_core.cpp と同じ並び
struct V { double x = 0, y = 0, z = 0; };
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V unit(V a) { return a * (1 / std::max(std::sqrt(dot(a, a)), 1e-12)); }
inline void put(float* o, V a) { o[0] = (float)a.x; o[1] = (float)a.y; o[2] = (float)a.z; }

struct Key { std::vector<int> i; std::vector<V> d; };
// 同じビットを共有するキーは両方とも再計算する。64個を越えても除外漏れはない。
using Mask = uint64_t;
inline Mask bit(int id) { return Mask(1) << (id & 63); }
struct Region {
  std::vector<int> full, selected;
  std::vector<Mask> masks;
  Mask possible = 0, last = 0;
  void clear() {
    full.clear(); masks.clear(); selected.clear(); possible = last = 0;
  }
  void add(int i, Mask mask) {
    if (!mask) return;
    full.push_back(i); masks.push_back(mask); possible |= mask;
  }
  const std::vector<int>& active(Mask mask) {
    mask &= possible;
    if (mask == possible) return full;
    if (mask != last) {
      last = mask;
      selected.clear();
      for (size_t i = 0; i < full.size(); ++i)
        if (masks[i] & mask) selected.push_back(full[i]);
    }
    return selected;
  }
};
// Gameplay uses the same geometric solver. Mark uploads after both passes,
// including rows that only a shading key changed. Keep at most six runs.
struct Dirty {
  struct Span { int lo, hi; };
  std::vector<Span> blocks;
  void reset(int size) { blocks.assign((size+255)/256, Span{size,0}); }
  void add(int i) {
    Span& b = blocks[i/256];
    b.lo = std::min(b.lo,i);
    b.hi = std::max(b.hi,i+1);
  }
  int ranges(int* out) const {
    int n=0;
    for (auto b: blocks) {
      if (!b.hi) continue;
      if (!n || b.lo-out[2*n-1]>512) {
        if (n==6) {
          // Preserve the largest gaps. Join the closest runs first.
          int gap=b.lo-out[11], at=6;
          for (int i=1; i<6; i++) {
            int d=out[2*i]-out[2*i-1];
            if (d<gap) { at=i; gap=d; }
          }
          if (at==6) { out[11]=b.hi; continue; }
          for (int i=2*at-1; i<10; i++) out[i]=out[i+2];
          --n;
        }
        out[2*n++]=b.lo;
      }
      out[2*n-1]=b.hi;
    }
    return n;
  }
};
struct Normals {
  std::vector<Key> deltas;
  std::vector<uint8_t> active;
  std::vector<int> rows;
  std::vector<V> n,sn;
  static V read(const float* p) { return {p[0],p[1],p[2]}; }
  static void write(float* p,V a) {
    // Same division as Shape.turn (not multiplication by the reciprocal).
    double length=std::max(std::sqrt(dot(a,a)),1e-12);
    put(p,{a.x/length,a.y/length,a.z/length});
  }
  void apply(Vtx* a, int size, int base, int count, const int* ids,
             const double* weights, bool both, Dirty& dirty) {
    if (!base) return;
    if (active.empty()) { active.resize(size); n.resize(size); }
    if (both && sn.empty()) sn.resize(size);
    rows.clear();
    for (int j=0;j<count;j++) {
      const Key& k=deltas[ids[j]];
      for (size_t r=0;r<k.i.size();++r) {
        int i=k.i[r];
        if (!active[i]) {
          if (j>=base) continue;  // Pair keys operate on the base union only.
          rows.push_back(i);
          active[i]=1;
          n[i]=read(a[i].n);
          if (both) sn[i]=read(a[i].sn);
        }
        V d=k.d[r]*weights[j];
        n[i]=n[i]+d;
        if (both) sn[i]=sn[i]+d;
      }
    }
    for (int i: rows) {
      write(a[i].n,n[i]);
      if (both) write(a[i].sn,sn[i]);
      dirty.add(i);
      active[i]=0;
    }
  }
};
struct Shape {
  Dirty changed;
  Normals normals;
  std::vector<V> rest, own, n0, now, face, sum; std::vector<double> keep; std::vector<int> t, g, off, corner;   // off・corner：同じ点とみなす組 → 集まる面
  std::vector<Key> key;
  Region moved, tris, groups, verts;
  Mask previous = 0;
  Vtx* output = nullptr;
  bool dirty = true;
  void faces(const std::vector<V>& p, int k) { const int* q = &t[(size_t)k * 3]; face[k] = cross(p[q[1]] - p[q[0]], p[q[2]] - p[q[0]]); }
  void gather(int k) { V s; for (int a = off[k]; a < off[k + 1]; a++) s = s + face[corner[a]]; sum[k] = unit(s); }
  void plan() {   // 動く点 → 触れる面 → その面の角の組 → その組に集まる面
    int nv = (int)rest.size(), nt = (int)t.size() / 3, ng = (int)off.size() - 1;
    std::vector<Mask> v(nv), q(ng);
    for (int j = 0; j < (int)key.size(); ++j)
      for (int i : key[j].i) v[i] |= bit(j);
    moved.clear(); tris.clear(); groups.clear(); verts.clear();
    for (int i = 0; i < nv; i++) moved.add(i,v[i]);
    // 動かない隣接面の法線は登録時のまま。集計順は維持する。
    for (int k = 0; k < nt; k++) {
      Mask mask = v[t[k * 3]] | v[t[k * 3 + 1]] | v[t[k * 3 + 2]];
      if (!mask) continue;
      tris.add(k,mask);
      for (int a = 0; a < 3; a++) q[g[t[k * 3 + a]]] |= mask;
    }
    for (int k = 0; k < ng; k++) groups.add(k,q[k]);
    for (int i = 0; i < nv; i++) verts.add(i,v[i] | q[g[i]]);
    dirty = false;
  }
};
}

// own：陰影用に指定した法線（無ければ null）、keep：その法線をどれだけ形の変化に従わせるか（無ければ null）
API void* hp_new(int nv, const double* p, int nt, const int* t, const int* g, const double* own, const double* keep) {
  auto s = new Shape; auto v = (const V*)p; s->rest.assign(v, v + nv); s->now = s->rest; s->t.assign(t, t + (size_t)nt * 3);
  int ng = 0; s->g.resize(nv); for (int i = 0; i < nv; i++) { s->g[i] = g ? g[i] : i; ng = std::max(ng, s->g[i] + 1); }
  s->off.assign(ng + 1, 0); for (int k = 0; k < nt * 3; k++) s->off[s->g[t[k]] + 1]++; for (int k = 0; k < ng; k++) s->off[k + 1] += s->off[k];
  s->corner.resize((size_t)nt * 3); auto at = s->off; for (int a = 0; a < 3; a++) for (int k = 0; k < nt; k++) s->corner[at[s->g[t[k * 3 + a]]]++] = k;
  s->face.resize(nt); s->sum.resize(ng); for (int k = 0; k < nt; k++) s->faces(s->rest, k); for (int k = 0; k < ng; k++) s->gather(k);
  s->n0.resize(nv); for (int i = 0; i < nv; i++) s->n0[i] = s->sum[s->g[i]];
  if (own) { auto o = (const V*)own; s->own.resize(nv); for (int i = 0; i < nv; i++) s->own[i] = unit(o[i]); }
  if (keep) s->keep.assign(keep, keep + nv);
  return s;
}
API void hp_free(void* h) { delete (Shape*)h; }

// VS11. Transform the subset outside the shared GPU palette in place.
// Passing no matrices restores the input for the next partial morph update.
API int hp_peer_skin(int count, int size, int bones, const int* rows, const int* joints,
                     const double* weights, const float* matrices, Vtx* vertices, Vtx* local) {
  if (count < 0 || count > size || !rows || !vertices || !local) return 0;
  if (matrices && (!joints || !weights || bones < 1)) return 0;
  for (int i=0; i<count; ++i) {
    int row=rows[i];
    if (row<0 || row>=size) return 0;
    Vtx& v=vertices[row];
    if (!matrices) { v=local[i]; continue; }
    local[i]=v;
    double m[12]={};
    for (int k=0; k<4; ++k) {
      double w=weights[i*4+k];
      if (w==0) continue;
      int j=joints[i*4+k];
      if (j<0 || j>=bones) return 0;
      for (int h=0; h<12; ++h) m[h]+=w*matrices[j*12+h];
    }
    auto apply=[&](const float* a) {
      return V{m[0]*a[0]+m[1]*a[1]+m[2]*a[2],
               m[4]*a[0]+m[5]*a[1]+m[6]*a[2],
               m[8]*a[0]+m[9]*a[1]+m[10]*a[2]};
    };
    put(v.p, apply(v.p)+V{m[3],m[7],m[11]});
    put(v.n, unit(apply(v.n)));
    put(v.sn, unit(apply(v.sn)));
  }
  return 1;
}
API int hp_key(void* h, int n, const int* i, const double* d) { auto s = (Shape*)h; Key k; k.i.assign(i, i + n); auto v = (const V*)d; k.d.assign(v, v + n); s->key.push_back(k); s->dirty = true; return (int)s->key.size() - 1; }

// a：GPUへ送る点の並び。動く点とまわりだけを書き換え（all なら全部）、書いた範囲 [lo,hi) を返す
static void applyShape(void* h, int n, const int* id, const double* w, Vtx* a, int all, int* range, bool trim, int* gap=nullptr, Dirty* changed=nullptr) {
  auto& s = *(Shape*)h; if (s.dirty) s.plan();
  Mask current = 0;
  for (int k = 0; k < n; ++k) current |= bit(id[k]);
  // 消えた補正も一度戻す。Python側で後から足す法線補正も毎回、元の向きから。
  Mask update = current | s.previous;
  if (s.output != a || all) update = ~Mask(0);
  s.output = a;
  s.previous = current;
  for (int i : s.moved.active(update)) s.now[i] = s.rest[i];
  for (int k = 0; k < n; k++) { auto& q = s.key[id[k]]; for (size_t i = 0; i < q.i.size(); i++) s.now[q.i[i]] = s.now[q.i[i]] + q.d[i] * w[k]; }
  for (int k : s.tris.active(update)) s.faces(s.now, k);
  for (int k : s.groups.active(update)) s.gather(k);
  const auto& verts = s.verts.active(update);
  int nv = (int)s.rest.size(), m1 = all ? nv : (int)verts.size();
  int lo=nv,hi=0,skip=384;
  if(gap) gap[0]=gap[1]=0;
  for (int e = 0; e < m1; e++) {
    int i = all ? e : verts[e];
    V m = s.sum[s.g[i]], r = m;
    if (!s.own.empty()) {   // 指定した法線を、面の向きの変化と同じ最小の回転で動かす
      V o = s.own[i], b = s.n0[i], v = cross(b, m), u = cross(v, o); double c = dot(b, m);
      r = c < -.999 ? o * -1 : unit(o + u + cross(v, u) * (1 / std::max(1 + c, 1e-6)));
      if (!s.keep.empty()) r = unit(o + (r - o) * s.keep[i]);
    }
    if(trim && !all){
      // 動き得る範囲は使ったキーの和。今回変わった位置と法線だけで両端を絞る。
      float values[9];
      put(values,s.now[i]);put(values+3,r);put(values+6,m);
      static_assert(offsetof(Vtx,uv)==sizeof(values));
      if(!memcmp(&a[i],values,sizeof(values)))continue;
      memcpy(&a[i],values,sizeof(values));
      if (changed) changed->add(i);
      // 最大の空白だけを転送から除外し、呼び出し回数は最大2回に抑える。
      if(gap && hi && i-hi>skip){ skip=i-hi; gap[0]=hi; gap[1]=i; }
      lo=std::min(lo,i);hi=i+1;
    }else{
      put(a[i].p, s.now[i]); put(a[i].sn, m); put(a[i].n, r);
    }
  }
  range[0]=all?0:(trim?(hi?lo:0):(verts.empty()?0:verts.front()));
  range[1]=all?nv:(trim?hi:(verts.empty()?0:verts.back()+1));
}

// Sorted, unique rows, checked once when the normal key is registered.
API int hp_normal_key(void* h,int count,const int* rows,const double* deltas) {
  if (!h || count<1 || !rows || !deltas) return -1;
  auto& s=*(Shape*)h;
  for (int i=0;i<count;++i)
    if (rows[i]<0 || rows[i]>=(int)s.rest.size() || (i && rows[i]<=rows[i-1])) return -1;
  const V* d=(const V*)deltas;
  s.normals.deltas.push_back({{rows,rows+count},{d,d+count}});
  return (int)s.normals.deltas.size()-1;
}

struct LiveJob {
  Shape* shape; Vtx* vertices;
  int first,count,all,base,turns,both,runs,ranges[12];
};

API void hp_live_shapes(int count, LiveJob* jobs, const int* ids,const double* w) {
  auto one=[&](int i) {
    auto& j=jobs[i];
    auto& s=*j.shape;
    int size=(int)s.rest.size(), range[2];
    s.changed.reset(size);
    applyShape(&s,j.count,ids+j.first,w+j.first,j.vertices,j.all,range,true,nullptr,&s.changed);
    int begin=j.first+j.count;
    s.normals.apply(j.vertices,size,j.base,j.turns,ids+begin,w+begin,j.both!=0,s.changed);
    if (j.all) { j.runs=1; j.ranges[0]=0; j.ranges[1]=size; }
    else j.runs=s.changed.ranges(j.ranges);
  };
#ifdef _WIN32
  // The caller handles the first (usually largest) mesh. Let pool workers
  // help with other meshes, cancelling work not started by the time we finish.
  if (count>=4 && count<=64 && GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)>=6) {
    size_t other=0;
    // Repeated submissions to one mesh must retain their serial order.
    for(int i=1;i<count;++i) {
      for(int k=0;k<i;++k) {
        if(jobs[i].shape==jobs[k].shape || jobs[i].vertices==jobs[k].vertices) {
          for(int j=0;j<count;++j) one(j);
          return;
        }
      }
      other+=jobs[i].shape->rest.size();
    }
    if(other>=22000) {
      struct Queue { decltype(one)* run; int end; std::atomic<int> next{1};
        void take() {
          for (;;) {
            int i=next.fetch_add(1,std::memory_order_relaxed);
            if (i>=end) break;
            (*run)(i);
          }
        }
      } q{&one,count};
      auto cb=[](PTP_CALLBACK_INSTANCE,PVOID ctx,PTP_WORK) { ((Queue*)ctx)->take(); };
      PTP_WORK work=CreateThreadpoolWork(cb,&q,nullptr);
      if(work) {
        SubmitThreadpoolWork(work);
        if(other>=70000) SubmitThreadpoolWork(work);
        one(0);
        q.take();
        WaitForThreadpoolWorkCallbacks(work,TRUE);
        CloseThreadpoolWork(work);
        return;
      }
    }
  }
#endif
  for(int i=0;i<count;++i) one(i);
}

API void hp_apply(void* h, int n, const int* id, const double* w, Vtx* a, int all, int* range) {
  applyShape(h,n,id,w,a,all,range,false);
}

// One dispatch for a whole actor. Ranges are returned in submission order.
// The caller retains the Shape and vertex storage for the duration of this call.
struct ShapeJob {Shape* shape; Vtx* vertices; int first,count,all,lo,hi,pad;};
API void hp_ranges(int n, ShapeJob* jobs, const int* keys, const double* weights, int* gaps) {
  for(int i=0;i<n;i++){
    auto& j=jobs[i];
    int range[2];
    applyShape(j.shape,j.count,keys+j.first,weights+j.first,j.vertices,j.all,range,true,gaps+2*i);
    j.lo=range[0];j.hi=range[1];
  }
}
API void hp_batch(int n, ShapeJob* jobs, const int* keys, const double* weights) {
  for(int i=0;i<n;i++){
    auto& j=jobs[i];
    int range[2];
    applyShape(j.shape,j.count,keys+j.first,weights+j.first,j.vertices,j.all,range,true);
    j.lo=range[0];j.hi=range[1];
  }
}

// 裾の三角形の向きを面の順に検査する。全頂点への回転行列の展開は不要。
// 境界に近い面があるときは呼び出し側で元の演算順を用いる。
API int hp_folded(int nv, const double* vertices, int nf, const int64_t* faces,
                  const double* normals, const double* area, int ng, const int64_t* group,
                  const double* rotations, double limit, int64_t* output) {
  auto at = [](const double* p) -> V { return {p[0],p[1],p[2]}; };
  auto length1 = [](V a) { return std::abs(a.x)+std::abs(a.y)+std::abs(a.z); };
  int count=0;
  for (int i=0;i<nf;i++) {
    const auto* f=faces+3LL*i;
    if (f[0]<0 || f[0]>=nv || f[1]<0 || f[1]>=nv || f[2]<0 || f[2]>=nv ||
        group[i]<0 || group[i]>=ng) return -1;
    V a=at(vertices+3*f[0]), b=at(vertices+3*f[1])-a, c=at(vertices+3*f[2])-a;
    V face=cross(b,c), n=at(normals+3LL*i);
    const auto* r=rotations+9*group[i];
    V turned={dot(at(r),n),dot(at(r+3),n),dot(at(r+6),n)};
    double delta=dot(face,turned)-limit*area[i];
    // 外積で桁落ちする細長い面にも余裕を持たせる。
    double margin=2e-12*(area[i]+length1(b)*length1(c));
    if (!(std::abs(delta)>margin)) return -2;
    if (delta<0) output[count++]=i;
  }
  return count;
}
