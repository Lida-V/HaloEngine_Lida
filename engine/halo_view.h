// Copyright (c) 2026 Lida
// カメラ側から見た遮蔽。三角形の三辺と奥の平面すべてに箱が収まる場合だけ外す。
#pragma once
#include <algorithm>
#include <cmath>
#ifndef HALO_GPU
#include <dxgi1_4.h>
#endif
struct ViewFilter {
  float distance=0, leaf=0;
  float triangles[64][10]{};
  int count=0, valid=0;
  struct Pyramid { float planes[4][4]; } volumes[64];
  uint64_t stats[6]{};

  void project(const float* f) {
    valid=0;
    std::fill_n(stats,6,0);
    for(int j=0;j<count;j++) {
      auto a=triangles[j];
      float clip[3][4]{};
      bool front=true;
      for(int v=0;v<3;v++) {
        for(int k=0;k<4;k++) {
          auto r=f+k*4;
          clip[v][k]=r[0]*a[v*3]+r[1]*a[v*3+1]+r[2]*a[v*3+2]+r[3];
        }
        front &= clip[v][2]>.001f && clip[v][3]>clip[v][2];
      }
      if(!front) continue;
      float v[3][3];
      for(int n=0;n<3;n++) for(int k=0;k<3;k++) v[n][k]=a[n*3+k]-f[64+k];
      auto& p=volumes[valid];
      float det=0;
      for(int n=0;n<3;n++) {
        auto x=v[n],y=v[(n+1)%3];
        for(int k=0;k<3;k++) {
          int b=(k+1)%3,c=(k+2)%3;
          p.planes[n][k]=x[b]*y[c]-x[c]*y[b];
          if(!n) det+=p.planes[0][k]*v[2][k];
        }
      }
      if(std::abs(det)<.001f || (det>0 && !a[9])) continue;
      for(int k=0;k<3;k++) p.planes[3][k]=p.planes[0][k]+p.planes[1][k]+p.planes[2][k];
      for(int n=0;n<4;n++) {
        auto u=p.planes[n];
        u[3]=n==3 ? -det : 0;
        for(int k=0;k<3;k++) u[3]-=u[k]*f[64+k];
        if(det<0) for(int k=0;k<4;k++) u[k]=-u[k];
      }
      ++valid;
    }
  }
  bool visible(Chunk& b, const float* f, int flags, float pad) {
    ++stats[0];
    if(flags&(512|1024)) {
      float d2=0;
      for(int k=0;k<3;k++) {
        float x=f[64+k];
        float gap=std::max({0.f,b.lo[k]-pad-x,x-b.hi[k]-pad});
        d2+=gap*gap;
      }
      // しきい値の前後5%では前回の選択を保つ。
      auto pastLimit=[&](float m,bool prev) {
        float limit=m*(prev?.95f:1.05f);
        return m>0 && d2>limit*limit;
      };
      if(flags&512) {
        b.farAway=pastLimit(distance,b.farAway);
        if(b.farAway) { ++stats[1]; return false; }
        if(flags==512) return true;
      }
      if(flags&1024) {
        b.simple=pastLimit(leaf,b.simple);
        if(b.simple) { ++stats[2]; return false; }
      }
    }
    for(int n=0;n<valid;n++) {
      bool inside=true;
      for(auto& p:volumes[n].planes) {
        float d=p[3];
        for(int k=0;k<3;k++) d+=p[k]*(p[k]>0?b.lo[k]-pad:b.hi[k]+pad);
        if(d<=.001f) { inside=false; break; }
      }
      if(inside) { ++stats[3]; return false; }
    }
    return true;
  }
};

// VX28 影を落とす立体の粒が収まる箱。粒の中心と大きさ（4組の先頭）から、世界の座標で返す
inline float castBox(const float* params, int count, const float* span, float* lo, float* hi) {
  for (int i = 0; i < 3; i++) { lo[i] = 1e30f; hi[i] = -1e30f; }
  for (int k = 0; k < count; k++, span += 16) for (int i = 0; i < 3; i++) {
    float r = 1.6f * span[3];
    lo[i] = std::min(lo[i], span[i] - r); hi[i] = std::max(hi[i], span[i] + r);
  }
  for (int i = 0; i < 3; i++) { lo[i] = params[i] + params[3] * lo[i]; hi[i] = params[i] + params[3] * hi[i]; }
  return params[12];
}
// VX28 立体の粒の影。太陽から見て、粒の集まりがちょうど収まる平行投影。out: 行列16、濃さ・奥行きの幅・1画素の長さ
inline void castView(const float* sun, const float* lo, const float* hi, float strength, int side, float* out) {
  float d[3] = {-sun[0], -sun[1], -sun[2]}, a[3], b[3];
  const float up[3] = {d[2] * d[2] > .9f ? 1.f : 0.f, 0.f, d[2] * d[2] > .9f ? 0.f : 1.f};
  auto cross = [](const float* x, const float* y, float* z) {
    for (int k = 0; k < 3; k++) z[k] = x[(k + 1) % 3] * y[(k + 2) % 3] - x[(k + 2) % 3] * y[(k + 1) % 3];
    float n = std::sqrt(std::max(1e-20f, z[0] * z[0] + z[1] * z[1] + z[2] * z[2]));
    for (int k = 0; k < 3; k++) z[k] /= n;
  };
  cross(d, up, a); cross(a, d, b);
  float mid[3], half[3]; const float* axis[3] = {a, b, d};
  for (int i = 0; i < 3; i++) {
    mid[i] = half[i] = 0;
    for (int k = 0; k < 3; k++) { mid[i] += axis[i][k] * (lo[k] + hi[k]) * .5f; half[i] += std::fabs(axis[i][k]) * (hi[k] - lo[k]) * .5f; }
  }
  const float wide = std::max(half[0], half[1]) * (1 + 32.f / side) + 1e-3f, deep = half[2] + 1e-3f;
  for (int i = 0; i < 16; i++) out[i] = 0;
  for (int k = 0; k < 3; k++) { out[k] = a[k] / wide; out[4 + k] = b[k] / wide; out[8 + k] = d[k] / (2 * deep); }
  out[3] = -mid[0] / wide; out[7] = -mid[1] / wide; out[11] = .5f - mid[2] / (2 * deep); out[15] = 1;
  out[16] = strength; out[17] = 2 * deep; out[18] = 2 * wide / side; out[19] = 0;
}
