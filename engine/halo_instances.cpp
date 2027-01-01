// Copyright (c) 2026 Lida
// GPU用の配置表をCPUで作る。D3Dの初期化前にも実行可能。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif
#include <vector>
#include "halo_api.h"

// 0.5 を偶数へ丸める。x64 は従来の命令、arm64 は同じ丸めの標準関数。
#if defined(_M_X64) || defined(__x86_64__)
static inline int even(double x) { return _mm_cvtsd_si32(_mm_set_sd(x)); }
static inline int even(float x) { return _mm_cvtss_si32(_mm_set_ss(x)); }
#else
static inline int even(double x) { return (int)std::lrint(x); }
static inline int even(float x) { return (int)std::lrint(x); }
#endif

namespace {
struct Key { uint32_t code, face; };
struct Point { float v[3]; };

uint32_t spread(uint32_t x) {
    x = (x | (x << 16)) & 0x30000ff;
    x = (x | (x << 8)) & 0x300f00f;
    x = (x | (x << 4)) & 0x30c30c3;
    return (x | (x << 2)) & 0x9249249;
}

uint32_t bits(float x) {
    uint32_t r;
    std::memcpy(&r, &x, sizeof(r));
    return r;
}

// 差は符号付きNビット。引き算自体は符号なしの折り返しで行う。
template<int N>
uint32_t pack(float target, float predicted, uint32_t& overflow) {
    uint32_t d = bits(target) - bits(predicted);
    overflow |= (d + (1u << (N-1))) >> N;
    return d & ((1u << N) - 1);
}

// halo/core/render.py の VTX。骨番号の欄には草木の風の情報が入る。
struct Vertex {
    float p[3], n[3], sn[3], uv[2], color[4], ink, w[4];
    uint32_t wind;
};
static_assert(sizeof(Vertex) == 84);
}

// hr_item と同じ面の重心、量子化、同値の順序。10bitずつ安定な基数ソートを3回。
API int hi_face_order(int nv, const Point* p, int nt, const int64_t* triangles,
                      int chunk, int64_t* order, float* bounds) try {
    if (nv <= 0 || nt <= 0 || chunk <= 0 || !p || !triangles || !order || !bounds) return 0;
    std::vector<Point> centers(nt);
    Point lo{}, hi{};
    for (int i=0; i<nt; ++i) {
        const int64_t* tri = triangles + size_t(i)*3;
        for (int a=0; a<3; ++a) if (tri[a]<0 || tri[a]>=nv) return 0;
        for (int a=0; a<3; ++a) {
            float x = (p[tri[0]].v[a] + p[tri[1]].v[a] + p[tri[2]].v[a]) / 3.f;
            if (!std::isfinite(x)) return 0;
            centers[i].v[a] = x;
            if (i==0 || x<lo.v[a]) lo.v[a]=x;
            if (i==0 || x>hi.v[a]) hi.v[a]=x;
        }
    }
    float width = 1.e-6f;
    for (int a=0; a<3; ++a) width=std::max(width,hi.v[a]-lo.v[a]);
    if (!std::isfinite(width)) return 0;
    std::vector<Key> keys(nt), scratch(nt);
    uint32_t hist[3][1024]{};
    for (int i=0; i<nt; ++i) {
        uint32_t code=0;
        for (int a=0; a<3; ++a)
            code |= spread(uint32_t((centers[i].v[a]-lo.v[a])/width*1023.f)) << a;
        keys[i]={code,uint32_t(i)};
        for (int b=0; b<3; ++b) ++hist[b][(code>>(10*b)) & 1023];
    }
    for (int b=0; b<3; ++b) {
        uint32_t sum=0;
        for (auto& v:hist[b]) { uint32_t n=v; v=sum; sum+=n; }
        for (auto k:keys) scratch[hist[b][(k.code>>(10*b)) & 1023]++]=k;
        keys.swap(scratch);
    }
    for (int i=0; i<nt; ++i) {
        int64_t face = order[i] = keys[i].face;
        if (i && i%chunk==0) bounds+=6;
        for (int j=0; j<3; ++j) {
            const auto& x=p[triangles[face*3+j]];
            for (int a=0; a<3; ++a) {
                if (j==0 && i%chunk==0) bounds[a]=bounds[a+3]=x.v[a];
                else {
                    bounds[a]=std::min(bounds[a],x.v[a]);
                    bounds[a+3]=std::max(bounds[a+3],x.v[a]);
                }
            }
        }
    }
    return 1;
} catch (...) { return 0; } // メモリ不足などはNumPy経路で処理

// VSTuft の float32 の演算順。桁落ちした点は呼び出し側で例外表へ。
API int hi_tuft_fix(int n, int count, const float* shape, const float* places,
                    const double* pos, const double* color, const double* wind, uint32_t* out) {
    if (!shape || !places || !pos || !color || !wind || !out) return 0;
    for (int k=0; k<count; ++k,places+=13) {
        float c=places[4], s=places[5];
        for (int i=0; i<n; ++i,pos+=3,color+=3,wind+=4) {
            const float* v=shape+5*i;
            uint32_t overflow=0;
            uint32_t code=pack<7>(float(pos[0]),v[0]*c-v[1]*s+places[0],overflow);
            code |= pack<7>(float(pos[1]),v[1]*c+v[0]*s+places[1],overflow)<<7;
            code |= pack<7>(float(pos[2]),v[2]*places[3]+places[2],overflow)<<14;
            for (int a=0; a<3; ++a)
                code |= pack<2>(float(color[a]),std::min(6.f,places[8+a]*v[4]),overflow)<<(21+2*a);
            // NumPy.rint と同じ偶数丸め。C++ の round は 0.5 を常に切り上げる。
            int bend=even(std::clamp(wind[0],0.,1.)*255.);
            int delta=bend-even(v[3]*places[6]);
            overflow |= (uint32_t(delta)+2u) >> 2;
            code |= (uint32_t(delta)&3)<<27;
            *out++ = overflow ? 0xffffffffu : code;
        }
    }
    return 1;
}

API int hi_grove_fix(int n, int count, const Point* local, const float* places,
                     const Vertex* actual, const uint8_t* surface, int worldUV, uint32_t* out) {
    if (!local || !places || !actual || !surface || !out) return 0;
    const Vertex* ref=actual;
    for (int k=0; k<count; ++k,places+=16) {
        for (int i=0; i<n; ++i,++actual,out+=4) {
            uint32_t overflow=0;
            for (int j=0; j<3; ++j) {
                float p, normal;
                if (j<2) {
                    float sign=j==0 ? -1.f : 1.f;
                    p=local[i].v[j]*places[4]+sign*local[i].v[1-j]*places[5];
                    normal=ref[i].n[j]*places[6]+sign*ref[i].n[1-j]*places[7];
                } else {
                    p=local[i].v[j]*places[3];
                    normal=ref[i].n[j];
                }
                p+=places[j];
                uint32_t word=pack<8>(actual->p[j],p,overflow);
                word |= pack<8>(actual->n[j],normal,overflow)<<8;
                word |= pack<8>(actual->color[j],ref[i].color[j]*places[8+j],overflow)<<16;
                if (surface[i]) {
                    float uv=j<2 ? actual->uv[j] : actual->color[3];
                    float predicted=worldUV ? p : local[i].v[j]+places[12+j];
                    word |= pack<8>(uv,predicted,overflow)<<24;
                }
                out[j]=word;
            }
            out[3]=overflow ? 0xffffffffu : actual->wind;
        }
    }
    return 1;
}
