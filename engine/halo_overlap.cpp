// Copyright (c) 2026 Lida
// 布の重なりを解く計算（engine/overlap.hlsl）を Direct3D 11 の計算シェーダーで回す。halo/overlap/solver.py が ctypes で呼ぶ。
// 作り直し：engine\build_overlap.cmd
#include <d3d11.h>
#include <d3dcompiler.h>
#include <windows.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#pragma comment(lib, "d3d11")
#pragma comment(lib, "d3dcompiler")
using Microsoft::WRL::ComPtr;
typedef unsigned U;

// 並びは solver.py の Setup と同じ
struct Setup {
    U n, edges, colors, tris, triEdges, bodyPoints, bodyTris, bodyFrames, grabs, grabFrames, steps, sub, maxPair, iters, every, slides, carry, keep;
    float fps, mu, muBody, floor, thick, range, offBody, rangeBody, cellT, cellE, cellB, gamma, damp, grab, low, halfE, halfB, grabMax, gravity, snap, give;
};
// 並びは solver.py の Arrays と同じ
struct Arrays {
    const U *colorStart; const float *points; const void *edge; const U *tri, *triEdge; const float *bodyX; const U *bodyT; const float *rest; const U *grabI; const float *grabX, *grabR; const U *bodyNear; const float *bodyN, *off, *carryX;
};
struct Stats { double gpuMs, gpu95, cpuMs, pairsMost, pairsFirst; };

struct CA { U n, first, count, nT, nE, nB, nG, maxPair; float h, mu, muB, fl, thick, range, off, rangeB, cT, cE, cB, gam, damp, grab, low, hE, hB, grabMax, gravity, give; };
struct CB { U f0, f1, g0, g1; float a0, a1, ga, time; U seek, nbv; float carry, snap; };

enum { Predict, Clear, PutT, CountE, ScanA, ScanB, SortE, PutB, NearT, NearE, Args, Grab, Stretch, Push, Body, Cut, Finish, Slide, Move, Carry, Mend, Commit, KN };
static const char *NAME[KN] = {"Predict", "Clear", "PutT", "CountE", "ScanA", "ScanB", "SortE", "PutB", "NearT", "NearE", "Args", "Grab", "Stretch", "Push", "Body", "Cut", "Finish", "Slide", "Move", "Carry", "Mend", "Commit"};
static const U H = 32768;      // 升目の数。overlap.hlsl の H と同じ

static double pct(std::vector<double> v, double p) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[(std::min)(v.size() - 1, (size_t)(p * v.size()))]; }

struct Fail { std::string why; };
static void ck(HRESULT r, const char *at) { if (FAILED(r)) { char b[160]; sprintf_s(b, "%s（%08x）", at, (U)r); throw Fail{b}; } }

struct Buf { ComPtr<ID3D11Buffer> b; ComPtr<ID3D11ShaderResourceView> r; ComPtr<ID3D11UnorderedAccessView> u; };

static void run(const char *code, size_t codeLen, const Setup &S, const Arrays &A, float *out, int (*tick)(U), Stats *stats) {
    ComPtr<ID3D11Device> d; ComPtr<ID3D11DeviceContext> q; D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
    ck(D3D11CreateDevice(0, D3D_DRIVER_TYPE_HARDWARE, 0, 0, &fl, 1, D3D11_SDK_VERSION, &d, 0, &q), "Direct3D 11 の GPU を開けません");
    ComPtr<ID3D11ComputeShader> cs[KN];
    for (int i = 0; i < KN; i++) {
        ComPtr<ID3DBlob> b, z; HRESULT r = D3DCompile(code, codeLen, "overlap.hlsl", 0, 0, NAME[i], "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &b, &z);
        if (FAILED(r)) throw Fail{std::string("overlap.hlsl の ") + NAME[i] + "：" + (z ? (const char *)z->GetBufferPointer() : "?")};
        ck(d->CreateComputeShader(b->GetBufferPointer(), b->GetBufferSize(), 0, &cs[i]), NAME[i]);
    }
    auto make = [&](const void *p, U stride, size_t count, bool rw) {
        Buf o; size_t bytes = (size_t)stride * (std::max)(count, (size_t)1); if (bytes > 0xffffffffu) throw Fail{"動きが長すぎて GPU の表に入りません。秒数を短くしてください"};
        D3D11_BUFFER_DESC D = {(U)bytes, D3D11_USAGE_DEFAULT, (U)(rw ? D3D11_BIND_UNORDERED_ACCESS : D3D11_BIND_SHADER_RESOURCE), 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, stride}; D3D11_SUBRESOURCE_DATA I = {p};
        ck(d->CreateBuffer(&D, p && count ? &I : 0, &o.b), "GPU のメモリを確保できません");
        if (rw) ck(d->CreateUnorderedAccessView(o.b.Get(), 0, &o.u), "UAV"); else ck(d->CreateShaderResourceView(o.b.Get(), 0, &o.r), "SRV");
        return o;
    };
    const U n = S.n, nBV = S.bodyPoints, nn = n + nBV + S.bodyTris; const size_t bodyAll = (size_t)nBV * S.bodyFrames, grabAll = (size_t)S.grabs * S.grabFrames;
    std::vector<U> zero((std::max)((size_t)n * 4, (size_t)H + 256), 0);
    Buf in[12] = {make(A.edge, 16, S.edges, 0), make(A.tri, 12, S.tris, 0), make(A.triEdge, 8, S.triEdges, 0), make(A.bodyX, 12, bodyAll, 0), make(A.bodyT, 12, S.bodyTris, 0), make(A.rest, 16, n, 0), make(A.grabI, 4, S.grabs, 0), make(A.grabX, 12, grabAll, 0), make(A.grabR, 8, S.grabs, 0),
                  make(A.bodyNear, 4, (size_t)S.bodyTris * 16, 0), make(A.bodyN, 12, bodyAll, 0), make(A.carryX, 12, grabAll, 0)};
    enum { X, P, V, Head, Next, Pairs, Acc, Cuts, Num, Beg, Sorted };
    Buf rw[11] = {make(A.points, 16, n, 1), make(A.points, 16, n, 1), make(A.off, 16, n, 1), make(0, 4, 3 * H, 1), make(0, 4, nn + 4, 1), make(0, 48, S.maxPair, 1), make(zero.data(), 4, (size_t)n * 4, 1), make(zero.data(), 4, (size_t)n * 2, 1), make(zero.data(), 4, H, 1), make(zero.data(), 4, H + 256, 1), make(0, 40, S.triEdges, 1)};
    ID3D11ShaderResourceView *r[12]; ID3D11UnorderedAccessView *u[11]; for (int i = 0; i < 12; i++) r[i] = in[i].r.Get(); for (int i = 0; i < 11; i++) u[i] = rw[i].u.Get();
    const U col = S.colors; const float h = 1.f / 60 / S.sub;
    std::vector<ComPtr<ID3D11Buffer>> cb(col + 1), sb(S.sub);
    for (U i = 0; i <= col; i++) {
        CA c = {n, i < col ? A.colorStart[i] : 0, i < col ? A.colorStart[i + 1] - A.colorStart[i] : 0, S.tris, S.triEdges, S.bodyTris, S.grabs, S.maxPair, h, S.mu, S.muBody, S.floor, S.thick, S.range, S.offBody, S.rangeBody, S.cellT, S.cellE, S.cellB, S.gamma, powf(S.damp, h), S.grab, S.low, S.halfE, S.halfB, S.grabMax, S.gravity, S.give};
        D3D11_BUFFER_DESC D = {sizeof c, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER}; D3D11_SUBRESOURCE_DATA I = {&c}; ck(d->CreateBuffer(&D, &I, &cb[i]), "定数");
    }
    for (auto &b : sb) { D3D11_BUFFER_DESC D = {sizeof(CB), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE}; ck(d->CreateBuffer(&D, 0, &b), "定数"); }
    ComPtr<ID3D11Buffer> arg, shot, count; D3D11_BUFFER_DESC D = {12, D3D11_USAGE_DEFAULT, 0, 0, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS}; ck(d->CreateBuffer(&D, 0, &arg), "間接"); D = {16 * n, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ}; ck(d->CreateBuffer(&D, 0, &shot), "読み戻し"); D = {4 * S.sub, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ}; ck(d->CreateBuffer(&D, 0, &count), "読み戻し");
    ComPtr<ID3D11Query> watch, t0q, t1q; D3D11_QUERY_DESC Q = {D3D11_QUERY_TIMESTAMP_DISJOINT}; d->CreateQuery(&Q, &watch); Q.Query = D3D11_QUERY_TIMESTAMP; d->CreateQuery(&Q, &t0q); d->CreateQuery(&Q, &t1q);
    q->CSSetShaderResources(0, 12, r); q->CSSetUnorderedAccessViews(0, 11, u, 0);
    auto go = [&](int k, U c, U per = 64) { if (!c) return; q->CSSetShader(cs[k].Get(), 0, 0); q->Dispatch((c + per - 1) / per, 1, 1); };
    auto each = [&](int k) { q->CSSetShader(cs[k].Get(), 0, 0); q->DispatchIndirect(arg.Get(), 0); };      // 近い組の数だけ
    const D3D11_BOX box = {(nn + 1) * 4, 0, 0, (nn + 4) * 4, 1, 1}, one = {nn * 4, 0, 0, (nn + 1) * 4, 1, 1};
    std::vector<double> gpu, cpu; LARGE_INTEGER F, a, b; QueryPerformanceFrequency(&F); U most = 0, first = 0; size_t shots = 0;
    for (U i = 0; i < S.steps; i++) {
        QueryPerformanceCounter(&a); q->Begin(watch.Get()); q->End(t0q.Get());
        for (U s = 0; s < S.sub; s++) {
            double t0 = (i + (double)s / S.sub) / 60, t1 = (i + (double)(s + 1) / S.sub) / 60; U k = (std::min)((U)(t0 * S.fps + 1e-9), S.bodyFrames - 2), g = (std::min)((U)(t1 * S.fps + 1e-9), S.grabFrames > 1 ? S.grabFrames - 2 : 0);
            CB c = {k * nBV, (k + 1) * nBV, g * S.grabs, (S.grabFrames > 1 ? g + 1 : g) * S.grabs, (float)(std::min)(t0 * S.fps - k, 1.), (float)(std::min)(t1 * S.fps - k, 1.), (float)(std::min)((std::max)(t1 * S.fps - g, 0.), 1.), (float)t0, s % S.every == 0, nBV, S.carry ? S.fps / 60 / S.sub : 0, S.snap};
            D3D11_MAPPED_SUBRESOURCE M; ck(q->Map(sb[s].Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &M), "定数"); memcpy(M.pData, &c, sizeof c); q->Unmap(sb[s].Get(), 0); ID3D11Buffer *two[2] = {cb[col].Get(), sb[s].Get()}; q->CSSetConstantBuffers(0, 2, two);
            go(Predict, n); go(Clear, 3 * H, 256); go(PutT, n); go(CountE, S.triEdges); go(ScanA, H, 256); go(ScanB, 1); go(SortE, S.triEdges); if (s % S.every == 0) go(PutB, S.bodyTris);
            go(NearT, S.tris); go(NearE, S.triEdges); go(Args, 1, 1); q->CopySubresourceRegion(arg.Get(), 0, 0, 0, 0, rw[Next].b.Get(), 0, &box);
            if (S.carry) { go(Carry, S.grabs); for (int w = 0; w < 6; w++) { each(Mend); go(Move, n); } go(Commit, n); }
            for (U w = 0; w < S.iters; w++) {
                go(Grab, S.grabs); q->CSSetShader(cs[Stretch].Get(), 0, 0);
                for (U j = 0; j < col; j++) { ID3D11Buffer *z = cb[j].Get(); q->CSSetConstantBuffers(0, 1, &z); q->Dispatch((A.colorStart[j + 1] - A.colorStart[j] + 63) / 64, 1, 1); }
                q->CSSetConstantBuffers(0, 1, two); each(Push); go(Body, n);
            }
            for (U w = 0; w < S.slides; w++) { each(Slide); go(Move, n); }
            each(Cut); go(Finish, n); q->CopySubresourceRegion(count.Get(), 0, s * 4, 0, 0, rw[Next].b.Get(), 0, &one);
        }
        q->End(t1q.Get()); q->End(watch.Get()); QueryPerformanceCounter(&b); q->CopyResource(shot.Get(), rw[X].b.Get()); q->Flush();
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {}; UINT64 x = 0, y = 0; HRESULT hr;
        while ((hr = q->GetData(watch.Get(), &dj, sizeof dj, 0)) == S_FALSE) Sleep(0);      // 終わるまで待つ
        if (SUCCEEDED(hr)) { while (q->GetData(t0q.Get(), &x, 8, 0) == S_FALSE); while (q->GetData(t1q.Get(), &y, 8, 0) == S_FALSE); if (i > 5 && !dj.Disjoint) { gpu.push_back((y - x) * 1e3 / dj.Frequency); cpu.push_back((b.QuadPart - a.QuadPart) * 1e3 / F.QuadPart); } }
        ck(d->GetDeviceRemovedReason(), "計算の途中で GPU が止まりました");
        D3D11_MAPPED_SUBRESOURCE M;
        if (i % S.keep == S.keep - 1) { ck(q->Map(shot.Get(), 0, D3D11_MAP_READ, 0, &M), "読み戻し"); memcpy(out + shots++ * n * 4, M.pData, (size_t)n * 16); q->Unmap(shot.Get(), 0); }
        ck(q->Map(count.Get(), 0, D3D11_MAP_READ, 0, &M), "読み戻し"); for (U s = 0; s < S.sub; s++) most = (std::max)(most, ((U *)M.pData)[s]); if (!i) first = ((U *)M.pData)[0]; q->Unmap(count.Get(), 0);
        if (tick && tick(i)) throw Fail{"途中で止めました"};
    }
    *stats = {pct(gpu, .5), pct(gpu, .95), pct(cpu, .5), (double)most, (double)first};
}

// 0：終わり、1：失敗（理由は UTF-8 で message へ）。out は (steps / keep) × n × 4
extern "C" __declspec(dllexport) int ho_solve(const char *code, size_t codeLen, const Setup *s, size_t setupSize, const Arrays *a, float *out, int (*tick)(U), Stats *stats, char *message, size_t room) {
    try { if (setupSize != sizeof(Setup)) throw Fail{"halo_overlap.dll と solver.py の版が違います。engine/build_overlap.cmd を実行してください"}; run(code, codeLen, *s, *a, out, tick, stats); return 0; }
    catch (const Fail &e) { strncpy_s(message, room, e.why.c_str(), _TRUNCATE); return 1; }
    catch (const std::exception &e) { strncpy_s(message, room, e.what(), _TRUNCATE); return 1; }
}
