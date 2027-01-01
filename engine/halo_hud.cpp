// 描き終えた絵の上へ、文字や印の絵（透明度つき）を1枚重ねる。
// Copyright (c) 2026 Lida
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#pragma comment(lib, "d3dcompiler.lib")
#define API extern "C" __declspec(dllexport)
using Microsoft::WRL::ComPtr;
ID3D11Device* hc_device(); ID3D11DeviceContext* hc_context(); ID3D11Texture2D* hc_picture(int* w, int* h);   // halo_core.cpp

static struct Hud { ComPtr<ID3D11VertexShader> v; ComPtr<ID3D11PixelShader> p; ComPtr<ID3D11BlendState> b; ComPtr<ID3D11RasterizerState> r; ComPtr<ID3D11DepthStencilState> d; ComPtr<ID3D11Texture2D> t; ComPtr<ID3D11ShaderResourceView> s; int w = 0, h = 0; bool on = false; } H;
static const char* SRC = "Texture2D t:register(t0); float4 V(uint i:SV_VertexID):SV_Position{return float4(i==1?3:-1,i==2?-3:1,0,1);} float4 P(float4 p:SV_Position):SV_Target{return t.Load(int3(p.xy,0));}";

static bool ready() {
  if (H.v) return true; auto* d = hc_device(); if (!d) return false; ComPtr<ID3DBlob> a, b, e;
  if (FAILED(D3DCompile(SRC, strlen(SRC), 0, 0, 0, "V", "vs_5_0", 0, 0, &a, &e)) || FAILED(D3DCompile(SRC, strlen(SRC), 0, 0, 0, "P", "ps_5_0", 0, 0, &b, &e))) return false;
  D3D11_BLEND_DESC q{}; auto& z = q.RenderTarget[0]; z.BlendEnable = TRUE; z.SrcBlend = D3D11_BLEND_SRC_ALPHA; z.DestBlend = D3D11_BLEND_INV_SRC_ALPHA; z.SrcBlendAlpha = D3D11_BLEND_ZERO; z.DestBlendAlpha = D3D11_BLEND_ONE; z.BlendOp = z.BlendOpAlpha = D3D11_BLEND_OP_ADD; z.RenderTargetWriteMask = 7;
  D3D11_RASTERIZER_DESC r{}; r.FillMode = D3D11_FILL_SOLID; r.CullMode = D3D11_CULL_NONE; D3D11_DEPTH_STENCIL_DESC s{};
  return SUCCEEDED(d->CreateBlendState(&q, &H.b)) && SUCCEEDED(d->CreateRasterizerState(&r, &H.r)) && SUCCEEDED(d->CreateDepthStencilState(&s, &H.d)) && SUCCEEDED(d->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), 0, &H.p)) && SUCCEEDED(d->CreateVertexShader(a->GetBufferPointer(), a->GetBufferSize(), 0, &H.v)); }

API int hd_set(int w, int h, const uint8_t* px) {   // RGBA。null で消す
  H.on = false; if (!px) return 1; if (!ready()) return 0;
  if (w != H.w || h != H.h || !H.t) { D3D11_TEXTURE2D_DESC t{}; t.Width = w; t.Height = h; t.MipLevels = t.ArraySize = 1; t.Format = DXGI_FORMAT_R8G8B8A8_UNORM; t.SampleDesc.Count = 1; t.BindFlags = D3D11_BIND_SHADER_RESOURCE; H.s = nullptr; H.t = nullptr; if (FAILED(hc_device()->CreateTexture2D(&t, 0, &H.t)) || FAILED(hc_device()->CreateShaderResourceView(H.t.Get(), 0, &H.s))) return 0; H.w = w; H.h = h; }
  hc_context()->UpdateSubresource(H.t.Get(), 0, 0, px, w * 4, 0); H.on = true; return 1; }

API int hd_draw() {   // 直前に描いた絵へ重ねる
  int w, h; auto* p = hc_picture(&w, &h); if (!H.on || !p) return 0; auto* c = hc_context(); ComPtr<ID3D11RenderTargetView> v; if (FAILED(hc_device()->CreateRenderTargetView(p, 0, &v))) return 0;
  c->ClearState(); D3D11_VIEWPORT q{0, 0, (float)w, (float)h, 0, 1}; c->RSSetViewports(1, &q); c->RSSetState(H.r.Get()); c->OMSetRenderTargets(1, v.GetAddressOf(), 0); c->OMSetBlendState(H.b.Get(), 0, ~0u); c->OMSetDepthStencilState(H.d.Get(), 0); c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST); c->VSSetShader(H.v.Get(), 0, 0); c->PSSetShader(H.p.Get(), 0, 0); c->PSSetShaderResources(0, 1, H.s.GetAddressOf()); c->Draw(3, 0); c->ClearState(); return 1; }

// ---- 人物の範囲を使う重ね絵（SA02）。範囲も途中の絵もGPUの中だけに置き、CPUへ戻さない ----
// hd_cut   直前に描いた塗り分けの絵を、範囲（赤 人物、青 手前に残す物）として写し取る
// hd_keep  直前に描いた絵の人物を、残像の控え slot へ写す
// hd_ink   直前に描いた絵へ、ops を順に重ねる。式は halo/film/sakuga.py と同じ
// hd_look  直前に描いた絵を読み戻す（記録と試験だけが使う）
static const char* INK_SRC = R"(
Texture2D pic:register(t0); Texture2D mask:register(t1); StructuredBuffer<float4> dat:register(t2); Texture2D ghost:register(t3); Texture2D<float> aux:register(t4); StructuredBuffer<float> cutv:register(t5);
SamplerState lin:register(s0);
cbuffer Op:register(b0) { float4 a0, a1, a2, a3, a4, a5; }   // a0 種類・範囲・濃さ・front  a1 幅・高さ・k・-  a2 色  a3 色2  a4・a5 種類ごとの値
struct Q { float4 h:SV_Position; };
struct L { float4 h:SV_Position; float2 p:P; nointerpolation float4 e:E; nointerpolation float4 c:C; };
Q VFull(uint i:SV_VertexID) { Q o; o.h = float4(i==1?3:-1, i==2?-3:1, 0, 1); return o; }
float who(int2 p) { float4 m = mask.Load(int3(p,0)); return saturate(m.r + a0.w*m.b); }
float inside(int2 p) { if (a0.y < .5) return 1; float m = who(p); return a0.y < 1.5 ? m : 1-m; }
float light(float3 c) { return dot(c, float3(.3,.59,.11)); }
float sm(float a, float b, float x) { x = saturate((x-a)/(b-a)); return x*x*(3-2*x); }
float4 PCut(Q q):SV_Target { return mask.Load(int3(q.h.xy,0)); }
float4 PKeep(Q q):SV_Target { int2 p = q.h.xy; return float4(pic.Load(int3(p,0)).rgb, saturate(mask.Load(int3(p,0)).r)); }
float PMask(Q q):SV_Target { return who(q.h.xy); }
float PLight(Q q):SV_Target { return light(pic.Load(int3(q.h.xy,0)).rgb); }
float PBlur(Q q):SV_Target {   // a4 向き(x,y)・広がり  a5 ずらし
  float2 d = a4.xy, at = q.h.xy - a5.xy; float s = a4.z, w = 0, v = 0; int r = min((int)ceil(4*s), 400);
  for (int i = -r; i <= r; i++) { float g = exp(-.5*i*i/(s*s)); v += g*aux.SampleLevel(lin, (at + d*i)/a1.xy, 0); w += g; } return v/w; }
float PEdge(Q q):SV_Target { int2 p = q.h.xy; float m = who(p); return saturate(m - aux.Load(int3(p,0)))*m; }
float4 PAdd(Q q):SV_Target { return float4(a2.rgb*aux.Load(int3(q.h.xy,0))*a4.x, 0); }
)" R"(float4 PInk(Q q):SV_Target {
  int2 p = q.h.xy; float3 c = pic.Load(int3(p,0)).rgb; int k = (int)a0.x; float a = a0.z;
  if (k == 0) { float3 b = lerp(a2.rgb, a3.rgb, a4.x*p.y/(a1.y-1)); return float4(lerp(c, b, (1-who(p))*a), 1); }
  if (k == 1) { float m = who(p); return float4(lerp(c, lerp(a3.rgb, a2.rgb, m), a), 1); }
  if (k == 2) { float v = light(c), e = .02; float t = .5*sm(cutv[0]-e, cutv[0]+e, v) + .5*sm(cutv[1]-e, cutv[1]+e, v); return float4(lerp(c, lerp(a2.rgb, a3.rgb, t), a*inside(p)), 1); }
  if (k == 3) {   // 網点  a4 ますの大きさ・cos・sin・level
    float v = light(c), cell = a4.x, top = a4.w; float2 z = float2(p.x*a4.y + p.y*a4.z, -p.x*a4.z + p.y*a4.y)/cell; float2 f = z - floor(z) - .5;
    float r = .74*sqrt(saturate((top-v)/max(top,1e-6))); float m = r > .06 ? saturate((r-length(f))*cell + .5) : 0; m *= .8*a*inside(p); return float4(c*(1 - m*(1-a2.rgb)), 1); }
  if (k == 4) {   // 斜線  a4 間隔・向き・k。dat 0..2 ゆらぎの位相、3.. 太さの表
    float v = aux.Load(int3(p,0)), gap = a4.x, kk = a4.z, ink = 0; float lv[3] = {.62,.42,.24}, tn[3] = {0,1.35,.55};
    for (int i = 0; i < 3; i++) { float t = a4.y + tn[i], x = p.x*cos(t) + p.y*sin(t), y = -p.x*sin(t) + p.y*cos(t);
      float o = (y + .9*kk*sin(x/(47*kk) + dat[i].x) + .5*kk*sin(x/(17*kk) + dat[i].y))/gap, n = floor(o), d = abs(o - n - .5)*gap; int j = ((int)n % 97 + 97) % 97;
      float w = dat[3 + j][i]*kk*1.15, pr = saturate((lv[i]-v)/.16); ink = max(ink, saturate(w*pr - d + .5)*min(pr*3,1)); }
    ink *= .88*a*inside(p); return float4(c*(1 - ink*(1-a2.rgb)), 1); }
  if (k == 5) {   // 残像  a4 控えの中の位置へ写す 倍率・ずれ・色を付けるか  a5 控えの大きさ
    float2 u = (q.h.xy*a4.x + a4.yz)/a5.xy; if (any(u < 0) || any(u > 1)) return float4(c, 1); float4 g = ghost.SampleLevel(lin, u, 0); float v = light(g.rgb);
    float3 b = a4.w > .5 ? min(a2.rgb*(.45 + .55*v) + .25*v*v, 1) : g.rgb; return float4(lerp(c, b, g.a*(1 - saturate(mask.Load(int3(p,0)).r))*a), 1); }
  if (k == 6) {   // ベタ。dat の折れ線の中だけ色2
    float2 z = q.h.xy; float near = 1e9; bool in_ = false; uint n = (uint)a4.x;
    for (uint i = 0; i < n; i++) { float2 A = dat[i].xy, B = dat[i].zw, e = B - A, w = z - A; float2 b = w - e*saturate(dot(w,e)/dot(e,e)); near = min(near, dot(b,b)); if ((A.y > z.y) != (B.y > z.y) && z.x < e.x*(z.y - A.y)/e.y + A.x) in_ = !in_; }
    float t = saturate(.5 + a4.y + (in_ ? 1 : -1)*sqrt(near)), m = saturate(a*inside(p)); c = lerp(c, a2.rgb, m); return float4(lerp(c, a3.rgb, t*m), 1); }
  return float4(c, 1); }
)" R"(L VLine(uint v:SV_VertexID, uint i:SV_InstanceID) {   // 筆の線。dat[2i] 始まりと終わり、dat[2i+1] 太さ・形・濃さ・色の番号
  float4 e = dat[2*i], c = dat[2*i+1]; float2 d = e.zw - e.xy; float len = length(d); d /= max(len,1e-6); float2 n = float2(-d.y, d.x); float w = c.x*(c.y < .5 ? 3.2 : 1) + 2;
  static const uint order[6] = {0,1,2,2,1,3}; uint k = order[v]; float2 p = float2((k & 1) ? len + 1 : -1, (k & 2) ? w : -w); float2 x = e.xy + d*p.x + n*p.y; L o; o.h = float4(x.x/a1.x*2 - 1, 1 - x.y/a1.y*2, 0, 1); o.p = p; o.e = float4(len,0,0,0); o.c = c; return o; }
float brush(float h, float t, float u) { float k = min(saturate(u/h), saturate((1-u)/t)); return pow(max(sin(k*1.5707963),0), .8); }
float4 PLine(L i):SV_Target { float u = i.p.x/i.e.x; if (u < 0 || u > 1) discard; float w = i.c.x*(i.c.y < .5 ? pow(u,.75)*3.2 : i.c.y < 1.5 ? brush(.6,.25,u) : brush(.4,.6,u)) + (i.c.y < .5 ? .275 : .125);
  float d = i.p.y, m = clamp(d+.5,-w,w) - clamp(d-.5,-w,w); return float4(i.c.w > .5 ? a3.rgb : a2.rgb, saturate(m)*saturate(i.c.z*a0.z)*inside(i.h.xy)); }
RWByteAddressBuffer bins:register(u0); RWStructuredBuffer<float> cutw:register(u1);
[numthreads(8,8,1)] void CCount(uint3 g:SV_DispatchThreadID) { if (g.x >= (uint)a1.x || g.y >= (uint)a1.y) return; uint v = min((uint)(light(pic.Load(int3(g.xy,0)).rgb)*4095 + .5), 4095), t; bins.InterlockedAdd(4*v, 1, t); if (a0.y > .5 && inside(g.xy) > .5) bins.InterlockedAdd(16384 + 4*v, 1, t); }
[numthreads(1,1,1)] void CPick(uint3 g:SV_DispatchThreadID) { uint n = 0, i, at = 16384; for (i = 0; i < 4096; i++) n += bins.Load(at + 4*i); if (n == 0) { at = 0; for (i = 0; i < 4096; i++) n += bins.Load(4*i); }
  float want[2] = {.38*(n-1), .66*(n-1)}; uint s = 0, j = 0; for (i = 0; i < 4096 && j < 2; i++) { s += bins.Load(at + 4*i); while (j < 2 && s > want[j]) { cutw[j] = i/4095.; j++; } } }
)";
struct Sheet { ComPtr<ID3D11Texture2D> t; ComPtr<ID3D11RenderTargetView> r; ComPtr<ID3D11ShaderResourceView> s; int w = 0, h = 0; DXGI_FORMAT f = DXGI_FORMAT_UNKNOWN;
  bool fit(int W, int H, DXGI_FORMAT F) { if (t && w == W && h == H && f == F) return true; t = nullptr; r = nullptr; s = nullptr; D3D11_TEXTURE2D_DESC d{}; d.Width = W; d.Height = H; d.MipLevels = d.ArraySize = 1; d.Format = F; d.SampleDesc.Count = 1; d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    auto* g = hc_device(); if (!g || FAILED(g->CreateTexture2D(&d, 0, &t)) || FAILED(g->CreateRenderTargetView(t.Get(), 0, &r)) || FAILED(g->CreateShaderResourceView(t.Get(), 0, &s))) { t = nullptr; return false; } w = W; h = H; f = F; return true; } };
static const int SLOTS = 32, ROWS = 4096;
static struct Ink { ID3D11Device* owner = nullptr; ComPtr<ID3D11VertexShader> full, line; ComPtr<ID3D11PixelShader> cut, keep, maskP, lightP, blur, edge, add, ink, lineP; ComPtr<ID3D11ComputeShader> count, pick;
  ComPtr<ID3D11Buffer> cb, dat, bins, cutv; ComPtr<ID3D11ShaderResourceView> datS, cutS; ComPtr<ID3D11UnorderedAccessView> binU, cutU; ComPtr<ID3D11BlendState> over, plus; ComPtr<ID3D11SamplerState> lin; ComPtr<ID3D11RasterizerState> ras; ComPtr<ID3D11DepthStencilState> ds;
  Sheet mask, pic, f1, f2, f3, ghost[SLOTS]; } K;

static bool inkReady() {
  auto* d = hc_device(); if (!d) return false; if (K.owner == d && K.ds) return true; K = Ink{};
  auto make = [&](const char* name, const char* target, ComPtr<ID3DBlob>& b) { ComPtr<ID3DBlob> e; HRESULT r = D3DCompile(INK_SRC, strlen(INK_SRC), "halo_ink", 0, 0, name, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &b, &e); if (FAILED(r) && e) OutputDebugStringA((char*)e->GetBufferPointer()), fprintf(stderr, "%s\n", (char*)e->GetBufferPointer()); return SUCCEEDED(r); };
  auto vs = [&](const char* n, ComPtr<ID3D11VertexShader>& s) { ComPtr<ID3DBlob> b; return make(n, "vs_5_0", b) && SUCCEEDED(d->CreateVertexShader(b->GetBufferPointer(), b->GetBufferSize(), 0, &s)); };
  auto ps = [&](const char* n, ComPtr<ID3D11PixelShader>& s) { ComPtr<ID3DBlob> b; return make(n, "ps_5_0", b) && SUCCEEDED(d->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), 0, &s)); };
  auto cs = [&](const char* n, ComPtr<ID3D11ComputeShader>& s) { ComPtr<ID3DBlob> b; return make(n, "cs_5_0", b) && SUCCEEDED(d->CreateComputeShader(b->GetBufferPointer(), b->GetBufferSize(), 0, &s)); };
  if (!vs("VFull", K.full) || !vs("VLine", K.line) || !ps("PCut", K.cut) || !ps("PKeep", K.keep) || !ps("PMask", K.maskP) || !ps("PLight", K.lightP) || !ps("PBlur", K.blur) || !ps("PEdge", K.edge) || !ps("PAdd", K.add) || !ps("PInk", K.ink) || !ps("PLine", K.lineP) || !cs("CCount", K.count) || !cs("CPick", K.pick)) return false;
  D3D11_BUFFER_DESC b{}; b.ByteWidth = 96; b.BindFlags = D3D11_BIND_CONSTANT_BUFFER; if (FAILED(d->CreateBuffer(&b, 0, &K.cb))) return false;
  b = {}; b.ByteWidth = ROWS * 16; b.BindFlags = D3D11_BIND_SHADER_RESOURCE; b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; b.StructureByteStride = 16; if (FAILED(d->CreateBuffer(&b, 0, &K.dat)) || FAILED(d->CreateShaderResourceView(K.dat.Get(), 0, &K.datS))) return false;
  b = {}; b.ByteWidth = 32768; b.BindFlags = D3D11_BIND_UNORDERED_ACCESS; b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS; D3D11_UNORDERED_ACCESS_VIEW_DESC u{}; u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D11_UAV_DIMENSION_BUFFER; u.Buffer.NumElements = 8192; u.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
  if (FAILED(d->CreateBuffer(&b, 0, &K.bins)) || FAILED(d->CreateUnorderedAccessView(K.bins.Get(), &u, &K.binU))) return false;
  b = {}; b.ByteWidth = 16; b.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE; b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; b.StructureByteStride = 4;
  if (FAILED(d->CreateBuffer(&b, 0, &K.cutv)) || FAILED(d->CreateUnorderedAccessView(K.cutv.Get(), 0, &K.cutU)) || FAILED(d->CreateShaderResourceView(K.cutv.Get(), 0, &K.cutS))) return false;
  D3D11_BLEND_DESC q{}; auto& z = q.RenderTarget[0]; z.BlendEnable = TRUE; z.SrcBlend = D3D11_BLEND_SRC_ALPHA; z.DestBlend = D3D11_BLEND_INV_SRC_ALPHA; z.SrcBlendAlpha = D3D11_BLEND_ZERO; z.DestBlendAlpha = D3D11_BLEND_ONE; z.BlendOp = z.BlendOpAlpha = D3D11_BLEND_OP_ADD; z.RenderTargetWriteMask = 7; if (FAILED(d->CreateBlendState(&q, &K.over))) return false;
  z.SrcBlend = z.DestBlend = D3D11_BLEND_ONE; if (FAILED(d->CreateBlendState(&q, &K.plus))) return false;
  D3D11_SAMPLER_DESC a{}; a.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR; a.AddressU = a.AddressV = a.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP; a.MaxLOD = D3D11_FLOAT32_MAX; if (FAILED(d->CreateSamplerState(&a, &K.lin))) return false;
  D3D11_RASTERIZER_DESC r{}; r.FillMode = D3D11_FILL_SOLID; r.CullMode = D3D11_CULL_NONE; if (FAILED(d->CreateRasterizerState(&r, &K.ras))) return false; D3D11_DEPTH_STENCIL_DESC s{}; if (FAILED(d->CreateDepthStencilState(&s, &K.ds))) return false; K.owner = d; return true; }

static void inkPass(ID3D11RenderTargetView* to, int w, int h, ID3D11VertexShader* v, ID3D11PixelShader* p, ID3D11ShaderResourceView* const (&s)[6], ID3D11BlendState* b = nullptr, int instances = 0) {
  auto* c = hc_context(); ID3D11ShaderResourceView* none[6]{}; c->PSSetShaderResources(0, 6, none); D3D11_VIEWPORT q{0, 0, (float)w, (float)h, 0, 1}; c->RSSetViewports(1, &q); c->OMSetRenderTargets(1, &to, 0); c->OMSetBlendState(b, 0, ~0u); c->VSSetShader(v, 0, 0); c->PSSetShader(p, 0, 0); c->PSSetShaderResources(0, 6, s); c->VSSetShaderResources(2, 1, &s[2]);
  if (instances) c->DrawInstanced(6, instances, 0, 0); else c->Draw(3, 0); }
static void inkState() { auto* c = hc_context(); c->ClearState(); c->RSSetState(K.ras.Get()); c->OMSetDepthStencilState(K.ds.Get(), 0); c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST); c->PSSetSamplers(0, 1, K.lin.GetAddressOf()); auto* b = K.cb.Get(); c->PSSetConstantBuffers(0, 1, &b); c->VSSetConstantBuffers(0, 1, &b); c->CSSetConstantBuffers(0, 1, &b); }

API int hd_ink_ready() { return inkReady(); }
API int hd_cut() { int w, h; auto* p = hc_picture(&w, &h); if (!p || !inkReady() || !K.mask.fit(w, h, DXGI_FORMAT_R8G8B8A8_UNORM)) return 0; hc_context()->ClearState(); hc_context()->CopyResource(K.mask.t.Get(), p); return 1; }
API int hd_keep(int slot) {
  int w, h; auto* p = hc_picture(&w, &h); if (slot < 0 || slot >= SLOTS || !p || !inkReady() || !K.mask.t || K.mask.w != w || K.mask.h != h || !K.pic.fit(w, h, DXGI_FORMAT_R8G8B8A8_UNORM) || !K.ghost[slot].fit(w, h, DXGI_FORMAT_R8G8B8A8_UNORM)) return 0;
  inkState(); hc_context()->CopyResource(K.pic.t.Get(), p); inkPass(K.ghost[slot].r.Get(), w, h, K.full.Get(), K.keep.Get(), {K.pic.s.Get(), K.mask.s.Get(), nullptr, nullptr, nullptr, nullptr}); hc_context()->ClearState(); return 1; }
API void hd_ink_drop() { for (auto& g : K.ghost) g = Sheet{}; }
API int hd_look(int w, int h, uint8_t* rgb) {
  int W, H_; auto* p = hc_picture(&W, &H_); if (!p || w != W || h != H_ || !rgb) return 0; D3D11_TEXTURE2D_DESC d; p->GetDesc(&d); d.BindFlags = 0; d.MiscFlags = 0; d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ; ComPtr<ID3D11Texture2D> t; auto* c = hc_context();
  if (FAILED(hc_device()->CreateTexture2D(&d, 0, &t))) return 0; c->ClearState(); c->CopyResource(t.Get(), p); D3D11_MAPPED_SUBRESOURCE m; if (FAILED(c->Map(t.Get(), 0, D3D11_MAP_READ, 0, &m))) return 0;
  for (int y = 0; y < h; y++) { auto* s = (const uint8_t*)m.pData + (size_t)y * m.RowPitch; auto* o = rgb + (size_t)y * w * 3; for (int x = 0; x < w; x++) { o[3*x] = s[4*x]; o[3*x+1] = s[4*x+1]; o[3*x+2] = s[4*x+2]; } } c->Unmap(t.Get(), 0); return 1; }

// ops: 1つ 28 個の数。0..23 は cbuffer の a0..a5、24 dat の始まり、25 dat の数、26 残像の控え、27 空き
API int hd_ink(int n, const float* ops, int rows, const float* data) {
  int w, h; auto* p = hc_picture(&w, &h); if (n < 1 || !ops || rows < 0 || rows > ROWS || !p || !inkReady() || !K.mask.t || K.mask.w != w || K.mask.h != h) return 0;
  auto* c = hc_context(); const auto rgba = DXGI_FORMAT_R8G8B8A8_UNORM, one = DXGI_FORMAT_R16_FLOAT; if (!K.pic.fit(w, h, rgba)) return 0;
  ComPtr<ID3D11RenderTargetView> out; if (FAILED(hc_device()->CreateRenderTargetView(p, 0, &out))) return 0; inkState();
  ID3D11ShaderResourceView *M = K.mask.s.Get(), *D = K.datS.Get(), *C = K.pic.s.Get(); auto* full = K.full.Get();
  for (int i = 0; i < n; i++) {
    const float* o = ops + 28*i; float v[24]; memcpy(v, o, sizeof v); int k = (int)v[0], first = (int)o[24], len = (int)o[25], slot = (int)o[26]; float kk = v[6];
    auto put = [&] { c->UpdateSubresource(K.cb.Get(), 0, 0, v, 0, 0); };
    if (len) { if (!data || first < 0 || first + len > rows) return 0; D3D11_BOX b{0, 0, 0, (UINT)len*16, 1, 1}; c->UpdateSubresource(K.dat.Get(), 0, &b, data + 4*(size_t)first, 0, 0); }
    ID3D11ShaderResourceView* none[6]{}; c->PSSetShaderResources(0, 6, none); c->OMSetRenderTargets(0, nullptr, nullptr); c->CopyResource(K.pic.t.Get(), p);
    auto blur = [&](Sheet& a, Sheet& t, Sheet& b, float s, float x, float y) { float keep[8]; memcpy(keep, v + 16, sizeof keep); v[16] = 1; v[17] = 0; v[18] = s; v[20] = x; v[21] = y; put(); inkPass(t.r.Get(), w, h, full, K.blur.Get(), {nullptr, nullptr, nullptr, nullptr, a.s.Get(), nullptr});
      v[16] = 0; v[17] = 1; v[20] = v[21] = 0; put(); inkPass(b.r.Get(), w, h, full, K.blur.Get(), {nullptr, nullptr, nullptr, nullptr, t.s.Get(), nullptr}); memcpy(v + 16, keep, sizeof keep); };
    if (k == 10) { put(); inkPass(out.Get(), w, h, K.line.Get(), K.lineP.Get(), {nullptr, M, D, nullptr, nullptr, nullptr}, K.over.Get(), len/2); continue; }
    if (k == 7) {   // 縁の光。a4 ずらしの x・y、内側のぼけ、濃さ
      if (!K.f1.fit(w, h, one) || !K.f2.fit(w, h, one) || !K.f3.fit(w, h, one)) return 0; float x = v[16], y = v[17], s = v[18], a = v[2]; put(); inkPass(K.f1.r.Get(), w, h, full, K.maskP.Get(), {nullptr, M, nullptr, nullptr, nullptr, nullptr});
      blur(K.f1, K.f2, K.f3, s, x, y); put(); inkPass(K.f1.r.Get(), w, h, full, K.edge.Get(), {nullptr, M, nullptr, nullptr, K.f3.s.Get(), nullptr}); v[16] = 1.15f*a; put(); inkPass(out.Get(), w, h, full, K.add.Get(), {nullptr, nullptr, nullptr, nullptr, K.f1.s.Get(), nullptr}, K.plus.Get());
      for (int j = 0; j < 2; j++) { blur(K.f1, K.f2, K.f3, (j ? 24 : 7)*kk, 0, 0); v[16] = (j ? 1.3f : 1.6f)*a; put(); inkPass(out.Get(), w, h, full, K.add.Get(), {nullptr, nullptr, nullptr, nullptr, K.f3.s.Get(), nullptr}, K.plus.Get()); } continue; }
    if (k == 4) { if (!K.f1.fit(w, h, one) || !K.f2.fit(w, h, one) || !K.f3.fit(w, h, one)) return 0; put(); inkPass(K.f1.r.Get(), w, h, full, K.lightP.Get(), {C, nullptr, nullptr, nullptr, nullptr, nullptr}); blur(K.f1, K.f2, K.f3, 2.2f*kk, 0, 0); }
    if (k == 2) { put(); UINT z[4]{}; c->OMSetRenderTargets(0, nullptr, nullptr); c->ClearUnorderedAccessViewUint(K.binU.Get(), z); ID3D11ShaderResourceView* s[2]{C, M}; ID3D11UnorderedAccessView *u[2]{K.binU.Get(), K.cutU.Get()}, *off[2]{}; c->PSSetShaderResources(0, 6, none); c->CSSetShaderResources(0, 2, s); c->CSSetUnorderedAccessViews(0, 2, u, 0); c->CSSetShader(K.count.Get(), 0, 0); c->Dispatch((w + 7)/8, (h + 7)/8, 1); c->CSSetShader(K.pick.Get(), 0, 0); c->Dispatch(1, 1, 1); c->CSSetUnorderedAccessViews(0, 2, off, 0); c->CSSetShaderResources(0, 2, none); }
    ID3D11ShaderResourceView* G = nullptr; if (k == 5) { if (slot < 0 || slot >= SLOTS || !K.ghost[slot].t) continue; G = K.ghost[slot].s.Get(); v[20] = (float)K.ghost[slot].w; v[21] = (float)K.ghost[slot].h; }
    put(); inkPass(out.Get(), w, h, full, K.ink.Get(), {C, M, D, G, k == 4 ? K.f3.s.Get() : nullptr, k == 2 ? K.cutS.Get() : nullptr}); }
  c->ClearState(); return 1; }
