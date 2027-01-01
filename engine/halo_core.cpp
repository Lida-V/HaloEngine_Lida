// LidaHaloEngine の中核。GPU描画（Direct3D 11、画面なし）と、面への光線・最近点の計算。
// Copyright (c) 2026 Lida
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#if defined(_M_X64)
#include <intrin.h>
#include <tmmintrin.h>
#endif
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "d3dcompiler.lib")
#pragma comment(lib, "dxgi.lib")
#include "halo_api.h"
using Microsoft::WRL::ComPtr;
static std::string g_err;
API const char* hc_error() { return g_err.c_str(); }
static bool bad(HRESULT h, const char* w) {
  if (SUCCEEDED(h)) return false;
  char b[200]; sprintf_s(b, "%s (0x%08lX)", w, (unsigned long)h); g_err = b; return true;
}

// ------------------------------------------------------------ 描画
struct Vtx { float p[3], n[3], sn[3], uv[2], c[4], ink, w[4]; uint8_t j[4]; };
struct Chunk { UINT start, count; float lo[3], hi[3]; bool farAway=false, simple=false; };
#include "halo_view.h"
namespace ground_gpu {struct State;}
struct Mesh {
  std::shared_ptr<ground_gpu::State> split;
  struct Range {UINT start,first,count;};
  std::vector<Range> trackDraw;
  ComPtr<ID3D11Buffer> trackVB,trackIB;
  bool trackActive=false;
  ComPtr<ID3D11Buffer> previous;
  std::shared_ptr<struct GroundPatch> patch;
  bool changed=false, distanceTested=false;
  Chunk box{};
  ComPtr<ID3D11Buffer> vb, ib;
  UINT nv, ni;
  std::vector<float> p; std::vector<uint32_t> i; // 静的な大きな形の並べ替え
  bool moved = false, skinned = false, fixedBounds = false;
  float inkNormal = 0;
  UINT staticIndex = ~0u;
  ComPtr<ID3D11Buffer> grove;
  ComPtr<ID3D11ShaderResourceView> groveFix;
  ComPtr<ID3D11Buffer> instances;
  ComPtr<ID3D11ShaderResourceView> tuftDelta;
  std::vector<Chunk> groups; // 草の株を近い順に格納。start と count は株の単位
};
struct Item { int mesh; UINT start, count; int mat, flags; std::vector<Chunk> part; };   // flags 1:両面 2:影を落とさない 4:線なし 8:半透明 16:影だけ（画面に描かない） 32:灯りの影を落とさない 64:風で揺れる 128:隠す
struct Matl {
  ComPtr<ID3D11Buffer> cb,finish;
  int tex, nrm, orm;
  bool cutout = false;
  float alpha = 1, constants[40];
  bool sameBindings(const Matl& b) const {
    return cb.Get()==b.cb.Get() && finish.Get()==b.finish.Get() &&
           tex==b.tex && nrm==b.nrm && orm==b.orm;
  }
};
struct Lamp { float p[4], c[4], m[16]; };                               // 位置と届く距離、色と影の面の番号（−1 なし）、影の行列
struct RT { ComPtr<ID3D11Texture2D> t; ComPtr<ID3D11RenderTargetView> r; ComPtr<ID3D11ShaderResourceView> s; int w = 0, h = 0; };
struct RTSet {
  RT iceDepth, ltAO, ltEdges, ltOptical, linear, planar;
  ComPtr<ID3D11DepthStencilView> riverDepth;
  ComPtr<ID3D11UnorderedAccessView> aoOut[2];
  int w = 0, h = 0, ss = 0; uint64_t used = 0;
  RT relay[2];
  ComPtr<ID3D11DepthStencilView> veilD; ComPtr<ID3D11ShaderResourceView> veilV; ComPtr<ID3D11DepthStencilView> actorD; ComPtr<ID3D11ShaderResourceView> actorV;   // VX28 透ける物の奥行き。後ろを歪ませる効果があるときだけ
  RT dry;   // 効果を描く前の絵。灯りで照らす効果が、照り返しでもう一度数えられないようにする
  RT ms, hdr, half, b1, b2, b3, b4, out, ld, n1, n2, g1, g2, info, refl, comp, wide; // info 写実の面の向きとつや、refl 映り込み、comp 合わせた絵、wide ピントのぼけ。使うときに作る
  ComPtr<ID3D11ShaderResourceView> infoV; //            // ld 奥行き、n1・n2 近くの陰、g1・g2 照り返し
  ComPtr<ID3D11ShaderResourceView> depthV;
  ComPtr<ID3D11Texture2D> depth, stage;
  ComPtr<ID3D11DepthStencilView> dv;
};
static constexpr int kMaxBones = 256;
static constexpr int kMaxRTCache = 4, kLamps = 128, kLampShadows = 4, kLampSize = 2048;

// 通常の頂点・面バッファは部分更新や別パスでも使うため残す。
// 小さな静止物と、骨だけで動く部品を登録順に収録。後者は影専用。
struct StaticPage {
  std::vector<Vtx> vertices;
  std::vector<uint32_t> indices;
  ComPtr<ID3D11Buffer> vb, ib;
  bool sealed = false, previousStream = false;
  unsigned objects = 0;
  size_t skinBytes = 0;
  int saved = 0;
  bool batchDepth = true;
  int calls = 0, depthSaved = 0, reused = 0;

  void append(Mesh& m, const Vtx* v, const uint32_t* i) {
    size_t bytes=size_t(m.nv)*sizeof(Vtx)+size_t(m.ni)*4;
    bool smallSkin=m.skinned && m.nv<=4096 && skinBytes+bytes<=3u*1024*1024;
    bool smallStatic=m.fixedBounds && m.nv<=128 && m.ni<=384;
    if (sealed || !(smallSkin || smallStatic) || !m.ni ||
        (vertices.size()+m.nv)*sizeof(Vtx)+(indices.size()+m.ni)*4 > 8u*1024*1024) return;
    for (UINT k=0; k<m.ni; ++k) if (i[k]>=m.nv) return;
    m.staticIndex = (UINT)indices.size();
    if(smallSkin) skinBytes+=bytes;
    UINT base = (UINT)vertices.size();
    for (UINT k=0; k<m.ni; ++k) indices.push_back(base+i[k]);
    vertices.insert(vertices.end(), v, v+m.nv);
    ++objects;
  }
  void seal(ID3D11Device* device) {
    if (sealed) return;
    sealed = true;
    if (objects>=8) {
      D3D11_BUFFER_DESC d{};
      d.Usage = D3D11_USAGE_IMMUTABLE;
      d.ByteWidth = (UINT)(vertices.size()*sizeof(Vtx));
      d.BindFlags = D3D11_BIND_VERTEX_BUFFER;
      D3D11_SUBRESOURCE_DATA data{vertices.data()};
      if (SUCCEEDED(device->CreateBuffer(&d, &data, &vb))) {
        d.ByteWidth = (UINT)(indices.size()*4);
        d.BindFlags = D3D11_BIND_INDEX_BUFFER;
        data.pSysMem = indices.data();
        if (FAILED(device->CreateBuffer(&d, &data, &ib))) vb.Reset();
      }
    }
    std::vector<Vtx>().swap(vertices);
    std::vector<uint32_t>().swap(indices);
  }
};

struct Scene {
  StaticPage page;
  ComPtr<ID3D11Buffer> lighting;
  ComPtr<ID3D11Texture2D> caustic;
  ComPtr<ID3D11ShaderResourceView> causticV;
  ComPtr<ID3D11ShaderResourceView> ltc[2];
  ComPtr<ID3D11ShaderResourceView> environment,rooms;
  ComPtr<ID3D11Buffer> roomInfo;
  float plane[4]={};
  int bounces=1;
  bool capture=false;
  ComPtr<ID3D11Texture2D> linearCopy;
  int linearW=0,linearH=0;
  bool useLighting=false, rim=false, emissionMask=false, useAO=false, optics=false;
  ComPtr<ID3D11Buffer> bounceObjects;
  ComPtr<ID3D11Buffer> bounceShade;
  bool fullRiver=false;
  ComPtr<ID3D11ShaderResourceView> bounceTree;
  std::shared_ptr<struct VfxQueue> vfx;
  std::shared_ptr<struct ResidentFlow> resident;
  ComPtr<ID3D11Buffer> waveArgs;
  std::shared_ptr<struct History> history;
  ViewFilter view;
  ComPtr<ID3D11Buffer> flow;
  ComPtr<ID3D11ShaderResourceView> flowV;
  ComPtr<ID3D11ShaderResourceView> iceTree;
  int iceTreeRows = 0;  // 探索用の木と、その末尾の任意の材質表を合わせた行数
  int cells = 0, particles = 0, crest = 0, sheet = 0, capacity = 0;
  ComPtr<ID3D11Buffer> weather;
  float ground[8+64*12+172+76] = {};   // 地表の設定と接地、VX32 体の効果（43行）、VX35 風（19行）。定数の上限 4096 バイトちょうど
  int drops = 0;
  std::vector<Mesh> mesh; std::vector<Item> item; std::vector<Matl> mat; std::vector<ComPtr<ID3D11ShaderResourceView>> tex;
  ComPtr<ID3D11Buffer> bones, lamps; ComPtr<ID3D11ShaderResourceView> bonesV, lampsV, skyV;
  ComPtr<ID3D11ShaderResourceView> cubeV; ComPtr<ID3D11RenderTargetView> cubeR[6]; ComPtr<ID3D11DepthStencilView> cubeD; float cubeM[196] = {}; bool cubeOld = false;
  std::vector<Lamp> lamp;
  float boneBuf[kMaxBones * 12] = {};
  int boneCount = -1;
  float lastLVP[32] = {};
  float shadowMotion[13] = {};  // 風・押し分け・風の時刻
  bool shadowValid = false;
  bool needsSolid = false;
  bool needsIce = false;
  bool iceGround = false;
};

static struct Gpu {
  ComPtr<ID3D11Device> d; ComPtr<ID3D11DeviceContext> c;
  std::vector<RTSet> rtCache; int rtIdx = -1; uint64_t rtTick = 0;
  std::map<int, std::unique_ptr<Scene>> scenes; int nextSceneId = 1; int activeSceneId = 0; int lastShadowScene = -1;
  ComPtr<ID3D11VertexShader> vsMain, vsInk, vsS0, vsS1, vsSL, vsQuad;
  ComPtr<ID3D11VertexShader> vsShadowMask;
  ComPtr<ID3D11PixelShader> psShadowMask;
  ComPtr<ID3D11ComputeShader> aoCS;
  ComPtr<ID3D11PixelShader> psOptics, psLinear, psIndirect;
  ComPtr<ID3D11PixelShader> psToon, psClay, psNoSolid, psNoIce, psIcePlain;
  ComPtr<ID3D11PixelShader> psMain, psInk, psSky, psDown, psBright, psBX, psBY, psFinal, psDepth, psNear, psSX, psSY, psBounce, psRelay, psGX, psGY, psReflect, psCompose, psLens;
  ComPtr<ID3D11InputLayout> il; ComPtr<ID3D11Buffer> frame, pass;
  ComPtr<ID3D11PixelShader> psBake;
  ComPtr<ID3D11VertexShader> vsDrop;
  ComPtr<ID3D11PixelShader> psDrop;
  ComPtr<ID3D11VertexShader> vsFlow, vsCrest, vsSheet;
  ComPtr<ID3D11PixelShader> psFlow, psIceDepth, psCrest;
  RT offIce;
  ComPtr<ID3D11DepthStencilView> offIceD;
  ComPtr<ID3D11ShaderResourceView> offIceZ;
  ComPtr<ID3D11InputLayout> groveLayout;
  ComPtr<ID3D11VertexShader> vsGrove[5];
  ComPtr<ID3D11InputLayout> tuftLayout;
  ComPtr<ID3D11VertexShader> vsTuft;
  ComPtr<ID3D11PixelShader> psTuft;
  ComPtr<ID3D11Texture2D> ls; ComPtr<ID3D11DepthStencilView> ld[kLampShadows]; ComPtr<ID3D11ShaderResourceView> lsV;
  ComPtr<ID3D11Texture2D> sh[2]; ComPtr<ID3D11DepthStencilView> sd[2]; ComPtr<ID3D11ShaderResourceView> sv[2];
  ComPtr<ID3D11SamplerState> s0, s1, s2;
  ComPtr<ID3D11RasterizerState> rNone, rBack, rFront, rShadow, rLamp;
  ComPtr<ID3D11DepthStencilState> dOn, dRead, dOff;
  ComPtr<ID3D11BlendState> blend;
  ComPtr<ID3D11Query> clockSpan, clock[5]; float gpuMs[4] = {}; bool timing = false;   // 0 影 1 面と線 2 照り返しと陰 3 仕上げ
} G;

static bool initSceneBuffers(Scene& s) {
  D3D11_BUFFER_DESC b{};
  b.ByteWidth = sizeof(Lamp) * kLamps; b.BindFlags = D3D11_BIND_SHADER_RESOURCE; b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; b.StructureByteStride = sizeof(Lamp);
  if (bad(G.d->CreateBuffer(&b, 0, &s.lamps), "灯り") || bad(G.d->CreateShaderResourceView(s.lamps.Get(), 0, &s.lampsV), "灯り")) return false;
  b = {}; b.ByteWidth = 16 * 3 * kMaxBones; b.BindFlags = D3D11_BIND_SHADER_RESOURCE; b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; b.StructureByteStride = 16;
  if (bad(G.d->CreateBuffer(&b, 0, &s.bones), "骨") || bad(G.d->CreateShaderResourceView(s.bones.Get(), 0, &s.bonesV), "骨")) return false;
  return true;
}

static void clearScene(Scene& s) {
  s.vfx.reset();
  s.resident.reset();
  s.waveArgs.Reset();
  s.history.reset();
  s.view={};
  s.flow = nullptr; s.flowV = nullptr; s.cells = s.particles = s.crest = s.sheet = s.capacity = 0;
  s.iceTree = nullptr;
  s.iceTreeRows = 0;
  s.bounceTree = nullptr;
  s.bounceObjects = nullptr;
  s.bounceShade.Reset();
  s.fullRiver=false;
  s.weather = nullptr; s.drops = 0; memset(s.ground, 0, sizeof(s.ground));
  s.item.clear(); s.mesh.clear(); s.mat.clear(); s.tex.clear(); s.lamp.clear();
  s.needsSolid = false;
  s.needsIce = false;
  s.iceGround = false;
  s.page = StaticPage{};
  s.skyV = nullptr; s.cubeV = nullptr; for (auto& r : s.cubeR) r = nullptr; s.cubeD = nullptr;
  memset(s.cubeM, 0, sizeof(s.cubeM)); s.cubeOld = false;
  memset(s.boneBuf, 0, sizeof(s.boneBuf)); memset(s.lastLVP, 0, sizeof(s.lastLVP));
  s.boneCount = -1;
  s.shadowValid = false;
}

static Scene* curScene() {
  auto it = G.scenes.find(G.activeSceneId);
  return it != G.scenes.end() ? it->second.get() : nullptr;
}

static bool target(RT& r, int w, int h, DXGI_FORMAT f, int samples,bool uav=false) {
  r = {}; r.w = w; r.h = h;
  D3D11_TEXTURE2D_DESC t{}; t.Width = w; t.Height = h; t.MipLevels = t.ArraySize = 1; t.Format = f; t.SampleDesc.Count = samples;
  // MSAA でも各サンプルを読み出せる形式にする。描画専用だと DX11 で
  // 遠景の輪郭が再描画ごとに変わり、11On12 とも差が出た（GR07）。
  t.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
  if(uav) t.BindFlags|=D3D11_BIND_UNORDERED_ACCESS;
  if (bad(G.d->CreateTexture2D(&t, 0, &r.t), "描画先を作れません") || bad(G.d->CreateRenderTargetView(r.t.Get(), 0, &r.r), "描画先を作れません")) return false;
  return samples > 1 || !bad(G.d->CreateShaderResourceView(r.t.Get(), 0, &r.s), "描画先を読めません");
}

// 全場面で共用。氷の周囲の不透明物だけを真上から毎回取り直す。
constexpr int iceSide = 1024;
static bool iceTargets() {
  if (G.offIceZ) return true;
  if (!target(G.offIce, iceSide, iceSide, DXGI_FORMAT_R16G16B16A16_FLOAT, 1)) return false;
  D3D11_TEXTURE2D_DESC t{};
  t.Width=t.Height=iceSide; t.MipLevels=t.ArraySize=t.SampleDesc.Count=1;
  t.Format=DXGI_FORMAT_R32_TYPELESS;
  t.BindFlags=D3D11_BIND_DEPTH_STENCIL|D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> z;
  D3D11_DEPTH_STENCIL_VIEW_DESC d{};
  d.Format=DXGI_FORMAT_D32_FLOAT; d.ViewDimension=D3D11_DSV_DIMENSION_TEXTURE2D;
  D3D11_SHADER_RESOURCE_VIEW_DESC v{};
  v.Format=DXGI_FORMAT_R32_FLOAT; v.ViewDimension=D3D11_SRV_DIMENSION_TEXTURE2D;
  v.Texture2D.MipLevels=1;
  return !bad(G.d->CreateTexture2D(&t,nullptr,&z),"氷の周囲") &&
         !bad(G.d->CreateDepthStencilView(z.Get(),&d,&G.offIceD),"氷の周囲の奥行き") &&
         !bad(G.d->CreateShaderResourceView(z.Get(),&v,&G.offIceZ),"氷の周囲の参照");
}

static bool buildRTSet(RTSet& rs, int w, int h, int ss) {
  rs = {};
  auto F = DXGI_FORMAT_R16G16B16A16_FLOAT; int W = w * ss, H = h * ss;
  if (!target(rs.ms, W, H, F, 4) || !target(rs.hdr, W, H, F, 1) || !target(rs.half, w, h, F, 1) ||
      !target(rs.out, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 1)) return false;
  D3D11_TEXTURE2D_DESC t{}; t.Width = W; t.Height = H; t.MipLevels = t.ArraySize = 1; t.Format = DXGI_FORMAT_R32_TYPELESS;
  t.SampleDesc.Count = 4; t.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
  D3D11_DEPTH_STENCIL_VIEW_DESC dd{}; dd.Format = DXGI_FORMAT_D32_FLOAT; dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DMS;
  D3D11_SHADER_RESOURCE_VIEW_DESC dr{}; dr.Format = DXGI_FORMAT_R32_FLOAT; dr.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMS;
  if (bad(G.d->CreateTexture2D(&t, 0, &rs.depth), "奥行きの面を作れません") ||
      bad(G.d->CreateDepthStencilView(rs.depth.Get(), &dd, &rs.dv), "奥行きの面を作れません") ||
      bad(G.d->CreateShaderResourceView(rs.depth.Get(), &dr, &rs.depthV), "奥行きの面を読めません")) return false;
  rs.w = w; rs.h = h; rs.ss = ss; rs.used = ++G.rtTick;
  return true;
}

static bool extras(RTSet& rs, bool mirror, bool lens, bool depth, bool gi, bool contact, bool bloom, bool read) {
  auto F = DXGI_FORMAT_R16G16B16A16_FLOAT;
  // 解像度ごとに初回に使う面だけを作る。効果を切り替えたときは不足分だけ補う。
  auto need = [&](RT& dst, DXGI_FORMAT fmt, int div=1) {
    if (dst.s) return true;
    RT temp;
    if (!target(temp, div==1 ? rs.w : rs.w/div+1, div==1 ? rs.h : rs.h/div+1, fmt, 1)) return false;
    dst=std::move(temp);
    return true;
  };
  if (depth && !need(rs.ld, DXGI_FORMAT_R32_FLOAT)) return false;
  if (gi && (!need(rs.g1,F) || !need(rs.g2,F))) return false;
  if (contact && (!need(rs.n1,DXGI_FORMAT_R16G16_FLOAT) || !need(rs.n2,DXGI_FORMAT_R16G16_FLOAT))) return false;
  if (bloom && (!need(rs.b1,F,4) || !need(rs.b2,F,4) || !need(rs.b3,F,16) || !need(rs.b4,F,16))) return false;
  if (read && !rs.stage) {
    D3D11_TEXTURE2D_DESC t{};
    rs.out.t->GetDesc(&t);
    t.BindFlags=0; t.Usage=D3D11_USAGE_STAGING; t.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
    if (bad(G.d->CreateTexture2D(&t, nullptr, &rs.stage), "読み出しの面を作れません")) return false;
  }
  if ((mirror || lens) && !rs.comp.t && !target(rs.comp, rs.w, rs.h, F, 1)) return false;
  if (lens && !rs.wide.t && !target(rs.wide, rs.w, rs.h, F, 1)) return false;
  if (mirror && !rs.info.t) {
    if (!target(rs.refl, rs.w, rs.h, F, 1)) return false;
    D3D11_TEXTURE2D_DESC t{}; t.Width = rs.ms.w; t.Height = rs.ms.h; t.MipLevels = t.ArraySize = 1; t.Format = DXGI_FORMAT_R10G10B10A2_UNORM; t.SampleDesc.Count = 4; t.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (bad(G.d->CreateTexture2D(&t, 0, &rs.info.t), "面の情報") || bad(G.d->CreateRenderTargetView(rs.info.t.Get(), 0, &rs.info.r), "面の情報") || bad(G.d->CreateShaderResourceView(rs.info.t.Get(), 0, &rs.infoV), "面の情報")) return false;
  }
  return true;
}

static uint64_t fnv1a(const void* data, size_t n, uint64_t h = 14695981039346656037ULL) {
  auto p = (const uint8_t*)data;
  for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

struct CacheHdr { uint32_t magic, ver; uint64_t hash; uint32_t size; };
static constexpr uint32_t kCacheMagic = 0x43534C48u; // 'HLSC'
static constexpr uint32_t kCacheVer = 1u;

static std::wstring cacheDir() {
  wchar_t tmp[MAX_PATH] = {};
  DWORD n = GetTempPathW(MAX_PATH, tmp);
  if (!n || n >= MAX_PATH) return L"";
  std::wstring d = std::wstring(tmp) + L"halo_shader_cache";
  CreateDirectoryW(d.c_str(), nullptr);
  return d;
}

static std::vector<uint8_t> readFileBytes(const std::wstring& path) {
  std::ifstream f(path.c_str(), std::ios::binary | std::ios::ate);
  if (!f) return {};
  auto sz = f.tellg();
  if (sz <= 0) return {};
  std::vector<uint8_t> buf((size_t)sz);
  f.seekg(0, std::ios::beg);
  if (!f.read((char*)buf.data(), sz)) return {};
  return buf;
}

static void writeCache(const std::wstring& path, uint64_t hash, const void* data, uint32_t size) {
  if (path.empty()) return;
  std::wstring tmp = path + L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
  std::ofstream f(tmp.c_str(), std::ios::binary | std::ios::trunc);
  if (!f) return;
  CacheHdr hdr{kCacheMagic, kCacheVer, hash, size};
  f.write((const char*)&hdr, sizeof(hdr));
  f.write((const char*)data, size);
  f.close();
  if (f) MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
  else DeleteFileW(tmp.c_str());
}

// 制作環境では一時フォルダが起動ごとに替わることがある。作品の配布先には作らない。
static std::wstring shaderStore(const std::wstring& shader) {
  const auto end = shader.find_last_of(L"/\\");
  if (end == std::wstring::npos) return {};
  auto dir = shader.substr(0, end) + L"\\..\\work\\cache";
  DWORD attrs = GetFileAttributesW(dir.c_str());
  if (attrs == INVALID_FILE_ATTRIBUTES || !(attrs & FILE_ATTRIBUTE_DIRECTORY)) return {};
  dir += L"\\shaders";
  if (!CreateDirectoryW(dir.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) return {};
  return dir;
}

static std::vector<uint8_t> loadOrCompile(const std::vector<uint8_t>& src, uint64_t srcHash, const std::wstring& cdir, const char* entry, const char* target, const std::wstring& store = {},
                                         bool* usedFast = nullptr, bool cacheOnly = false) {
  // PSMain だけは FXC の最適化に数十分かかる。既存の O3 は優先し、
  // 未作成なら同じ HLSL を診断と共通の設定で生成する。保存名には実際の設定を使う。
  const bool mainPS = !strcmp(entry, "PSMain");
  const bool diagnostic = mainPS && GetEnvironmentVariableW(L"HALO_DEBUG_SHADER", nullptr, 0);
  UINT flags = (diagnostic || cacheOnly) ? D3DCOMPILE_SKIP_OPTIMIZATION : D3DCOMPILE_OPTIMIZATION_LEVEL3;
  const uint64_t base = fnv1a(target, strlen(target), fnv1a(entry, strlen(entry), srcHash));
  uint64_t key;
  std::wstring cpath, saved;
  for (;;) {
    if (usedFast) *usedFast = flags == D3DCOMPILE_SKIP_OPTIMIZATION;
    key = fnv1a(&flags, sizeof(flags), base);
    wchar_t fname[64]; swprintf_s(fname, L"\\%016llx.cso", (unsigned long long)key);
    cpath = cdir.empty() ? L"" : cdir + fname;
    saved = store.empty() ? L"" : store + fname;
    for (const auto& path : {cpath, saved}) {
      // 単体ゲームの収集器は開こうとしたファイルも記録する。無い候補は開かない。
      if (path.empty() || GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES) continue;
      auto raw = readFileBytes(path);
      if (raw.size() < sizeof(CacheHdr)) continue;
      CacheHdr hdr{}; memcpy(&hdr, raw.data(), sizeof(hdr));
      if (hdr.magic == kCacheMagic && hdr.ver == kCacheVer && hdr.hash == key &&
          hdr.size > 0 && raw.size() == sizeof(CacheHdr) + hdr.size) {
        return std::vector<uint8_t>(raw.begin() + sizeof(CacheHdr), raw.end());
      }
    }
    if (cacheOnly) return {};
    if (!mainPS || flags == D3DCOMPILE_SKIP_OPTIMIZATION) break;
    wchar_t force[2]{};
    if (GetEnvironmentVariableW(L"HALO_SHADER_O3", force, 2) == 1 && force[0] == L'1') break;
    flags = D3DCOMPILE_SKIP_OPTIMIZATION;
  }
  ComPtr<ID3DBlob> b, m;
  HRESULT h = D3DCompile(src.data(), src.size(), "shaders.hlsl", nullptr, nullptr, entry, target, flags, 0, &b, &m);
  if (FAILED(h)) {
    g_err = std::string(entry) + ": " + (m ? (char*)m->GetBufferPointer() : "シェーダーを作れません");
    return {};
  }
  auto p = (const uint8_t*)b->GetBufferPointer();
  uint32_t sz = (uint32_t)b->GetBufferSize();
  writeCache(cpath, key, p, sz);
  writeCache(saved, key, p, sz);
  return std::vector<uint8_t>(p, p + sz);
}

#include "halo_dx12.inl"
static bool createHardwareDevice(D3D_FEATURE_LEVEL level) {
  ComPtr<IDXGIFactory1> fac;
  ComPtr<IDXGIAdapter1> best;
  SIZE_T bestMem = 0;
  if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) {
    for (UINT i = 0; ; i++) {
      ComPtr<IDXGIAdapter1> ad;
      if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
      DXGI_ADAPTER_DESC1 desc{};
      if (FAILED(ad->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
      if (desc.DedicatedVideoMemory > bestMem || !best) { bestMem = desc.DedicatedVideoMemory; best = ad; }
    }
  }
  if(dx12.request && dx12.open(best.Get(),level)) return true;
  if (best && SUCCEEDED(D3D11CreateDevice(best.Get(), D3D_DRIVER_TYPE_UNKNOWN, 0, 0, &level, 1, D3D11_SDK_VERSION, &G.d, 0, &G.c))) return true;
  return !bad(D3D11CreateDevice(0, D3D_DRIVER_TYPE_HARDWARE, 0, 0, &level, 1, D3D11_SDK_VERSION, &G.d, 0, &G.c), "GPUを使えません");
}

API int hr_size(int w, int h, int ss) {
  if (w < 16 || h < 16 || ss < 1 || ss > 8 || (long long)w * ss > 16384 || (long long)h * ss > 16384) { g_err = "大きさが範囲外です"; return 0; }
  for (int i = 0; i < (int)G.rtCache.size(); i++) {
    if (G.rtCache[i].w == w && G.rtCache[i].h == h && G.rtCache[i].ss == ss) {
      G.rtIdx = i; G.rtCache[i].used = ++G.rtTick; return 1;
    }
  }
  int slot = -1;
  if ((int)G.rtCache.size() < kMaxRTCache) { G.rtCache.emplace_back(); slot = (int)G.rtCache.size() - 1; }
  else {
    slot = 0;
    for (int i = 1; i < (int)G.rtCache.size(); i++) if (G.rtCache[i].used < G.rtCache[slot].used) slot = i;
  }
  if (!buildRTSet(G.rtCache[slot], w, h, ss)) { G.rtCache[slot] = {}; G.rtIdx = -1; return 0; }
  G.rtIdx = slot;
  return 1;
}

API int hr_scene_new() {
  if (!G.d) { g_err = "描画が初期化されていません"; return -1; }
  auto s = std::make_unique<Scene>();
  if (!initSceneBuffers(*s)) return -1;
  int id = G.nextSceneId++;
  G.scenes.emplace(id, std::move(s));
  G.activeSceneId = id;
  return id;
}

API int hr_scene_bind(int id) {
  if (!G.d) { g_err = "描画が初期化されていません"; return 0; }
  if (G.scenes.find(id) == G.scenes.end()) { g_err = "指定されたシーンが見つかりません"; return 0; }
  G.activeSceneId = id;
  return 1;
}

API int hr_scene_free(int id) {
  if (id == 0) {
    auto it = G.scenes.find(0);
    if (it != G.scenes.end()) { clearScene(*it->second); if (G.lastShadowScene == 0) G.lastShadowScene = -1; }
    return 1;
  }
  auto it = G.scenes.find(id);
  if (it == G.scenes.end()) return 0;
  G.scenes.erase(it);
  if (G.activeSceneId == id) G.activeSceneId = 0;
  if (G.lastShadowScene == id) G.lastShadowScene = -1;
  return 1;
}

API int hr_open(const wchar_t* shader) {
  if (G.d) {
    if (G.scenes.find(0) == G.scenes.end()) {
      auto s = std::make_unique<Scene>();
      if (!initSceneBuffers(*s)) return 0;
      G.scenes.emplace(0, std::move(s));
    }
    return 1;
  }
  G = {};
  if (!shader || !createHardwareDevice(D3D_FEATURE_LEVEL_11_0)) { if (g_err.empty()) g_err = "シェーダーの指定が不正です"; return 0; }
  auto src = readFileBytes(shader);
  if (src.empty()) { g_err = "シェーダーを読めません"; return 0; }
  uint64_t srcHash = fnv1a(src.data(), src.size());
  std::wstring cdir = cacheDir(), store = shaderStore(shader);
  auto vs = [&](const char* e, ComPtr<ID3D11VertexShader>& s, std::vector<uint8_t>* keep = nullptr) {
    auto b = loadOrCompile(src, srcHash, cdir, e, "vs_5_0", store); if (b.empty()) return false;
    if (bad(G.d->CreateVertexShader(b.data(), b.size(), 0, &s), e)) return false;
    if (keep) *keep = std::move(b);
    return true;
  };
  // 水面を調整しても、人物・影・氷のコンパイル済みデータは再利用する。
  std::wstring mainPath(shader);
  auto wave = readFileBytes(mainPath.substr(0,mainPath.find_last_of(L"/\\")+1)+L"wave_surface.hlsl");
  if(!wave.empty()){
    auto start=wave.size()>=3 && wave[0]==0xef && wave[1]==0xbb && wave[2]==0xbf ? 3 : 0;
    auto combined=src;
    combined.push_back('\n');
    combined.insert(combined.end(),wave.begin()+start,wave.end());
    wave.swap(combined);
  }
  auto post=readFileBytes(mainPath.substr(0,mainPath.find_last_of(L"/\\")+1)+L"lighting_post.hlsl");
  if(!post.empty()){
    auto all=src; all.push_back('\n'); all.insert(all.end(),post.begin(),post.end()); post.swap(all);
  }
  bool fastMain = false;
  auto ps = [&](const char* e, ComPtr<ID3D11PixelShader>& s) {
    if(!post.empty() && (!strcmp(e,"PSDepth") || !strcmp(e,"PSIndirect") || !strcmp(e,"PSLens") || !strcmp(e,"PSCompose") || !strcmp(e,"PSReflect") || !strcmp(e,"PSBlurX") || !strcmp(e,"PSBlurY") || !strcmp(e,"PSNear") || !strcmp(e,"PSOptics") || !strcmp(e,"PSLinear"))){
      std::string entry=e;
      if(entry!="PSOptics" && entry!="PSLinear" && entry!="PSIndirect")entry+="LT";
      auto b=loadOrCompile(post,fnv1a(post.data(),post.size()),cdir,entry.c_str(),"ps_5_0",store);
      return !b.empty() && !bad(G.d->CreatePixelShader(b.data(),b.size(),0,&s),e);
    }
    if(!strcmp(e,"PSBounce")){
      auto add=readFileBytes(mainPath.substr(0,mainPath.find_last_of(L"/\\")+1)+L"moving_bounce.hlsl");
      if(!add.empty()){
        auto all=src;
        all.push_back('\n');
        all.insert(all.end(),add.begin(),add.end());
        if(std::string(add.begin(),add.end()).find("float4 PSRelay(")!=std::string::npos){
          auto relay=loadOrCompile(all,fnv1a(all.data(),all.size()),cdir,"PSRelay","ps_5_0",store);
          if(relay.empty() || bad(G.d->CreatePixelShader(relay.data(),relay.size(),0,&G.psRelay),"PSRelay"))return false;
        }
        auto b=loadOrCompile(all,fnv1a(all.data(),all.size()),cdir,"PSMovingBounce","ps_5_0",store);
        return !b.empty()&&!bad(G.d->CreatePixelShader(b.data(),b.size(),0,&s),e);
      }
    }
    bool water=!wave.empty() && (!strcmp(e,"PSFlow") || !strcmp(e,"PSCrest"));
    auto b = water ? loadOrCompile(wave,fnv1a(wave.data(),wave.size()),cdir,e,"ps_5_0",store)
                   : loadOrCompile(src, srcHash, cdir, e, "ps_5_0",store, !strcmp(e,"PSMain") ? &fastMain : nullptr);
    return !b.empty() && !bad(G.d->CreatePixelShader(b.data(), b.size(), 0, &s), e);
  };
  std::vector<uint8_t> k;
  if (!vs("VSMain", G.vsMain, &k) || !vs("VSInk", G.vsInk) || !vs("VSShadow0", G.vsS0) || !vs("VSShadow1", G.vsS1) || !vs("VSShadowL", G.vsSL) || !vs("VSQuad", G.vsQuad) ||
      !vs("VSShadowMask", G.vsShadowMask) || !ps("PSShadowMask", G.psShadowMask) ||
      !ps("PSMain", G.psMain) || !ps("PSInk", G.psInk) || !ps("PSSky", G.psSky) || !ps("PSDown", G.psDown) ||
      (!post.empty() && (!ps("PSIndirect",G.psIndirect) || !ps("PSOptics",G.psOptics) || !ps("PSLinear",G.psLinear))) || !ps("PSBright", G.psBright) || !ps("PSBlurX", G.psBX) || !ps("PSBlurY", G.psBY) || !ps("PSFinal", G.psFinal) ||
      !ps("PSDepth", G.psDepth) || !ps("PSNear", G.psNear) || !ps("PSSoftX", G.psSX) || !ps("PSSoftY", G.psSY) ||
      !ps("PSBounce", G.psBounce) || !ps("PSGiX", G.psGX) || !ps("PSGiY", G.psGY) || !ps("PSReflect", G.psReflect) || !ps("PSCompose", G.psCompose) || !ps("PSLens", G.psLens)) return 0;
  auto f3 = DXGI_FORMAT_R32G32B32_FLOAT, f4 = DXGI_FORMAT_R32G32B32A32_FLOAT; auto V = D3D11_INPUT_PER_VERTEX_DATA;
  D3D11_INPUT_ELEMENT_DESC e[] = {
    {"POSITION",0,f3,0,0,V,0},{"NORMAL",0,f3,0,12,V,0},{"SNORMAL",0,f3,0,24,V,0},
    {"TEXCOORD",0,DXGI_FORMAT_R32G32_FLOAT,0,36,V,0},{"COLOR",0,f4,0,44,V,0},
    {"INK",0,DXGI_FORMAT_R32_FLOAT,0,60,V,0},{"WEIGHTS",0,f4,0,64,V,0},{"JOINTS",0,DXGI_FORMAT_R8G8B8A8_UINT,0,80,V,0}
  };
  if (bad(G.d->CreateInputLayout(e, 8, k.data(), k.size(), &G.il), "頂点の並び")) return 0;
  // 共通版の初回使用で写実の分岐までドライバーが準備するのを避ける。
  // O3は従来通り優先。専用版が欠落・不一致・作成失敗でも共通版で描ける。
  if (fastMain) {
    auto optional = [&](const char* entry, ComPtr<ID3D11PixelShader>& shader) {
      auto b = loadOrCompile(src,srcHash,cdir,entry,"ps_5_0",store,nullptr,true);
      if (!b.empty()) G.d->CreatePixelShader(b.data(),b.size(),nullptr,&shader);
    };
    optional("PSMainToon",G.psToon);
    optional("PSMainClay",G.psClay);
    // 再現性のため共通版とビット単位でそろえる場合は HALO_REAL_COMMON=1。
    wchar_t common[2]{};
    if (GetEnvironmentVariableW(L"HALO_REAL_COMMON",common,2)!=1 || common[0]!=L'1') {
      optional("PSMainNoSolid",G.psNoSolid);
      optional("PSMainNoIce",G.psNoIce);
      optional("PSMainIcePlain",G.psIcePlain);
    }
  }
  if (!vs("VSTuft", G.vsTuft, &k) || !ps("PSTuft", G.psTuft)) return 0;
  if (!ps("PSBake", G.psBake)) return 0;
  if (!vs("VSDrop", G.vsDrop) || !ps("PSDrop", G.psDrop)) return 0;
  if (!vs("VSFlow",G.vsFlow) || !ps("PSFlow",G.psFlow) || !ps("PSIceDepth",G.psIceDepth)) return 0;
  if (!vs("VSCrest",G.vsCrest) || !ps("PSCrest",G.psCrest)) return 0;
  if (!vs("VSSheet",G.vsSheet)) return 0;
  auto I = D3D11_INPUT_PER_INSTANCE_DATA;
  const char* passes[] = {"VSGrove","VSGroveInk","VSGrove0","VSGrove1","VSGroveL"};
  D3D11_INPUT_ELEMENT_DESC trees{"PLACE",0,DXGI_FORMAT_R32_UINT,0,0,I,1};
  std::vector<uint8_t> gs;
  for (int j=0; j<5; ++j) if (!vs(passes[j],G.vsGrove[j],j ? nullptr : &gs)) return 0;
  if (bad(G.d->CreateInputLayout(&trees,1,gs.data(),gs.size(),&G.groveLayout),"木と岩の配置")) return 0;
  D3D11_INPUT_ELEMENT_DESC grass = {"INSTANCE",0,DXGI_FORMAT_R32_UINT,1,0,I,1};
  if (bad(G.d->CreateInputLayout(&grass, 1, k.data(), k.size(), &G.tuftLayout), "草の配置")) return 0;
  D3D11_BUFFER_DESC b{}; b.ByteWidth = 192 * 4; b.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  if (bad(G.d->CreateBuffer(&b, 0, &G.frame), "定数")) return 0;
  b.ByteWidth = 64; if (bad(G.d->CreateBuffer(&b, 0, &G.pass), "定数")) return 0;
  {
    D3D11_TEXTURE2D_DESC t{}; t.Width = t.Height = kLampSize; t.MipLevels = 1; t.ArraySize = kLampShadows; t.Format = DXGI_FORMAT_R32_TYPELESS; t.SampleDesc.Count = 1; t.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    D3D11_SHADER_RESOURCE_VIEW_DESC r{}; r.Format = DXGI_FORMAT_R32_FLOAT; r.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY; r.Texture2DArray.MipLevels = 1; r.Texture2DArray.ArraySize = kLampShadows;
    if (bad(G.d->CreateTexture2D(&t, 0, &G.ls), "灯りの影") || bad(G.d->CreateShaderResourceView(G.ls.Get(), &r, &G.lsV), "灯りの影")) return 0;
    for (UINT k = 0; k < kLampShadows; k++) { D3D11_DEPTH_STENCIL_VIEW_DESC q{}; q.Format = DXGI_FORMAT_D32_FLOAT; q.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY; q.Texture2DArray.FirstArraySlice = k; q.Texture2DArray.ArraySize = 1; if (bad(G.d->CreateDepthStencilView(G.ls.Get(), &q, &G.ld[k]), "灯りの影")) return 0; }
  }
  {
    auto def = std::make_unique<Scene>();
    if (!initSceneBuffers(*def)) return 0;
    G.scenes.emplace(0, std::move(def));
    G.activeSceneId = 0;
    G.lastShadowScene = -1;
  }
  for (int i = 0; i < 2; i++) {
    D3D11_TEXTURE2D_DESC t{}; t.Width = t.Height = 4096; t.MipLevels = t.ArraySize = 1; t.Format = DXGI_FORMAT_R32_TYPELESS; t.SampleDesc.Count = 1;
    t.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    D3D11_DEPTH_STENCIL_VIEW_DESC dd{}; dd.Format = DXGI_FORMAT_D32_FLOAT; dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    D3D11_SHADER_RESOURCE_VIEW_DESC sr{}; sr.Format = DXGI_FORMAT_R32_FLOAT; sr.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; sr.Texture2D.MipLevels = 1;
    if (bad(G.d->CreateTexture2D(&t, 0, &G.sh[i]), "影") || bad(G.d->CreateDepthStencilView(G.sh[i].Get(), &dd, &G.sd[i]), "影") ||
        bad(G.d->CreateShaderResourceView(G.sh[i].Get(), &sr, &G.sv[i]), "影")) return 0;
  }
  D3D11_SAMPLER_DESC s{}; s.Filter = D3D11_FILTER_ANISOTROPIC; s.MaxAnisotropy = 8; s.AddressU = s.AddressV = s.AddressW = D3D11_TEXTURE_ADDRESS_WRAP; s.MaxLOD = 1e9f;
  if (bad(G.d->CreateSamplerState(&s, &G.s0), "サンプラ")) return 0;
  s.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR; s.AddressU = s.AddressV = s.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  if (bad(G.d->CreateSamplerState(&s, &G.s2), "サンプラ")) return 0;
  s.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT; s.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
  if (bad(G.d->CreateSamplerState(&s, &G.s1), "サンプラ")) return 0;
  D3D11_RASTERIZER_DESC r{}; r.FillMode = D3D11_FILL_SOLID; r.CullMode = D3D11_CULL_NONE; r.FrontCounterClockwise = TRUE; r.DepthClipEnable = TRUE; r.MultisampleEnable = TRUE;
  if (bad(G.d->CreateRasterizerState(&r, &G.rNone), "ラスタライザ")) return 0;
  r.CullMode = D3D11_CULL_BACK; if (bad(G.d->CreateRasterizerState(&r, &G.rBack), "ラスタライザ")) return 0;
  r.CullMode = D3D11_CULL_FRONT; if (bad(G.d->CreateRasterizerState(&r, &G.rFront), "ラスタライザ")) return 0;
  r.CullMode = D3D11_CULL_NONE; r.DepthClipEnable = FALSE; r.SlopeScaledDepthBias = 1.5f;
  if (bad(G.d->CreateRasterizerState(&r, &G.rShadow), "ラスタライザ")) return 0;
  r.DepthClipEnable = TRUE; r.SlopeScaledDepthBias = 2.f; if (bad(G.d->CreateRasterizerState(&r, &G.rLamp), "ラスタライザ")) return 0;
  D3D11_DEPTH_STENCIL_DESC z{}; z.DepthEnable = TRUE; z.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL; z.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
  if (bad(G.d->CreateDepthStencilState(&z, &G.dOn), "深度状態")) return 0;
  z.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO; if (bad(G.d->CreateDepthStencilState(&z, &G.dRead), "深度状態")) return 0;
  z.DepthEnable = FALSE; if (bad(G.d->CreateDepthStencilState(&z, &G.dOff), "深度状態")) return 0;
  D3D11_BLEND_DESC q{}; auto& a = q.RenderTarget[0]; a.BlendEnable = TRUE; a.SrcBlend = D3D11_BLEND_SRC_ALPHA; a.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
  a.BlendOp = a.BlendOpAlpha = D3D11_BLEND_OP_ADD; a.SrcBlendAlpha = D3D11_BLEND_ZERO; a.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA; a.RenderTargetWriteMask = 15;
  if (bad(G.d->CreateBlendState(&q, &G.blend), "ブレンド状態")) return 0;
  return 1;
}

API int hr_texture(int w, int h, const uint8_t* px, int color) {   // color：1 色（sRGB）、0 法線や粗さ（そのままの値）
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return -1; }
  D3D11_TEXTURE2D_DESC t{}; t.Width = w; t.Height = h; t.ArraySize = 1; t.Format = color ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM; t.SampleDesc.Count = 1;
  t.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET; t.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
  ComPtr<ID3D11Texture2D> x; ComPtr<ID3D11ShaderResourceView> v;
  if (bad(G.d->CreateTexture2D(&t, 0, &x), "画像") || bad(G.d->CreateShaderResourceView(x.Get(), 0, &v), "画像")) return -1;
  G.c->UpdateSubresource(x.Get(), 0, 0, px, w * 4, 0); G.c->GenerateMips(v.Get()); sp->tex.push_back(v); return (int)sp->tex.size() - 1;
}

API int hr_sky(int w, int h, const float* px) {   // 計算した空。null で外す
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return 0; }
  sp->skyV = nullptr; if (!px) return 1;
  D3D11_TEXTURE2D_DESC t{}; t.Width = w; t.Height = h; t.ArraySize = 1; t.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; t.SampleDesc.Count = 1; t.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET; t.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
  ComPtr<ID3D11Texture2D> x; if (bad(G.d->CreateTexture2D(&t, 0, &x), "空") || bad(G.d->CreateShaderResourceView(x.Get(), 0, &sp->skyV), "空")) return 0;
  G.c->UpdateSubresource(x.Get(), 0, 0, px, w * 16, 0); G.c->GenerateMips(sp->skyV.Get()); return 1;
}

static constexpr int kCube = 256;
// LT05 制作時に積分済みのHDRを大きい段から6面ずつ読む。
// LT16 読込時だけ全室を登録。絵の内側の点ごとに部屋を選ぶ。
API int hr_rooms(int count,const float* boxes,const uint16_t* const* maps) {
  auto s=curScene(); if(!s || count<0 || count>8) return 0;
  if(!count){ s->rooms.Reset(); s->roomInfo.Reset(); return 1; }
  if(!maps || !boxes)return 0;
  D3D11_TEXTURE2D_DESC d{};
  d.Width=d.Height=kCube; d.ArraySize=count*6; d.MipLevels=9;
  d.Format=DXGI_FORMAT_R16G16B16A16_FLOAT; d.SampleDesc.Count=1;
  d.BindFlags=D3D11_BIND_SHADER_RESOURCE; d.MiscFlags=D3D11_RESOURCE_MISC_TEXTURECUBE;
  D3D11_SUBRESOURCE_DATA init[54*8]{};
  for(int room=0;room<count;++room){
    auto data=maps[room]; if(!data)return 0;
    for(UINT m=0;m<9;++m) for(UINT i=0;i<6;++i){
      UINT n=kCube>>m;
      init[room*54+i*9+m]={data,n*8,0}; data+=4*n*n;
    }
  }
  D3D11_SHADER_RESOURCE_VIEW_DESC v{};
  v.Format=d.Format; v.ViewDimension=D3D11_SRV_DIMENSION_TEXTURECUBEARRAY;
  v.TextureCubeArray.MipLevels=9; v.TextureCubeArray.NumCubes=count;
  D3D11_BUFFER_DESC b{}; b.ByteWidth=16*17; b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
  float params[68]={float(count)}; memcpy(params+4,boxes,count*8*sizeof(float));
  D3D11_SUBRESOURCE_DATA values{params};
  ComPtr<ID3D11Texture2D> tex;
  ComPtr<ID3D11ShaderResourceView> srv;
  ComPtr<ID3D11Buffer> info;
  if(bad(G.d->CreateTexture2D(&d,init,&tex),"部屋の反射") ||
     bad(G.d->CreateShaderResourceView(tex.Get(),&v,&srv),"反射プローブ") ||
     bad(G.d->CreateBuffer(&b,&values,&info),"反射の領域"))return 0;
  s->rooms=srv; s->roomInfo=info;
  return 1;
}

API int hr_environment(const uint16_t* data,int pixels) {
  auto s=curScene(); if(!s) return 0;
  if(!data){ s->environment.Reset(); return 1; }
  D3D11_TEXTURE2D_DESC d{};
  d.Width=d.Height=kCube; d.ArraySize=6; d.MipLevels=9;
  d.Format=DXGI_FORMAT_R16G16B16A16_FLOAT; d.SampleDesc.Count=1;
  d.BindFlags=D3D11_BIND_SHADER_RESOURCE; d.MiscFlags=D3D11_RESOURCE_MISC_TEXTURECUBE;
  D3D11_SUBRESOURCE_DATA init[54]{};
  for(UINT m=0;m<9;++m) for(UINT i=0;i<6;++i){
    UINT n=kCube>>m;
    if(pixels<int(n*n)) return 0;
    init[i*9+m]={data,n*8,0}; data+=4*n*n; pixels-=n*n;
  }
  ComPtr<ID3D11Texture2D> tex;
  ComPtr<ID3D11ShaderResourceView> srv;
  if(pixels || bad(G.d->CreateTexture2D(&d,init,&tex),"HDR環境光") ||
     bad(G.d->CreateShaderResourceView(tex.Get(),nullptr,&srv),"環境マップ"))return 0;
  s->environment=srv;
  return 1;
}
// 周りの景色を写す6面の行列（面ごとに VP・その逆）と場所。次の hr_render で写す
API int hr_probe(const float* m, const float* at) {
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return 0; }
  if (!sp->cubeV) {
    D3D11_TEXTURE2D_DESC t{}; t.Width = t.Height = kCube; t.ArraySize = 6; t.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; t.SampleDesc.Count = 1; t.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET; t.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS | D3D11_RESOURCE_MISC_TEXTURECUBE; ComPtr<ID3D11Texture2D> x, z;
    if (bad(G.d->CreateTexture2D(&t, 0, &x), "周りの景色") || bad(G.d->CreateShaderResourceView(x.Get(), 0, &sp->cubeV), "周りの景色")) return 0;
    for (UINT k = 0; k < 6; k++) { D3D11_RENDER_TARGET_VIEW_DESC r{}; r.Format = t.Format; r.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY; r.Texture2DArray.FirstArraySlice = k; r.Texture2DArray.ArraySize = 1; if (bad(G.d->CreateRenderTargetView(x.Get(), &r, &sp->cubeR[k]), "周りの景色")) return 0; }
    t.ArraySize = t.MipLevels = 1; t.Format = DXGI_FORMAT_D32_FLOAT; t.BindFlags = D3D11_BIND_DEPTH_STENCIL; t.MiscFlags = 0; if (bad(G.d->CreateTexture2D(&t, 0, &z), "周りの景色") || bad(G.d->CreateDepthStencilView(z.Get(), 0, &sp->cubeD), "周りの景色")) return 0;
  }
  memcpy(sp->cubeM, m, 192 * 4); memcpy(sp->cubeM + 192, at, 12); sp->cubeOld = true; return 1;
}

// 動く物体の投影面積、位置、拡散色。画面外に出ても環境の遮蔽と照り返しを保持する。
API int hr_bounce_regions(int n,const float* records,int trees,const float* transforms) {
  auto s=curScene();
  if(!s||n<0||n>48||(n&&!records)||trees<0||trees>17||
     (trees>1&&!transforms)||(trees&&!s->bounceTree))return 0;
  if(!n){s->bounceObjects.Reset();return 1;}
  float data[4+48*8+16*12]={float(n),float(trees)};
  memcpy(data+4,records,n*8*sizeof(float));
  if(trees>1)memcpy(data+4+48*8,transforms,(trees-1)*12*sizeof(float));
  if(!s->bounceObjects){
    D3D11_BUFFER_DESC b{}; b.ByteWidth=sizeof(data); b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
    if(bad(G.d->CreateBuffer(&b,nullptr,&s->bounceObjects),"間接光"))return 0;
  }
  G.c->UpdateSubresource(s->bounceObjects.Get(),0,nullptr,data,0,0);
  return 1;
}
API int hr_bounce_objects(int n,const float* records) {
  return hr_bounce_regions(n,records,0,nullptr);
}
API void hr_river_full(int full) {
  if(auto s=curScene())s->fullRiver=full!=0;
}
// b7: 骨に沿うカプセルと葉の集まり。動かない場面の探索表は触らない。
API int hr_bounce_masks(int body,int leaves,const float* records,const unsigned* masks) {
  auto s=curScene();
  if(!s||body<0||body>96||leaves<0||leaves>64||body+leaves>96)return 0;
  if(!body&&!leaves){s->bounceShade.Reset();return 1;}
  if(!records)return 0;
  float data[4+96*12+96*8]={float(body),float(body+leaves),masks?1.f:0.f};
  if(masks)memcpy(data+4+96*12,masks,body*8*sizeof(unsigned));
  memcpy(data+4,records,(body+leaves)*12*sizeof(float));
  if(!s->bounceShade){
    D3D11_BUFFER_DESC b{};b.ByteWidth=sizeof(data);b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
    if(bad(G.d->CreateBuffer(&b,nullptr,&s->bounceShade),"動く遮蔽物"))return 0;
  }
  G.c->UpdateSubresource(s->bounceShade.Get(),0,nullptr,data,0,0);
  return 1;
}
API int hr_bounce_shade(int body,int leaves,const float* records) {
  return hr_bounce_masks(body,leaves,records,nullptr);
}
// b5 は場面単位。旧版のフレーム定数とランプの配列は変更しない。
API int hr_capture_linear(int on){
  auto s=curScene(); if(!s || (on && !G.psLinear))return 0;
  s->capture=on!=0;
  s->linearW=s->linearH=0;
  if(!on) s->linearCopy.Reset();
  return 1;
}
API int hr_read_linear(int w,int h,uint16_t* dst){
  auto s=curScene(); if(!s || !dst || !s->linearCopy || w!=s->linearW || h!=s->linearH)return 0;
  D3D11_MAPPED_SUBRESOURCE m{};
  if(bad(G.c->Map(s->linearCopy.Get(),0,D3D11_MAP_READ,0,&m),"線形HDR読込"))return 0;
  for(int i=0;i<h;i++) memcpy(dst+i*w*4,(const uint8_t*)m.pData+i*m.RowPitch,w*8);
  G.c->Unmap(s->linearCopy.Get(),0);
  return 1;
}
API int hr_ao_shader(const void* data,int bytes){
  if(!data||bytes<=0)return 0;
  if(G.aoCS)return 1;
  return !bad(G.d->CreateComputeShader(data,bytes,nullptr,&G.aoCS),"XeGTAO");
}

API int hr_caustic(const float* values){
  auto s=curScene(); if(!s)return 0;
  if(!values){s->causticV.Reset();s->caustic.Reset();return 1;}
  if(!s->causticV){
    D3D11_TEXTURE2D_DESC d{};
    d.Width=d.Height=256; d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
    d.Format=DXGI_FORMAT_R32_FLOAT; d.BindFlags=D3D11_BIND_SHADER_RESOURCE;
    if(bad(G.d->CreateTexture2D(&d,nullptr,&s->caustic),"集光面") ||
       bad(G.d->CreateShaderResourceView(s->caustic.Get(),nullptr,&s->causticV),"集光面"))return 0;
  }
  G.c->UpdateSubresource(s->caustic.Get(),0,nullptr,values,256*4,0);
  return 1;
}
API int hr_finish(int id,const float* values){
  auto s=curScene(); if(!s || id<0 || id>=int(s->mat.size()) || !values)return 0;
  D3D11_BUFFER_DESC b{}; b.ByteWidth=64; b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
  D3D11_SUBRESOURCE_DATA init{values};
  return !bad(G.d->CreateBuffer(&b,&init,s->mat[id].finish.ReleaseAndGetAddressOf()),"光学材質");
}
API int hr_lighting2(const float* data,const float* lut) {
  auto s=curScene(); if(!s) return 0;
  s->bounces=1;
  memset(s->plane,0,sizeof(s->plane));
  s->useLighting=s->rim=s->emissionMask=s->useAO=s->optics=false;
  if(!data) return 1;
  if(!G.psOptics){g_err="lighting_post.hlsl をDLLと同じ版にしてください";return 0;}
  if(!s->lighting){
    D3D11_BUFFER_DESC d{}; d.ByteWidth=2048*16; d.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
    if(bad(G.d->CreateBuffer(&d,nullptr,&s->lighting),"照明定数")) return 0;
  }
  if(lut) for(int i=0;i<2;i++) if(!s->ltc[i]){
    D3D11_TEXTURE2D_DESC d{}; d.Width=d.Height=64; d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
    d.Format=DXGI_FORMAT_R32G32B32A32_FLOAT; d.BindFlags=D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init{lut+i*64*64*4,64*16,0};
    ComPtr<ID3D11Texture2D> texture;
    if(bad(G.d->CreateTexture2D(&d,&init,&texture),"面光源の表") ||
       bad(G.d->CreateShaderResourceView(texture.Get(),nullptr,&s->ltc[i]),"面光源の参照")) return 0;
  }
  G.c->UpdateSubresource(s->lighting.Get(),0,nullptr,data,0,0);
  memcpy(s->plane,data+53,3*sizeof(float)); s->plane[3]=data[7];
  if(data[2200]>=2 && data[2200]<=5)s->bounces=int(data[2200]);
  s->useAO=data[49]!=0;
  s->optics=data[52]>0 || data[56]>0;
  s->useLighting=true; s->rim=data[0]!=0; s->emissionMask=data[2]!=0;
  return 1;
}

API int hr_lighting(const float* data,const float* lut){
  if(!data)return hr_lighting2(nullptr,nullptr);
  float a[2048*4]={}; memcpy(a,data,288*16);
  return hr_lighting2(a,lut);
}
API int hr_lamps(int n, const Lamp* p) {
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return 0; }
  if (n < 0 || n > kLamps) { g_err = "灯りは128個までです"; return 0; }
  if ((size_t)n != sp->lamp.size() || (n && memcmp(sp->lamp.data(), p, n * sizeof(Lamp)))) { sp->lamp.assign(p, p + n); sp->shadowValid = false; }
  Lamp all[kLamps] = {}; if (n) memcpy(all, p, n * sizeof(Lamp)); G.c->UpdateSubresource(sp->lamps.Get(), 0, 0, all, 0, 0); return 1;
}

API int hr_material(const float* p, int tex, int nrm, int orm) {
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return -1; }
  D3D11_BUFFER_DESC b{}; b.ByteWidth = 160; b.BindFlags = D3D11_BIND_CONSTANT_BUFFER; D3D11_SUBRESOURCE_DATA s{p};
  Matl m; m.tex = tex; m.nrm = nrm; m.orm = orm;
  memcpy(m.constants, p, sizeof(m.constants));
  // 同じ定数で別の部品を続けて登録する場合。光学設定や画像の番号は個別のまま。
  for (size_t n=0; n<std::min<size_t>(sp->mat.size(),8); ++n) {
    auto& prev = sp->mat[sp->mat.size()-1-n];
    if (!memcmp(prev.constants,p,sizeof(m.constants))) { m.cb = prev.cb; break; }
  }
  if (!m.cb && bad(G.d->CreateBuffer(&b, &s, &m.cb), "材質")) return -1;
  m.alpha = p[22];
  m.cutout = p[20] == 3.f && tex >= 0;  // p2.x。髪・髪飾り・裾の抜き
  // p3.x。登録済みの材質から、次の写実描画に必要な分岐を決める。
  if (!(p[32]>=0 && p[32]<12)) sp->needsSolid = true;
  // 地層・雪は20・21。氷（22）や未定義の材質は透過を含む共通版で描く。
  if (!(p[32]>=0 && p[32]<22)) sp->needsIce = true;
  if (p[32]==22 && p[38]<0) sp->iceGround = true;
  sp->mat.push_back(m); return (int)sp->mat.size() - 1;
}

// 2枚の浮動小数点画像を帯ごとに読み戻す。大判でもGPUの一時領域を抑える。
API int hr_bake(int mat, int size, float span, float depth, int plane, float* color, float* normal) {
  Scene* sp = curScene();
  if (!sp || mat < 0 || mat >= (int)sp->mat.size() || !color || !normal ||
      size < 32 || size > 4096 || !(span > 0) || plane < 0 || plane > 2) {
    g_err = "ベイクの材質または出力指定が不正です"; return 0;
  }
  int band = std::min(size, 256);
  RT a, b;
  if (!target(a,size,band,DXGI_FORMAT_R32G32B32A32_FLOAT,1) ||
      !target(b,size,band,DXGI_FORMAT_R32G32B32A32_FLOAT,1)) return 0;
  D3D11_TEXTURE2D_DESC desc{}; a.t->GetDesc(&desc);
  desc.BindFlags = 0; desc.Usage = D3D11_USAGE_STAGING; desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  ComPtr<ID3D11Texture2D> stage;
  if (bad(G.d->CreateTexture2D(&desc,nullptr,&stage),"ベイク読取領域")) return 0;
  auto c = G.c.Get();
  auto read = [&](RT& src, float* dst, int rows) {
    c->CopyResource(stage.Get(),src.t.Get());
    D3D11_MAPPED_SUBRESOURCE data{};
    if (bad(c->Map(stage.Get(),0,D3D11_MAP_READ,0,&data),"ベイク読取")) return false;
    for (int y=0; y<rows; ++y)
      memcpy(dst + y*size*4, (const uint8_t*)data.pData + y*data.RowPitch, size*16);
    c->Unmap(stage.Get(),0); return true;
  };
  c->ClearState();
  c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  c->RSSetState(G.rNone.Get());
  c->VSSetShader(G.vsQuad.Get(),nullptr,0); c->PSSetShader(G.psBake.Get(),nullptr,0);
  c->PSSetConstantBuffers(1,1,sp->mat[mat].cb.GetAddressOf());
  c->PSSetConstantBuffers(2,1,G.pass.GetAddressOf());
  D3D11_VIEWPORT vp{0,0,(float)size,(float)band,0,1}; c->RSSetViewports(1,&vp);
  ID3D11RenderTargetView* views[] = {a.r.Get(),b.r.Get()};
  for (int row=0; row<size; row+=band) {
    float params[16] = {(float)size,span,(float)row,depth,(float)plane};
    c->UpdateSubresource(G.pass.Get(),0,nullptr,params,0,0);
    c->OMSetRenderTargets(2,views,nullptr); c->Draw(3,0); c->OMSetRenderTargets(0,nullptr,nullptr);
    int offset = row*size*4, rows = std::min(band,size-row);
    if (!read(a,color+offset,rows) || !read(b,normal+offset,rows)) return 0;
  }
  c->ClearState(); return 1;
}

API int hr_mesh(int nv, const Vtx* v, int ni, const uint32_t* i) {
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return -1; }
  if (nv < 0 || ni < 0) { g_err = "頂点または面の数が不正です"; return -1; }
  Mesh m; m.nv = nv; m.ni = ni; D3D11_BUFFER_DESC b{}; b.ByteWidth = nv * sizeof(Vtx); b.BindFlags = D3D11_BIND_VERTEX_BUFFER; D3D11_SUBRESOURCE_DATA s{v};
  if (bad(G.d->CreateBuffer(&b, &s, &m.vb), "頂点")) return -1;
  b.ByteWidth = ni * 4; b.BindFlags = D3D11_BIND_INDEX_BUFFER; s.pSysMem = i;
  if (bad(G.d->CreateBuffer(&b, &s, &m.ib), "面")) return -1;
  bool still = ni >= 6 * 2048; for (int k = 0; still && k < nv; k++) still = v[k].w[0] + v[k].w[1] + v[k].w[2] + v[k].w[3] < .001f;
  if (still) { m.p.resize((size_t)nv * 3); for (int k = 0; k < nv; k++) memcpy(&m.p[(size_t)k * 3], v[k].p, 12); m.i.assign(i, i + ni); }
  for (int k = 0; k < nv && !m.skinned; k++) m.skinned = v[k].w[0] > .001f;
  // skin() は4本の重みの和と風の2成分を見る。登録時の箱を使える物だけを選ぶ。
  m.fixedBounds = !m.skinned && nv > 0 && std::all_of(v, v+nv, [](const Vtx& a) {
    return !(a.j[0] || a.j[1]) && !a.w[0] && !a.w[1] && !a.w[2] && !a.w[3];
  });
  if (m.fixedBounds) for (int k=0; k<nv; ++k)
    for (float x : v[k].sn) m.inkNormal = std::max(m.inkNormal, std::abs(x));
  if (!m.skinned && nv) for (int j=0; j<3; ++j) {
    m.box.lo[j]=m.box.hi[j]=v[0].p[j];
    for (int k=1;k<nv;++k) {
      m.box.lo[j]=std::min(m.box.lo[j],v[k].p[j]);
      m.box.hi[j]=std::max(m.box.hi[j],v[k].p[j]);
    }
  }
  sp->page.append(m,v,i);
  sp->mesh.push_back(std::move(m)); sp->shadowValid = false; return (int)sp->mesh.size() - 1;
}

// 草の配置表と面の参照。奥行き同値のときにも従来の面順を保つため、
// 近い面を一定数集めた単位でインスタンス化。原形・配置は株どうしで共有。
API int hr_tufts2(int ni, const uint32_t* indices, int count,
                  const uint32_t* starts, int batch, const float* bounds, int mat,
                  int words, const uint32_t* delta) {
  Scene* sp = curScene();
  if (!sp || mat < 0 || mat >= (int)sp->mat.size() || !indices || !starts || !bounds ||
      ni < 3 || ni > 65536 || ni % 3 || count <= 0 || count > 1000000 || batch <= 0 ||
      !delta || words <= 0 || words > (1 << 27)) {
    g_err = "草の配置の指定が不正です"; return -1;
  }
  Mesh m; m.nv = ni; m.ni = ni;
  auto make = [&](ComPtr<ID3D11Buffer>& buf, UINT bytes, const void* data, UINT bind) {
    D3D11_BUFFER_DESC b{}; b.ByteWidth = bytes; b.Usage = D3D11_USAGE_IMMUTABLE; b.BindFlags = bind;
    D3D11_SUBRESOURCE_DATA src{data};
    return !bad(G.d->CreateBuffer(&b, &src, &buf), "草の株と配置");
  };
  if (!make(m.ib, ni * sizeof(uint32_t), indices, D3D11_BIND_INDEX_BUFFER) ||
      !make(m.instances, count * sizeof(uint32_t), starts, D3D11_BIND_VERTEX_BUFFER)) return -1;
  ComPtr<ID3D11Buffer> corrections;
  D3D11_SHADER_RESOURCE_VIEW_DESC view{};
  view.Format = DXGI_FORMAT_R32_UINT; view.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
  view.Buffer.NumElements = words;
  if (!make(corrections, words * sizeof(UINT), delta, D3D11_BIND_SHADER_RESOURCE) ||
      bad(G.d->CreateShaderResourceView(corrections.Get(), &view, &m.tuftDelta), "草の丸め補正")) return -1;
  for (int k = 0; k < count; k += batch, bounds += 6) {
    Chunk group{(UINT)k, (UINT)std::min(count - k, batch)};
    memcpy(group.lo, bounds, 12); memcpy(group.hi, bounds + 3, 12);
    m.groups.push_back(group);
  }
  int id = (int)sp->mesh.size();
  sp->mesh.push_back(std::move(m));
  sp->item.push_back({id, 0, (UINT)ni, mat, 2|4|64, {}});
  return id;
}

// 原形、配置表、丸め補正を分けて登録。原形の頂点番号を全ての配置で使う。
API int hr_grove_blocks(int ni, const uint32_t* idx, int count, const uint32_t* places,
                 int rows, const uint32_t* fix, const float* bounds) {
  Scene* sp=curScene();
  if (!sp || !idx || !places || !fix || !bounds || ni<3 || ni%3 ||
      ni>65536 || count<1 || count>1000000 || rows<1 || rows>(1<<26)) {
    g_err="木と岩の配置表が不正です"; return -1;
  }
  Mesh m; m.nv=ni; m.ni=ni;
  auto make = [&](ComPtr<ID3D11Buffer>& buf, UINT bytes, const void* data, UINT bind) {
    D3D11_BUFFER_DESC b{}; b.ByteWidth=bytes; b.Usage=D3D11_USAGE_IMMUTABLE; b.BindFlags=bind;
    D3D11_SUBRESOURCE_DATA s{data};
    return !bad(G.d->CreateBuffer(&b,&s,&buf),"木と岩の登録");
  };
  ComPtr<ID3D11Buffer> corrections;
  if (!make(m.ib,ni*4,idx,D3D11_BIND_INDEX_BUFFER) ||
      !make(m.grove,count*4,places,D3D11_BIND_VERTEX_BUFFER) ||
      !make(corrections,rows*16,fix,D3D11_BIND_SHADER_RESOURCE)) return -1;
  D3D11_SHADER_RESOURCE_VIEW_DESC view{};
  view.Format=DXGI_FORMAT_R32G32B32A32_UINT; view.ViewDimension=D3D11_SRV_DIMENSION_BUFFER;
  view.Buffer.NumElements=rows;
  if (bad(G.d->CreateShaderResourceView(corrections.Get(),&view,&m.groveFix),"木と岩の補正")) return -1;
  for (int j=0; j<count; ++j,bounds+=6) {
    Chunk group{(UINT)j,1}; memcpy(group.lo,bounds,12); memcpy(group.hi,bounds+3,12);
    m.groups.push_back(group);
  }
  sp->mesh.push_back(std::move(m)); sp->shadowValid=false;
  return (int)sp->mesh.size()-1;
}

// 最後に登録した地面を元のスロットへ戻す。古いGPU資源と面のまとまりを毎回解放。
API int hr_replace_ground(int mesh, int added) {
  Scene* sp = curScene();
  if (!sp || mesh<0 || added<=mesh || added+1!=(int)sp->mesh.size()) {
    g_err="地面の差し替え先が不正です"; return 0;
  }
  auto& a=sp->item;
  auto old=std::find_if(a.begin(),a.end(),[=](const Item& i){return i.mesh==mesh;});
  auto fresh=std::find_if(a.begin(),a.end(),[=](const Item& i){return i.mesh==added;});
  if (old>=fresh || fresh==a.end() || !(old->flags & 256) || !(fresh->flags & 256)) {
    g_err="地面の描画項目がありません"; return 0;
  }
  int hidden = old->flags & 128;
  auto end=std::find_if(old,fresh,[=](const Item& i){return i.mesh!=mesh;});
  std::rotate(old,fresh,a.end());
  auto cut=old+(a.end()-fresh);
  for (auto it=old; it!=cut; ++it) { it->mesh=mesh; it->flags |= hidden; }
  a.erase(cut,cut+(end-old));
  sp->mesh[mesh]=std::move(sp->mesh.back()); sp->mesh.pop_back();
  sp->shadowValid=false;
  return 1;
}

static void firstMotion(Scene& s,Mesh& m) {
  if(!s.history || m.previous || !m.vb) return;
  D3D11_BUFFER_DESC d{};
  m.vb->GetDesc(&d);
  if(SUCCEEDED(G.d->CreateBuffer(&d,nullptr,&m.previous)))
    G.c->CopyResource(m.previous.Get(),m.vb.Get());
}
API void hr_update(int mesh, const Vtx* v) {
  Scene* sp = curScene(); if (!sp || mesh < 0 || mesh >= (int)sp->mesh.size()) return;
  if (sp->mesh[mesh].instances || sp->mesh[mesh].grove) return;
  firstMotion(*sp,sp->mesh[mesh]);
  sp->mesh[mesh].moved = true;
  G.c->UpdateSubresource(sp->mesh[mesh].vb.Get(), 0, 0, v, 0, 0);
  sp->shadowValid = false;
}

API void hr_update_part(int mesh, int first, int n, const Vtx* v) {   // 点の一部だけ送る
  Scene* sp = curScene(); if (!sp || mesh < 0 || mesh >= (int)sp->mesh.size() || first < 0 || n <= 0 || first + n > (int)sp->mesh[mesh].nv) return;
  if (sp->mesh[mesh].instances || sp->mesh[mesh].grove) return;
  D3D11_BOX b{(UINT)(first * sizeof(Vtx)), 0, 0, (UINT)((first + n) * sizeof(Vtx)), 1, 1};
  firstMotion(*sp,sp->mesh[mesh]);
  // 一部の更新でも元の箱・分割範囲の外へ出る。changed は履歴更新時に消える。
  sp->mesh[mesh].moved=true;
  sp->mesh[mesh].changed=true;
  G.c->UpdateSubresource(sp->mesh[mesh].vb.Get(), 0, &b, v, 0, 0); sp->shadowValid = false;
}

API void hr_item(int mesh, int start, int count, int mat, int flags) {
  Scene* sp = curScene(); if (!sp || mesh < 0 || mesh >= (int)sp->mesh.size()) return;
  Item it{mesh, (UINT)start, (UINT)count, mat, flags, {}}; auto& m = sp->mesh[mesh];
  if (!m.i.empty() && count >= 6 * 2048 && !(flags & 8)) {   // 近い面どうしをまとめ、写らないまとまりを描かずに済ませる
    int nt = count / 3; std::vector<float> c((size_t)nt * 3); float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}; const uint32_t* s = &m.i[start];
    for (int t = 0; t < nt; t++) for (int a = 0; a < 3; a++) { float x = 0; for (int k = 0; k < 3; k++) x += m.p[(size_t)s[t * 3 + k] * 3 + a]; c[(size_t)t * 3 + a] = x /= 3; lo[a] = std::min(lo[a], x); hi[a] = std::max(hi[a], x); }
    float w = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6f}); std::vector<std::pair<uint32_t, int>> o(nt);
    auto spread = [](uint32_t x) { x &= 1023; x = (x | x << 16) & 0x30000FF; x = (x | x << 8) & 0x300F00F; x = (x | x << 4) & 0x30C30C3; return (x | x << 2) & 0x9249249; };
    for (int t = 0; t < nt; t++) { uint32_t k = 0; for (int a = 0; a < 3; a++) k |= spread((uint32_t)((c[(size_t)t * 3 + a] - lo[a]) / w * 1023)) << a; o[t] = {k, t}; }
    std::sort(o.begin(), o.end()); std::vector<uint32_t> n(count); for (int t = 0; t < nt; t++) for (int k = 0; k < 3; k++) n[(size_t)t * 3 + k] = s[o[t].second * 3 + k];
    for (int t = 0; t < nt; t += 2048) {
      Chunk q{(UINT)(start + t * 3), (UINT)(std::min(nt - t, 2048) * 3), {1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}};
      for (UINT k = 0; k < q.count; k++) for (int a = 0; a < 3; a++) { float x = m.p[(size_t)n[(size_t)t * 3 + k] * 3 + a]; q.lo[a] = std::min(q.lo[a], x); q.hi[a] = std::max(q.hi[a], x); }
      it.part.push_back(q);
    }
    std::copy(n.begin(), n.end(), m.i.begin() + start); D3D11_BOX b{(UINT)start * 4, 0, 0, (UINT)(start + count) * 4, 1, 1}; G.c->UpdateSubresource(m.ib.Get(), 0, &b, n.data(), 0, 0);
  }
  sp->item.push_back(std::move(it));
  sp->shadowValid = false;
}

API int hr_bones(int n, const float* m) {
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return 0; }
  if (n < 0) { g_err = "骨の数が不正です"; return 0; }
  if (n > kMaxBones) { g_err = "骨の数が上限(256)を超えています"; return 0; }
  if (n && !m) { g_err = "骨の行列がありません"; return 0; }
  if (sp->boneCount == n && (!n || !memcmp(sp->boneBuf, m, (size_t)n * 48))) return 1;
  sp->boneCount = n;
  memset(sp->boneBuf, 0, sizeof(sp->boneBuf));
  if (n > 0) memcpy(sp->boneBuf, m, (size_t)n * 48);
  G.c->UpdateSubresource(sp->bones.Get(), 0, 0, sp->boneBuf, 0, 0);
  sp->shadowValid = false;
  return 1;
}

// 箱が写る範囲に入るか。M：行ごとの行列、depth：奥行きも見る、pad：線の太さの分
static bool seen(const float* M, const Chunk& k, bool depth, float pad) {
  for (int s = 0; s < (depth ? 6 : 4); s++) {
    float a = s & 1 ? -1.f : 1.f, d = 0; const float *r = M + 4 * (s >> 1), *w = M + 12; float n[4];
    for (int i = 0; i < 4; i++) n[i] = s == 4 ? r[i] : w[i] + a * r[i];
    for (int i = 0; i < 3; i++) d += n[i] * (n[i] > 0 ? k.hi[i] + pad : k.lo[i] - pad);
    if (d + n[3] < 0) return false;
  }
  return true;
}

// 窓は画像を読み戻さない。未完了の計測は待たずに後続フレームで回収する。
struct PlayClock {
  ComPtr<ID3D11Query> span, stamp[5];
  bool ready() {
    if (span) return true;
    D3D11_QUERY_DESC q{D3D11_QUERY_TIMESTAMP, 0};
    for (auto& s : stamp) if (FAILED(G.d->CreateQuery(&q,s.ReleaseAndGetAddressOf()))) return false;
    q.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    return SUCCEEDED(G.d->CreateQuery(&q,&span));
  }
};
static struct PlayTimers {
  PlayClock slots[8];
  unsigned head=0, count=0;
  PlayClock* active=nullptr;
  bool enabled=false;
} timers;
API int hr_play_time(int on, float* out) {
  auto& t=timers;
  if (!on) { t={}; return 0; }
  t.enabled=true;
  if (!out || !t.count) return 0;
  auto& p=t.slots[t.head];
  UINT64 v[5]{};
  D3D11_QUERY_DATA_TIMESTAMP_DISJOINT span{};
  auto read=[&](ID3D11Query* q, auto& x){return G.c->GetData(q,&x,sizeof(x),D3D11_ASYNC_GETDATA_DONOTFLUSH);};
  HRESULT hr=read(p.span.Get(),span);
  for(int i=0; i<5 && hr==S_OK; ++i) hr=read(p.stamp[i].Get(),v[i]);
  if (hr==S_FALSE) return 0;
  t.head=(t.head+1)%8; --t.count;
  if (FAILED(hr) || span.Disjoint || !span.Frequency) return 0;
  for(int i=0;i<4;++i) out[i]=float((v[i+1]-v[i])*1e3/span.Frequency);
  return 1;
}
static void tick(int k) {
  if (G.timing) G.c->End(G.clock[k].Get());
  auto& t=timers;
  if(!t.enabled) return;
  if(!k) {
    if(t.active) { G.c->End(t.active->span.Get()); t.active=nullptr; } // 中断した描画
    if(t.count==8) return;
    auto& p=t.slots[(t.head+t.count)%8];
    if(!p.ready()) return;
    t.active=&p;
    G.c->Begin(p.span.Get());
  }
  if(t.active) {
    G.c->End(t.active->stamp[k].Get());
    if(k==4) { G.c->End(t.active->span.Get()); ++t.count; t.active=nullptr; }
  }
}
// GPU自身の時計で段ごとの時間を測る。out に直前の1枚の [影, 面と線, 照り返しと陰, 仕上げ] ミリ秒。on で測り始める
API void hr_timing(int on, float* out) {
  if (on && !G.clockSpan) { D3D11_QUERY_DESC q{D3D11_QUERY_TIMESTAMP_DISJOINT, 0}; G.d->CreateQuery(&q, &G.clockSpan); q.Query = D3D11_QUERY_TIMESTAMP; for (auto& k : G.clock) G.d->CreateQuery(&q, &k); }
  G.timing = on && G.clockSpan; if (out) memcpy(out, G.gpuMs, sizeof(G.gpuMs));
}

static void quad(ID3D11PixelShader* p, RT& to, std::initializer_list<ID3D11ShaderResourceView*> in) {
  ID3D11ShaderResourceView* none[4] = {}; G.c->PSSetShaderResources(4, 4, none);
  G.c->OMSetRenderTargets(1, to.r.GetAddressOf(), 0);
  D3D11_VIEWPORT v{0, 0, (float)to.w, (float)to.h, 0, 1}; G.c->RSSetViewports(1, &v);
  G.c->PSSetShaderResources(4, (UINT)in.size(), in.begin()); G.c->PSSetShader(p, 0, 0); G.c->Draw(3, 0);
}

static bool putGround(Scene& s) {
  if (!s.weather) {
    D3D11_BUFFER_DESC b{}; b.ByteWidth = sizeof(s.ground); b.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (bad(G.d->CreateBuffer(&b, nullptr, &s.weather),"地表の接地")) return false;
  }
  G.c->UpdateSubresource(s.weather.Get(),0,nullptr,s.ground,0,0);
  return true;
}
// VX35 効果が起こす風。19行×4。null で外す。草の影も動くので、影を描き直す
API int hr_gust(const float* data) {
  Scene* sp = curScene();
  static const float none[76] = {};
  if (!sp) return 0;
  if (!data) data = none;
  if (!(data[0] >= 0 && data[0] <= 6)) { g_err = "風は6つまでです"; return 0; }
  float* now = sp->ground+8+64*12+172;
  if (!memcmp(now,data,sizeof(none))) return 1;
  memcpy(now,data,sizeof(none));
  sp->shadowValid = false;
  return putGround(*sp);
}
// VX32 人物の体に掛ける効果。43行×4。null で外す。溶けた所は影も変わるので、影を描き直す
API int hr_body(const float* data) {
  Scene* sp = curScene();
  static const float none[172] = {};
  if (!sp) return 0;
  if (!data) data = none;
  if (data[0] < 0 || data[0] > 3) { g_err = "体の効果は3つまでです"; return 0; }
  float* now = sp->ground+8+64*12;
  if (!memcmp(now,data,sizeof(none))) return 1;
  memcpy(now,data,sizeof(none));
  sp->shadowValid = false;
  return putGround(*sp);
}

// 地表の設定2行と接地1件あたり3行。シーンをまたいで跡を共有しない。
API int hr_weather(const float* data, int count, int rain, int splash) {
  Scene* sp = curScene();
  if (!sp || !data || count < 0 || count > 64 || rain < 0 || rain > 8192 ||
      data[0] != count || data[1] != rain) { g_err = "降雨・接地の件数が不正です"; return 0; }
  memset(sp->ground,0,(8+64*12)*sizeof(float));
  memcpy(sp->ground,data,(8+count*12)*sizeof(float));
  if (!putGround(*sp)) return 0;
  sp->drops = rain + (splash ? count*32 : 0);
  return 1;
}

// 同じ格子はバッファを再利用。float4 をセルごとに1行、粒ごとに2行使用。
API int hr_ice_tree(int rows, const float* data) {
  Scene* s=curScene();
  if (!s || rows<0 || rows>8000002 || !data) { g_err="氷の面数が不正です"; return 0; }
  if (!rows) { s->iceTree=nullptr; s->iceTreeRows=0; return 1; }
  D3D11_BUFFER_DESC b{};
  b.ByteWidth=rows*16; b.StructureByteStride=16;
  b.Usage=D3D11_USAGE_IMMUTABLE; b.BindFlags=D3D11_BIND_SHADER_RESOURCE;
  b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
  D3D11_SUBRESOURCE_DATA input{data,0,0};
  ComPtr<ID3D11Buffer> buffer;
  ComPtr<ID3D11ShaderResourceView> view;
  if (bad(G.d->CreateBuffer(&b,&input,&buffer),"氷中の面") ||
      bad(G.d->CreateShaderResourceView(buffer.Get(),nullptr,&view),"氷中の参照")) return 0;
  s->iceTree=view;
  s->iceTreeRows=rows;
  return 1;
}

API int hr_flow_surf(int side, int count, int crest, int sheet, const float* data) {
  Scene* sp=curScene();
  if (!sp || !data || side<2 || side>256 || count<0 || count>4096 || crest<0 || crest>8192 ||
      sheet<0 || sheet>32766 || sheet%3) {
    g_err="流体の格子または粒子数が範囲外です"; return 0;
  }
  const int capacity = side*side+2*(4096+((crest||sheet) ? 8192+32766 : 0));
  sp->resident.reset();
  sp->waveArgs.Reset();
  if (!sp->flow || capacity>sp->capacity) {
    D3D11_BUFFER_DESC b{};
    b.ByteWidth=capacity*16; b.BindFlags=D3D11_BIND_SHADER_RESOURCE;
    b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; b.StructureByteStride=16;
    ComPtr<ID3D11Buffer> buffer;
    ComPtr<ID3D11ShaderResourceView> view;
    if (bad(G.d->CreateBuffer(&b,nullptr,&buffer),"浅水の格子") ||
        bad(G.d->CreateShaderResourceView(buffer.Get(),nullptr,&view),"浅水の参照")) return 0;
    sp->flow=buffer; sp->flowV=view; sp->capacity=capacity;
  }
  D3D11_BOX box{0,0,0,UINT(side*side+(count+crest+sheet)*2)*16,1,1};
  G.c->UpdateSubresource(sp->flow.Get(),0,&box,data,0,0);
  sp->cells=side; sp->particles=count; sp->crest=crest; sp->sheet=sheet;
  return 1;
}

API int hr_flow(int side,int count,const float* data) {
  return hr_flow_surf(side,count,0,0,data);
}

API void hr_view(float distance,float leaf,int count,const float* triangles) {
  auto s=curScene(); if(!s) return;
  auto& v=s->view;
  v.distance=distance; v.leaf=leaf;
  v.count=triangles ? std::clamp(count,0,64) : 0;
  if(v.count) memcpy(v.triangles,triangles,v.count*10*sizeof(float));
}
API int hr_adapter(wchar_t* name) {
  ComPtr<IDXGIDevice> dev;
  ComPtr<IDXGIAdapter> adapter;
  DXGI_ADAPTER_DESC desc{};
  if(!name || !G.d || FAILED(G.d.As(&dev)) || FAILED(dev->GetAdapter(&adapter)) ||
      FAILED(adapter->GetDesc(&desc))) return 0;
  wcsncpy_s(name,128,desc.Description,_TRUNCATE);
  return desc.VendorId;
}
// Counters cover indexed geometry (including instances), not fullscreen post passes.
API int hr_draw_batch(int enable, int* stats) {
  auto s=curScene(); if (!s) return 0;
  auto& page=s->page;
  if(enable>=0) page.batchDepth=enable!=0;
  if(stats){stats[0]=page.calls; stats[1]=page.depthSaved; stats[2]=page.reused;}
  return 1;
}
API int hr_static_saved() {
  auto s = curScene();
  return s ? s->page.saved : 0;
}
API int hr_view_stats(uint64_t* out) {
  auto s=curScene(); if(!s || !out) return 0;
  memcpy(out,s->view.stats,sizeof(s->view.stats));
  ComPtr<IDXGIDevice> dev;
  ComPtr<IDXGIAdapter> base;
  ComPtr<IDXGIAdapter3> adapter;
  DXGI_QUERY_VIDEO_MEMORY_INFO q{};
  if(SUCCEEDED(G.d.As(&dev)) && SUCCEEDED(dev->GetAdapter(&base)) && SUCCEEDED(base.As(&adapter))
      && SUCCEEDED(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&q))) out[5]=q.CurrentUsage;
  return 1;
}
#include "halo_scale.inl"
#include "halo_temporal.inl"
#include "halo_fsr3.inl"
#include "halo_ngx.inl"
#include "halo_vfx.inl"
// 16画素のRGBAを64バイトずつ読み、RGBを48バイトだけ書く。行の末尾には触れない。
template<bool stream=false>
static void rgbRow(const uint8_t* src, uint8_t* dst, int width) {
#if defined(_M_X64)
  static const bool ssse3 = [] {
    int cpu[4]; __cpuid(cpu, 1);
    return (cpu[2] & (1 << 9)) != 0;
  }();
  if (ssse3) {
    const auto rgb = _mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1);
    auto load = [&](const uint8_t* p) {
      return _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), rgb);
    };
    auto store = [](__m128i* p, __m128i v) {
      if constexpr (stream) _mm_stream_si128(p,v);
      else _mm_storeu_si128(p,v);
    };
    for (; width >= 16; width -= 16, src += 64, dst += 48) {
      auto a=load(src), b=load(src+16), c=load(src+32), d=load(src+48);
      store(reinterpret_cast<__m128i*>(dst), _mm_or_si128(a,_mm_slli_si128(b,12)));
      store(reinterpret_cast<__m128i*>(dst+16), _mm_or_si128(_mm_srli_si128(b,4),_mm_slli_si128(c,8)));
      store(reinterpret_cast<__m128i*>(dst+32), _mm_or_si128(_mm_srli_si128(c,8),_mm_slli_si128(d,4)));
    }
  }
#endif
  for (; width > 0; --width, src += 4, dst += 3) {
    dst[0]=src[0]; dst[1]=src[1]; dst[2]=src[2];
  }
}

static int renderFrame(const float* f, uint8_t* px, int shadowsOnce) {
  scaleOutput.ready=scaleOutput.selected=false;
  Scene* sp = curScene(); if (!sp) { g_err = "シーンが未設定です"; return 0; }
  Scene& S = *sp;
  // 描画方式はコマごとに変わる。草や輪郭を描いた後も同じ方式へ戻す。
  // spare[3].y は木だけの行数。追跡なし、または末尾に材質表がないときだけ
  // 交点での材質の再計算を省く。表示の切替で同じ場面でも表の有無が変わる。
  const bool plainIce = S.iceGround && (f[161]==0 || f[161]==S.iceTreeRows);
  auto* surfacePS = f[92]==0 && G.psToon ? G.psToon.Get() :
                    f[92]==1 && G.psNoSolid && !S.needsSolid ? G.psNoSolid.Get() :
                    f[92]==1 && G.psNoIce && S.needsSolid && !S.needsIce ? G.psNoIce.Get() :
                    f[92]==1 && G.psIcePlain && plainIce ? G.psIcePlain.Get() :
                    f[92]==2 && G.psClay ? G.psClay.Get() : G.psMain.Get();
  // 毎回同期して画像を取得する経路では連結の効果が安定しない。
  // 連続描画と、その直後の1枚（画面保存）は同じ描画方法にそろえる。
  const bool stream = !px || S.page.previousStream;
  S.page.previousStream = !px;
  S.page.saved = 0;
  S.page.calls = S.page.depthSaved = S.page.reused = 0;
  const bool combine = S.page.batchDepth;
  auto indexed = [&](UINT count, UINT start, INT base) {
    ++S.page.calls;
    G.c->DrawIndexed(count,start,base);
  };
  auto instanced = [&](UINT count, UINT instances, UINT start, INT base, UINT first) {
    ++S.page.calls;
    G.c->DrawIndexedInstanced(count,instances,start,base,first);
  };
  if (stream) S.page.seal(G.d.Get());
  // 予約は実コマ1枚限り。失敗や別カメラへの持ち越しを防ぐ。
  unsigned vfxCount = S.vfx ? S.vfx->count : 0;
  if (S.vfx) S.vfx->count = 0;
  // VX17 効果の灯りを場面の灯りの後ろへ並べる。周りの景色の絵には写し込まない。
  std::vector<Lamp> glow; float lit[192];
  if (S.vfx) glow.swap(S.vfx->glow);
  if (f[92] == 2 || f[115] + glow.size() > kLamps) glow.clear();
  // VX28 後ろに続く見通しの表は、灯りの数に入れない。表の番号は並びの先頭からへ直す
  const size_t lamps = std::count_if(glow.begin(), glow.end(), [](const Lamp& l) { return l.c[3] > -2.5f; });
  for (auto& l : glow) if (l.c[3] == -2) l.m[0] += (float)S.lamp.size();
  if (!glow.empty()) {
    memcpy(lit, f, sizeof(lit)); lit[115] += (float)lamps; f = lit;
    Lamp all[kLamps] = {};
    std::copy(S.lamp.begin(), S.lamp.end(), all);
    std::copy(glow.begin(), glow.end(), all + S.lamp.size());
    G.c->UpdateSubresource(S.lamps.Get(), 0, 0, all, 0, 0);
  }
  if (G.rtIdx < 0 || G.rtIdx >= (int)G.rtCache.size()) { g_err = "描画先の大きさが未設定です"; return 0; }
  auto& rt = G.rtCache[G.rtIdx];
  auto c = G.c.Get(); c->ClearState(); c->UpdateSubresource(G.frame.Get(), 0, 0, f, 0, 0);
  if(S.useLighting){
    c->PSSetConstantBuffers(5,1,S.lighting.GetAddressOf());
    c->PSSetShaderResources(31,1,S.causticV.GetAddressOf());
    for(int i=0;i<2;i++) c->PSSetShaderResources(23+i,1,S.ltc[i].GetAddressOf());
  }
  ID3D11Buffer* fb = G.frame.Get(); c->VSSetConstantBuffers(0, 1, &fb); c->PSSetConstantBuffers(0, 1, &fb);
  if (S.weather) {
    c->PSSetConstantBuffers(3,1,S.weather.GetAddressOf());
    c->VSSetConstantBuffers(3,1,S.weather.GetAddressOf());
  }
  c->VSSetShaderResources(0, 1, S.bonesV.GetAddressOf());
  ID3D11SamplerState* ss[3] = {G.s0.Get(), G.s1.Get(), G.s2.Get()}; c->PSSetSamplers(0, 3, ss);
  c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST); c->IASetInputLayout(G.il.Get());
  ID3D11ShaderResourceView* nullSrv = nullptr;
  const float* M = f; bool zcull = true;   // いま描いている範囲
  int grovePass = 0;
  auto& view=S.view;
  view.project(f);
  for(auto& mesh:S.mesh) mesh.distanceTested=false;
  for(auto& i:S.item) if(i.flags&512) {
    if(S.mesh[i.mesh].distanceTested) continue;
    S.mesh[i.mesh].distanceTested=true;
    auto& box=S.mesh[i.mesh].box;
    bool old=box.farAway;
    view.visible(box,f,512,0.f);
    if(old!=box.farAway) { S.shadowValid=false; S.cubeOld=true; }
  }
  UINT pendingStart = 0, pendingCount = 0;
  Mesh* pendingMesh=nullptr;
  Mesh* lastMesh=nullptr;
  auto flushStatic = [&]() {
    if (!pendingCount) return;
    UINT stride = sizeof(Vtx), offset = 0;
    auto& ib=pendingMesh ? pendingMesh->ib : S.page.ib;
    auto& vb=pendingMesh ? pendingMesh->vb : S.page.vb;
    c->IASetIndexBuffer(ib.Get(), DXGI_FORMAT_R32_UINT, 0);
    c->IASetVertexBuffers(0,1,vb.GetAddressOf(),&stride,&offset);
    indexed(pendingCount, pendingStart, 0);
    pendingMesh=lastMesh=nullptr;
    pendingCount = 0;
  };
  auto draw = [&](Item& i, bool mat, const Matl** bound = nullptr) { if (i.flags & 128) return;
    auto& m = S.mesh[i.mesh]; UINT s = sizeof(Vtx), o = 0;
    if((i.flags&512) && m.box.farAway) return;
    // 小さい静止物もバッファ・材質の設定前に除外する。
    // 影、映り込み、氷の上面はそれぞれ現在の描画先の行列で判定する。
    if (m.fixedBounds && !m.moved && !m.trackActive && !m.split && !m.patch &&
        i.part.empty() && !(i.flags & 64)) {
      // VSInk の押し出しは最大3.2画素。透視投影では距離12mで頭打ち。
      // 平行投影にも安全側の同じ上限を使い、奥行きだけを変える補正は判定しない。
      bool ink = grovePass == 1;
      float pad = .05f + (ink ? 3.2f * 12.f * std::abs(f[106]) * m.inkNormal : 0.f);
      if (!seen(M, m.box, zcull && !ink, pad)) return;
    }
    auto visible = [&](Chunk& g) {
      float pad=i.flags&64 ? 1.5f : .05f;
      if(!seen(M,g,zcull,i.flags&64 ? .7f : .05f)) return false;
      if(M!=f) return true;
      if(!view.visible(g,f,i.flags&~512,pad)) return false;
      view.stats[4]+=uint64_t(g.count)*(m.grove || m.instances ? m.ni : 1)/3;
      return true;
    };
    // 不透明面と輪郭のみ。非表示、更新、材質変更で間が空いたら連結しない。
    bool changed = mat && (!bound || !*bound || !(*bound)->sameBindings(S.mat[i.mat]));
    // Opaque depth reads neither material nor textures. Preserve culling, masks,
    // flags and index order. Never join separate large mesh buffers.
    bool depth = combine && !mat && i.part.empty() && !m.trackActive &&
      !m.grove && !m.instances && !m.split && !m.patch && !(i.flags&64) &&
      i.count && !(i.count%3) && i.start<=m.ni && i.count<=m.ni-i.start;
    if(depth) {
      bool page=stream && S.page.ib && m.staticIndex!=~0u && !m.moved;
      Mesh* source=page ? nullptr : &m;
      UINT offset=(page ? m.staticIndex : 0)+i.start;
      if(pendingCount && pendingMesh==source && pendingStart+pendingCount==offset){
        pendingCount+=i.count; ++S.page.depthSaved; return;
      }
      flushStatic();
      pendingMesh=source; pendingStart=offset; pendingCount=i.count;
      return;
    }
    bool packed = stream && bound && M==f && S.page.ib && !m.skinned && m.staticIndex!=~0u &&
      !m.moved && !m.trackActive && !m.split && !m.patch && !(i.flags&64) &&
      i.count && !(i.count%3) && i.start<=m.ni && i.count<=m.ni-i.start;
    if (packed) {
      if ((view.valid || (i.flags&1024)) && !view.visible(m.box,f,i.flags&~512,.05f)) return;
      view.stats[4]+=i.count/3;
      if (!changed && pendingCount && pendingStart+pendingCount==m.staticIndex+i.start) {
        pendingCount += i.count;
        ++S.page.saved;
        return;
      }
    }
    flushStatic();
    if (changed) {
      auto& k = S.mat[i.mat];
      if (bound) *bound = &k;
      c->PSSetConstantBuffers(9,1,k.finish.GetAddressOf());
      c->PSSetConstantBuffers(1, 1, k.cb.GetAddressOf()); c->VSSetConstantBuffers(1, 1, k.cb.GetAddressOf());
      if (k.tex >= 0) c->PSSetShaderResources(1, 1, S.tex[k.tex].GetAddressOf());
      else c->PSSetShaderResources(1, 1, &nullSrv);
      ID3D11ShaderResourceView* e[2] = {k.nrm >= 0 ? S.tex[k.nrm].Get() : nullptr, k.orm >= 0 ? S.tex[k.orm].Get() : nullptr}; c->PSSetShaderResources(8, 2, e);
    }
    if (packed) {
      pendingStart = m.staticIndex+i.start;
      pendingCount = i.count;
      return;
    }
    bool reuse=combine && bound && lastMesh==&m;
    if(!reuse) c->IASetIndexBuffer(m.ib.Get(), DXGI_FORMAT_R32_UINT, 0);
    else ++S.page.reused;
    lastMesh=nullptr;
    if (m.grove) {
      if (i.start+i.count > m.groups.size()) return;
      auto last=m.groups.begin()+i.start+i.count;
      auto first=std::find_if(m.groups.begin()+i.start,last,visible);
      if (first==last) return;
      ID3D11VertexShader* restore[] = {G.vsMain.Get(),G.vsInk.Get(),G.vsS0.Get(),G.vsS1.Get(),G.vsSL.Get()};
      c->IASetInputLayout(G.groveLayout.Get()); c->VSSetShader(G.vsGrove[grovePass].Get(),nullptr,0);
      c->VSSetShaderResources(15,1,m.groveFix.GetAddressOf());
      UINT stride=4, offset=0;
      c->IASetVertexBuffers(0,1,m.grove.GetAddressOf(),&stride,&offset);
      while (first!=last) {
        auto end=std::find_if_not(first+1,last,visible);
        instanced(m.ni,(UINT)(end-first),0,0,first->start);
        if (end==last) break;
        first=std::find_if(end+1,last,visible);
      }
      c->VSSetShaderResources(15,1,&nullSrv);
      c->IASetInputLayout(G.il.Get()); c->VSSetShader(restore[grovePass],nullptr,0);
      return;
    }
    if (m.instances) {
      c->VSSetShaderResources(14, 1, m.tuftDelta.GetAddressOf());
      c->IASetInputLayout(G.tuftLayout.Get()); c->VSSetShader(G.vsTuft.Get(), 0, 0);
      // 本画面でも従来と同じ表裏の三角形を描き、背面はカリングする。
      bool mainView = M == f;
      UINT first = 0, indexCount = i.count;
      if (mainView) c->PSSetShader(G.psTuft.Get(), 0, 0);
      UINT stride = sizeof(uint32_t);
      c->IASetVertexBuffers(1, 1, m.instances.GetAddressOf(), &stride, &o);
      UINT start = 0, n = 0;
      for (auto& k : m.groups) {
        if (!visible(k)) continue;
        if (n && start + n != k.start) { instanced(indexCount, n, first, 0, start); n = 0; }
        if (!n) start = k.start;
        n += k.count;
      }
      if (n) instanced(indexCount, n, first, 0, start);
      c->VSSetShaderResources(14, 1, &nullSrv);
      ID3D11Buffer* empty = nullptr;
      c->IASetVertexBuffers(1, 1, &empty, &stride, &o);
      c->IASetInputLayout(G.il.Get()); c->VSSetShader(G.vsMain.Get(), 0, 0);
      if (mainView) c->PSSetShader(surfacePS, 0, 0);
      return;
    }
    if(m.trackActive){
      c->IASetIndexBuffer(m.trackIB.Get(),DXGI_FORMAT_R32_UINT,0);
      c->IASetVertexBuffers(0,1,m.trackVB.GetAddressOf(),&s,&o);
      indexed(i.count,i.start,0);
      for(auto& r:m.trackDraw)if(r.start==i.start)indexed(r.count,r.first,0);
      return;
    }
    if(!reuse) c->IASetVertexBuffers(0, 1, m.vb.GetAddressOf(), &s, &o);
    if(bound) lastMesh=&m;
    if (i.part.empty() || m.moved) {
      if(M==f && !m.moved && !m.skinned && (view.valid || (i.flags&1024)) &&
          !view.visible(m.box,f,i.flags&~512,i.flags&64 ? 1.5f : .05f)) return;
      if(M==f) view.stats[4]+=i.count/3;
      indexed(i.count, i.start, 0); return;
    }
    UINT a = 0, n = 0;
    for (auto& k : i.part) { if (!visible(k)) continue; if (n && a + n == k.start) { n += k.count; continue; } if (n) indexed(n, a, 0); a = k.start; n = k.count; }
    if (n) indexed(n, a, 0);
  };
  if (G.timing) c->Begin(G.clockSpan.Get()); tick(0);
  bool lvpChanged = memcmp(S.lastLVP, f + 16, 32 * sizeof(float)) != 0;
  bool sceneChanged = (G.lastShadowScene != G.activeSceneId);
  // カメラだけを動かしても光源から見た深度は変わらない。VSShadow と
  // VSGrove の blow が読む入力を照合し、風が止まっていれば時刻を除外する。
  // メッシュ・姿勢・灯り・表示の変更は各更新関数が shadowValid を落とす。
  float motion[13];
  memcpy(motion, f + 136, 12 * sizeof(float));
  motion[12] = f[138] > 0.f ? f[91] : 0.f;
  bool motionChanged = memcmp(S.shadowMotion, motion, sizeof(motion)) != 0;
  const bool allShadows = !S.shadowValid || lvpChanged || sceneChanged || (!shadowsOnce && motionChanged);
  // 効果の灯りだけが動いたときは、その影の面だけを描き直す。
  std::vector<Lamp> cast;
  for (auto& l : glow) if (l.c[3] >= 0) cast.push_back(l);
  bool castChanged = !cast.empty() && (cast.size() != S.vfx->cast.size() || !std::equal(cast.begin(), cast.end(), S.vfx->cast.begin(),
      [](const Lamp& a, const Lamp& b) { return a.c[3] == b.c[3] && !memcmp(a.m, b.m, sizeof(a.m)); }));
  if (S.vfx) S.vfx->cast = cast;
  if (allShadows || castChanged) {
    // 通常の面は深度だけを描く。抜きがある面だけをまとめて光源から
    // 描き、色・輪郭と同じ画素で切り抜く。通常の半透明は従来どおり除く。
    std::vector<Item*> masks;
    auto castShadow = [&](ID3D11VertexShader* opaque, int skip) {
      c->VSSetShader(opaque, nullptr, 0);
      c->PSSetShader(nullptr, nullptr, 0);
      masks.clear();
      for (auto& i : S.item) if (!(i.flags & (skip | 128))) {
        if (i.mat >= 0 && size_t(i.mat) < S.mat.size() && S.mat[i.mat].cutout) masks.push_back(&i);
        else if (!(i.flags & 8)) draw(i, false);
      }
      flushStatic();
      if (masks.empty()) return;
      if (opaque != G.vsSL.Get()) c->UpdateSubresource(G.pass.Get(), 0, nullptr, M, 0, 0);
      c->VSSetShader(G.vsShadowMask.Get(), nullptr, 0);
      c->PSSetShader(G.psShadowMask.Get(), nullptr, 0);
      for (auto i : masks) draw(*i, true);
    };
    c->VSSetConstantBuffers(2, 1, G.pass.GetAddressOf());
    c->RSSetState(G.rShadow.Get()); c->OMSetDepthStencilState(G.dOn.Get(), 0);
    if (allShadows) for (int k = 0; k < 2; k++) {
      D3D11_VIEWPORT v{0, 0, 4096, 4096, 0, 1}; c->RSSetViewports(1, &v);
      c->ClearDepthStencilView(G.sd[k].Get(), D3D11_CLEAR_DEPTH, 1, 0);
      c->OMSetRenderTargets(0, 0, G.sd[k].Get());
      M = f + 16 * (k + 1); zcull = false;
      grovePass = 2 + k;
      castShadow(k ? G.vsS1.Get() : G.vsS0.Get(), 2);
    }
    c->RSSetState(G.rLamp.Get());
    grovePass = 4;
    if (allShadows) cast.insert(cast.begin(), S.lamp.begin(), S.lamp.end());
    for (auto& l : cast) if (l.c[3] >= 0 && l.c[3] < kLampShadows) {
      auto* d = G.ld[(int)l.c[3]].Get(); D3D11_VIEWPORT v{0, 0, (float)kLampSize, (float)kLampSize, 0, 1}; c->RSSetViewports(1, &v); c->ClearDepthStencilView(d, D3D11_CLEAR_DEPTH, 1, 0); c->OMSetRenderTargets(0, 0, d);
      c->UpdateSubresource(G.pass.Get(), 0, 0, l.m, 0, 0); M = l.m; zcull = true;
      castShadow(G.vsSL.Get(), 2 | 32);
    }
    M = f; zcull = true; grovePass = 0;
    memcpy(S.lastLVP, f + 16, 32 * sizeof(float));
    memcpy(S.shadowMotion, motion, sizeof(motion));
    S.shadowValid = true;
    G.lastShadowScene = G.activeSceneId;
  }
  if (f[123] > 0.f && S.cubeOld && S.cubeV) {   // 動かない背景だけを、周りの6方向へ描く
    S.cubeOld = false; float g[192]; ID3D11ShaderResourceView* sw[2] = {G.sv[0].Get(), G.sv[1].Get()}; c->OMSetRenderTargets(0, 0, 0); c->PSSetShaderResources(2, 2, sw); ID3D11ShaderResourceView* sy[3] = {S.skyV.Get(), S.lampsV.Get(), G.lsV.Get()}; c->PSSetShaderResources(10, 3, sy);
    for (int k = 0; k < 6; k++) {
      memcpy(g, f, sizeof(g)); memcpy(g, S.cubeM + k * 32, 64); memcpy(g + 48, S.cubeM + k * 32 + 16, 64); memcpy(g + 64, S.cubeM + 192, 12); g[104] = g[105] = (float)kCube; g[106] = 2.f / kCube; g[107] = 1; g[108] = 0; g[115] -= (float)lamps; g[112] = g[123] = g[131] = g[132] = g[154] = g[161] = g[191] = 0; c->UpdateSubresource(G.frame.Get(), 0, 0, g, 0, 0);
      float z0[4] = {}; D3D11_VIEWPORT v{0, 0, (float)kCube, (float)kCube, 0, 1}; c->RSSetViewports(1, &v); c->ClearRenderTargetView(S.cubeR[k].Get(), z0); c->ClearDepthStencilView(S.cubeD.Get(), D3D11_CLEAR_DEPTH, 1, 0); c->OMSetRenderTargets(1, S.cubeR[k].GetAddressOf(), S.cubeD.Get());
      c->RSSetState(G.rNone.Get()); c->OMSetDepthStencilState(G.dOff.Get(), 0); c->VSSetShader(G.vsQuad.Get(), 0, 0); c->PSSetShader(G.psSky.Get(), 0, 0); c->Draw(3, 0);
      c->OMSetDepthStencilState(G.dOn.Get(), 0); c->VSSetShader(G.vsMain.Get(), 0, 0); c->PSSetShader(surfacePS, 0, 0); M = g; zcull = true;
      for (auto& i : S.item) if (!(i.flags & 24) && !S.mesh[i.mesh].skinned) draw(i, true);
    }
    c->OMSetRenderTargets(0, 0, 0); c->GenerateMips(S.cubeV.Get()); c->UpdateSubresource(G.frame.Get(), 0, 0, f, 0, 0); M = f;
  }
  tick(1);
  float z[4] = {}; D3D11_VIEWPORT v{0, 0, (float)rt.ms.w, (float)rt.ms.h, 0, 1}; c->RSSetViewports(1, &v);
  const bool mirror = f[132] > 0.f || S.rim || S.emissionMask, lens = f[131] > 0.f;
  const bool gi = f[112] > 0.f, contact = f[191] > 0.f;
  const bool depthNeeded = contact || gi || mirror || lens || S.optics;
  const float bloom = f[64 + 4 * 8];
  if (!extras(rt, mirror, lens, depthNeeded, gi, contact, bloom > 0, px && !scaleOutput.mode)) return 0;
  ID3D11RenderTargetView* both[2] = {rt.ms.r.Get(), mirror ? rt.info.r.Get() : nullptr}; if (mirror) c->ClearRenderTargetView(both[1], z);
  c->OMSetRenderTargets(1, both, rt.dv.Get());
  c->ClearRenderTargetView(rt.ms.r.Get(), z); c->ClearDepthStencilView(rt.dv.Get(), D3D11_CLEAR_DEPTH, 1, 0);
  ID3D11ShaderResourceView* sv[2] = {G.sv[0].Get(), G.sv[1].Get()}; c->PSSetShaderResources(2, 2, sv);
  ID3D11ShaderResourceView* sx[4] = {S.skyV.Get(), S.lampsV.Get(), G.lsV.Get(), f[123]>1.5f ? S.environment.Get() : S.cubeV.Get()}; c->PSSetShaderResources(10, 4, sx);
  // 川の平均勾配 z=.009y に対してカメラを反転。水底を斜めの近接面で除く。
  // HDRは不透明面の合成まで空いているので、反射用に再利用する。
  const bool river = S.cells && f[163]==3 && f[92]==1 && f[154]==0 && f[66]>.009f*f[65];
  const float* plane=S.plane;
  bool planar=f[132]>0 && plane[0]*f[64]+plane[1]*f[65]+plane[2]*f[66]+plane[3]>.001f;
  for(int pass=0;pass<2;pass++) {
    const bool custom=pass==0;
    if(custom ? !planar : !river) continue;
    const bool full=!custom && S.fullRiver;
    if(custom && !rt.planar.t && !target(rt.planar,rt.w,rt.h,DXGI_FORMAT_R16G16B16A16_FLOAT,1)) return 0;
    // 波紋の幅で4点を混ぜる反射だけ出力解像度で1回描く。
    // 縮小前の主画面とは別の深度を使い、合成前の作業面を再利用する。
    if(!full) {
      if(!rt.riverDepth){
        D3D11_TEXTURE2D_DESC t{};t.Width=rt.w;t.Height=rt.h;
        t.MipLevels=t.ArraySize=t.SampleDesc.Count=1;
        t.Format=DXGI_FORMAT_D32_FLOAT;t.BindFlags=D3D11_BIND_DEPTH_STENCIL;
        ComPtr<ID3D11Texture2D> depth;
        if(bad(G.d->CreateTexture2D(&t,nullptr,&depth),"反射深度") ||
           bad(G.d->CreateDepthStencilView(depth.Get(),nullptr,&rt.riverDepth),"反射深度面"))return 0;
      }
      D3D11_VIEWPORT native{0,0,float(rt.w),float(rt.h),0,1};
      c->RSSetViewports(1,&native);
      c->ClearDepthStencilView(rt.riverDepth.Get(),D3D11_CLEAR_DEPTH,1,0);
      c->OMSetRenderTargets(1,(custom ? rt.planar : rt.half).r.GetAddressOf(),rt.riverDepth.Get());
    }
    float g[192]; memcpy(g,f,sizeof(g));
    if(!custom){
      const float d=.009f, k=2.f/(1+d*d);
      auto flip=[&](float& y,float& z){float u=k*(z-d*y);y+=u*d;z-=u;};
      flip(g[65],g[66]);
      for(int i=0;i<4;i++){
        flip(g[4*i+1],g[4*i+2]);
        flip(g[52+i],g[56+i]);
      }
    }else{
      auto h=plane;
      // 同次座標の反射行列 H で、VP を VP H、逆行列を H invVP に置き換える。
      const float d=h[0]*f[64]+h[1]*f[65]+h[2]*f[66]+h[3];
      for(int i=0;i<3;i++) g[64+i]-=2*h[i]*d;
      for(int i=0;i<4;i++){
        float t=0,u=0;
        for(int j=0;j<3;j++) t+=f[4*i+j]*h[j];
        for(int j=0;j<4;j++) u+=f[48+4*j+i]*h[j];
        for(int j=0;j<4;j++) g[4*i+j]-=2*t*h[j];
        for(int j=0;j<3;j++) g[48+4*j+i]-=2*u*h[j];
      }
    }
    g[132]=0;
    c->UpdateSubresource(G.frame.Get(),0,nullptr,g,0,0);
    c->RSSetState(G.rNone.Get()); c->OMSetDepthStencilState(G.dOff.Get(),0);
    c->VSSetShader(G.vsQuad.Get(),0,0); c->PSSetShader(G.psSky.Get(),0,0); c->Draw(3,0);
    // D3Dの近接面より奥、かつ鏡の表側だけを残す。鏡自体の再描画を防ぐ。
    if(custom){
      for(int j=0;j<4;j++) g[8+j]=.32f*plane[j];
      g[11]-=.00032f;
    }else{ g[8]=0;g[9]=-.32f*.009f;g[10]=.32f;g[11]=.004f; }
    c->UpdateSubresource(G.frame.Get(),0,nullptr,g,0,0);
    c->OMSetDepthStencilState(G.dOn.Get(),0);
    c->VSSetShader(G.vsMain.Get(),0,0); c->PSSetShader(surfacePS,0,0);
    M=g;
    for(auto& i:S.item) if(!(i.flags & (8|16|128)))draw(i,true);
    M=f;
    c->OMSetRenderTargets(0,nullptr,nullptr);
    if(full){
      c->ResolveSubresource(rt.hdr.t.Get(),0,rt.ms.t.Get(),0,DXGI_FORMAT_R16G16B16A16_FLOAT);
      c->ClearDepthStencilView(rt.dv.Get(),D3D11_CLEAR_DEPTH,1,0);
    }else c->RSSetViewports(1,&v);
    c->OMSetRenderTargets(1,both,rt.dv.Get());
    c->UpdateSubresource(G.frame.Get(),0,nullptr,f,0,0);
  }
  c->RSSetState(G.rNone.Get()); c->OMSetDepthStencilState(G.dOff.Get(), 0);
  c->VSSetShader(G.vsQuad.Get(), 0, 0); c->PSSetShader(G.psSky.Get(), 0, 0); c->Draw(3, 0);
  c->OMSetRenderTargets(mirror ? 2 : 1, both, rt.dv.Get());
  c->OMSetDepthStencilState(G.dOn.Get(), 0); c->VSSetShader(G.vsMain.Get(), 0, 0); c->PSSetShader(surfacePS, 0, 0);
  const bool ice = f[154]>0 && f[92]==1;
  auto opaque = [&](bool ground) {
    // 別の描画先や後処理をまたがない。除外した物を設定済みと数えない。
    const Matl* bound = nullptr;
    lastMesh=nullptr;
    ID3D11RasterizerState* raster = nullptr;
    for (auto& i : S.item) if (!(i.flags & 24) && (!ice || bool(i.flags & 256)==ground)) {
      auto state = (i.flags & 1) ? G.rNone.Get() : G.rBack.Get();
      if (state != raster) { flushStatic(); c->RSSetState(state); raster = state; }
      draw(i,true,&bound);
    }
    flushStatic();
  };
  const bool outside = ice && f[159]>0;
  if (outside) {
    if (!iceTargets()) return 0;
    float g[192]; memcpy(g,f,sizeof(g));
    const float half=f[159]*.5f;
    memset(g,0,16*sizeof(float)); memset(g+48,0,16*sizeof(float));
    g[0]=g[5]=1/half; g[3]=-f[156]/half; g[7]=-f[157]/half;
    g[10]=-1.f/128; g[11]=.5f+f[158]/128; g[15]=1;
    g[48]=g[53]=half; g[51]=f[156]; g[55]=f[157];
    g[58]=-128; g[59]=64+f[158]; g[63]=1;
    g[104]=g[105]=iceSide; g[106]=f[159]/iceSide; g[107]=g[108]=1;
    g[154]=g[132]=0;
    D3D11_VIEWPORT topView{0,0,iceSide,iceSide,0,1};
    c->RSSetViewports(1,&topView);
    c->ClearDepthStencilView(G.offIceD.Get(),D3D11_CLEAR_DEPTH,1,0);
    c->ClearRenderTargetView(G.offIce.r.Get(),z);
    c->OMSetRenderTargets(1,G.offIce.r.GetAddressOf(),G.offIceD.Get());
    c->UpdateSubresource(G.frame.Get(),0,nullptr,g,0,0);
    M=g; opaque(false); M=f;
    c->UpdateSubresource(G.frame.Get(),0,nullptr,f,0,0);
    c->RSSetViewports(1,&v);
    c->OMSetRenderTargets(mirror ? 2 : 1,both,rt.dv.Get());
  }
  opaque(false);
  if (ice) {
    // 地面以外の色と奥行きを保存。描画中の深度バッファと読み取り先を分離する。
    if (!rt.iceDepth.t && !target(rt.iceDepth,rt.ms.w,rt.ms.h,DXGI_FORMAT_R32_FLOAT,1)) return 0;
    c->OMSetRenderTargets(0,nullptr,nullptr);
    c->ResolveSubresource(rt.hdr.t.Get(),0,rt.ms.t.Get(),0,DXGI_FORMAT_R16G16B16A16_FLOAT);
    c->RSSetState(G.rNone.Get()); c->OMSetDepthStencilState(G.dOff.Get(),0);
    c->VSSetShader(G.vsQuad.Get(),nullptr,0);
    quad(G.psIceDepth.Get(),rt.iceDepth,{rt.depthV.Get()});
    c->PSSetShaderResources(4,1,&nullSrv);
    c->OMSetRenderTargets(mirror ? 2 : 1,both,rt.dv.Get());
    c->OMSetDepthStencilState(G.dOn.Get(),0);
    c->VSSetShader(G.vsMain.Get(),nullptr,0); c->PSSetShader(surfacePS,nullptr,0);
    ID3D11ShaderResourceView* layers[]={rt.hdr.s.Get(),rt.iceDepth.s.Get(),
        outside ? G.offIce.s.Get() : nullptr, outside ? G.offIceZ.Get() : nullptr};
    c->PSSetShaderResources(16,4,layers);
    c->PSSetShaderResources(20,1,S.iceTree.GetAddressOf());
    opaque(true);
    c->PSSetShaderResources(20,1,&nullSrv);
    ID3D11ShaderResourceView* off[4]={};
    c->PSSetShaderResources(16,4,off);
  }
  const float* lk = f + 64 + 4 * 7;
  if (lk[0] == 0 && lk[3] > 0) {
    c->RSSetState(G.rFront.Get()); c->VSSetShader(G.vsInk.Get(), 0, 0); c->PSSetShader(G.psInk.Get(), 0, 0);
    grovePass = 1;
    lastMesh=nullptr;
    const Matl* bound = nullptr;
    for (auto& i : S.item) if (!(i.flags & 28)) draw(i, true, &bound);
    flushStatic();
    grovePass = 0;
  }
  c->OMSetRenderTargets(1, both, rt.dv.Get());   // 透ける面は、面の情報を書かない
  c->OMSetBlendState(G.blend.Get(), 0, ~0u); c->OMSetDepthStencilState(G.dRead.Get(), 0);
  c->VSSetShader(G.vsMain.Get(), 0, 0); c->PSSetShader(surfacePS, 0, 0);
  auto alpha=[&](Item& i) {
    c->RSSetState((i.flags & 1) ? G.rNone.Get() : G.rBack.Get()); draw(i,true);
  };
  if(f[109]>0) {
    // 静的な半透明の背景だけを視線方向に遠い順にする。動く物の登録順は保つ。
    std::vector<std::pair<float,Item*>> layer;
    for(auto& i:S.item) if((i.flags&152)==8) {
      auto& m=S.mesh[i.mesh];
      if(m.skinned || m.moved) continue;
      float depth=0;
      for(int k=0;k<3;k++) depth+=(m.box.lo[k]+m.box.hi[k])*f[180+k];
      layer.emplace_back(depth,&i);
    }
    std::stable_sort(layer.begin(),layer.end(),[](auto& a,auto& b){return a.first>b.first;});
    auto it=layer.begin();
    for(auto& i:S.item) if((i.flags&152)==8) {
      auto& m=S.mesh[i.mesh];
      if(m.skinned || m.moved) alpha(i);
      else alpha(*(it++)->second);
    }
  } else for(auto& i:S.item) if((i.flags&24)==8) alpha(i);
  if (S.cells && f[92] != 2) {
    c->IASetInputLayout(nullptr);
    c->RSSetState(G.rNone.Get());
    c->VSSetShaderResources(16,1,S.flowV.GetAddressOf());
    c->VSSetShader(G.vsFlow.Get(),nullptr,0); c->PSSetShader(G.psFlow.Get(),nullptr,0);
    if(river)c->PSSetShaderResources(16,1,(S.fullRiver?rt.hdr:rt.half).s.GetAddressOf());
    c->Draw(6*(S.cells-1)*(S.cells-1),0);
    if(river)c->PSSetShaderResources(16,1,&nullSrv);
    if (S.crest || S.sheet) {
      c->PSSetShader(G.psCrest.Get(),nullptr,0);
      c->OMSetDepthStencilState(G.dOn.Get(),0);
      if (S.sheet) {
        c->VSSetShader(G.vsSheet.Get(),nullptr,0);
        if(S.waveArgs)c->DrawInstancedIndirect(S.waveArgs.Get(),16);
        else c->Draw(S.sheet,0);
      }
      c->VSSetShader(G.vsCrest.Get(),nullptr,0);
      if(S.waveArgs)c->DrawInstancedIndirect(S.waveArgs.Get(),0);
      else c->DrawInstanced(6*8*4,S.crest,0,0);
      c->OMSetDepthStencilState(G.dRead.Get(),0);
    }
  }
  if ((S.drops || S.particles) && f[92] != 2) {
    c->IASetInputLayout(nullptr);
    c->RSSetState(G.rNone.Get());
    c->VSSetShader(G.vsDrop.Get(),nullptr,0); c->PSSetShader(G.psDrop.Get(),nullptr,0);
    c->DrawInstanced(6,S.drops+S.particles,0,0);
  }
  const bool dry = !glow.empty() && vfxCount && f[112] > 0.f;
  if (dry) {
    if (!rt.dry.t && !target(rt.dry, rt.w, rt.h, DXGI_FORMAT_R16G16B16A16_FLOAT, 1)) return 0;
    c->OMSetBlendState(0, 0, ~0u); c->OMSetRenderTargets(0, 0, 0);
    c->ResolveSubresource(rt.hdr.t.Get(), 0, rt.ms.t.Get(), 0, DXGI_FORMAT_R16G16B16A16_FLOAT);
    c->IASetInputLayout(nullptr); c->RSSetState(G.rNone.Get()); c->OMSetDepthStencilState(G.dOff.Get(), 0);
    c->VSSetShader(G.vsQuad.Get(), 0, 0);
    quad(G.psDown.Get(), rt.dry, {rt.hdr.s.Get()});
    c->PSSetShaderResources(4, 1, &nullSrv);
    c->RSSetViewports(1, &v); c->OMSetRenderTargets(1, both, rt.dv.Get());
    c->OMSetBlendState(G.blend.Get(), 0, ~0u); c->OMSetDepthStencilState(G.dRead.Get(), 0);
  }
  if (vfxCount) {
    S.vfx->count = vfxCount; const bool bent = S.vfx->bent(); S.vfx->count = 0;
    if (bent) {   // 手前の髪・薄布は奥行きを書かないので、歪みの前後のために別の面へ描く
      if (!rt.veilD && !depthMap(rt.ms.w, rt.ms.h, rt.veilD, rt.veilV, "透ける物の奥行き")) return 0;
      c->OMSetRenderTargets(0, nullptr, rt.veilD.Get()); c->ClearDepthStencilView(rt.veilD.Get(), D3D11_CLEAR_DEPTH, 1, 0);
      c->OMSetDepthStencilState(G.dOn.Get(), 0); c->IASetInputLayout(G.il.Get());
      c->UpdateSubresource(G.pass.Get(), 0, nullptr, f, 0, 0); c->VSSetConstantBuffers(2, 1, G.pass.GetAddressOf());
      c->VSSetShader(G.vsShadowMask.Get(), nullptr, 0); c->PSSetShader(S.vfx->veilPS.Get(), nullptr, 0);
      for (auto& i : S.item) if ((i.flags & 152) == 8 && i.mat >= 0 && S.mat[i.mat].alpha >= .5f) {
        c->RSSetState((i.flags & 1) ? G.rNone.Get() : G.rBack.Get()); draw(i, true);
      }
      c->OMSetRenderTargets(1, both, rt.dv.Get()); c->OMSetDepthStencilState(G.dRead.Get(), 0);
    }
    bool onLand = false; for (unsigned k = 0; k < vfxCount; k++) onLand |= S.vfx->layers[k].land;
    if (onLand) {   // VX35 地面へ貼る模様を、人物に乗せない。骨で動く物だけの奥行きを別に描く
      if (!rt.actorD && !depthMap(rt.ms.w, rt.ms.h, rt.actorD, rt.actorV, "人物の奥行き")) return 0;
      c->OMSetRenderTargets(0, nullptr, rt.actorD.Get()); c->ClearDepthStencilView(rt.actorD.Get(), D3D11_CLEAR_DEPTH, 1, 0);
      c->OMSetDepthStencilState(G.dOn.Get(), 0); c->IASetInputLayout(G.il.Get());
      c->UpdateSubresource(G.pass.Get(), 0, nullptr, f, 0, 0); c->VSSetConstantBuffers(2, 1, G.pass.GetAddressOf());
      c->VSSetShader(G.vsShadowMask.Get(), nullptr, 0); c->PSSetShader(nullptr, nullptr, 0);
      for (auto& i : S.item) if (!(i.flags & (16 | 128)) && S.mesh[i.mesh].skinned) { c->RSSetState(G.rNone.Get()); draw(i, true); }
      c->OMSetRenderTargets(1, both, rt.dv.Get()); c->OMSetDepthStencilState(G.dRead.Get(), 0);
    }
    if (!shadeVfx(*S.vfx, vfxCount, rt, f)) return 0;
    drawVfx(*S.vfx, vfxCount, rt);
  }
  c->OMSetBlendState(0, 0, ~0u); c->OMSetRenderTargets(0, 0, 0);
  c->ResolveSubresource(rt.hdr.t.Get(), 0, rt.ms.t.Get(), 0, DXGI_FORMAT_R16G16B16A16_FLOAT);
  c->RSSetState(G.rNone.Get()); c->OMSetDepthStencilState(G.dOff.Get(), 0); c->VSSetShader(G.vsQuad.Get(), 0, 0);
  tick(2);
  if(S.useLighting) c->PSSetConstantBuffers(5,1,S.lighting.GetAddressOf());
  quad(G.psDown.Get(), rt.half, {rt.hdr.s.Get()});
  if (depthNeeded) quad(G.psDepth.Get(), rt.ld, {rt.depthV.Get()});
  if (gi) {              // 画面に写っている面からの照り返し
    // VFXの描画後に専用データを割り当てる。
    c->PSSetConstantBuffers(4,1,S.bounceObjects.GetAddressOf());
    c->PSSetConstantBuffers(7,1,S.bounceShade.GetAddressOf());
    c->PSSetShaderResources(22,1,S.bounceTree.GetAddressOf());
    ID3D11ShaderResourceView* previous=nullptr;
    for(int b=0;b<S.bounces;b++){
      if(b && S.bounceObjects){
        if(!G.psRelay){g_err="moving_bounce.hlsl をDLLと同じ版にしてください";return 0;}
        auto& dst=rt.relay[(b-1)&1];
        if(!dst.s && !target(dst,48,1,DXGI_FORMAT_R16G16B16A16_FLOAT,1))return 0;
        quad(G.psRelay.Get(),dst,{previous});
        previous=dst.s.Get();
      }
      if(b) quad(G.psIndirect.Get(),rt.g2,{(dry?rt.dry:rt.half).s.Get(),rt.g1.s.Get()});
      quad(G.psBounce.Get(),rt.g1,{rt.ld.s.Get(),b?rt.g2.s.Get():(dry?rt.dry:rt.half).s.Get(),previous});
      quad(G.psGX.Get(),rt.g2,{rt.g1.s.Get()});
      quad(G.psGY.Get(),rt.g1,{rt.g2.s.Get()});
    }
  }
  if (contact) {   // 近くの柔らかい陰
    if(S.useAO){
      if(!G.aoCS) {g_err="XeGTAOがありません";return 0;}
      if(!rt.aoOut[1]){
        if(!target(rt.ltAO,rt.w,rt.h,DXGI_FORMAT_R32_UINT,1,true) ||
           !target(rt.ltEdges,rt.w,rt.h,DXGI_FORMAT_R8_UNORM,1,true)) return 0;
        if(bad(G.d->CreateUnorderedAccessView(rt.ltAO.t.Get(),nullptr,&rt.aoOut[0]),"AO") ||
           bad(G.d->CreateUnorderedAccessView(rt.ltEdges.t.Get(),nullptr,&rt.aoOut[1]),"AO境界"))return 0;
      }
      c->OMSetRenderTargets(0,nullptr,nullptr);
      ID3D11UnorderedAccessView* out[2]={rt.aoOut[0].Get(),rt.aoOut[1].Get()};
      c->CSSetShader(G.aoCS.Get(),nullptr,0);
      c->CSSetConstantBuffers(0,1,G.frame.GetAddressOf());
      c->CSSetSamplers(0,1,G.s2.GetAddressOf());
      c->CSSetShaderResources(0,1,rt.ld.s.GetAddressOf());
      c->CSSetUnorderedAccessViews(0,2,out,nullptr);
      c->Dispatch((rt.w+7)/8,(rt.h+7)/8,1);
      out[0]=out[1]=nullptr;
      c->CSSetUnorderedAccessViews(0,2,out,nullptr);
      c->CSSetShaderResources(0,1,&nullSrv);
      c->PSSetShaderResources(27,1,rt.ltAO.s.GetAddressOf());
    }
    quad(G.psNear.Get(), rt.n1, {rt.ld.s.Get()});
    quad(G.psSX.Get(), rt.n2, {rt.n1.s.Get()}); quad(G.psSY.Get(), rt.n1, {rt.n2.s.Get()});
  }
  tick(3);
  // 接触陰が無い場合は g1 がまだ描画先。解除しないと D3D11 が t8 を NULL にする。
  c->OMSetRenderTargets(0,nullptr,nullptr);
  c->PSSetShaderResources(8, 1, rt.g1.s.GetAddressOf());
  RT* pic = &rt.half;
  if (mirror || lens) {
    if (mirror) {
      c->PSSetConstantBuffers(8,1,S.roomInfo.GetAddressOf());
      c->PSSetShaderResources(30,1,S.rooms.GetAddressOf());
      if(planar)c->PSSetShaderResources(29,1,rt.planar.s.GetAddressOf());
      quad(G.psReflect.Get(), rt.refl, {rt.ld.s.Get(), rt.half.s.Get(), nullptr, rt.infoV.Get()});
      if(planar){ ID3D11ShaderResourceView* empty=nullptr; c->PSSetShaderResources(29,1,&empty); }
      c->PSSetShaderResources(25,1,rt.infoV.GetAddressOf());
      c->PSSetShaderResources(26,1,rt.ld.s.GetAddressOf());
    }
    c->PSSetShaderResources(8, 1, rt.g1.s.GetAddressOf()); quad(G.psCompose.Get(), rt.comp, {rt.half.s.Get(), mirror ? rt.refl.s.Get() : nullptr, nullptr, rt.n1.s.Get()}); pic = &rt.comp;
    if (lens) { quad(G.psLens.Get(), rt.wide, {rt.ld.s.Get(), rt.comp.s.Get()}); pic = &rt.wide; }
  }
  if(S.optics){
    if(!rt.ltOptical.t && !target(rt.ltOptical,rt.w,rt.h,DXGI_FORMAT_R16G16B16A16_FLOAT,1))return 0;
    c->PSSetShaderResources(26,1,rt.ld.s.GetAddressOf());
    c->PSSetShaderResources(2,2,sv);
    c->PSSetShaderResources(10,4,sx);
    quad(G.psOptics.Get(),rt.ltOptical,{pic->s.Get()});
    pic=&rt.ltOptical;
  }
  if (bloom > 0.f) {
    quad(G.psBright.Get(), rt.b2, {pic->s.Get()});
    quad(G.psBX.Get(), rt.b1, {rt.b2.s.Get()});
    quad(G.psBY.Get(), rt.b2, {rt.b1.s.Get()});
    quad(G.psBX.Get(), rt.b4, {rt.b2.s.Get()});
    quad(G.psBY.Get(), rt.b3, {rt.b4.s.Get()});
    quad(G.psFinal.Get(), rt.out, {pic->s.Get(), rt.b2.s.Get(), rt.b3.s.Get(), rt.n1.s.Get()});
  } else {
    quad(G.psFinal.Get(), rt.out, {pic->s.Get(), nullptr, nullptr, rt.n1.s.Get()});
  }
  if(S.capture){
    if(!rt.linear.t && !target(rt.linear,rt.w,rt.h,DXGI_FORMAT_R16G16B16A16_FLOAT,1))return 0;
    if(!S.linearCopy || S.linearW!=rt.w || S.linearH!=rt.h){
      S.linearCopy.Reset();
      D3D11_TEXTURE2D_DESC desc{}; rt.linear.t->GetDesc(&desc);
      desc.Usage=D3D11_USAGE_STAGING; desc.BindFlags=0; desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
      if(bad(G.d->CreateTexture2D(&desc,nullptr,&S.linearCopy),"線形HDR転送"))return 0;
    }
    c->PSSetShaderResources(28,1,rt.half.s.GetAddressOf());
    quad(G.psLinear.Get(),rt.linear,{pic->s.Get(),bloom>0?rt.b2.s.Get():nullptr,bloom>0?rt.b3.s.Get():nullptr,rt.n1.s.Get()});
    c->OMSetRenderTargets(0,nullptr,nullptr);
    c->CopyResource(S.linearCopy.Get(),rt.linear.t.Get());
    S.linearW=rt.w; S.linearH=rt.h;
  }
  if(S.history && !temporalFrame(S,rt,f)) return 0;
  if(scaleOutput.mode>=3) {
    if(!reconstruct(S,rt,f)) return 0;
  } else if(scaleOutput.mode) scaleOutput.apply(rt.out);
  tick(4); if (G.timing) c->End(G.clockSpan.Get());
  if (!px) return 1;   // 窓へ出すときは読み戻さない
  if(scaleOutput.mode && !scaleOutput.staging()) return 0;
  auto& picture=scaleOutput.mode ? scaleOutput.out : rt.out;
  auto stage=scaleOutput.mode ? scaleOutput.read.Get() : rt.stage.Get();
  c->OMSetRenderTargets(0,nullptr,nullptr);
  c->CopyResource(stage, picture.t.Get());
  D3D11_MAPPED_SUBRESOURCE m;
  if (bad(c->Map(stage, 0, D3D11_MAP_READ, 0, &m), "画像を読み出せません")) return 0;
  for (int y = 0; y < picture.h; y++) {
    auto s = (uint8_t*)m.pData + y * m.RowPitch; auto o = px + (size_t)y * picture.w * 3;
    rgbRow(s,o,picture.w);
  }
  c->Unmap(stage, 0);
  if (G.timing) {
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT q{}; UINT64 t[5] = {}; while (c->GetData(G.clockSpan.Get(), &q, sizeof(q), 0) == S_FALSE) SwitchToThread();
    for (int k = 0; k < 5; k++) while (c->GetData(G.clock[k].Get(), &t[k], 8, 0) == S_FALSE) SwitchToThread();
    if (!q.Disjoint) for (int k = 0; k < 4; k++) G.gpuMs[k] = (float)((t[k + 1] - t[k]) * 1e3 / q.Frequency);
  }
  return 1;
}

ID3D11Device* hc_device() { return G.d.Get(); }
ID3D11DeviceContext* hc_context() { return G.c.Get(); }
API int hr_render(const float* f, uint8_t* px, int shadowsOnce) {
  scaleOutput.mode=0;
  return renderFrame(f,px,shadowsOnce);
}
API int hr_upscale(const float* f,uint8_t* px,int shadowsOnce,int w,int h,int method,float stops,const wchar_t* file) {
  if(!scaleOutput.setup(w,h,method,stops,file)) return 0;
  return renderFrame(f,px,shadowsOnce);
}
// GR08試験用。中間画像は表示だけで使用し、記録用の読み戻しには混ぜない。
API int hr_generate(int method) {
  if(method<0 || method>2) return 0;
  scaleOutput.generate=method;
  scaleOutput.ready=scaleOutput.selected=false;
  return 1;
}
API int hr_intermediate(int on) {
  scaleOutput.selected=on && scaleOutput.ready;
  return !on || scaleOutput.selected;
}
API int hr_display_pixels(int w,int h,uint8_t* rgba) {
  if(!rgba || scaleOutput.mode!=5 || scaleOutput.out.w!=w || scaleOutput.out.h!=h || !scaleOutput.staging()) return 0;
  auto& src=scaleOutput.selected?scaleOutput.intermediate:scaleOutput.out;
  G.c->OMSetRenderTargets(0,nullptr,nullptr);
  auto stage=scaleOutput.read.Get();
  G.c->CopyResource(stage,src.t.Get());
  D3D11_MAPPED_SUBRESOURCE data{};
  if(FAILED(G.c->Map(stage,0,D3D11_MAP_READ,0,&data))) return 0;
  for(int y=0;y<h;y++) memcpy(rgba+4*w*y,(uint8_t*)data.pData+data.RowPitch*y,4*w);
  G.c->Unmap(stage,0);
  return 1;
}
ID3D11Texture2D* hc_picture(int* w, int* h) {
  if (G.rtIdx < 0) return nullptr;
  auto& pic=scaleOutput.selected?scaleOutput.intermediate:(scaleOutput.mode ? scaleOutput.out : G.rtCache[G.rtIdx].out);
  *w=pic.w; *h=pic.h; return pic.t.Get();
}

API void hr_show(int mesh, int on) { Scene* sp = curScene(); if (!sp) return; for (auto& i : sp->item) if (i.mesh == mesh) i.flags = on ? i.flags & ~128 : i.flags | 128; sp->shadowValid = false; }   // 部品を一時的に隠す
API void hr_clear() { Scene* sp = curScene(); if (!sp) return; clearScene(*sp); if (G.lastShadowScene == G.activeSceneId) G.lastShadowScene = -1; }

// ------------------------------------------------------------ 面の木（光線・最近点）
#include "halo_tree.inl"
#include "halo_readback.inl"

#include "halo_footprint.inl"
#include "flow_compute.inl"
#include "rain_compute.inl"
#include "crest_compute.inl"
#include "resident_fx.inl"
#include "resident_ground.inl"
#include "ground_split.inl"

// 地形と建物、各移動体の原形を同じ不変バッファへ。頂点の転送は生成時だけ。
// 各節の lo.w は部分木直後の行、hi.w は葉にある面数。float の整数精度内に制限する。
API int hr_bounce_meshes(int count,Tree* const* trees) try {
  auto s=curScene();
  if(!s||count<1||count>17||!trees)return 0;
  struct Row{float x,y,z,w;};
  size_t rows=count;
  for(int i=0;i<count;i++)if(auto tree=trees[i])rows+=2*tree->n.size()+tree->t.size();
  if(rows>16000000){g_err="間接光の遮蔽表が1600万行を超えました";return 0;}
  std::vector<Row> data(count);
  data.reserve(rows);
  for(int i=0;i<count;i++){
    auto t=trees[i];if(!t||t->n.empty())continue;
    data[i].x=float(data.size());
    auto emit=[&](auto&& self,int k)->void{
      const auto& node=t->n[k];
      auto lo=node.lo,hi=node.hi;
      size_t head=data.size();
      data.push_back({float(lo[0]),float(lo[1]),float(lo[2]),0});
      data.push_back({float(hi[0]),float(hi[1]),float(hi[2]),float(std::max(0,node.b))});
      if(node.b>0){
        for(int j=node.a;j<node.a+node.b;j++){
          int f=3*t->order[j];
          auto p=t->p[t->t[f]];
          for(auto q:{p,t->p[t->t[f+1]]-p,t->p[t->t[f+2]]-p})
            data.push_back({float(q.x),float(q.y),float(q.z),0});
        }
      }else{self(self,node.a);self(self,-node.b);}
      data[head].w=float(data.size());
    };
    emit(emit,0);
  }
  D3D11_BUFFER_DESC desc{};
  desc.ByteWidth=UINT(data.size()*sizeof(Row));desc.StructureByteStride=sizeof(Row);
  desc.Usage=D3D11_USAGE_IMMUTABLE;desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
  desc.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
  D3D11_SUBRESOURCE_DATA src{data.data(),0,0};
  ComPtr<ID3D11Buffer> buf;
  ComPtr<ID3D11ShaderResourceView> view;
  if(bad(G.d->CreateBuffer(&desc,&src,&buf),"間接光の遮蔽表")||
     bad(G.d->CreateShaderResourceView(buf.Get(),nullptr,&view),"間接光の遮蔽参照"))return 0;
  s->bounceTree=view;
  return 1;
}catch(...){g_err="間接光の遮蔽表を作成できません";return 0;}
#include "resident_flow.inl"
#include "crest_sheet.inl"
