// SPDX-License-Identifier: LicenseRef-Lida
// OS06 SDL_GPU で描く。halo_core.cpp の描画と同じ名前・同じ引数・同じ順番。Linux・macOS 用で、Windows では照合に使う。
// 未対応の機能（水と雨のGPU計算、DLSS・FSR3、GPUの時計）の関数は置かない。水と雨は halo/world/fluid.py がCPUで計算する。呼ぶ側は「無い」と分かる。
// 資源は Direct3D 版と同じ番号（t・b・s）で扱い、シェーダーごとの割当は bin/gpu/shaders.bin から読む。
#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64; typedef unsigned UINT;
struct Vtx { float p[3], n[3], sn[3], uv[2], c[4], ink, w[4]; u8 j[4]; };
static_assert(sizeof(Vtx) == 84, "頂点の並び");
struct Chunk { UINT start, count; float lo[3], hi[3]; bool farAway = false, simple = false; };
#include "halo_view.h"

static std::string g_err, g_last;
struct Fail { std::string s; };
[[noreturn]] static void fail(const std::string& s) { throw Fail{s}; }
template <class T> static T* ok(T* p, const char* what) { if (!p) fail(std::string(what) + ": " + SDL_GetError()); return p; }
static void ok(bool b, const char* what) { if (!b) fail(std::string(what) + ": " + SDL_GetError()); }
template <class F, class R> static R guard(R bad, F f) { try { return f(); } catch (const Fail& e) { g_err = e.s; } catch (const std::exception& e) { g_err = e.what(); } return bad; }
API const char* hc_error() { g_last = g_err; g_err.clear(); return g_last.c_str(); }
API int hg_version() { return 1; }   // halo/core/gpu.py の VERSION と同じ番号

using Tex = SDL_GPUTexture; using Buf = SDL_GPUBuffer; using Fmt = SDL_GPUTextureFormat; using Pipe = SDL_GPUGraphicsPipeline;
static constexpr Fmt HDR = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, D32 = SDL_GPU_TEXTUREFORMAT_D32_FLOAT, RGBA8 = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, R32 = SDL_GPU_TEXTUREFORMAT_R32_FLOAT, RG16 = SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT, INFO = SDL_GPU_TEXTUREFORMAT_R10G10B10A2_UNORM;
static constexpr u32 READ = SDL_GPU_TEXTUREUSAGE_SAMPLER, COLOR = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET, DEPTH = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET, STORE = SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ;
static constexpr int kIce = 1024, kMaxBones = 256, kLamps = 128, kLampShadows = 4, kLampSize = 2048, kShadow = 4096, kCube = 256, kMaxRT = 4;
struct Slot { u32 kind, reg, set, at, dim, layers, ms; };
struct Shader { SDL_GPUShader* s = nullptr; std::vector<Slot> tex, buf, uni; std::vector<u32> samp; };
struct RT { Tex* t = nullptr; int w = 0, h = 0; Fmt f = HDR; };
struct RTSet { int w = 0, h = 0, ss = 0; u64 used = 0; RT ms, depth, hdr, half, b1, b2, b3, b4, out, ld, n1, n2, g1, g2, info, refl, comp, wide, planar, planarD, optical, relay[2], iceDepth, dry, ao, edges, veil, actor; };
struct Mesh { Buf *vb = nullptr, *ib = nullptr, *inst = nullptr, *fix = nullptr, *prior = nullptr; int kind = 0; std::vector<Chunk> groups;   // kind：1 草の株 2 木と岩。inst は配置、fix は形と丸め補正
  UINT nv = 0, ni = 0; std::vector<float> p; std::vector<u32> i; bool moved = false, skinned = false, tested = false, changed = false; Chunk box{}; };
struct Item { int mesh; UINT start, count; int mat, flags; std::vector<Chunk> part; };
struct Matl { float cb[40], finish[16] = {}; int tex, nrm, orm; bool cutout; u64 ver; };
struct Lamp { float p[4], c[4], m[16]; };
struct Scene {
  std::vector<Mesh> mesh; std::vector<Item> item; std::vector<Matl> mat; std::vector<Tex*> tex; std::vector<Lamp> lamp; Buf *bones = nullptr, *lamps = nullptr, *shade = nullptr; Tex *sky = nullptr, *cube = nullptr;
  float boneBuf[kMaxBones * 12] = {}, lastLVP[32] = {}, motion[13] = {}, cubeM[196] = {}; int boneCount = -1; bool cubeOld = false, shadowValid = false, moving = false, shaded = false; std::vector<float> objects; ViewFilter view;
  // 雨・足跡・氷・水
  Buf *flow = nullptr, *ice = nullptr; int cells = 0, particles = 0, crest = 0, sheet = 0, capacity = 0, drops = 0; bool weathered = false; float weather[1024] = {};   // 後ろは VX32 体の効果172と VX35 風76
 
  // 追加の照明（lighting.json）
  Buf *light = nullptr, *tree = nullptr; Tex *ltc[2] = {}, *caustic = nullptr, *env = nullptr, *rooms = nullptr, *linear = nullptr; float roomInfo[68] = {}, plane[4] = {}; int trees = 0, bounces = 1, linearW = 0, linearH = 0; bool lit = false, ao = false, rim = false, emission = false, optics = false, capture = false;
};
struct Copy { Buf* b; Tex* t; u32 at, n, w, h, layer, from, level = 0, deep = 1; };
// 効果（VFX）。層は毎コマ渡され、次の1コマだけに使う
struct FxLayer { float set[64], look[32]; Buf* spans = nullptr; Tex* gas = nullptr; int capacity = 0, cells = 0, count = 0; bool soft = false, bend = false, paint = true, skin = false, add = false; int model = -1; bool clear = false; float shade = 0, lo[3] = {}, hi[3] = {}; };
struct Fx { std::vector<FxLayer> layer; u32 count = 0; std::vector<Lamp> glow, cast; Tex *maps = nullptr, *castMap = nullptr; Buf* model[16] = {}; int corners[16] = {}; };
static constexpr int kCast = 2048;   // 立体の粒の影の面
static std::map<struct Scene*, Fx> g_fx;
// 時間方向の処理。前のコマの値は場面ごとに持つ（本体は engine/halo_temporal.inl）
struct Past { RT velocity, prev, next; Buf* bones = nullptr; float data[36] = {}; bool valid = false; int mode = 0; };
static std::map<struct Scene*, Past> g_past;
struct Scale { int method = 0, w = 0, h = 0; float args[8] = {}; };
static struct Gpu {
  SDL_GPUDevice* d = nullptr; std::string card, driver; std::map<std::string, Shader> sh; std::map<std::string, Pipe*> pipe; std::map<int, std::unique_ptr<Scene>> scenes; int next = 1, active = 0, lastShadow = -1; std::vector<RTSet> rt; int rtIdx = -1; u64 tick = 0, ver = 1;
  RT up, upMid, shown; Tex *over = nullptr; int overW = 0, overH = 0, paced = -1; Tex *sd[2] = {}, *ls = nullptr, *cubeD = nullptr, *black = nullptr, *array = nullptr, *cube = nullptr, *cubes = nullptr, *multi = nullptr, *iceC = nullptr, *iceD = nullptr; SDL_GPUComputePipeline* aoCS = nullptr; Buf* blank = nullptr; SDL_GPUSampler* s[3] = {}; SDL_GPUTransferBuffer* down = nullptr; u32 downSize = 0;
  std::vector<u8> pend; std::vector<Copy> copy; std::vector<Tex*> mips; std::vector<Tex*> deadT; std::vector<Buf*> deadB;
} G;
static Scene& cur() { auto i = G.scenes.find(G.active); if (i == G.scenes.end()) fail("シーンが未設定です"); return *i->second; }
static Tex* image(Fmt f, int w, int h, u32 use, u32 levels = 1, int samples = 1, SDL_GPUTextureType t = SDL_GPU_TEXTURETYPE_2D, u32 layers = 1) {
  SDL_GPUTextureCreateInfo c{}; c.type = t; c.format = f; c.usage = use; c.width = w; c.height = h; c.layer_count_or_depth = layers; c.num_levels = levels; c.sample_count = samples == 4 ? SDL_GPU_SAMPLECOUNT_4 : SDL_GPU_SAMPLECOUNT_1; return ok(SDL_CreateGPUTexture(G.d, &c), "画像を作れません"); }
static Buf* buffer(u32 n, u32 use) { SDL_GPUBufferCreateInfo c{}; c.usage = use; c.size = (n + 15) / 16 * 16; if (!c.size) c.size = 16; return ok(SDL_CreateGPUBuffer(G.d, &c), "バッファを作れません"); }
static u32 levels(int w, int h) { u32 n = 1; while ((w | h) >> n) n++; return n; }

// ---- 転送。ためておき、描く直前か 256 MB ごとにまとめて送る ----
static void flush() {
  if (G.copy.empty() && G.mips.empty()) return;
  SDL_GPUTransferBuffer* t = nullptr;
  if (!G.pend.empty()) { SDL_GPUTransferBufferCreateInfo i{SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, (u32)G.pend.size(), 0}; t = ok(SDL_CreateGPUTransferBuffer(G.d, &i), "転送領域を作れません"); memcpy(ok(SDL_MapGPUTransferBuffer(G.d, t, false), "転送領域"), G.pend.data(), G.pend.size()); SDL_UnmapGPUTransferBuffer(G.d, t); }
  auto c = ok(SDL_AcquireGPUCommandBuffer(G.d), "命令"); auto p = SDL_BeginGPUCopyPass(c);
  for (auto& k : G.copy) if (k.b) { SDL_GPUTransferBufferLocation s{t, k.from}; SDL_GPUBufferRegion r{k.b, k.at, k.n}; SDL_UploadToGPUBuffer(p, &s, &r, false); }
    else { SDL_GPUTextureTransferInfo s{t, k.from, 0, 0}; SDL_GPUTextureRegion r{k.t, k.level, k.layer, 0, 0, 0, k.w, k.h, k.deep}; SDL_UploadToGPUTexture(p, &s, &r, false); }
  SDL_EndGPUCopyPass(p); for (auto m : G.mips) SDL_GenerateMipmapsForGPUTexture(c, m);
  bool sent = SDL_SubmitGPUCommandBuffer(c); if (t) SDL_ReleaseGPUTransferBuffer(G.d, t); G.pend.clear(); G.copy.clear(); G.mips.clear(); ok(sent, "転送できません"); }
static u32 stage(const void* d, size_t n) { if (G.pend.size() + n > (256u << 20)) flush(); size_t at = (G.pend.size() + 15) / 16 * 16; G.pend.resize(at + n); memcpy(G.pend.data() + at, d, n); return (u32)at; }
static void put(Buf* b, u32 at, const void* d, u32 n) { if (!n) return; u32 f = stage(d, n); G.copy.push_back({b, nullptr, at, n, 0, 0, 0, f}); }
static void put(Tex* t, const void* d, u32 n, u32 w, u32 h, u32 layer = 0, u32 level = 0, u32 deep = 1) { u32 f = stage(d, n); G.copy.push_back({nullptr, t, 0, n, w, h, layer, f, level, deep}); }
static void drop(Tex*& t) { if (t) { if (!G.copy.empty() || !G.mips.empty()) flush(); SDL_ReleaseGPUTexture(G.d, t); } t = nullptr; }
static void drop(Buf*& b) { if (b) { if (!G.copy.empty()) flush(); SDL_ReleaseGPUBuffer(G.d, b); } b = nullptr; }
static void drop(RTSet& r) { if (r.out.t && G.shown.t == r.out.t) G.shown = {}; for (RT* t : {&r.ms, &r.depth, &r.hdr, &r.half, &r.b1, &r.b2, &r.b3, &r.b4, &r.out, &r.ld, &r.n1, &r.n2, &r.g1, &r.g2, &r.info, &r.refl, &r.comp, &r.wide, &r.planar, &r.planarD, &r.optical, &r.relay[0], &r.relay[1], &r.iceDepth, &r.dry, &r.ao, &r.edges, &r.veil, &r.actor}) drop(t->t); r = {}; }
static void dropLight(Scene& s) { drop(s.light); for (auto& t : s.ltc) drop(t); drop(s.caustic); drop(s.env); drop(s.rooms); drop(s.linear); }
static void drop(Mesh& m) { drop(m.vb); drop(m.ib); drop(m.inst); drop(m.fix); drop(m.prior); }
static void dropPast(Scene& s) { auto i = g_past.find(&s); if (i == g_past.end()) return; auto& p = i->second; drop(p.velocity.t); drop(p.prev.t); drop(p.next.t); drop(p.bones); for (auto& m : s.mesh) drop(m.prior); g_past.erase(i); }
static void dropFx(Scene& s) { auto i = g_fx.find(&s); if (i == g_fx.end()) return; for (auto& a : i->second.layer) { drop(a.spans); drop(a.gas); } drop(i->second.maps); drop(i->second.castMap); for (auto& m : i->second.model) drop(m); g_fx.erase(i); }
static void wipe(Scene& s) { dropFx(s); dropPast(s); drop(s.flow); drop(s.ice); for (auto& m : s.mesh) drop(m); for (auto& t : s.tex) drop(t); drop(s.sky); drop(s.cube); drop(s.tree); Scene n; n.bones = s.bones; n.lamps = s.lamps; n.shade = s.shade; n.light = s.light; for (int k = 0; k < 2; k++) n.ltc[k] = s.ltc[k]; n.caustic = s.caustic; n.env = s.env; n.rooms = s.rooms; n.linear = s.linear; memcpy(n.roomInfo, s.roomInfo, sizeof(n.roomInfo)); memcpy(n.plane, s.plane, 16); n.bounces = s.bounces; n.linearW = s.linearW; n.linearH = s.linearH; n.lit = s.lit; n.ao = s.ao; n.rim = s.rim; n.emission = s.emission; n.optics = s.optics; n.capture = s.capture; s = std::move(n); }
static RT target(int w, int h, Fmt f, u32 use = READ | COLOR, int samples = 1) { return {image(f, w, h, use, 1, samples), w, h, f}; }

// ---- 開始 ----
static std::vector<u8> g_pack;
API int hg_shaders(const u8* p, int n) { g_pack.assign(p, p + n); return 1; }
static void readShaders() {
  const u8 *p = g_pack.data(), *e = p + g_pack.size(); auto u = [&] { if (p + 4 > e) fail("シェーダーの束が途中で切れています"); u32 x; memcpy(&x, p, 4); p += 4; return x; };
  if (g_pack.size() < 8 || u() != 0x31475348) fail("シェーダーの束の形式が違います"); u32 n = u();
  while (n--) { if (p + 32 > e) fail("シェーダーの束が途中で切れています"); std::string name((const char*)p, strnlen((const char*)p, 32)); p += 32; u32 size = u(), slots = u(); Shader r; std::map<u32, u32> P;
    for (u32 k = 0; k < slots; k++) { Slot s; for (u32* q : {&s.kind, &s.reg, &s.set, &s.at, &s.dim, &s.layers, &s.ms}) *q = u(); (s.kind == 'T' ? r.tex : s.kind == 'S' ? r.buf : r.uni).push_back(s); if (s.kind == 'P') { r.uni.pop_back(); P[s.at] = s.reg; } }
    if (p + size > e) fail("シェーダーの束が途中で切れています"); for (u32 k = 0; k < r.tex.size(); k++) r.samp.push_back(P.count(k) ? P[k] : 2);
    SDL_GPUShaderCreateInfo c{}; c.code = p; c.code_size = size; c.entrypoint = name.c_str(); c.format = SDL_GPU_SHADERFORMAT_SPIRV; c.stage = name.rfind("VS", 0) == 0 || (name.size() > 2 && name.compare(name.size() - 2, 2, "VS") == 0) ? SDL_GPU_SHADERSTAGE_VERTEX : SDL_GPU_SHADERSTAGE_FRAGMENT; c.num_samplers = r.tex.size(); c.num_storage_buffers = r.buf.size(); c.num_uniform_buffers = r.uni.size(); r.s = ok(SDL_CreateGPUShader(G.d, &c), name.c_str()); p += size; G.sh[name] = r; } }
static Scene* fresh() { auto s = std::make_unique<Scene>(); s->bones = buffer(sizeof(s->boneBuf), STORE); s->lamps = buffer(sizeof(Lamp) * kLamps, STORE); s->shade = buffer((4 + 96 * 12 + 96 * 8) * 4, STORE); int id = G.scenes.empty() ? 0 : G.next++; auto p = s.get(); G.scenes[id] = std::move(s); G.active = id; return p; }
API int hr_open(const void*) { return guard(0, [] {
  if (G.d) return 1; if (g_pack.empty()) fail("シェーダーの束が渡されていません");
  if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) { SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen"); ok(SDL_InitSubSystem(SDL_INIT_VIDEO), "画面の準備ができません"); }   // 画面の無い端末
  G.d = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, SDL_getenv("HALO_GPU_DEBUG") != nullptr, "vulkan"); if (!G.d) fail(std::string("Vulkan 対応のGPUが見つかりません。ドライバーを確認してください: ") + SDL_GetError());
  try { G.driver = SDL_GetGPUDeviceDriver(G.d); G.card = SDL_GetStringProperty(SDL_GetGPUDeviceProperties(G.d), SDL_PROP_GPU_DEVICE_NAME_STRING, "?"); readShaders();
    for (auto& t : G.sd) t = image(D32, kShadow, kShadow, READ | DEPTH); G.ls = image(D32, kLampSize, kLampSize, READ | DEPTH, 1, 1, SDL_GPU_TEXTURETYPE_2D_ARRAY, kLampShadows);
    G.black = image(RGBA8, 1, 1, READ); G.array = image(RGBA8, 1, 1, READ, 1, 1, SDL_GPU_TEXTURETYPE_2D_ARRAY, 2); G.cube = image(RGBA8, 1, 1, READ, 1, 1, SDL_GPU_TEXTURETYPE_CUBE, 6); G.cubes = image(RGBA8, 1, 1, READ, 1, 1, SDL_GPU_TEXTURETYPE_CUBE_ARRAY, 12); G.multi = image(RGBA8, 1, 1, READ | COLOR, 1, 4);
    std::vector<u8> z(1 << 16); G.blank = buffer(1 << 16, STORE); put(G.blank, 0, z.data(), 1 << 16); put(G.black, z.data(), 4, 1, 1); for (u32 k = 0; k < 2; k++) put(G.array, z.data(), 4, 1, 1, k); for (u32 k = 0; k < 6; k++) put(G.cube, z.data(), 4, 1, 1, k); for (u32 k = 0; k < 12; k++) put(G.cubes, z.data(), 4, 1, 1, k); flush();
    auto c = ok(SDL_AcquireGPUCommandBuffer(G.d), "命令"); SDL_GPUColorTargetInfo q{}; q.texture = G.multi; q.load_op = SDL_GPU_LOADOP_CLEAR; SDL_EndGPURenderPass(ok(SDL_BeginGPURenderPass(c, &q, 1, nullptr), "描画")); ok(SDL_SubmitGPUCommandBuffer(c), "送信");
    SDL_GPUSamplerCreateInfo s{}; s.min_filter = s.mag_filter = SDL_GPU_FILTER_LINEAR; s.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR; s.max_lod = 1000; auto a = s; a.enable_anisotropy = true; a.max_anisotropy = 8; if (G.card.find("NVIDIA") != std::string::npos) a.mip_lod_bias = -.25f;   // 異方性のとき、NVIDIA は Direct3D だけ縮小の段を 0.25 細かく読む。21段で実測して合わせた
    G.s[0] = ok(SDL_CreateGPUSampler(G.d, &a), "標本化");
    s.address_mode_u = s.address_mode_v = s.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE; G.s[2] = ok(SDL_CreateGPUSampler(G.d, &s), "標本化"); s.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST; s.enable_compare = true; s.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL; G.s[1] = ok(SDL_CreateGPUSampler(G.d, &s), "標本化"); fresh();
  } catch (...) { SDL_DestroyGPUDevice(G.d); G = {}; throw; }
  return 1; }); }
API const char* hg_info() { static std::string s; s = G.d ? G.driver + "|" + G.card : ""; return s.c_str(); }
API int hr_scene_new() { return guard(-1, [] { if (!G.d) fail("描画が初期化されていません"); fresh(); return G.active; }); }
API int hr_scene_bind(int id) { if (!G.scenes.count(id)) { g_err = "指定されたシーンが見つかりません"; return 0; } G.active = id; return 1; }
API int hr_scene_free(int id) { return guard(0, [&] { auto i = G.scenes.find(id); if (i == G.scenes.end()) return 0; wipe(*i->second); if (id) { dropLight(*i->second); drop(i->second->bones); drop(i->second->lamps); drop(i->second->shade); G.scenes.erase(i); if (G.active == id) G.active = 0; } if (G.lastShadow == id) G.lastShadow = -1; return 1; }); }
API void hr_clear() { guard(0, [] { wipe(cur()); if (G.lastShadow == G.active) G.lastShadow = -1; return 1; }); }
API int hr_size(int w, int h, int ss) { return guard(0, [&] {
  if (w < 16 || h < 16 || ss < 1 || ss > 8 || (long long)w * ss > 16384 || (long long)h * ss > 16384) fail("大きさが範囲外です");
  for (size_t i = 0; i < G.rt.size(); i++) if (G.rt[i].w == w && G.rt[i].h == h && G.rt[i].ss == ss) { G.rtIdx = (int)i; G.rt[i].used = ++G.tick; return 1; }
  size_t k = G.rt.size(); if (k < kMaxRT) G.rt.emplace_back(); else { k = 0; for (size_t i = 1; i < G.rt.size(); i++) if (G.rt[i].used < G.rt[k].used) k = i; }
  RTSet& r = G.rt[k]; drop(r); G.rtIdx = -1; int W = w * ss, H = h * ss;
  r.ms = target(W, H, HDR, COLOR, 4); r.depth = target(W, H, D32, READ | DEPTH, 4); r.hdr = target(W, H, HDR); r.half = target(w, h, HDR); r.b1 = target(w / 4 + 1, h / 4 + 1, HDR); r.b2 = target(w / 4 + 1, h / 4 + 1, HDR); r.b3 = target(w / 16 + 1, h / 16 + 1, HDR); r.b4 = target(w / 16 + 1, h / 16 + 1, HDR);
  r.out = target(w, h, RGBA8); r.ld = target(w, h, R32); r.n1 = target(w, h, RG16); r.n2 = target(w, h, RG16); r.g1 = target(w, h, HDR); r.g2 = target(w, h, HDR); r.w = w; r.h = h; r.ss = ss; r.used = ++G.tick; G.rtIdx = (int)k; return 1; }); }

// ---- 登録 ----
API int hr_texture(int w, int h, const u8* px, int color) { return guard(-1, [&] { auto& s = cur(); u32 n = levels(w, h); auto t = image(color ? SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB : RGBA8, w, h, READ | COLOR, n); s.tex.push_back(t); put(t, px, w * h * 4, w, h); if (n > 1) G.mips.push_back(t); return (int)s.tex.size() - 1; }); }
API int hr_sky(int w, int h, const float* px) { return guard(0, [&] { auto& s = cur(); drop(s.sky); if (!px) return 1; u32 n = levels(w, h); s.sky = image(SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT, w, h, READ | COLOR, n); put(s.sky, px, w * h * 16, w, h); if (n > 1) G.mips.push_back(s.sky); return 1; }); }
API int hr_probe(const float* m, const float* at) { return guard(0, [&] { auto& s = cur(); if (!s.cube) s.cube = image(HDR, kCube, kCube, READ | COLOR, levels(kCube, kCube), 1, SDL_GPU_TEXTURETYPE_CUBE, 6); if (!G.cubeD) G.cubeD = image(D32, kCube, kCube, DEPTH); memcpy(s.cubeM, m, 768); memcpy(s.cubeM + 192, at, 12); s.cubeOld = true; return 1; }); }
API int hr_lamps(int n, const Lamp* p) { return guard(0, [&] { auto& s = cur(); if (n < 0 || n > kLamps) fail("灯りは128個までです"); if ((size_t)n != s.lamp.size() || (n && memcmp(s.lamp.data(), p, n * sizeof(Lamp)))) { s.lamp.assign(p, p + n); s.shadowValid = false; } Lamp all[kLamps] = {}; if (n) memcpy(all, p, n * sizeof(Lamp)); put(s.lamps, 0, all, sizeof(all)); return 1; }); }
API int hr_material(const float* p, int tex, int nrm, int orm) { return guard(-1, [&] { auto& s = cur(); Matl m; memcpy(m.cb, p, 160); m.tex = tex; m.nrm = nrm; m.orm = orm; m.cutout = p[20] == 3.f && tex >= 0; m.ver = ++G.ver; s.mat.push_back(m); return (int)s.mat.size() - 1; }); }
API int hr_finish(int id, const float* v) { return guard(0, [&] { auto& s = cur(); if (id < 0 || id >= (int)s.mat.size() || !v) return 0; memcpy(s.mat[id].finish, v, 64); s.mat[id].ver = ++G.ver; return 1; }); }
API int hr_mesh(int nv, const Vtx* v, int ni, const u32* i) { return guard(-1, [&] { auto& s = cur(); if (nv < 0 || ni < 0) fail("頂点または面の数が不正です"); Mesh m; m.nv = nv; m.ni = ni; m.vb = buffer(nv * sizeof(Vtx), SDL_GPU_BUFFERUSAGE_VERTEX); m.ib = buffer(ni * 4, SDL_GPU_BUFFERUSAGE_INDEX); put(m.vb, 0, v, nv * sizeof(Vtx)); put(m.ib, 0, i, ni * 4);
  bool still = ni >= 6 * 2048; for (int k = 0; still && k < nv; k++) still = v[k].w[0] + v[k].w[1] + v[k].w[2] + v[k].w[3] < .001f; if (still) { m.p.resize((size_t)nv * 3); for (int k = 0; k < nv; k++) memcpy(&m.p[(size_t)k * 3], v[k].p, 12); m.i.assign(i, i + ni); }
  for (int k = 0; k < nv && !m.skinned; k++) m.skinned = v[k].w[0] > .001f; if (!m.skinned && nv) for (int j = 0; j < 3; j++) { m.box.lo[j] = m.box.hi[j] = v[0].p[j]; for (int k = 1; k < nv; k++) { m.box.lo[j] = std::min(m.box.lo[j], v[k].p[j]); m.box.hi[j] = std::max(m.box.hi[j], v[k].p[j]); } }
  s.mesh.push_back(std::move(m)); s.shadowValid = false; return (int)s.mesh.size() - 1; }); }
// 初めて動く物は、書き換える前の点を控える。控えが無いと、動き始めの1コマの移動量が0になる
static void firstMotion(Scene& s, Mesh& m) { if (m.prior || !m.vb || !g_past.count(&s)) return; flush(); const u32 n = m.nv * sizeof(Vtx); if (!n) return; m.prior = buffer(n, SDL_GPU_BUFFERUSAGE_VERTEX);
  auto c = ok(SDL_AcquireGPUCommandBuffer(G.d), "命令"); auto p = SDL_BeginGPUCopyPass(c); SDL_GPUBufferLocation a{m.vb, 0}, b{m.prior, 0}; SDL_CopyGPUBufferToBuffer(p, &a, &b, n, false); SDL_EndGPUCopyPass(p); ok(SDL_SubmitGPUCommandBuffer(c), "動く前の点を控えられません"); }
API void hr_update(int k, const Vtx* v) { guard(0, [&] { auto& s = cur(); if (k < 0 || k >= (int)s.mesh.size() || s.mesh[k].kind) return 0; firstMotion(s, s.mesh[k]); s.mesh[k].moved = true; put(s.mesh[k].vb, 0, v, s.mesh[k].nv * sizeof(Vtx)); s.shadowValid = false; return 1; }); }
API void hr_update_part(int k, int first, int n, const Vtx* v) { guard(0, [&] { auto& s = cur(); if (k < 0 || k >= (int)s.mesh.size() || first < 0 || n <= 0 || first + n > (int)s.mesh[k].nv || s.mesh[k].kind) return 0; firstMotion(s, s.mesh[k]); s.mesh[k].moved = s.mesh[k].changed = true; put(s.mesh[k].vb, first * sizeof(Vtx), v, n * sizeof(Vtx)); s.shadowValid = false; return 1; }); }
API void hr_item(int mesh, int start, int count, int mat, int flags) { guard(0, [&] { auto& sc = cur(); if (mesh < 0 || mesh >= (int)sc.mesh.size()) return 0; Item it{mesh, (UINT)start, (UINT)count, mat, flags, {}}; auto& m = sc.mesh[mesh];
  if (!m.i.empty() && count >= 6 * 2048 && !(flags & 8)) {   // 近い面どうしをまとめる。本体と同じ並べ替え
    int nt = count / 3; std::vector<float> c((size_t)nt * 3); float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}; const u32* s = &m.i[start];
    for (int t = 0; t < nt; t++) for (int a = 0; a < 3; a++) { float x = 0; for (int k = 0; k < 3; k++) x += m.p[(size_t)s[t * 3 + k] * 3 + a]; c[(size_t)t * 3 + a] = x /= 3; lo[a] = std::min(lo[a], x); hi[a] = std::max(hi[a], x); }
    float w = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6f}); std::vector<std::pair<u32, int>> o(nt); auto spread = [](u32 x) { x &= 1023; x = (x | x << 16) & 0x30000FF; x = (x | x << 8) & 0x300F00F; x = (x | x << 4) & 0x30C30C3; return (x | x << 2) & 0x9249249; };
    for (int t = 0; t < nt; t++) { u32 k = 0; for (int a = 0; a < 3; a++) k |= spread((u32)((c[(size_t)t * 3 + a] - lo[a]) / w * 1023)) << a; o[t] = {k, t}; } std::sort(o.begin(), o.end()); std::vector<u32> n(count); for (int t = 0; t < nt; t++) for (int k = 0; k < 3; k++) n[(size_t)t * 3 + k] = s[o[t].second * 3 + k];
    for (int t = 0; t < nt; t += 2048) { Chunk q{(UINT)(start + t * 3), (UINT)(std::min(nt - t, 2048) * 3), {1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}}; for (UINT k = 0; k < q.count; k++) for (int a = 0; a < 3; a++) { float x = m.p[(size_t)n[(size_t)t * 3 + k] * 3 + a]; q.lo[a] = std::min(q.lo[a], x); q.hi[a] = std::max(q.hi[a], x); } it.part.push_back(q); }
    std::copy(n.begin(), n.end(), m.i.begin() + start); put(m.ib, start * 4, n.data(), count * 4); }
  sc.item.push_back(std::move(it)); sc.shadowValid = false; return 1; }); }
// 草と木は形を共有する。面の順番は、展開したときと同じ（奥行きが同じ面の前後を保つ）
static int shared(Mesh&& m, int ni, const u32* idx, int count, const u32* starts, const void* fix, u32 bytes) { auto& s = cur(); m.nv = m.ni = ni; m.ib = buffer(ni * 4, SDL_GPU_BUFFERUSAGE_INDEX); put(m.ib, 0, idx, ni * 4); m.inst = buffer(count * 4, SDL_GPU_BUFFERUSAGE_VERTEX); put(m.inst, 0, starts, count * 4); m.fix = buffer(bytes, STORE); put(m.fix, 0, fix, bytes); s.mesh.push_back(std::move(m)); s.shadowValid = false; return (int)s.mesh.size() - 1; }
API int hr_tufts2(int ni, const u32* idx, int count, const u32* starts, int batch, const float* b, int mat, int words, const u32* delta) { return guard(-1, [&] { auto& s = cur(); if (mat < 0 || mat >= (int)s.mat.size() || !idx || !starts || !b || !delta || ni < 3 || ni > 65536 || ni % 3 || count <= 0 || count > 1000000 || batch <= 0 || words <= 0 || words > (1 << 27)) fail("草の配置の指定が不正です");
  Mesh m; m.kind = 1; for (int k = 0; k < count; k += batch, b += 6) { Chunk g{(UINT)k, (UINT)std::min(count - k, batch)}; memcpy(g.lo, b, 12); memcpy(g.hi, b + 3, 12); m.groups.push_back(g); } int id = shared(std::move(m), ni, idx, count, starts, delta, (u32)words * 4); s.item.push_back({id, 0, (UINT)ni, mat, 2 | 4 | 64, {}}); return id; }); }
API int hr_grove_blocks(int ni, const u32* idx, int count, const u32* places, int rows, const u32* fix, const float* b) { return guard(-1, [&] { cur(); if (!idx || !places || !fix || !b || ni < 3 || ni % 3 || ni > 65536 || count < 1 || count > 1000000 || rows < 1 || rows > (1 << 26)) fail("木と岩の配置表が不正です");
  Mesh m; m.kind = 2; for (int j = 0; j < count; j++, b += 6) { Chunk g{(UINT)j, 1}; memcpy(g.lo, b, 12); memcpy(g.hi, b + 3, 12); m.groups.push_back(g); } return shared(std::move(m), ni, idx, count, places, fix, (u32)rows * 16); }); }
API int hr_replace_ground(int mesh, int added) { return guard(0, [&] { auto& s = cur(); if (mesh < 0 || added <= mesh || added + 1 != (int)s.mesh.size()) fail("地面の差し替え先が不正です"); auto& a = s.item; auto of = [&](int k) { return std::find_if(a.begin(), a.end(), [=](const Item& i) { return i.mesh == k; }); }; auto old = of(mesh), fresh = of(added); if (old >= fresh || fresh == a.end() || !(old->flags & 256) || !(fresh->flags & 256)) fail("地面の描画項目がありません");
  int hidden = old->flags & 128; auto end = std::find_if(old, fresh, [=](const Item& i) { return i.mesh != mesh; }); std::rotate(old, fresh, a.end()); auto cut = old + (a.end() - fresh); for (auto it = old; it != cut; ++it) { it->mesh = mesh; it->flags |= hidden; } a.erase(cut, cut + (end - old)); drop(s.mesh[mesh]); s.mesh[mesh] = std::move(s.mesh.back()); s.mesh.pop_back(); s.shadowValid = false; return 1; }); }

// ---- 雨・足跡・氷・水。計算はCPU、ここは描く値を受け取るだけ ----
API int hr_body(const float* d) { return guard(0, [&] { auto& s = cur(); static const float none[172] = {}; if (!d) d = none; if (d[0] < 0 || d[0] > 3) fail("体の効果は3つまでです"); if (!memcmp(s.weather + 776, d, 688)) return 1; memcpy(s.weather + 776, d, 688); s.weathered = true; s.shadowValid = false; return 1; }); }
API int hr_gust(const float* d) { return guard(0, [&] { auto& s = cur(); static const float none[76] = {}; if (!d) d = none; if (!(d[0] >= 0 && d[0] <= 6)) fail("風は6つまでです"); if (!memcmp(s.weather + 948, d, 304)) return 1; memcpy(s.weather + 948, d, 304); s.weathered = true; s.shadowValid = false; return 1; }); }
API int hr_weather(const float* d, int count, int rain, int splash) { return guard(0, [&] { auto& s = cur(); if (!d || count < 0 || count > 64 || rain < 0 || rain > 8192 || d[0] != count || d[1] != rain) fail("降雨・接地の件数が不正です"); memset(s.weather, 0, 776 * 4); memcpy(s.weather, d, (8 + count * 12) * 4); s.weathered = true; s.drops = rain + (splash ? count * 32 : 0); return 1; }); }
API int hr_ice_tree(int rows, const float* d) { return guard(0, [&] { auto& s = cur(); if (rows < 0 || rows > 8000002 || !d) fail("氷の面数が不正です"); drop(s.ice); if (rows) { s.ice = buffer((u32)rows * 16, STORE); put(s.ice, 0, d, (u32)rows * 16); } return 1; }); }
API int hr_flow_surf(int side, int count, int crest, int sheet, const float* d) { return guard(0, [&] { auto& s = cur(); if (!d || side < 2 || side > 256 || count < 0 || count > 4096 || crest < 0 || crest > 8192 || sheet < 0 || sheet > 32766 || sheet % 3) fail("流体の格子または粒子数が範囲外です");
  const int need = side * side + 2 * (4096 + (crest || sheet ? 8192 + 32766 : 0)); if (!s.flow || need > s.capacity) { drop(s.flow); s.flow = buffer((u32)need * 16, STORE); s.capacity = need; } put(s.flow, 0, d, (u32)(side * side + (count + crest + sheet) * 2) * 16); s.cells = side; s.particles = count; s.crest = crest; s.sheet = sheet; return 1; }); }
API int hr_flow(int side, int count, const float* d) { return hr_flow_surf(side, count, 0, 0, d); }

// ---- 効果（VFX）。受け口と検査は engine/halo_vfx.inl と同じ ----
API int hr_vfx_begin(const wchar_t* path) { return guard(0, [&] { auto& s = cur(); auto i = g_fx.find(&s); if (i == g_fx.end()) { if (!path) return 1; i = g_fx.emplace(&s, Fx()).first; } i->second.count = 0; i->second.glow.clear(); return 1; }); }
static Fx& fx() { auto i = g_fx.find(&cur()); if (i == g_fx.end()) fail("VFXの準備がまだです"); return i->second; }
API int hr_vfx_lamps(int n, const Lamp* p) { return guard(0, [&] { auto& q = fx(); if (n < 0 || (n && !p) || n + (int)cur().lamp.size() > kLamps) fail("効果の灯りは、場面の灯りと合わせて128個までです"); q.glow.assign(p, p + n); return 1; }); }
API int hr_vfx_layer(const float* v, int count, int cells, const void* d) { return guard(0, [&] { auto& q = fx(); if (!v || !d || count < 0 || count > 102400 || cells < 0 || cells > 64 || (count > 0) == (cells > 0)) fail("VFXの層が不正です");
  if (q.layer.size() <= q.count) q.layer.emplace_back(); auto& a = q.layer[q.count]; memcpy(a.set, v, 256); a.count = count; a.skin = a.add = false; a.model = -1; a.soft = v[19] != 0; a.bend = v[47] > 0; a.paint = v[5] > 0; a.shade = count && v[12] > 0 ? castBox(v, count, (const float*)d, a.lo, a.hi) : 0;
  if (count) { if (a.capacity < count) { drop(a.spans); a.capacity = (count + 255) & ~255; a.spans = buffer((u32)a.capacity * 64, STORE); } put(a.spans, 0, d, (u32)count * 64); }
  else { if (a.cells != cells) { drop(a.gas); a.gas = image(SDL_GPU_TEXTUREFORMAT_R8_UNORM, cells, cells, READ, 1, 1, SDL_GPU_TEXTURETYPE_3D, cells); a.cells = cells; } put(a.gas, d, cells * cells * cells, cells, cells, 0, 0, cells); }
  q.count++; return 1; }); }
API int hr_vfx_maps(int size, int count, const u8* rg) { return guard(0, [&] { auto& q = fx(); if (!rg) return q.maps ? 1 : 0; if (size < 16 || size > 2048 || (size & (size - 1)) || count < 1 || count > 256) fail("VFXの素材の大きさが不正です"); drop(q.maps); q.maps = image(SDL_GPU_TEXTUREFORMAT_R8G8_UNORM, size, size, READ | COLOR, levels(size, size), 1, SDL_GPU_TEXTURETYPE_2D_ARRAY, count); for (int k = 0; k < count; k++) put(q.maps, rg + (size_t)k * size * size * 2, size * size * 2, size, size, k); G.mips.push_back(q.maps); return 1; }); }
// 粒の立体。角は位置3・向き3・uv4 で受け取り、Vulkan の並び（3つ組は16バイト境界）へ詰め直す
API int hr_vfx_mesh(int id, int count, const float* p) { return guard(0, [&] { if (id < 0 || id >= 16) fail("VFXの立体の番号が不正です"); auto& q = fx(); if (!p) return q.corners[id]; if (count < 3 || count % 3 || count > 30000) fail("VFXの立体は三角1〜10000枚です");
  std::vector<float> v((size_t)count * 12); for (int i = 0; i < count; i++, p += 10) { memcpy(&v[(size_t)i * 12], p, 12); memcpy(&v[(size_t)i * 12 + 4], p + 3, 12); memcpy(&v[(size_t)i * 12 + 8], p + 6, 16); } drop(q.model[id]); q.model[id] = buffer((u32)count * 48, STORE); put(q.model[id], 0, v.data(), (u32)count * 48); q.corners[id] = count; return count; }); }
API int hr_vfx_model(int id, const float* p) { return guard(0, [&] { auto& q = fx(); if (!p || !q.count || id < 0 || id >= 16 || !q.corners[id]) fail("VFXの立体が未登録です"); auto& a = q.layer[q.count - 1]; if (!a.count) fail("気体に立体は使えません"); memset(a.look, 0, sizeof(a.look)); memcpy(a.look, p, 64); a.model = id; a.clear = false; return 1; }); }
API int hr_vfx_finish(const float* p, int clear) { return guard(0, [&] { auto& q = fx(); if (!p || !q.count || q.layer[q.count - 1].model < 0) fail("質感は立体の粒にだけ付けられます"); auto& a = q.layer[q.count - 1]; memcpy(a.look, p, 128); a.clear = clear != 0; return 1; }); }
API int hr_vfx_skin(const float* p) { return guard(0, [&] { auto& q = fx(); if (!p || !q.count || !q.maps) fail("VFXの材質を付ける層か素材がありません"); auto& a = q.layer[q.count - 1]; if (!a.count) fail("気体に材質は使えません"); memcpy(a.look, p, 128); a.skin = true; a.add = p[22] > 0; return 1; }); }

// XeGTAO。制作機だけの機能なので、シェーダー（work/lighting/XeGTAO/ao.spv）は束に入れず、使うときに渡す
API int hr_ao_shader(const void* d, int n) { return guard(0, [&] { if (!d || n <= 0) return 0; if (G.aoCS) return 1; SDL_GPUComputePipelineCreateInfo c{}; c.code = (const u8*)d; c.code_size = n; c.entrypoint = "CSAO"; c.format = SDL_GPU_SHADERFORMAT_SPIRV; c.num_samplers = 1; c.num_readwrite_storage_textures = 2; c.num_uniform_buffers = 1; c.threadcount_x = c.threadcount_y = 8; c.threadcount_z = 1; G.aoCS = ok(SDL_CreateGPUComputePipeline(G.d, &c), "XeGTAO"); return 1; }); }
API void hr_show(int mesh, int on) { guard(0, [&] { auto& s = cur(); for (auto& i : s.item) if (i.mesh == mesh) i.flags = on ? i.flags & ~128 : i.flags | 128; s.shadowValid = false; return 1; }); }
API int hr_bones(int n, const float* m) { return guard(0, [&] { auto& s = cur(); if (n < 0) fail("骨の数が不正です"); if (n > kMaxBones) fail("骨の数が上限(256)を超えています"); if (n && !m) fail("骨の行列がありません"); if (s.boneCount == n && (!n || !memcmp(s.boneBuf, m, (size_t)n * 48))) return 1; s.boneCount = n; memset(s.boneBuf, 0, sizeof(s.boneBuf)); if (n) memcpy(s.boneBuf, m, (size_t)n * 48); put(s.bones, 0, s.boneBuf, sizeof(s.boneBuf)); s.shadowValid = false; return 1; }); }
API void hr_view(float distance, float leaf, int count, const float* t) { guard(0, [&] { auto& v = cur().view; v.distance = distance; v.leaf = leaf; v.count = t ? std::clamp(count, 0, 64) : 0; if (v.count) memcpy(v.triangles, t, v.count * 40); return 1; }); }
API int hr_bounce_regions(int n, const float* r, int trees, const float* m) { return guard(0, [&] { auto& s = cur(); if (n < 0 || n > 48 || (n && !r) || trees < 0 || trees > 17 || (trees > 1 && !m) || (trees && !s.tree)) return 0; s.objects.assign(4 + 48 * 8 + 16 * 12, 0.f); s.objects[0] = (float)n; s.objects[1] = (float)trees; if (n) memcpy(&s.objects[4], r, n * 32); if (trees > 1) memcpy(&s.objects[4 + 48 * 8], m, (trees - 1) * 48); s.moving = n > 0; return 1; }); }
API int hr_bounce_objects(int n, const float* r) { return hr_bounce_regions(n, r, 0, nullptr); }
// 遮蔽の表。D3D 版の hr_bounce_meshes と同じ並び（箱2行、葉なら面ごとに3行。lo.w は部分木の直後）。計算側の木を触らず、頂点と面から作る
API int hg_bounce_tree(int count, const int* np, const double* const* P, const int* nt, const int* const* T) { return guard(0, [&] {
  if (count < 1 || count > 17) return 0; struct Row { float v[4]; }; std::vector<Row> out(count); auto row = [&](double x, double y, double z, double w) { out.push_back({{(float)x, (float)y, (float)z, (float)w}}); };
  for (int k = 0; k < count; k++) { if (!nt[k]) continue; const double* p = P[k]; const int* t = T[k]; out[k].v[0] = (float)out.size(); std::vector<int> o(nt[k]); std::vector<double> c((size_t)nt[k] * 3); for (int i = 0; i < nt[k]; i++) { o[i] = i; for (int a = 0; a < 3; a++) { double x = 0; for (int j = 0; j < 3; j++) { int v = t[i * 3 + j]; if (v < 0 || v >= np[k]) fail("間接光の遮蔽表：面の番号が範囲外です"); x += p[(size_t)v * 3 + a]; } c[(size_t)i * 3 + a] = x; } }
    auto emit = [&](auto&& self, int s, int e) -> void { double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30}; for (int i = s; i < e; i++) for (int j = 0; j < 3; j++) for (int a = 0; a < 3; a++) { double x = p[(size_t)t[o[i] * 3 + j] * 3 + a]; lo[a] = std::min(lo[a], x); hi[a] = std::max(hi[a], x); }
      size_t head = out.size(); const bool leaf = e - s <= 4; row(lo[0], lo[1], lo[2], 0); row(hi[0], hi[1], hi[2], leaf ? e - s : 0);
      if (leaf) for (int i = s; i < e; i++) { const double *a = p + 3 * (size_t)t[o[i] * 3], *b = p + 3 * (size_t)t[o[i] * 3 + 1], *d = p + 3 * (size_t)t[o[i] * 3 + 2]; row(a[0], a[1], a[2], 0); row(b[0] - a[0], b[1] - a[1], b[2] - a[2], 0); row(d[0] - a[0], d[1] - a[1], d[2] - a[2], 0); }
      else { int x = 0; for (int a = 1; a < 3; a++) if (hi[a] - lo[a] > hi[x] - lo[x]) x = a; int m = (s + e) / 2; std::nth_element(o.begin() + s, o.begin() + m, o.begin() + e, [&](int a, int b) { return c[(size_t)a * 3 + x] < c[(size_t)b * 3 + x]; }); self(self, s, m); self(self, m, e); }
      if (out.size() > 16000000) fail("間接光の遮蔽表が1600万行を超えました"); out[head].v[3] = (float)out.size(); }; emit(emit, 0, nt[k]); }
  auto& s = cur(); drop(s.tree); s.tree = buffer((u32)(out.size() * 16), STORE); put(s.tree, 0, out.data(), (u32)(out.size() * 16)); s.trees = count; return 1; }); }
API int hr_bounce_masks(int body, int leaves, const float* r, const u32* masks) { return guard(0, [&] { auto& s = cur(); if (body < 0 || body > 96 || leaves < 0 || leaves > 64 || body + leaves > 96) return 0; s.shaded = body + leaves > 0; if (!s.shaded) return 1; if (!r) return 0; float d[4 + 96 * 12 + 96 * 8] = {(float)body, (float)(body + leaves), masks ? 1.f : 0.f}; memcpy(d + 4, r, (body + leaves) * 48); if (masks) memcpy(d + 4 + 96 * 12, masks, body * 32); put(s.shade, 0, d, sizeof(d)); return 1; }); }
API int hr_bounce_shade(int body, int leaves, const float* r) { return hr_bounce_masks(body, leaves, r, nullptr); }

// ---- 追加の照明（lighting.json）。定数の並びは halo/lighting/gpu.py ----
API int hr_lighting2(const float* a, const float* lut) { return guard(0, [&] { auto& s = cur(); s.bounces = 1; memset(s.plane, 0, 16); s.lit = s.rim = s.emission = s.optics = false; s.ao = false; if (!a) return 1; s.ao = a[49] != 0;
  if (!s.light) s.light = buffer(2048 * 16, STORE); put(s.light, 0, a, 2048 * 16); if (lut) for (int k = 0; k < 2; k++) if (!s.ltc[k]) { s.ltc[k] = image(SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT, 64, 64, READ); put(s.ltc[k], lut + k * 64 * 64 * 4, 64 * 64 * 16, 64, 64); }
  memcpy(s.plane, a + 53, 12); s.plane[3] = a[7]; if (a[2200] >= 2 && a[2200] <= 5) s.bounces = (int)a[2200]; s.optics = a[52] > 0 || a[56] > 0; s.rim = a[0] != 0; s.emission = a[2] != 0; s.lit = true; return 1; }); }
API int hr_caustic(const float* v) { return guard(0, [&] { auto& s = cur(); if (!v) { drop(s.caustic); return 1; } if (!s.caustic) s.caustic = image(R32, 256, 256, READ); put(s.caustic, v, 256 * 256 * 4, 256, 256); return 1; }); }
static void cubeMaps(Tex* t, u32 first, const uint16_t* d) { for (u32 m = 0; m < 9; m++) for (u32 k = 0; k < 6; k++) { u32 n = kCube >> m; put(t, d, n * n * 8, n, n, first + k, m); d += 4 * n * n; } }
API int hr_environment(const uint16_t* d, int pixels) { return guard(0, [&] { auto& s = cur(); int need = 0; for (int m = 0; m < 9; m++) need += 6 * (kCube >> m) * (kCube >> m); if (d && pixels != need) fail("HDRの環境光の大きさが違います"); drop(s.env); if (!d) return 1; s.env = image(HDR, kCube, kCube, READ, 9, 1, SDL_GPU_TEXTURETYPE_CUBE, 6); cubeMaps(s.env, 0, d); return 1; }); }
API int hr_rooms(int n, const float* boxes, const uint16_t* const* maps) { return guard(0, [&] { auto& s = cur(); if (n < 0 || n > 8 || (n && (!boxes || !maps))) return 0; for (int k = 0; k < n; k++) if (!maps[k]) return 0; drop(s.rooms); memset(s.roomInfo, 0, sizeof(s.roomInfo)); if (!n) return 1; s.rooms = image(HDR, kCube, kCube, READ, 9, 1, SDL_GPU_TEXTURETYPE_CUBE_ARRAY, n * 6); for (int k = 0; k < n; k++) cubeMaps(s.rooms, k * 6, maps[k]); s.roomInfo[0] = (float)n; memcpy(s.roomInfo + 4, boxes, n * 32); return 1; }); }
API int hr_capture_linear(int on) { return guard(0, [&] { auto& s = cur(); s.capture = on != 0; s.linearW = s.linearH = 0; if (!on) drop(s.linear); return 1; }); }
static void readBack(Tex* t, u32 level, u32 layer, u32 w, u32 h, void* out, u32 each = 8) { u32 n = w * h * each; SDL_GPUTransferBufferCreateInfo i{SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, n, 0}; auto b = ok(SDL_CreateGPUTransferBuffer(G.d, &i), "読み戻し"); struct Free { SDL_GPUTransferBuffer* b; ~Free() { SDL_ReleaseGPUTransferBuffer(G.d, b); } } hold{b};
  auto c = ok(SDL_AcquireGPUCommandBuffer(G.d), "命令"); auto p = SDL_BeginGPUCopyPass(c); SDL_GPUTextureRegion r{t, level, layer, 0, 0, 0, w, h, 1}; SDL_GPUTextureTransferInfo d{b, 0, 0, 0}; SDL_DownloadFromGPUTexture(p, &r, &d); SDL_EndGPUCopyPass(p); auto f = ok(SDL_SubmitGPUCommandBufferAndAcquireFence(c), "送信"); bool done = SDL_WaitForGPUFences(G.d, true, &f, 1); SDL_ReleaseGPUFence(G.d, f); ok(done, "読み戻しを待てません"); memcpy(out, ok(SDL_MapGPUTransferBuffer(G.d, b, false), "読み戻し"), n); SDL_UnmapGPUTransferBuffer(G.d, b); }
API int hr_read_linear(int w, int h, uint16_t* out) { return guard(0, [&] { auto& s = cur(); if (!out || !s.linear || w != s.linearW || h != s.linearH) return 0; readBack(s.linear, 0, 0, w, h, out); return 1; }); }

// ---- 1コマ。資源を D3D の番号で置き、描く直前にシェーダーの割当へ写す ----
struct Uni { const void* p = nullptr; u32 n = 0; u64 v = 0; };
struct Pass {
  SDL_GPUCommandBuffer* c; SDL_GPURenderPass* p = nullptr; Tex* t[48] = {}; Buf* b[48] = {}; Uni u[12]; std::string vs, ps; Shader *V = nullptr, *P = nullptr; bool dirty = true; u64 pushed[2][4] = {}; u32 pushedReg[2][4] = {}; Pipe* now = nullptr;
  // いまの描画先の形。パイプラインの鍵になる
  std::vector<Fmt> colors; int samples = 1, depth = 0; SDL_GPUCullMode cull = SDL_GPU_CULLMODE_NONE; int blend = 0; bool clip = true; int mesh = 0; float bias = 0;   // blend：1 重ねる 2 足す 3 掛ける。mesh：1 頂点 2 配置番号だけ 3 頂点と前のコマの頂点
  void tex(int k, Tex* x) { if (t[k] != x) { t[k] = x; dirty = true; } }
  void uni(int k, const void* d, u32 n, u64 v) { u[k] = {d, n, v}; }
  void begin(std::vector<SDL_GPUColorTargetInfo> q, std::vector<Fmt> f, int s, SDL_GPUDepthStencilTargetInfo* z) { colors = std::move(f); samples = s; p = ok(SDL_BeginGPURenderPass(c, q.empty() ? nullptr : q.data(), (u32)q.size(), z), "描画を始められません"); dirty = true; now = nullptr; zt = z != nullptr; }
  void end() { SDL_EndGPURenderPass(p); p = nullptr; }
  bool zt = false;
  bool lite() const { return ps == "PSPlain" || ps == "PSLeaf" || ps == "PSPlainToon"; }      // PSMain から、使わない分岐を省いた物
  void set(const char* v, const char* f) { if (vs != v || ps != f) { vs = v; ps = f; V = &G.sh.at(v); P = &G.sh.at(f); dirty = true; now = nullptr; } }
  void buf(int k, Buf* x) { if (b[k] != x) { b[k] = x; dirty = true; } }
  void state(SDL_GPUCullMode k, int z, int b = 0) { if (k != cull || z != depth || b != blend) { cull = k; depth = z; blend = b; now = nullptr; } }   // z：0 見ない 1 比べるだけ 2 書く
  Pipe* pipe() {
    std::string key = vs + "|" + ps + "|"; for (auto f : colors) key += std::to_string((int)f) + ","; key += "|" + std::to_string(samples) + std::to_string(depth) + std::to_string((int)cull) + "b" + std::to_string(blend) + (clip ? "" : "c") + "m" + std::to_string(mesh) + (zt ? "z" : "") + std::to_string((int)(bias * 10)); auto& r = G.pipe[key]; if (r) return r;
    static const SDL_GPUVertexBufferDescription vb[2] = {{0, sizeof(Vtx), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0}, {1, sizeof(Vtx), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0}}; static const auto F3 = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, F4 = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4;
    static const SDL_GPUVertexAttribute at[] = {{0, 0, F3, 0}, {1, 0, F3, 12}, {2, 0, F3, 24}, {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 36}, {4, 0, F4, 44}, {5, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, 60}, {6, 0, F4, 64}, {7, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4, 80}, {8, 1, F3, 0}};
    SDL_GPUGraphicsPipelineCreateInfo i{}; i.vertex_shader = V->s; i.fragment_shader = P->s; static const SDL_GPUVertexBufferDescription ib{0, 4, SDL_GPU_VERTEXINPUTRATE_INSTANCE, 0}; static const SDL_GPUVertexAttribute ia{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_UINT, 0}; if (mesh == 1) i.vertex_input_state = {vb, 1, at, 8}; if (mesh == 3) i.vertex_input_state = {vb, 2, at, 9}; if (mesh == 2) i.vertex_input_state = {&ib, 1, &ia, 1}; i.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST; auto& s = i.rasterizer_state; s.cull_mode = cull; s.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE; s.enable_depth_clip = clip; s.enable_depth_bias = bias != 0; s.depth_bias_slope_factor = bias;
    i.multisample_state.sample_count = samples == 4 ? SDL_GPU_SAMPLECOUNT_4 : SDL_GPU_SAMPLECOUNT_1; i.depth_stencil_state.enable_depth_test = depth > 0; i.depth_stencil_state.enable_depth_write = depth > 1; i.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
    std::vector<SDL_GPUColorTargetDescription> q(colors.size()); for (size_t k = 0; k < q.size(); k++) { q[k].format = colors[k]; auto& b = q[k].blend_state; if (blend && !k) { b.enable_blend = true; b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA; b.dst_color_blendfactor = b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA; b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO; b.color_blend_op = b.alpha_blend_op = SDL_GPU_BLENDOP_ADD; if (blend == 2) b.dst_color_blendfactor = b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE; if (blend == 3) { b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO; b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_COLOR; b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE; } }
      if (k && (blend || (ps != "PSMain" && !lite() && ps != "PSTuft" && ps != "PSBake"))) b.enable_color_write_mask = true; }   // 面の情報は、不透明な面だけが書く
    i.target_info.color_target_descriptions = q.data(); i.target_info.num_color_targets = (u32)q.size(); i.target_info.has_depth_stencil_target = zt; i.target_info.depth_stencil_format = D32; r = ok(SDL_CreateGPUGraphicsPipeline(G.d, &i), (vs + "・" + ps).c_str()); return r; }
  void apply() {
    if (!now) { now = pipe(); SDL_BindGPUGraphicsPipeline(p, now); dirty = true; }
    for (int s = 0; s < 2; s++) { auto& q = (s ? P : V)->uni; for (u32 k = 0; k < q.size(); k++) { static const std::vector<u8> zero(4096); Uni x = u[q[k].reg]; if (!x.p) x = {zero.data(), std::max(q[k].dim, 16u), 1}; if (pushed[s][k] == x.v && pushedReg[s][k] == q[k].reg) continue; pushed[s][k] = x.v; pushedReg[s][k] = q[k].reg; (s ? SDL_PushGPUFragmentUniformData : SDL_PushGPUVertexUniformData)(c, k, x.p, x.n); } }
    if (!dirty) return; dirty = false;
    for (int s = 0; s < 2; s++) { auto& h = *(s ? P : V); SDL_GPUTextureSamplerBinding x[16]; Buf* y[8]; for (size_t k = 0; k < h.tex.size(); k++) { auto& q = h.tex[k]; x[k] = {t[q.reg] ? t[q.reg] : q.dim == 3 ? (q.layers ? G.cubes : G.cube) : q.ms ? G.multi : q.layers ? G.array : G.black, G.s[h.samp[k]]}; } for (size_t k = 0; k < h.buf.size(); k++) y[k] = b[h.buf[k].reg] ? b[h.buf[k].reg] : G.blank;
      if (h.tex.size()) (s ? SDL_BindGPUFragmentSamplers : SDL_BindGPUVertexSamplers)(p, 0, x, (u32)h.tex.size()); if (h.buf.size()) (s ? SDL_BindGPUFragmentStorageBuffers : SDL_BindGPUVertexStorageBuffers)(p, 0, y, (u32)h.buf.size()); } }
};
static bool seen(const float* M, const Chunk& k, bool depth, float pad) {   // halo_core.cpp と同じ
  for (int s = 0; s < (depth ? 6 : 4); s++) { float a = s & 1 ? -1.f : 1.f, d = 0; const float *r = M + 4 * (s >> 1), *w = M + 12; float n[4]; for (int i = 0; i < 4; i++) n[i] = s == 4 ? r[i] : w[i] + a * r[i]; for (int i = 0; i < 3; i++) d += n[i] * (n[i] > 0 ? k.hi[i] + pad : k.lo[i] - pad); if (d + n[3] < 0) return false; } return true; }
static SDL_GPUColorTargetInfo colorTo(Tex* t, SDL_GPULoadOp l = SDL_GPU_LOADOP_DONT_CARE) { SDL_GPUColorTargetInfo q{}; q.texture = t; q.load_op = l; q.store_op = SDL_GPU_STOREOP_STORE; return q; }
static SDL_GPUDepthStencilTargetInfo depthTo(Tex* t, int layer = 0) { SDL_GPUDepthStencilTargetInfo z{}; z.texture = t; z.clear_depth = 1; z.load_op = SDL_GPU_LOADOP_CLEAR; z.store_op = SDL_GPU_STOREOP_STORE; z.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE; z.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE; z.layer = (u8)layer; return z; }
static void frame(const float* f, u8* px, int shadowsOnce, const Scale& Z = {}) {
  Scene& S = cur(); auto E = g_fx.find(&S); Fx* X = E == g_fx.end() ? nullptr : &E->second; const u32 layers = X ? X->count : 0; if (X) X->count = 0;
  // 効果の灯りは、このコマだけ場面の灯りの後ろへ並べる
  std::vector<Lamp> glow; float lit[192]; if (X) glow.swap(X->glow); if (f[92] == 2 || f[115] + glow.size() > kLamps) glow.clear();
  const size_t lamps = std::count_if(glow.begin(), glow.end(), [](const Lamp& l) { return l.c[3] > -2.5f; }); for (auto& l : glow) if (l.c[3] == -2) l.m[0] += (float)S.lamp.size();   // 後ろに続く見通しの表は、灯りの数に入れない
  if (!glow.empty()) { memcpy(lit, f, sizeof(lit)); lit[115] += (float)lamps; f = lit; Lamp all[kLamps] = {}; std::copy(S.lamp.begin(), S.lamp.end(), all); std::copy(glow.begin(), glow.end(), all + S.lamp.size()); put(S.lamps, 0, all, sizeof(all)); }
  if (G.rtIdx < 0) fail("描画先の大きさが未設定です"); RTSet& rt = G.rt[G.rtIdx];
  // 描く途中の画像は、命令を取る前に全部作る。途中で作ると SDL が別の命令を送り、画像の置き場所を移すことがある。その1枚だけ、描いた中身でなく古い絵が読まれた（2026-12-30）
  const float* H = S.plane; const float away = H[0] * f[64] + H[1] * f[65] + H[2] * f[66] + H[3]; const bool river = S.cells && f[163] == 3 && f[92] == 1 && f[154] == 0 && f[66] > .009f * f[65];
  const bool mirror = f[132] > 0 || S.rim || S.emission, lens = f[131] > 0, planar = f[132] > 0 && away > .001f, ice = f[154] > 0 && f[92] == 1, outside = ice && f[159] > 0, dry = !glow.empty() && layers && f[112] > 0;
  auto need = [&](RT& t, Fmt q, u32 use = READ | COLOR, int samples = 1) { if (!t.t) t = target(rt.w, rt.h, q, use, samples); }; auto wide = [&](RT& t, Fmt q, u32 use = READ | COLOR, int samples = 1) { if (!t.t) t = target(rt.ms.w, rt.ms.h, q, use, samples); };
  if (mirror || lens) need(rt.comp, HDR); if (lens) need(rt.wide, HDR); if (mirror) { need(rt.refl, HDR); wide(rt.info, INFO, READ | COLOR, 4); } if (planar) need(rt.planar, HDR); if (planar || river) need(rt.planarD, D32, DEPTH);
  if (outside && !G.iceC) { G.iceC = image(HDR, kIce, kIce, READ | COLOR); G.iceD = image(D32, kIce, kIce, READ | DEPTH); } if (ice) wide(rt.iceDepth, R32); if (dry) need(rt.dry, HDR); if (S.optics) need(rt.optical, HDR);
  for (u32 k = 0; k < layers; k++) { auto& a = X->layer[k]; if (a.bend) wide(rt.veil, D32, READ | DEPTH); if (a.set[19] < 0) wide(rt.actor, D32, READ | DEPTH); if (a.model >= 0 && !X->castMap) X->castMap = image(D32, kCast, kCast, READ | DEPTH); }
  if (S.moving) for (int b = 1; b < S.bounces; b++) if (auto& t = rt.relay[(b - 1) & 1]; !t.t) t = target(48, 1, HDR);
  if (f[191] > 0 && S.ao) for (RT* t : {&rt.ao, &rt.edges}) need(*t, R32, READ | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE);
  if (S.capture && (!S.linear || S.linearW != rt.w || S.linearH != rt.h)) { drop(S.linear); S.linear = image(HDR, rt.w, rt.h, READ | COLOR); S.linearW = rt.w; S.linearH = rt.h; }
  auto old = g_past.find(&S); std::vector<Buf*> blank;      // blank：いま作ったばかりで、前のコマがまだ入っていない物
  if (old != g_past.end()) { auto& h = old->second; const Fmt W = SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT; if (rt.ss != 1) fail("動きの履歴には等倍の入力が必要です"); if (h.mode != 2) { drop(h.prev.t); drop(h.next.t); }
    for (RT* r : {&h.velocity, &h.prev, &h.next}) { if ((h.mode != 2 && r != &h.velocity) || (r->t && r->w == rt.w && r->h == rt.h)) continue; h.valid = false; drop(r->t); *r = target(rt.w, rt.h, W); }
    if (!h.bones) h.bones = buffer(sizeof(S.boneBuf), STORE); for (auto& m : S.mesh) if (m.vb && !m.prior && (m.skinned || m.changed || m.moved)) blank.push_back(m.prior = buffer(m.nv * sizeof(Vtx), SDL_GPU_BUFFERUSAGE_VERTEX)); }
  flush();
  Pass P; P.c = ok(SDL_AcquireGPUCommandBuffer(G.d), "命令"); struct Close { Pass& p; bool done = false; ~Close() { if (!done) { if (p.p) SDL_EndGPURenderPass(p.p); SDL_CancelGPUCommandBuffer(p.c); } } } close{P};
  P.b[0] = S.bones; P.b[11] = S.lamps; if (S.shaded) P.b[41] = S.shade; P.b[22] = S.tree; P.b[16] = S.flow; P.b[20] = S.ice; if (S.weathered) P.uni(3, S.weather, sizeof(S.weather), ++G.ver); if (S.lit) { P.b[40] = S.light; P.t[23] = S.ltc[0]; P.t[24] = S.ltc[1]; P.t[31] = S.caustic; } P.uni(0, f, 768, ++G.ver); if (S.moving) P.uni(4, S.objects.data(), (u32)S.objects.size() * 4, ++G.ver);
  const float* M = f; bool zcull = true; auto& view = S.view; view.project(f); for (auto& m : S.mesh) m.tested = false;
  for (auto& i : S.item) if (i.flags & 512) { auto& m = S.mesh[i.mesh]; if (m.tested) continue; m.tested = true; bool old = m.box.farAway; view.visible(m.box, f, 512, 0.f); if (old != m.box.farAway) { S.shadowValid = false; S.cubeOld = true; } }
  // ふつうの背景は、使わない分岐を省いたシェーダーで描く（shaders.hlsl の lite）。look.x 見た目、p1.w 役割、p2.x 画像、p2.w 背景、p3.x 凹凸、strand.x、axis.w
  auto shader = [&](const Matl& k) { const int role = (int)k.cb[15], kind = (int)k.cb[32]; if (role < 2 || role == 5 || role == 9 || k.cb[20] >= 4 || !(k.cb[23] > .5f)) return "PSMain"; if (f[92] == 0) return "PSPlainToon";
    if (f[92] != 1 || kind > 11 || kind == 9 || k.finish[0] > 0 || k.finish[7] > 0) return "PSMain"; return kind == 11 ? "PSLeaf" : "PSPlain"; };
  auto draw = [&](Item& i, bool mat) { if (i.flags & 128) return; auto& m = S.mesh[i.mesh]; if ((i.flags & 512) && m.box.farAway) return;
    if (mat) { auto& k = S.mat[i.mat]; if (P.ps == "PSMain" || P.lite()) P.set(P.vs.c_str(), shader(k)); P.uni(1, k.cb, 160, k.ver * 2 + (1ull << 62)); P.uni(9, k.finish, 64, k.ver * 2 + 1 + (1ull << 62)); auto g = [&](int x) { return x >= 0 ? S.tex[x] : nullptr; }; P.tex(1, g(k.tex)); P.tex(8, g(k.nrm)); P.tex(9, g(k.orm)); }
    if (m.kind) {   // 共有した草木。見えるまとまりを、続く番号ごとに描く
      static const std::map<std::string, const char*> to{{"VSMain", "VSGrove"}, {"VSInk", "VSGroveInk"}, {"VSShadow0", "VSGrove0"}, {"VSShadow1", "VSGrove1"}, {"VSShadowL", "VSGroveL"}}; const std::string v = P.vs, q = P.ps; const char* use = "VSTuft"; if (m.kind == 2) { auto k = to.find(v); if (k == to.end()) return; use = k->second; if (i.start + i.count > m.groups.size()) return; }
      auto visible = [&](Chunk& g) { return seen(M, g, zcull, i.flags & 64 ? .7f : .05f) && (M != f || view.visible(g, f, i.flags & ~512, i.flags & 64 ? 1.5f : .05f)); }; size_t a = m.kind == 2 ? i.start : 0, e = m.kind == 2 ? i.start + i.count : m.groups.size(); UINT start = 0, n = 0; bool on = false;
      auto emit = [&] { if (!n) return; if (!on) { on = true; P.mesh = 2; P.set(use, m.kind == 1 && M == f ? "PSTuft" : q.c_str()); P.buf(m.kind == 1 ? 14 : 15, m.fix); P.apply(); SDL_GPUBufferBinding y{m.inst, 0}, x{m.ib, 0}; SDL_BindGPUVertexBuffers(P.p, 0, &y, 1); SDL_BindGPUIndexBuffer(P.p, &x, SDL_GPU_INDEXELEMENTSIZE_32BIT); } SDL_DrawGPUIndexedPrimitives(P.p, m.ni, n, 0, 0, start); n = 0; };
      for (; a < e; a++) { auto& k = m.groups[a]; if (!visible(k)) continue; if (n && start + n != k.start) emit(); if (M == f) view.stats[4] += (u64)k.count * m.ni / 3; if (!n) start = k.start; n += k.count; } emit(); if (on) { P.mesh = 1; P.set(v.c_str(), q.c_str()); } return; }
    auto run = [&](UINT n, UINT a) { P.apply(); SDL_GPUBufferBinding v{m.vb, 0}, x{m.ib, 0}; SDL_BindGPUVertexBuffers(P.p, 0, &v, 1); SDL_BindGPUIndexBuffer(P.p, &x, SDL_GPU_INDEXELEMENTSIZE_32BIT); SDL_DrawGPUIndexedPrimitives(P.p, n, 1, a, 0, 0); };
    if (i.part.empty() || m.moved) { if (M == f && !m.moved && !m.skinned && (view.valid || (i.flags & 1024)) && !view.visible(m.box, f, i.flags & ~512, i.flags & 64 ? 1.5f : .05f)) return; if (M == f) view.stats[4] += i.count / 3; run(i.count, i.start); return; }
    UINT a = 0, n = 0; for (auto& k : i.part) { if (!seen(M, k, zcull, i.flags & 64 ? .7f : .05f) || (M == f && !view.visible(k, f, i.flags & ~512, i.flags & 64 ? 1.5f : .05f))) continue; if (M == f) view.stats[4] += k.count / 3; if (n && a + n == k.start) { n += k.count; continue; } if (n) run(n, a); a = k.start; n = k.count; } if (n) run(n, a); };
  float motion[13]; memcpy(motion, f + 136, 48); motion[12] = f[138] > 0 ? f[91] : 0.f; const auto NONE = SDL_GPU_CULLMODE_NONE, BACK = SDL_GPU_CULLMODE_BACK, FRONT = SDL_GPU_CULLMODE_FRONT;
  std::vector<Lamp> beam; for (auto& l : glow) if (l.c[3] >= 0) beam.push_back(l); const bool moved = !beam.empty() && (beam.size() != X->cast.size() || !std::equal(beam.begin(), beam.end(), X->cast.begin(), [](const Lamp& a, const Lamp& b) { return a.c[3] == b.c[3] && !memcmp(a.m, b.m, 64); })); if (X) X->cast = beam;
  const bool all = !S.shadowValid || memcmp(S.lastLVP, f + 16, 128) || G.lastShadow != G.active || (!shadowsOnce && memcmp(S.motion, motion, sizeof(motion))); if (all) beam.insert(beam.begin(), S.lamp.begin(), S.lamp.end());
  if (all || moved) {
    auto cast = [&](const char* v, int skip, Tex* to, int layer, float bias, bool clip) { auto z = depthTo(to, layer); P.bias = bias; P.clip = clip; P.mesh = 1; P.begin({}, {}, 1, &z); P.state(NONE, 2); P.set(v, "PSNone"); std::vector<Item*> masks;
      for (auto& i : S.item) if (!(i.flags & (skip | 128))) { if (i.mat >= 0 && (size_t)i.mat < S.mat.size() && S.mat[i.mat].cutout) masks.push_back(&i); else if (!(i.flags & 8)) draw(i, false); }
      if (!masks.empty()) { P.uni(2, M, 64, ++G.ver); P.set("VSShadowMask", "PSShadowMask"); for (auto i : masks) draw(*i, true); } P.end(); };
    if (all) for (int k = 0; k < 2; k++) { M = f + 16 * (k + 1); zcull = false; cast(k ? "VSShadow1" : "VSShadow0", 2, G.sd[k], 0, 1.5f, false); }
    for (auto& l : beam) if (l.c[3] >= 0 && l.c[3] < kLampShadows) { M = l.m; zcull = true; P.uni(2, l.m, 64, ++G.ver); cast("VSShadowL", 2 | 32, G.ls, (int)l.c[3], 2.f, true); }
    M = f; zcull = true; memcpy(S.lastLVP, f + 16, 128); memcpy(S.motion, motion, sizeof(motion)); S.shadowValid = true; G.lastShadow = G.active; P.bias = 0; P.clip = true; }
  P.tex(2, G.sd[0]); P.tex(3, G.sd[1]); P.tex(10, S.sky); P.tex(12, G.ls); float g[192];
  if (f[123] > 0 && S.cubeOld && S.cube) { S.cubeOld = false;   // 動かない背景だけを、周りの6方向へ描く
    for (int k = 0; k < 6; k++) { memcpy(g, f, sizeof(g)); memcpy(g, S.cubeM + k * 32, 64); memcpy(g + 48, S.cubeM + k * 32 + 16, 64); memcpy(g + 64, S.cubeM + 192, 12); g[104] = g[105] = (float)kCube; g[106] = 2.f / kCube; g[107] = 1; g[108] = 0; g[115] -= (float)lamps; g[112] = g[123] = g[131] = g[132] = g[154] = g[161] = g[191] = 0; P.uni(0, g, 768, ++G.ver);
      auto q = colorTo(S.cube, SDL_GPU_LOADOP_CLEAR); q.layer_or_depth_plane = k; auto z = depthTo(G.cubeD); P.mesh = 0; P.begin({q}, {HDR}, 1, &z); P.state(NONE, 0); P.set("VSQuad", "PSSky"); P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0); P.mesh = 1; P.set("VSMain", "PSMain"); P.state(NONE, 2); M = g; for (auto& i : S.item) if (!(i.flags & 24) && !S.mesh[i.mesh].skinned) draw(i, true); P.end(); }
    SDL_GenerateMipmapsForGPUTexture(P.c, S.cube); P.uni(0, f, 768, ++G.ver); M = f; }
  P.tex(13, f[123] > 1.5f ? S.env : S.cube);
  auto quad = [&](const char* e, RT& to, std::initializer_list<Tex*> in) { int k = 4; for (auto x : in) P.tex(k++, x); while (k < 8) P.tex(k++, nullptr); P.mesh = 0; P.begin({colorTo(to.t)}, {to.f}, 1, nullptr); P.state(NONE, 0); P.set("VSQuad", e); P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0); P.end(); };
  if (planar) {   // 平らな鏡。面で折り返したカメラから、鏡の表側だけを描く
    memcpy(g, f, sizeof(g)); for (int i = 0; i < 3; i++) g[64 + i] -= 2 * H[i] * away;
    for (int i = 0; i < 4; i++) { float t = 0, u = 0; for (int j = 0; j < 3; j++) t += f[4 * i + j] * H[j]; for (int j = 0; j < 4; j++) u += f[48 + 4 * j + i] * H[j]; for (int j = 0; j < 4; j++) g[4 * i + j] -= 2 * t * H[j]; for (int j = 0; j < 3; j++) g[48 + 4 * j + i] -= 2 * u * H[j]; }
    g[132] = 0; P.uni(0, g, 768, ++G.ver); auto z = depthTo(rt.planarD.t); P.mesh = 0; P.begin({colorTo(rt.planar.t, SDL_GPU_LOADOP_CLEAR)}, {HDR}, 1, &z); P.state(NONE, 0); P.set("VSQuad", "PSSky"); P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0);
    for (int j = 0; j < 4; j++) g[8 + j] = .32f * H[j]; g[11] -= .00032f; P.uni(0, g, 768, ++G.ver); P.mesh = 1; P.set("VSMain", "PSMain"); P.state(NONE, 2); M = g; for (auto& i : S.item) if (!(i.flags & 152)) draw(i, true); M = f; P.end(); P.uni(0, f, 768, ++G.ver); }
  if (river) {   // 川の反射。平均の勾配 z=.009y で折り返し、水の上だけを描く
    memcpy(g, f, sizeof(g)); const float d = .009f, k = 2.f / (1 + d * d); auto flip = [&](float& y, float& z) { float u = k * (z - d * y); y += u * d; z -= u; }; flip(g[65], g[66]); for (int i = 0; i < 4; i++) { flip(g[4 * i + 1], g[4 * i + 2]); flip(g[52 + i], g[56 + i]); } g[132] = 0; P.uni(0, g, 768, ++G.ver);
    auto z = depthTo(rt.planarD.t); P.mesh = 0; P.begin({colorTo(rt.half.t, SDL_GPU_LOADOP_CLEAR)}, {HDR}, 1, &z); P.state(NONE, 0); P.set("VSQuad", "PSSky"); P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0); g[8] = 0; g[9] = -.32f * .009f; g[10] = .32f; g[11] = .004f; P.uni(0, g, 768, ++G.ver); P.mesh = 1; P.set("VSMain", "PSMain"); P.state(NONE, 2); M = g; for (auto& i : S.item) if (!(i.flags & 152)) draw(i, true); M = f; P.end(); P.uni(0, f, 768, ++G.ver); P.tex(16, rt.half.t); }
  if (outside) {   // 氷の外にある物を、真上から描いておく
    memcpy(g, f, sizeof(g)); const float half = f[159] * .5f; memset(g, 0, 64); memset(g + 48, 0, 64); g[0] = g[5] = 1 / half; g[3] = -f[156] / half; g[7] = -f[157] / half; g[10] = -1.f / 128; g[11] = .5f + f[158] / 128; g[15] = 1; g[48] = g[53] = half; g[51] = f[156]; g[55] = f[157]; g[58] = -128; g[59] = 64 + f[158]; g[63] = 1; g[104] = g[105] = kIce; g[106] = f[159] / kIce; g[107] = g[108] = 1; g[154] = g[132] = 0; P.uni(0, g, 768, ++G.ver);
    auto z = depthTo(G.iceD); P.mesh = 1; P.begin({colorTo(G.iceC, SDL_GPU_LOADOP_CLEAR)}, {HDR}, 1, &z); P.set("VSMain", "PSMain"); M = g; for (auto& i : S.item) if (!(i.flags & (24 | 256))) { P.state(i.flags & 1 ? NONE : BACK, 2); draw(i, true); } M = f; P.end(); P.uni(0, f, 768, ++G.ver); }
  // 本描画。氷と効果は途中の色か奥行きを読むので、そこで描画をいったん閉じて続きから開く
  const bool split = ice || layers; bool begun = false, info = false, depth = false;
  auto open = [&](bool withInfo, bool withDepth) { if (P.p && info == withInfo && depth == withDepth) return; if (P.p) P.end(); info = withInfo; depth = withDepth; const auto load = begun ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_CLEAR; begun = true;
    auto q = colorTo(rt.ms.t, load); if (!split) { q.store_op = SDL_GPU_STOREOP_RESOLVE; q.resolve_texture = rt.hdr.t; } auto z = depthTo(rt.depth.t); z.load_op = load; std::vector<SDL_GPUColorTargetInfo> to{q}; std::vector<Fmt> fmt{HDR}; if (withInfo) { to.push_back(colorTo(rt.info.t, load)); fmt.push_back(INFO); } P.begin(to, fmt, 4, withDepth ? &z : nullptr); };
  auto resolve = [&] { if (P.p) P.end(); auto q = colorTo(rt.ms.t, SDL_GPU_LOADOP_LOAD); q.store_op = SDL_GPU_STOREOP_RESOLVE_AND_STORE; q.resolve_texture = rt.hdr.t; P.begin({q}, {HDR}, 4, nullptr); P.end(); };
  auto opaque = [&](bool ground) { P.mesh = 1; P.set("VSMain", "PSMain"); for (auto& i : S.item) if (!(i.flags & 24) && (!ice || bool(i.flags & 256) == ground)) { P.state(i.flags & 1 ? NONE : BACK, 2); draw(i, true); } };
  open(mirror, true); P.mesh = 0; P.state(NONE, 0); P.set("VSQuad", "PSSky"); P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0); opaque(false);
  if (ice) { resolve(); quad("PSIceDepth", rt.iceDepth, {rt.depth.t}); P.tex(16, rt.hdr.t); P.tex(17, rt.iceDepth.t); P.tex(18, outside ? G.iceC : nullptr); P.tex(19, outside ? G.iceD : nullptr); open(mirror, true); opaque(true); for (int k = 16; k < 20; k++) P.tex(k, nullptr); }
  if (f[92] == 0 && f[95] > 0) { P.set("VSInk", "PSInk"); P.state(FRONT, 2); for (auto& i : S.item) if (!(i.flags & 28)) draw(i, true); }
  P.set("VSMain", "PSMain"); auto alpha = [&](Item& i) { P.state(i.flags & 1 ? NONE : BACK, 1, 1); draw(i, true); };
  if (f[109] > 0) { std::vector<std::pair<float, Item*>> layer; auto held = [&](Item& i) { auto& m = S.mesh[i.mesh]; return m.skinned || m.moved; }; for (auto& i : S.item) if ((i.flags & 152) == 8 && !held(i)) { float d = 0; for (int k = 0; k < 3; k++) d += (S.mesh[i.mesh].box.lo[k] + S.mesh[i.mesh].box.hi[k]) * f[180 + k]; layer.emplace_back(d, &i); }
    std::stable_sort(layer.begin(), layer.end(), [](auto& a, auto& b) { return a.first > b.first; }); auto it = layer.begin(); for (auto& i : S.item) if ((i.flags & 152) == 8) alpha(held(i) ? i : *(it++)->second); }
  else for (auto& i : S.item) if ((i.flags & 24) == 8) alpha(i);
  auto plain = [&](const char* v, const char* e, int z, UINT n, UINT count) { P.mesh = 0; P.state(NONE, z, 1); P.set(v, e); P.now = nullptr; P.apply(); SDL_DrawGPUPrimitives(P.p, n, count, 0, 0); };
  if (S.cells && f[92] != 2) { plain("VSFlow", "PSFlow", 1, 6 * (S.cells - 1) * (S.cells - 1), 1); if (S.sheet) plain("VSSheet", "PSCrest", 2, S.sheet, 1); if (S.crest) plain("VSCrest", "PSCrest", 2, 6 * 8 * 4, S.crest); }
  if ((S.drops || S.particles) && f[92] != 2) plain("VSDrop", "PSDrop", 1, 6, S.drops + S.particles);
  if (dry) { resolve(); quad("PSDown", rt.dry, {rt.hdr.t}); }
  bool bent = false; float shade = 0, lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
  for (u32 k = 0; k < layers; k++) { auto& a = X->layer[k]; bent |= a.bend; if (a.model < 0 || a.shade <= 0) continue; shade = std::max(shade, a.shade); for (int i = 0; i < 3; i++) { lo[i] = std::min(lo[i], a.lo[i]); hi[i] = std::max(hi[i], a.hi[i]); } }
  if (bent) {   // 手前の髪・薄布の奥行き。歪みの前後に使う
    if (P.p) P.end(); auto z = depthTo(rt.veil.t); P.mesh = 1; P.begin({}, {}, 1, &z); P.uni(2, f, 64, ++G.ver); P.set("VSShadowMask", "VfxVeil");
    for (auto& i : S.item) if ((i.flags & 152) == 8 && i.mat >= 0 && S.mat[i.mat].cb[22] >= .5f) { P.state(i.flags & 1 ? NONE : BACK, 2, 0); draw(i, true); } P.end(); }
  bool onLand = false; for (u32 k = 0; k < layers; k++) onLand |= X->layer[k].set[19] < 0;
  if (onLand) {   // VX35 人物だけの奥行き。地面へ貼る模様を、人物に乗せない
    if (P.p) P.end(); auto z = depthTo(rt.actor.t); P.mesh = 1; P.begin({}, {}, 1, &z); P.uni(2, f, 64, ++G.ver); P.set("VSShadowMask", "PSNone");
    for (auto& i : S.item) if (!(i.flags & (16 | 128)) && S.mesh[i.mesh].skinned) { P.state(NONE, 2, 0); draw(i, true); } P.end(); }
  if (shade > 0 && f[71] > 0) {   // 立体の粒の影。粒だけを太陽から描き、描き終えた色へ掛ける
    float v[20]; castView(f + 68, lo, hi, shade, kCast, v); P.uni(11, v, 80, ++G.ver); if (P.p) P.end(); auto z = depthTo(X->castMap); P.mesh = 0; P.begin({}, {}, 1, &z); P.state(NONE, 2, 0); P.set("VfxCastVS", "VfxCastPS");
    for (u32 k = 0; k < layers; k++) { auto& a = X->layer[k]; if (a.model < 0 || a.shade <= 0) continue; P.uni(4, a.set, 256, ++G.ver); P.uni(10, a.look, 128, ++G.ver); P.buf(21, a.spans); P.buf(24, X->model[a.model]); P.apply(); SDL_DrawGPUPrimitives(P.p, X->corners[a.model], a.count, 0, 0); } P.end();
    open(false, false); P.tex(23, rt.depth.t); P.tex(33, X->castMap); P.mesh = 0; P.state(NONE, 0, 3); P.set("VSQuad", "VfxShade"); P.now = nullptr; P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0); P.tex(23, nullptr); P.tex(33, nullptr); }
  for (u32 k = 0; k < layers; k++) { auto& a = X->layer[k]; if (a.model < 0 || a.clear) continue;   // 立体の粒は不透明。奥行きを書きながら先に描き、煙と光を後から重ねる
    open(false, true); P.uni(4, a.set, 256, ++G.ver); P.uni(10, a.look, 128, ++G.ver); P.buf(21, a.spans); P.buf(24, X->model[a.model]); P.mesh = 0; P.state(NONE, 2, 0); P.set("VfxModelVS", "VfxModelPS"); P.now = nullptr; P.apply(); SDL_DrawGPUPrimitives(P.p, X->corners[a.model], a.count, 0, 0); }
  for (u32 k = 0; k < layers; k++) { auto& a = X->layer[k]; if (a.model >= 0) { if (!a.clear) continue;   // VX38 透ける立体。裏の光る縁を足し、写し取った絵を通して表を描く
      auto put = [&](const char* e, int z, int blend) { open(false, true); P.uni(4, a.set, 256, ++G.ver); P.uni(10, a.look, 128, ++G.ver); P.buf(21, a.spans); P.buf(24, X->model[a.model]); P.mesh = 0; P.state(NONE, z, blend); P.set("VfxModelVS", e); P.now = nullptr; P.apply(); SDL_DrawGPUPrimitives(P.p, X->corners[a.model], a.count, 0, 0); };
      put("VfxGlassBack", 1, 2); resolve(); P.tex(20, rt.hdr.t); put("VfxGlassPS", 2, 0); P.tex(20, nullptr); continue; }
    P.uni(4, a.set, 256, ++G.ver); P.buf(21, a.spans); const UINT n = a.count ? 6 : 3, count = a.count ? a.count : 1;
    auto paint = [&](const char* e, bool z, int blend) { open(false, z); P.tex(22, a.count ? nullptr : a.gas); P.tex(23, z ? nullptr : rt.depth.t); P.tex(35, a.set[19] < 0 ? rt.actor.t : nullptr); P.mesh = 0; P.state(NONE, z ? 1 : 0, blend); P.set("VfxVS", e); P.now = nullptr; P.apply(); SDL_DrawGPUPrimitives(P.p, n, count, 0, 0); };
    if (a.bend) { resolve(); P.tex(20, rt.hdr.t); P.tex(34, rt.veil.t); paint(a.count ? "VfxBend" : "VfxHaze", false, 0); P.tex(20, nullptr); P.tex(34, nullptr); }
    if (!a.paint) continue; if (!a.count) { paint("VfxGas", false, 1); continue; }
    if (a.skin) { P.uni(10, a.look, 128, ++G.ver); P.tex(32, X->maps); paint(a.soft ? "VfxSkinSoft" : "VfxSkin", !a.soft, a.add ? 2 : 1); } else paint(a.soft ? "VfxSoft" : "VfxPS", !a.soft, 1); }
  if (split) resolve(); else P.end(); for (int k : {20, 22, 23, 32, 35}) P.tex(k, nullptr); P.tex(16, nullptr); if (S.lit) { P.tex(23, S.ltc[0]); } if (S.moving) P.uni(4, S.objects.data(), (u32)S.objects.size() * 4, ++G.ver); else P.uni(4, nullptr, 0, 0); P.mesh = 0; P.blend = 0;
  quad("PSDown", rt.half, {rt.hdr.t}); const bool gi = f[112] > 0; if (f[191] > 0 || gi || mirror || lens || S.optics) quad("PSDepthLT", rt.ld, {rt.depth.t});
  P.tex(8, nullptr); P.tex(9, nullptr);
  if (gi) { Tex* previous = nullptr; for (int b = 0; b < S.bounces; b++) {
    if (b && S.moving) { auto& to = rt.relay[(b - 1) & 1]; quad("PSRelay", to, {previous}); previous = to.t; }
    if (b) quad("PSIndirect", rt.g2, {dry ? rt.dry.t : rt.half.t, rt.g1.t}); quad("PSMovingBounce", rt.g1, {rt.ld.t, b ? rt.g2.t : dry ? rt.dry.t : rt.half.t, previous}); quad("PSGiX", rt.g2, {rt.g1.t}); quad("PSGiY", rt.g1, {rt.g2.t}); } }
  if (f[191] > 0 && S.ao) { if (!G.aoCS) fail("XeGTAOがありません");
    SDL_GPUStorageTextureReadWriteBinding o[2]{}; o[0].texture = rt.ao.t; o[1].texture = rt.edges.t; auto c = ok(SDL_BeginGPUComputePass(P.c, o, 2, nullptr, 0), "XeGTAO"); SDL_BindGPUComputePipeline(c, G.aoCS); SDL_GPUTextureSamplerBinding x{rt.ld.t, G.s[2]}; SDL_BindGPUComputeSamplers(c, 0, &x, 1); SDL_PushGPUComputeUniformData(P.c, 0, f, 768); SDL_DispatchGPUCompute(c, (rt.w + 7) / 8, (rt.h + 7) / 8, 1); SDL_EndGPUComputePass(c); P.tex(27, rt.ao.t); }
  if (f[191] > 0) { quad("PSNearLT", rt.n1, {rt.ld.t}); quad("PSSoftX", rt.n2, {rt.n1.t}); quad("PSSoftY", rt.n1, {rt.n2.t}); }
  P.tex(8, rt.g1.t); RT* pic = &rt.half;
  if (mirror || lens) { if (mirror) { P.uni(8, S.roomInfo, sizeof(S.roomInfo), ++G.ver); P.tex(30, S.rooms); P.tex(29, planar ? rt.planar.t : nullptr); quad("PSReflectLT", rt.refl, {rt.ld.t, rt.half.t, nullptr, rt.info.t}); P.tex(25, rt.info.t); P.tex(26, rt.ld.t); } quad("PSComposeLT", rt.comp, {rt.half.t, mirror ? rt.refl.t : nullptr, nullptr, rt.n1.t}); pic = &rt.comp; if (lens) { quad("PSLensLT", rt.wide, {rt.ld.t, rt.comp.t}); pic = &rt.wide; } }
  if (S.optics) { P.tex(26, rt.ld.t); quad("PSOptics", rt.optical, {pic->t}); pic = &rt.optical; }
  if (f[96] > 0) { quad("PSBright", rt.b2, {pic->t}); quad("PSBlurXLT", rt.b1, {rt.b2.t}); quad("PSBlurYLT", rt.b2, {rt.b1.t}); quad("PSBlurXLT", rt.b4, {rt.b2.t}); quad("PSBlurYLT", rt.b3, {rt.b4.t}); quad("PSFinal", rt.out, {pic->t, rt.b2.t, rt.b3.t, rt.n1.t}); }
  else quad("PSFinal", rt.out, {pic->t, nullptr, nullptr, rt.n1.t});
  if (S.capture) { RT to{S.linear, rt.w, rt.h, HDR}; const bool b = f[96] > 0; P.tex(28, rt.half.t); quad("PSLinear", to, {pic->t, b ? rt.b2.t : nullptr, b ? rt.b3.t : nullptr, rt.n1.t}); }
  RT* last = &rt.out;
  if (old != g_past.end()) {   // 画素の動き。mode 2 は前のコマと混ぜて、縁のちらつきを抑える
    auto& h = old->second; const Fmt W = SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT;
    auto keep = [&](Buf* from, Buf* to, u32 n) { auto x = SDL_BeginGPUCopyPass(P.c); SDL_GPUBufferLocation a{from, 0}, b{to, 0}; SDL_CopyGPUBufferToBuffer(x, &a, &b, n, false); SDL_EndGPUCopyPass(x); };
    auto remember = [&] { memcpy(h.data, f, 64); memcpy(h.data + 16, f + 136, 16); memcpy(h.data + 20, f + 88, 16); memcpy(h.data + 24, f + 140, 32); memcpy(h.data + 32, f + 110, 8); keep(S.bones, h.bones, sizeof(S.boneBuf)); };
    if (!h.valid) remember(); h.data[34] = h.valid ? 0.f : 1.f; h.data[35] = .75f; P.uni(6, h.data, 144, ++G.ver); P.buf(42, h.bones);
    quad("BackgroundMotion", h.velocity, {rt.depth.t}); P.begin({colorTo(h.velocity.t, SDL_GPU_LOADOP_LOAD)}, {W}, 1, nullptr);
    for (auto& i : S.item) { auto& m = S.mesh[i.mesh]; if ((i.flags & 152) || ((i.flags & 512) && m.box.farAway) || !(m.skinned || m.moved || m.changed || (i.flags & 64))) continue; P.state(i.flags & 1 ? NONE : BACK, 0); SDL_GPUBufferBinding x{m.ib, 0}; P.now = nullptr;
      if (m.kind) { P.mesh = 2; P.set(m.kind == 2 ? "VSTreeMotion" : "VSGrassMotion", "ObjectMotion"); P.buf(m.kind == 1 ? 14 : 15, m.fix); P.apply(); SDL_GPUBufferBinding y{m.inst, 0}; SDL_BindGPUVertexBuffers(P.p, 0, &y, 1); SDL_BindGPUIndexBuffer(P.p, &x, SDL_GPU_INDEXELEMENTSIZE_32BIT);
        if (m.kind == 2) SDL_DrawGPUIndexedPrimitives(P.p, m.ni, i.count, 0, 0, i.start); else for (auto& g : m.groups) SDL_DrawGPUIndexedPrimitives(P.p, m.ni, g.count, 0, 0, g.start); }
      else { P.mesh = 3; P.set("VSMeshMotion", "ObjectMotion"); P.apply(); SDL_GPUBufferBinding y[2] = {{m.vb, 0}, {h.valid && m.prior && std::find(blank.begin(), blank.end(), m.prior) == blank.end() ? m.prior : m.vb, 0}}; SDL_BindGPUVertexBuffers(P.p, 0, y, 2); SDL_BindGPUIndexBuffer(P.p, &x, SDL_GPU_INDEXELEMENTSIZE_32BIT); SDL_DrawGPUIndexedPrimitives(P.p, i.count, 1, i.start, 0, 0); } }
    P.end(); for (auto& m : S.mesh) if (m.vb && (m.skinned || m.changed || m.moved)) { const u32 n = m.nv * sizeof(Vtx); keep(m.vb, m.prior, n); }
    if (h.mode == 2) { quad("FilterHistory", h.next, {rt.out.t, h.velocity.t, h.prev.t}); quad("HistoryColor", rt.out, {h.next.t}); std::swap(h.prev, h.next); } remember(); h.valid = true; }
  if (Z.method) { P.uni(5, Z.args, 32, ++G.ver); if (Z.method == 1) quad("ScaleLinear", G.up, {rt.out.t}); else { quad("Easu", G.upMid, {rt.out.t}); quad("Rcas", G.up, {G.upMid.t}); } last = &G.up; }
  G.shown = *last; if (px) { u32 n = last->w * last->h * 4; if (n > G.downSize) { if (G.down) SDL_ReleaseGPUTransferBuffer(G.d, G.down); G.down = nullptr; G.downSize = 0; SDL_GPUTransferBufferCreateInfo i{SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, n, 0}; G.down = ok(SDL_CreateGPUTransferBuffer(G.d, &i), "読み戻し"); G.downSize = n; }
    auto x = SDL_BeginGPUCopyPass(P.c); SDL_GPUTextureRegion r{last->t, 0, 0, 0, 0, 0, (u32)last->w, (u32)last->h, 1}; SDL_GPUTextureTransferInfo d{G.down, 0, (u32)last->w, (u32)last->h}; SDL_DownloadFromGPUTexture(x, &r, &d); SDL_EndGPUCopyPass(x); }
  close.done = true; if (!px) { ok(SDL_SubmitGPUCommandBuffer(P.c), "送信"); return; }
  auto fence = ok(SDL_SubmitGPUCommandBufferAndAcquireFence(P.c), "送信"); bool w = SDL_WaitForGPUFences(G.d, true, &fence, 1); SDL_ReleaseGPUFence(G.d, fence); ok(w, "描画を待てません");
  auto s = (const u8*)ok(SDL_MapGPUTransferBuffer(G.d, G.down, false), "読み戻し"); for (size_t k = 0, n = (size_t)last->w * last->h; k < n; k++) memcpy(px + k * 3, s + k * 4, 3); SDL_UnmapGPUTransferBuffer(G.d, G.down);
}
API int hr_render(const float* f, u8* px, int shadowsOnce) { return guard(0, [&] { frame(f, px, shadowsOnce); return 1; }); }
API int hr_upscale(const float* f, u8* px, int shadowsOnce, int w, int h, int method, float stops, const wchar_t*) { return guard(0, [&] { if (method < 1 || method > 2) fail("DLSS・DLAA・FSR3 は Windows の Direct3D だけで使えます。upscale は native・linear・fsr1 から選んでください"); if (G.rtIdx < 0) fail("描画先の大きさが未設定です"); auto& r = G.rt[G.rtIdx]; if (w < r.w || h < r.h || w > 2 * r.w || h > 2 * r.h) fail("拡大率は各辺1〜2倍です");
  for (RT* t : {&G.up, &G.upMid}) if (t == &G.up || method == 2) if (!t->t || t->w != w || t->h != h) { if (t->t && G.shown.t == t->t) G.shown = {}; drop(t->t); *t = target(w, h, t == &G.up ? RGBA8 : HDR); } Scale z{method, w, h, {(float)r.w, (float)r.h, (float)w, (float)h, stops}}; frame(f, px, shadowsOnce, z); return 1; }); }
API int hr_temporal(int mode, int reset, const wchar_t*) { return guard(0, [&] { auto& s = cur(); if (!mode) { dropPast(s); return 1; } if (mode < 0 || mode > 2) fail("DLSS・FSR3 は Windows の Direct3D だけで使えます"); auto& h = g_past[&s]; if (reset || mode != h.mode) h.valid = false; h.mode = mode; return 1; }); }
API int hr_vectors(int w, int h, float* out) { return guard(0, [&] { auto i = g_past.find(&cur()); if (!out || i == g_past.end() || !i->second.valid || i->second.velocity.w != w || i->second.velocity.h != h) return 0; readBack(i->second.velocity.t, 0, 0, w, h, out, 16); return 1; }); }
// 検査用。周りの景色の1面を、指定した縮小の段で読む（半精度4成分）
API int hg_cube(int level, int layer, uint16_t* out) { return guard(0, [&] { auto& s = cur(); if (!s.cube || level < 0 || level > 8 || layer < 0 || layer > 5) return 0; u32 w = kCube >> level; readBack(s.cube, level, layer, w, w, out); return 1; }); }
// 材質を画像へ書き出す。256行ずつ描いて読み戻す
API int hr_bake(int mat, int size, float span, float depth, int plane, float* color, float* normal) { return guard(0, [&] { Scene& S = cur(); if (mat < 0 || mat >= (int)S.mat.size() || !color || !normal || size < 32 || size > 4096 || !(span > 0) || plane < 0 || plane > 2) fail("ベイクの材質または出力指定が不正です"); flush();
  const Fmt W = SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT; const int band = std::min(size, 256); struct Two { Tex* t[2] = {}; ~Two() { drop(t[0]); drop(t[1]); } } to; for (auto& t : to.t) t = image(W, size, band, READ | COLOR);
  for (int row = 0; row < size; row += band) { Pass P; P.c = ok(SDL_AcquireGPUCommandBuffer(G.d), "命令"); float v[16] = {(float)size, span, (float)row, depth, (float)plane}; P.uni(1, S.mat[mat].cb, 160, ++G.ver); P.uni(2, v, 64, ++G.ver); P.begin({colorTo(to.t[0]), colorTo(to.t[1])}, {W, W}, 1, nullptr); P.set("VSQuad", "PSBake"); P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0); P.end(); ok(SDL_SubmitGPUCommandBuffer(P.c), "送信");
    const int rows = std::min(band, size - row); readBack(to.t[0], 0, 0, size, rows, color + (size_t)row * size * 4, 16); readBack(to.t[1], 0, 0, size, rows, normal + (size_t)row * size * 4, 16); } return 1; }); }
// GPUの時計と表示番号は取れないので「無い」と答える
API int hr_play_time(int, float*) { return 0; }
// まとまり・距離・葉・遮蔽・三角形の数。GPUのメモリの量は取れないので0のまま
API int hr_view_stats(u64* out) { return guard(0, [&] { if (!out) return 0; memcpy(out, cur().view.stats, sizeof(cur().view.stats)); return 1; }); }
API int hw_stats(u32*) { return 0; }
API int hr_adapter(wchar_t* name) { size_t k = 0; if (name) { for (; k < G.card.size() && k < 127; k++) name[k] = (unsigned char)G.card[k]; name[k] = 0; } return 0; }
API const char* hr_fsr_version() { return "未対応（SDL_GPU）"; }
API int hr_backend(int) { return 0; }                      // DX11・DX12 の切り替えは Windows だけ
// 窓へ直接出す。絵をCPUへ戻さず、文字と体力（hd_set の絵）を重ねる。窓は halo/window.py の Sdl が作る
API int hd_set(int w, int h, const u8* px) { return guard(0, [&] { if (!px || !G.d) { drop(G.over); G.overW = G.overH = 0; return 1; } if (w < 1 || h < 1 || w > 16384 || h > 16384) fail("重ねる絵の大きさが不正です"); if (!G.over || G.overW != w || G.overH != h) { drop(G.over); G.over = image(RGBA8, w, h, READ); G.overW = w; G.overH = h; } put(G.over, px, (u32)w * h * 4, w, h); return 1; }); }
API int hg_claim(SDL_Window* win, int on) { return guard(0, [&] { if (!G.d || !win) fail("描画か窓の準備がまだです"); if (!on) { SDL_WaitForGPUIdle(G.d); SDL_ReleaseWindowFromGPUDevice(G.d, win); return 1; } ok(SDL_ClaimWindowForGPUDevice(G.d, win), "窓をGPUへつなげません"); G.paced = -1; return 1; }); }
API int hg_show(SDL_Window* win, int vsync) { return guard(0, [&] { if (!G.shown.t) fail("出す絵がまだありません");
  if (G.paced != vsync) { auto m = SDL_GPU_PRESENTMODE_VSYNC; if (!vsync) for (auto k : {SDL_GPU_PRESENTMODE_IMMEDIATE, SDL_GPU_PRESENTMODE_MAILBOX}) if (SDL_WindowSupportsGPUPresentMode(G.d, win, k)) { m = k; break; } ok(SDL_SetGPUSwapchainParameters(G.d, win, SDL_GPU_SWAPCHAINCOMPOSITION_SDR, m), "窓の更新の設定"); G.paced = vsync; }
  flush(); Pass P; P.c = ok(SDL_AcquireGPUCommandBuffer(G.d), "命令"); Tex* t = nullptr; Uint32 w = 0, h = 0; if (!SDL_WaitAndAcquireGPUSwapchainTexture(P.c, win, &t, &w, &h)) { std::string why = SDL_GetError(); SDL_CancelGPUCommandBuffer(P.c); fail("窓の絵を用意できません: " + why); }
  if (t) { SDL_GPUBlitInfo b{}; b.source.texture = G.shown.t; b.source.w = G.shown.w; b.source.h = G.shown.h; b.destination.texture = t; b.destination.w = w; b.destination.h = h; b.load_op = SDL_GPU_LOADOP_DONT_CARE; b.filter = SDL_GPU_FILTER_LINEAR; SDL_BlitGPUTexture(P.c, &b);
    if (G.over && G.overW == (int)w && G.overH == (int)h) { P.begin({colorTo(t, SDL_GPU_LOADOP_LOAD)}, {SDL_GetGPUSwapchainTextureFormat(G.d, win)}, 1, nullptr); P.state(SDL_GPU_CULLMODE_NONE, 0, 1); P.set("VSQuad", "PSOverlay"); P.tex(4, G.over); P.apply(); SDL_DrawGPUPrimitives(P.p, 3, 1, 0, 0); P.end(); } }
  ok(SDL_SubmitGPUCommandBuffer(P.c), "送信"); return 1; }); }
