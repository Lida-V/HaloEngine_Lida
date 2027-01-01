// Copyright (c) 2026 Lida
// OS05 SDL_GPU で、記録した1コマを本体と同じ順番に描く。 trial_sdl 記録 シェーダー 出力 [繰り返し] [方式名]
#include <SDL3/SDL.h>
#include "pack.h"
#include <map>
static SDL_GPUDevice* D;
template <class T> static T* ok(T* p, const char* what) { if (!p) die(std::string(what) + ": " + SDL_GetError()); return p; }
static void ok(bool b, const char* what) { if (!b) die(std::string(what) + ": " + SDL_GetError()); }
static SDL_GPUTexture* image(SDL_GPUTextureFormat f, u32 w, u32 h, u32 use, u32 levels = 1, SDL_GPUSampleCount n = SDL_GPU_SAMPLECOUNT_1, SDL_GPUTextureType t = SDL_GPU_TEXTURETYPE_2D, u32 layers = 1) {
  SDL_GPUTextureCreateInfo c{}; c.type = t; c.format = f; c.usage = use; c.width = w; c.height = h; c.layer_count_or_depth = layers; c.num_levels = levels; c.sample_count = n; return ok(SDL_CreateGPUTexture(D, &c), "画像"); }
static SDL_GPUBuffer* buffer(u32 n, u32 use) { SDL_GPUBufferCreateInfo c{}; c.usage = use; c.size = n; return ok(SDL_CreateGPUBuffer(D, &c), "バッファ"); }
struct Upload {   // まとめて送る
  SDL_GPUCommandBuffer* c; SDL_GPUCopyPass* p; std::vector<SDL_GPUTransferBuffer*> used;
  Upload() { c = ok(SDL_AcquireGPUCommandBuffer(D), "命令"); p = SDL_BeginGPUCopyPass(c); }
  SDL_GPUTransferBuffer* put(const void* d, u32 n) { SDL_GPUTransferBufferCreateInfo i{SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, n, 0}; auto t = ok(SDL_CreateGPUTransferBuffer(D, &i), "転送"); memcpy(ok(SDL_MapGPUTransferBuffer(D, t, false), "転送"), d, n); SDL_UnmapGPUTransferBuffer(D, t); used.push_back(t); return t; }
  void to(SDL_GPUBuffer* b, const void* d, u32 n) { SDL_GPUTransferBufferLocation s{put(d, n), 0}; SDL_GPUBufferRegion r{b, 0, n}; SDL_UploadToGPUBuffer(p, &s, &r, false); }
  void to(SDL_GPUTexture* t, const void* d, u32 n, u32 w, u32 h, u32 level, u32 layer = 0) { SDL_GPUTextureTransferInfo s{put(d, n), 0, 0, 0}; SDL_GPUTextureRegion r{t, level, layer, 0, 0, 0, w, h, 1}; SDL_UploadToGPUTexture(p, &s, &r, false); }
  void end() { SDL_EndGPUCopyPass(p); ok(SDL_SubmitGPUCommandBuffer(c), "送信"); for (auto t : used) SDL_ReleaseGPUTransferBuffer(D, t); used.clear(); }
};
struct Shader { SDL_GPUShader* s = nullptr; Code c; std::vector<Slot> tex, buf; std::vector<std::string> uni; std::vector<std::string> samp; };
static Shader shader(const std::string& dir, const char* e) {
  Shader r; r.c = code(dir, e); std::map<u32, std::string> P;
  for (auto& s : r.c.slot) { if (s.kind == 'T') r.tex.push_back(s); if (s.kind == 'S') r.buf.push_back(s); if (s.kind == 'U') r.uni.push_back(s.name); if (s.kind == 'P') P[s.at] = s.name; }
  for (u32 k = 0; k < r.tex.size(); k++) r.samp.push_back(P.count(k) ? P[k] : "clampS");
  SDL_GPUShaderCreateInfo c{}; c.code_size = r.c.spv.size(); c.code = r.c.spv.data(); c.entrypoint = e; c.format = SDL_GPU_SHADERFORMAT_SPIRV; c.stage = e[0] == 'V' ? SDL_GPU_SHADERSTAGE_VERTEX : SDL_GPU_SHADERSTAGE_FRAGMENT;
  c.num_samplers = r.tex.size(); c.num_storage_buffers = r.buf.size(); c.num_uniform_buffers = r.uni.size(); r.s = ok(SDL_CreateGPUShader(D, &c), e); return r; }
int main(int n, char** a) {
  if (n < 4) die("trial_sdl 記録 シェーダー 出力 [繰り返し] [方式名]");
  Pack K(a[1]); std::string dir = a[2], out = a[3]; int loops = n > 4 ? atoi(a[4]) : 0; double t0 = now();
  ok(SDL_Init(SDL_INIT_VIDEO), "SDL"); D = ok(SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, getenv("HALO_GPU_DEBUG") != nullptr, n > 5 ? a[5] : "vulkan"), "GPU");
  const char* card = SDL_GetStringProperty(SDL_GetGPUDeviceProperties(D), SDL_PROP_GPU_DEVICE_NAME_STRING, "?"); double tDevice = now();
  const auto HDR = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, Z = SDL_GPU_TEXTUREFORMAT_D32_FLOAT, OUT = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM; const auto X4 = SDL_GPU_SAMPLECOUNT_4, X1 = SDL_GPU_SAMPLECOUNT_1;
  const u32 T = SDL_GPU_TEXTUREUSAGE_SAMPLER, C = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET, DS = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET, W = K.w * K.ss, H = K.h * K.ss, shadow = 4096;
  std::map<std::string, Shader> S; for (auto e : {"VSShadow0", "VSShadow1", "VSMain", "VSInk", "VSQuad", "PSSky", "PSMain", "PSInk", "PSDown", "PSFinal", "PSDepth"}) S[e] = shader(dir, e);
  double tShader = now();
  SDL_GPUVertexBufferDescription vb{0, 84, SDL_GPU_VERTEXINPUTRATE_VERTEX, 0}; const auto F = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
  SDL_GPUVertexAttribute at[] = {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 12}, {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 24}, {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 36}, {4, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 44}, {5, 0, F, 60}, {6, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 64}, {7, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4, 80}};
  auto pipe = [&](const char* v, const char* p, SDL_GPUCullMode cull, SDL_GPUTextureFormat color, SDL_GPUSampleCount count, int depth, bool blend, bool mesh) {   // depth 0 なし・1 読むだけ・2 書く・3 影
    static Shader none; if (!p && !none.s) { auto b = bytes(dir + "/PSNone.spv"); SDL_GPUShaderCreateInfo c{}; c.code_size = b.size(); c.code = b.data(); c.entrypoint = "PSNone"; c.format = SDL_GPU_SHADERFORMAT_SPIRV; c.stage = SDL_GPU_SHADERSTAGE_FRAGMENT; none.s = ok(SDL_CreateGPUShader(D, &c), "PSNone"); }
    SDL_GPUGraphicsPipelineCreateInfo c{}; c.vertex_shader = S[v].s; c.fragment_shader = p ? S[p].s : none.s; if (mesh) c.vertex_input_state = {&vb, 1, at, 8}; c.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    c.rasterizer_state.cull_mode = cull; c.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE; c.rasterizer_state.enable_depth_clip = depth != 3; if (depth == 3) { c.rasterizer_state.enable_depth_bias = true; c.rasterizer_state.depth_bias_slope_factor = 1.5f; }
    c.multisample_state.sample_count = count; c.depth_stencil_state.enable_depth_test = depth > 0; c.depth_stencil_state.enable_depth_write = depth > 1; c.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
    SDL_GPUColorTargetDescription q{}; q.format = color; if (blend) { auto& b = q.blend_state; b.enable_blend = true; b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA; b.dst_color_blendfactor = b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA; b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO; b.color_blend_op = b.alpha_blend_op = SDL_GPU_BLENDOP_ADD; }
    if (depth != 3) { c.target_info.color_target_descriptions = &q; c.target_info.num_color_targets = 1; } if (mesh || depth) { c.target_info.has_depth_stencil_target = true; c.target_info.depth_stencil_format = Z; }
    if (!mesh && count == X4) { c.target_info.has_depth_stencil_target = true; c.target_info.depth_stencil_format = Z; }
    return ok(SDL_CreateGPUGraphicsPipeline(D, &c), v); };
  const auto NONE = SDL_GPU_CULLMODE_NONE, BACK = SDL_GPU_CULLMODE_BACK, FRONT = SDL_GPU_CULLMODE_FRONT;
  auto pS0 = pipe("VSShadow0", nullptr, NONE, HDR, X1, 3, false, true), pS1 = pipe("VSShadow1", nullptr, NONE, HDR, X1, 3, false, true), pSky = pipe("VSQuad", "PSSky", NONE, HDR, X4, 0, false, false);
  SDL_GPUGraphicsPipeline* pMain[2] = {pipe("VSMain", "PSMain", BACK, HDR, X4, 2, false, true), pipe("VSMain", "PSMain", NONE, HDR, X4, 2, false, true)}; auto pInk = pipe("VSInk", "PSInk", FRONT, HDR, X4, 2, false, true);
  SDL_GPUGraphicsPipeline* pAlpha[2] = {pipe("VSMain", "PSMain", BACK, HDR, X4, 1, true, true), pipe("VSMain", "PSMain", NONE, HDR, X4, 1, true, true)}; auto pDown = pipe("VSQuad", "PSDown", NONE, HDR, X1, 0, false, false), pFinal = pipe("VSQuad", "PSFinal", NONE, OUT, X1, 0, false, false), pDepth = pipe("VSQuad", "PSDepth", NONE, SDL_GPU_TEXTUREFORMAT_R32_FLOAT, X1, 0, false, false);
  double tPipe = now();
  std::vector<SDL_GPUTexture*> tex; std::vector<SDL_GPUBuffer*> vtx, idx; Upload* U = new Upload; size_t pending = 0;
  auto flush = [&](size_t add) { if ((pending += add) > (256u << 20)) { U->end(); delete U; U = new Upload; pending = 0; } };
  for (auto& t : K.tex) { auto g = image(t.srgb ? SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB : SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, t.w, t.h, T, t.levels); const u8* p = t.px; u32 w = t.w, h = t.h;
    for (u32 l = 0; l < t.levels; l++) { U->to(g, p, w * h * 4, w, h, l); p += (size_t)w * h * 4; flush((size_t)w * h * 4); w = w > 1 ? w / 2 : 1; h = h > 1 ? h / 2 : 1; } tex.push_back(g); }
  const u32 READ = SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ;
  for (auto& m : K.mesh) { vtx.push_back(buffer(m.nv * 84, SDL_GPU_BUFFERUSAGE_VERTEX | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ)); idx.push_back(buffer(m.ni * 4, SDL_GPU_BUFFERUSAGE_INDEX)); U->to(vtx.back(), m.v, m.nv * 84); U->to(idx.back(), m.i, m.ni * 4); }
  std::vector<u8> zero(1 << 16); auto bones = buffer(256 * 48, READ), blank = buffer(1 << 16, READ); U->to(blank, zero.data(), 1 << 16);
  auto black = image(SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 1, 1, T), blackArray = image(SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 1, 1, T, 1, X1, SDL_GPU_TEXTURETYPE_2D_ARRAY, 2), blackCube = image(SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 1, 1, T, 1, X1, SDL_GPU_TEXTURETYPE_CUBE, 6);
  U->to(black, zero.data(), 4, 1, 1, 0); for (u32 k = 0; k < 2; k++) U->to(blackArray, zero.data(), 4, 1, 1, 0, k); for (u32 k = 0; k < 6; k++) U->to(blackCube, zero.data(), 4, 1, 1, 0, k); U->end(); delete U;
  SDL_GPUTexture* sh[2] = {image(Z, shadow, shadow, T | DS), image(Z, shadow, shadow, T | DS)}; auto ms = image(HDR, W, H, C, 1, X4), depth = image(Z, W, H, DS | T, 1, X4), far = image(SDL_GPU_TEXTUREFORMAT_R32_FLOAT, K.w, K.h, C), hdr = image(HDR, W, H, T | C), half = image(HDR, K.w, K.h, T | C), pic = image(OUT, K.w, K.h, C);
  std::map<std::string, SDL_GPUSampler*> smp; { SDL_GPUSamplerCreateInfo s{}; s.min_filter = s.mag_filter = SDL_GPU_FILTER_LINEAR; s.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR; s.max_lod = 1000; auto q = s; q.enable_anisotropy = true; q.max_anisotropy = 8; smp["lin"] = SDL_CreateGPUSampler(D, &q);
    s.address_mode_u = s.address_mode_v = s.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE; smp["clampS"] = SDL_CreateGPUSampler(D, &s); s.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST; s.enable_compare = true; s.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL; smp["cmp"] = SDL_CreateGPUSampler(D, &s); }
  SDL_GPUTransferBufferCreateInfo ti{SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, K.w * K.h * 8, 0}; auto down = ok(SDL_CreateGPUTransferBuffer(D, &ti), "読み戻し"); double tScene = now(); int draws = 0;
  auto send = [&](View& v) { Upload u; u.to(bones, v.b, v.bones * 48); for (auto& m : v.moved) u.to(vtx[m.first], m.second, K.mesh[m.first].nv * 84); u.end(); };
  auto render = [&](View& v, bool read) {
    auto c = ok(SDL_AcquireGPUCommandBuffer(D), "命令"); auto f = (const float*)v.f; std::map<std::string, SDL_GPUTexture*> bound{{"shadow0", sh[0]}, {"shadow1", sh[1]}}; SDL_GPURenderPass* p = nullptr;
    auto push = [&](const char* e, const u8* mat) { auto& s = S[e]; for (u32 k = 0; k < s.uni.size(); k++) { const void* d = s.uni[k] == "Frame" ? v.f : s.uni[k] == "Mat" ? mat : zero.data(); u32 z = s.uni[k] == "Frame" ? 768 : s.uni[k] == "Mat" ? 160 : s.uni[k] == "Weather" ? 3104 : 64; (e[0] == 'V' ? SDL_PushGPUVertexUniformData : SDL_PushGPUFragmentUniformData)(c, k, d, z); } };
    auto bind = [&](const char* e) { auto& s = S[e]; std::vector<SDL_GPUTextureSamplerBinding> t; std::vector<SDL_GPUBuffer*> b;
      for (u32 k = 0; k < s.tex.size(); k++) { auto& q = s.tex[k]; auto i = bound.find(q.name); t.push_back({i != bound.end() && i->second ? i->second : q.a == 3 ? blackCube : q.layers ? blackArray : black, smp[s.samp[k]]}); }
      for (auto& q : s.buf) b.push_back(q.name == "bones" ? bones : blank); bool V = e[0] == 'V';
      if (t.size()) (V ? SDL_BindGPUVertexSamplers : SDL_BindGPUFragmentSamplers)(p, 0, t.data(), t.size()); if (b.size()) (V ? SDL_BindGPUVertexStorageBuffers : SDL_BindGPUFragmentStorageBuffers)(p, 0, b.data(), b.size()); };
    auto draw = [&](Item& i, const char* ve, const char* pe) { if (pe) { auto& m = K.mat[i.mat]; auto g = [&](int k) { return k < 0 ? nullptr : tex[k]; }; bound["tex"] = g(m.tex); bound["nrm"] = g(m.nrm); bound["orm"] = g(m.orm); push(ve, m.p); push(pe, m.p); bind(pe); }
      SDL_GPUBufferBinding b{vtx[i.mesh], 0}, x{idx[i.mesh], 0}; SDL_BindGPUVertexBuffers(p, 0, &b, 1); SDL_BindGPUIndexBuffer(p, &x, SDL_GPU_INDEXELEMENTSIZE_32BIT); SDL_DrawGPUIndexedPrimitives(p, i.count, 1, i.start, 0, 0); draws++; };
    for (int k = 0; k < 2; k++) { SDL_GPUDepthStencilTargetInfo z{}; z.texture = sh[k]; z.clear_depth = 1; z.load_op = SDL_GPU_LOADOP_CLEAR; z.store_op = SDL_GPU_STOREOP_STORE; z.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE; z.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE; z.cycle = true;
      const char* e = k ? "VSShadow1" : "VSShadow0"; p = SDL_BeginGPURenderPass(c, nullptr, 0, &z); SDL_BindGPUGraphicsPipeline(p, k ? pS1 : pS0); push(e, nullptr); bind(e); for (auto& i : K.item) if (!(i.flags & (2 | 8 | 128))) draw(i, e, nullptr); SDL_EndGPURenderPass(p); }
    SDL_GPUColorTargetInfo q{}; q.texture = ms; q.load_op = SDL_GPU_LOADOP_CLEAR; q.store_op = SDL_GPU_STOREOP_RESOLVE; q.resolve_texture = hdr; q.cycle = q.cycle_resolve_texture = true; SDL_GPUDepthStencilTargetInfo z{}; z.texture = depth; z.clear_depth = 1; z.load_op = SDL_GPU_LOADOP_CLEAR; z.store_op = SDL_GPU_STOREOP_STORE; z.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE; z.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE; z.cycle = true;
    p = SDL_BeginGPURenderPass(c, &q, 1, &z); SDL_BindGPUGraphicsPipeline(p, pSky); push("PSSky", nullptr); bind("PSSky"); SDL_DrawGPUPrimitives(p, 3, 1, 0, 0);
    auto many = [&](SDL_GPUGraphicsPipeline** g, bool two, const char* ve, const char* pe, int mask, int want) { SDL_GPUGraphicsPipeline* last = nullptr; for (auto& i : K.item) if ((i.flags & mask) == want) { auto x = g[two && (i.flags & 1)]; if (x != last) { SDL_BindGPUGraphicsPipeline(p, x); bind(ve); last = x; } draw(i, ve, pe); } };
    many(pMain, true, "VSMain", "PSMain", 24 | 128, 0); if (f[92] == 0 && f[95] > 0) many(&pInk, false, "VSInk", "PSInk", 28 | 128, 0); many(pAlpha, true, "VSMain", "PSMain", 24 | 128, 8); SDL_EndGPURenderPass(p);
    auto quad = [&](SDL_GPUGraphicsPipeline* g, const char* e, SDL_GPUTexture* to, SDL_GPUTexture* from) { SDL_GPUColorTargetInfo q{}; q.texture = to; q.load_op = SDL_GPU_LOADOP_DONT_CARE; q.store_op = SDL_GPU_STOREOP_STORE; q.cycle = true; bound["src"] = from; p = SDL_BeginGPURenderPass(c, &q, 1, nullptr); SDL_BindGPUGraphicsPipeline(p, g); push(e, nullptr); bind(e); SDL_DrawGPUPrimitives(p, 3, 1, 0, 0); SDL_EndGPURenderPass(p); };
    quad(pDown, "PSDown", half, hdr); bound["depthMS"] = depth; quad(pDepth, "PSDepth", far, nullptr); quad(pFinal, "PSFinal", pic, half);
    if (read) { auto x = SDL_BeginGPUCopyPass(c); SDL_GPUTextureRegion r{pic, 0, 0, 0, 0, 0, K.w, K.h, 1}; SDL_GPUTextureTransferInfo d{down, 0, K.w, K.h}; SDL_DownloadFromGPUTexture(x, &r, &d); r.texture = far; d.offset = K.w * K.h * 4; SDL_DownloadFromGPUTexture(x, &r, &d); SDL_EndGPUCopyPass(x); }
    auto fence = ok(SDL_SubmitGPUCommandBufferAndAcquireFence(c), "送信"); ok(SDL_WaitForGPUFences(D, true, &fence, 1), "待ち"); SDL_ReleaseGPUFence(D, fence); };
  double first = 0; draws = 0; for (size_t k = 0; k < K.view.size(); k++) { double b = now(); send(K.view[k]); render(K.view[k], true); if (!k) first = now() - b; auto got = (u8*)ok(SDL_MapGPUTransferBuffer(D, down, false), "読み戻し"); store(out + "/view" + std::to_string(k) + ".rgba", got, K.w * K.h * 4); store(out + "/depth" + std::to_string(k) + ".f32", got + K.w * K.h * 4, K.w * K.h * 4); SDL_UnmapGPUTransferBuffer(D, down); }
  const int calls = draws / (int)K.view.size();
  { // 計算シェーダー：全部品の骨の変形
    auto s = code(dir, "CSSkin"); SDL_GPUComputePipelineCreateInfo c{}; c.code_size = s.spv.size(); c.code = s.spv.data(); c.entrypoint = "CSSkin"; c.format = SDL_GPU_SHADERFORMAT_SPIRV; c.num_readonly_storage_buffers = 2; c.num_readwrite_storage_buffers = 1; c.num_uniform_buffers = 1; c.threadcount_x = 64; c.threadcount_y = c.threadcount_z = 1; auto g = ok(SDL_CreateGPUComputePipeline(D, &c), "計算");
    std::vector<u8> all; for (size_t m = 0; m < K.mesh.size(); m++) { u32 nv = K.mesh[m].nv; auto o = buffer(nv * 16, SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE); SDL_GPUTransferBufferCreateInfo i{SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, nv * 16, 0}; auto t = SDL_CreateGPUTransferBuffer(D, &i); auto q = SDL_AcquireGPUCommandBuffer(D); u32 u[4] = {nv, 21, 0, 0}; SDL_PushGPUComputeUniformData(q, 0, u, 16);
      SDL_GPUStorageBufferReadWriteBinding w{o, false}; auto p = SDL_BeginGPUComputePass(q, nullptr, 0, &w, 1); SDL_BindGPUComputePipeline(p, g); SDL_GPUBuffer* r[2] = {vtx[m], bones}; SDL_BindGPUComputeStorageBuffers(p, 0, r, 2); SDL_DispatchGPUCompute(p, (nv + 63) / 64, 1, 1); SDL_EndGPUComputePass(p);
      auto x = SDL_BeginGPUCopyPass(q); SDL_GPUBufferRegion b{o, 0, nv * 16}; SDL_GPUTransferBufferLocation d{t, 0}; SDL_DownloadFromGPUBuffer(x, &b, &d); SDL_EndGPUCopyPass(x); auto fence = SDL_SubmitGPUCommandBufferAndAcquireFence(q); SDL_WaitForGPUFences(D, true, &fence, 1); SDL_ReleaseGPUFence(D, fence); auto d2 = (u8*)SDL_MapGPUTransferBuffer(D, t, false); all.insert(all.end(), d2, d2 + nv * 16); SDL_UnmapGPUTransferBuffer(D, t); SDL_ReleaseGPUTransferBuffer(D, t); SDL_ReleaseGPUBuffer(D, o); }
    store(out + "/skin.f32", all.data(), all.size()); }
  std::vector<double> ms1; for (int k = 0; k < loops; k++) { double b = now(); render(K.view[k % K.view.size()], false); ms1.push_back(now() - b); }
  printf("{\"api\":\"SDL_GPU %s\",\"card\":\"%s\",\"device_ms\":%.1f,\"shader_ms\":%.1f,\"pipeline_ms\":%.1f,\"scene_ms\":%.1f,\"first_ms\":%.1f,\"draws\":%d,\"frame_ms\":[", SDL_GetGPUDeviceDriver(D), card, tDevice - t0, tShader - tDevice, tPipe - tShader, tScene - tPipe, first, calls);
  for (size_t k = 0; k < ms1.size(); k++) printf("%s%.3f", k ? "," : "", ms1[k]); printf("]}\n"); SDL_WaitForGPUIdle(D); fflush(stdout); std::_Exit(0);
}
