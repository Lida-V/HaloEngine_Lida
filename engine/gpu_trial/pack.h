// Copyright (c) 2026 Lida
// OS05 record.py が書いた1コマ分の入力と、convert.py が書いた資源の番号を読む。
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;
[[noreturn]] inline void die(const std::string& s) { fprintf(stderr, "失敗: %s\n", s.c_str()); fflush(stderr); std::_Exit(2); }
inline std::vector<u8> bytes(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) die(p + " を開けません");
  fseek(f, 0, SEEK_END); std::vector<u8> v(ftell(f)); fseek(f, 0, SEEK_SET);
  if (v.size() && fread(v.data(), 1, v.size(), f) != v.size()) die(p); fclose(f); return v;
}
inline void store(const std::string& p, const void* d, size_t n) { FILE* f = fopen(p.c_str(), "wb"); if (!f || fwrite(d, 1, n, f) != n) die(p + " へ書けません"); fclose(f); }
inline double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Tex { u32 w, h, srgb, levels; const u8* px; };
struct Mat { const u8* p; int tex, nrm, orm, cut; };
struct Mesh { u32 nv, ni; const u8 *v, *i; };
struct Item { int mesh, start, count, mat, flags; };
struct View { const u8* f; u32 bones; const u8* b; std::vector<std::pair<u32, const u8*>> moved; };
struct Pack {
  std::vector<u8> raw; u32 w, h, ss; std::vector<Tex> tex; std::vector<Mat> mat; std::vector<Mesh> mesh; std::vector<Item> item; std::vector<View> view;
  explicit Pack(const std::string& path) : raw(bytes(path)) {
    const u8* p = raw.data(); auto u = [&] { u32 x; memcpy(&x, p, 4); p += 4; return x; };
    if (u() != 0x35305348) die("記録の形式が違います");
    w = u(); h = u(); ss = u(); u32 nt = u(), nm = u(), ng = u(), ni = u(), nv = u();
    for (u32 k = 0; k < nt; k++) { Tex t; t.w = u(); t.h = u(); t.srgb = u(); t.levels = u(); t.px = p; u32 a = t.w, b = t.h; for (u32 l = 0; l < t.levels; l++) { p += (size_t)a * b * 4; a = a > 1 ? a / 2 : 1; b = b > 1 ? b / 2 : 1; } tex.push_back(t); }
    for (u32 k = 0; k < nm; k++) { Mat m; m.p = p; p += 160; m.tex = u(); m.nrm = u(); m.orm = u(); m.cut = u(); mat.push_back(m); }
    for (u32 k = 0; k < ng; k++) { Mesh m; m.nv = u(); m.ni = u(); m.v = p; p += (size_t)m.nv * 84; m.i = p; p += (size_t)m.ni * 4; mesh.push_back(m); }
    for (u32 k = 0; k < ni; k++) { Item i; i.mesh = u(); i.start = u(); i.count = u(); i.mat = u(); i.flags = u(); item.push_back(i); }
    for (u32 k = 0; k < nv; k++) { View v; v.f = p; p += 768; v.bones = u(); u32 n = u(); v.b = p; p += (size_t)v.bones * 48; while (n--) { u32 g = u(); v.moved.push_back({g, p}); p += (size_t)mesh[g].nv * 84; } view.push_back(v); }
    if (p != raw.data() + raw.size()) die("記録の長さが合いません");
  }
};
struct Slot { char kind; std::string name; u32 set, at, a, layers, ms; };
struct Code { std::vector<u8> spv; std::vector<Slot> slot; int count(char k) const { int n = 0; for (auto& s : slot) n += s.kind == k; return n; } };
inline Code code(const std::string& dir, const std::string& e) {
  Code c; c.spv = bytes(dir + "/" + e + ".spv"); auto t = bytes(dir + "/" + e + ".txt"); t.push_back(0);
  for (char* l = strtok((char*)t.data(), "\n"); l; l = strtok(nullptr, "\n")) { Slot s; char n[64]; if (sscanf(l, "%c %63s %u %u %u %u %u", &s.kind, n, &s.set, &s.at, &s.a, &s.layers, &s.ms) != 7) die(l); s.name = n; c.slot.push_back(s); }
  return c;
}
