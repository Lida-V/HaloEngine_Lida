// Copyright (c) 2026 Lida
// OS07 音を出す部分。halo_sound.cpp（Windows の XAudio2）と同じ関数名・引数で、混ぜるのは自前、出すのは SDL3。
// 混ぜる所（mix）は出力先を知らない。ha_silent で開くと、ha_render で同じ波形を取り出して照合できる。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>
#define API extern "C" __declspec(dllexport)

// 使うのは7つだけ。SDL3 の ABI は 3.x の間で変わらない。
extern "C" {
struct SDL_AudioStream; struct SDL_AudioSpec { int format, channels, freq; };
typedef void (*SDL_AudioStreamCallback)(void*, SDL_AudioStream*, int, int);
bool SDL_InitSubSystem(uint32_t); void SDL_QuitSubSystem(uint32_t); bool SDL_SetHint(const char*, const char*);
SDL_AudioStream* SDL_OpenAudioDeviceStream(uint32_t, const SDL_AudioSpec*, SDL_AudioStreamCallback, void*);
bool SDL_ResumeAudioStreamDevice(SDL_AudioStream*); void SDL_DestroyAudioStream(SDL_AudioStream*);
bool SDL_PutAudioStreamData(SDL_AudioStream*, const void*, int); const char* SDL_GetCurrentAudioDriver();
}

namespace {
constexpr int RATE = 48000, VOICES = 24, SHOTS = 32, BLOCKS = 24, PIECE = 512;
constexpr float GLIDE = 1.f / 480;       // 大きさの変化は10ミリ秒かけ、段差の音を出さない
struct Mono { int id; float gain, pan, ratio; double at; };
struct Voice { const std::vector<float>* x = nullptr; double at = 0, step = 1; float l = 0, r = 0; Mono state{}; };
struct Loop { const std::vector<float>* x = nullptr; size_t at = 0; float now = 0, want = 0; };
struct Shot { std::vector<float> x; size_t at = 0; };
struct Player {
  std::mutex lock; bool open = false; SDL_AudioStream* stream = nullptr;
  std::map<int, std::vector<float>> pcm; std::map<int, Loop> loops; Voice voice[VOICES]; Shot shot[SHOTS];
  std::vector<float> block[BLOCKS]; int head = 0, queued = 0; size_t at = 0; float volume = 1, target = 1;
  uint64_t mixed = 0, starved = 0, asked = 0;
} A;

float glide(float v, float to) { return v < to ? std::min(to, v + GLIDE) : std::max(to, v - GLIDE); }
// 鍵を持って呼ぶ。o は左右交互の n 組
void mix(float* o, int n) {
  std::fill(o, o + 2 * n, 0.f);
  for (auto& v : A.voice) if (v.x) {
    const auto& x = *v.x; const double end = (double)x.size() - 1; int i = 0;
    for (; i < n && v.at < end; i++, v.at += v.step) { size_t k = (size_t)v.at; double f = v.at - k; float s = (float)(x[k] + (x[k + 1] - x[k]) * f); o[2 * i] += s * v.l; o[2 * i + 1] += s * v.r; }
    if (v.at >= end) v.x = nullptr;
  }
  for (auto& q : A.loops) { auto& p = q.second; const auto& x = *p.x;
    for (int i = 0; i < n; i++) { p.now = glide(p.now, p.want); float s = x[p.at] * p.now * .70710678f; o[2 * i] += s; o[2 * i + 1] += s; if (++p.at == x.size()) p.at = 0; } }
  for (auto& s : A.shot) if (!s.x.empty()) { size_t k = std::min((size_t)n * 2, s.x.size() - s.at); for (size_t i = 0; i < k; i++) o[i] += s.x[s.at + i]; if ((s.at += k) == s.x.size()) s.x.clear(); }
  int i = 0;
  while (i < 2 * n && A.queued) { auto& b = A.block[A.head]; size_t k = std::min((size_t)(2 * n - i), b.size() - A.at); for (size_t j = 0; j < k; j++) o[i + j] += b[A.at + j]; i += (int)k;
    if ((A.at += k) == b.size()) { A.at = 0; A.head = (A.head + 1) % BLOCKS; A.queued--; } }
  A.asked += A.mixed ? 1 : 0; A.starved += (uint64_t)(2 * n - i) / 2; A.mixed += n;
  for (int k = 0; k < n; k++) { A.volume = glide(A.volume, A.target); o[2 * k] *= A.volume; o[2 * k + 1] *= A.volume; }
}
void feed(void*, SDL_AudioStream* s, int more, int) {      // SDL の音の処理から呼ばれる
  float o[2 * PIECE];
  for (int n = (more + 7) / 8; n > 0;) { int k = std::min(n, PIECE); { std::lock_guard<std::mutex> g(A.lock); mix(o, k); } SDL_PutAudioStreamData(s, o, k * 8); n -= k; }
}
bool ready(int id) { return A.open && A.pcm.count(id); }
}

API void ha_stream_reset() { std::lock_guard<std::mutex> g(A.lock); A.head = A.queued = 0; A.at = 0; }
API void ha_close() {
  if (A.stream) { SDL_DestroyAudioStream(A.stream); SDL_QuitSubSystem(0x10u); A.stream = nullptr; }     // 先に音の処理を止めてから中身を捨てる
  std::lock_guard<std::mutex> g(A.lock);
  for (auto& v : A.voice) v = {}; for (auto& s : A.shot) s = {}; for (auto& b : A.block) b.clear();
  A.loops.clear(); A.pcm.clear(); A.head = A.queued = 0; A.at = 0; A.volume = A.target = 1; A.mixed = A.starved = A.asked = 0; A.open = false;
}
API int ha_silent() { ha_close(); A.open = true; return 1; }
API int ha_render(float* out, int frames) { if (!A.open || A.stream || !out || frames < 1) return 0; std::lock_guard<std::mutex> g(A.lock); mix(out, frames); return 1; }
API int ha_open() {      // 音の出る先が無ければ 0（音なしで続ける）
  ha_close(); SDL_SetHint("SDL_AUDIO_DEVICE_SAMPLE_FRAMES", "512");
  if (!SDL_InitSubSystem(0x10u)) return 0;
  SDL_AudioSpec f{0x8120, 2, RATE}; A.open = true;
  A.stream = SDL_OpenAudioDeviceStream(0xFFFFFFFFu, &f, feed, nullptr);
  if (!A.stream || !SDL_ResumeAudioStreamDevice(A.stream)) { if (A.stream) ha_close(); else { SDL_QuitSubSystem(0x10u); A.open = false; } return 0; }
  return 1;
}
API const char* ha_driver() { return A.stream ? SDL_GetCurrentAudioDriver() : ""; }
API int ha_load(int id, const float* s, int n) {      // 48000Hz・1チャンネル。鳴っている物は差し替えない
  if (!A.open || !s || n < 1 || A.pcm.count(id)) return 0;
  std::vector<float> x(s, s + n); std::lock_guard<std::mutex> g(A.lock); A.pcm[id].swap(x); return 1; }
static bool validMono(const Mono& m) {
  return A.pcm.count(m.id) && m.at>=0 && m.at<double(A.pcm.at(m.id).size())
      && m.gain>=0 && m.gain<=16777216 && m.pan>=-1 && m.pan<=1 && m.ratio>=.5 && m.ratio<=2;
}
static Voice monoVoice(const Mono& m) {
  return {&A.pcm.at(m.id), m.at, m.ratio, m.gain*std::sqrt((1-m.pan)*.5f),
          m.gain*std::sqrt((1+m.pan)*.5f), m};
}
API int ha_play(int id, float gain, float pan, float ratio) {
  std::lock_guard<std::mutex> g(A.lock);
  Mono m{id,gain,std::clamp(pan,-1.f,1.f),std::clamp(ratio,.5f,2.f),0};
  if (!A.open || !validMono(m)) return 0;
  for (auto& v : A.voice) if (!v.x) { v=monoVoice(m); return 1; }
  return 0;
}
API int ha_mono_pending(Mono* out, int capacity) {
  if (!out || capacity<VOICES) return -1;
  std::lock_guard<std::mutex> g(A.lock);
  int n=0;
  for (const auto& v : A.voice) if (v.x) {
    out[n]=v.state;
    out[n++].at=v.at;
  }
  return n;
}
API int ha_mono_restore(const Mono* data, int count) {
  if (count<0 || count>VOICES || (count && !data)) return 0;
  std::lock_guard<std::mutex> g(A.lock);
  if (!A.open) return 0;
  for (int i=0;i<count;i++) if (!validMono(data[i])) return 0;
  for (int i=0;i<VOICES;i++) A.voice[i]=i<count ? monoVoice(data[i]) : Voice{};
  return 1;
}
API int ha_loop(int id, float gain) {
  std::lock_guard<std::mutex> g(A.lock); if (!ready(id)) return 0;
  auto& p = A.loops[id]; if (!p.x) p.x = &A.pcm[id]; p.want = gain; return 1; }
API int ha_stereo(const float* s, int frames) {
  if (!A.open || !s || frames < 1 || frames > RATE * 180) return 0;
  std::vector<float> x(s, s + 2 * (size_t)frames); std::lock_guard<std::mutex> g(A.lock);
  for (auto& q : A.shot) if (q.x.empty()) { q.x.swap(x); q.at = 0; return 1; }
  return 0; }
API int ha_stream(const float* s, int frames) {      // 固定刻みの音。24個ためたら 0 を返し、呼ぶ側が待つ
  if (!A.open || !s || frames < 1 || frames > 4800) return 0;
  std::lock_guard<std::mutex> g(A.lock); if (A.queued == BLOCKS) return 0;
  A.block[(A.head + A.queued++) % BLOCKS].assign(s, s + 2 * (size_t)frames); return 1; }
API void ha_volume(float v) { std::lock_guard<std::mutex> g(A.lock); A.target = v; if (!A.mixed) A.volume = v; }
API int ha_playing() {
  std::lock_guard<std::mutex> g(A.lock); int n = (int)A.loops.size() + (A.queued > 0);
  for (auto& v : A.voice) n += v.x != nullptr; for (auto& s : A.shot) n += !s.x.empty(); return n; }
// 保存と再開（halo/acoustics/device_state.py）。引数と返す値は halo_sound.cpp と同じ
API int ha_stream_pending(float* o, int room) {
  std::lock_guard<std::mutex> g(A.lock); size_t n = 0; for (int i = 0; i < A.queued; i++) n += A.block[(A.head + i) % BLOCKS].size(); n = n ? n - A.at : 0;
  if (!A.open) return 0; if (!o || room < 0 || n / 2 > (size_t)room) return -1;
  for (int i = 0; i < A.queued; i++) { auto& b = A.block[(A.head + i) % BLOCKS]; o = std::copy(b.begin() + (i ? 0 : A.at), b.end(), o); } return (int)(n / 2); }
API int ha_stream_restore(const float* s, int frames) {
  if (!A.open || frames < 0 || frames > BLOCKS * 4800 || (frames && !s)) return 0;
  std::lock_guard<std::mutex> g(A.lock); A.head = A.queued = 0; A.at = 0;
  for (int i = 0; i < frames; i += 4800) A.block[A.queued++].assign(s + 2 * (size_t)i, s + 2 * (size_t)std::min(i + 4800, frames)); return 1; }
API int ha_shot_pending(int slot, float* o, int room) {
  if (slot < 0 || slot >= SHOTS) return -1; std::lock_guard<std::mutex> g(A.lock); auto& q = A.shot[slot]; if (q.x.empty()) return 0;
  int n = (int)((q.x.size() - q.at) / 2); if (!o) return n; if (n > room) return -1; std::copy(q.x.begin() + q.at, q.x.end(), o); return n; }
API void ha_shots_reset() { std::lock_guard<std::mutex> g(A.lock); for (auto& q : A.shot) q = {}; }
API void ha_loops_reset() { std::lock_guard<std::mutex> g(A.lock); A.loops.clear(); }
API int ha_loop_seek(int id, int at, float gain) {
  std::lock_guard<std::mutex> g(A.lock); if (!ready(id) || A.loops.count(id) || at < 0 || (size_t)at >= A.pcm[id].size() || !std::isfinite(gain) || gain < 0) return 0;
  A.loops[id] = {&A.pcm[id], (size_t)at, gain, gain}; return 1; }
API int ha_loop_position(int id, float* gain) {
  std::lock_guard<std::mutex> g(A.lock); auto q = A.loops.find(id); if (q == A.loops.end() || !gain) return -1; *gain = q->second.want; return (int)q->second.at; }
// 混ぜた数、固定刻みの音が足りなかった数、呼ばれた回数、ためている数
API void ha_stats(uint64_t* o) { std::lock_guard<std::mutex> g(A.lock); o[0] = A.mixed; o[1] = A.starved; o[2] = A.asked; o[3] = A.queued; }
