// 音を出す部分。効果音はその場で重ね、輪になった音（風・曲）は大きさだけを変え続ける。
// Copyright (c) 2026 Lida
#define NOMINMAX
#include <windows.h>
#include <xaudio2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>
#pragma comment(lib, "xaudio2.lib")
#pragma comment(lib, "ole32.lib")
#define API extern "C" __declspec(dllexport)

struct Mono { int id; float gain, pan, ratio; double at; };
struct Playing { IXAudio2SourceVoice* voice; Mono state; };
static struct Sound { IXAudio2* x = 0; IXAudio2MasteringVoice* m = 0; UINT32 out = 2, rate = 48000; std::map<int, std::vector<float>> pcm; std::vector<Playing> pool; std::map<int, IXAudio2SourceVoice*> loops; } A;

// 物理音は一回ごとに波形が異なる。バッファの寿命を再生中の声に合わせる。
struct Transient { IXAudio2SourceVoice* v = nullptr; std::vector<float> data; };
static Transient shots[32];
// 位置が変化する音は固定刻みごとに1本へ混ぜ、未再生の領域を保持する。
static IXAudio2SourceVoice* streamVoice = nullptr;
static std::vector<float> audioBlocks[24];
static unsigned nextBlock = 0;
static std::map<int, uint64_t> loopOrigin;
static uint64_t submitted = 0;
API void ha_stream_reset() {
  if (streamVoice) streamVoice->DestroyVoice();
  streamVoice = nullptr;
  nextBlock = 0;
  submitted = 0;
}
static int enqueue(const float* pcm, int frames, bool start) {
  if (!A.x || !pcm || frames < 1 || frames > 4800) return 0;
  if (!streamVoice) {
    WAVEFORMATEX f{WAVE_FORMAT_IEEE_FLOAT, 2, A.rate, A.rate*8, 8, 32, 0};
    if (FAILED(A.x->CreateSourceVoice(&streamVoice,&f))) return 0;
    if (start && FAILED(streamVoice->Start())) { ha_stream_reset(); return 0; }
  }
  XAUDIO2_VOICE_STATE state{};
  streamVoice->GetState(&state,XAUDIO2_VOICE_NOSAMPLESPLAYED);
  if (state.BuffersQueued >= 24) return 0;
  auto& data = audioBlocks[nextBlock];
  data.assign(pcm,pcm+frames*2);
  XAUDIO2_BUFFER buffer{};
  buffer.pAudioData = reinterpret_cast<const BYTE*>(data.data());
  buffer.AudioBytes = frames*8;
  if (FAILED(streamVoice->SubmitSourceBuffer(&buffer))) return 0;
  submitted+=frames;
  nextBlock=(nextBlock+1)%24;
  return 1;
}
API int ha_stream(const float* pcm, int frames) { return enqueue(pcm,frames,true); }

// 送信スレッドを排出した後の一度のGetStateで、再生途中の先頭も含めて切り出す。
API int ha_stream_pending(float* pcm,int capacity) {
  if (!streamVoice) return 0;
  XAUDIO2_VOICE_STATE state{};
  streamVoice->GetState(&state);
  if (!pcm || capacity<0 || state.SamplesPlayed>submitted ||
      submitted-state.SamplesPlayed>uint64_t(capacity)) return -1;
  int left=int(submitted-state.SamplesPlayed), frames=left;
  for (unsigned i=0; left && i<state.BuffersQueued; ++i) {
    auto& block=audioBlocks[(nextBlock+23-i)%24];
    int n=std::min(left,int(block.size()/2));
    left-=n;
    std::copy(block.end()-2*n,block.end(),pcm+2*left);
  }
  return left ? -1 : frames;
}
API int ha_stream_restore(const float* pcm,int frames) {
  if (!A.x || frames<0 || frames>24*4800 || (frames && !pcm)) return 0;
  ha_stream_reset();
  if (!frames) return 1;
  for (int i=0;i<frames;i+=4800) {
    if (!enqueue(pcm+2*i,std::min(4800,frames-i),false)) { ha_stream_reset(); return 0; }
  }
  if (FAILED(streamVoice->Start())) { ha_stream_reset(); return 0; }
  return 1;
}
API int ha_stereo(const float* pcm, int frames) {
  if (!A.x || !pcm || frames <= 0 || frames > 48000*180) return 0;
  for (auto& s : shots) {
    if (s.v) {
      XAUDIO2_VOICE_STATE state{};
      s.v->GetState(&state, XAUDIO2_VOICE_NOSAMPLESPLAYED);
      if (state.BuffersQueued) continue;
    } else {
      WAVEFORMATEX f{WAVE_FORMAT_IEEE_FLOAT, 2, A.rate, A.rate*8, 8, 32, 0};
      if (FAILED(A.x->CreateSourceVoice(&s.v, &f))) return 0;
    }
    s.data.assign(pcm, pcm + frames*2);
    XAUDIO2_BUFFER b{};
    b.AudioBytes = frames*8;
    b.pAudioData = reinterpret_cast<const BYTE*>(s.data.data());
    b.Flags = XAUDIO2_END_OF_STREAM;
    return SUCCEEDED(s.v->SubmitSourceBuffer(&b)) && SUCCEEDED(s.v->Start());
  }
  return 0;
}
// 直接渡した効果音も、再生中の声ごとに未消化の末尾だけを残す。
API int ha_shot_pending(int slot,float* pcm,int capacity) {
  if (slot<0 || slot>=32) return -1;
  auto& shot=shots[slot];
  if (!shot.v) return 0;
  XAUDIO2_VOICE_STATE state{};
  shot.v->GetState(&state);
  if (!state.BuffersQueued) return 0;
  if (state.SamplesPlayed>shot.data.size()/2) return -1;
  int n=int(shot.data.size()/2-state.SamplesPlayed);
  if (!pcm) return n;
  if (n>capacity) return -1;
  std::copy(shot.data.end()-2*n,shot.data.end(),pcm);
  return n;
}
API void ha_shots_reset() {
  for (auto& s : shots) { if (s.v) s.v->DestroyVoice(); s = {}; }
}
API void ha_loops_reset() {
  for (auto& l : A.loops) l.second->DestroyVoice();
  A.loops.clear();
  loopOrigin.clear();
}
API void ha_close() {
  ha_loops_reset();
  ha_stream_reset();
  ha_shots_reset();
  for (auto& v : A.pool) v.voice->DestroyVoice(); if (A.m) A.m->DestroyVoice(); if (A.x) A.x->Release(); A.pool.clear(); A.pcm.clear(); A.m = 0; A.x = 0; }
API int ha_open() {   // 音の出る先が無ければ 0（音なしで続ける）
  ha_close(); CoInitializeEx(0, COINIT_MULTITHREADED); if (FAILED(XAudio2Create(&A.x))) { A.x = 0; return 0; }
  if (FAILED(A.x->CreateMasteringVoice(&A.m))) { A.m = 0; ha_close(); return 0; }
  XAUDIO2_VOICE_DETAILS d; A.m->GetVoiceDetails(&d); A.out = std::max(1u, d.InputChannels); return 1; }
static IXAudio2SourceVoice* voice() { WAVEFORMATEX f{WAVE_FORMAT_IEEE_FLOAT, 1, A.rate, A.rate * 4, 4, 32, 0}; IXAudio2SourceVoice* v = 0; return SUCCEEDED(A.x->CreateSourceVoice(&v, &f, 0, 2.f)) ? v : 0; }
static void pan(IXAudio2SourceVoice* v, float p) { std::vector<float> m(A.out, 0.f); if (A.out == 1) m[0] = 1; else { m[0] = std::sqrt((1 - p) * .5f); m[1] = std::sqrt((1 + p) * .5f); } v->SetOutputMatrix(A.m, 1, A.out, m.data()); }
API int ha_load(int id, const float* s, int n) {   // 48000Hz・1チャンネル。鳴っている物は差し替えない
  if (!A.x || n < 1 || A.pcm.count(id)) return 0; A.pcm[id].assign(s, s + n); return 1; }
static bool feed(IXAudio2SourceVoice* v, int id, bool loop) { auto& p = A.pcm[id]; XAUDIO2_BUFFER b{}; b.AudioBytes = (UINT32)(p.size() * 4); b.pAudioData = (const BYTE*)p.data(); b.Flags = XAUDIO2_END_OF_STREAM; if (loop) b.LoopCount = XAUDIO2_LOOP_INFINITE; return SUCCEEDED(v->SubmitSourceBuffer(&b)); }
static bool validMono(const Mono& m) {
  return A.pcm.count(m.id) && m.at>=0 && m.at<double(A.pcm.at(m.id).size())
      && m.gain>=0 && m.gain<=16777216 && m.pan>=-1 && m.pan<=1 && m.ratio>=.5 && m.ratio<=2;
}
static bool startMono(Playing& p, Mono m) {
  auto v=p.voice;
  auto& data=A.pcm.at(m.id);
  XAUDIO2_BUFFER b{};
  b.Flags=XAUDIO2_END_OF_STREAM;
  // 別のミキサーで保存した端数は XAudio2 の標本境界へ戻す。
  b.PlayBegin=UINT32(m.at);
  m.at=b.PlayBegin;
  b.AudioBytes=UINT32(data.size()*sizeof(float));
  b.pAudioData=reinterpret_cast<const BYTE*>(data.data());
  v->Stop();
  pan(v,m.pan);
  p.state=m;
  return SUCCEEDED(v->SetVolume(m.gain)) && SUCCEEDED(v->SetFrequencyRatio(m.ratio))
      && SUCCEEDED(v->SubmitSourceBuffer(&b)) && SUCCEEDED(v->Start());
}
API int ha_play(int id, float gain, float p, float ratio) {
  Mono m{id,gain,std::clamp(p,-1.f,1.f),std::clamp(ratio,.5f,2.f),0};
  if (!A.x || !validMono(m)) return 0;
  for (auto& q : A.pool) {
    XAUDIO2_VOICE_STATE s{};
    q.voice->GetState(&s, XAUDIO2_VOICE_NOSAMPLESPLAYED);
    if (!s.BuffersQueued) return startMono(q,m);
  }
  if (A.pool.size()>=24) return 0;
  auto v=voice();
  if (!v) return 0;
  A.pool.push_back({v,m});
  return startMono(A.pool.back(),m);
}
API int ha_mono_pending(Mono* out, int capacity) {
  if (!out || capacity<24) return -1;
  int n=0;
  for (const auto& p : A.pool) {
    XAUDIO2_VOICE_STATE state{};
    p.voice->GetState(&state);
    if (!state.BuffersQueued) continue;
    Mono m=p.state;
    m.at+=double(state.SamplesPlayed);
    if (validMono(m)) out[n++]=m;
  }
  return n;
}
API int ha_mono_restore(const Mono* data, int count) {
  if (!A.x || count<0 || count>24 || (count && !data)) return 0;
  for (int i=0;i<count;i++) if (!validMono(data[i])) return 0;
  std::vector<Playing> next;
  for (int i=0;i<count;i++) {
    auto v=voice();
    if (v) next.push_back({v,data[i]});
    if (!v || !startMono(next.back(),data[i])) {
      for (auto& p : next) p.voice->DestroyVoice();
      return 0;
    }
  }
  A.pool.swap(next);
  for (auto& p : next) p.voice->DestroyVoice();
  return 1;
}
API int ha_loop(int id, float gain) {
  if (!A.x || !A.pcm.count(id)) return 0; auto i = A.loops.find(id);
  if (i == A.loops.end()) { auto* v = voice(); if (!v) return 0; v->SetVolume(0); pan(v, 0); if (!feed(v, id, true) || FAILED(v->Start())) { v->DestroyVoice(); return 0; } i = A.loops.emplace(id, v).first; }
  return SUCCEEDED(i->second->SetVolume(gain)); }
// 保存位置から末尾までの短い区間の後、全長のループを連続して再生する。
API int ha_loop_seek(int id,int offset,float gain) {
  auto sample=A.pcm.find(id);
  if (!A.x || sample==A.pcm.end() || A.loops.count(id) || offset<0 ||
      size_t(offset)>=sample->second.size() || !std::isfinite(gain) || gain<0) return 0;
  auto v=voice();
  if (!v) return 0;
  pan(v,0);
  XAUDIO2_BUFFER tail{};
  tail.AudioBytes=UINT32(sample->second.size()*sizeof(float));
  tail.pAudioData=reinterpret_cast<const BYTE*>(sample->second.data());
  tail.PlayBegin=offset;
  if (FAILED(v->SetVolume(gain)) || (offset && FAILED(v->SubmitSourceBuffer(&tail))) ||
      !feed(v,id,true) || FAILED(v->Start())) {
    v->DestroyVoice(); return 0;
  }
  A.loops[id]=v;
  loopOrigin[id]=offset;
  return 1;
}
API int ha_loop_position(int id,float* gain) {
  auto it=A.loops.find(id);
  if (it==A.loops.end() || !gain) return -1;
  XAUDIO2_VOICE_STATE state{};
  it->second->GetState(&state);
  it->second->GetVolume(gain);
  return int((loopOrigin[id]+state.SamplesPlayed)%A.pcm.at(id).size());
}
API void ha_volume(float v) { if (A.m) A.m->SetVolume(v); }
API int ha_playing() {
  int n = (int)A.loops.size();
  auto count = [&](IXAudio2SourceVoice* v) {
    XAUDIO2_VOICE_STATE s{};
    v->GetState(&s, XAUDIO2_VOICE_NOSAMPLESPLAYED);
    n += s.BuffersQueued > 0;
  };
  for (auto& p : A.pool) count(p.voice);
  for (auto& s : shots) if (s.v) count(s.v);
  if (streamVoice) count(streamVoice);
  return n;
}
