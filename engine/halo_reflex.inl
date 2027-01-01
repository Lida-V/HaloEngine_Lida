// GR08. NVAPI は開発用 DLL のみ。呼び出しは描画スレッド、設定は現在のデバイスだけ。
#ifdef HALO_NVAPI
#include <nvapi.h>
#pragma comment(lib, "nvapi64.lib")
IUnknown* hc_latency_device();
static struct {
  IUnknown* device = nullptr;
  NvU64 frame = 0;  // 同じプロセスの窓を作り直しても番号を戻さない
  bool markers = false, submitting = false;
  int error = 0;
} reflex;

static int reflexStop() {
  if (!reflex.device) return 0;
  NV_SET_SLEEP_MODE_PARAMS p{};
  p.version=NV_SET_SLEEP_MODE_PARAMS_VER;
  int result=NvAPI_D3D_SetSleepMode(reflex.device,&p);
  reflex.device=nullptr;
  reflex.submitting=false;
  NvAPI_Unload();
  return result;
}
static void mark(NV_LATENCY_MARKER_TYPE type) {
  if (!reflex.device || !reflex.markers || reflex.error) return;
  NV_LATENCY_MARKER_PARAMS p{};
  p.version=NV_LATENCY_MARKER_PARAMS_VER;
  p.frameID=reflex.frame;
  p.markerType=type;
  reflex.error=NvAPI_D3D_SetLatencyMarker(reflex.device,&p);
}
// 1: 実コマを1回表示。2: 補間試験用。2回の Present に同じマーカーを付けない。
API int hw_reflex_mode(int mode) {
  int rc=reflexStop();
  if (!mode || rc) return rc;
  if (!W.s || (mode!=1 && mode!=2)) return -10002;
  rc=NvAPI_Initialize();
  if (rc) return rc;
  NV_SET_SLEEP_MODE_PARAMS p{};
  p.version=NV_SET_SLEEP_MODE_PARAMS_VER;
  p.bLowLatencyMode=1;
  IUnknown* device=hc_latency_device();
  rc=NvAPI_D3D_SetSleepMode(device,&p);
  if (rc) { NvAPI_Unload(); return rc; }
  reflex.device=device;
  reflex.error=0;
  reflex.markers=mode==1;
  return 0;
}
API int hw_reflex_begin() {
  if (!reflex.device) return -10002;
  if (reflex.error) return reflex.error;
  int rc=NvAPI_D3D_Sleep(reflex.device);
  if (rc) return rc;
  ++reflex.frame;
  mark(SIMULATION_START);
  return reflex.error;
}
static void reflexInput() { mark(INPUT_SAMPLE); }
API int hw_reflex_render() {
  mark(SIMULATION_END);
  mark(RENDERSUBMIT_START);
  reflex.submitting=reflex.device && reflex.markers;
  return reflex.error;
}
static HRESULT present(UINT interval) {
  if (!reflex.submitting) return W.s->Present(interval,0);
  mark(RENDERSUBMIT_END);
  mark(PRESENT_START);
  HRESULT hr=W.s->Present(interval,0);
  mark(PRESENT_END);
  reflex.submitting=false;
  return hr;
}
// 低遅延設定の読み戻しと、ドライバーが返した直近64コマ。DXGIの表示時刻と区別する。
API int hw_reflex_status(int64_t* status,int64_t* frames) {
  if (!reflex.device || !status || !frames) return -10002;
  if (reflex.error) return reflex.error;
  NV_GET_SLEEP_STATUS_PARAMS s{};
  s.version=NV_GET_SLEEP_STATUS_PARAMS_VER;
  int rc=NvAPI_D3D_GetSleepStatus(reflex.device,&s);
  if (rc) return rc;
  status[0]=s.bLowLatencyMode;
  status[1]=s.bUseGameSleep;
  status[2]=s.sleepIntervalUs;
  status[3]=reflex.frame;
  if (!reflex.markers) return 0;
  NV_LATENCY_RESULT_PARAMS r{};
  r.version=NV_LATENCY_RESULT_PARAMS_VER;
  status[4]=NvAPI_D3D_GetLatency(reflex.device,&r);
  if (!status[4]) for (const auto& f:r.frameReport) {
    *frames++=f.frameID;
    *frames++=f.simStartTime;
    *frames++=f.inputSampleTime;
    *frames++=f.simEndTime;
    *frames++=f.renderSubmitStartTime;
    *frames++=f.renderSubmitEndTime;
    *frames++=f.presentStartTime;
    *frames++=f.presentEndTime;
    *frames++=f.gpuRenderEndTime;
  }
  return 0;
}
#else
API int hw_reflex_mode(int mode) { return mode ? -10001 : 0; }
static void reflexInput() {}
static HRESULT present(UINT interval) { return W.s->Present(interval,0); }
#endif
