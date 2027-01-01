// Copyright (c) 2026 Lida
// DX11のNGX。SDKを置いた開発機だけでリンクする。
#ifdef HALO_NGX
#include <nvsdk_ngx_helpers_d3d.h>
#pragma comment(lib,"nvsdk_ngx_s.lib")
#pragma comment(lib,"advapi32.lib")
static bool ngxOK(NVSDK_NGX_Result result,const char* name) {
  if(NVSDK_NGX_SUCCEED(result)) return true;
  char msg[128];
  sprintf_s(msg,"NGX %s (0x%08x)",name,unsigned(result));
  g_err=msg;
  return false;
}
struct Ngx {
  NVSDK_NGX_Handle* handle=nullptr;
  NVSDK_NGX_Parameter* params=nullptr;
  unsigned w=0,h=0,x=0,y=0;
  bool started=false,aa=false;
  float time=0;
  static inline int users=0;
  static inline std::wstring folder;
  void release() {
    if(handle) NVSDK_NGX_D3D11_ReleaseFeature(handle);
    handle=nullptr;
  }
  ~Ngx(){
    release();
    if(params) NVSDK_NGX_D3D11_DestroyParameters(params);
    if(started && --users==0) NVSDK_NGX_D3D11_Shutdown1(G.d.Get());
  }
  bool init(const wchar_t* dir) {
    if(!users) {
      folder=dir;
      const wchar_t* path=folder.c_str();
      if(GetFileAttributesW((folder+L"\\nvngx_dlss.dll").c_str())==INVALID_FILE_ATTRIBUTES) {
        g_err="nvngx_dlss.dll がありません";return false;
      }
      NVSDK_NGX_FeatureCommonInfo info{};
      info.PathListInfo={&path,1};
      if(!ngxOK(NVSDK_NGX_D3D11_Init_with_ProjectID("fc7a50a0-88f2-40dd-90fa-2a50a9e942ea",
          NVSDK_NGX_ENGINE_TYPE_CUSTOM,"1.0",path,G.d.Get(),&info),"Init")) return false;
    }
    ++users;started=true;
    if(!ngxOK(NVSDK_NGX_D3D11_GetCapabilityParameters(&params),"Capabilities")) return false;
    int available=0;
    if(NVSDK_NGX_FAILED(params->Get(NVSDK_NGX_Parameter_SuperSampling_Available,&available)) || !available) {
      int code=0;
      params->Get(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult,&code);
      g_err="DLSSを利用できません（GPU・ドライバー・SDKを確認） "+std::to_string(code);
      return false;
    }
    return true;
  }
  bool run(History& history,RTSet& rt,RT& out,const float* f,bool dlaa) {
    auto c=G.c.Get();
    bool changed=!handle || w!=rt.w || h!=rt.h || x!=out.w || y!=out.h || aa!=dlaa;
    if(changed) {
      release();
      w=rt.w;h=rt.h;x=out.w;y=out.h;aa=dlaa;
      auto quality=aa?NVSDK_NGX_PerfQuality_Value_DLAA:
         (w*10<6*x?NVSDK_NGX_PerfQuality_Value_MaxPerf:NVSDK_NGX_PerfQuality_Value_MaxQuality);
      NVSDK_NGX_DLSS_Create_Params p{};
      p.Feature={w,h,x,y,quality};
      p.InFeatureCreateFlags=NVSDK_NGX_DLSS_Feature_Flags_MVLowRes|NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
      if(!ngxOK(NGX_D3D11_CREATE_DLSS_EXT(c,&handle,params,&p),"CreateFeature")) return false;
    }
    NVSDK_NGX_D3D11_DLSS_Eval_Params p{};
    p.Feature.pInColor=rt.out.t.Get();
    p.Feature.pInOutput=out.t.Get();
    p.pInMotionVectors=history.xy.t.Get();
    p.pInDepth=history.depth.t.Get();
    p.InJitterOffsetX=-f[110];p.InJitterOffsetY=-f[111];
    p.InRenderSubrectDimensions={w,h};
    p.InMVScaleX=p.InMVScaleY=p.InPreExposure=p.InExposureScale=1;
    p.InReset=changed || history.data.flags[2]>0;
    p.InFrameTimeDeltaInMsec=f[91]>time?(f[91]-time)*1000:1000.f/60;
    time=f[91];
    return ngxOK(NGX_D3D11_EVALUATE_DLSS_EXT(c,handle,params,&p),"EvaluateFeature");
  }
};
#endif
static bool reconstruct(Scene& s,RTSet& rt,const float* f) {
  if(!s.history) {g_err="動きの履歴がありません";return false;}
  auto& h=*s.history;
  if(!h.xy.s || h.xy.w!=rt.w || h.xy.h!=rt.h || !h.depth.s || h.depth.w!=rt.w || h.depth.h!=rt.h) {
    if(!target(h.xy,rt.w,rt.h,DXGI_FORMAT_R16G16_FLOAT,1) ||
       !target(h.depth,rt.w,rt.h,DXGI_FORMAT_R32_FLOAT,1)) return false;
  }
  quad(motion.copy.Get(),h.xy,{h.velocity.s.Get()});
  quad(G.psIceDepth.Get(),h.depth,{rt.depthV.Get()});
  G.c->ClearState();
  if(scaleOutput.mode==5) return fsr3Frame(h,rt,f);
#ifdef HALO_NGX
  if(!h.ngx) {
    wchar_t name[128]{};
    if(hr_adapter(name)!=0x10de) {g_err="NVIDIA GPU が必要です";return false;}
    auto instance=std::make_shared<Ngx>();
    if(!instance->init(scaleOutput.path.c_str())) return false;
    h.ngx=instance;
  }
  return h.ngx->run(h,rt,scaleOutput.out,f,scaleOutput.mode==4);
#else
  g_err="このビルドにはNGX SDKがありません";
  return false;
#endif
}
