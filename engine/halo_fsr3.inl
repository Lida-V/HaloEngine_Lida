// Copyright (c) 2026 Lida
// SDK 1.1.4のFidelityFX API。色・深度・移動量をDX12のキューに貸し出す。
#ifdef HALO_FFX
#include <ffx_upscale.h>
#include <ffx_framegeneration.h>
#include <dx12/ffx_api_dx12.h>
#include "halo_dlssg.inl"
struct Fsr3 {
#ifdef HALO_DLSSG
  std::unique_ptr<DlssG> dlssg;
#endif
  ffxContext context=nullptr;
  PfnFfxCreateContext create=nullptr;
  PfnFfxDestroyContext destroy=nullptr;
  PfnFfxDispatch dispatch=nullptr;
  PfnFfxQuery query=nullptr;
  PfnFfxConfigure configure=nullptr;
  ffxContext generator=nullptr;
  ffxCreateContextDescFrameGeneration fgDesc{};
  UINT64 frame=0;
  int lastMethod=0;
  ffxCreateBackendDX12Desc backend{};
  ffxCreateContextDescUpscale settings{};
  std::string version;
  ComPtr<ID3D12Fence> fence;
  struct Slot {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    UINT64 submitted=0;
  } slots[3];
  UINT64 number=0;
  float time=0;
  bool finish(UINT64 value) {
    return !value || fence->GetCompletedValue()>=value ||
      !bad(fence->SetEventOnCompletion(value,nullptr),"FSRの同期");
  }
  void close() {
    finish(number);
#ifdef HALO_DLSSG
    dlssg.reset();
#endif
    if(generator) destroy(&generator,nullptr);
    generator=nullptr;frame=0;lastMethod=0;
    if(context) destroy(&context,nullptr);
    context=nullptr;
  }
  ~Fsr3(){close();}
  bool init(const std::wstring& path) {
    static HMODULE lib=LoadLibraryExW((path+L"\\amd_fidelityfx_dx12.dll").c_str(),nullptr,
                                     LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(lib) {
      create=reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(lib,"ffxCreateContext"));
      destroy=reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(lib,"ffxDestroyContext"));
      dispatch=reinterpret_cast<PfnFfxDispatch>(GetProcAddress(lib,"ffxDispatch"));
      query=reinterpret_cast<PfnFfxQuery>(GetProcAddress(lib,"ffxQuery"));
      configure=reinterpret_cast<PfnFfxConfigure>(GetProcAddress(lib,"ffxConfigure"));
    }
    if(!create || !destroy || !dispatch || !query) {g_err="FidelityFX APIのDLLを読めません";return false;}
    auto d=dx12.device.Get();
    if(bad(d->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"FSRのフェンス")) return false;
    for(auto& s:slots) {
      if(bad(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,IID_PPV_ARGS(&s.allocator)),"FSRの割当") ||
         bad(d->CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_DIRECT,s.allocator.Get(),nullptr,IID_PPV_ARGS(&s.list)),"FSRの命令") ||
         bad(s.list->Close(),"FSRの命令終了")) return false;
    }
    return true;
  }
  bool interpolate(const ffxDispatchDescUpscale& p,ID3D12Resource* target,const float* f) {
    if(!configure) {g_err="FSR補間の初期化関数がありません";return false;}
    if(!generator) {
      fgDesc.header={FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION,&backend.header};
      fgDesc.displaySize=p.upscaleSize;
      fgDesc.maxRenderSize=p.renderSize;
      fgDesc.backBufferFormat=FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
      auto rc=create(&generator,&fgDesc.header,nullptr);
      if(rc) {g_err="FSR補間の作成 "+std::to_string(rc);return false;}
    }
    ffxConfigureDescFrameGeneration cfg{};
    cfg.header.type=FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
    cfg.frameID=++frame;
    cfg.flags=FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY;
    cfg.frameGenerationEnabled=true;
    cfg.generationRect={0,0,int(p.upscaleSize.width),int(p.upscaleSize.height)};
    auto rc=configure(&generator,&cfg.header);
    if(rc) {g_err="FSR補間の設定 "+std::to_string(rc);return false;}
    ffxDispatchDescFrameGenerationPrepareCameraInfo camera{};
    camera.header.type=FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_CAMERAINFO;
    for(int i=0;i<3;i++) {
      camera.cameraPosition[i]=f[64+i];
      camera.cameraForward[i]=f[180+i];
      camera.cameraRight[i]=f[184+i];
      camera.cameraUp[i]=f[188+i];
    }
    for(float* axis:{camera.cameraUp,camera.cameraRight}) {
      float norm=sqrtf(axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2]);
      if(norm>0) for(int i=0;i<3;i++) axis[i]/=norm;
    }
    ffxDispatchDescFrameGenerationPrepare prep{};
    prep.header={FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE,&camera.header};
    prep.frameID=frame;prep.commandList=p.commandList;prep.renderSize=p.renderSize;
    prep.jitterOffset=p.jitterOffset;prep.motionVectorScale=p.motionVectorScale;
    prep.frameTimeDelta=p.frameTimeDelta;prep.depth=p.depth;prep.motionVectors=p.motionVectors;
    prep.cameraNear=p.cameraNear;prep.cameraFar=p.cameraFar;prep.cameraFovAngleVertical=p.cameraFovAngleVertical;
    prep.viewSpaceToMetersFactor=1;
    rc=dispatch(&generator,&prep.header);
    if(rc) {g_err="FSR補間の準備 "+std::to_string(rc);return false;}
    ffxDispatchDescFrameGeneration gen{};
    gen.header.type=FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION;
    gen.frameID=frame;gen.commandList=p.commandList;gen.presentColor=p.output;
    gen.outputs[0]=ffxApiGetResourceDX12(target,FFX_API_RESOURCE_STATE_COMMON);
    gen.reset=p.reset || frame==1 || lastMethod!=1;
    gen.generationRect=cfg.generationRect;gen.numGeneratedFrames=1;
    gen.backbufferTransferFunction=FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
    gen.minMaxLuminance[1]=1;
    rc=dispatch(&generator,&gen.header);
    if(rc) {g_err="FSR補間の実行 "+std::to_string(rc);return false;}
    scaleOutput.ready=!gen.reset && gen.numGeneratedFrames==1;
    return true;
  }
  bool run(History& h,RTSet& rt,RT& out,const float* f) {
    FfxApiDimensions2D input{UINT(rt.w),UINT(rt.h)},output{UINT(out.w),UINT(out.h)};
    auto& a=settings.maxRenderSize;
    auto& b=settings.maxUpscaleSize;
    bool reset=!context || a.width!=input.width || a.height!=input.height || b.width!=output.width || b.height!=output.height;
    if(reset) {
      close();
      backend.header.type=FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
      backend.device=dx12.device.Get();
      settings.header={FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE,&backend.header};
      settings.flags=FFX_UPSCALE_ENABLE_AUTO_EXPOSURE|FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
      a=input;b=output;
      auto rc=create(&context,&settings.header,nullptr);
      if(rc) {g_err="FSR作成 "+std::to_string(rc);return false;}
      ffxQueryGetProviderVersion v{};
      v.header.type=FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
      version=!query(&context,&v.header) && v.versionName?v.versionName:"unknown";
    }
    auto& slot=slots[number%3];
    if(!finish(slot.submitted) || bad(slot.allocator->Reset(),"FSR割当再開") ||
       bad(slot.list->Reset(slot.allocator.Get(),nullptr),"FSR命令再開")) return false;
    auto queue=dx12.queue.Get();
    G.c->Flush();
    auto& mid=scaleOutput.intermediate;
    bool generate=scaleOutput.generate!=0;
    if(generate && (!mid.s || mid.w!=out.w || mid.h!=out.h) &&
       !target(mid,out.w,out.h,DXGI_FORMAT_R8G8B8A8_UNORM,1,true)) return false;
    ID3D11Resource* images[]={rt.out.t.Get(),h.depth.t.Get(),h.xy.t.Get(),out.t.Get(),mid.t.Get()};
    ComPtr<ID3D12Resource> native[5];
    unsigned count=generate?5:4;
    unsigned n=0;
    for(;n<count;n++)
      if(bad(dx12.interop->UnwrapUnderlyingResource(images[n],queue,IID_PPV_ARGS(&native[n])),"DX12への受け渡し")) break;
    bool ok=n==count;
    if(ok) {
      ffxDispatchDescUpscale p{};
      p.header.type=FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
      p.commandList=slot.list.Get();
      p.color=ffxApiGetResourceDX12(native[0].Get(),FFX_API_RESOURCE_STATE_COMMON);
      p.depth=ffxApiGetResourceDX12(native[1].Get(),FFX_API_RESOURCE_STATE_COMMON);
      p.motionVectors=ffxApiGetResourceDX12(native[2].Get(),FFX_API_RESOURCE_STATE_COMMON);
      p.output=ffxApiGetResourceDX12(native[3].Get(),FFX_API_RESOURCE_STATE_COMMON);
      p.jitterOffset={-f[110],-f[111]};
      p.motionVectorScale={1,1};
      p.renderSize=input;p.upscaleSize=output;
      p.enableSharpening=scaleOutput.sharpness>0;
      p.sharpness=scaleOutput.sharpness;
      p.frameTimeDelta=f[91]>time?(f[91]-time)*1000:1000.f/60;
      time=f[91];
      p.preExposure=1;p.reset=reset||h.data.flags[2]>0;
      p.cameraNear=.03f;p.cameraFar=1500.f;p.viewSpaceToMetersFactor=1;
      p.cameraFovAngleVertical=2*atanf(.5f*f[106]*rt.h);
      p.flags=FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB;
      auto rc=dispatch(&context,&p.header);
      if(rc) {ok=false;g_err="FSR実行 "+std::to_string(rc);}
      if(ok && generate) {
        if(scaleOutput.generate==1) ok=interpolate(p,native[4].Get(),f);
        else {
#ifdef HALO_DLSSG
          if(!dlssg) dlssg=std::make_unique<DlssG>();
          ok=dlssg->run(p,native[4].Get(),f,lastMethod!=2);
#else
          g_err="DLSS-G用のSDKがありません";ok=false;
#endif
        }
      }
      lastMethod=scaleOutput.generate;
    }
    if(bad(slot.list->Close(),"FSR命令終了")) ok=false;
    if(ok) {
      ID3D12CommandList* lists[]={slot.list.Get()};
      queue->ExecuteCommandLists(1,lists);
      if(bad(queue->Signal(fence.Get(),number+1),"FSR完了通知")) ok=false;
      else slot.submitted=++number;
    }
    ID3D12Fence* done[]={fence.Get()};
    for(unsigned i=0;i<n;i++)
      if(bad(dx12.interop->ReturnUnderlyingResource(images[i],slot.submitted?1:0,&slot.submitted,done),"DX11への返却")) ok=false;
    return ok;
  }
};
#endif
static bool fsr3Frame(History& h,RTSet& rt,const float* f) {
#ifdef HALO_FFX
  if(!dx12.interop) {g_err="FSR 3.1にはDX12が必要です";return false;}
  if(!h.fsr) {
    auto fsr=std::make_shared<Fsr3>();
    if(!fsr->init(scaleOutput.path)) return false;
    h.fsr=fsr;
  }
  return h.fsr->run(h,rt,scaleOutput.out,f);
#else
  g_err="このビルドにFidelityFX APIはありません";return false;
#endif
}
API const char* hr_fsr_version() {
#ifdef HALO_FFX
  auto s=curScene();
  if(s && s->history && s->history->fsr) return s->history->fsr->version.c_str();
#endif
  return "";
}
