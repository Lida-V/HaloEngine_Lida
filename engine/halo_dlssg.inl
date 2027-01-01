// Copyright (c) 2026 Lida
// GR08 隠し窓での単一中間フレーム試験。Reflexや表示の同期は別途評価する。
#if defined(HALO_NGX) && __has_include(<nvsdk_ngx_helpers_dlssg_d3d.h>)
#define HALO_DLSSG
#include <nvsdk_ngx_helpers_dlssg_d3d.h>
#include <DirectXMath.h>
struct DlssG {
  NVSDK_NGX_Handle* handle=nullptr;
  NVSDK_NGX_Parameter* params=nullptr;
  std::wstring directory;
  bool started=false;
  DirectX::XMFLOAT4X4 previous{};
  ~DlssG() {
    if(handle) NVSDK_NGX_D3D12_ReleaseFeature(handle);
    if(params) NVSDK_NGX_D3D12_DestroyParameters(params);
    if(started) NVSDK_NGX_D3D12_Shutdown1(dx12.device.Get());
  }
  bool check(NVSDK_NGX_Result status,const char* op) {
    if(NVSDK_NGX_SUCCEED(status)) return true;
    char msg[128];
    sprintf_s(msg,"DLSS-G %s (0x%08x)",op,unsigned(status));
    g_err=msg;return false;
  }
  bool init(ID3D12GraphicsCommandList* list,const ffxDispatchDescUpscale& p) {
    directory=scaleOutput.path+L"\\..\\ngx";
    if(GetFileAttributesW((directory+L"\\nvngx_dlssg.dll").c_str())==INVALID_FILE_ATTRIBUTES) {
      g_err="nvngx_dlssg.dll がありません";return false;
    }
    const wchar_t* path=directory.c_str();
    NVSDK_NGX_FeatureCommonInfo info{};
    info.PathListInfo={&path,1};
    if(!check(NVSDK_NGX_D3D12_Init_with_ProjectID("fc7a50a0-88f2-40dd-90fa-2a50a9e942ea",
        NVSDK_NGX_ENGINE_TYPE_CUSTOM,"1.0",path,dx12.device.Get(),&info),"Init")) return false;
    started=true;
    if(!check(NVSDK_NGX_D3D12_GetCapabilityParameters(&params),"Capabilities")) return false;
    int available=0;
    params->Get(NVSDK_NGX_Parameter_FrameGeneration_Available,&available);
    if(!available) {g_err="NGXでフレーム生成を利用できません";return false;}
    NVSDK_NGX_DLSSG_Create_Params create{p.upscaleSize.width,p.upscaleSize.height,DXGI_FORMAT_R8G8B8A8_UNORM,
                                        p.renderSize.width,p.renderSize.height,false};
    return check(NGX_D3D12_CREATE_DLSSG(list,1,1,&handle,params,&create),"CreateFeature");
  }
  bool run(const ffxDispatchDescUpscale& p,ID3D12Resource* target,const float* f,bool cut) {
    using namespace DirectX;
    auto list=static_cast<ID3D12GraphicsCommandList*>(p.commandList);
    bool reset=cut || p.reset || !handle;
    if(!handle && !init(list,p)) return false;
    NVSDK_NGX_D3D12_DLSSG_Eval_Params images{};
    images.pBackbuffer=static_cast<ID3D12Resource*>(p.output.resource);
    images.pDepth=static_cast<ID3D12Resource*>(p.depth.resource);
    images.pMVecs=static_cast<ID3D12Resource*>(p.motionVectors.resource);
    images.pOutputInterpFrame=target;
    NVSDK_NGX_DLSSG_Opt_Eval_Params opts{};
    opts.reset=reset;
    opts.cameraMotionIncluded=true;
    opts.motionVectorsInvalidValue=-65504.f;
    opts.cameraNear=p.cameraNear;opts.cameraFar=p.cameraFar;
    opts.cameraFOV=p.cameraFovAngleVertical;
    opts.cameraAspectRatio=float(p.upscaleSize.width)/p.upscaleSize.height;
    opts.mvecScale[0]=1.f/p.renderSize.width;opts.mvecScale[1]=1.f/p.renderSize.height;
    opts.jitterOffset[0]=p.jitterOffset.x;opts.jitterOffset[1]=p.jitterOffset.y;
    opts.depthSubrectSize=opts.mvecsSubrectSize={p.renderSize.width,p.renderSize.height};
    opts.backbufferSubrectSize=opts.outputInterpSubrectSize={p.upscaleSize.width,p.upscaleSize.height};
    XMFLOAT4X4 raw;
    memcpy(&raw,f,sizeof(raw));
    for(int i=0;i<4;i++) {
      raw.m[0][i]-=2*f[110]*raw.m[3][i]/p.renderSize.width;
      raw.m[1][i]+=2*f[111]*raw.m[3][i]/p.renderSize.height;
    }
    XMMATRIX vp=XMMatrixTranspose(XMLoadFloat4x4(&raw));
    XMMATRIX projection=XMMatrixPerspectiveFovRH(opts.cameraFOV,opts.cameraAspectRatio,opts.cameraNear,opts.cameraFar);
    XMMATRIX inverse=XMMatrixInverse(nullptr,projection);
    XMMATRIX camera=XMMatrixInverse(nullptr,vp*inverse);
    XMMATRIX toOld=reset?XMMatrixIdentity():XMMatrixInverse(nullptr,vp)*XMLoadFloat4x4(&previous);
    XMStoreFloat4x4(&previous,vp);
    auto put=[](float dest[4][4],const XMMATRIX& value) {
      XMFLOAT4X4 data; XMStoreFloat4x4(&data,value); memcpy(dest,&data,sizeof(data));
    };
    put(opts.cameraViewToClip,projection);put(opts.clipToCameraView,inverse);
    put(opts.clipToLensClip,XMMatrixIdentity());put(opts.clipToPrevClip,toOld);
    put(opts.prevClipToClip,XMMatrixInverse(nullptr,toOld));
    XMFLOAT4X4 basis;XMStoreFloat4x4(&basis,camera);
    for(int i=0;i<3;i++) {
      opts.cameraPos[i]=f[64+i];opts.cameraUp[i]=basis.m[1][i];
      opts.cameraRight[i]=basis.m[0][i];opts.cameraFwd[i]=-basis.m[2][i];
    }
    D3D12_RESOURCE_BARRIER bars[4]{};
    ID3D12Resource* resources[]={images.pBackbuffer,images.pDepth,images.pMVecs,target};
    for(int i=0;i<4;i++) {
      auto& b=bars[i].Transition;
      b.pResource=resources[i];b.Subresource=D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
      b.StateBefore=D3D12_RESOURCE_STATE_COMMON;
      b.StateAfter=i==3?D3D12_RESOURCE_STATE_UNORDERED_ACCESS:D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    }
    list->ResourceBarrier(4,bars);
    bool ok=check(NGX_D3D12_EVALUATE_DLSSG(list,handle,params,&images,&opts),"EvaluateFeature");
    for(auto& b:bars) std::swap(b.Transition.StateBefore,b.Transition.StateAfter);
    list->ResourceBarrier(4,bars);
    scaleOutput.ready=ok&&!reset;
    return ok;
  }
};
#endif
