// Copyright (c) 2026 Lida
// 既存の描画命令をD3D11On12で同じDirectキューに送り、時間方向の復元はDX12で行う。
#include <d3d12.h>
#include <d3d11on12.h>
struct Bridge {
  bool request=false;
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D11On12Device2> interop;
  bool open(IDXGIAdapter* gpu,D3D_FEATURE_LEVEL level) {
    static HMODULE lib=LoadLibraryExW(L"d3d12.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    auto create=lib?reinterpret_cast<decltype(&D3D12CreateDevice)>(GetProcAddress(lib,"D3D12CreateDevice")):nullptr;
    auto wrap=reinterpret_cast<decltype(&D3D11On12CreateDevice)>(GetProcAddress(GetModuleHandleW(L"d3d11.dll"),"D3D11On12CreateDevice"));
    if(!create || !wrap || FAILED(create(gpu,level,IID_PPV_ARGS(&device)))) return false;
    D3D12_COMMAND_QUEUE_DESC desc{};
    if(FAILED(device->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue)))) return false;
    IUnknown* queues[]={queue.Get()};
    ComPtr<ID3D11Device> d;
    ComPtr<ID3D11DeviceContext> c;
    if(FAILED(wrap(device.Get(),0,&level,1,queues,1,0,&d,&c,nullptr)) || FAILED(d.As(&interop))) return false;
    G.d=d;G.c=c;
    return true;
  }
} dx12;
// デバイスはプロセスで共通。初回のhr_open前にだけ指定できる。
API int hr_backend(int request) {
  if(request>=0 && !G.d) dx12.request=request!=0;
  return dx12.interop?12:11;
}
// NVAPIの対象はデバイス。11On12の表示用キューとは別。
IUnknown* hc_latency_device() {
  if(dx12.interop) return dx12.device.Get();
  return G.d.Get();
}
IUnknown* hc_swap_device() {
  if(dx12.interop) return dx12.queue.Get();
  return G.d.Get();
}
bool hc_present12(IDXGISwapChain3* swap,ID3D11Texture2D* image) {
  ComPtr<ID3D12Resource> back;
  ComPtr<ID3D11Resource> wrapped;
  D3D11_RESOURCE_FLAGS flags{};
  flags.BindFlags=D3D11_BIND_RENDER_TARGET;
  if(FAILED(swap->GetBuffer(swap->GetCurrentBackBufferIndex(),IID_PPV_ARGS(&back))) ||
    FAILED(dx12.interop->CreateWrappedResource(back.Get(),&flags,D3D12_RESOURCE_STATE_COPY_DEST,
           D3D12_RESOURCE_STATE_PRESENT,IID_PPV_ARGS(&wrapped)))) return false;
  ID3D11Resource* resources[]={wrapped.Get()};
  dx12.interop->AcquireWrappedResources(resources,1);
  G.c->CopyResource(wrapped.Get(),image);
  dx12.interop->ReleaseWrappedResources(resources,1);
  wrapped.Reset();
  G.c->Flush();
  return true;
}
