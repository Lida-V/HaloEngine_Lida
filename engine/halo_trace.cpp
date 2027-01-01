// 制作用の独立したDXR 1.1照会器。通常版のD3D11デバイスは変更しない。
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <stdexcept>
#include <cstring>
#include <vector>
#include <memory>
#include <algorithm>
using Microsoft::WRL::ComPtr;
using Buf=ComPtr<ID3D12Resource>;
#define API extern "C" __declspec(dllexport)
static thread_local char why[256];
static void check(HRESULT h,const char* stage){
  if(FAILED(h)){char s[200];sprintf_s(s,"%s: 0x%08X",stage,unsigned(h));throw std::runtime_error(s);}
}
struct Tracer {
  ComPtr<ID3D12Device5> dev;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> alloc;
  ComPtr<ID3D12GraphicsCommandList4> cmd;
  ComPtr<ID3D12Fence> fence;
  ComPtr<ID3D12RootSignature> root;
  ComPtr<ID3D12PipelineState> pso;
  Buf blas,tlas,in,out,download;
#ifdef HALO_STUDIO_PATH
  Buf materials,average;
#endif
  UINT capacity=0;
  UINT64 ticket=0;
  HANDLE event=nullptr;
  ~Tracer(){if(event)CloseHandle(event);}
  void init(const void* shader,size_t bytes){
    ComPtr<IDXGIFactory6> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"factory");
    for(UINT i=0;;i++){
      ComPtr<IDXGIAdapter1> gpu;
      HRESULT h=factory->EnumAdapterByGpuPreference(i,DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,IID_PPV_ARGS(&gpu));
      if(h==DXGI_ERROR_NOT_FOUND) break;
      check(h,"adapter");
      ComPtr<ID3D12Device5> device;
      if(FAILED(D3D12CreateDevice(gpu.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&device))))continue;
      D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts{};
      if(SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5,&opts,sizeof(opts))) &&
         opts.RaytracingTier>=D3D12_RAYTRACING_TIER_1_1){dev=device;break;}
    }
    if(!dev)throw std::runtime_error("DXR 1.1 unavailable");
    D3D12_COMMAND_QUEUE_DESC q{};
    check(dev->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)),"queue");
    check(dev->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&alloc)),"allocator");
    check(dev->CreateCommandList(0,q.Type,alloc.Get(),nullptr,IID_PPV_ARGS(&cmd)),"list");
    check(cmd->Close(),"close");
    check(dev->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"fence");
    event=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    if(!event)throw std::runtime_error("event");
    D3D12_ROOT_PARAMETER slots[7]{};
    for(UINT k=0;k<3;k++){
      slots[k].ParameterType=k==2?D3D12_ROOT_PARAMETER_TYPE_UAV:D3D12_ROOT_PARAMETER_TYPE_SRV;
      slots[k].Descriptor.ShaderRegister=k==1?1:0;
    }
    slots[3].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    slots[3].Constants.Num32BitValues=1;
    D3D12_ROOT_SIGNATURE_DESC layout{4,slots};
#ifdef HALO_STUDIO_PATH
    slots[3].Constants.Num32BitValues=32;
    slots[4].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
    slots[4].Descriptor.ShaderRegister=1;
    for(UINT k=5;k<=6;++k){
      slots[k].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
      slots[k].Descriptor.ShaderRegister=k-3;
    }
    layout.NumParameters=7;
#endif
    ComPtr<ID3DBlob> blob,err;
    check(D3D12SerializeRootSignature(&layout,D3D_ROOT_SIGNATURE_VERSION_1,&blob,&err),"serialize");
    check(dev->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)),"root");
    D3D12_COMPUTE_PIPELINE_STATE_DESC state{};state.pRootSignature=root.Get();state.CS={shader,bytes};
    check(dev->CreateComputePipelineState(&state,IID_PPV_ARGS(&pso)),"inline shader");
  }
  Buf buffer(UINT64 size,D3D12_HEAP_TYPE heap,D3D12_RESOURCE_STATES state,const void* data=nullptr){
    D3D12_HEAP_PROPERTIES props{};props.Type=heap;props.CreationNodeMask=props.VisibleNodeMask=1;
    D3D12_RESOURCE_DESC d{}; d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width=size;d.Height=d.DepthOrArraySize=d.MipLevels=d.SampleDesc.Count=1;
    d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if(heap==D3D12_HEAP_TYPE_DEFAULT)d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    Buf b;
    check(dev->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,IID_PPV_ARGS(&b)),"buffer");
    if(data)write(b,size,data);
    return b;
  }
  void write(Buf& b,size_t size,const void* p){
    void* dst;D3D12_RANGE read{0,0}; check(b->Map(0,&read,&dst),"upload");
    memcpy(dst,p,size);b->Unmap(0,nullptr);
  }
  void begin(){check(alloc->Reset(),"reset");check(cmd->Reset(alloc.Get(),nullptr),"commands");}
  void submit(){
    check(cmd->Close(),"record");
    ID3D12CommandList* lists[]={cmd.Get()};
    queue->ExecuteCommandLists(1,lists);
    check(queue->Signal(fence.Get(),++ticket),"signal");
    check(fence->SetEventOnCompletion(ticket,event),"completion");
    if(WaitForSingleObject(event,60000)!=WAIT_OBJECT_0)throw std::runtime_error("GPU timeout");
    check(dev->GetDeviceRemovedReason(),"device");
  }
  Buf build(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& input){
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
    dev->GetRaytracingAccelerationStructurePrebuildInfo(&input,&info);
    auto scratch=buffer(info.ScratchDataSizeInBytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto result=buffer(info.ResultDataMaxSizeInBytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};build.Inputs=input;
    build.DestAccelerationStructureData=result->GetGPUVirtualAddress();
    build.ScratchAccelerationStructureData=scratch->GetGPUVirtualAddress();
    begin();cmd->BuildRaytracingAccelerationStructure(&build,0,nullptr);
    D3D12_RESOURCE_BARRIER barrier{};barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource=result.Get();cmd->ResourceBarrier(1,&barrier);
    submit();return result;
  }
  void scene(UINT nv,const float* v,UINT nt,const UINT* t){
    auto vb=buffer(12ull*nv,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,v);
    auto ib=buffer(12ull*nt,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,t);
    D3D12_RAYTRACING_GEOMETRY_DESC geo{};geo.Flags=D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    geo.Triangles.VertexBuffer={vb->GetGPUVirtualAddress(),12};
    geo.Triangles.VertexCount=nv;geo.Triangles.VertexFormat=DXGI_FORMAT_R32G32B32_FLOAT;
    geo.Triangles.IndexBuffer=ib->GetGPUVirtualAddress();geo.Triangles.IndexCount=3*nt;
    geo.Triangles.IndexFormat=DXGI_FORMAT_R32_UINT;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS input{};
    input.Type=D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    input.NumDescs=1;input.pGeometryDescs=&geo;
    auto leaf=build(input);
    D3D12_RAYTRACING_INSTANCE_DESC item{};item.InstanceMask=255;
    for(int i=0;i<3;i++)item.Transform[i][i]=1;
    item.AccelerationStructure=leaf->GetGPUVirtualAddress();
    auto instances=buffer(sizeof(item),D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,&item);
    input.Type=D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    input.InstanceDescs=instances->GetGPUVirtualAddress();
    tlas=build(input);blas=leaf;
  }
#ifdef HALO_STUDIO_PATH
  // 背景のBLASは固定。動く人物と2個のインスタンスだけを同じコマンドリストで更新する。
  Buf actorV,actorT,actorAS,instances,scratch;
  D3D12_RAYTRACING_GEOMETRY_DESC actorGeo{};
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bottom{},top{};
  bool dirty=false;
  void actor(UINT nv, UINT nt, const UINT* tri, UINT offset){
    if(!blas || !nv || !nt || !offset || offset>0xffffff || !tri)throw std::runtime_error("actor geometry");
    auto upload=D3D12_HEAP_TYPE_UPLOAD;
    auto read=D3D12_RESOURCE_STATE_GENERIC_READ;
    actorV=buffer(12ull*nv,upload,read);
    actorT=buffer(12ull*nt,upload,read,tri);
    actorGeo.Flags=D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    auto& g=actorGeo.Triangles;
    g.VertexBuffer={actorV->GetGPUVirtualAddress(),12};
    g.VertexCount=nv;g.VertexFormat=DXGI_FORMAT_R32G32B32_FLOAT;
    g.IndexBuffer=actorT->GetGPUVirtualAddress();g.IndexCount=3*nt;g.IndexFormat=DXGI_FORMAT_R32_UINT;
    auto& b=bottom.Inputs;
    b.Type=D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    b.Flags=D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    b.NumDescs=1;b.pGeometryDescs=&actorGeo;
    auto& t=top.Inputs;t.Type=D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;t.NumDescs=2;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO i{},j{};
    dev->GetRaytracingAccelerationStructurePrebuildInfo(&b,&i);
    dev->GetRaytracingAccelerationStructurePrebuildInfo(&t,&j);
    auto heap=D3D12_HEAP_TYPE_DEFAULT;
    auto state=D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    actorAS=buffer(i.ResultDataMaxSizeInBytes,heap,state);
    tlas=buffer(j.ResultDataMaxSizeInBytes,heap,state);
    scratch=buffer((std::max)(i.ScratchDataSizeInBytes,j.ScratchDataSizeInBytes),heap,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    D3D12_RAYTRACING_INSTANCE_DESC items[2]{};
    for(auto& item:items){
      item.InstanceMask=255;
      for(int k=0;k<3;k++)item.Transform[k][k]=1;
    }
    items[0].AccelerationStructure=blas->GetGPUVirtualAddress();
    items[1].AccelerationStructure=actorAS->GetGPUVirtualAddress();
    items[1].InstanceID=offset;
    instances=buffer(sizeof(items),upload,read,items);
    t.InstanceDescs=instances->GetGPUVirtualAddress();
    bottom.DestAccelerationStructureData=actorAS->GetGPUVirtualAddress();
    top.DestAccelerationStructureData=tlas->GetGPUVirtualAddress();
    top.ScratchAccelerationStructureData=bottom.ScratchAccelerationStructureData=scratch->GetGPUVirtualAddress();
  }
  void animate(){
    if(!dirty)return;
    D3D12_RESOURCE_BARRIER bar{};bar.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
    cmd->BuildRaytracingAccelerationStructure(&bottom,0,nullptr);
    cmd->ResourceBarrier(1,&bar);
    cmd->BuildRaytracingAccelerationStructure(&top,0,nullptr);
    cmd->ResourceBarrier(1,&bar);
    dirty=false;
  }
  void upload(UINT n,const void* triangles){
    if(!n || !triangles)throw std::runtime_error("materials");
    size_t bytes=size_t(n)*48;
    auto src=buffer(bytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,triangles);
    materials=buffer(bytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST);
    begin();cmd->CopyBufferRegion(materials.Get(),0,src.Get(),0,bytes);
    D3D12_RESOURCE_BARRIER b{};b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition={materials.Get(),0,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    cmd->ResourceBarrier(1,&b);submit();
  }
  void preview(const UINT* params,void* results){
    UINT w=params[0],h=params[1];
    if(!tlas || !materials || !w || !h || w>4096 || h>4096 || params[3]>8)
      throw std::runtime_error("preview dimensions or depth");
    UINT n=w*h;
    if(n>capacity){
      average=buffer(n*16,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      out=buffer(n*4,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      download=buffer(n*4,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
      capacity=n;
    }
    begin();
    cmd->SetComputeRootSignature(root.Get());cmd->SetPipelineState(pso.Get());
    cmd->SetComputeRootShaderResourceView(0,tlas->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(1,materials->GetGPUVirtualAddress());
    cmd->SetComputeRootUnorderedAccessView(2,out->GetGPUVirtualAddress());
    cmd->SetComputeRoot32BitConstants(3,32,params,0);
    animate();
    cmd->SetComputeRootUnorderedAccessView(4,average->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(5,(actorV?actorV:materials)->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(6,(actorT?actorT:materials)->GetGPUVirtualAddress());
    cmd->Dispatch((w+7)/8,(h+7)/8,1);
    D3D12_RESOURCE_BARRIER sync{};sync.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
    sync.UAV.pResource=average.Get();cmd->ResourceBarrier(1,&sync);
    D3D12_RESOURCE_BARRIER b{};b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition={out.Get(),0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
    cmd->ResourceBarrier(1,&b);cmd->CopyBufferRegion(download.Get(),0,out.Get(),0,n*4);
    std::swap(b.Transition.StateBefore,b.Transition.StateAfter);cmd->ResourceBarrier(1,&b);submit();
    void* src;D3D12_RANGE read{0,n*4};check(download->Map(0,&read,&src),"preview read");
    memcpy(results,src,n*4);D3D12_RANGE none{};download->Unmap(0,&none);
  }
#else
  void rays(UINT n,const float* rays,void* results){
    if(!tlas || !n || n>4194240)throw std::runtime_error("invalid batch");
    if(capacity<n){
      in=buffer(n*32,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
      out=buffer(n*8,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      download=buffer(n*8,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
      capacity=n;
    }
    write(in,n*32,rays);begin();
    cmd->SetComputeRootSignature(root.Get());cmd->SetPipelineState(pso.Get());
    cmd->SetComputeRootShaderResourceView(0,tlas->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(1,in->GetGPUVirtualAddress());
    cmd->SetComputeRootUnorderedAccessView(2,out->GetGPUVirtualAddress());
    cmd->SetComputeRoot32BitConstant(3,n,0);cmd->Dispatch((n+63)/64,1,1);
    D3D12_RESOURCE_BARRIER b{};b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition={out.Get(),0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
    cmd->ResourceBarrier(1,&b);cmd->CopyBufferRegion(download.Get(),0,out.Get(),0,n*8);
    std::swap(b.Transition.StateBefore,b.Transition.StateAfter);cmd->ResourceBarrier(1,&b);submit();
    void* src;D3D12_RANGE read{0,n*8};check(download->Map(0,&read,&src),"read");
    memcpy(results,src,n*8);D3D12_RANGE none{};download->Unmap(0,&none);
  }
#endif
};
#define HT_CATCH catch(const std::exception& x){strncpy_s(why,x.what(),_TRUNCATE);return 0;}
API const char* dx_error(){return why;}
API Tracer* dx_open(const void* data,int bytes){
  try{auto t=std::make_unique<Tracer>();t->init(data,bytes);return t.release();}HT_CATCH
}
API void dx_close(Tracer* t){delete t;}
API int dx_scene(Tracer* t,UINT nv,const float* v,UINT nt,const UINT* triangles){
  try{t->scene(nv,v,nt,triangles);return 1;}HT_CATCH
}
#ifdef HALO_STUDIO_PATH
API int dx_actor(Tracer* t,UINT nv,UINT nt,const UINT* tri,UINT offset){
  try{t->actor(nv,nt,tri,offset);return 1;}HT_CATCH
}
API int dx_skin(Tracer* t,UINT n,const float* rest,const UINT* ids,const float* weights,UINT nb,const float* pose,float* out){
  try{
    if(!t->actorV || n!=t->actorGeo.Triangles.VertexCount || !nb)throw std::runtime_error("actor size");
    for(UINT i=0;i<n;i++){
      const float *p=rest+i*3;
      float x=0,y=0,z=0,total=0;
      for(int j=0;j<4;j++){
        float w=weights[i*4+j];
        if(w<=0)continue;
        UINT index=ids[i*4+j];
        if(index>=nb)throw std::runtime_error("bone index");
        auto m=pose+12*index;
        x+=w*(p[0]*m[0]+p[1]*m[1]+p[2]*m[2]+m[3]);
        y+=w*(p[0]*m[4]+p[1]*m[5]+p[2]*m[6]+m[7]);
        z+=w*(p[0]*m[8]+p[1]*m[9]+p[2]*m[10]+m[11]);
        total+=w;
      }
      if(total<.001f)memcpy(out+3*i,p,12);
      else{out[i*3]=x/total;out[i*3+1]=y/total;out[i*3+2]=z/total;}
    }
    t->write(t->actorV,12ull*n,out);t->dirty=true;return 1;
  }HT_CATCH
}
API int dx_materials(Tracer* t,UINT n,const void* data){
  try{t->upload(n,data);return 1;}HT_CATCH
}
API int dx_preview(Tracer* t,const UINT* params,void* result){
  try{t->preview(params,result);return 1;}HT_CATCH
}
#else
API int dx_rays(Tracer* t,UINT n,const float* r,void* result){
  try{t->rays(n,r,result);return 1;}HT_CATCH
}
#endif
