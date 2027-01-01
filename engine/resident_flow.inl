// Copyright (c) 2026 Lida
// 固定床の浅水は場面ごとに水深・面流量を保持し、描画用の格子を直接VSFlowへ渡す。
namespace flow_display {
static const char source[]=R"CURRENT(
cbuffer Drive : register(b1) {
    uint n, driven;
    double dx, phaseX, phaseY, swell;
    uint page,reserved;
}
RWStructuredBuffer<double> state : register(u0);
RWStructuredBuffer<float4> surface : register(u2);
RWStructuredBuffer<float> foam : register(u3);
StructuredBuffer<double> field : register(t0);
[numthreads(8,8,1)]
void Boundary(uint3 id:SV_DispatchThreadID) {
    if(id.x>=n || id.y>=n)return;
    uint i=id.y*n+id.x, k=i*5;
    double r=field[k];
    if(r==0.0L)return;
    precise double target=field[k+1]+field[k+2]*phaseX+field[k+3]*phaseY+field[k+4]*swell;
    state[i]+=r*(max(0.0L,target)-state[i]);
}
double height(uint i){return state[i]+state[3*n*n+2*n+i];}
// 1刻み前の泡を流速で逆追跡。流れの集中や浅い急流で生成する。
[numthreads(8,8,1)]
void Aerate(uint3 id:SV_DispatchThreadID) {
    if(id.x>=n || id.y>=n)return;
    uint i=id.y*n+id.x, x=n*n+i+id.y,y=2*n*n+n+i;
    float a=(float)state[x],b=(float)state[x+1],c=(float)state[y],e=(float)state[y+n];
    float depth=(float)state[i], h=max(.022,depth);
    float2 v=float2(a+b,c+e)*(.5/h);
    float froude2=dot(v,v)/(9.80665*h);
    float squeeze=max(0.,a-b+c-e)/((float)dx*h);
    float source=clamp(.36*froude2+.21*squeeze-.023,0.,.94);
    float2 uv=clamp(float2(id.xy)-v/(60.*(float)dx),0.,float(n-1));
    uint2 p=(uint2)uv,q=min(p+1,n-1);
    uint base=(1-page)*n*n;
    float2 f=frac(uv);
    float l=lerp(foam[base+n*p.y+p.x],foam[base+n*p.y+q.x],f.x);
    float r=lerp(foam[base+n*q.y+p.x],foam[base+n*q.y+q.x],f.x);
    foam[page*n*n+i]=smoothstep(.003,.032,depth)*max(source,.973*lerp(l,r,f.y));
}
// D3D11のf32tof16は切り捨て。CPUのhalf変換と同じ最近接偶数に丸める（成分は±1以内）。
uint slopeBits(float x){
    uint v=asuint(abs(x)), signbit=(asuint(x)>>16)&32768u;
    if(v<0x38800000u)return signbit|(uint)round(abs(x)*16777216.);
    return signbit|(((v+4095u+((v>>13)&1u))>>13)-0x1c000u);
}
[numthreads(8,8,1)]
void Surface(uint3 id:SV_DispatchThreadID) {
    if(id.x>=n || id.y>=n)return;
    uint i=id.y*n+id.x;
    uint l=id.x?i-1:i,r=id.x+1<n?i+1:i,d=id.y?i-n:i,u=id.y+1<n?i+n:i;
    float2 grad=float2((float)(height(r)-height(l))/(r-l),(float)(height(u)-height(d))/((u-d)/n))/(float)dx;
    float2 slope=-grad*rsqrt(1+dot(grad,grad));
    float4 outv=float4((float)height(i),(float)state[i],slope);
    if(driven){
        outv.z=asfloat(slopeBits(slope.x)|(slopeBits(slope.y)<<16));
        outv.w=foam[page*n*n+i];
    }
    surface[i]=outv;
}
// 音量だけを1群で合計する。流量はX/Y合わせて2*n*(n+1)個。
groupshared float powerSum[256];
[numthreads(256,1,1)]
void FlowPower(uint id:SV_GroupIndex) {
    uint count=2*n*(n+1);
    float energy=0;
    for(uint i=id;i<count;i+=256){
        float v=(float)state[n*n+i];
        energy+=v*v;
    }
    powerSum[id]=energy;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint step=128;step>0;step>>=1){
        if(id<step)powerSum[id]+=powerSum[id+step];
        GroupMemoryBarrierWithGroupSync();
    }
    if(id==0)surface[0]=float4(powerSum[0]/count,0,0,0);
}
)CURRENT";
struct Drive { UINT n,driven; double dx,p,q,w; UINT page,reserved; };
static_assert(sizeof(Drive)==48);
}
struct ResidentFlow {
    resident_fx::Effects fx;
    flow_compute::Solver sim;
    ComPtr<ID3D11ComputeShader> boundary,pack,aerate;
    ComPtr<ID3D11UnorderedAccessView> foam;
    ComPtr<ID3D11Buffer> control,output,start,layers;
    ComPtr<ID3D11ShaderResourceView> field,srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    ComPtr<ID3D11ComputeShader> power;
    ComPtr<ID3D11Buffer> meter,staging;
    ComPtr<ID3D11UnorderedAccessView> meterView;
    bool pending=false;
    int tick=0,steps=1;
    uint64_t owner=0;
    flow_display::Drive drive{};
    bool setup(UINT n, double dx,int sub,double* h,double* bed,double* coefficients,double* cfg,double* rain) {
        steps=sub;
        drive.n=n; drive.dx=dx; drive.driven=coefficients?1:0;
        double dt=1./(60.*steps);
        std::vector<double> zero(n*n+n);
        if(!sim.dispatch({n,n,dt/dx,9.80665*dt/dx,std::exp(-(coefficients&&!(cfg&&cfg[10]>0)?.32:1.65)*dt)},0,h,zero.data(),zero.data(),bed))return false;
        auto& g=sim.grid;
        D3D11_BUFFER_DESC desc{};
        g.state->GetDesc(&desc);
        desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        if(bad(G.d->CreateBuffer(&desc,nullptr,&start),"浅水の巻き戻し"))return false;
        G.c->CopyResource(start.Get(),g.state.Get());
        if(!fx.setup(cfg,rain,start.Get()))return false;
        desc.MiscFlags=0;desc.StructureByteStride=0;
        desc.ByteWidth=sizeof(drive); desc.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(bad(G.d->CreateBuffer(&desc,nullptr,&control),"浅水の水位条件"))return false;
        desc.ByteWidth=16*(n*n+2*(fx.p.drops+(fx.crests?8192+6*8192:0))); desc.StructureByteStride=16;
        desc.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS;
        desc.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        if(bad(G.d->CreateBuffer(&desc,nullptr,&output),"浅水の表示格子")||
           bad(G.d->CreateShaderResourceView(output.Get(),nullptr,&srv),"浅水の表示参照")||
           bad(G.d->CreateUnorderedAccessView(output.Get(),nullptr,&uav),"浅水の表示書込"))return false;
        if(coefficients||fx.crests){
            desc.ByteWidth=8*n*n;desc.StructureByteStride=4;desc.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
            if(bad(G.d->CreateBuffer(&desc,nullptr,&layers),"白泡の移流")||
               bad(G.d->CreateUnorderedAccessView(layers.Get(),nullptr,&foam),"白泡の保持"))return false;
            UINT zeros[4]={};G.c->ClearUnorderedAccessViewUint(foam.Get(),zeros);
        }
        if(coefficients){
            desc.ByteWidth=40*n*n;desc.StructureByteStride=8;desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
            D3D11_SUBRESOURCE_DATA init{coefficients,0,0};
            ComPtr<ID3D11Buffer> data;
            if(bad(G.d->CreateBuffer(&desc,&init,&data),"水位係数")||
               bad(G.d->CreateShaderResourceView(data.Get(),nullptr,&field),"水位係数参照"))return false;
        }
        using namespace flow_display;
        const std::vector<uint8_t> text(source,source+sizeof(source)-1);
        auto compile=[&](const char* entry,ComPtr<ID3D11ComputeShader>& shader){
            auto bin=loadOrCompile(text,fnv1a(text.data(),text.size()),cacheDir(),entry,"cs_5_0");
            return !bin.empty()&&!bad(G.d->CreateComputeShader(bin.data(),bin.size(),nullptr,&shader),"浅水の常駐計算");
        };
        return compile("FlowPower",power)&&compile("Surface",pack)&&compile("Boundary",boundary)&&compile("Aerate",aerate);
    }
    // 準備できた前回分だけ受け取る。未完了のときは計測を追加せず音量を維持。
    int level(float* value){
        auto c=G.c.Get();
        if(!meterView){
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth=16;desc.StructureByteStride=16;
            desc.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            desc.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
            if(bad(G.d->CreateBuffer(&desc,nullptr,&meter),"流量集計"))return -1;
            desc={};desc.ByteWidth=16;desc.Usage=D3D11_USAGE_STAGING;
            desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
            if(bad(G.d->CreateBuffer(&desc,nullptr,&staging),"流量転送")||
               bad(G.d->CreateUnorderedAccessView(meter.Get(),nullptr,&meterView),"流量出力"))return -1;
        }
        int ready=0;
        if(pending){
            D3D11_MAPPED_SUBRESOURCE data{};
            HRESULT status=c->Map(staging.Get(),0,D3D11_MAP_READ,D3D11_MAP_FLAG_DO_NOT_WAIT,&data);
            if(status==DXGI_ERROR_WAS_STILL_DRAWING)return 0;
            if(bad(status,"流量計測"))return -1;
            *value=*static_cast<float*>(data.pData);
            c->Unmap(staging.Get(),0);
            ready=1;
        }
        ID3D11UnorderedAccessView* views[]={sim.grid.stateView.Get(),nullptr,meterView.Get()};
        c->CSSetUnorderedAccessViews(0,3,views,nullptr);
        c->CSSetConstantBuffers(1,1,control.GetAddressOf());
        c->CSSetShader(power.Get(),nullptr,0);
        c->Dispatch(1,1,1);
        views[0]=views[2]=nullptr;
        c->CSSetUnorderedAccessViews(0,3,views,nullptr);
        ID3D11Buffer* empty=nullptr;
        c->CSSetConstantBuffers(1,1,&empty);
        c->CSSetShader(nullptr,nullptr,0);
        c->CopyResource(staging.Get(),meter.Get());
        pending=true;
        return ready;
    }
    int run(int target) {
        auto c=G.c.Get();
        auto& g=sim.grid;
        if(target<tick){
            pending=false;
            c->CopyResource(g.state.Get(),start.Get());tick=0;drive.page=0;
            if(foam){UINT zeros[4]={};c->ClearUnorderedAccessViewUint(foam.Get(),zeros);}
        }
        const int count=target-tick;
        const UINT groups=(drive.n+7)/8;
        ID3D11ShaderResourceView* none=nullptr;
        c->VSSetShaderResources(16,1,&none);
        ID3D11UnorderedAccessView* views[]={g.stateView.Get(),g.scratchView.Get(),uav.Get(),foam.Get()};
        if(fx.params&&((!count&&!tick)||(!fx.words&&!fx.tracks)))fx.prepare(0,sim);
        c->CSSetUnorderedAccessViews(0,4,views,nullptr);
        ID3D11Buffer* params[]={sim.params.Get(),control.Get()};
        c->CSSetConstantBuffers(0,2,params);
        c->CSSetShaderResources(0,1,field.GetAddressOf());
        auto dispatch=[&](ID3D11ComputeShader* shader){
            c->CSSetShader(shader,nullptr,0);c->Dispatch(groups,groups,1);
        };
        if(!drive.driven||!count)c->UpdateSubresource(control.Get(),0,nullptr,&drive,0,0);
        while(tick<target){
            if(fx.words||fx.tracks){
                resident_fx::clear();fx.prepare(tick+1,sim);
                c->CSSetUnorderedAccessViews(0,4,views,nullptr);
            }
            for(int k=0;k<steps;k++){dispatch(sim.predict.Get());dispatch(sim.apply.Get());}
            ++tick;
            if(fx.crests){
                fx.crest(sim,tick==target);
                c->CSSetUnorderedAccessViews(0,4,views,nullptr);
            }
            if(drive.driven){
                double t=tick/60.;
                drive.page=tick%2;
                drive.p=std::cos(t*2.73);drive.q=std::sin(t*2.73);drive.w=std::sin(t*4.13+.8);
                c->UpdateSubresource(control.Get(),0,nullptr,&drive,0,0);
                dispatch(boundary.Get());
                dispatch(aerate.Get());
            }
        }
        if(fx.crests&&!drive.driven){
            auto packed=drive;packed.driven=1;
            c->UpdateSubresource(control.Get(),0,nullptr,&packed,0,0);
        }
        dispatch(pack.Get());
        for(auto& v:views)v=nullptr;
        params[0]=params[1]=nullptr;
        c->CSSetUnorderedAccessViews(0,4,views,nullptr);
        if(fx.params){
            c->CSSetConstantBuffers(2,1,fx.params.GetAddressOf());
            fx.display(uav.Get());
        }
        c->CSSetConstantBuffers(0,2,params);
        c->CSSetShaderResources(0,1,&none);
        c->CSSetShader(nullptr,nullptr,0);
        return count;
    }
};
API int hr_resident_effects(uint64_t owner,int n,int tick,int steps,double dx,double* h,double* bed,double* field,int* stats,double* cfg,double* rain,float* marks) try {
    auto s=curScene();
    if(!s||!G.d||!G.c||!owner||!stats||!bed||!h||n<2||n>256||tick<0||steps<1||steps>1024||!std::isfinite(dx)||dx<=0){
        g_err="浅水の常駐条件が不正です";return 0;
    }
    bool fresh=!s->resident||s->resident->owner!=owner||(cfg&&tick<s->resident->tick);
    if(fresh){
        auto cur=std::make_shared<ResidentFlow>();
        if(cfg&&(cfg[1]!=n||cfg[3]!=dx))return 0;
        if(!cur->setup(n,dx,steps,h,bed,field,cfg,rain))return 0;
        cur->owner=owner;s->resident=cur;
    }
    auto& r=*s->resident;
    if(r.drive.n!=UINT(n)||r.drive.dx!=dx||r.steps!=steps||bool(field)!=bool(r.drive.driven)){
        g_err="浅水の初期条件を再設定してください";return 0;
    }
    auto& fx=r.fx;
    if(!fx.inputs(rain,marks))return 0;
    int count=r.run(tick);
    s->flow=r.output;s->flowV=r.srv;s->cells=n;
    s->capacity=0;s->particles=fx.p.drops;s->crest=s->sheet=fx.crests;
    s->waveArgs=fx.indirect;
    stats[0]=count;
    stats[1]=fresh?int(r.sim.grid.words*8+32+(field?40*n*n:0)):0;
    stats[2]=48*(field && count ? count : 1);
    if(cfg)stats[3]=fx.uploaded;
    fx.uploaded=0;
    return 1;
} catch(...){g_err="浅水の常駐領域を確保できません";return 0;}

API int hr_resident_flow(uint64_t owner,int n,int tick,int steps,double dx,double* h,double* bed,double* field,int* stats){
    return hr_resident_effects(owner,n,tick,steps,dx,h,bed,field,stats,nullptr,nullptr,nullptr);
}
API int hr_resident_level(int n,float* value){
    auto s=curScene();
    if(!s||!s->resident||!value||UINT(n)!=s->resident->drive.n)return 0;
    return s->resident->level(value);
}
// 保存時だけ読み戻す。衝突面・描画命令・作業領域は復元先で作り直す。
API int hr_resident_history(uint64_t owner,int tick,int load,void* data,UINT bytes) {
    auto s=curScene();
    if(!s||!s->resident||s->resident->owner!=owner||tick<0)return -1;
    auto& r=*s->resident;
    auto& fx=r.fx;
    UINT cells=r.drive.n*r.drive.n;
    struct Range { ID3D11Buffer* buffer; UINT offset,size; };
    Range ranges[]={
        {r.sim.grid.state.Get(),0,r.sim.grid.words*8},
        {r.layers.Get(),0,r.layers?cells*8:0},
        {fx.rain.data.Get(),128,fx.p.drops*64},
        {fx.jet.buf.Get(),0,fx.crests?(94224+cells)*8:0}
    };
    UINT total=0;
    for(auto& v:ranges)total+=v.size;
    if(!data)return int(total);
    if(total!=bytes||(!load&&tick!=r.tick)||(load&&r.tick))return -1;
    auto raw=static_cast<BYTE*>(data);
    if(!load){
        D3D11_BUFFER_DESC b{};
        b.ByteWidth=total;b.Usage=D3D11_USAGE_STAGING;b.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Buffer> tmp;
        if(bad(G.d->CreateBuffer(&b,nullptr,&tmp),"水面の保存"))return -1;
        UINT offset=0;
        for(auto& v:ranges)if(v.size){
            D3D11_BOX box{v.offset,0,0,v.offset+v.size,1,1};
            G.c->CopySubresourceRegion(tmp.Get(),0,offset,0,0,v.buffer,0,&box);
            offset+=v.size;
        }
        D3D11_MAPPED_SUBRESOURCE map{};
        if(bad(G.c->Map(tmp.Get(),0,D3D11_MAP_READ,0,&map),"水面の転送"))return -1;
        memcpy(raw,map.pData,total);G.c->Unmap(tmp.Get(),0);
    }
    if(fx.crests){
        auto a=reinterpret_cast<double*>(raw+total-ranges[3].size);
        if(!(a[6]>=0&&a[6]<=8192&&a[6]==UINT(a[6])&&
             a[7]>=0&&a[7]<=4096&&a[7]==UINT(a[7])))return -1;
        if(!load){
            // 非活動の粒には以前の刻みの値が残る。
            std::fill(a+16+8*UINT(a[6]),a+65552,0.);
            std::fill(a+65552+UINT(a[6]),a+73744,0.);
            std::fill(a+73744+5*UINT(a[7]),a+94224,0.);
        }
    }
    if(load){
        for(auto& v:ranges)if(v.size){
            auto put=[&](UINT first,UINT end){
                D3D11_BOX box{v.offset+first,0,0,v.offset+end,1,1};
                G.c->UpdateSubresource(v.buffer,0,&box,raw+first,0,0);
            };
            // 格子寸法・物理定数は新しい場面の値を維持する。
            if(&v==&ranges[3]){put(0,8);put(48,64);put(128,v.size);}
            else put(0,v.size);
            raw+=v.size;
        }
        r.tick=tick;r.drive.page=r.drive.driven?tick%2:0;r.pending=false;
        if(fx.params){
            fx.p.tick=tick;
            G.c->UpdateSubresource(fx.params.Get(),0,nullptr,&fx.p,0,0);
        }
        r.run(tick);
    }
    return int(total);
}

// 数値試験用の明示的な同期。通常の描画では呼ばない。
API int hr_resident_snapshot(int n,double* state,float* display){
    auto s=curScene();
    if(!s||!s->resident||!state||!display||UINT(n)!=s->resident->drive.n)return 0;
    auto& r=*s->resident;auto& g=r.sim.grid;
    auto read=[&](ID3D11Buffer* src,void* dst,UINT bytes){
        D3D11_BOX box{0,0,0,bytes,1,1};
        G.c->CopySubresourceRegion(g.readback.Get(),0,0,0,0,src,0,&box);
        D3D11_MAPPED_SUBRESOURCE m{};
        if(bad(G.c->Map(g.readback.Get(),0,D3D11_MAP_READ,0,&m),"常駐格子の検査"))return false;
        memcpy(dst,m.pData,bytes);G.c->Unmap(g.readback.Get(),0);return true;
    };
    return read(g.state.Get(),state,(3*n*n+2*n)*8)&&read(r.output.Get(),display,16*n*n);
}

// 検査用。要求されたバッファだけを読み、通常の描画には同期を追加しない。
API int hr_resident_inspect(int type,int id,UINT bytes,void* data){
    auto s=curScene();if(!s||!data||!bytes)return 0;
    ID3D11Buffer* src=nullptr;
    if(type==0&&id>=0&&id<(int)s->mesh.size()){
        auto& mesh=s->mesh[id];src=mesh.trackActive?mesh.trackVB.Get():mesh.vb.Get();
    }
    if(s->resident){
        auto& fx=s->resident->fx;
        if(type==1)src=fx.jet.buf.Get();
        if(type==2)src=fx.args.Get();
        if(type==3)src=fx.rain.binView?fx.rain.bins.Get():nullptr;
        if(type==4)src=s->flow.Get();
    }
    if(!src)return 0;
    D3D11_BUFFER_DESC b{};src->GetDesc(&b);
    if(bytes>b.ByteWidth)return 0;
    b={};b.ByteWidth=bytes;b.Usage=D3D11_USAGE_STAGING;b.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Buffer> staging;
    if(bad(G.d->CreateBuffer(&b,nullptr,&staging),"GPU常駐の検査"))return 0;
    D3D11_BOX box{0,0,0,bytes,1,1};
    G.c->CopySubresourceRegion(staging.Get(),0,0,0,0,src,0,&box);
    D3D11_MAPPED_SUBRESOURCE map{};
    if(bad(G.c->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"GPU常駐の読戻し"))return 0;
    memcpy(data,map.pData,bytes);G.c->Unmap(staging.Get(),0);
    return 1;
}
