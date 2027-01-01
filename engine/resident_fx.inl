// Copyright (c) 2026 Lida
// 浅水・雨・砕波の既存ソルバーをGPU内で連結する。u0..3は各ソルバーの配置。
namespace resident_fx {
static const char source[]=R"FX(
RWStructuredBuffer<double> water:register(u0);
RWStructuredBuffer<double> a:register(u1);
RWStructuredBuffer<uint> bins:register(u2);
RWStructuredBuffer<double> dst:register(u3);
RWStructuredBuffer<float4> pixels:register(u4);
RWStructuredBuffer<uint> args:register(u5);
StructuredBuffer<double> base:register(t1);
cbuffer Settings:register(b2) {
    uint cells, drops, seed, tick;
    float splash, spacing, x0, y0;
}
cbuffer Soles:register(b3){float4 shoe[128];}
[numthreads(128,1,1)]
void Bed(uint i:SV_DispatchThreadID){
    if(i>=cells*cells)return;
    float2 p=float2(x0,y0)+(float2(i%cells,i/cells)+.5)*spacing;
    float cut=0;
    [loop]for(uint k=0;k<64;k++){
        float4 h=shoe[k*2],d=shoe[k*2+1];
        if(d.x<=0)break;
        float2 delta=p-h.xy;
        float v=2*dot(delta,h.zw)/d.x;
        if(abs(v)>=1)continue;
        float u=2*dot(delta,float2(h.w,-h.z))/d.y;
        float e=(v+.24)/.24;
        u/=max(.45,1+.18*v-.30*exp(-e*e));
        cut=max(cut,d.z*(1-smoothstep(.64,1,length(float2(u,v)))));
    }
    uint b=3*cells*cells+2*cells+i;
    water[b]=base[b]-(double)cut;
}
float randAt(uint id,uint lane){
    uint k=(seed+tick*0x9e3779b9u+id*16+lane)*747796405u+2891336453u;
    k=((k>>((k>>28)+4))^k)*277803737u;
    return ((k^(k>>22))>>8)*5.960464477539063e-8;
}
// u0 雨と障害物、u1 衝突結果。飛沫用の領域は雨の番号を分け合う。
[numthreads(64,1,1)]
void Spray(uint id:SV_DispatchThreadID){
    uint rain=(uint)water[1],slots=drops-rain;
    if(id>=slots)return;
    uint p=16+8*(id+rain),outcome=1+5*(id+rain);
    if(water[p+3]>0.0L && !((uint)a[outcome+4]&1)){
        water[p]=a[outcome+2];water[p+1]=a[outcome+3];
        water[p+2]=a[outcome];water[p+6]=a[outcome+1];return;
    }
    water[p+3]=0.0L;
    [loop]for(uint i=id;i<rain;i+=slots){
        uint q=16+i*8,r=1+5*i;
        if(!((uint)a[r+4]&1)||randAt(i,5)>=splash)continue;
        float angle=6.2831853*randAt(i,6),speed=.25+.65*randAt(i,7);
        water[p]=water[q];water[p+1]=water[q+1];
        water[p+3]=water[q+3]*.58L;
        water[p+2]=a[r+2]+water[p+3]+.001L;
        water[p+4]=(double)(cos(angle)*speed);water[p+5]=(double)(sin(angle)*speed);
        water[p+6]=-a[r+1]*(double)(.07+.14*randAt(i,8));water[p+7]=1.0L;
        break;
    }
}
[numthreads(64,1,1)]
void Recycle(uint i:SV_DispatchThreadID){
    if(i>=(uint)water[1])return;
    uint p=16+i*8,r=1+5*i;
    if(!((uint)a[r+4]&1)){
        water[p+2]=a[r];water[p+6]=a[r+1];return;
    }
    float2 uv=float2(randAt(i,0),randAt(i,1));
    float size=randAt(i,2);
    uint2 ij=min((uint2)(uv*cells),cells-1);
    uint b=32784+ij.y*cells+ij.x,m=(uint)water[9];
    double height=water[b]+water[b+cells*cells];
    if(m){
        uint2 xy=min((uint2)(uv*m),m-1);
        height=max(height,water[32784+2*cells*cells+xy.y*m+xy.x]);
    }
    water[p]=water[2]+(double)uv.x*water[4];water[p+1]=water[3]+(double)uv.y*water[4];
    water[p+3]=.00075L+.00155L*(double)size;
    water[p+2]=height+water[p+3]+5.0L+2.0L*(double)randAt(i,3);
    water[p+6]=-4.0L-3.0L*(double)size;
}
[numthreads(64,1,1)]
void ShowRain(uint i:SV_DispatchThreadID){
    if(i>=drops)return;
    uint p=16+i*8,k=cells*cells+2*i;
    pixels[k]=water[p+3]>0.0L?float4(water[p],water[p+1],water[p+2],water[p+3]):float4(0,0,-1e6,0);
    pixels[k+1]=float4(water[p+4],water[p+5],water[p+6],water[p+7]);
}
// Rankの集計結果を次の刻みの入力ヘッダに戻す。
[numthreads(1,1,1)]
void Advance(uint id:SV_DispatchThreadID){
    double air=dst[0]+3.0L*dst[3], bubbles=dst[1]+dst[6]-dst[2];
    [unroll]for(uint j=0;j<16;j++)dst[j]=a[j];
    dst[0]=a[0]+1.0L;dst[6]=air;dst[7]=bubbles;
}
// 描画時だけ、放出した列・時刻から隣接を逆引き。小さい格子でも領域を確保する。
static const uint mask=131071, keys=65552;
[numthreads(128,1,1)]
void IndexJets(uint id:SV_DispatchThreadID){
    if(id<cells*cells){
        float4 v=pixels[id];
        v.w=max(v.w,1-exp((float)a[94224+id]));
        pixels[id]=v;
    }
    if(id>=(uint)a[6] || a[keys+id]<0.0L)return;
    uint packed=((asuint((float)a[19+8*id])>>6)<<13)|(8191-id);
    InterlockedMax(bins[(uint)a[keys+id]&mask],packed);
}
uint findJet(uint key){
    uint ref=bins[key&mask], i=8191-(ref&8191);
    return ref && a[keys+i]==(double)key ? i : 8192;
}
float3 pos(uint i){uint p=16+8*i;return float3(a[p],a[p+1],a[p+2]);}
bool linked(uint i,uint j){return j<8192 && distance(pos(i),pos(min(j,8191u)))<3.4*spacing;}
[numthreads(128,1,1)]
void Sheets(uint id:SV_DispatchThreadID){
    if(id>=(uint)a[6] || a[keys+id]<0.0L)return;
    uint key=(uint)a[keys+id];
    if((key&255)==255||findJet(key)!=id)return;
    uint b=findJet(key+1),c=findJet(key+1025),d=findJet(key+1024);
    if(b>=8192||c>=8192||d>=8192)return;
    if(!linked(id,b)||!linked(b,c)||!linked(c,d)||!linked(d,id))return;
    uint at;
    InterlockedAdd(args[4],6,at);
    uint ids[6]={id,b,c,c,d,id};
    uint start=cells*cells+2*(drops+8192+at);
    [loop]for(uint j=0;j<6;j++){
        uint i=ids[j],k=(uint)a[keys+i];
        InterlockedOr(bins[131072+i],1);
        uint4 q=uint4(findJet(k-1),findJet(k+1),findJet(k-1024),findJet(k+1024));
        if(!(k&255))q.x=8192;
        if((k&255)==255)q.y=8192;
        float3 p=pos(i),l=linked(i,q.x)?pos(q.x):p,r=linked(i,q.y)?pos(q.y):p;
        float3 prior=linked(i,q.z)?pos(q.z):p,next=linked(i,q.w)?pos(q.w):p;
        float3 n=cross(r-l,next-prior);
        n=dot(n,n)>1e-16?normalize(n):float3(0,0,1);
        if(n.z<0)n=-n;
        float rim=any(q>=8192)?1:0;
        pixels[start+j*2]=float4(.56*p+.11*(l+r+prior+next),.08+.36*saturate(-(float)a[22+8*i])+.18*rim);
        pixels[start+j*2+1]=float4(n,rim);
    }
}
[numthreads(128,1,1)]
void Parcels(uint id:SV_DispatchThreadID){
    if(!id){args[0]=192;args[5]=1;}
    if(id>=(uint)a[6]||bins[131072+id])return;
    uint index;
    InterlockedAdd(args[1],1,index);
    uint i=16+8*id, k=cells*cells+2*(drops+index);
    pixels[k]=float4(pos(id),pow((float)a[i+3]*.23873241,1./3.));
    pixels[k+1]=float4(a[i+4],a[i+5],a[i+6],a[i+7]);
}
)FX";
struct Settings {UINT n,drops,seed,tick;float splash,dx,x,y;};
static bool shader(const char* src,const char* name,ComPtr<ID3D11ComputeShader>& dest){
    const std::vector<uint8_t> text(src,src+strlen(src));
    auto bin=loadOrCompile(text,fnv1a(text.data(),text.size()),cacheDir(),name,"cs_5_0");
    return !bin.empty()&&!bad(G.d->CreateComputeShader(bin.data(),bin.size(),nullptr,&dest),"常駐処理");
}
static void run(ID3D11ComputeShader* cs,UINT count,UINT width=128){
    if(!count)return;
    G.c->CSSetShader(cs,nullptr,0);G.c->Dispatch((count+width-1)/width,1,1);
}
static void clear(){
    ID3D11UnorderedAccessView* empty[6]={};
    G.c->CSSetUnorderedAccessViews(0,6,empty,nullptr);
}
struct Effects {
    rain_compute::Solver rain;
    crest_compute::Kernel jet;
    ComPtr<ID3D11ComputeShader> spray,recycle,show,advance,index,sheets,parcels,bed;
    ComPtr<ID3D11Buffer> lookup,args,indirect,params,soles;
    ComPtr<ID3D11UnorderedAccessView> lookupV,argsV;
    ComPtr<ID3D11ShaderResourceView> base;
    Settings p{};
    UINT words=0,faces=0,count=0,uploaded=0;
    bool crests=false,tracks=false;
    // cfgの先頭16語は既存の砕波ヘッダ。後ろに降雨と足跡の条件。
    bool setup(double* cfg,double* data,ID3D11Buffer* start) {
        if(!cfg)return true;
        p={UINT(cfg[1]),0,UINT(cfg[8]),0,float(cfg[17]),float(cfg[3]),float(cfg[4]),float(cfg[5])};
        words=UINT(cfg[16]);crests=cfg[10]>0;tracks=cfg[18]!=0;
        D3D11_BUFFER_DESC b{}; b.ByteWidth=sizeof(p);b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(bad(G.d->CreateBuffer(&b,nullptr,&params),"常駐条件"))return false;
        if(tracks){
            b.ByteWidth=2048;
            if(!shader(source,"Bed",bed)||bad(G.d->CreateBuffer(&b,nullptr,&soles),"足跡")||
               bad(G.d->CreateShaderResourceView(start,nullptr,&base),"河床の参照"))return false;
        }
        if(words){
            if(!data||words<rain_compute::grid+2*p.n*p.n||words>(1u<<24)||data[1]<1||data[1]>3072||data[8]!=p.n)return false;
            count=UINT(data[1]);faces=UINT(data[14]);
            p.drops=count+(p.splash>0?std::min(count,1024u):0);
            if(!rain.init()||!rain.buffer(words,8,rain.data,rain.view)||
               !shader(source,"Recycle",recycle)||!shader(source,"Spray",spray)||!shader(source,"ShowRain",show))return false;
            G.c->UpdateSubresource(rain.data.Get(),0,nullptr,data,0,0);uploaded+=words*8;
        }
        if(crests){
            if(!jet.prepare(p.n)||!shader(source,"Advance",advance)||!shader(source,"IndexJets",index)||
               !shader(source,"Sheets",sheets)||!shader(source,"Parcels",parcels)||
               !rain.buffer(131072+8192,4,lookup,lookupV)||!rain.buffer(8,4,args,argsV))return false;
            b={};b.ByteWidth=32;b.MiscFlags=D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS;
            if(bad(G.d->CreateBuffer(&b,nullptr,&indirect),"砕波の描画数"))return false;
            UINT zeros[4]={};G.c->ClearUnorderedAccessViewUint(jet.view.Get(),zeros);
            D3D11_BOX header{0,0,0,128,1,1};
            G.c->UpdateSubresource(jet.buf.Get(),0,&header,cfg,0,0);uploaded+=128;
        }
        return true;
    }
    bool inputs(double* data,float* marks){
        if(tracks){
            if(!marks)return false;
            G.c->UpdateSubresource(soles.Get(),0,nullptr,marks,0,0);uploaded+=2048;
        }
        if(!words)return true;
        if(!data||data[1]!=count||data[14]!=faces)return false;
        auto send=[&](UINT begin,UINT end){
            if(end<begin||end>words)return false;
            if(end==begin)return true;
            D3D11_BOX box{begin*8,0,0,end*8,1,1};
            G.c->UpdateSubresource(rain.data.Get(),0,&box,data+begin,0,0);uploaded+=8*(end-begin);
            return true;
        };
        UINT cloth=UINT(data[15]);
        return send(UINT(data[11]),UINT(data[13])+9*UINT(data[12])) &&
               (!faces||(cloth<words&&send(cloth,cloth+5+2*UINT(data[cloth]))));
    }
    void prepare(UINT tick,flow_compute::Solver& flow){
        auto c=G.c.Get();auto& g=flow.grid;
        p.tick=tick;
        c->UpdateSubresource(params.Get(),0,nullptr,&p,0,0);uploaded+=sizeof(p);
        ID3D11Buffer* cb[]={params.Get(),soles.Get()};
        c->CSSetConstantBuffers(2,2,cb);
        UINT cells=p.n*p.n;
        if(tracks){
            c->CSSetShaderResources(1,1,base.GetAddressOf());
            c->CSSetUnorderedAccessViews(0,1,g.stateView.GetAddressOf(),nullptr);
            run(bed.Get(),cells);clear();
        }
        if(!words||!tick)return;
        auto copy=[&](ID3D11Buffer* d,UINT dest,ID3D11Buffer* s,UINT first){
            D3D11_BOX box{first*8,0,0,(first+cells)*8,1,1};
            c->CopySubresourceRegion(d,0,dest*8,0,0,s,0,&box);
        };
        const UINT grid=rain_compute::grid;
        copy(rain.data.Get(),grid,g.state.Get(),3*cells+2*p.n);
        copy(rain.data.Get(),grid+cells,g.state.Get(),0);
        UINT zero[4]={};
        c->ClearUnorderedAccessViewUint(rain.binView.Get(),zero);
        ID3D11UnorderedAccessView* views[]={rain.view.Get(),rain.resultView.Get(),rain.binView.Get(),rain.waterView.Get()};
        c->CSSetUnorderedAccessViews(0,4,views,nullptr);
        run(rain.boxes.Get(),faces,64);
        run(rain.step.Get(),p.drops,64);
        run(rain.impact.Get(),cells);run(rain.spread.Get(),cells);
        run(spray.Get(),p.drops-count,64);run(recycle.Get(),count,64);
        clear();
        copy(g.state.Get(),0,rain.data.Get(),grid+cells);
    }
    void crest(flow_compute::Solver& flow,bool visible){
        clear();
        UINT zero[4]={},cells=p.n*p.n;
        G.c->ClearUnorderedAccessViewUint(jet.binView.Get(),zero);
        ID3D11UnorderedAccessView* views[]={flow.grid.stateView.Get(),jet.view.Get(),jet.binView.Get(),jet.destView.Get()};
        G.c->CSSetUnorderedAccessViews(0,4,views,nullptr);
        run(jet.flight.Get(),12288);run(jet.deposit.Get(),cells);
        run(jet.launch.Get(),cells);run(jet.rank.Get(),1);run(jet.compact.Get(),12288);
        run(jet.create.Get(),cells);
        if(visible){
            run(jet.coverage.Get(),4096);run(jet.blurY.Get(),cells);run(jet.blurX.Get(),cells);
        }
        run(advance.Get(),1);clear();
        std::swap(jet.buf,jet.dest);std::swap(jet.view,jet.destView);
    }
    void display(ID3D11UnorderedAccessView* out){
        auto c=G.c.Get();
        UINT zero[4]={};
        if(words) {
            ID3D11UnorderedAccessView* v[]={rain.view.Get(),nullptr,nullptr,nullptr,out};
            c->CSSetUnorderedAccessViews(0,5,v,nullptr);run(show.Get(),p.drops,64);clear();
        }
        if(crests){
            c->ClearUnorderedAccessViewUint(argsV.Get(),zero);
            c->ClearUnorderedAccessViewUint(lookupV.Get(),zero);
            ID3D11UnorderedAccessView* v[]={nullptr,jet.view.Get(),lookupV.Get(),nullptr,out,argsV.Get()};
            c->CSSetUnorderedAccessViews(0,6,v,nullptr);
            run(index.Get(),std::max(8192u,p.n*p.n));run(sheets.Get(),8192);run(parcels.Get(),8192);
            clear();c->CopyResource(indirect.Get(),args.Get());
        }
        ID3D11Buffer* empty[2]={};c->CSSetConstantBuffers(2,2,empty);
        ID3D11ShaderResourceView* none=nullptr;c->CSSetShaderResources(1,1,&none);
    }
};
}
