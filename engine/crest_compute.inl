// Copyright (c) 2026 Lida
// 浅水の結果を直接読み、飛行、セル別の再着水、次の波頭の抽出までGPU内で進める。
namespace crest_compute {
static const char source[]=R"CREST(
RWStructuredBuffer<double> water : register(u0);
RWStructuredBuffer<double> a : register(u1);
RWStructuredBuffer<uint> bins : register(u2);
RWStructuredBuffer<double> dst : register(u3);
static const uint KEYS=65552, FOAM=73744, FIELD=94224, BIN=9216;
static const uint AIR_MASK=256, FOAM_MASK=512, AIR_BASE=640, FOAM_BASE=896;
void mark(uint offset,uint id){InterlockedOr(bins[offset+id/32],1u<<(id%32));}
double inv(double x) {
    precise double r=(double)rcp((float)x);
    r+=r*(1.0L-x*r); r+=r*(1.0L-x*r);
    return r;
}
double root(double x) {
    if (x<=0.0L) return 0.0L;
    precise double y=(double)rsqrt((float)x);
    y*=1.5L-.5L*x*y*y; y*=1.5L-.5L*x*y*y;
    return x*y;
}
uint cell(double2 p,uint n) {
    double2 uv=(p-double2(a[4],a[5]))*a[9];
    uint2 ij=(uint2)min(max(uv,0.0L),(double)(n-1));
    return ij.y*n+ij.x;
}

double level(uint idx,uint size,uint n) {
    return water[idx]+water[3*size+2*n+idx];
}
[numthreads(128,1,1)]
void Flight(uint tid:SV_DispatchThreadID) {
    uint n=(uint)a[1], size=n*n, air=(uint)a[6];
    if(tid>=air+(uint)a[7]) return;
    bool flight=tid<air;
    uint i=flight ? 16+tid*8 : FOAM+(tid-air)*5;
    double dt=a[2], dx=a[3], g=a[11];
    precise double2 p=double2(a[i],a[i+1]);
    precise double z=a[i+2];
    double2 origin=double2(a[4],a[5]), hi=origin+dx*(double)n;
    if (flight) {
        p+=double2(a[i+4],a[i+5])*dt;
        z+=a[i+6]*dt;
        z-=.5L*g*dt*dt;
        a[i+6]-=g*dt;
        if (p.x<origin.x || p.x>=hi.x) a[i+4]*=-.35L;
        if (p.y<origin.y || p.y>=hi.y) a[i+5]*=-.35L;
    } else {
        uint j=cell(p,n), u=size+j+j/n, v=2*size+n+j;
        precise double r=.5L*dt*inv(max(water[j],.003L));
        p+=double2(water[u]+water[u+1],water[v]+water[v+n])*r;
    }
    p=clamp(p,origin,hi-.0000001L);
    uint k=cell(p,n);
    double top=level(k,size,n);
    a[i]=p.x; a[i+1]=p.y;
    if (flight) {
        a[i+2]=max(z,top);
        if(z>top)mark(AIR_MASK,tid);
        if (z<=top) {
            uint slot;
            InterlockedAdd(bins[BIN+9*k],1,slot);
            if(slot<8) bins[BIN+9*k+1+slot]=tid;
        }
    } else {
        a[i+2]=top+.001L;
        a[i+4]-=dt;
        if(water[k]>.0005L && a[i+4]>0.0L)mark(FOAM_MASK,tid-air);
    }
}

// 受け取るセルに1スレッド。粒番号順に加算し実行順による水量の差を防ぐ。
[numthreads(128,1,1)]
void Deposit(uint tid:SV_DispatchThreadID) {
    uint n=(uint)a[1];
    if(tid>=n*n) return;
    uint b=BIN+9*tid, count=bins[b];
    if(!count) return;
    precise double h=water[tid];
    double areaInv=inv(a[3]*a[3]);
    if(count<=8) {
        uint used=0;
        [loop] for(uint i=0;i<count;i++) {
            uint next=8192, flag=0;
            [loop] for(uint j=0;j<count;j++) {
                uint id=bins[b+1+j];
                if(!(used & (1u<<j)) && id<next) {next=id;flag=1u<<j;}
            }
            used|=flag;
            h+=a[16+8*next+3]*areaInv;
        }
    } else {
        // 水が狭い隅に集中した場合も、超過した分を捨てない。
        [loop] for(uint j=0;j<(uint)a[6];j++)
            if(!(bins[AIR_MASK+j/32]&(1u<<(j%32))) && cell(double2(a[16+8*j],a[17+8*j]),n)==tid) h+=a[16+8*j+3]*areaInv;
    }
    water[tid]=h;
}

[numthreads(128,1,1)]
void Launch(uint tid:SV_DispatchThreadID) {
    uint n=(uint)a[1], size=n*n;
    if(tid>=size) return;
    uint slot=FIELD+tid*6;
    a[slot]=0.0L;
    if(water[tid]<=.005L) return;
    uint x=tid%n,y=tid/n;
    uint l=tid-(x>0 ? 1:0),r=tid+(x+1<n ? 1:0);
    uint d=tid-(y>0 ? n:0),u=tid+(y+1<n ? n:0);
    precise double gx=(level(r,size,n)-level(l,size,n))*a[9]*(r-l==2 ? .5L:1.0L);
    precise double gy=(level(u,size,n)-level(d,size,n))*a[9]*(u-d==2*n ? .5L:1.0L);
    double slope=root(gx*gx+gy*gy), h=water[tid];
    if(slope<=.18L) return;
    uint ix=size+tid+y, iy=2*size+n+tid;
    double ux=.5L*(water[ix]+water[ix+1]);
    double uy=.5L*(water[iy]+water[iy+n]);
    precise double speed=-(gx*ux+gy*uy)*inv(max(.00001L,slope*h));
    double wave=root(a[11]*h);
    precise double energy=(speed-.42L*wave)*min(slope,2.0L);
    if(energy<=.055L) return;
    // 勢いの帯域ごとに数え、粒の上限に達したら強い帯域を優先する。
    uint priority=min(255u,max(1961u,asuint((float)energy)>>19)-1960u);
    InterlockedAdd(bins[priority],1);
    InterlockedOr(bins[1024+4*(tid/32)],1u<<(tid%32));
    a[slot]=(double)priority;
    a[slot+1]=gx; a[slot+2]=gy;
    a[slot+3]=min(3.0L,.6L*speed+.85L*wave);
    a[slot+4]=h*a[10]*min(.12L,a[2]*energy*4.0L);
    a[slot+5]=slope;
}

groupshared uint4 sums[256];
groupshared uint threshold;
uint4 scan(uint id,uint4 v) {
    sums[id]=v;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint delta=1;delta<256;delta*=2){
        uint4 left=sums[id>=delta ? id-delta : 0];
        GroupMemoryBarrierWithGroupSync();
        if(id>=delta)v+=left;
        sums[id]=v;
        GroupMemoryBarrierWithGroupSync();
    }
    return v;
}
// 1グループの並列累積和。原子加算の到着順には依存しない。
[numthreads(256,1,1)]
void Rank(uint id:SV_GroupIndex) {
    uint n=(uint)a[1],cells=n*n;
    uint4 v=uint4(countbits(bins[AIR_MASK+id]),id<128 ? countbits(bins[FOAM_MASK+id]):0,bins[255-id],0);
    uint4 end=scan(id,v);
    uint4 totals=sums[255];
    bins[AIR_BASE+id]=end.x-v.x;
    if(id<128) bins[FOAM_BASE+id]=end.y-v.y;
    uint cap=(8192-totals.x)/3;
    if(id==0)threshold=0;
    GroupMemoryBarrierWithGroupSync();
    if(totals.z>cap && end.z-v.z<=cap && end.z>cap)threshold=255-id;
    GroupMemoryBarrierWithGroupSync();
    uint per=(cells+8191)/8192;
    uint2 count=0;
    [loop] for(uint block=id*per;block<(id+1)*per && block*32<cells;block++){
        uint dest=1024+block*4;
        uint strong=bins[dest], tied=0;
        // 上限に達しない通常の刻みではセルの再検査を行わない。
        if(threshold){
            uint pending=strong;
            [loop] while(pending){
                uint j=firstbitlow(pending);
                uint p=(uint)a[FIELD+(block*32+j)*6];
                if(p<=threshold)strong&=~(1u<<j);
                if(p==threshold)tied|=1u<<j;
                pending&=pending-1;
            }
        }
        bins[dest]=strong; bins[dest+1]=tied;
        bins[dest+2]=count.x; bins[dest+3]=count.y;
        count+=uint2(countbits(strong),countbits(tied));
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 base=scan(id,uint4(count,0,0)).xy-count;
    [loop] for(uint block2=id*per;block2<(id+1)*per && block2*32<cells;block2++){
        uint dest=1024+block2*4;
        bins[dest+2]+=base.x; bins[dest+3]+=base.y;
    }
    if(!id){
        uint landed=(uint)a[6]-totals.x;
        dst[0]=(double)totals.x;
        dst[1]=(double)totals.y;
        dst[2]=(double)(max(4096u,totals.y+landed)-4096);
        dst[3]=(double)min(cap,totals.z);
        dst[4]=(double)sums[255].x;
        dst[5]=(double)totals.z;
        dst[6]=(double)landed;
    }
}

// PCGの32ビット置換。時刻・セル・用途で区別したカウンタへ適用する。
double randomAt(uint key,uint lane){
    uint counter=(uint)a[8]+(uint)a[0]*0x9e3779b9u+key*32u+lane;
    uint z=counter*747796405u+2891336453u;
    z=((z>>((z>>28)+4))^z)*277803737u;
    return (double)((z>>22)^z)*2.3283064365386962890625e-10L;
}
// 主流の発生位置を倍精度で計算。位相を±π/2に畳む。
double sine(double x){
    const double pi=3.14159265358979323846L;
    precise double t=x-(double)((int)(x*.159154943091895336L+(x>=0.0L?.5L:-.5L)))*(2.0L*pi);
    if(t>pi*.5L)t=pi-t;
    if(t<-pi*.5L)t=-pi-t;
    double u=-t*t;
    precise double v=1.0L/121645100408832000.0L;
    v=1.0L/355687428096000.0L+u*v;
    v=1.0L/1307674368000.0L+u*v;
    v=1.0L/6227020800.0L+u*v;
    v=1.0L/39916800.0L+u*v;
    v=1.0L/362880.0L+u*v;
    v=1.0L/5040.0L+u*v;
    v=1.0L/120.0L+u*v;
    v=1.0L/6.0L+u*v;
    return t*(1.0L+u*v);
}
double cosine(double x){return sine(x+1.57079632679489661923L);}
double spread(double x){
    // 誤差関数の級数をHorner法で評価する。入力の絶対値は1.85以下。
    precise double r=0.0L;
    double u=-x*x;
    [unroll] for(int j=28;j>=1;--j)
        r=(1.0L/(double)(2*j+1)+u*r)*(1.0L/(double)j);
    return 1.1283791670955125739L*x*(1.0L+u*r);
}

uint rankOf(uint id,uint mask,uint base){
    return bins[base+id/32]+countbits(bins[mask+id/32]&((1u<<(id%32))-1));
}
[numthreads(128,1,1)]
void Compact(uint id:SV_DispatchThreadID){
    uint air=(uint)a[6], skip=(uint)dst[2];
    if(id>=air+(uint)a[7])return;
    if(id>=air){
        uint i=id-air;
        if(!(bins[FOAM_MASK+i/32]&(1u<<(i%32))))return;
        uint dest=rankOf(i,FOAM_MASK,FOAM_BASE);
        if(dest<skip)return;
        [unroll] for(uint k=0;k<5;k++) dst[FOAM+5*(dest-skip)+k]=a[FOAM+5*i+k];
        return;
    }
    uint kept=rankOf(id,AIR_MASK,AIR_BASE), at=16+8*id;
    if(bins[AIR_MASK+id/32]&(1u<<(id%32))){
        [unroll] for(uint k=0;k<8;k++)dst[16+8*kept+k]=a[at+k];
        dst[KEYS+kept]=a[KEYS+id];
    } else {
        uint pos=(uint)dst[1]+id-kept;
        if(pos<skip)return;
        uint start=FOAM+5*(pos-skip);
        double vol=a[at+3];
        precise double radius=(double)exp2(log2((float)vol)/3.0);
        [unroll] for(int k=0;k<2;k++)radius+=(vol*inv(radius*radius)-radius)*.333333333333333333L;
        dst[start]=a[at];dst[start+1]=a[at+1];dst[start+2]=a[at+2]+.001L;
        dst[start+3]=min(.52L*a[3],.6L*radius);
        dst[start+4]=.16L+.52L*randomAt(id,17);
    }
}
[numthreads(128,1,1)]
void CreateJets(uint id:SV_DispatchThreadID){
    uint n=(uint)a[1],count=(uint)dst[3];
    if(id>=n*n || !count)return;
    uint block=1024+4*(id/32),bit=1u<<(id%32);
    uint pick=(bins[block]&bit)?0:1;
    uint mask=bins[block+pick];
    if(!(mask&bit))return;
    uint idx=bins[block+2+pick]+countbits(mask&(bit-1))+(pick ? (uint)dst[4] : 0);
    if(idx>=count)return;
    uint src=FIELD+id*6;
    double gx=a[src+1],gy=a[src+2],scale=a[src+3],amount=a[src+4],dx=a[3];
    double2 d=-double2(gx,gy)*inv(a[src+5]);
    double2 center=double2(a[4],a[5])+(double2(id%n,id/n)+.5L)*dx;
    double x=center.x,y=center.y,t=a[0]*a[2],phase=a[12];
    double eddy=sine(13.0L*x+9.0L*y-7.0L*t+phase)*cosine(4.0L*x-17.0L*y+5.0L*t);
    double vortex=cosine(9.0L*x-14.0L*y-6.0L*t+phase)*sine(23.0L*x+6.0L*y-8.0L*t);
    double z=level(id,n*n,n)+.002L;
    water[id]-=amount;
    double r=randomAt(id,15),s=randomAt(id,16);
    precise double volume=amount*(dx*dx);
    double v1=volume*(.003L+.125L*r*r),v2=volume*((.003L+.125L*s*s)*.43L);
    bool across=abs(gx)>=abs(gy);
    uint face=across?(gx>0.0L?1:0):(gy>0.0L?3:2);
    [loop] for(uint j=0;j<3;j++){
        uint key=(uint)dst[0]+j*count+idx, dest=16+key*8;
        double variation=j==0?.024L:(j==1?.36L:.57L);
        double angle=variation*(2.0L*randomAt(id,j)-1.0L);
        double vel=scale*(1.0L+variation*(2.0L*randomAt(id,3+j)-1.0L));
        double sn=sine(angle),cs=cosine(angle);
        double2 offset=.84L*(double2(randomAt(id,6+j),randomAt(id,9+j))-.5L);
        if(!j){
            double2 arg=(.39L*offset+.32L*double2(eddy,vortex))*a[13];
            offset=.49L*double2(spread(arg.x),spread(arg.y));
        }
        double2 pos=center+dx*offset;
        double up=min(2.5L,scale*(.57L+variation*(1.8L*randomAt(id,12+j)-.2L)));
        dst[dest]=pos.x;dst[dest+1]=pos.y;dst[dest+2]=z;
        dst[dest+3]=j==0 ? volume-(v1+v2) : (j==1?v1:v2);
        dst[dest+4]=vel*(cs*d.x-sn*d.y);
        dst[dest+5]=vel*(sn*d.x+cs*d.y);
        dst[dest+6]=j?up:up*(1.0L+.094L*eddy+.055L*vortex);
        dst[dest+7]=j?(j==1?.72L:.95L):.2L;
        dst[KEYS+key]=j ? -1.0L : a[0]*1024.0L+(double)(face*256+(across?id/n:id%n));
    }
}
// 1粒の投影面積はセルの85%以下。下位32ビットと桁上がりを分け、同じセルの泡を順不同で足す。
[numthreads(128,1,1)]
void Coverage(uint id:SV_DispatchThreadID){
    if(id>=(uint)dst[1]+(uint)dst[6]-(uint)dst[2])return;
    uint i=FOAM+5*id;
    int n=(int)a[1];
    double2 uv=(double2(dst[i],dst[i+1])-double2(a[4],a[5]))*a[9]-.5L;
    int2 ij=(int2)max(uv+1.0L,0.0L)-1;
    double2 f=clamp(uv-(double2)ij,0.0L,1.0L);
    double r=dst[i+3]*a[9];
    double area=3.141592653589793L*r*r*min(1.0L,dst[i+4]*4.0L);
    [unroll]for(int j=0;j<4;j++){
        int2 p=clamp(ij+int2(j&1,j>>1),0,n-1);
        uint k=BIN+9*n*n+2*(p.y*n+p.x);
        double w=((j&1)?f.x:1.0L-f.x)*((j&2)?f.y:1.0L-f.y);
        uint add=(uint)(area*w*4294967296.0L+.5L),prev;
        InterlockedAdd(bins[k],add,prev);
        if(prev>0xffffffffu-add)InterlockedAdd(bins[k+1],1);
    }
}
// CPU版と同じ標準偏差0.83セル・半径2セルのガウス分布。格子の外は端で鏡映。
int mirror(int i,int n){return i<0?-1-i:(i<n?i:2*n-1-i);}
double weight(int i){return i==0?.481329986107399L:(abs(i)==1?.23293474068634454L:.02640026625995596L);}
[numthreads(128,1,1)]
void BlurY(uint id:SV_DispatchThreadID){
    int n=(int)a[1];
    if(id>=n*n)return;
    double s=0.0L;
    [unroll]for(int j=-2;j<=2;j++){
        uint k=BIN+9*n*n+2*(mirror((int)id/n+j,n)*n+id%n);
        s+=weight(j)*((double)bins[k]*(1.0L/4294967296.0L)+(double)bins[k+1]);
    }
    dst[FIELD+n*n+id]=s;
}
[numthreads(128,1,1)]
void BlurX(uint id:SV_DispatchThreadID){
    int n=(int)a[1];
    if(id>=n*n)return;
    double s=0.0L;
    [unroll]for(int j=-2;j<=2;j++)
        s+=weight(j)*dst[FIELD+n*n+id/n*n+mirror((int)id%n+j,n)];
    dst[FIELD+id]=-1.55L*s;
}
)CREST";
struct Kernel {
    flow_compute::Solver flow;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11ComputeShader> flight,deposit,launch,rank,compact,create,coverage,blurY,blurX;
    UINT generation=0;
    ComPtr<ID3D11Buffer> buf,bins,result,dest;
    ComPtr<ID3D11UnorderedAccessView> view,binView,destView;
    UINT side=0;
    bool prepare(UINT n) {
        if (device.Get()!=G.d.Get()) {
            const std::vector<uint8_t> text(source,source+sizeof(source)-1);
            auto compile=[&](const char* name,ComPtr<ID3D11ComputeShader>& shader) {
                auto code=loadOrCompile(text,fnv1a(text.data(),text.size()),cacheDir(),name,"cs_5_0");
                return !code.empty() && !bad(G.d->CreateComputeShader(code.data(),code.size(),nullptr,
                                          shader.ReleaseAndGetAddressOf()),"砕波の計算");
            };
            if(!compile("Flight",flight)||!compile("Deposit",deposit)||!compile("Launch",launch)||
               !compile("Rank",rank)||!compile("Compact",compact)||!compile("CreateJets",create)||
               !compile("Coverage",coverage)||!compile("BlurY",blurY)||!compile("BlurX",blurX)) return false;
            device=G.d; side=0;
        }
        if(side==n) return true;
        side=0;
        UINT words=94224+6*n*n;
        auto buffer=[&](UINT count,UINT stride,ComPtr<ID3D11Buffer>& b,ComPtr<ID3D11UnorderedAccessView>& v){
            D3D11_BUFFER_DESC d{};
            d.ByteWidth=count*stride; d.StructureByteStride=stride;
            d.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; d.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
            return !bad(G.d->CreateBuffer(&d,nullptr,b.ReleaseAndGetAddressOf()),"波頭の入力") &&
                   !bad(G.d->CreateUnorderedAccessView(b.Get(),nullptr,v.ReleaseAndGetAddressOf()),"波頭の入出力");
        };
        if(!buffer(words,8,buf,view)||!buffer(9216+11*n*n,4,bins,binView)||
           !buffer(words,8,dest,destView)) return false;
        D3D11_BUFFER_DESC d{};
        d.ByteWidth=(94224+4*n*n+2*n)*8;
        d.Usage=D3D11_USAGE_STAGING; d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        if(bad(G.d->CreateBuffer(&d,nullptr,result.ReleaseAndGetAddressOf()),"砕波の出力"))return false;
        side=n;
        return true;
    }
    bool step(UINT n,int steps,double* h,double* qx,double* qy,const double* bed,double* data) {
        const UINT air=UINT(data[6]), foam=UINT(data[7]), total=air+foam, cells=n*n;
        const double dt=data[2]/steps, ratio=dt/data[3];
        bool reuse=device.Get()==G.d.Get() && side==n && generation && data[14]==double(generation);
        const UINT next=generation==0x7fffffffu?1:generation+1;
        // 初期化・再シーク・別の場面を挟んだ場合はCPUの保存状態から再開。
        UINT sent=UINT(sizeof(flow_compute::Params));
        if(!prepare(n)||!flow.dispatch({n,n,ratio,data[11]*ratio,std::exp(-1.65*dt)},steps,h,qx,qy,bed,reuse,&sent))return false;
        auto c=G.c.Get();
        auto send=[&](UINT first,UINT len){
            if(!len)return;
            D3D11_BOX range{first*8,0,0,(first+len)*8,1,1};
            c->UpdateSubresource(buf.Get(),0,&range,data+first,0,0);
            sent+=len*8;
        };
        send(0,16+(reuse?0:8*air));
        if(!reuse){send(65552,air);send(73744,5*foam);}
        UINT zero[4]={};
        c->ClearUnorderedAccessViewUint(binView.Get(),zero);
        ID3D11UnorderedAccessView* views[]={flow.grid.stateView.Get(),view.Get(),binView.Get(),destView.Get()};
        c->CSSetUnorderedAccessViews(0,4,views,nullptr);
        auto run=[&](ID3D11ComputeShader* shader,UINT count){
            if(count){c->CSSetShader(shader,nullptr,0); c->Dispatch((count+127)/128,1,1);}
        };
        run(flight.Get(),total);
        if(air)run(deposit.Get(),cells);
        run(launch.Get(),cells);
        run(rank.Get(),1);
        run(compact.Get(),total);
        run(create.Get(),cells);
        bool density=data[15]!=0 && total;
        if(density){
            run(coverage.Get(),std::min(4096u,total));
            run(blurY.Get(),cells);
            run(blurX.Get(),cells);
        }
        for(auto& item:views)item=nullptr;
        c->CSSetUnorderedAccessViews(0,4,views,nullptr);
        c->CSSetShader(nullptr,nullptr,0);
        const UINT state=3*cells+2*n;
        // 1回のMapで格子と粒を読み戻す。出力バッファは次回の入力へ回す。
        UINT received=0;
        auto copy=[&](ID3D11Buffer* src,UINT offset,UINT length,UINT start=0) {
            if(!length)return;
            received+=length*8;
            D3D11_BOX box{start*8,0,0,(start+length)*8,1,1};
            c->CopySubresourceRegion(result.Get(),0,offset*8,0,0,src,0,&box);
        };
        copy(flow.grid.state.Get(),0,state);
        // 前回の水塊に1,536個の余裕を持たせ、増加が大きい時だけ残りを読む。
        const UINT limit=std::min(8192u,air+1536u);
        copy(dest.Get(),state,16+8*limit);
        copy(dest.Get(),state+65552,limit,65552);
        copy(dest.Get(),state+73744,5*std::min(4096u,total),73744);
        if(density)copy(dest.Get(),state+94224,cells,94224);
        D3D11_MAPPED_SUBRESOURCE map{};
        if(bad(c->Map(result.Get(),0,D3D11_MAP_READ,0,&map),"砕波の読戻し")) return false;
        auto grid=flow.grid.host.data();
        memcpy(grid,map.pData,state*8);
        auto p=static_cast<const double*>(map.pData)+state;
        memcpy(data,p,7*8);
        UINT active=UINT(data[0])+3*UINT(data[3]), bubbles=UINT(data[1])+UINT(data[6])-UINT(data[2]);
        if(active>8192||bubbles>4096){
            c->Unmap(result.Get(),0);
            g_err="砕波の粒が上限を超えました"; return false;
        }
        if(active>limit) {
            c->Unmap(result.Get(),0);
            copy(dest.Get(),state+16+8*limit,(active-limit)*8,16+8*limit);
            copy(dest.Get(),state+65552+limit,active-limit,65552+limit);
            if(bad(c->Map(result.Get(),0,D3D11_MAP_READ,0,&map),"砕波の追加読戻し"))return false;
            p=static_cast<const double*>(map.pData)+state;
        }
        memcpy(data+16,p+16,active*8*8);
        memcpy(data+65552,p+65552,active*8);
        memcpy(data+73744,p+73744,bubbles*5*8);
        if(density)memcpy(data+94224,p+94224,cells*8);
        c->Unmap(result.Get(),0);
        memcpy(h,grid,cells*8);
        memcpy(qx,grid+cells,(cells+n)*8);
        memcpy(qy,grid+2*cells+n,(cells+n)*8);
        std::swap(buf,dest);std::swap(view,destView);
        generation=next;
        data[7]=sent;data[8]=received;data[10]=1+(active>limit);
        data[9]=reuse?1:0;
        data[14]=generation;
        return true;
    }
};
}
API int hr_crest_particles(int words,int steps,double* h,double* qx,double* qy,const double* bed,double* data) try {
    if(!G.d||!G.c||!G.blend||!curScene()||!h||!qx||!qy||!bed||!data||words<94224||steps<1||steps>65536){
        g_err="砕波の描画初期化か入力が不正です";return 0;
    }
    auto integer=[](double a,int limit){return a>=0 && a<=limit && a==int(a);};
    if(!integer(data[1],256)||data[1]<2||!integer(data[6],8192)||!integer(data[7],4096)
       ||(data[15]!=0 && words<94224+data[1]*data[1])
       ||!(data[2]>0 && data[3]>0 && std::isfinite(data[2]/data[3]))) {
        g_err="砕波の格子か粒数が不正です";return 0;
    }
    static crest_compute::Kernel kernel;
    return kernel.step(int(data[1]),steps,h,qx,qy,bed,data);
} catch(...) {g_err="砕波の作業領域を確保できません";return 0;}
