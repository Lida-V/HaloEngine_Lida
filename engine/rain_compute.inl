// Copyright (c) 2026 Lida
// 粒ごとの衝突。先頭16語は halo/world/rain_compute.py で設定する。
namespace rain_compute {
static const char source[] = R"RAIN(
RWStructuredBuffer<double> a : register(u0);
RWStructuredBuffer<double> result : register(u1);
RWStructuredBuffer<uint> bins : register(u2);
RWStructuredBuffer<double2> water : register(u3);
static const uint grid=16+8*4096;
static const uint limit=512;

// SM5.0 の倍精度乗算・加算だけで逆数と平方根を補正。
double reciprocal(double x) {
    precise double r = (double)(1.0f/(float)x);
    r += r*(1.0L-r*x);
    r += r*(1.0L-r*x);
    return r;
}
double root(double x) {
    if (x<=0.0L) return 0.0L;
    precise double y = (double)rsqrt((float)x);
    y *= 1.5L-0.5L*x*y*y;
    y *= 1.5L-0.5L*x*y*y;
    return y*x;
}
uint cell(double x, uint n) {
    precise double t=max(0.0L,x)*(double)n;
    uint i=(uint)t;
    if ((double)i>t) i--;
    return min(i,n-1);
}
double3 vertex(uint p) {
    return double3(a[p],a[p+1],a[p+2]);
}

// 髪・布は休止時に近かった64面ずつ、今の姿勢で包囲矩形を作り直す。
// 面を頂点に展開して転送せず、頂点xyzと前の高さ、面の3番号と種類を各16バイトで参照。
uint4 packed(uint p) {
    uint lo, hi, z, w;
    asuint(a[p],lo,hi);
    asuint(a[p+1],z,w);
    return uint4(lo,hi,z,w);
}
float4 pointAt(uint first,uint i) {
    return asfloat(packed(first+2*i));
}
float2 uvAt(uint base,uint i) {
    uint x,y;
    asuint(a[base+i],x,y);
    return asfloat(uint2(x,y));
}
bool blocksRain(uint base, uint vertices, uint4 face, double u, double v) {
    uint layer=face.w>>8;
    if(!layer) return true;
    uint4 meta=packed(base+vertices+1+2*(layer-1));
    precise float2 origin=uvAt(base,face.x);
    precise double2 uv=origin+u*(uvAt(base,face.y)-origin)+v*(uvAt(base,face.z)-origin);
    uint2 texel=(uint2)(frac((float2)uv)*meta.xy)%meta.xy;
    uint bit=texel.x+texel.y*meta.x;
    uint lo,hi;
    asuint(a[base+meta.z+(bit>>6)],lo,hi);
    return (((bit&32) ? hi : lo) & (1u<<(bit&31)))!=0;
}
groupshared float4 bounds[64];
[numthreads(64,1,1)]
void RainBoxes(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint n=(uint)a[14], info=(uint)a[15], first=info+5, start=first+2*(uint)a[info];
    uint4 face=packed(start+2*min(id.x,n-1));
    float2 u=pointAt(first,face.x).xy, v=pointAt(first,face.y).xy, w=pointAt(first,face.z).xy;
    bounds[lane]=float4(min(u,min(v,w)),max(u,max(v,w)));
    [unroll] for(uint k=32;k>0;k>>=1) {
        GroupMemoryBarrierWithGroupSync();
        if(lane<k)
            bounds[lane]=float4(min(bounds[lane].xy,bounds[lane+k].xy),max(bounds[lane].zw,bounds[lane+k].zw));
    }
    if(lane==0) {
        uint q=start+2*n+4*(id.x/64);
        a[q]=bounds[0].x; a[q+1]=bounds[0].y;
        a[q+2]=bounds[0].z; a[q+3]=bounds[0].w;
    }
}

// 配置物の局所空間で上からの光線と三角形を交差させる。ht_ray と同じ許容値。
double movingHeight(double2 xy, uint obj, double z0) {
    uint first=(uint)a[obj+9], count=(uint)a[obj+10];
    precise double best=1.e9L;
    [loop] for(uint k=0;k<count;k++) {
        uint p=first+9*k;
        precise double3 A=vertex(p), B=vertex(p+3)-A, C=vertex(p+6)-A;
        precise double det=B.x*C.y-B.y*C.x;
        if(abs(det)<1.e-16L) continue;
        precise double3 D=double3(xy,z0)-A;
        precise double inv=reciprocal(det);
        precise double u=(D.x*C.y-D.y*C.x)*inv;
        if(u< -1.e-9L || u>1.000000001L) continue;
        precise double3 Q=double3(D.y*B.z-D.z*B.y,D.z*B.x-D.x*B.z,D.x*B.y-D.y*B.x);
        precise double v=-Q.z*inv;
        if(v< -1.e-9L || u+v>1.000000001L) continue;
        precise double d=(C.x*Q.x+C.y*Q.y+C.z*Q.z)*inv;
        if(d>1.e-9L && d<best) best=d;
    }
    return z0-best;
}

[numthreads(64,1,1)]
void RainStep(uint3 id : SV_DispatchThreadID) {
    uint count=(uint)a[0];
    if(id.x>=count) return;
    uint p=16+id.x*8;
    bool spray=id.x>=(uint)a[1];
    precise double dt=a[5], r=a[p+3];
    precise double3 pos=vertex(p), vel=vertex(p+4);
    if(spray) {
        pos+=vel*dt; pos.z-=a[7]; vel.z-=a[6];
    } else {
        vel.z=max(-9.0L,vel.z-a[6]); pos.z+=vel.z*dt;
    }
    precise double ceiling=spray ? 1.e20L : pos.z-vel.z*dt-r;
    precise double2 xy=pos.xy-double2(a[2],a[3]);
    precise double2 uv=xy*reciprocal(a[4]);
    uint n=(uint)a[8], m=(uint)a[9], kind=0;
    uint idx=cell(uv.y,n)*n+cell(uv.x,n);
    precise double top=a[grid+idx]+a[grid+n*n+idx];
    if(m>0) {
        double roof=a[grid+2*n*n+cell(uv.y,m)*m+cell(uv.x,m)];
        if(roof>top) { top=roof; kind=1; }
    }
    [loop] for(uint i=0;i<(uint)a[10];i++) {
        uint obj=(uint)a[11]+11*i;
        precise double2 d=pos.xy-vertex(obj).xy;
        precise double z=a[obj+2], k=a[obj+3], c=a[obj+4], s=a[obj+5], z0=a[obj+7];
        if(any(abs(d)>a[obj+6]) || top>=z+k*z0) continue;
        precise double2 local=double2(d.x*c+d.y*s,d.y*c-d.x*s)*reciprocal(k);
        precise double h=z+k*movingHeight(local,obj,z0);
        if(h>top && h<=ceiling+a[obj+8]+0.00001L) { top=h; kind=2; }
    }
    [loop] for(uint j=0;j<(uint)a[12];j++) {
        uint q=(uint)a[13]+9*j;
        precise double3 u=vertex(q), b=vertex(q+3), d=b-u;
        precise double radius=a[q+6];
        if(any(pos.xy<min(u.xy,b.xy)-radius) || any(pos.xy>max(u.xy,b.xy)+radius)) continue;
        precise double2 f=pos.xy-u.xy;
        precise double horiz=d.x*d.x+d.y*d.y;
        precise double k=d.z>0.0L ? 1.0L : 0.0L;
        if(horiz>=1.e-15L) {
            precise double inv=reciprocal(horiz), cross2=f.x*d.y-f.y*d.x;
            precise double rr=radius*radius-cross2*cross2*inv;
            k=(f.x*d.x+f.y*d.y)*inv+d.z*root(rr*reciprocal(horiz*(horiz+d.z*d.z)));
            k=min(1.0L,max(0.0L,k));
        }
        f-=k*d.xy;
        precise double h2=radius*radius-f.x*f.x-f.y*f.y;
        if(h2<0.0L) continue;
        precise double h=u.z+k*d.z+root(h2);
        if(h>top && h<=ceiling+a[q+7]+0.00001L) { top=h; kind=(uint)a[q+8]; }
    }
    uint faces=(uint)a[14], info=(uint)a[15], first=info+5, start=first+2*(uint)a[info];
    if(pos.x<a[info+1] || pos.y<a[info+2] || pos.x>a[info+3] || pos.y>a[info+4]) faces=0;
    [loop] for(uint block=0;block<faces;block+=64) {
        uint q=start+2*faces+4*(block/64);
        if(pos.x<a[q] || pos.y<a[q+1] || pos.x>a[q+2] || pos.y>a[q+3]) continue;
        [loop] for(uint t=block;t<min(block+64,faces);t++) {
            uint4 face=packed(start+2*t);
            float4 A=pointAt(first,face.x), V=pointAt(first,face.y), W=pointAt(first,face.z);
            precise float3 B=V.xyz-A.xyz, C=W.xyz-A.xyz;
            precise float det=B.x*C.y-B.y*C.x;
            if(abs(det)<=1.e-12L) continue;
            precise double inv=reciprocal(det);
            precise double2 D=pos.xy-A.xy;
            precise double u=(D.x*C.y-D.y*C.x)*inv, v=(B.x*D.y-B.y*D.x)*inv;
            if(u<0.0L || v<0.0L || u+v>1.0L) continue;
            precise double h=A.z+u*B.z+v*C.z;
            float rise=max(0.0f,max(A.z-A.w,max(V.z-V.w,W.z-W.w)));
            if(h>top && h<=ceiling+rise+0.00001L) {
                uint masks=start+2*faces+4*((faces+63)/64);
                if(blocksRain(masks,(uint)a[info],face,u,v)) { top=h; kind=face.w&255; }
            }
        }
    }
    if(dt==0.0L) { result[id.x]=top; return; }
    bool outside=spray && (any(xy<0.0L) || any(xy>=a[4]));
    bool hit=outside || pos.z-r<=top;
    uint dst=1+5*id.x;
    result[dst]=pos.z;
    result[dst+1]=vel.z;
    result[dst+2]=spray ? pos.x : top;
    result[dst+3]=spray ? pos.y : 0.0L;
    result[dst+4]=(double)(idx*16+kind*2+(hit ? 1 : 0));
    if(hit && !spray) {
        uint category=kind;
        if(!kind) {
            uint lo, hi;
            asuint(a[grid+2*n*n+m*m+idx/64],lo,hi);
            bool lake=(((idx&32) ? hi : lo) & (1u<<(idx&31)))!=0;
            category=(lake || a[grid+n*n+idx]>0.0001L) ? 7 : 0;
            InterlockedAdd(bins[9+idx],1);
            precise double volume=4.1887902047863905L*(r*r*r);
            result[dst+3]=volume;
        }
        InterlockedAdd(bins[category],1);
    }
}

// 同じセルの体積は粒番号の昇順。加算順が変わる浮動小数点の並列更新はしない。
[numthreads(128,1,1)]
void RainImpact(uint3 id : SV_DispatchThreadID) {
    uint n=(uint)a[8], idx=id.x, rain=(uint)a[1];
    if(idx>=n*n) return;
    if(idx==0) {
        precise double sum=0.0L;
        [loop] for(uint k=0;k<rain;k++) sum+=result[4+5*k];
        result[0]=sum;
    }
    precise double h=a[grid+n*n+idx], push=0.0L;
    if(bins[9+idx]) {
        precise double dx=a[4]*reciprocal((double)n), invArea=reciprocal(dx*dx);
        [loop] for(uint i=0;i<rain;i++) {
            if((uint)result[5+5*i]!=idx*16+1) continue;
            h+=result[4+5*i]*invArea;
            push+=a[16+8*i+3]*0.16L;
        }
    }
    water[idx]=double2(h,min(push,h*0.12L));
}

// X右、X左、Y上、Y下の順で水を隣へ押す。上限が12%なので乾湿は途中で反転しない。
double outward(uint i,uint j) {
    double2 v=water[i], w=water[j];
    return v.x>0.0L && w.x>0.0L ? v.y-w.y : 0.0L;
}
[numthreads(128,1,1)]
void RainSpread(uint3 id : SV_DispatchThreadID) {
    uint n=(uint)a[8], i=id.x;
    if(i>=n*n) return;
    uint x=i%n;
    precise double h=water[i].x;
    if(x+1<n) h-=outward(i,i+1);
    if(x>0) h+=outward(i-1,i);
    if(i+n<n*n) h-=outward(i,i+n);
    if(i>=n) h+=outward(i-n,i);
    if(h==a[grid+n*n+i]) return;
    a[grid+n*n+i]=h;
    uint k;
    InterlockedAdd(bins[8],1,k);
    if(k<limit) {
        uint p=1+5*(uint)a[0]+2*k;
        result[p]=(double)i; result[p+1]=h;
    }
}
)RAIN";

constexpr UINT grid=16+8*4096, limit=512;
struct Solver {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11ComputeShader> step, boxes, impact, spread;
    ComPtr<ID3D11Buffer> data, readback, result, bins, water;
    ComPtr<ID3D11UnorderedAccessView> view, resultView, binView, waterView;
    UINT capacity=0;
    int serial=0, pending=0, side=0, total=0, previousWords=0;

    bool cached(int ticket,int words) const {
        return ticket>0 && ticket==serial && words==previousWords && device.Get()==G.d.Get();
    }

    bool buffer(UINT length,UINT stride,ComPtr<ID3D11Buffer>& dst,ComPtr<ID3D11UnorderedAccessView>& uav) {
        D3D11_BUFFER_DESC b{};
        b.ByteWidth=length*stride;
        b.StructureByteStride=stride; b.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
        b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        return !bad(G.d->CreateBuffer(&b,nullptr,dst.ReleaseAndGetAddressOf()),"雨と衝突面") &&
               !bad(G.d->CreateUnorderedAccessView(dst.Get(),nullptr,uav.ReleaseAndGetAddressOf()),"雨の入出力");
    }

    bool init() {
        if (device.Get()==G.d.Get()) return true;
        D3D11_FEATURE_DATA_DOUBLES caps{};
        if (FAILED(G.d->CheckFeatureSupport(D3D11_FEATURE_DOUBLES,&caps,sizeof(caps))) ||
            !caps.DoublePrecisionFloatShaderOps) {
            g_err="雨のGPU計算には倍精度対応が必要です"; return false;
        }
        const std::vector<uint8_t> text(source,source+sizeof(source)-1);
        const uint64_t hash=fnv1a(text.data(),text.size());
        auto compile=[&](const char* name, ComPtr<ID3D11ComputeShader>& dest) {
            auto blob=loadOrCompile(text,hash,cacheDir(),name,"cs_5_0");
            return !blob.empty() && !bad(G.d->CreateComputeShader(blob.data(),blob.size(),nullptr,
                                        dest.ReleaseAndGetAddressOf()),"雨の衝突シェーダー");
        };
        if (!compile("RainStep",step) || !compile("RainBoxes",boxes) ||
            !compile("RainImpact",impact) || !compile("RainSpread",spread)) return false;
        if (!buffer(1+4096*5+2*limit,8,result,resultView) ||
            !buffer(9+256*256,4,bins,binView) || !buffer(256*256,16,water,waterView)) return false;
        D3D11_BUFFER_DESC b{};
        b.ByteWidth=256*256*sizeof(double);
        b.Usage=D3D11_USAGE_STAGING; b.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        if (bad(G.d->CreateBuffer(&b,nullptr,readback.ReleaseAndGetAddressOf()),"雨の読み出し領域")) return false;
        capacity=previousWords=0;
        device=G.d;
        return true;
    }

    bool dispatch(UINT count, UINT faces, double* particles,UINT* stats) {
        auto c=G.c.Get();
        ID3D11UnorderedAccessView* views[]={view.Get(),resultView.Get(),binView.Get(),waterView.Get()};
        const UINT zero[4]={};
        if(stats) c->ClearUnorderedAccessViewUint(binView.Get(),zero);
        c->CSSetUnorderedAccessViews(0,4,views,nullptr);
        if (faces) {
            c->CSSetShader(boxes.Get(),nullptr,0);
            c->Dispatch((faces+63)/64,1,1);
        }
        c->CSSetShader(step.Get(),nullptr,0);
        c->Dispatch((count+63)/64,1,1);
        const UINT cells=side*side;
        if(stats) {
            c->CSSetShader(impact.Get(),nullptr,0);
            c->Dispatch((cells+127)/128,1,1);
            c->CSSetShader(spread.Get(),nullptr,0);
            c->Dispatch((cells+127)/128,1,1);
        }
        ID3D11UnorderedAccessView* empty[4]={};
        c->CSSetUnorderedAccessViews(0,4,empty,nullptr);
        c->CSSetShader(nullptr,nullptr,0);
        const UINT bytes=stats ? (1+5*count+2*limit)*8 : count*8;
        D3D11_BOX output{0,0,0,bytes,1,1};
        c->CopySubresourceRegion(readback.Get(),0,0,0,0,result.Get(),0,&output);
        if(stats) {
            D3D11_BOX counters{0,0,0,9*4,1,1};
            c->CopySubresourceRegion(readback.Get(),0,bytes,0,0,bins.Get(),0,&counters);
            stats[10]=bytes+9*4;
        }
        D3D11_MAPPED_SUBRESOURCE map{};
        if (bad(c->Map(readback.Get(),0,D3D11_MAP_READ,0,&map),"雨の読み出し")) return false;
        const auto* src=static_cast<const double*>(map.pData);
        memcpy(particles,src,stats ? (1+5*count)*8 : bytes);
        double* depth=stats ? particles+grid-16+cells : nullptr;
        if(stats) {
            memcpy(stats,static_cast<const uint8_t*>(map.pData)+bytes,9*4);
            if(stats[8]<=limit) {
                const double* updates=src+1+5*count;
                for(UINT k=0;k<stats[8];k++) {
                    const double index=updates[2*k];
                    if(index>=0 && index<cells) depth[UINT(index)]=updates[2*k+1];
                }
            }
        }
        c->Unmap(readback.Get(),0);
        // 全面に同時着弾した場合だけ、疎な差分の代わりに水深を全て読み戻す。
        if(stats && stats[8]>limit) {
            D3D11_BOX levels{(grid+cells)*8,0,0,(grid+2*cells)*8,1,1};
            c->CopySubresourceRegion(readback.Get(),0,0,0,0,data.Get(),0,&levels);
            if (bad(c->Map(readback.Get(),0,D3D11_MAP_READ,0,&map),"着水後の水深")) return false;
            memcpy(depth,map.pData,cells*8);
            stats[10]+=cells*8;
            c->Unmap(readback.Get(),0);
        }
        return true;
    }

    int advance(UINT count, UINT faces, UINT words, double* io,int ticket,UINT* stats) {
        pending=0;
        if (!init()) return 0;
        UINT bytes=words*sizeof(double);
        if (capacity<bytes) {
            capacity=previousWords=0;
            UINT size=(bytes+65535u)&~65535u;
            if(!buffer(size/8,8,data,view)) return 0;
            capacity=size;
        }
        side=int(io[8]); total=int(count);
        const bool reuse=cached(ticket,words);
        previousWords=0;
        stats[9]=0; stats[11]=reuse;
        auto upload=[&](UINT begin,UINT end) {
            if(begin>=end) return;
            D3D11_BOX input{begin*8,0,0,end*8,1,1};
            G.c->UpdateSubresource(data.Get(),0,&input,io+begin,0,0);
            stats[9]+=(end-begin)*8;
        };
        upload(0,16+8*count);
        if(reuse) {
            UINT info=UINT(io[15]);
            upload(grid,grid+2*side*side);
            upload(UINT(io[11]),UINT(io[13])+9*UINT(io[12]));
            upload(info,info+5+2*UINT(io[info]));
        } else upload(grid,words);
        if (!dispatch(count,faces,io+16,stats)) return 0;
        previousWords=words;
        serial=serial>=0x7fffffff ? 1 : serial+1;
        pending=serial;
        return serial;
    }

    bool heights(int ticket,int count,int n,double* particles,const double* h) {
        if (!ticket || ticket!=pending || device.Get()!=G.d.Get() || !G.c || !curScene() ||
            count<1 || count>total || n!=side || !particles) {
            g_err="雨の再生成に使う衝突面と測定点を確認してください"; return false;
        }
        pending=0;
        // 直前と同じ時刻。着水後の水深と乱数で選んだ測定点だけを更新。
        auto write=[&](UINT first,UINT length,const double* values) {
            D3D11_BOX box{first*8,0,0,(first+length)*8,1,1};
            G.c->UpdateSubresource(data.Get(),0,&box,values,0,0);
        };
        const double zero[3]={};
        write(1,1,zero);   // 飛沫と同じく、天井の制限なし
        write(5,3,zero);   // 時間と重力を進めない
        write(16,8*count,particles);
        if(h) write(grid+n*n,n*n,h);
        return dispatch(count,0,particles,nullptr);
    }
};
static Solver solver;
} // namespace rain_compute

API int hr_rain_step(int words,double* io,int ticket,UINT* stats) try {
    if (!G.d || !G.c || !G.blend || !curScene()) {
        g_err="雨のGPU計算には描画の初期化が必要です"; return 0;
    }
    auto integer=[](double n, int limit) { return n>=0 && n<=limit && n==int(n); };
    if (!io || !stats || words<int(rain_compute::grid) || words>(1<<24) || !integer(io[0],4096) || io[0]<1 ||
        !integer(io[1],4096) || io[1]>io[0] || !integer(io[8],256) || io[8]<1 ||
        !integer(io[9],768) || !integer(io[10],words/11) || !integer(io[12],words/9) ||
        !integer(io[14],65535*64) || !(io[4]>0.0) || !std::isfinite(io[4])) {
        g_err="雨のGPU計算条件が範囲外です"; return 0;
    }
    const int n=int(io[8]), m=int(io[9]), count=int(io[0]), faces=int(io[14]);
    int cursor=rain_compute::grid+2*n*n+m*m+(n*n+63)/64;
    if (io[11]!=cursor || io[13]!=cursor+11*io[10] ||
        (cursor+=11*int(io[10])+9*int(io[12]))>words) {
        g_err="雨の衝突面の位置が不正です"; return 0;
    }
    for (int i=0;i<int(io[10]);i++) {
        const double* obj=io+int(io[11])+11*i;
        if (obj[9]!=cursor || !integer(obj[10],(words-cursor)/9)) {
            g_err="雨の配置物の面数が不正です"; return 0;
        }
        cursor+=9*int(obj[10]);
    }
    if (io[15]!=cursor || cursor+5>words || !integer(io[cursor],words/2) ||
        cursor+5+2*int(io[cursor])+2*faces+4*((faces+63)/64)>words) {
        g_err="雨の人物の面数が不正です"; return 0;
    }
    const int vertices=int(io[cursor]), triangles=cursor+5+2*vertices;
    const int masks=triangles+2*faces+4*((faces+63)/64);
    int layers=0;
    if(masks<words) {
        if(masks+vertices>=words || !integer(io[masks+vertices],faces) || io[masks+vertices]<1) {
            g_err="雨の透過画像の枚数が不正です"; return 0;
        }
        layers=int(io[masks+vertices]);
        int off=vertices+1+2*layers;
        if(off>words-masks) { g_err="雨の透過画像の表が不足しています"; return 0; }
        for(int i=0;i<layers;i++) {
            uint32_t meta[4];
            memcpy(meta,io+masks+vertices+1+2*i,sizeof(meta));
            uint64_t pixels=uint64_t(meta[0])*meta[1];
            if(!pixels || pixels>uint64_t(words-masks-off)*64 || meta[2]!=uint32_t(off)) {
                g_err="雨の透過画像の範囲が不正です"; return 0;
            }
            off+=int((pixels+63)/64);
        }
        if(masks+off!=words) { g_err="雨の透過画像の長さが不正です"; return 0; }
    }
    if(!rain_compute::solver.cached(ticket,words)) for(int i=0;i<faces;i++) {
        uint32_t t[4];
        memcpy(t,io+triangles+2*i,sizeof(t));
        if(t[0]>=UINT(vertices) || t[1]>=UINT(vertices) || t[2]>=UINT(vertices) ||
           (t[3]&255)>6 || (t[3]>>8)>UINT(layers)) { g_err="雨の人物の面番号が不正です"; return 0; }
    }
    return rain_compute::solver.advance(count,faces,words,io,ticket,stats);
} catch (...) {
    g_err="雨のGPU作業領域を確保できません"; return 0;
}

API int hr_rain_heights(int ticket,int count,int n,double* particles,const double* h) {
    return rain_compute::solver.heights(ticket,count,n,particles,h);
}
