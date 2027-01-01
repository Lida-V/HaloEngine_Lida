// Copyright (c) 2026 Lida
// GPU上の地面。元の三角形から子をたどる経路を描画と接地で共有する。
namespace ground_gpu {
constexpr UINT reserve=131072, maxQueries=65536, levels=18;
static const char src[]=R"PATCH(
struct V {float3 p,n,sn;float2 uv;float4 c;float ink;float4 w;uint j;};
struct Box {float4 rect; uint stop,first,count,pad;};
struct Mark {float4 center;float4 shape;};
cbuffer Control:register(b0){
 uint nv,nt,limit,extra;
 float radius,spacing;uint marks,boxes;
 float4 bounds;
 Mark sole[64];
}

StructuredBuffer<uint4> root:register(t1);
StructuredBuffer<Box> bvh:register(t2);
RWStructuredBuffer<V> props:register(u0);
RWStructuredBuffer<uint4> tri:register(u1);
RWStructuredBuffer<uint> index:register(u2);
RWStructuredBuffer<uint> stats:register(u3);
RWStructuredBuffer<V> outputV:register(u4);
RWStructuredBuffer<float4> queries:register(u5);
// stats: 頂点数、処理先頭、処理終端、子の終端、間接dispatch(3)、上限超過、材質別追加枚数。
bool cut(float2 a,float2 b){
    float d=length(a-b);
    if(d<=spacing)return false;
    float2 m=(a+b)*.5;
    float r=radius+d*.5;
    if(any(m<bounds.xy-r)||any(m>bounds.zw+r))return false;
    [loop]for(uint j=0;j<marks;j++){
        float2 v=m-sole[j].center.xy;
        float2 w=sole[j].center.zw*(sole[j].shape.x/3);
        if(min(dot(v,v),min(dot(v+w,v+w),dot(v-w,v-w)))<=r*r)return true;
    }
    return false;
}
uint midpoint(uint a,uint b){
    V x=props[a],y=props[b],v=x;
    v.p=.5*(x.p+y.p);v.n=.5*(x.n+y.n);v.sn=.5*(x.sn+y.sn);
    v.uv=.5*(x.uv+y.uv);v.c=.5*(x.c+y.c);v.ink=.5*(x.ink+y.ink);
    uint k;InterlockedAdd(stats[0],1,k);
    if(k>=nv+extra){InterlockedOr(stats[7],1);return a;}
    props[k]=v;
    return k;
}
[numthreads(128,1,1)]
void Split(uint tid:SV_DispatchThreadID){
    uint i=stats[1]+tid;
    if(i>=stats[2])return;
    uint4 t;
    if(i<nt)t=root[i];else t=tri[i];
    uint a=t.x,b=t.y,c=t.z;
    float2 A=props[a].p.xy,B=props[b].p.xy,C=props[c].p.xy;
    uint mode=(cut(A,B)?1:0)|(cut(B,C)?2:0)|(cut(C,A)?4:0);
    uint splits=countbits(mode);
    if(!splits){
        uint addr=t.w&0xfffffff;
        index[addr]=a;index[addr+1]=b;index[addr+2]=c;
        tri[i]=uint4(a,b,c,0);return;
    }
    uint group=t.w>>28;
    uint off,first;
    InterlockedAdd(stats[8+group],splits,off);
    InterlockedAdd(stats[3],splits+1,first);
    if(off+splits>extra||first+splits>=limit){InterlockedOr(stats[7],2);return;}
    uint dest=(group<<28)|(3*(nt+group*extra+off));
    // 同じ辺の両側で同じ条件・同じ中点を使う。親ごとに独立して発行。
    if(mode==2||mode==6){a=t.y;b=t.z;c=t.x;}
    if(mode==4||mode==5){a=t.z;b=t.x;c=t.y;}
    uint d=midpoint(a,b);
    uint e=b,f=c;
    if(splits>=2)e=midpoint(b,c);
    if(splits==3)f=midpoint(c,a);
    tri[i]=uint4(a,b,c,(first<<3)|(splits+1));
    tri[first]=uint4(a,d,f,t.w);
    if(splits==1)tri[first+1]=uint4(d,b,c,dest);
    else if(splits==2){
        tri[first+1]=uint4(d,e,c,dest);
        tri[first+2]=uint4(d,b,e,dest+3);
    }else{
        tri[first+1]=uint4(d,b,e,dest);
        tri[first+2]=uint4(f,e,c,dest+3);
        tri[first+3]=uint4(d,e,f,dest+6);
    }
}
[numthreads(1,1,1)]
void Next(uint tid:SV_DispatchThreadID){
    stats[1]=stats[2];stats[2]=stats[3];
    stats[4]=stats[7]!=0 ? 0 : (stats[3]-stats[1]+127)/128;
}
float depthAt(float2 p){
    float depth=0;
    [loop]for(uint i=0;i<marks;i++){
        Mark m=sole[i];
        float2 d=p-m.center.xy;
        float v=2*dot(d,m.center.zw)/m.shape.x;
        if(abs(v)>=1)continue;
        float u=2*dot(d,float2(m.center.w,-m.center.z))/m.shape.y;
        float t=(v+.24)/.24;
        u/=max(.45,1+.18*v-.30*exp(-t*t));
        depth=max(depth,m.shape.z*(1-smoothstep(.64,1,length(float2(u,v)))));
    }
    return depth;
}
[numthreads(128,1,1)]
void Press(uint i:SV_DispatchThreadID){
    if(i>=stats[0])return;
    V v=props[i];
    float2 p=v.p.xy;
    if(marks>0&&all(p>=bounds.xy-radius)&&all(p<=bounds.zw+radius)){
        float d=depthAt(p);
        v.p.z-=d;v.c.w-=d;
        float2 h=float2(.32*spacing,0);
        float2 grad=float2(depthAt(p+h)-depthAt(p-h),depthAt(p+h.yx)-depthAt(p-h.yx))/(2*h.x);
        v.sn=normalize(v.sn+float3(grad*v.sn.z,0));
        v.n=normalize(v.n+float3(grad*v.n.z,0));
    }
    outputV[i]=v;
}
float3 bary(float2 p,uint3 t){
    float2 a=outputV[t.x].p.xy,b=outputV[t.y].p.xy-a,c=outputV[t.z].p.xy-a;
    float det=b.x*c.y-b.y*c.x;
    if(abs(det)<1e-15)return -1;
    float2 d=p-a;
    float2 uv=float2(d.x*c.y-d.y*c.x,b.x*d.y-b.y*d.x)/det;
    return float3(1-uv.x-uv.y,uv);
}
// 深さ優先順のBVH。矩形外はその部分木の直後へ。分割後は直下の最大4面だけを調べる。
[numthreads(64,1,1)]
void Contact(uint i:SV_DispatchThreadID){
    float2 p=queries[i].xy;
    uint k=0;
    [loop]while(k<boxes){
        Box box=bvh[k];
        if(any(p<box.rect.xy)||any(p>box.rect.zw)){k=box.stop;continue;}
        k++;
        [loop]for(uint j=0;j<box.count;j++){
            uint4 t=tri[box.first+j];
            float3 w=bary(p,t.xyz);
            if(any(w<-.000002))continue;
            [loop]while(t.w){
                float best=-1e20;
                uint4 chosen=0;
                [loop]for(uint r=0;r<(t.w&7);r++){
                    uint4 next=tri[(t.w>>3)+r];
                    float3 q=bary(p,next.xyz);
                    float score=min(q.x,min(q.y,q.z));
                    if(score>best){best=score;chosen=next;w=q;}
                }
                t=chosen;
            }
            float z=dot(w,float3(outputV[t.x].p.z,outputV[t.y].p.z,outputV[t.z].p.z));
            queries[i]=float4(p,z,1);return;
        }
    }
    queries[i]=float4(p,0,0);
}
)PATCH";

struct Group {UINT start,count;};
struct Box {float lo[2],hi[2];UINT stop,first,count,pad;};
struct Control {
    UINT nv,nt,limit,extra;
    float radius,spacing; UINT marks,boxes;
    float bounds[4],sole[64][8];
};
struct State {
    ComPtr<ID3D11ComputeShader> split,next,press,contact;
    ComPtr<ID3D11Buffer> cb,prop,faces,indices,counters,out,query,dispatch,read;
    ComPtr<ID3D11UnorderedAccessView> v[6];
    ComPtr<ID3D11ShaderResourceView> tree,roots;
    Control control{};
    UINT data[24]={};
    std::vector<Group> groups;
    bool init(Mesh& m,Tree& t,UINT* material){
        auto& b=control;
        b.nv=m.nv;b.nt=m.ni/3;b.boxes=UINT(t.n.size());
        b.extra=reserve;b.limit=b.nt+2*reserve;
        if(t.p.size()!=m.nv||t.t.size()!=m.ni||!b.boxes)return false;
        using resident_fx::shader;
        if(!shader(src,"Split",split)||!shader(src,"Next",next)||!shader(src,"Press",press)||
           !shader(src,"Contact",contact))return false;
        std::vector<Box> boxes(b.boxes);
        // 子は連続した深さ優先順。後ろから戻り先を伝播。
        for(int i=int(b.boxes)-1;i>=0;--i){
            auto& n=t.n[i];auto& dst=boxes[i];
            for(int j=0;j<2;j++){dst.lo[j]=float(n.lo[j]);dst.hi[j]=float(n.hi[j]);}
            dst.stop=n.b>0?i+1:boxes[-n.b].stop;
            dst.first=n.a;dst.count=std::max(0,n.b);
        }
        UINT sizes[16]={};
        for(UINT i=0;i<b.nt;i++){if(material[i]>=16)return false;sizes[material[i]]++;}
        UINT offsets[16]={},ids[16]={};
        UINT total=0;
        for(int i=0;i<16;i++)if(sizes[i]){
            ids[i]=UINT(groups.size());offsets[i]=total;
            groups.push_back({total,0});total+=sizes[i]*3;
        }
        std::vector<UINT> input(4*b.nt);
        for(UINT i=0;i<b.nt;i++){
            UINT f=t.order[i],mat=material[f];
            for(int j=0;j<3;j++)input[4*i+j]=t.t[3*f+j];
            input[4*i+3]=(ids[mat]<<28)|offsets[mat];offsets[mat]+=3;
        }
        auto table=[&](UINT stride,UINT count,void* p,ComPtr<ID3D11ShaderResourceView>& dest){
            D3D11_BUFFER_DESC d{};d.ByteWidth=count*stride;d.BindFlags=D3D11_BIND_SHADER_RESOURCE;
            d.StructureByteStride=stride;d.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            D3D11_SUBRESOURCE_DATA init{p};ComPtr<ID3D11Buffer> raw;
            return !bad(G.d->CreateBuffer(&d,&init,&raw),"足跡の探索表")&&
                   !bad(G.d->CreateShaderResourceView(raw.Get(),nullptr,&dest),"地面の参照");
        };
        if(!table(16,b.nt,input.data(),roots)||!table(sizeof(Box),b.boxes,boxes.data(),tree))return false;
        rain_compute::Solver alloc;
        UINT ni=m.ni+UINT(groups.size())*3*reserve;
        if(!alloc.buffer(m.nv+reserve,sizeof(Vtx),prop,v[0])||
           !alloc.buffer(b.limit,16,faces,v[1])||!alloc.buffer(ni,4,indices,v[2])||
           !alloc.buffer(24,4,counters,v[3])||!alloc.buffer(m.nv+reserve,sizeof(Vtx),out,v[4])||
           !alloc.buffer(maxQueries,16,query,v[5]))return false;
        auto make=[](ComPtr<ID3D11Buffer>& buf,UINT bytes,UINT bind,UINT flags=0){
            D3D11_BUFFER_DESC d{};d.ByteWidth=bytes;d.BindFlags=bind;d.MiscFlags=flags;
            if(!bind&&!flags){d.Usage=D3D11_USAGE_STAGING;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;}
            return !bad(G.d->CreateBuffer(&d,nullptr,&buf),"地面の分割");
        };
        if(!make(cb,sizeof(Control),D3D11_BIND_CONSTANT_BUFFER)||
           !make(dispatch,12,0,D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS)||
           !make(read,16*maxQueries,0)||!make(m.trackVB,(m.nv+reserve)*sizeof(Vtx),D3D11_BIND_VERTEX_BUFFER)||
           !make(m.trackIB,ni*4,D3D11_BIND_INDEX_BUFFER))return false;
        copy(prop.Get(),m.vb.Get(),m.nv*sizeof(Vtx));
        return true;
    }
    static void copy(ID3D11Buffer* dest,ID3D11Buffer* from,UINT bytes,UINT start=0){
        D3D11_BOX box{start,0,0,start+bytes,1,1};
        G.c->CopySubresourceRegion(dest,0,0,0,0,from,0,&box);
    }
    void bind(){
        auto c=G.c.Get();
        ID3D11UnorderedAccessView* views[6];for(int i=0;i<6;i++)views[i]=v[i].Get();
        c->CSSetUnorderedAccessViews(0,6,views,nullptr);
        ID3D11ShaderResourceView* tabs[]={roots.Get(),tree.Get()};
        c->CSSetShaderResources(1,2,tabs);
        c->CSSetConstantBuffers(0,1,cb.GetAddressOf());
    }
    void unbind(){
        resident_fx::clear();
        ID3D11ShaderResourceView* none[2]={};G.c->CSSetShaderResources(1,2,none);
        ID3D11Buffer* off=nullptr;G.c->CSSetConstantBuffers(0,1,&off);
        G.c->CSSetShader(nullptr,nullptr,0);
    }
    bool sync(ID3D11Buffer* src,UINT bytes,void* dst){
        copy(read.Get(),src,bytes);
        D3D11_MAPPED_SUBRESOURCE map{};
        if(bad(G.c->Map(read.Get(),0,D3D11_MAP_READ,0,&map),"足跡の確認"))return false;
        memcpy(dst,map.pData,bytes);G.c->Unmap(read.Get(),0);
        return true;
    }
    bool update(Mesh& m,bool rebuild){
        auto c=G.c.Get();
        c->UpdateSubresource(cb.Get(),0,nullptr,&control,0,0);
        if(rebuild){
            memset(data,0,sizeof(data));
            data[0]=m.nv;data[2]=data[3]=m.ni/3;data[5]=data[6]=1;
            c->UpdateSubresource(counters.Get(),0,nullptr,data,0,0);
            bind();
            resident_fx::run(split.Get(),data[2]);
            for(UINT i=1;i<=levels;i++){
                resident_fx::run(next.Get(),1,1);
                if(i==levels)break;
                ID3D11UnorderedAccessView* nullView=nullptr;
                c->CSSetUnorderedAccessViews(3,1,&nullView,nullptr);
                copy(dispatch.Get(),counters.Get(),12,16);
                c->CSSetUnorderedAccessViews(3,1,v[3].GetAddressOf(),nullptr);
                c->CSSetShader(split.Get(),nullptr,0);
                c->DispatchIndirect(dispatch.Get(),0);
            }
            unbind();
            if(!sync(counters.Get(),sizeof(data),data)||data[7]||data[4]){
                g_err="GPUの足跡分割範囲を超えました";return false;
            }
            copy(m.trackIB.Get(),indices.Get(),m.ni*4);
            for(UINT i=0;i<groups.size();i++){
                UINT start=m.ni+i*3*reserve;
                groups[i].count=data[8+i]*3;
                if(groups[i].count){
                    D3D11_BOX box{4*start,0,0,4*(start+groups[i].count),1,1};
                    c->CopySubresourceRegion(m.trackIB.Get(),0,start*4,0,0,indices.Get(),0,&box);
                }
            }
        }
        bind();resident_fx::run(press.Get(),data[0]);unbind();
        copy(m.trackVB.Get(),out.Get(),data[0]*sizeof(Vtx));
        return true;
    }
};
}
API int hr_split_ground(int id,Tree* tree,UINT* mat,int rebuild,int n,float* info,UINT* result) try {
    auto s=curScene();if(!s||id<0||id>=int(s->mesh.size())||n<0||n>64||!result)return 0;
    auto& m=s->mesh[id];
    s->shadowValid=false;
    if(!n&&!rebuild){m.trackActive=false;return 1;}
    if(!info)return 0;
    if(!m.split){
        auto patch=std::make_shared<ground_gpu::State>();
        if(!tree||!mat||!patch->init(m,*tree,mat))return 0;
        m.split=patch;rebuild=1;
    }
    auto& patch=*m.split;
    auto& c=patch.control;
    c.radius=info[0];c.spacing=info[1];c.marks=n;
    memcpy(c.bounds,info+2,16);memcpy(c.sole,info+6,32*n);
    m.trackActive=false;
    if(!patch.update(m,rebuild!=0))return 0;
    m.trackActive=n>0;
    m.trackDraw.clear();
    UINT count=m.ni/3;
    for(UINT i=0;i<patch.groups.size();i++){
        auto group=patch.groups[i];
        if(group.count)m.trackDraw.push_back({group.start,m.ni+3*i*ground_gpu::reserve,group.count});
        count+=group.count/3;
    }
    result[0]=patch.data[0];result[1]=count;
    return 1;
} catch(...){g_err="地面の分割を開始できません";return 0;}
// 数点だけなら、GPUの全作業の完了を待つよりも足元の一経路を再現する方が軽い。
// 元のBVHを一度引き、Splitと同じ辺判定・対角線・頂点変位で葉の高さを補間する。
namespace ground_gpu {
struct LocalFace {
    struct P{ float x,y,z; };
    int n;
    const float* cfg;
    static P mid(P a,P b){return {(a.x+b.x)*.5f,(a.y+b.y)*.5f,(a.z+b.z)*.5f};}
    bool cut(P a,P b)const{
        float x=a.x-b.x,y=a.y-b.y,d=sqrtf(x*x+y*y);
        if(d<=cfg[1])return false;
        P m=mid(a,b);
        float r=cfg[0]+.5f*d;
        if(m.x<cfg[2]-r||m.y<cfg[3]-r||m.x>cfg[4]+r||m.y>cfg[5]+r)return false;
        for(int i=0;i<n;i++){
            auto s=cfg+6+i*8;
            float u=m.x-s[0],v=m.y-s[1],dx=s[2]*(s[4]/3),dy=s[3]*(s[4]/3);
            if(u*u+v*v<=r*r||(u+dx)*(u+dx)+(v+dy)*(v+dy)<=r*r||
               (u-dx)*(u-dx)+(v-dy)*(v-dy)<=r*r)return true;
        }
        return false;
    }
    float z(P p)const{
        float h=0;
        for(int i=0;i<n;i++){
            auto s=cfg+6+i*8;
            float x=p.x-s[0],y=p.y-s[1],v=2*(x*s[2]+y*s[3])/s[4];
            if(fabsf(v)>=1)continue;
            float t=(v+.24f)/.24f;
            float u=2*(x*s[3]-y*s[2])/s[5]/std::max(.45f,1+.18f*v-.30f*expf(-t*t));
            float a=std::clamp((sqrtf(u*u+v*v)-.64f)/.36f,0.f,1.f);
            h=std::max(h,s[6]*(1-a*a*(3-2*a)));
        }
        return p.z-h;
    }
    struct Tri{P a,b,c;};
    static P weights(P p,Tri t){
        float x=p.x-t.a.x,y=p.y-t.a.y,b=t.b.x-t.a.x,c=t.c.x-t.a.x;
        float d=t.b.y-t.a.y,e=t.c.y-t.a.y,det=b*e-c*d;
        if(fabsf(det)<1e-15f)return {-1,-1,-1};
        float u=(x*e-y*c)/det,v=(b*y-d*x)/det;
        return {1-u-v,u,v};
    }
    bool sample(P p,Tri t,double& out)const{
        for(UINT k=0;k<levels;k++){
            P a=t.a,b=t.b,c=t.c;
            int mode=int(cut(a,b))+2*int(cut(b,c))+4*int(cut(c,a));
            if(!mode){
                P w=weights(p,t);
                if(std::min({w.x,w.y,w.z})<-.001f)return false;
                out=w.x*z(a)+w.y*z(b)+w.z*z(c);return true;
            }
            if(mode==2||mode==6){a=t.b;b=t.c;c=t.a;}
            if(mode==4||mode==5){a=t.c;b=t.a;c=t.b;}
            P d=mid(a,b),e=mid(b,c),f=mid(c,a);
            Tri children[4]={{a,d,c},{d,b,c},{d,b,e},{}};
            int count=2;
            if(mode==7){
                children[0]={a,d,f};children[1]={d,b,e};children[2]={f,e,c};children[3]={d,e,f};count=4;
            }else if(mode==3||mode==5||mode==6){children[1]={d,e,c};count=3;}
            float best=-1e20f;
            for(int j=0;j<count;j++){
                P w=weights(p,children[j]);float s=std::min({w.x,w.y,w.z});
                if(s>best){best=s;t=children[j];}
            }
        }
        return false;
    }
};
}
API int ht_ground_few(Tree* tree,int n,const float* cfg,int count,const double* xy,double* out){
    if(!tree||!cfg||!xy||!out||count<1||count>16||n<0||n>64)return 0;
    double origins[48],directions[48]={},dist[16];int face[16];
    for(int i=0;i<count;i++){
        origins[3*i]=xy[2*i];origins[3*i+1]=xy[2*i+1];origins[3*i+2]=1000;
        directions[3*i+2]=-1;
    }
    ht_ray(tree,count,origins,directions,1e6,dist,face);
    using F=ground_gpu::LocalFace;
    F local{n,cfg};
    for(int i=0;i<count;i++){
        if(face[i]<0)return 0;
        if(!n){out[i]=1000-dist[i];continue;}
        auto point=[&](int j){auto v=tree->p[tree->t[3*face[i]+j]];return F::P{float(v.x),float(v.y),float(v.z)};};
        if(!local.sample({float(xy[2*i]),float(xy[2*i+1]),0},{point(0),point(1),point(2)},out[i]))return 0;
    }
    return 1;
}
API int hr_ground_contacts(int id,int n,float* data){
    auto s=curScene();if(!s||id<0||id>=int(s->mesh.size())||n<1||n>int(ground_gpu::maxQueries)||!data)return 0;
    auto& m=s->mesh[id];if(!m.split||(!m.trackActive&&m.split->control.marks))return 0;
    auto& patch=*m.split;
    D3D11_BOX box{0,0,0,16*UINT(n),1,1};
    G.c->UpdateSubresource(patch.query.Get(),0,&box,data,0,0);
    patch.bind();resident_fx::run(patch.contact.Get(),n,64);patch.unbind();
    return patch.sync(patch.query.Get(),16*n,data);
}
