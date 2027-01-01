// Copyright (c) 2026 Lida
// 分割時に頂点ごとの足跡寄与と隣接する辺を登録。以降は64歩の残存率だけで復元する。
struct GroundPatch {
    ComPtr<ID3D11Buffer> vertex,records,weights;
    ComPtr<ID3D11UnorderedAccessView> vertices,rows;
    ComPtr<ID3D11ComputeShader> move,normal;
    UINT count=0;
    bool setup(Mesh& mesh,UINT size,UINT* table){
        static const char src[]=R"SOLE(
struct Vertex {float3 p,n,sn;float2 uv;float4 c;float ink;float4 w;uint j;};
RWStructuredBuffer<Vertex> v:register(u0);
RWStructuredBuffer<uint> row:register(u1);
cbuffer Weights:register(b0){float4 fade[16];}
[numthreads(128,1,1)]
void Move(uint i:SV_DispatchThreadID){
    if(i>=row[0])return;
    uint k=1+i*6,id=row[k];
    float shift=0;
    [loop]for(uint j=row[k+3];j<row[k+4];j+=2){
        uint stepId=row[j];
        shift=max(shift,asfloat(row[j+1])*fade[stepId/4][stepId%4]);
    }
    v[id].p.z=asfloat(row[k+1])-shift;
    v[id].c.w=asfloat(row[k+2])-shift;
}
[numthreads(128,1,1)]
void Normals(uint i:SV_DispatchThreadID){
    if(i>=row[0])return;
    uint k=1+i*6,id=row[k];
    float3 p=v[id].p,n=0;
    [loop]for(uint j=row[k+4];j<row[k+5];j+=2)
        n+=cross(v[row[j]].p-p,v[row[j+1]].p-p);
    if(dot(n,n)>1e-20){v[id].n=normalize(n);v[id].sn=normalize(n);}
}
)SOLE";
        static_assert(sizeof(Vtx)==84);
        count=table[0];
        if(count>mesh.nv||size<1+6*count)return false;
        if(!resident_fx::shader(src,"Move",move)||!resident_fx::shader(src,"Normals",normal))return false;
        rain_compute::Solver alloc;
        if(!alloc.buffer(mesh.nv,sizeof(Vtx),vertex,vertices)||!alloc.buffer(size,4,records,rows))return false;
        G.c->CopyResource(vertex.Get(),mesh.vb.Get());
        G.c->UpdateSubresource(records.Get(),0,nullptr,table,0,0);
        D3D11_BUFFER_DESC b{};b.ByteWidth=256;b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        return !bad(G.d->CreateBuffer(&b,nullptr,&weights),"足跡の残存率");
    }
};
API int hr_resident_ground(int id,int words,UINT* data,float* fade) try {
    auto s=curScene();
    if(!s||id<0||id>=(int)s->mesh.size()||!fade||words<0)return 0;
    auto& m=s->mesh[id];
    if(words){
        auto patch=std::make_shared<GroundPatch>();
        if(!data||!patch->setup(m,words,data))return 0;
        m.patch=patch;
    }
    if(!m.patch)return 0;
    auto& p=*m.patch;auto c=G.c.Get();
    firstMotion(*s,m);
    c->UpdateSubresource(p.weights.Get(),0,nullptr,fade,0,0);
    c->CSSetConstantBuffers(0,1,p.weights.GetAddressOf());
    ID3D11UnorderedAccessView* v[]={p.vertices.Get(),p.rows.Get()};
    c->CSSetUnorderedAccessViews(0,2,v,nullptr);
    resident_fx::run(p.move.Get(),p.count);
    resident_fx::run(p.normal.Get(),p.count);
    resident_fx::clear();
    ID3D11Buffer* off=nullptr;
    c->CSSetConstantBuffers(0,1,&off);c->CSSetShader(nullptr,nullptr,0);
    c->CopyResource(m.vb.Get(),p.vertex.Get());
    m.moved=true;s->shadowValid=false;
    return 1;
} catch(...){g_err="足跡の変位表が不正です";return 0;}
