// EI15 standalone D3D11 build. Keep the standard render passes and exports.
#include "halo_core.cpp"
#include <intrin.h>
#include <d3d11_3.h>
namespace ei_wall {
static bool hasShuffle(){
    int reg[4]={};
    __cpuid(reg,1);
    return (reg[2] & (1<<9))!=0;
}
// 16 RGBA pixels become exactly 48 bytes. Never write past the last pixel.
static void unpack(const uint8_t* src,uint8_t* dst,int w){
    static const bool simd=hasShuffle();
    int x=0;
    if(simd){
        const __m128i mask=_mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1);
        for(;x+16<=w;x+=16){
            const auto p=(const __m128i*)(src+4*x);
            auto q=(__m128i*)(dst+3*x);
            auto a=_mm_shuffle_epi8(_mm_loadu_si128(p),mask);
            auto b=_mm_shuffle_epi8(_mm_loadu_si128(p+1),mask);
            auto c=_mm_shuffle_epi8(_mm_loadu_si128(p+2),mask);
            auto d=_mm_shuffle_epi8(_mm_loadu_si128(p+3),mask);
            _mm_storeu_si128(q,_mm_or_si128(a,_mm_slli_si128(b,12)));
            _mm_storeu_si128(q+1,_mm_or_si128(_mm_srli_si128(b,4),_mm_slli_si128(c,8)));
            _mm_storeu_si128(q+2,_mm_or_si128(_mm_srli_si128(c,8),_mm_slli_si128(d,4)));
        }
    }
    for(;x<w;x++)memcpy(dst+3*x,src+4*x,3);
}
}
// Fixed-camera wall only. The caller supplies one current pose and owns the RGB result.
static int drawWall(int sid,int mesh,int n,const double* pose,const double* corners,
                     const float* normals,Vtx* verts,int stride,const float* frame,
                     int width,int height,uint8_t* pixels,double* ms,int (*step)(),bool notify=false,bool display=false){
    if(!pose||!corners||!normals||!verts||!frame||(!pixels&&!display)||n<1||n>1024||
       stride!=sizeof(Vtx)||width<16||width>4096||height<16||height>4096||
       !hr_scene_bind(sid))return 0;
    auto s=curScene();
    if(!s||mesh<0||mesh>=int(s->mesh.size())||s->mesh[mesh].nv!=8*n||
       !hr_size(width,height,1))return 0;
    LARGE_INTEGER times[7];
    auto mark=[&](int i){if(ms)QueryPerformanceCounter(&times[i]);};
    mark(0);
    for(int i=0;i<n;i++){
        const double* t=pose+12*i;
        for(int j=0;j<8;j++){
            const double* p=corners+j*3;
            const float* u=normals+3*(8*i+j);
            Vtx& dst=verts[8*i+j];
            for(int k=0;k<3;k++){
                const double* r=t+3+3*k;
                dst.p[k]=float(r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+t[k]);
                dst.sn[k]=dst.n[k]=float(r[0]*u[0]+r[1]*u[1]+r[2]*u[2]);
            }
        }
    }
    mark(1);
    hr_update(mesh,verts);
    mark(2);
    if(!hr_render(frame,nullptr,0))return 0;
    mark(3);
    auto& rt=G.rtCache[G.rtIdx];
    auto c=G.c.Get();
    auto stage=rt.stage.Get();
    c->OMSetRenderTargets(0,nullptr,nullptr);
    // 窓へ渡す場合は同じ描画先をそのまま使う。CPUへのコピーは行わない。
    if(display){c->Flush();return 1;}
    c->CopyResource(stage,rt.out.t.Get());
    // 画像の転送を発行してから同じコマの後半を解く。次の入力へは進まない。
    // 転送の完了を通知するイベントはこの呼び出し専用。例外や時間切れでも次のコマと混ぜない。
    ComPtr<ID3D11DeviceContext3> ctx;
    struct Signal {
        HANDLE value=nullptr;
        ~Signal(){if(value)CloseHandle(value);}
    } signal;
    if(notify && SUCCEEDED(c->QueryInterface(IID_PPV_ARGS(&ctx))))
        signal.value=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    if(signal.value)ctx->Flush1(D3D11_CONTEXT_TYPE_ALL,signal.value);
    else if(step)c->Flush();
    mark(4);
    LARGE_INTEGER resume{},ready{};
    if(step && !step())return 0;
    if(ms)QueryPerformanceCounter(&resume);
    // 通知が遅い場合もMapで同じコマを取得し、物理・画像を飛ばさない。
    DWORD status=signal.value?WaitForSingleObject(signal.value,16):WAIT_FAILED;
    if(ms)QueryPerformanceCounter(&ready);
    D3D11_MAPPED_SUBRESOURCE m{};
    if(bad(c->Map(stage,0,D3D11_MAP_READ,0,&m),"壁の画像を読み出せません"))return 0;
    mark(5);
    for(int y=0;y<height;y++)
        ei_wall::unpack((const uint8_t*)m.pData+size_t(y)*m.RowPitch,pixels+size_t(y)*width*3,width);
    c->Unmap(stage,0);
    mark(6);
    if(ms){
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        for(int i=0;i<6;i++)ms[i]=(times[i+1].QuadPart-times[i].QuadPart)*1000./freq.QuadPart;
        ms[4]=(times[5].QuadPart-resume.QuadPart)*1000./freq.QuadPart;
        if(notify){
            ms[6]=(ready.QuadPart-resume.QuadPart)*1000./freq.QuadPart;
            ms[7]=status==WAIT_OBJECT_0?1:status==WAIT_TIMEOUT?0:-1;
        }
    }
    if(notify && status!=WAIT_OBJECT_0)return status==WAIT_TIMEOUT?2:3;
    return 1;
}

// 同期版の引数と戻り値は従来どおり。
API int ei_wall_draw(int sid,int mesh,int n,const double* pose,const double* corners,
                     const float* normals,Vtx* verts,int stride,const float* frame,
                     int width,int height,uint8_t* pixels,double* ms){
    return drawWall(sid,mesh,n,pose,corners,normals,verts,stride,frame,width,height,pixels,ms,nullptr);
}
API int ei_wall_overlap(int sid,int mesh,int n,const double* pose,const double* corners,
                        const float* normals,Vtx* verts,int stride,const float* frame,
                        int width,int height,uint8_t* pixels,double* ms,int (*step)()){
    if(!step)return 0;
    return drawWall(sid,mesh,n,pose,corners,normals,verts,stride,frame,width,height,pixels,ms,step);
}

// 計測時は8要素。従来の6要素のAPIと分ける。
API int ei_wall_notify(int sid,int mesh,int n,const double* pose,const double* corners,
                        const float* normals,Vtx* verts,int stride,const float* frame,
                        int width,int height,uint8_t* pixels,double* ms,int (*step)()){
    if(!step)return 0;
    return drawWall(sid,mesh,n,pose,corners,normals,verts,stride,frame,width,height,pixels,ms,step,true);
}

// 窓に出すコマの描画。次の入力時刻には進めない。
API int ei_wall_submit(int sid,int mesh,int n,const double* pose,const double* corners,
                       const float* normals,Vtx* verts,int stride,const float* frame,int w,int h){
    return drawWall(sid,mesh,n,pose,corners,normals,verts,stride,frame,w,h,nullptr,nullptr,nullptr,false,true);
}

// 画素照合用。計測中は呼ばない。
API int ei_wall_snapshot(int w,int h,uint8_t* pixels){
    if(!pixels || !G.c || G.rtIdx<0)return 0;
    auto& rt=G.rtCache[G.rtIdx];
    if(!rt.stage || !rt.out.t || rt.out.w!=w || rt.out.h!=h)return 0;
    auto c=G.c.Get();
    auto stage=rt.stage.Get();
    c->OMSetRenderTargets(0,nullptr,nullptr);
    c->CopyResource(stage,rt.out.t.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    if(bad(c->Map(stage,0,D3D11_MAP_READ,0,&m),"壁の検査画像を読み出せません"))return 0;
    for(int y=0;y<h;y++)
        ei_wall::unpack((const uint8_t*)m.pData+size_t(y)*m.RowPitch,pixels+size_t(y)*w*3,w);
    c->Unmap(stage,0);
    return 1;
}
