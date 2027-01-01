// KEMAR実測応答の直達音。補間と2チャンネルの畳み込みを物理刻みごとにまとめる。
#include <algorithm>
#include <cmath>
#include <emmintrin.h>

#define API extern "C" __declspec(dllexport)
constexpr int N=400, H=140, S=H*2;
static double dot(const double* a,const double* b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
API int ha_mix_v2(int count,const float* const* pcm,double* meta,const double* listener,
                  const float* table,float* kernels,float* tails,float* output,unsigned simple) {
    if(count<1 || count>32) return 0;
    const auto right=listener+3, front=listener+9;
    const double up[]={right[1]*front[2]-right[2]*front[1],right[2]*front[0]-right[0]*front[2],right[0]*front[1]-right[1]*front[0]};
    std::fill(output,output+2*N,0.f);
    for(int k=0;k<count;k++) {
        double* row=meta+10*k;
        const int size=int(row[0]);
        const double cursor=row[1], clock=row[3];
        const double* vel=row+7;
        double d[3];
        for(int i=0;i<3;i++) d[i]=row[4+i]+clock*vel[i]-listener[i];
        double dist=std::sqrt(dot(d,d));
        auto speed=[&](const double* v){return std::clamp(dot(d,v)/std::max(1.e-9,dist),-150.,150.);};
        double ratio=std::clamp(1.+((343.+speed(listener+6))/(343.+speed(vel))-1.)*listener[13],.5,2.);
        double x=dot(d,right),y=dot(d,front),z=dot(d,up);
        constexpr double deg=57.29577951308232;
        double az=std::atan2(std::abs(x),y)*deg;
        double el=std::clamp(4.+std::atan2(z,std::hypot(x,y))*deg*.1,0.,13.);
        if(!std::isfinite(az+el+ratio+cursor) || size<1 || cursor<0.) return 0;
        int i=std::min(int(el),12), j=std::min(int(az),179);
        float a=float(el-i), b=float(az-j), gain=float(std::min(1.,listener[12]/std::max(.001,dist)));
        const auto lo=table+(181*i+j)*S, hi=lo+181*S;
        float* last=kernels+k*S;
        float* tail=tails+k*(S-2);
        alignas(16) float h[S], buf[2*(N+H)]={};
        std::copy(tail,tail+S-2,buf);
        const bool panOnly=(simple & (1u<<k))!=0;
        if(panOnly) {
            const double pan=std::clamp(x/std::max(1.e-9,dist),-1.,1.);
            h[0]=float(gain*std::sqrt(.5-.5*pan));
            h[1]=float(gain*std::sqrt(.5+.5*pan));
            std::fill(h+2,h+S,0.f);
        } else for(int f=0;f<S;f++) {
            float left=(1-b)*lo[f]+b*lo[f+S],rightv=(1-b)*hi[f]+b*hi[f+S];
            h[f^(x<0)]=((1-a)*left+a*rightv)*gain;
        }
        const double initial=row[2]==0 ? ratio : row[2];
        const bool change=row[2]!=0 && !std::equal(h,h+S,last);
        // 高精度からの最初の1ブロックは旧応答も含めて補間する。
        const bool shortMix=panOnly && (!change || std::all_of(last+2,last+S,[](float v){return v==0.f;}));
        const float* data=pcm[k];
        double advance=0.;
        for(int t=0;t<N;t++) {
            double q=cursor+advance;
            advance+=initial+(ratio-initial)*(double(t)/N);
            if(q>=size) continue;
            int idx=int(q);
            float v=float(data[idx]+(q-idx)*(data[std::min(idx+1,size-1)]-data[idx]));
            float* target=buf+t*2;
            if(shortMix) {
                const float w=t/float(N-1);
                for(int c=0;c<2;c++) target[c]+=v*(change ? last[c]*(1-w)+h[c]*w : h[c]);
            } else if(change) {
                float w=t/float(N-1);
                __m128 p=_mm_set1_ps(v*(1-w)),r=_mm_set1_ps(v*w);
                for(int f=0;f<S;f+=4) {
                    auto sum=_mm_add_ps(_mm_mul_ps(_mm_loadu_ps(last+f),p),_mm_mul_ps(_mm_load_ps(h+f),r));
                    _mm_storeu_ps(target+f,_mm_add_ps(_mm_loadu_ps(target+f),sum));
                }
            } else {
                __m128 p=_mm_set1_ps(v);
                for(int f=0;f<S;f+=4)
                    _mm_storeu_ps(target+f,_mm_add_ps(_mm_loadu_ps(target+f),_mm_mul_ps(_mm_load_ps(h+f),p)));
            }
        }
        row[1]=cursor+advance;
        row[2]=ratio;
        std::copy(h,h+S,last);
        std::copy(buf+2*N,buf+2*N+S-2,tail);
        for(int f=0;f<2*N;f++) output[f]+=buf[f];
    }
    return 1;
}

API int ha_mix_v1(int count,const float* const* pcm,double* meta,const double* listener,
                  const float* table,float* kernels,float* tails,float* output) {
    return ha_mix_v2(count,pcm,meta,listener,table,kernels,tails,output,0);
}

// 過去のモノ入力に対応する応答を複素積和。左右の実部・虚部を同時に処理。
API void ha_late_v1(int rows,int bins,const float* input,const float* ir,float* out) {
    std::fill(out,out+4*bins,0.f);
    const auto sign=_mm_set_ps(1.f,-1.f,1.f,-1.f);
    for(int k=0;k<rows;k++) {
        for(int i=0;i<bins;i++,input+=2,ir+=4) {
            auto h=_mm_loadu_ps(ir);
            auto r=_mm_mul_ps(h,_mm_set1_ps(input[0]));
            auto im=_mm_mul_ps(_mm_shuffle_ps(h,h,_MM_SHUFFLE(2,3,0,1)),_mm_mul_ps(sign,_mm_set1_ps(input[1])));
            _mm_storeu_ps(out+4*i,_mm_add_ps(_mm_loadu_ps(out+4*i),_mm_add_ps(r,im)));
        }
    }
}
