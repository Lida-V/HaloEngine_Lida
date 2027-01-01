// 有限な箱の鏡像法と三角形の遮蔽・辺の回折。
#include "halo_audio_fft.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <emmintrin.h>
using Vec=std::array<double,3>;
static Vec operator-(Vec a,Vec b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
static Vec along(Vec a,Vec d,double t){return {a[0]+t*d[0],a[1]+t*d[1],a[2]+t*d[2]};}
static double dot(Vec a,Vec b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static double length(Vec v){return std::sqrt(dot(v,v));}
#include "halo_echo_mesh.inl"
struct Box {
    Vec lo,hi;
    double gain;
    bool contains(Vec p) const {
        for(int k=0;k<3;k++) if(p[k]<lo[k]-1.e-7 || p[k]>hi[k]+1.e-7) return false;
        return true;
    }
    bool crosses(Vec a,Vec b) const {
        double near=0.,far=1.;
        for(int k=0;k<3;k++){
            double d=b[k]-a[k];
            if(std::abs(d)<1.e-10) {
                if(a[k]<lo[k] || a[k]>hi[k]) return false;
            } else {
                double u=(lo[k]-a[k])/d,v=(hi[k]-a[k])/d;
                near=std::max(near,std::min(u,v));
                far=std::min(far,std::max(u,v));
                if(near>=far) return false;
            }
        }
        return true;
    }
};

struct Face {
    int id,axis,sign;
    double plane;
    Vec image(Vec p) const {p[axis]=2*plane-p[axis]; return p;}
    double side(Vec p) const {return sign*(p[axis]-plane);}
};

struct Scene {
    Box boxes[9];
    int count;
    Meshes meshes;
    bool boxesClear(Vec a,Vec b,int left=0,int right=0) const {
        for(int i=1;i<=count;i++)
            if(i!=left && i!=right && boxes[i].crosses(a,b)) return false;
        return true;
    }
    bool clear(Vec a,Vec b,int left=0,int right=0) const {
        return boxesClear(a,b,left,right) && !meshes.blocked(a,b);
    }
    int faces(Vec p,Face* out) const {
        int n=0;
        for(int i=1;i<=count;i++) if(boxes[i].gain>0)
            for(int k=0;k<3;k++){
                if(p[k]<boxes[i].lo[k]) out[n++]={i,k,-1,boxes[i].lo[k]};
                if(p[k]>boxes[i].hi[k]) out[n++]={i,k,1,boxes[i].hi[k]};
            }
        return n;
    }
};

// 1行は測定点の開始番号、点数、昇順の方位。鏡像を含め方位180度までを覆う。
struct Pair {int index; float weight;};
static Pair lookup(const double* ring,double az){
    int base=int(ring[0]),n=int(ring[1]);
    if(n==1) return {base-1,1.f};
    auto a=ring+2;
    int j=1;
    while(j<n-1 && a[j]<az) ++j;
    return {base+j-1,float((az-a[j-1])/(a[j]-a[j-1]))};
}

// フレネルの振幅を経路差の平方根で標本化。4点のラグランジュ補間を使う。
// 表は -1,0,...,4098。遅延の範囲は先にcapで検査する。
static void scatter(float* ir,const float* edge,double extra,const float* table){
    double u=std::log1p(std::sqrt(extra))*2048.;
    int i=std::min(4095,int(u)),start=int(std::nearbyint(extra*48000./343.))-64;
    float f=float(u-i);
    float w0=-f*(f-1)*(f-2)/6.f,w1=(f+1)*(f-1)*(f-2)/2.f;
    float w2=-(f+1)*f*(f-2)/2.f,w3=(f+1)*f*(f-1)/6.f;
    auto a=table+i*128;
    for(int j=0;j<128;j++){
        auto gain=_mm_set1_ps(w0*a[j]+w1*a[j+128]+w2*a[j+256]+w3*a[j+384]);
        int k=std::max(0,-2*(start+j));
        for(;k+3<280;k+=4){
            auto dst=ir+(2*(start+j)+k);
            _mm_storeu_ps(dst,_mm_add_ps(_mm_loadu_ps(dst),_mm_mul_ps(gain,_mm_loadu_ps(edge+k))));
        }
        if(k<280){
            auto dst=ir+(2*(start+j)+k);
            float g=_mm_cvtss_f32(gain);
            dst[0]+=edge[k]*g;
            dst[1]+=edge[k+1]*g;
        }
    }
}

// 箱の各面に沿う経路。Python版 paths.around と同順で最短の2辺を選ぶ。
static double around(const Box& box,Vec a,Vec b,Vec& first,Vec& last){
    auto inside=[&](Vec p){
        for(int k=0;k<3;k++) if(p[k]<box.lo[k] || p[k]>box.hi[k]) return false;
        return true;
    };
    constexpr double none=1.e100;
    if(inside(a)||inside(b)) return none;
    double best=none;
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) if(i!=j){
        int k=3-i-j;
        for(double side:{box.lo[j]-1.e-5,box.hi[j]+1.e-5}){
            Vec p{},q{};
            p[j]=q[j]=side;
            p[i]=std::clamp(a[i],box.lo[i],box.hi[i]);
            q[i]=std::clamp(b[i],box.lo[i],box.hi[i]);
            double u=std::hypot(p[i]-a[i],side-a[j]),v=std::hypot(q[i]-b[i],side-b[j]);
            double span=u+v+std::abs(q[i]-p[i]);
            if(span<1.e-8 || std::hypot(span,b[k]-a[k])>=best) continue;
            double slope=(b[k]-a[k])/span;
            p[k]=std::clamp(a[k]+slope*u,box.lo[k],box.hi[k]);
            q[k]=std::clamp(b[k]-slope*v,box.lo[k],box.hi[k]);
            if(box.crosses(a,p)||box.crosses(q,b)) continue;
            double d=length(a-p)+length(p-q)+length(b-q);
            if(d<best){best=d;first=p;last=q;}
        }
    }
    return best;
}

// 96標本の透過フィルター。同じ指数列を差分で適用し、末尾で打ち切る。
static void transmit(float* ir,double tr,int& used){
    if(tr>=1. || used!=140) return;
    float dry[280];
    std::copy_n(ir,280,dry);
    double a=.08+.45*tr,b=1.-a,r=std::pow(b,96),y[2]{};
    used+=95;
    for(int i=0;i<used;i++) for(int c=0;c<2;c++){
        double x=i<140 ? dry[2*i+c] : 0.;
        if(i>=96) x-=r*dry[2*(i-96)+c];
        y[c]=b*y[c]+a*tr*x;
        ir[2*i+c]=float(y[c]);
    }
}

// 連続再生中は変速と経路計算を同じ声の担当に渡す。従来のABIは保持する。
struct WideStream : EchoStream {
    const float* const* pcm;
    double* meta;
};
static int read_voice(int k,int count,int n,bool fade,const float* const* pcm,
                      double* meta,const double* ear,float* dry);

static int echo(int count,int walls,int order,const double* geometry,const double* rings,
               const float* const* table,const int* taps,const double* listener,
               const double* sources,float* out,int* sizes,int obstacles,Ray ray,
               const Obstacle* objects,const Pose* poses,double* extra,const float* diffraction,void* mixer,
               const EchoStream* stream,const double* pass,bool wide=false){
    if(count<1 || count>(wide?128:32) || walls<0 || walls>8 || obstacles<0 || (obstacles && !ray)) return 0;
    auto vec=[](const double* p)->Vec{return {p[0],p[1],p[2]};};
    Vec eye=vec(listener),right=vec(listener+3),front=vec(listener+9);
    Vec up={right[1]*front[2]-right[2]*front[1],right[2]*front[0]-right[0]*front[2],right[0]*front[1]-right[1]*front[0]};
    constexpr int cap=4096;
    auto calculate=[&](int voice){
        if(wide && stream){
            auto input=static_cast<const WideStream*>(stream);
            if(!read_voice(voice,count,400,input->previous!=nullptr,input->pcm,input->meta,listener,input->dry)){
                sizes[voice]=-1;
                return;
            }
        }
        const auto row=sources+4*voice;
        Vec src=vec(row);
        Scene scene{};
        scene.count=walls;
        scene.meshes={obstacles,ray,objects,poses+voice*obstacles};
        extra[voice]=-1.;
        for(int i=1;i<=walls;i++){
            const auto box=geometry+10*(i-1);
            scene.boxes[i]={along(vec(box),vec(box+6),row[3]),along(vec(box+3),vec(box+6),row[3]),box[9]};
        }
        int& used=sizes[voice];
        used=0;
        unsigned blocked=0;
        double transmission=1.;
        for(int j=1;j<=walls;j++) if(scene.boxes[j].crosses(eye,src)){
            if(!pass) return;
            blocked|=1u<<j;
            transmission*=pass[j-1];
        }
        auto contact=scene.meshes.first(eye,src);
        bool hidden=contact.face>=0;
        auto ir=out+2*cap*voice;
        double direct=length(src-eye);
        alignas(16) float edge[280];
        auto add=[&](Vec point,double dist,double gain,int a,int b){
            if(dist-direct>171 || used<0) return;
            Vec d=point-eye;
            double x=dot(d,right),y=dot(d,front),z=dot(d,up);
            constexpr double deg=57.29577951308232;
            double az=std::atan2(std::abs(x),y)*deg;
            double el=std::clamp(4.+std::atan2(z,std::hypot(x,y))*deg*.1,0.,13.);
            if(!std::isfinite(el+az+dist)){used=-1;return;}
            int i=std::min(int(el),12);
            Pair lo=lookup(rings+i*42,az),hi=lookup(rings+(i+1)*42,az);
            // -1は透過済みの直達音。-2は回折フィルターを後段で適用する。
            int key=a==-1 ? (walls+1)*(walls+1) : a==-2 ? 0 : a*(walls+1)+b;
            int n=taps[key];
            int delay=int(std::nearbyint(std::max(0.,dist-direct)*48000./343.));
            int start=a<0 ? 0 : delay-(n-140)/2;
            int end=a==-2 ? delay-64+n+127 : start+n;
            if(end>cap){used=-1;return;}
            if(end>used){
                std::fill(ir+2*used,ir+2*end,0.f);
                used=end;
            }
            auto dst=a==-2 ? edge : ir;
            const auto low=table[key]+lo.index*n*2,high=table[key]+hi.index*n*2;
            float f=float(el-i),amp=float(gain*std::min(1.,listener[12]/std::max(.001,dist)));
            float u=(1-f)*(1-lo.weight)*amp,v=(1-f)*lo.weight*amp;
            float w=f*(1-hi.weight)*amp,q=f*hi.weight*amp;
            int k=std::max(0,-2*start);
            const auto U=_mm_set1_ps(u),V=_mm_set1_ps(v),W=_mm_set1_ps(w),Q=_mm_set1_ps(q);
            for(;k+3<2*n;k+=4){
                auto l=_mm_add_ps(_mm_mul_ps(U,_mm_loadu_ps(low+k)),_mm_mul_ps(V,_mm_loadu_ps(low+k+2*n)));
                auto h=_mm_add_ps(_mm_mul_ps(W,_mm_loadu_ps(high+k)),_mm_mul_ps(Q,_mm_loadu_ps(high+k+2*n)));
                auto value=_mm_add_ps(l,h);
                if(x<0) value=_mm_shuffle_ps(value,value,_MM_SHUFFLE(2,3,0,1));
                auto t=dst+(2*start+k);
                _mm_storeu_ps(t,_mm_add_ps(_mm_loadu_ps(t),value));
            }
            for(;k<2*n;k++)
                dst[2*start+(k^(x<0))]+=u*low[k]+v*low[k+2*n]+w*high[k]+q*high[k+2*n];
        };
        add(src,direct,1.,!blocked && hidden && listener[14]<1 ? -1 : 0,0);
        if(blocked) transmit(ir,transmission*(hidden ? listener[14] : 1.),used);
        if(!order) return;
        if(hidden && listener[15]){
            Vec p{};
            double d=scene.meshes.edge(eye,src,contact,p);
            if(d-direct<=171 && scene.boxesClear(eye,p) && scene.boxesClear(p,src)){
                std::fill(edge,edge+280,0.f);
                extra[voice]=std::max(0.,d-direct);
                add(p,d,1.-listener[14],-2,0);
                if(used>0) scatter(ir,edge,extra[voice],diffraction);
            }
        }
        Face left[24],rightFaces[24];
        int nl=scene.faces(eye,left),nr=scene.faces(src,rightFaces);
        for(int k=0;k<nl && order==2;k++){
            Face a=left[k];
            Vec x=a.image(eye);
            for(int j=0;j<nr;j++){
                Face b=rightFaces[j];
                if(a.id==b.id) continue;
                Vec d=b.image(src)-x;
                if(std::abs(d[a.axis])<1.e-9 || std::abs(d[b.axis])<1.e-9) continue;
                double m=(a.plane-x[a.axis])/d[a.axis],n=(b.plane-x[b.axis])/d[b.axis];
                if(!(0<m && m<n && n<1)) continue;
                Vec p=along(x,d,m),q=along(x,d,n);
                if(a.side(q)<=1.e-7 || b.side(p)<=1.e-7) continue;
                const auto& first=scene.boxes[a.id];
                const auto& second=scene.boxes[b.id];
                if(first.contains(p) && second.contains(q) && scene.clear(eye,p,a.id)
                   && scene.clear(p,q,a.id,b.id) && scene.clear(q,src,b.id))
                    add(p,length(d),first.gain*second.gain,a.id,b.id);
            }
        }
        for(int j=1;j<=walls;j++) if(blocked&(1u<<j)){
            Vec p{},q{};
            double d=around(scene.boxes[j],eye,src,p,q);
            if(d-direct>171 || !scene.clear(eye,p,j) || !scene.clear(p,q,j) || !scene.clear(q,src,j)) continue;
            std::fill_n(edge,280,0.f);
            double delta=std::max(0.,d-direct);
            add(p,d,1.-pass[j-1],-2,0);
            if(used>0) scatter(ir,edge,delta,diffraction);
        }
        for(int k=0;k<nl;k++){
            Face a=left[k];
            if(blocked&(1u<<a.id)) continue;
            if(std::min(a.side(eye),a.side(src))<=1.e-6) continue;
            Vec d=a.image(src)-eye;
            Vec p=along(eye,d,(a.plane-eye[a.axis])/d[a.axis]);
            const auto& box=scene.boxes[a.id];
            if(box.contains(p) && scene.clear(eye,p,a.id) && scene.clear(p,src,a.id))
                add(p,length(d),box.gain,a.id,0);
        }
    };
    return echo_jobs(mixer,count,[](void* job,int i){(*static_cast<decltype(calculate)*>(job))(i);},
                     &calculate,stream,sizes,out);
}

extern "C" __declspec(dllexport)
int ha_echo_v6(int count,int walls,int order,const double* geometry,const double* rings,
               const float* const* table,const int* taps,const double* listener,
               const double* sources,float* out,int* sizes,int obstacles,Ray ray,
               const Obstacle* objects,const Pose* poses,double* extra,const float* diffraction,void* mixer,
               const EchoStream* stream){
    return echo(count,walls,order,geometry,rings,table,taps,listener,sources,out,sizes,obstacles,ray,objects,poses,extra,diffraction,mixer,stream,nullptr);
}

extern "C" __declspec(dllexport)
int ha_echo_v7(int count,int walls,int order,const double* geometry,const double* rings,
               const float* const* table,const int* taps,const double* listener,
               const double* sources,float* out,int* sizes,int obstacles,Ray ray,
               const Obstacle* objects,const Pose* poses,double* extra,const float* diffraction,void* mixer,
               const EchoStream* stream,const double* pass){
    if(!pass || !diffraction) return 0;
    return echo(count,walls,order,geometry,rings,table,taps,listener,sources,out,sizes,obstacles,ray,objects,poses,extra,diffraction,mixer,stream,pass);
}

extern "C" __declspec(dllexport)
int ha_echo_v8(int count,int walls,int order,const double* geometry,const double* rings,
               const float* const* table,const int* taps,const double* listener,
               const double* sources,float* out,int* sizes,int obstacles,Ray ray,
               const Obstacle* objects,const Pose* poses,double* extra,const float* diffraction,void* mixer,
               const WideStream* stream,const double* pass){
    if(!pass || !diffraction) return 0;
    return echo(count,walls,order,geometry,rings,table,taps,listener,sources,out,sizes,obstacles,ray,objects,poses,extra,diffraction,mixer,stream,pass,true);
}

// 変速読み出しをまとめ、現在と前回の応答に掛ける分を分離する。
extern "C" __declspec(dllexport)
int ha_echo_input_v1(int count,int n,int fade,const float* const* pcm,
                     double* meta,const double* ear,float* dry){
    if(count<1 || count>128 || n<1) return 0;
    for(int k=0;k<count;k++) if(!read_voice(k,count,n,fade!=0,pcm,meta,ear,dry)) return 0;
    return 1;
}
static int read_voice(int k,int count,int n,bool fade,const float* const* pcm,
                      double* meta,const double* ear,float* dry){
        double* row=meta+k*10;
        Vec d,vel;
        for(int i=0;i<3;i++){
            vel[i]=row[7+i];
            d[i]=row[4+i]+row[3]*vel[i]-ear[i];
        }
        double dist=std::max(1.e-9,length(d));
        auto speed=[&](Vec v){return std::clamp(dot(d,v)/dist,-150.,150.);};
        double ratio=std::clamp(1.+((343.+speed({ear[6],ear[7],ear[8]}))/(343.+speed(vel))-1.)*ear[13],.5,2.);
        double initial=row[2]==0 ? ratio : row[2],advance=0.;
        int len=int(row[0]);
        if(!std::isfinite(ratio+row[1]) || row[1]<0 || len<1) return 0;
        for(int i=0;i<n;i++){
            double q=row[1]+advance;
            advance+=initial+(ratio-initial)*(double(i)/n);
            float v=0.f;
            if(q<len){
                int p=int(q);
                v=float(pcm[k][p]+(q-p)*(pcm[k][std::min(p+1,len-1)]-pcm[k][p]));
            }
            float w=fade ? float(i)/std::max(1,n-1) : 1.f;
            dry[k*n+i]=v*w;
            if(fade) dry[(count+k)*n+i]=v*(1-w);
        }
        row[1]+=advance;
        row[2]=ratio;
        return 1;
}
