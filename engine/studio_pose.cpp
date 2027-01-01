// World Studio: scalar-compatible fixed-step gait, world matrices, body contacts and submission.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
struct V {double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s)const{return {x*s,y*s,z*s};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    V norm()const{return *this*(1./std::max(1e-12,std::sqrt(dot(*this))));}
};
static V mul(const double* m,V v){
    return {m[0]*v.x+m[1]*v.y+m[2]*v.z,m[3]*v.x+m[4]*v.y+m[5]*v.z,m[6]*v.x+m[7]*v.y+m[8]*v.z};
}
API void ws_mix(int n,const double* clips,const int* frame,const double* weights,
                const int* hierarchy,const V* H,double* D,V* P){
    for(int j=0;j<n;j++){
        double m[12]={};
        for(int k=0;k<3;k++){
            const double* w=weights+2*k;
            if(!w[0]&&!w[1])continue;
            auto a=clips+12*(frame[2*k]*n+j);
            auto b=clips+12*(frame[2*k+1]*n+j);
            for(int l=0;l<12;l++)m[l]+=a[l]*w[0]+b[l]*w[1];
        }
        V x=V{m[0],m[3],m[6]}.norm();
        V z=x.cross({m[1],m[4],m[7]}).norm(),y=z.cross(x);
        double u[]={x.x,y.x,z.x,x.y,y.y,z.y,x.z,y.z,z.z};
        std::copy(u,u+9,D+j*9);
        P[j]={m[9],m[10],m[11]};
    }
    for(int k=0;k<n;k++){
        int j=hierarchy[k*2],p=hierarchy[k*2+1];
        if(p>=0)P[j]=P[p]+mul(D+9*p,H[j]-H[p]);
    }
}
API void ws_pose(int n,const double* D,const V* P,const V* H,const double* root,float* M){
    for(int j=0;j<n;j++,D+=9,M+=12){
        V v=P[j]-mul(D,H[j]);
        for(int a=0;a<3;a++){
            auto r=root+4*a;
            for(int b=0;b<3;b++)M[a*4+b]=float(r[0]*D[b]+r[1]*D[3+b]+r[2]*D[6+b]);
            M[a*4+3]=float(r[0]*v.x+r[1]*v.y+r[2]*v.z+r[3]);
        }
    }
}
struct Upload{int mesh,first,count,pad;const void* data;};
using Update=void(*)(int,int,int,const void*);
using Bones=int(*)(int,const float*);
API int ws_submit(Update update,Bones bones,int count,const Upload* rows,int n,const float* M){
    for(int k=0;k<count;k++)update(rows[k].mesh,rows[k].first,rows[k].count,rows[k].data);
    return bones(n,M);
}

// Each probe follows one bone, with a type and a radius in world metres.
// Project along the line of centres so that feet stay on the ground.
struct Probe{int bone,kind;float x,y,z,r;};
static V world(const Probe& v,const float* m){
    m+=v.bone*12;
    auto at=[&](int i){return double(m[i])*v.x+double(m[i+1])*v.y+double(m[i+2])*v.z+m[i+3];};
    return {at(0),at(4),at(8)};
}
API int ws_pair(int na,const Probe* a,float* A,int nb,const Probe* b,float* B,
                double x,double y,int* hits,double* depth){
    V away={x,y,0};
    static thread_local std::vector<V> work;
    work.resize(na+nb);
    int total=0;
    for(int pass=0;pass<4;pass++){
        double nearest=1.e20,farthest=-1.e20;
        for(int i=0;i<na;i++){
            work[i]=world(a[i],A);
            nearest=std::min(nearest,work[i].dot(away)-a[i].r);
        }
        for(int j=0;j<nb;j++){
            work[na+j]=world(b[j],B);
            farthest=std::max(farthest,work[na+j].dot(away)+b[j].r);
        }
        if(nearest>=farthest)break;
        // Every response increases separation on this axis. Discarded rows stay clear.
        static thread_local std::vector<int> candidates;
        candidates.clear();
        for(int j=0;j<nb;j++)if(work[na+j].dot(away)+b[j].r>nearest)candidates.push_back(j);
        int count=0;
        for(int i=0;i<na;i++){
          if(work[i].dot(away)-a[i].r>=farthest)continue;
          for(int j:candidates){
            auto& u=a[i];auto& v=b[j];
            V d=work[i]-work[na+j];
            double r=u.r+v.r;
            if(std::abs(d.z)>=r || d.dot(d)>=r*r)continue;
            double w=u.kind>=3?2.:u.kind?1.:0.,h=v.kind>=3?2.:v.kind?1.:0.;
            if(!w&&!h)continue;
            double s=d.dot(away);
            double penetration=std::sqrt(std::max(0.,r*r-d.dot(d)+s*s))-s;
            if(penetration<.00001)continue;
            if(!pass){hits[u.kind*5+v.kind]++;total++;}
            count++;
            depth[pass]=std::max(depth[pass],penetration);
            if(pass==3)continue;
            auto push=[&](int bone,float* m,int start,int n,double change,const Probe* probes){
                if(!change)return;
                V move=away*change;
                m[12*bone+3]+=float(move.x);m[12*bone+7]+=float(move.y);
                for(int k=0;k<n;k++)if(probes[k].bone==bone)work[start+k]=work[start+k]+move;
            };
            double step=std::min(.035,penetration+.00002)/(w+h);
            push(u.bone,A,0,na,step*w,a);
            push(v.bone,B,na,nb,-step*h,b);
          }
        }
        if(!count)break;
    }
    return total;
}

// Packed four-weight skin shared by both live renderers. No ownership crosses the ABI.
struct SkinPoint { double p[3], w[4]; int bone[4]; };
API void ws_skin(int n,const SkinPoint* src,const float* pose,V* dst){
    for(int i=0;i<n;i++){
        auto& s=src[i]; V p{};
        for(int j=0;j<4;j++)if(s.w[j]>0){
            auto m=pose+12*s.bone[j];
            auto row=[&](int k){return s.p[0]*m[k]+s.p[1]*m[k+1]+s.p[2]*m[k+2]+m[k+3];};
            p=p+V{row(0),row(4),row(8)}*s.w[j];
        }
        dst[i]=p;
    }
}
struct Face { int a,b,c,kind; };
struct TriBox { V lo,hi; int i; };
static V low(V a,V b){return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)};}
static V high(V a,V b){return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)};}
static TriBox box(const V* v,Face t,int i){
    return {low(low(v[t.a],v[t.b]),v[t.c]),high(high(v[t.a],v[t.b]),v[t.c]),i};
}
static bool overlaps(TriBox a,TriBox b){
    V d=low(a.hi,b.hi)-high(a.lo,b.lo);
    return std::min({d.x,d.y,d.z})>=-1.e-8;
}
static bool crosses(const V* x,Face a,const V* y,Face b){
    V u[]={x[a.b]-x[a.a],x[a.c]-x[a.b],x[a.a]-x[a.c]};
    V v[]={y[b.b]-y[b.a],y[b.c]-y[b.b],y[b.a]-y[b.c]};
    V n=u[0].cross(u[1]),m=v[0].cross(v[1]);
    if(n.dot(n)<1.e-28||m.dot(m)<1.e-28)return false;
    auto gap=[&](V d){
        double t=1.e-8*std::sqrt(d.dot(d));
        double x0=d.dot(x[a.a]),x1=d.dot(x[a.b]),x2=d.dot(x[a.c]);
        double y0=d.dot(y[b.a]),y1=d.dot(y[b.b]),y2=d.dot(y[b.c]);
        return std::max({x0,x1,x2})+t<std::min({y0,y1,y2})||
               std::max({y0,y1,y2})+t<std::min({x0,x1,x2});
    };
    if(gap(n)||gap(m))return false;
    for(V i:u)for(V j:v)if(gap(i.cross(j)))return false;
    // In-plane edge normals separate disjoint coplanar triangles.
    for(V i:u)if(gap(n.cross(i)))return false;
    for(V i:v)if(gap(m.cross(i)))return false;
    return true;
}
API double ws_faces(int na,const V* x,const Face* a,int nb,const V* y,const Face* b,
                    double dx,double dy,int* hits){
    V axis{dx,dy,0};
    TriBox bounds=box(x,a[0],0);
    for(int i=1;i<na;i++){
        auto t=box(x,a[i],i);
        bounds.lo=low(bounds.lo,t.lo);bounds.hi=high(bounds.hi,t.hi);
    }
    static thread_local std::vector<TriBox> rows;
    rows.clear();
    double span=0;
    for(int j=0;j<nb;j++){
        auto t=box(y,b[j],j);
        if(!overlaps(bounds,t))continue;
        rows.push_back(t);span=std::max(span,t.hi.z-t.lo.z);
    }
    if(rows.empty())return 0;
    std::sort(rows.begin(),rows.end(),[](const TriBox& l,const TriBox& r){return l.lo.z<r.lo.z;});
    double push=0;
    for(int i=0;i<na;i++){
        auto t=box(x,a[i],i);
        auto it=std::lower_bound(rows.begin(),rows.end(),t.lo.z-span-1.e-8,
            [](const TriBox& q,double z){return q.lo.z<z;});
        for(;it!=rows.end() && it->lo.z<=t.hi.z+1.e-8;++it){
            Face f=a[i],g=b[it->i];
            if(!overlaps(t,*it)||!crosses(x,f,y,g))continue;
            ++hits[2*f.kind+g.kind];
            double lo=std::min({axis.dot(x[f.a]),axis.dot(x[f.b]),axis.dot(x[f.c])});
            double hi=std::max({axis.dot(y[g.a]),axis.dot(y[g.b]),axis.dot(y[g.c])});
            push=std::max(push,hi-lo+.00025);
        }
    }
    return push;
}
