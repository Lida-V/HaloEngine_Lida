// EI16. Instant box debris, using VX13's SAT, clipped faces and impulse solver.
// Body.r contains the world-space basis vectors (the transpose of the pose matrix).
#pragma once
#include "halo_rubble_core.h"
#include "ei_frame.h"
#include <numeric>
#include <array>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

struct BoxScene {
    struct Gap { Body *a,*b; V normal; double target,wa,wb; };
    // Symmetric inverse inertia in world coordinates. Reused for every impulse.
    struct Tensor {
        double xx=0,xy=0,xz=0,yy=0,yz=0,zz=0;
        void prepare(const Body& b){
            *this={};
            if(!b.im)return;
            for(int k=0;k<3;k++){
                double u=b.h[(k+1)%3],v=b.h[(k+2)%3];
                V r=b.r[k],a=r*(3*b.im/(u*u+v*v));
                xx+=a.x*r.x; xy+=a.x*r.y; xz+=a.x*r.z;
                yy+=a.y*r.y; yz+=a.y*r.z; zz+=a.z*r.z;
            }
        }
        V mul(V v)const{
            return {xx*v.x+xy*v.y+xz*v.z,xy*v.x+yy*v.y+yz*v.z,xz*v.x+yz*v.y+zz*v.z};
        }
    };
    std::vector<Tensor> tensor;
    void solve(Constraint& q, Body* b,double friction){
        auto impulse=[&](V j){
            if(q.a->im){
                q.a->v=q.a->v-j*q.a->im;
                q.a->w=q.a->w-tensor[q.a-b].mul(cross(q.u,j));
            }
            if(q.b->im){
                q.b->v=q.b->v+j*q.b->im;
                q.b->w=q.b->w+tensor[q.b-b].mul(cross(q.v,j));
            }
        };
        double f=std::max(0.,q.jn+(q.bias-dot(q.relative(),q.n))*q.mn);
        if(!f&&!q.jn)return;
        impulse(q.n*(f-q.jn)); q.jn=f;
        V vel=q.relative();
        double x=q.jt-q.mt*dot(vel,q.t),y=q.jl-q.ml*dot(vel,q.l);
        double limit=friction*f,mag=x*x+y*y;
        if(mag>limit*limit){
            double scale=limit/std::sqrt(mag);
            x*=scale; y*=scale;
        }
        impulse(q.t*(x-q.jt)+q.l*(y-q.jl)); q.jt=x; q.jl=y;
    }
    std::vector<Gap> gaps;
    std::vector<Gap> ordered;
    Solver solver{};
    // Y・Z軸に粗い区間を作り、X順の64候補を一度に絞る。
    // 端の外側は同じ区間にまとめ、精密判定で再確認する。
    struct Slice {
        unsigned long long y[128],z[128],active;
    };
    std::vector<Slice> slices;
    static int bucket(double x,double scale){
        double t=64.+x*scale;
        return t>=126.?126:t>1.?int(t):1;
    }
    static int lowest(unsigned long long bits){
#if defined(_MSC_VER) && defined(_M_X64)
        unsigned long i;
        _BitScanForward64(&i,bits);
        return int(i);
#elif defined(__GNUC__) || defined(__clang__)
        return __builtin_ctzll(bits);
#else
        int i=0;while(!(bits&1)){bits>>=1;++i;}return i;
#endif
    }
    std::vector<int> order;
    std::vector<V> extent;
    std::vector<double> left;
    std::vector<double> events;
    bool initial=true;
    int n,bodyCount=0;
    BoxFrame frame;
    explicit BoxScene(int count):order(count),extent(count),left(count),n(count),frame(count) {
        std::iota(order.begin(),order.end(),0);
        tensor.resize(n+8);
        slices.resize((n+63)/64);
        solver.contacts.reserve(12*n);
        gaps.reserve(6*n);
        ordered.reserve(6*n);
        events.reserve(33*n);
    }
    double margin=.035;
    bool impact=false;
    static bool horizontal(const Body& floor){
        for(int i=0;i<3;i++){
            V r=floor.r[i];
            if(r.x!=double(i==0)||r.y!=double(i==1)||r.z!=double(i==2))return false;
        }
        return true;
    }
    // 床の上面に4点とも収まるとき、側面で切っても頂点は変わらない。
    bool floorFace(Body& floor,Body& box,V normal){
        int inc=0;
        for(int i=1;i<3;i++)
            if(abs(dot(normal,box.r[i]))>abs(dot(normal,box.r[inc])))inc=i;
        V center=box.p-box.r[inc]*(sign(dot(normal,box.r[inc]))*box.h[inc]);
        int j=(inc+1)%3,k=(inc+2)%3;
        V u=box.r[j]*box.h[j],v=box.r[k]*box.h[k];
        V points[4]={center-u-v,center+u-v,center+u+v,center-u+v};
        for(V p:points)
            if(abs(p.x-floor.p.x)>floor.h[0] || abs(p.y-floor.p.y)>floor.h[1])return false;
        for(V p:points){
            double d=floor.h[2]-dot(p-floor.p,normal);
            if(d>=-1e-8)solver.point(floor,box,p+normal*(d*.5),normal,d);
        }
        return true;
    }
    void test(Body& a,Body& b,bool floor=false){
        // Project both orthonormal bases once. Each cross-axis radius needs
        // just the two complementary columns, not six new dot products.
        V d=b.p-a.p,normal{};
        double m[3][3],best=1e20;
        int feature=-1;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)m[i][j]=abs(dot(a.r[i],b.r[j]));
        for(int i=0;i<3;++i){
            double p=dot(d,a.r[i]),q=dot(d,b.r[i]);
            double x=a.h[i]+b.h[0]*m[i][0]+b.h[1]*m[i][1]+b.h[2]*m[i][2]-abs(p);
            double y=b.h[i]+a.h[0]*m[0][i]+a.h[1]*m[1][i]+a.h[2]*m[2][i]-abs(q);
            if(x < -margin || y < -margin)return;
            if(x<best){best=x;feature=i;normal=a.r[i]*sign(p);}
            if(y<best){best=y;feature=i+3;normal=b.r[i]*sign(q);}
        }
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
            int u=(i+1)%3,v=(i+2)%3,k=(j+1)%3,l=(j+2)%3;
            V axis=cross(a.r[i],b.r[j]);
            double s=dot(axis,axis);
            if(s<1e-12)continue;
            double p=dot(d,axis);
            double x=a.h[u]*m[v][j]+a.h[v]*m[u][j]+b.h[k]*m[i][l]+b.h[l]*m[i][k]-abs(p);
            if(x>=0 && (best<=0 || x*x>=best*best*s))continue;
            double inv=1./std::sqrt(s);
            x*=inv;
            if(x < -margin)return;
            if(x+.0001<best){best=x;feature=6+i*3+j;normal=axis*(sign(p)*inv);}
        }
        if(best>=-1.e-9 && !(floor && feature==5 && floorFace(b,a,normal*(-1)))){
            Solver::Plane plane{};
            solver.resolve(a,b,normal,best,feature,false,&plane);
        }
        {
            double ma=a.im,mb=b.im;
            // Prefer to move the upper box for vertical residuals. Momentum
            // and friction are solved with the true masses above.
            if(impact && normal.z>.8)ma*=.1;
            if(impact && normal.z<-.8)mb*=.1;
            double inv=1./(ma+mb);
            gaps.push_back({&a,&b,normal,dot(d,normal)+best-.00035,
                            ma*inv,mb*inv});
        }
    }
    void detect(Body* b,int count,bool facesOnly=false) {
        auto& contacts=solver.contacts;
        contacts.clear();
        gaps.clear();
        double maxY=0,maxZ=0;
        for(int i=0;i<n;++i){
            extent[i]=b[i].bounds();
            maxY=std::max(maxY,extent[i].y);maxZ=std::max(maxZ,extent[i].z);
            left[i]=b[i].p.x-extent[i].x;
        }
        std::sort(order.begin(),order.end(),[&](int a,int c){
            return left[a]==left[c]?a<c:left[a]<left[c];
        });
        bool flat=count==n+1 && horizontal(b[n]);
        // 最大の半幅の2倍と余白より広い区間なら、隣までで足りる。
        double sy=.999/(2*maxY+margin),sz=.999/(2*maxZ+margin);
        std::fill(slices.begin(),slices.end(),Slice{});
        for(int k=0;k<n;k++){
            int i=order[k];
            auto& s=slices[k>>6];
            auto bit=1ull<<(k&63);
            int y=bucket(b[i].p.y,sy),z=bucket(b[i].p.z,sz);
            for(int t=-1;t<=1;t++){
                s.y[y+t]|=bit;
                s.z[z+t]|=bit;
            }
            if(b[i].im)s.active|=bit;
        }
        for(int k=0;k<n;k++){
            int i=order[k];
            int y=bucket(b[i].p.y,sy),z=bucket(b[i].p.z,sz);
            double right=b[i].p.x+extent[i].x+margin;
            for(int l=k+1;l<n && left[order[l]]<=right;l=(l|63)+1){
                auto& s=slices[l>>6];
                auto mask=s.y[y]&s.z[z]&(~0ull<<(l&63));
                if(!b[i].im)mask&=s.active;
                for(;mask;mask&=mask-1){
                    int j=order[(l&~63)+lowest(mask)];
                    if(left[j]>right)break;
                    V d=positive(b[i].p-b[j].p),e=extent[i]+extent[j];
                    if(facesOnly && ((e.x-d.x<1e-8)+(e.y-d.y<1e-8)+(e.z-d.z<1e-8)>1))continue;
                    if(d.y<=e.y+margin && d.z<=e.z+margin)test(b[i],b[j]);
                }
            }
            if(!b[i].im)continue;
            for(int j=n;j<count;++j){
                V d=positive(b[i].p-b[j].p),e=extent[i]+b[j].bounds();
                if(d.x<=e.x+margin && d.y<=e.y+margin && d.z<=e.z+margin)test(b[i],b[j],flat);
            }
        }
    }
    void gather(Body* b,double fraction){
        const auto& rows=solver.contacts;
        for(size_t i=0;i<rows.size();){
            auto& a=rows[i];
            size_t best=i;
            double impulse=0;
            do{
                if(rows[i].jn>rows[best].jn)best=i;
                impulse+=rows[i].jn;
                ++i;
            }while(i<rows.size()&&rows[i].a==a.a&&rows[i].b==a.b);
            if(impulse<=0)continue;
            auto& q=rows[best];
            V p=q.a->p+q.u;
            events.insert(events.end(),{double(q.a-b),double(q.b-b),p.x,p.y,p.z,
                       q.n.x,q.n.y,q.n.z,q.depth,impulse,fraction});
        }
    }
    // Solve residual translation separately so correcting tall stacks adds no energy.
    void separate(){
        // Bottom-up buckets propagate corrections through tall stacks in one sweep.
        std::array<size_t,256> offsets{};
        auto layer=[](const Gap& g){
            return int(clamp(std::min(g.a->p.z,g.b->p.z)*10.+1.,0.,255.));
        };
        for(auto &g:gaps)offsets[layer(g)]++;
        size_t sum=0;
        for(auto& value:offsets){size_t v=value;value=sum;sum+=v;}
        ordered.resize(gaps.size());
        for(auto &g:gaps)ordered[offsets[layer(g)]++]=g;
        for(int k=0;k<40;k++){
            double residual=0;
            for(auto &g:ordered){
                double d=g.target-dot(g.b->p-g.a->p,g.normal);
                if(d<=.000015)continue;
                residual=std::max(residual,d);
                if(d>.0005 && (!impact || abs(g.normal.z)<.8))d+=(impact?.65:.35)*(d-.0005);
                V x=g.normal*d;
                g.a->p=g.a->p-x*g.wa;
                g.b->p=g.b->p+x*g.wb;
            }
            if(residual<.00035)break;
        }
    }
    void floorClamp(Body* b,int count){
        bool flat=count==n+1 && horizontal(b[n]);
        for(int i=0;i<n;++i)if(b[i].im){
            V e=b[i].bounds();
            for(int j=n;j<count;++j){
                V d=positive(b[i].p-b[j].p),h=e+b[j].bounds();
                // Z軸で許容内なら、最小の重なりも必ず許容内。
                if(flat && h.z-d.z<=.00035)continue;
                if(d.x<=h.x && d.y<=h.y && d.z<=h.z)solver.pair(b[i],b[j],true);
            }
        }
    }
    int step(Body* b,int count,double bounce,double friction,int iterations){
        bodyCount=count;
        events.clear();
        double ratio=0;
        for(int i=0;i<n;++i)if(b[i].im){
            auto& a=b[i];
            double h=std::min({a.h[0],a.h[1],a.h[2]});
            double speed=std::sqrt(dot(a.v,a.v))+9.81/120;
            double spin=std::sqrt(dot(a.w,a.w))*std::sqrt(
                a.h[0]*a.h[0]+a.h[1]*a.h[1]+a.h[2]*a.h[2]);
            // Translation of the inscribed sphere and rotation around its
            // centre have separate limits. A fast spin alone still subdivides.
            ratio=std::max(ratio,std::max(speed,spin*2)/(120*h));
        }
        // Refuse steps outside the supported speed range instead of clipping speed.
        if(!std::isfinite(ratio)||ratio>16)return -2;
        int sub=std::max(1,int(std::ceil(ratio)));
        margin=std::max(.018,.115*ratio/sub);
        impact=ratio>.35;
        double dt=1./(120*sub);
        solver.dt=dt;solver.restitution=bounce;solver.friction=friction;
        for(int s=0;s<sub;s++){
            // Resolve the initially touching faces before any angular displacement.
            if(initial){
                for(int i=0;i<count;++i)tensor[i].prepare(b[i]);
                detect(b,count,true);
                for(int r=0;r<3;r++)for(auto& q:solver.contacts)solve(q,b,friction);
                gather(b,0.);
                initial=false;
            }
            for(int i=0;i<n;++i)if(b[i].im){
                b[i].v.z-=9.81*dt;
                b[i].v=b[i].v*(1-.083*dt);
                b[i].w=b[i].w*(1-.22*dt);
                b[i].move(dt);
            }
            for(int i=0;i<count;++i)tensor[i].prepare(b[i]);
            detect(b,count);
            for(int r=0;r<iterations;++r)
                for(auto& q:solver.contacts)solve(q,b,friction);
            gather(b,double(s)/sub);
            separate();
            floorClamp(b,count);
        }
        return sub;
    }
};
API BoxScene* ei_boxes_new(int n){
    if(n<1||n>1024)return nullptr;
    try{return new BoxScene(n);}catch(...){return nullptr;}
}
API void ei_boxes_free(BoxScene* s){delete s;}
API int ei_boxes_events(BoxScene* s,Body* b,int count,int reset,unsigned char* asleep,
                        const double** rows){
    if(!s||!rows||!b||count!=s->n)return -1;
    try{
        auto& f=s->frame;
        f.merge(s->events);
        if(asleep && f.rest(b,count,s->gaps,reset!=0,asleep)){
            // Rebuild constraints with the restored inverse masses immediately.
            // No time advance, second impulse or duplicated contact event.
            s->detect(b,s->bodyCount);
            s->separate();
            s->floorClamp(b,s->bodyCount);
        }
        *rows=f.output.empty()?nullptr:f.output.front().data();
        return int(f.output.size());
    }catch(...){return -1;}
}
API int ei_boxes_step(BoxScene* s,Body* b,int count,double bounce,double friction,
                      int iterations,const double** rows,int* length){
    if(!s||!b||!rows||!length||count<s->n||count>s->n+8||iterations<1||iterations>10)return -1;
    try{
        int sub=s->step(b,count,bounce,friction,iterations);
        *rows=s->events.data(); *length=int(s->events.size()/11);
        return sub;
    }catch(...){return -1;}
}
