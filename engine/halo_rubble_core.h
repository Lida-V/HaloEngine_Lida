// Copyright (c) 2026 Lida
// VX13. Independent OBB bodies. Rows are owned by the caller, including rewind state.
#pragma once
#include <cmath>
#include <algorithm>
#include <vector>
using std::abs;
using std::clamp;

struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s)const{return {x*s,y*s,z*s};}
};
static double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static V unit(V v){return v*(1/std::sqrt(std::max(1e-30,dot(v,v))));}
static V positive(V v){return {abs(v.x),abs(v.y),abs(v.z)};}
static double sign(double x){return x>=0?1:-1;}
struct Body {
    V p,v,w,r[3];
    double h[3],im;
    double load;
    V impulse;
    double count;
    V inverse(V x)const{
        if(im==0)return {};
        V out{};
        for(int i=0;i<3;i++){
            double a=h[(i+1)%3],b=h[(i+2)%3];
            out=out+r[i]*(3*im*dot(x,r[i])/(a*a+b*b));
        }
        return out;
    }
    double extent(V axis)const{
        return h[0]*abs(dot(r[0],axis))+h[1]*abs(dot(r[1],axis))+h[2]*abs(dot(r[2],axis));
    }
    V bounds()const{return positive(r[0])*h[0]+positive(r[1])*h[1]+positive(r[2])*h[2];}
    void kick(V j,V arm){
        v=v+j*im;
        w=w+inverse(cross(arm,j));
    }
    void move(double dt){
        p=p+v*dt;
        double a=std::sqrt(dot(w,w))*dt;
        if(a>1e-10){
            V k=unit(w);
            double c=std::cos(a),s=std::sin(a);
            for(auto &x:r)x=x*c+cross(k,x)*s+k*((1-c)*dot(k,x));
        }
        r[0]=unit(r[0]); r[2]=unit(cross(r[0],r[1])); r[1]=cross(r[2],r[0]);
    }
};
static_assert(sizeof(Body)==27*sizeof(double),"rubble row");
struct Constraint {
    Body *a,*b;
    V u,v,n,t,l;
    double mn,mt,ml,bias,jn=0,jt=0,jl=0,depth=0;
    V relative()const{return b->v+cross(b->w,v)-a->v-cross(a->w,u);}
    double mass(V dir)const{
        V x=cross(u,dir),y=cross(v,dir);
        return 1/(a->im+b->im+dot(x,a->inverse(x))+dot(y,b->inverse(y)));
    }
    void apply(V j){
        a->kick(j*(-1),u);
        b->kick(j,v);
    }
    void solve(double friction){
        double f=std::max(0.,jn+(bias-dot(relative(),n))*mn);
        apply(n*(f-jn)); jn=f;
        V vel=relative();
        double x=jt-mt*dot(vel,t),y=jl-ml*dot(vel,l);
        double limit=friction*f, mag=x*x+y*y;
        if(mag>limit*limit){
            double q=limit/std::sqrt(mag);
            x*=q; y*=q;
        }
        apply(t*(x-jt)+l*(y-jl)); jt=x; jl=y;
    }
};
struct Solver {
    double dt,restitution,friction;
    std::vector<Constraint> contacts;
    void point(Body &a,Body &b,V p,V normal,double penetration){
        V t=unit(cross(normal,abs(normal.z)<.8?V{0,0,1}:V{1,0,0}));
        Constraint q{&a,&b,p-a.p,p-b.p,normal,t,cross(normal,t)};
        q.depth=std::max(0.,penetration);
        q.mn=q.mass(normal); q.mt=q.mass(t); q.ml=q.mass(q.l);
        double speed=-dot(q.relative(),normal);
        double correction=clamp(.18*(penetration-.0006)/dt,0.,1.2);
        q.bias=std::max(correction,speed>.65?restitution*speed:0.);
        contacts.push_back(q);
    }
    // Incident face clipped by four side planes of the reference face.
    void face(Body &a,Body &b,V n,int ref){
        int inc=0;
        for(int i=1;i<3;i++)if(abs(dot(n,b.r[i]))>abs(dot(n,b.r[inc])))inc=i;
        V center=b.p-b.r[inc]*(sign(dot(n,b.r[inc]))*b.h[inc]);
        int j=(inc+1)%3,k=(inc+2)%3;
        V u=b.r[j]*b.h[j],v=b.r[k]*b.h[k];
        V poly[12]={center-u-v,center+u-v,center+u+v,center-u+v},out[12];
        int count=4;
        for(int i=0;i<3;i++)if(i!=ref)for(int side:{-1,1}){
            V axis=a.r[i]*side;
            int m=0;
            for(int s=0;s<count;s++){
                V p=poly[s],q=poly[(s+1)%count];
                double x=dot(p-a.p,axis)-a.h[i],y=dot(q-a.p,axis)-a.h[i];
                if(x<=0)out[m++]=p;
                if((x<=0)!=(y<=0))out[m++]=p+(q-p)*(x/(x-y));
            }
            std::copy(out,out+m,poly); count=m;
        }
        for(int i=0;i<count;i++){
            double d=a.h[ref]-dot(poly[i]-a.p,n);
            if(d>=-1e-8)point(a,b,poly[i]+n*(d*.5),n,d);
        }
    }
    static V edge(Body &b,V n,int i){
        V p=b.p;
        for(int j=0;j<3;j++)if(j!=i)p=p+b.r[j]*(b.h[j]*sign(dot(b.r[j],n)));
        return p;
    }
    struct Plane { V normal; double depth; };
    void pair(Body &a,Body &b,bool project=false,Plane* nearPlane=nullptr,double margin=0.){
        V delta=b.p-a.p,n{};
        double best=1e20;
        int feature=-1;
        auto axis=[&](V x,int id){
            double s=dot(x,x);
            if(s<1e-12)return true;
            x=x*(1/std::sqrt(s));
            double dir=dot(x,delta);
            double overlap=a.extent(x)+b.extent(x)-abs(dir);
            if(overlap < -margin)return false;
            if(overlap+(id>=6?.0001:0)<best){
                best=overlap; feature=id; n=x*sign(dir);
            }
            return true;
        };
        for(int i=0;i<3;i++)if(!axis(a.r[i],i)||!axis(b.r[i],3+i))return;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)
            if(!axis(cross(a.r[i],b.r[j]),6+3*i+j))return;
        resolve(a,b,n,best,feature,project,nearPlane);
    }
    void resolve(Body &a,Body &b,V n,double best,int feature,bool project,Plane* nearPlane){
        if(nearPlane)*nearPlane={n,best};
        if(best<(nearPlane ? -1.e-9 : 0.))return;
        // Translation-only correction at fixed walls. Retain a small overlap for
        // the restitution impulse in the next velocity solve, without adding energy.
        if(project){
            if(best>.00035)a.p=a.p-n*(best-.00035);
            return;
        }
        if(feature<3)face(a,b,n,feature);
        else if(feature<6)face(b,a,n*(-1),feature-3);
        else{
            int i=(feature-6)/3,j=(feature-6)%3;
            V p=edge(a,n,i),q=edge(b,n*(-1),j);
            V x=a.r[i],y=b.r[j],d=q-p;
            double c=dot(x,y);
            double s=clamp((dot(x,d)-c*dot(y,d))/(1-c*c),-a.h[i],a.h[i]);
            double t=clamp(c*s-dot(y,d),-b.h[j],b.h[j]);
            point(a,b,(p+x*s+q+y*t)*.5,n,best);
        }
    }
    void step(Body *b,int count){
        std::vector<V> bounds(count);
        for(int i=0;i<count;i++){
            Body &a=b[i];
            bounds[i]=a.bounds();
            if(!a.im)continue;
            a.v.z-=9.81*dt;
            a.v=a.v*(1-.083*dt);
            a.w=a.w*(1-.22*dt);
        }
        contacts.clear();
        for(int i=0;i<count;i++)for(int j=i+1;j<count;j++){
            if(!b[i].im&&!b[j].im)continue;
            V d=positive(b[i].p-b[j].p),e=bounds[i]+bounds[j];
            if(d.x<=e.x&&d.y<=e.y&&d.z<=e.z)pair(b[i],b[j]);
        }
        for(int i=0;i<10;i++)for(auto &q:contacts)q.solve(friction);
        for(auto &q:contacts)if(q.jn>0){
            q.a->count++; q.b->count++;
            V j=q.n*q.jn;
            q.a->load+=q.jn; q.b->load+=q.jn;
            q.a->impulse=q.a->impulse-j; q.b->impulse=q.b->impulse+j;
        }
        for(int i=0;i<count;i++)if(b[i].im){
            b[i].move(dt);
            V extent=b[i].bounds();
            for(int j=0;j<count;j++)if(!b[j].im){
                V d=positive(b[i].p-b[j].p),e=extent+bounds[j];
                if(d.x<=e.x&&d.y<=e.y&&d.z<=e.z)pair(b[i],b[j],true);
            }
        }
    }
};
