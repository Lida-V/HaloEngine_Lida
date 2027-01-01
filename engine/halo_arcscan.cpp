// AP08. Swept bounds for skinned GLB triangles. Reuse the engine BVH and intersection predicate.
#include "halo_pierce.cpp"
#include <array>
namespace arc {
struct Counts {
    uint64_t boxes=0, separated=0, coarse=0, inner=0, unresolved=0, touch=0;
    int i=-1,j=-1,t=-1;
};
static V3 mul(const double*m,V3 a) {
    return {m[0]*a.x+m[1]*a.y+m[2]*a.z+m[3],
            m[4]*a.x+m[5]*a.y+m[6]*a.z+m[7],
            m[8]*a.x+m[9]*a.y+m[10]*a.z+m[11]};
}
static V3 add(V3 a,V3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static V3 scale(V3 a,double f){return {a.x*f,a.y*f,a.z*f};}
static double len(V3 x){return std::sqrt(dot(x,x));}

// A constant separating direction with positive margin at both ends excludes
// intersection throughout a segment, provided each arc stays within its tube.
static bool axis(const V3*p,const V3*q,V3 n,double r){
    double l=dot(n,n);
    if(l<1e-40) return false;
    double gap=r*std::sqrt(l);
    auto margin=[&](const V3*x,double sign) {
        V3 origin=x[0];
        double a=std::max({0.,sign*dot(sub(x[1],origin),n),sign*dot(sub(x[2],origin),n)});
        for(int i=3;i<6;i++) if(sign*dot(sub(x[i],origin),n)<=a+gap)return false;
        return true;
    };
    return (margin(p,1.)&&margin(q,1.))||(margin(p,-1.)&&margin(q,-1.));
}
static bool clear(const V3*p,const V3*q,double r){
    if(axis(p,q,{1,0,0},r)||axis(p,q,{0,1,0},r)||axis(p,q,{0,0,1},r))return true;
    V3 u[6];
    for(int i=0;i<6;++i){
        int j=i%3==2?i-2:i+1;
        u[i]=add(sub(p[j],p[i]),sub(q[j],q[i]));
    }
    if(axis(p,q,cro(u[0],u[1]),r)||axis(p,q,cro(u[3],u[4]),r))return true;
    for(int i=0;i<3;i++)for(int j=3;j<6;j++)if(axis(p,q,cro(u[i],u[j]),r))return true;
    return false;
}
struct Scan{
    Mesh&m;
    int nv,n;
    const V3*poses;
    const double*r;
    const int*fixed;
    const V3 *start,*end;
    const int *joint;
    const double *weight;

    // Equality of the full trajectory on this interval, not just the sampled poses.
    bool same(int i,int j)const{
        return !std::memcmp(start+i,start+j,sizeof(V3))&&!std::memcmp(end+i,end+j,sizeof(V3))
            && !std::memcmp(joint+4*i,joint+4*j,4*sizeof(int))
            && !std::memcmp(weight+4*i,weight+4*j,4*sizeof(double));
    }
    // A separating plane through the shared point may move with the point.
    static bool pointSide(const V3*x,const V3*y,V3 w,double pad){
        double tol=len(w)*pad;
        for(auto p:{x,y})for(int k=0;k<4;k++){
            if(dot(p[k],w)*(k<2?1.:-1.)<=tol)return false;
        }
        return true;
    }
    static bool one(const V3*x,const V3*y,double pad){
        V3 u[4];
        for(int k=0;k<4;k++)u[k]=unit(add(x[k],y[k]));
        V3 a=add(u[0],u[1]),b=add(u[2],u[3]);
        return pointSide(x,y,sub(unit(a),unit(b)),pad)
            ||pointSide(x,y,a,pad)||pointSide(x,y,scale(b,-1),pad);
    }
    // cross(e(t),u(t)) differs from the linear interpolation of the two
    // cross products by at most |de x du|/4 plus the curvature envelopes.
    static bool two(const V3*x,const V3*y,double pad){
        V3 a[2],b[2]; double err[2];
        for(int k=0;k<2;k++){
            a[k]=cro(x[0],x[k+1]);b[k]=cro(y[0],y[k+1]);
            err[k]=.25*len(cro(sub(y[0],x[0]),sub(y[k+1],x[k+1])))
                +pad*(std::max(len(x[0]),len(y[0]))+std::max(len(x[k+1]),len(y[k+1]))+pad);
        }
        V3 w=sub(unit(add(a[0],b[0])),unit(add(a[1],b[1])));
        return std::min(dot(w,a[0]),dot(w,b[0]))>len(w)*err[0]
            && std::max(dot(w,a[1]),dot(w,b[1]))<-len(w)*err[1];
    }
    bool touch(const int*a,const int*b)const{
        int match[2],ma=0,mb=0,count=0;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            if(!same(a[i],b[j]))continue;
            if(count==2||(ma&(1<<i))||(mb&(1<<j)))return false;
            match[count++]=a[i];ma|=1<<i;mb|=1<<j;
        }
        if(!count)return false;
        int ids[4],size=0;
        if(count==2)ids[size++]=match[1];
        for(int i=0;i<3;i++)if(!(ma&(1<<i)))ids[size++]=a[i];
        for(int i=0;i<3;i++)if(!(mb&(1<<i)))ids[size++]=b[i];
        double pad=0;
        for(int k=0;k<size;k++)pad=std::max(pad,r[match[0]]+r[ids[k]]);
        V3 u[2][4];
        for(int s=0;s<=n;s++){
            const V3*v=poses+(size_t)s*nv;
            for(int k=0;k<size;k++)u[s%2][k]=sub(v[ids[k]],v[match[0]]);
            if(s&&!(count==1?one(u[0],u[1],pad):two(u[0],u[1],pad)))return false;
        }
        return true;
    }

    // Boxes at start, midpoint and end with an acceleration envelope per half.
    struct Band { double lo[3][3],hi[3][3]; };
    std::vector<Band> bands;
    void prepare(){
        bands.resize(m.n.size());
        for(int i=int(m.n.size())-1;i>=0;--i){
            const Node&d=m.n[i]; Band&v=bands[i];
            if(d.left>=0){
                const Band&a=bands[d.left],&b=bands[d.left+1];
                for(int t=0;t<3;t++)for(int k=0;k<3;k++){
                    v.lo[t][k]=std::min(a.lo[t][k],b.lo[t][k]);
                    v.hi[t][k]=std::max(a.hi[t][k],b.hi[t][k]);
                }
            }else{
                for(int t=0;t<3;t++)for(int k=0;k<3;k++){v.lo[t][k]=1e300;v.hi[t][k]=-1e300;}
                for(int j=d.a;j<d.b;j++)for(int l=0;l<3;l++){
                    int id=m.T[3*m.order[j]+l];
                    double pad=r[id]*(n/2)*(n/2);
                    for(int t=0;t<3;t++){
                        V3 p=poses[(size_t)t*(n/2)*nv+id];
                        double u[]={p.x,p.y,p.z};
                        for(int k=0;k<3;k++){
                            v.lo[t][k]=std::min(v.lo[t][k],u[k]-pad);
                            v.hi[t][k]=std::max(v.hi[t][k],u[k]+pad);
                        }
                    }
                }
            }
        }
    }
    bool apart_time(int i,int j)const{
        const Band&a=bands[i],&b=bands[j];
        bool first=false,last=false;
        for(int k=0;k<3;k++){
            if(a.hi[1][k]<b.lo[1][k]){
                first|=a.hi[0][k]<b.lo[0][k];last|=a.hi[2][k]<b.lo[2][k];
            }else if(b.hi[1][k]<a.lo[1][k]){
                first|=b.hi[0][k]<a.lo[0][k];last|=b.hi[2][k]<a.lo[2][k];
            }
        }
        return first&&last;
    }
    void load(V3*p,int s,const int*a,const int*b)const{
        const V3*v=poses+(size_t)s*nv;
        for(int k=0;k<3;k++){p[k]=v[a[k]];p[3+k]=v[b[k]];}
    }
    // Return -1 for clear, -2 for unresolved, otherwise an observed crossing tick.
    int refine(int i,int j,const V3*x,const V3*y,int s,int e,double margin)const{
        if(clear(x,y,margin*(e-s)*(e-s)))return -1;
        if(e-s==1)return -2;
        int mid=(s+e)/2;
        Hit h;
        if(pair(m,reinterpret_cast<const double*>(poses+(size_t)mid*nv),i,j,h))return mid;
        V3 z[6];load(z,mid,&m.T[3*i],&m.T[3*j]);
        int a=refine(i,j,x,z,s,mid,margin);
        if(a>=0)return a;
        int b=refine(i,j,z,y,mid,e,margin);
        return b==-1?a:b;
    }
    void examine(int i,int j,Counts&c){
        const int*a=&m.T[3*i],*b=&m.T[3*j];
        if(m.G[i]==m.G[j]){
            for(int k=0;k<3;k++)for(int l=0;l<3;l++)if(a[k]==b[l])return;
        }
        c.boxes++;
        // If all six vertices follow one rigid bone without a morph change,
        // a separating plane rotates with them. A tangency is still unresolved.
        if(fixed[i]>=0&&fixed[i]==fixed[j]){
            V3 v[6];load(v,0,a,b);
            if(clear(v,v,2e-10)){c.separated++;return;}
            Hit h;
            if(pair(m,reinterpret_cast<const double*>(poses),i,j,h))c.coarse++;
            else if(m.G[i]==m.G[j]&&touch(a,b))c.touch++;
            else c.unresolved++;
            return;
        }
        double margin=std::max({r[a[0]],r[a[1]],r[a[2]]})+std::max({r[b[0]],r[b[1]],r[b[2]]});
        V3 x[6],y[6],z[6];
        load(x,0,a,b);load(y,n,a,b);
        if(clear(x,y,margin*n*n)){c.separated++;return;}
        load(z,n/2,a,b);
        int u=refine(i,j,x,z,0,n/2,margin);
        int v=refine(i,j,z,y,n/2,n,margin);
        if(u==-1&&v==-1){c.separated++;return;}
        Hit h;
        for(int t:{0,n/2,n}){
            if(pair(m,reinterpret_cast<const double*>(poses+(size_t)t*nv),i,j,h)){
                c.coarse++;return;
            }
        }
        int first=u>=0?u:v;
        if(first>=0){c.inner++;if(c.i<0||i<c.i||(i==c.i&&j<c.j)){c.i=i;c.j=j;c.t=first;}}
        else if(m.G[i]==m.G[j]&&touch(a,b))c.touch++;
        else c.unresolved++;
    }
    void walk(int i,int j,Counts*stats,int depth,std::vector<std::pair<int,int>>*jobs){
        const Node &a=m.n[i],&b=m.n[j];
        if(!a.reach.hit(b.own)||apart(a,b)||(i!=j&&apart_time(i,j)))return;
        if(jobs&&depth>=15){jobs->emplace_back(i,j);return;}
        if(i==j&&a.left>=0){
            walk(a.left,a.left,stats,depth+2,jobs);
            walk(a.left,a.left+1,stats,depth+2,jobs);
            walk(a.left+1,a.left+1,stats,depth+2,jobs);
        }else if(a.left>=0&&(b.left<0||a.b-a.a>=b.b-b.a)){
            walk(a.left,j,stats,depth+1,jobs);walk(a.left+1,j,stats,depth+1,jobs);
        }else if(b.left>=0){
            walk(i,b.left,stats,depth+1,jobs);walk(i,b.left+1,stats,depth+1,jobs);
        }else if(jobs)jobs->emplace_back(i,j);
        else for(int k=a.a;k<a.b;k++)for(int l=i==j?k+1:b.a;l<b.b;l++){
            int u=m.order[k],v=m.order[l];if(u>v)std::swap(u,v);
            int g=m.G[u]*m.ng+m.G[v];
            if(!m.mask[g])continue;
            const double*p=&m.box[6*u],*q=&m.box[6*v];
            if(p[0]>q[3]||p[1]>q[4]||p[2]>q[5]||p[3]<q[0]||p[4]<q[1]||p[5]<q[2])continue;
            examine(u,v,stats[g]);
        }
    }
};
}
// speed contains cumulative angular speed and maximum joint acceleration per frame.
API int ha_run3(void*handle,int nv,int nj,int n,const int*joint,const double*weights,
               const double*inv,const double*speed,const double*mat,const V3*start,const V3*end,
               const V3*drift,int threads,int64_t*out,double*maxerr,int64_t*contacts){
    using namespace arc;
    if(!handle||nv<1||nj<1||n<2||n>32||n%2||threads<1||threads>32)return -1;
    try {
        Mesh&m=*(Mesh*)handle;
        std::vector<V3> poses((size_t)nv*(n+1));
        std::vector<double> radius(nv);
        std::vector<int> rigid(nv,-1),fixed(m.nt,-1);
        std::vector<std::array<double,6>> bb(nv);
        *maxerr=0;
        for(int i=0;i<nv;i++){
            V3 x=start[i],y=end[i];
            double acc=0;
            for(int k=4*i;k<4*i+4;k++){
                if(!weights[k])continue;
                int j=joint[k];if(j<0||j>=nj)return -2;
                if(weights[k]==1.&&x.x==y.x&&x.y==y.y&&x.z==y.z)
                    rigid[i]=j;
                V3 a=mul(inv+j*12,x),b=mul(inv+j*12,y);
                double w=speed[2*j];
                acc+=std::abs(weights[k])*(speed[2*j+1]+w*(w*std::max(len(a),len(b))+2*len(sub(b,a))));
            }
            double r=acc/(8.*n*n)+1e-10;
            radius[i]=r;*maxerr=std::max(*maxerr,r);
            auto&box=bb[i];box={1e300,1e300,1e300,-1e300,-1e300,-1e300};
            for(int s=0;s<=n;s++){
                double t=double(s)/n;
                V3 v=add(scale(x,1-t),scale(y,t)),p={};
                for(int k=4*i;k<4*i+4;k++)if(weights[k])
                    p=add(p,scale(mul(mat+12*((size_t)s*nj+joint[k]),v),weights[k]));
                poses[(size_t)s*nv+i]=p;
                V3 z=sub(p,scale(*drift,t));
                double u[]={z.x,z.y,z.z};
                for(int j=0;j<3;j++){box[j]=std::min(box[j],u[j]-r);box[j+3]=std::max(box[j+3],u[j]+r);}
            }
        }
        m.box.resize((size_t)m.nt*6);
        for(int i=0;i<m.nt;i++)for(int k=0;k<6;k++){
            int*a=&m.T[3*i];if(*std::max_element(a,a+3)>=nv)return -3;
            auto p=bb[a[0]][k],q=bb[a[1]][k],r=bb[a[2]][k];
            m.box[6*i+k]=k<3?std::min({p,q,r}):std::max({p,q,r});
        }
        if(m.n.empty()||refit(m)>1.35*m.built){build(m);m.built=refit(m);}
        for(int i=0;i<nv;i++)if(rigid[i]>=0){
            int count=0;
            for(int k=4*i;k<4*i+4;k++)count+=weights[k]!=0;
            if(count!=1)rigid[i]=-1;
        }
        for(int i=0;i<m.nt;i++){
            const int*a=&m.T[3*i];
            if(rigid[a[0]]==rigid[a[1]]&&rigid[a[0]]==rigid[a[2]])fixed[i]=rigid[a[0]];
        }
        Scan scan{m,nv,n,poses.data(),radius.data(),fixed.data(),start,end,joint,weights};
        std::vector<std::pair<int,int>> jobs;
        scan.prepare();
        scan.walk(0,0,nullptr,0,&jobs);
        int groups=m.ng*m.ng;
        std::vector<Counts> stats(threads*groups);
        std::atomic<size_t> cursor{0};
        std::vector<std::thread> pool;
        for(int t=0;t<threads;t++)pool.emplace_back([&,t](){
            for(size_t q;(q=cursor++)<jobs.size();)scan.walk(jobs[q].first,jobs[q].second,&stats[t*groups],0,nullptr);
        });
        for(auto&t:pool)t.join();
        for(int i=0;i<groups;i++){
            contacts[i]=0;
            int64_t*p=out+8*i;
            std::fill(p,p+5,0);p[5]=p[6]=p[7]=-1;
            for(int t=0;t<threads;t++){
                const Counts&c=stats[t*groups+i];
                contacts[i]+=c.touch;
                p[0]+=c.boxes;p[1]+=c.separated;p[2]+=c.coarse;p[3]+=c.inner;p[4]+=c.unresolved;
                if(c.i>=0&&(p[5]<0||c.i<p[5]||(c.i==p[5]&&c.j<p[6]))){p[5]=c.i;p[6]=c.j;p[7]=c.t;}
            }
        }
        return 0;
    }catch(...){return -4;}
}
