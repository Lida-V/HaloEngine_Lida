// Copyright (c) 2026 Lida
// 水膜の網目。位置の平均化は描画用の写しで行い、水量・運動には触れない。
namespace crest_sheet {
struct V {
    double x=0,y=0,z=0;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(double b) const {return {x*b,y*b,z*b};}
    double len2() const {return x*x+y*y+z*z;}
};
struct Point {V p,v;};
struct Tri {int i[3];};
struct Edge {int a,b,index;};
using Points=std::vector<Point>;
using Tris=std::vector<Tri>;

// 同じ端点の2辺を相殺。始点ごとの短いリストで、毎回の全辺のソートを省く。
static std::vector<Edge> boundary(const Tris& tri,int n) {
    struct Link {int edge,next,other,count;};
    std::vector<int> heads(n,-1);
    std::vector<Link> list;list.reserve(tri.size()*2);
    for(int k=0;k<int(tri.size());++k)for(int j=0;j<3;++j){
        int a=tri[k].i[j],b=tri[k].i[(j+1)%3];
        if(a>b)std::swap(a,b);
        int e=heads[a];
        while(e>=0 && list[e].other!=b)e=list[e].next;
        if(e>=0)++list[e].count;
        else{
            list.push_back({k*3+j,heads[a],b,1});
            heads[a]=int(list.size())-1;
        }
    }
    std::vector<Edge> out;
    for(auto l:list)if(l.count==1){
        auto& t=tri[l.edge/3];
        out.push_back({t.i[l.edge%3],t.i[(l.edge+1)%3],l.edge});
    }
    return out;
}

static void refine(Points& p,Tris& tri){
    auto edges=boundary(tri,int(p.size()));
    if(edges.empty() || tri.size()+edges.size()>10922)return;
    int n=int(p.size());
    std::vector<V> sum(n);
    std::vector<int> degree(n), split(tri.size()*3,-1);
    p.reserve(n+edges.size());
    for(auto e:edges){
        ++degree[e.a];++degree[e.b];
        sum[e.a]=sum[e.a]+p[e.b].p;sum[e.b]=sum[e.b]+p[e.a].p;
        split[e.index]=int(p.size());
        p.push_back({(p[e.a].p+p[e.b].p)*.5,(p[e.a].v+p[e.b].v)*.5});
    }
    for(int j=0;j<n;j++)if(degree[j]==2)p[j].p=p[j].p*.75+sum[j]*.125;
    // 透ける面の順番も従来と同じにする。
    Tris sections[8];
    for(int k=0;k<int(tri.size());k++){
        int* m=split.data()+k*3;
        int count=(m[0]>=0)+(m[1]>=0)+(m[2]>=0);
        if(!count){sections[0].push_back(tri[k]);continue;}
        int j=0;
        if(count==2){while(m[j]>=0)j++;j=(j+1)%3;}
        else while(m[j]<0)j++;
        int u=m[j],w=m[(j+1)%3],x=m[(j+2)%3];
        int* v=tri[k].i;
        int a=v[j],b=v[(j+1)%3],c=v[(j+2)%3];
        if(count<=2)sections[1].push_back({a,u,c});
        if(count==1)sections[2].push_back({u,b,c});
        if(count>=2)sections[3].push_back({u,b,w});
        if(count==2)sections[4].push_back({u,w,c});
        if(count==3){
            sections[5].push_back({a,u,x});
            sections[6].push_back({x,w,c});
            sections[7].push_back({u,w,x});
        }
    }
    tri.clear();
    for(auto& group:sections)tri.insert(tri.end(),group.begin(),group.end());
}

static int build(int n,double dx,const double* q,const int64_t* keys,uint8_t* covered,float* out){
    std::vector<int> ids;
    for(int i=0;i<n;++i)if(keys[i]>=0)ids.push_back(i);
    if(ids.size()<4)return 0;
    std::sort(ids.begin(),ids.end(),[&](int a,int b){
        if(keys[a]!=keys[b])return keys[a]<keys[b];
        if(q[a*8+3]!=q[b*8+3])return q[a*8+3]>q[b*8+3];
        return a<b;
    });
    ids.erase(std::unique(ids.begin(),ids.end(),[&](int a,int b){return keys[a]==keys[b];}),ids.end());
    Points p;
    for(int i:ids){
        const double* r=q+8*i;
        p.push_back({{r[0],r[1],r[2]},{r[4],r[5],r[6]}});
    }
    Tris tri;
    int size=int(p.size()),k=0;
    double max2=(dx*3.4)*(dx*3.4);
    for(int i=0;i+1<size;i++){
        int64_t key=keys[ids[i]];
        if(keys[ids[i+1]]!=key+1)continue;
        while(k<size && keys[ids[k]]<key+1024)k++;
        if(k+1>=size)break;
        if(keys[ids[k]]!=key+1024||keys[ids[k+1]]!=key+1025)continue;
        if((p[i].p-p[i+1].p).len2()>=max2 || (p[i+1].p-p[k+1].p).len2()>=max2 ||
           (p[k+1].p-p[k].p).len2()>=max2 || (p[k].p-p[i].p).len2()>=max2)continue;
        tri.push_back({i,i+1,k+1});tri.push_back({k+1,k,i});
        if(tri.size()>=10922)break;
    }
    if(tri.empty())return 0;
    std::vector<int> deg(size);
    for(auto& t:tri)for(int i:t.i){++deg[i];covered[ids[i]]=1;}
    for(int it=0;it<2;it++){
        std::vector<V> sum(size);
        for(auto& t:tri){
            V center=(p[t.i[0]].p+p[t.i[1]].p+p[t.i[2]].p)*(1./3.);
            for(int i:t.i)sum[i]=sum[i]+center;
        }
        for(int i=0;i<size;i++)if(deg[i])p[i].p=p[i].p*.3+sum[i]*(.7/deg[i]);
    }
    refine(p,tri);refine(p,tri);
    std::vector<int> rim(p.size());
    for(auto e:boundary(tri,int(p.size())))rim[e.a]=1;
    std::vector<V> normals(p.size());
    for(auto& t:tri){
        Point a=p[t.i[0]];
        V u=p[t.i[1]].p-a.p,v=p[t.i[2]].p-a.p;
        V f={u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};
        if(f.len2()<=1e-18){t.i[0]=-1;continue;}
        double d=std::sqrt(a.v.x*a.v.x+a.v.y*a.v.y);
        if(f.z*d-(f.x*a.v.x+f.y*a.v.y)*a.v.z/std::max(.01,d)<0)f=f*(-1.);
        for(int i:t.i)normals[i]=normals[i]+f;
    }
    for(auto& v:normals)v=v.len2()<1e-24 ? V{0,0,1} : v*(1/std::sqrt(v.len2()));
    int count=0;
    for(auto& t:tri)if(t.i[0]>=0)for(int i:t.i){
        auto& a=p[i];auto& normal=normals[i];
        float* r=out+8*count++;
        r[0]=float(a.p.x);r[1]=float(a.p.y);r[2]=float(a.p.z);
        r[3]=float(.08+.36*std::clamp(-a.v.z,0.,1.)+.18*rim[i]);
        r[4]=float(normal.x);r[5]=float(normal.y);r[6]=float(normal.z);r[7]=float(rim[i]);
    }
    return count;
}
}
API int hr_crest_sheet(int n,double dx,const double* q,const int64_t* keys,uint8_t* covered,float* out,int capacity) try {
    if(n<0||n>8192||!q||!keys||!covered||!out||capacity<32766||!(dx>0))return -1;
    return crest_sheet::build(n,dx,q,keys,covered,out);
} catch(...){return -1;}
