// Copyright (c) 2026 Lida
// MP25・26。動く面どうしの交差。判定は halo/quality/cross.py の crossing と同じ式（倍精度、EPS=3e-6）。
// 箱の木は組み替えず、毎コマ箱だけ作り直す。組の可否は領域（最大256）の表で決め、木の途中でも切る。
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
static const double EPS = 3e-6;
struct V3 { double x,y,z; };
static inline V3 sub(V3 a,V3 b){ return {a.x-b.x,a.y-b.y,a.z-b.z}; }
static inline V3 cro(V3 a,V3 b){ return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
static inline double dot(V3 a,V3 b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline V3 unit(V3 a){ double n=std::sqrt(dot(a,a)); if(n<1e-12) n=1e-12; return {a.x/n,a.y/n,a.z/n}; }
struct Bits { uint64_t w[4]={0,0,0,0};
  void set(int i){ w[i>>6]|=1ull<<(i&63); }
  void add(const Bits&b){ for(int k=0;k<4;k++) w[k]|=b.w[k]; }
  bool hit(const Bits&b) const { return (w[0]&b.w[0])||(w[1]&b.w[1])||(w[2]&b.w[2])||(w[3]&b.w[3]); } };
struct Node { double lo[3],hi[3]; int a,b,left; Bits own,reach; bool live=true; };   // left<0 は葉（a〜b の三角）
struct Hit { int i,j; double p[6],len,depth; };
struct Mesh { int nt,ng; std::vector<int> T,G,W,order; std::vector<uint8_t> mask; std::vector<Node> n; std::vector<Bits> allow;
  std::vector<double> box; double built=0;
  std::vector<uint8_t> live;      // 空でなければ、印のある面が関わる組だけを調べる（hp_live）
  std::vector<std::vector<Hit>> out; };      // out は hp_many の結果。区切りごと

static void boxes(Mesh&m,const double*V){
  m.box.resize(6*(size_t)m.nt);
  for(int t=0;t<m.nt;t++){ double*b=&m.box[6*(size_t)t]; for(int k=0;k<3;k++){ b[k]=1e300; b[k+3]=-1e300; }
    for(int c=0;c<3;c++){ const double*p=V+3*(size_t)m.T[3*(size_t)t+c]; for(int k=0;k<3;k++){ b[k]=std::min(b[k],p[k]); b[k+3]=std::max(b[k+3],p[k]); } } } }
static double refit(Mesh&m){
  double cost=0;
  for(int i=(int)m.n.size()-1;i>=0;i--){ Node&d=m.n[i];
    for(int k=0;k<3;k++){ d.lo[k]=1e300; d.hi[k]=-1e300; }
    if(d.left<0){ for(int q=d.a;q<d.b;q++){ const double*b=&m.box[6*(size_t)m.order[q]]; for(int k=0;k<3;k++){ d.lo[k]=std::min(d.lo[k],b[k]); d.hi[k]=std::max(d.hi[k],b[k+3]); } } }
    else for(int c=0;c<2;c++){ const Node&e=m.n[d.left+c]; for(int k=0;k<3;k++){ d.lo[k]=std::min(d.lo[k],e.lo[k]); d.hi[k]=std::max(d.hi[k],e.hi[k]); } }
    double x=d.hi[0]-d.lo[0],y=d.hi[1]-d.lo[1],z=d.hi[2]-d.lo[2]; cost+=x*y+y*z+z*x; }
  return cost; }
static void flags(Mesh&m){
  for(int i=(int)m.n.size()-1;i>=0;i--){ Node&d=m.n[i]; d.live=m.live.empty(); if(d.live) continue;
    if(d.left<0){ for(int q=d.a;q<d.b&&!d.live;q++) d.live=m.live[m.order[q]]!=0; } else d.live=m.n[d.left].live||m.n[d.left+1].live; } }
static void build(Mesh&m){
  m.n.clear(); m.order.resize(m.nt); for(int i=0;i<m.nt;i++) m.order[i]=i;
  Node r; r.a=0; r.b=m.nt; r.left=-1; m.n.push_back(r);
  for(size_t i=0;i<m.n.size();i++){ int a=m.n[i].a,b=m.n[i].b;
    if(b-a<=4) continue;
    double lo[3]={1e300,1e300,1e300},hi[3]={-1e300,-1e300,-1e300};
    for(int q=a;q<b;q++){ const double*x=&m.box[6*(size_t)m.order[q]]; for(int k=0;k<3;k++){ double c=x[k]+x[k+3]; lo[k]=std::min(lo[k],c); hi[k]=std::max(hi[k],c); } }
    int k=0; for(int c=1;c<3;c++) if(hi[c]-lo[c]>hi[k]-lo[k]) k=c;
    int mid=(a+b)/2; const double*B=m.box.data();
    std::nth_element(m.order.begin()+a,m.order.begin()+mid,m.order.begin()+b,[=](int u,int v){ double x=B[6*(size_t)u+k]+B[6*(size_t)u+k+3],y=B[6*(size_t)v+k]+B[6*(size_t)v+k+3]; return x<y||(x==y&&u<v); });
    Node l=m.n[i],g=m.n[i]; l.b=mid; g.a=mid; l.left=g.left=-1; m.n[i].left=(int)m.n.size(); m.n.push_back(l); m.n.push_back(g); }
  for(int i=(int)m.n.size()-1;i>=0;i--){ Node&d=m.n[i]; d.own=Bits(); d.reach=Bits();
    if(d.left<0) for(int q=d.a;q<d.b;q++){ int g=m.G[m.order[q]]; d.own.set(g); d.reach.add(m.allow[g]); }
    else { d.own.add(m.n[d.left].own); d.own.add(m.n[d.left+1].own); d.reach.add(m.n[d.left].reach); d.reach.add(m.n[d.left+1].reach); } }
  flags(m); }

static bool span(const V3*X,const double*d,V3 L,double&lo,double&hi){
  double t[3]; bool z[3]; lo=1e300; hi=-1e300;
  for(int i=0;i<3;i++){ t[i]=dot(X[i],L); z[i]=std::fabs(d[i])<EPS; if(z[i]){ lo=std::min(lo,t[i]); hi=std::max(hi,t[i]); } }
  for(int i=0;i<3;i++){ int j=(i+1)%3; if(!z[i]&&!z[j]&&d[i]*d[j]<0){ double q=t[i]+d[i]/(d[i]-d[j])*(t[j]-t[i]); lo=std::min(lo,q); hi=std::max(hi,q); } }
  return true; }
static bool pair(const Mesh&m,const double*V,int i,int j,Hit&h){
  const int*a=&m.T[3*(size_t)i],*b=&m.T[3*(size_t)j]; int same=0;
  if(!m.W.empty()) for(int k=0;k<3;k++) for(int l=0;l<3;l++) if(m.W[a[k]]==m.W[b[l]]){ same++; break; }
  if(same>1) return false;
  V3 A[3],B[3]; for(int k=0;k<3;k++){ const double*p=V+3*(size_t)a[k],*q=V+3*(size_t)b[k]; A[k]={p[0],p[1],p[2]}; B[k]={q[0],q[1],q[2]}; }
  V3 nb=unit(cro(sub(B[1],B[0]),sub(B[2],B[0]))); double da[3],db[3];
  for(int k=0;k<3;k++) da[k]=dot(sub(A[k],B[0]),nb);
  double a1=std::max({da[0],da[1],da[2]}),a0=std::min({da[0],da[1],da[2]}); if(!(a1>EPS&&a0<-EPS)) return false;
  V3 na=unit(cro(sub(A[1],A[0]),sub(A[2],A[0])));
  for(int k=0;k<3;k++) db[k]=dot(sub(B[k],A[0]),na);
  double b1=std::max({db[0],db[1],db[2]}),b0=std::min({db[0],db[1],db[2]}); if(!(b1>EPS&&b0<-EPS)) return false;
  V3 L=unit(cro(na,nb)),o=A[0],X[3],Y[3]; for(int k=0;k<3;k++){ X[k]=sub(A[k],o); Y[k]=sub(B[k],o); }
  double u0,u1,v0,v1; span(X,da,L,u0,u1); span(Y,db,L,v0,v1); double u=std::max(u0,v0),v=std::min(u1,v1); if(!(v-u>EPS)) return false;
  double c=dot(na,nb),e=dot(sub(B[0],o),nb),w=std::max(1-c*c,1e-12),p=-c*e/w,q=e/w; V3 s={o.x+p*na.x+q*nb.x,o.y+p*na.y+q*nb.y,o.z+p*na.z+q*nb.z};
  h.i=i; h.j=j; double P[6]={s.x+L.x*u,s.y+L.y*u,s.z+L.z*u,s.x+L.x*v,s.y+L.y*v,s.z+L.z*v}; std::memcpy(h.p,P,sizeof P); h.len=v-u; h.depth=std::min(std::min(a1,-a0),std::min(b1,-b0)); return true; }

static inline bool apart(const Node&a,const Node&b){ for(int k=0;k<3;k++) if(a.lo[k]>b.hi[k]||b.lo[k]>a.hi[k]) return true; return false; }
static void walk(const Mesh&m,const double*V,int x,int y,std::vector<Hit>&out,std::vector<std::pair<int,int>>*split,int limit){
  std::vector<std::pair<int,int>> st; st.push_back({x,y});
  while(!st.empty()){
    if(split&&(int)(st.size()+split->size())>=limit){ split->insert(split->end(),st.begin(),st.end()); return; }
    auto q=st.back(); st.pop_back(); const Node&a=m.n[q.first],&b=m.n[q.second];
    if(!(a.live||b.live)||!a.reach.hit(b.own)) continue;
    if(q.first!=q.second&&apart(a,b)) continue;
    if(q.first==q.second){ if(a.left>=0){ st.push_back({a.left,a.left}); st.push_back({a.left+1,a.left+1}); st.push_back({a.left,a.left+1}); continue; } }
    else if(a.left>=0&&(b.left<0||a.b-a.a>=b.b-b.a)){ st.push_back({a.left,q.second}); st.push_back({a.left+1,q.second}); continue; }
    else if(b.left>=0){ st.push_back({q.first,b.left}); st.push_back({q.first,b.left+1}); continue; }
    if(split){ split->push_back(q); continue; }
    for(int k=a.a;k<a.b;k++) for(int l=(q.first==q.second?k+1:b.a);l<b.b;l++){
      int i=m.order[k],j=m.order[l]; if(!m.mask[(size_t)m.G[i]*m.ng+m.G[j]]) continue; if(i>j) std::swap(i,j);
      if(!m.live.empty()&&!(m.live[i]|m.live[j])) continue;
      const double*p=&m.box[6*(size_t)i],*r=&m.box[6*(size_t)j]; if(p[0]>r[3]||r[0]>p[3]||p[1]>r[4]||r[1]>p[4]||p[2]>r[5]||r[2]>p[5]) continue;
      Hit h; if(pair(m,V,i,j,h)) out.push_back(h); } } }

API void* hp_new(int nt,const int*T,const int*G,int ng,const uint8_t*mask,int nv,const int*W){
  if(nt<1||ng<1||ng>256) return nullptr;
  try{ Mesh*m=new Mesh; m->nt=nt; m->ng=ng; m->T.assign(T,T+3*(size_t)nt); m->G.assign(G,G+nt); m->mask.assign(mask,mask+(size_t)ng*ng); if(W) m->W.assign(W,W+nv);
    m->allow.resize(ng); for(int i=0;i<ng;i++) for(int j=0;j<ng;j++) if(mask[(size_t)i*ng+j]) m->allow[i].set(j); return m; }catch(...){ return nullptr; } }
API void hp_free(void*h){ delete (Mesh*)h; }
// live（面ごとに 0 か 1）を渡すと、次から、1 の面が関わる組だけを調べる。null で元へ戻す
API int hp_live(void*h,const uint8_t*live){
  try{ Mesh&m=*(Mesh*)h; if(live) m.live.assign(live,live+m.nt); else m.live.clear(); flags(m); return 0; }catch(...){ return -1; } }
// 戻り値は見つかった組の数。cap を超えたら書かずに数だけ返す（呼ぶ側が広げてもう一度呼ぶ）。
API int hp_run(void*h,const double*V,int threads,int cap,int*ij,double*val){
  try{ Mesh&m=*(Mesh*)h; boxes(m,V);
    if(m.n.empty()){ build(m); m.built=refit(m); }
    else if(refit(m)>1.35*m.built){ build(m); m.built=refit(m); }
    std::vector<Hit> all; std::vector<std::pair<int,int>> jobs; threads=std::max(1,std::min(threads,32));
    if(threads==1) walk(m,V,0,0,all,nullptr,0);
    else{ walk(m,V,0,0,all,&jobs,512); std::atomic<size_t> next{0}; std::vector<std::vector<Hit>> part(threads); std::vector<std::thread> pool;
      for(int t=0;t<threads;t++) pool.emplace_back([&,t]{ for(size_t k;(k=next++)<jobs.size();) walk(m,V,jobs[k].first,jobs[k].second,part[t],nullptr,0); });
      for(auto&t:pool) t.join(); for(auto&p:part) all.insert(all.end(),p.begin(),p.end()); }
    if((int)all.size()>cap) return (int)all.size();
    std::sort(all.begin(),all.end(),[](const Hit&a,const Hit&b){ return a.i<b.i||(a.i==b.i&&a.j<b.j); });
    for(size_t k=0;k<all.size();k++){ ij[2*k]=all[k].i; ij[2*k+1]=all[k].j; std::memcpy(val+8*k,all[k].p,48); val[8*k+6]=all[k].len; val[8*k+7]=all[k].depth; }
    return (int)all.size(); }catch(...){ return -1; } }

// ---- 何コマもまとめて調べる。コマごとに別のスレッドで、木と箱は各自の写しを使う ----
// 頂点がまっすぐ動くとき、時刻 t の箱は、両端の箱を t で混ぜた箱に収まる。混ぜた箱どうしが重なる t の範囲だけを残す
struct Move { double lo[2][3],hi[2][3]; };
static inline bool under(double p0,double p1,double&u,double&v){      // p0+(p1-p0)t <= 0 となる t へ [u,v] を狭める
  if(p0>0&&p1>0) return false; if(p0<=0&&p1<=0) return true;
  double t=p0/(p0-p1); if(p0>0) u=std::max(u,t-1e-6); else v=std::min(v,t+1e-6); return u<=v; }
static inline bool meet(const Move&a,const Move&b,double&u,double&v){ const double e=2e-6;
  for(int k=0;k<3;k++) if(!under(a.lo[0][k]-b.hi[0][k]-e,a.lo[1][k]-b.hi[1][k]-e,u,v)||!under(b.lo[0][k]-a.hi[0][k]-e,b.lo[1][k]-a.hi[1][k]-e,u,v)) return false;
  return true; }
struct Sweep { std::vector<Move> tri,node; };
struct Cand { int i,j; double u,v; };
static void sweep(const Mesh&m,const double*A,const double*B,Sweep&w){
  w.tri.resize(m.nt); w.node.resize(m.n.size());
  for(int t=0;t<m.nt;t++) for(int s=0;s<2;s++){ const double*V=s?B:A; Move&q=w.tri[t]; const int*id=&m.T[3*(size_t)t];
    for(int k=0;k<3;k++){ double x=V[3*(size_t)id[0]+k],y=V[3*(size_t)id[1]+k],z=V[3*(size_t)id[2]+k]; q.lo[s][k]=std::min(std::min(x,y),z); q.hi[s][k]=std::max(std::max(x,y),z); } }
  for(int i=(int)m.n.size()-1;i>=0;i--){ const Node&d=m.n[i]; Move&q=w.node[i]; const Move*first=d.left<0?&w.tri[m.order[d.a]]:&w.node[d.left]; q=*first;
    int c=d.left<0?d.b-d.a:2;
    for(int e=1;e<c;e++){ const Move&o=d.left<0?w.tri[m.order[d.a+e]]:w.node[d.left+e];
      for(int s=0;s<2;s++) for(int k=0;k<3;k++){ q.lo[s][k]=std::min(q.lo[s][k],o.lo[s][k]); q.hi[s][k]=std::max(q.hi[s][k],o.hi[s][k]); } } } }
static void near_pairs(const Mesh&m,const Sweep&w,std::vector<Cand>&out){
  std::vector<std::pair<int,int>> st; st.push_back({0,0});
  while(!st.empty()){ auto q=st.back(); st.pop_back(); const Node&a=m.n[q.first],&b=m.n[q.second];
    if(!(a.live||b.live)||!a.reach.hit(b.own)) continue;
    double u=0,v=1; if(q.first!=q.second&&!meet(w.node[q.first],w.node[q.second],u,v)) continue;
    if(q.first==q.second){ if(a.left>=0){ st.push_back({a.left,a.left}); st.push_back({a.left+1,a.left+1}); st.push_back({a.left,a.left+1}); continue; } }
    else if(a.left>=0&&(b.left<0||a.b-a.a>=b.b-b.a)){ st.push_back({a.left,q.second}); st.push_back({a.left+1,q.second}); continue; }
    else if(b.left>=0){ st.push_back({q.first,b.left}); st.push_back({q.first,b.left+1}); continue; }
    for(int k=a.a;k<a.b;k++) for(int l=(q.first==q.second?k+1:b.a);l<b.b;l++){
      int i=m.order[k],j=m.order[l]; if(!m.mask[(size_t)m.G[i]*m.ng+m.G[j]]) continue; if(i>j) std::swap(i,j);
      if(!m.live.empty()&&!(m.live[i]|m.live[j])) continue;
      u=0; v=1; if(meet(w.tri[i],w.tri[j],u,v)) out.push_back({i,j,u,v}); } } }
static bool boxed(const Mesh&m,const double*V,int i,int j){
  for(int k=0;k<3;k++){ double lo[2]={1e300,1e300},hi[2]={-1e300,-1e300}; int id[2]={i,j};
    for(int s=0;s<2;s++) for(int c=0;c<3;c++){ double x=V[3*(size_t)m.T[3*(size_t)id[s]+c]+k]; lo[s]=std::min(lo[s],x); hi[s]=std::max(hi[s],x); }
    if(lo[0]>hi[1]||lo[1]>hi[0]) return false; }
  return true; }
static void sorted(std::vector<Hit>&a){ std::sort(a.begin(),a.end(),[](const Hit&x,const Hit&y){ return x.i<y.i||(x.i==y.i&&x.j<y.j); }); }

// V は時刻ごとの頂点（nv 点。R は float か double で、間の補間もその精度で行う）。job は (時刻 a, 時刻 b, 刻み n)。n=0 は時刻 a の静止、n>1 は a から b の間の k/n（k=1〜n-1）を順に調べる。
// 結果は区切りごとに hp_take で受け取る。区切りは静止が1つ、間が n-1。戻り値は区切りの数、count に区切りごとの組の数。
template<class R> static int many(void*h,int nv,int nt,const R*const*V,int nj,const int*job,int threads,int most,int*count){
  try{ Mesh&m=*(Mesh*)h; std::vector<int> at(nj+1,0);
    for(int q=0;q<nj;q++){ const int*j=job+3*q; if(j[0]<0||j[0]>=nt||j[1]<0||j[1]>=nt||j[2]<0||j[2]==1) return -2; at[q+1]=at[q]+(j[2]?j[2]-1:1); }
    m.out.assign(at[nj],{}); if(at[nj]>most) return -3;
    if(!nj) return 0;
    if(m.n.empty()){ std::vector<double> X(3*(size_t)nv); for(size_t k=0;k<X.size();k++) X[k]=V[job[0]][k]; boxes(m,X.data()); build(m); m.built=refit(m); }
    threads=std::max(1,std::min({threads,32,nj})); std::atomic<int> next{0}; std::atomic<bool> bad{false};
    auto work=[&](){ try{ Mesh my; my.nt=m.nt; my.ng=m.ng; my.T=m.T; my.G=m.G; my.W=m.W; my.order=m.order; my.mask=m.mask; my.n=m.n; my.allow=m.allow; my.built=m.built; my.live=m.live;
        std::vector<double> A(3*(size_t)nv),B; std::vector<Cand> cand; Sweep w;
        for(int q;(q=next++)<nj;){ const int*j=job+3*q; const R*a=V[j[0]];
          for(size_t k=0;k<A.size();k++) A[k]=a[k];
          boxes(my,A.data());
          if(refit(my)>1.35*my.built){ build(my); my.built=refit(my); }
          if(!j[2]){ auto&o=m.out[at[q]]; walk(my,A.data(),0,0,o,nullptr,0); sorted(o); continue; }
          const R*b=V[j[1]]; B.resize(A.size()); for(size_t k=0;k<B.size();k++) B[k]=b[k];
          sweep(my,A.data(),B.data(),w); cand.clear(); near_pairs(my,w,cand); if(cand.empty()) continue;
          for(int k=1;k<j[2];k++){ double r=(double)k/j[2]; R t=(R)r; auto&o=m.out[at[q]+k-1]; Hit g;
            for(auto&c:cand){ if(r<c.u-1e-6||r>c.v+1e-6) continue;
              for(int s=0;s<2;s++) for(int e=0;e<3;e++){ size_t x=3*(size_t)my.T[3*(size_t)(s?c.j:c.i)+e]; for(int z=0;z<3;z++){ R d=b[x+z]-a[x+z]; R f=d*t; R h=a[x+z]+f; B[x+z]=h; } }
              if(boxed(my,B.data(),c.i,c.j)&&pair(my,B.data(),c.i,c.j,g)) o.push_back(g); }
            sorted(o); } }
      }catch(...){ bad=true; } };
    if(threads==1) work(); else{ std::vector<std::thread> pool; for(int t=0;t<threads;t++) pool.emplace_back(work); for(auto&t:pool) t.join(); }
    if(bad) return -1;
    for(size_t k=0;k<m.out.size();k++) count[k]=(int)m.out[k].size();
    return at[nj]; }catch(...){ return -1; } }
API int hp_many(void*h,int nv,int nt,const float*const*V,int nj,const int*job,int threads,int most,int*count){ return many<float>(h,nv,nt,V,nj,job,threads,most,count); }
API int hp_many_wide(void*h,int nv,int nt,const double*const*V,int nj,const int*job,int threads,int most,int*count){ return many<double>(h,nv,nt,V,nj,job,threads,most,count); }
API void hp_take(void*h,int*ij,double*val){
  Mesh&m=*(Mesh*)h; size_t k=0;
  for(auto&o:m.out) for(auto&g:o){ ij[2*k]=g.i; ij[2*k+1]=g.j; std::memcpy(val+8*k,g.p,48); val[8*k+6]=g.len; val[8*k+7]=g.depth; k++; }
  std::vector<std::vector<Hit>>().swap(m.out); }
