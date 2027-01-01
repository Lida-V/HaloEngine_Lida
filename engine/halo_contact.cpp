// Copyright (c) 2026 Lida
// 布の非隣接面。軸ごとの分離量を調べ、交差を解く変位を休止座標で返す。
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define HALO_SSE2 1
#endif
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double k)const{return {x*k,y*k,z*k};}
    double at(int i)const{return i==0?x:i==1?y:z;}
};
static double dot(V u,V v){return u.x*v.x+u.y*v.y+u.z*v.z;}
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static V limit(V v,double r){double l=dot(v,v);return l>r*r?v*(r/std::sqrt(l)):v;}
struct Box {
    V lo{1e20,1e20,1e20},hi{-1e20,-1e20,-1e20};
    void add(V v){
        lo={std::min(lo.x,v.x),std::min(lo.y,v.y),std::min(lo.z,v.z)};
        hi={std::max(hi.x,v.x),std::max(hi.y,v.y),std::max(hi.z,v.z)};
    }
    bool overlaps(const Box& b)const{
#ifdef HALO_SSE2
        // 頂点を丸めず、XとYの区間だけ2本まとめて判定。
        auto left=_mm_cmplt_pd(_mm_loadu_pd(&hi.x),_mm_loadu_pd(&b.lo.x));
        auto right=_mm_cmplt_pd(_mm_loadu_pd(&b.hi.x),_mm_loadu_pd(&lo.x));
        return (_mm_movemask_pd(_mm_or_pd(left,right))==0) & (hi.z>=b.lo.z) & (lo.z<=b.hi.z);
#else
        return hi.x>=b.lo.x && lo.x<=b.hi.x && hi.y>=b.lo.y && lo.y<=b.hi.y &&
               hi.z>=b.lo.z && lo.z<=b.hi.z;
#endif
    }
};
struct Tri {int v[3],layer;};
struct Face {Box box; V p[3],e[3],n;};
struct Node {Box box; int l=-1,r=-1,face=-1,layer=-1;double size2=0;};
struct Hit {int i,j; V n; double depth;};
struct M {
    V r[3];
    V mul(V p)const{return {dot(r[0],p),dot(r[1],p),dot(r[2],p)};}
    V inv(V p)const{return r[0]*p.x+r[1]*p.y+r[2]*p.z;}
    M mul(M b)const{return {{b.inv(r[0]),b.inv(r[1]),b.inv(r[2])}};}
};
struct PoseInput;
// 三角形の法線2本と辺の組9本。最小の移動で離せる側を選ぶ。
static bool axis(const Face& a,const Face& b,V n,Hit& h){
    double l=dot(n,n);
    if(l<1e-26)return true;
    double x=dot(a.p[0]-b.p[0],n),y=dot(a.p[1]-b.p[0],n),z=dot(a.p[2]-b.p[0],n);
    double u=dot(b.p[1]-b.p[0],n),v=dot(b.p[2]-b.p[0],n);
    double plus=std::max({0.,u,v})-std::min({x,y,z});
    double minus=std::max({x,y,z})-std::min({0.,u,v});
    double d=std::min(plus,minus);
    if(d<=0 || d*d<=l*1e-14)return false;
    if(d*d<h.depth*h.depth*l){
        double inv=1/std::sqrt(l);
        h.depth=d*inv; h.n=n*(plus<minus?inv:-inv);
    }
    return true;
}
struct Cloth {
    int nv,nt;
    std::vector<Tri> tri;
    std::vector<Face> faces;
    std::vector<int> idx;
    std::vector<Node> nodes;
    std::vector<V> pos,delta;
    std::vector<double> weight;
    std::vector<Hit> hits;
    int visits,limitVisits,limitHits;
    bool full;
    struct Task {int i,j;};
    std::vector<Task> stack,hot,next,seed,fresh,watch;
    std::vector<Box> boxes;
    std::vector<V> snapshot,bones;
    std::vector<M> rotations;
    std::vector<unsigned char> captured;
    double frozen[4]{};
    void capture(int i);
    bool tracking=false, resumeRefit=false;
    int fixedLayers=0, refit=0, liveBudget=4096;
    PoseInput* pose=nullptr;
    std::vector<unsigned char> posed,prepared;
    std::vector<unsigned char> dirty;
    std::vector<int> support,active;
    std::vector<int> offsets;
    void touch(int i);
    // 初期化時だけ。表裏が近い順に候補を選ぶ。実際の接触判定は毎刻み通常の11軸で行う。
    struct Near { double gap; Task pair; };
    void nearby(int i,int j,double margin,std::vector<Near>& found)const{
        const Node& a=nodes[i];const Node& b=nodes[j];
        if(i==j){
            if(a.face<0){nearby(a.l,a.l,margin,found);nearby(a.l,a.r,margin,found);nearby(a.r,a.r,margin,found);}
            return;
        }
        for(int k=0;k<3;k++)if(a.box.lo.at(k)>b.box.hi.at(k)+margin ||
                               b.box.lo.at(k)>a.box.hi.at(k)+margin)return;
        if(a.face<0 || b.face<0){
            V u=a.box.hi-a.box.lo,v=b.box.hi-b.box.lo;
            if(b.face>=0 || (a.face<0 && dot(u,u)>dot(v,v))){
                nearby(a.l,j,margin,found);nearby(a.r,j,margin,found);
            }else{nearby(i,b.l,margin,found);nearby(i,b.r,margin,found);}
            return;
        }
        int x=a.face,y=b.face;
        if(tri[x].layer==tri[y].layer || adjacent(x,y))return;
        const Face& p=faces[x];const Face& q=faces[y];
        double gap=0;
        auto separated=[&](V n){
            double l=dot(n,n);
            if(l<1e-26)return false;
            double a=dot(p.p[0]-q.p[0],n),b=dot(p.p[1]-q.p[0],n),c=dot(p.p[2]-q.p[0],n);
            double d=dot(q.p[1]-q.p[0],n),e=dot(q.p[2]-q.p[0],n);
            double s=std::max(std::min({a,b,c})-std::max({0.,d,e}),std::min({0.,d,e})-std::max({a,b,c}));
            if(s>0)gap=std::max(gap,s/std::sqrt(l));
            return gap>margin;
        };
        if(separated(p.n)||separated(q.n))return;
        for(V e:p.e)for(V f:q.e)if(separated(cross(e,f)))return;
        found.push_back({gap,{x,y}});
    }
    bool watched(int x,int y)const{
        auto it=std::lower_bound(watch.begin(),watch.end(),x,[](Task a,int i){return a.i<i;});
        for(;it!=watch.end()&&it->i==x;++it)if(it->j==y)return true;
        return false;
    }
    int build(int start,int end){
        int id=(int)nodes.size(); nodes.emplace_back();
        if(end-start==1){ nodes[id].face=idx[start];nodes[id].layer=tri[idx[start]].layer;return id; }
        Box box;
        for(int i=start;i<end;i++){
            const auto& b=faces[idx[i]].box;box.add(b.lo);box.add(b.hi);
        }
        V span=box.hi-box.lo;
        int d=span.x>span.y?0:1;
        if(span.z>span.at(d))d=2;
        int mid=(start+end)/2;
        auto center=[&](int i){auto& b=faces[i].box;return b.lo.at(d)+b.hi.at(d);};
        std::nth_element(idx.begin()+start,idx.begin()+mid,idx.begin()+end,
            [&](int i,int j){double a=center(i),b=center(j);return a==b?i<j:a<b;});
        nodes[id].l=build(start,mid);nodes[id].r=build(mid,end);
        auto& n=nodes[id];
        if(nodes[n.l].layer==nodes[n.r].layer)n.layer=nodes[n.l].layer;
        return id;
    }
    void update(bool repeat=false){
        for(int i=0;i<nt;i++){
            if(repeat && !changed(i))continue;
            auto& f=faces[i];f.box=Box{};
            for(int k=0;k<3;k++){f.p[k]=pos[tri[i].v[k]];f.box.add(f.p[k]);}
            for(int k=0;k<3;k++)f.e[k]=f.p[(k+1)%3]-f.p[k];
            f.n=cross(f.e[0],f.e[1]);
        }
        for(int i=(int)nodes.size()-1;i>=0;i--){
            auto& n=nodes[i];
            dirty[i]=!repeat || (n.face>=0?changed(n.face):dirty[n.l]||dirty[n.r]);
            if(dirty[i]){
                if(n.face>=0)n.box=faces[n.face].box;
                else{n.box=nodes[n.l].box;n.box.add(nodes[n.r].box.lo);n.box.add(nodes[n.r].box.hi);}
                V span=n.box.hi-n.box.lo;n.size2=dot(span,span);
            }
        }
    }
    bool changed(int i)const{
        const int* v=tri[i].v;
        return weight[v[0]]>0 || weight[v[1]]>0 || weight[v[2]]>0;
    }
    Cloth(int n,int m,const V* v,const Tri* t):nv(n),nt(m),tri(t,t+m),faces(m),idx(m),pos(v,v+n),delta(n),weight(n){
        std::iota(idx.begin(),idx.end(),0);nodes.reserve(2*m);hits.reserve(4096);
        update();build(0,m);dirty.resize(nodes.size());
        stack.reserve(256);hot.reserve(512);next.reserve(512);seed.reserve(512);fresh.reserve(512);
        boxes.resize(nodes.size());snapshot.resize(n);
        posed.resize(n);captured.resize(n);prepared.resize(m);active.reserve(n);
        support.reserve(size_t(n)*12);offsets.reserve(13);offsets.push_back(0);
    }
    template<bool probe=false,bool repeat=true>
    void visit(int i,int j){
        if(full)return;
        // 同じ姿勢の反復だけで利用。両方とも前の反復で動かなければ新しい交差はない。
        if(repeat && !dirty[i] && !dirty[j])return;
        if(++visits>limitVisits){full=true;return;}
        auto& a=nodes[i];auto& b=nodes[j];
        if(probe && a.layer>=0 && a.layer==b.layer)return;
        if(i==j){
            if(a.face<0){visit<probe,repeat>(a.l,a.l);visit<probe,repeat>(a.l,a.r);visit<probe,repeat>(a.r,a.r);}
            return;
        }
        if(!a.box.overlaps(b.box))return;
        if(a.face<0 || b.face<0){
            if(b.face>=0 || (a.face<0 && a.size2>b.size2)){visit<probe,repeat>(a.l,j);visit<probe,repeat>(a.r,j);}
            else{visit<probe,repeat>(i,b.l);visit<probe,repeat>(i,b.r);}
            return;
        }
        test(a.face,b.face);
    }
    bool adjacent(int x,int y)const{
        for(int k:tri[x].v)for(int l:tri[y].v)if(k==l)return true;
        return false;
    }
    void test(int x,int y,bool checked=false){
        if(fixedLayers && (tri[x].layer<fixedLayers)==(tri[y].layer<fixedLayers))return;
        if(!checked && adjacent(x,y))return;
        const Face& p=faces[x];const Face& q=faces[y];
        Hit h{x,y,{},1e10};
        if(!axis(p,q,p.n,h)||!axis(p,q,q.n,h))return;
        for(V e:p.e)for(V f:q.e)if(!axis(p,q,cross(e,f),h))return;
        if(h.depth>0.5)return;
        hits.push_back(h);if((int)hits.size()>=limitHits)full=true;
    }
    // 同一時刻の木を分割して探索。見つけた組は現在姿勢で毎回判定し直す。
    void live(int budget){
        if(stack.empty()){
            if(tracking)hot.swap(next);
            next.clear();fresh.clear();tracking=true;stack.push_back({0,0});
            if(pose)std::fill(captured.begin(),captured.end(),0);
            else snapshot=pos;
            refit=(int)nodes.size();
        }
        // 保存した骨姿勢から探索済みの箱だけを再現。現在刻みの探索予算は消費しない。
        if(resumeRefit){
            std::fill(captured.begin(),captured.end(),0);
            visits=refit-int(nodes.size());
            refit=int(nodes.size());
            resumeRefit=false;
        }
        // 下から組み直す費用も探索の上限に含める。木が完成するまで前の接触を使う。
        while(refit && visits<budget){
                int i=--refit;
                visits++;
                const Node& n=nodes[i];Box b;
                if(n.face>=0){for(int k:tri[n.face].v){
                    if(pose && !captured[k])capture(k);
                    b.add(snapshot[k]);
                }}
                else{b=boxes[n.l];b.add(boxes[n.r].lo);b.add(boxes[n.r].hi);}
                boxes[i]=b;
        }
        auto face=[&](int i,const std::vector<V>& v){
            auto& f=faces[i];
            for(int k=0;k<3;k++)f.p[k]=v[tri[i].v[k]];
            for(int k=0;k<3;k++)f.e[k]=f.p[(k+1)%3]-f.p[k];
            f.n=cross(f.e[0],f.e[1]);
        };
        while(!stack.empty() && visits<budget){
            Task item=stack.back();stack.pop_back();visits++;
            int i=item.i,j=item.j;
            auto& a=nodes[i];auto& b=nodes[j];
            if(i==j){
                if(a.face<0){stack.push_back({a.l,a.l});stack.push_back({a.l,a.r});stack.push_back({a.r,a.r});}
                continue;
            }
            if(!boxes[i].overlaps(boxes[j]))continue;
            if(a.face>=0 && b.face>=0){
                int x=a.face,y=b.face;
                if(adjacent(x,y))continue;
                face(x,snapshot);face(y,snapshot);test(x,y,true);
                if(!hits.empty()){
                    if(watched(x,y)){hits.clear();continue;}
                    if(next.size()+watch.size()<512){
                        next.push_back({x,y});
                        // 新しい接触は木の残りを待たずに試す。古い組との二重適用を防ぐ。
                        if(hot.size()+fresh.size()+watch.size()<512 &&
                            std::none_of(hot.begin(),hot.end(),[&](Task t){return t.i==x&&t.j==y;}))
                            fresh.push_back({x,y});
                    }else full=true;
                    hits.clear();
                }
            }else{
                V u=boxes[i].hi-boxes[i].lo,v=boxes[j].hi-boxes[j].lo;
                if(b.face>=0 || (a.face<0 && dot(u,u)>dot(v,v))){
                    stack.push_back({a.l,j});stack.push_back({a.r,j});
                }else{stack.push_back({i,b.l});stack.push_back({i,b.r});}
            }
        }
        // 木の探索では過去の姿勢を使ったので、ここから先だけ現在の面を共有する。
        std::fill(prepared.begin(),prepared.end(),0);
        auto prepare=[&](int i){
            if(prepared[i])return;
            if(pose)touch(i);
            auto& f=faces[i];
            face(i,pos);
            f.box.lo=f.box.hi=f.p[0];f.box.add(f.p[1]);f.box.add(f.p[2]);
            prepared[i]=1;
        };
        for(auto list:{&watch,&hot,&fresh})for(auto pair:*list){
            prepare(pair.i);prepare(pair.j);
            if(faces[pair.i].box.overlaps(faces[pair.j].box))test(pair.i,pair.j,true);
        }
    }
};
API void* cloth_new(int n,int m,const V* v,const Tri* t){
    if(n<=0||m<=0)return nullptr;
    for(int i=0;i<m;i++)for(int k:t[i].v)if(k<0||k>=n)return nullptr;
    try{return new Cloth(n,m,v,t);}catch(...){return nullptr;}
}
API void cloth_free(Cloth* c){delete c;}
API void cloth_reset(Cloth* c){
    c->resumeRefit=false;
    c->refit=0;c->tracking=false;c->hot=c->seed;c->next.clear();c->fresh.clear();c->stack.clear();
}
API void cloth_fixed(Cloth* c,int layers){c->fixedLayers=layers;}
API void cloth_budget(Cloth* c,int visits){c->liveBudget=std::clamp(visits,1,4096);}
// cloth_step の1反復目で組んだ基準姿勢の木を使う。seed より前に呼ぶ。
API int cloth_watch(Cloth* c,double margin,int count){
    std::vector<Cloth::Near> found;
    c->watch.clear();
    if(count<=0)return 0;
    c->nearby(0,0,margin,found);
    std::stable_sort(found.begin(),found.end(),[](auto a,auto b){return a.gap<b.gap;});
    for(auto& item:found){
        if(c->watch.size()>=std::min(count,256))break;
        c->watch.push_back(item.pair);
    }
    std::sort(c->watch.begin(),c->watch.end(),[](auto a,auto b){return a.i!=b.i?a.i<b.i:a.j<b.j;});
    return int(c->watch.size());
}
// 初期化時の曲げ試験で見つけた組を追加。木の左右の順は変えない。
API int cloth_extend(Cloth* c,const int* pairs,int n,int cap){
    for(int k=0;k<n && int(c->watch.size())<std::min(cap,384);k++){
        int i=pairs[2*k],j=pairs[2*k+1];
        if(i<0 || i>=c->nt || j<0 || j>=c->nt || c->adjacent(i,j))continue;
        if(std::none_of(c->watch.begin(),c->watch.end(),[&](auto t){return t.i==i && t.j==j;}))
            c->watch.push_back({i,j});
    }
    std::sort(c->watch.begin(),c->watch.end(),[](auto a,auto b){return a.i!=b.i?a.i<b.i:a.j<b.j;});
    return int(c->watch.size());
}
API int cloth_pairs(Cloth* c,int* ids,int cap){
    int n=0;
    for(auto& h:c->hits){
        if(n>=cap)break;
        ids[2*n]=h.i;ids[2*n+1]=h.j;++n;
    }
    return n;
}
API void cloth_seed(Cloth* c){
    c->hot.clear();
    for(auto& h:c->hits)if(c->hot.size()+c->watch.size()<512 && !c->watched(h.i,h.j))c->hot.push_back({h.i,h.j});
    c->seed=c->hot;
}
// 初期化の仮姿勢は異なる層の面番号だけを返し、押し出しは計算しない。
API int cloth_probe(Cloth* c,const V* v,int* ids,int cap){
    std::copy(v,v+c->nv,c->pos.begin());
    c->visits=0;c->limitVisits=1000000;c->limitHits=cap;
    c->hits.clear();c->full=false;
    c->update();c->visit<true,false>(0,0);
    return c->full ? -1 : cloth_pairs(c,ids,cap);
}
API int cloth_step(Cloth* c,const V* v,V* out,double gap,double maxMove,int steps,int visits,int hitCap,int* stats){
    if(!c->pose)std::copy(v,v+c->nv,c->pos.begin());
    else{
        c->active.clear();
        std::fill(out,out+c->nv,V{});
    }
    std::fill(stats,stats+6,0);
    c->limitVisits=visits;c->limitHits=std::min(4096,hitCap);
    for(int it=0;it<steps;it++){
        c->visits=0;c->full=false;c->hits.clear();
        if(visits<0){
            c->live(-visits);
            stats[5]=int(!c->stack.empty());
        }else{
            bool repeat=it>0 && !c->fixedLayers;
            c->update(repeat);
            if(repeat)c->visit(0,0);
            else c->visit<false,false>(0,0);
        }
        stats[2]+=c->visits;stats[3]+=c->full;stats[4]++;
        if(c->hits.empty()||(c->full && visits>=0))break;
        if(!c->pose)std::fill(c->delta.begin(),c->delta.end(),V{});
        std::fill(c->weight.begin(),c->weight.end(),0.);
        for(const auto& h:c->hits){
            auto& a=c->tri[h.i];auto& b=c->tri[h.j];
            if(it==0)stats[a.layer==b.layer?0:1]++;
            double l=std::min(h.depth+gap,maxMove);
            // 三角形の端で効く制約を優先し、反対側を動かしすぎない。
            double u=1e10,w=-1e10;
            for(int i:a.v)u=std::min(u,dot(c->pos[i],h.n));
            for(int i:b.v)w=std::max(w,dot(c->pos[i],h.n));
            double step=c->fixedLayers?.95:.58;
            for(int i:a.v)if(a.layer>=c->fixedLayers && dot(c->pos[i],h.n)<u+l){
                if(c->pose && !c->weight[i]){c->active.push_back(i);c->delta[i]={};}
                c->delta[i]=c->delta[i]+h.n*(step*l*l);c->weight[i]+=l;
            }
            for(int i:b.v)if(b.layer>=c->fixedLayers && dot(c->pos[i],h.n)>w-l){
                if(c->pose && !c->weight[i]){c->active.push_back(i);c->delta[i]={};}
                c->delta[i]=c->delta[i]-h.n*(step*l*l);c->weight[i]+=l;
            }
        }
        // cloth_live は1反復。触れていない頂点の差分や逆変換は不要。
        if(c->pose){
            for(int i:c->active)out[i]=(v[i]+limit(c->delta[i]*(1/c->weight[i]),maxMove))-v[i];
        }else for(int i=0;i<c->nv;i++)if(c->weight[i]>0)
            c->pos[i]=v[i]+limit(c->pos[i]-v[i]+c->delta[i]*(1/c->weight[i]),maxMove);
    }
    if(!c->pose)for(int i=0;i<c->nv;i++)out[i]=c->pos[i]-v[i];
    return c->full?0:1;
}
 
// 体のカプセルと代表点。候補だけを IPC Toolkit へ戻す。
static M rotation(V w){
    double a=std::sqrt(dot(w,w));
    double s=a<1e-8?1:std::sin(a)/a,c=a<1e-8?.5:(1-std::cos(a))/(a*a);
    M R{{{1,0,0},{0,1,0},{0,0,1}}};
    for(auto& v:R.r){V u=cross(v,w);v=v+u*s+cross(u,w)*c;}
    return R;
}
static void turn(M* d,V* p,const int* bones,int count,M r){
    V pivot=p[bones[0]];
    for(int j=0;j<count;j++){
        int i=bones[j];d[i]=r.mul(d[i]);p[i]=pivot+r.mul(p[i]-pivot);
    }
}
// 裾の縫い合わせ。通常は隣の2本目以降だけを追従させる。
// 強い脚の押し出しが限界に近づいたら両列をそれぞれの付け根から同量逃がす。
static double smooth(double t){
    t=std::clamp(t,0.,1.);return t*t*(3-2*t);
}
API int panel_link(M* d,V* p,const V* angle,const int* link,const int* ids){
    V a=angle[link[0]],b=angle[link[1]];
    double lead=dot(b,b)-dot(a,a);
    if(lead<=.01)return 0;
    V u=d[link[2]].mul(a),v=d[link[3]].mul(b);
    int n=link[4],m=link[5];
    double blend=smooth((lead-.01)/.09);
    turn(d,p,ids+1,n-1,rotation((v-u)*(.90*blend)));
    double boost=smooth((dot(b,b)-.21)/(.56*.56-.21));
    if(boost==0)return 1;
    M r=rotation(v*(.08*blend*boost));
    turn(d,p,ids,n,r);turn(d,p,ids+n,m,r);
    return 2;
}
// 裾と左右の袖の標本。代表点の選択と骨の重み付けは起動時だけ。
API void sleeve_near(const M* d,const V* p,const int* offsets,const int* joints,
                     const double* weights,const V* local,double* dist2){
    // 裾は全標本を各袖と比較する。軸別に並べ、同じ二乗距離を2点ずつ計算。
    alignas(16) double x[96],y[96],z[96];
    Box bounds;
    if(offsets[0]<1 || offsets[0]>96)return;
    for(int i=0;i<offsets[2];i++){
        V v{};
        for(int j=4*i;j<4*i+4;j++){
            if(!weights[j])break;
            int k=joints[j];v=v+d[k].mul(local[j])+p[k]*weights[j];
        }
        if(i<offsets[0]){x[i]=v.x;y[i]=v.y;z[i]=v.z;bounds.add(v);continue;}
        int side=i>=offsets[1];
        V gap=v-V{std::clamp(v.x,bounds.lo.x,bounds.hi.x),std::clamp(v.y,bounds.lo.y,bounds.hi.y),
                  std::clamp(v.z,bounds.lo.z,bounds.hi.z)};
        if(dot(gap,gap)>=dist2[side])continue;
        int j=0;
        double best=dist2[side];
#ifdef HALO_SSE2
        auto near2=_mm_set1_pd(best);
        for(;j+1<offsets[0];j+=2){
            auto a=_mm_sub_pd(_mm_set1_pd(v.x),_mm_load_pd(x+j));
            auto b=_mm_sub_pd(_mm_set1_pd(v.y),_mm_load_pd(y+j));
            auto c=_mm_sub_pd(_mm_set1_pd(v.z),_mm_load_pd(z+j));
            auto xy=_mm_add_pd(_mm_mul_pd(a,a),_mm_mul_pd(b,b));
            near2=_mm_min_pd(near2,_mm_add_pd(xy,_mm_mul_pd(c,c)));
        }
        best=_mm_cvtsd_f64(_mm_min_sd(near2,_mm_unpackhi_pd(near2,near2)));
#endif
        for(;j<offsets[0];j++){
            V u=v-V{x[j],y[j],z[j]};best=std::min(best,dot(u,u));
        }
        dist2[side]=best;
    }
}
API double waist_need(const M* d,const V* p,int hip,int start,int end,const V* pts,int n,double r,double amount){
    V axis=d[hip].inv(p[end]-p[start]);
    axis=axis*(1/std::max(1e-10,std::sqrt(dot(axis,axis))));
    if(axis.x<=.6 || axis.z<=-.55)return 0;
    double sq=r*r;
    for(int i=0;i<n;i++){
        V v=pts[i]-axis*std::max(dot(pts[i],axis),0.);
        sq=std::min(sq,dot(v,v));
    }
    return std::clamp((r-std::sqrt(sq))/amount,0.,1.)*std::min(1.,(axis.z+.55)*4);
}
struct Segment {V x,a,b;};
static double separation2(Segment e,V& n){
    V u=e.x-e.a,v=e.b-e.a;
    double t=std::clamp(dot(u,v)/std::max(dot(v,v),1e-20),0.,1.);
    n=u-v*t;
    return dot(n,n);
}
static double distance(Segment e,V& n){
    double d=std::sqrt(separation2(e,n));n=n*(1/std::max(d,1e-12));return d;
}
struct Batch {
    int nb,ng,nj,ns,np,nk;
    int *roots,*parent,*bones,*chain,*joint,*si,*sj,*slot,*row,*col;
    V *a0,*b0,*angle;
    double *val,*rad;
};
struct Body {
    Batch b;
    std::vector<M> D,R;
    std::vector<V> P,x,a,z,w,last,force,columns;
    std::vector<double> norm,dist;
    // 動画は全候補を解く。実時間では候補の上限を維持する。
    int passes=2;
    std::vector<V> planes;
    std::vector<double> offset;
    // カプセルの軸と長さは全標本、両反復で同じ。除算の順序は変えない。
    struct Capsule {V axis,lo,hi;double len2;};
    std::vector<Capsule> capsules;
    double squared(int k,V& n)const{
        int j=b.sj[k];
        const auto& c=capsules[j];
        V u=x[b.si[k]]-a[j];
        n=u-c.axis*std::clamp(dot(u,c.axis)/c.len2,0.,1.);
        return dot(n,n);
    }
    // 前回の点とカプセルは組ごとに複製しない。
    std::vector<V> prevX,prevA,prevZ,dx,da,dz;
    bool ready=false;
    Body(Batch t):b(t),D(t.nb),R(t.ng),P(t.nb),x(t.ns),a(t.nj),z(t.nj),
        w(t.ng),last(t.ng),force(t.ng),columns(4*t.nb),norm(t.ng),dist(t.np),
        planes(t.np),offset(t.np),capsules(t.nj),prevX(t.ns),prevA(t.nj),prevZ(t.nj),
        dx(t.ns),da(t.nj),dz(t.nj){}
    Segment at(int k){return {x[b.si[k]],a[b.sj[k]],z[b.sj[k]]};}
    Segment old(int k){return {prevX[b.si[k]],prevA[b.sj[k]],prevZ[b.sj[k]]};}
    void pack(int n){
        for(int a=0;a<3;a++)columns[4*n+a]={D[n].r[0].at(a),D[n].r[1].at(a),D[n].r[2].at(a)};
        columns[4*n+3]=P[n];
    }
    void predict(const M* d,const V* p){
        for(int i=0;i<b.ng;i++)R[i]=rotation(w[i]);
        for(int k=0;k<b.nk;k++){
            int n=b.bones[k],g=b.chain[k]; V root=p[b.roots[g]];
            D[n]=R[g].mul(d[n]);P[n]=root+R[g].mul(p[n]-root);
            pack(n);
        }
        for(int i=0;i<b.ns;i++){
            V v{};
            for(int k=b.row[i];k<b.row[i+1];k++)v=v+columns[b.col[k]]*b.val[k];
            x[i]=v;
        }
    }
};
API void* body_new(Batch* b){try{return new Body(*b);}catch(...){return nullptr;}}
API void body_free(Body* h){delete h;}
API void body_reset(Body* h){h->ready=false;}

// VS08: ポインタや作業領域は保存しない。前回の接触点とカプセル端だけを交換。
API int body_history(Body* h,V* points,int ns,int nj,int load){
    if(!h || !points || ns!=h->b.ns || nj!=h->b.nj)return -1;
    if(!load && !h->ready)return 0;
    for(auto* v:{&h->prevX,&h->prevA,&h->prevZ}){
        if(load)std::copy(points,points+v->size(),v->begin());
        else std::copy(v->begin(),v->end(),points);
        points+=v->size();
    }
    if(load)h->ready=true;
    return 1;
}

// 追跡中の面番号、木の探索位置と探索開始時の姿勢。箱・頂点のキャッシュは復元時に再計算。
API int cloth_history(Cloth* c,int* ids,int capacity,double* pose,int nb,int load){
    if(!c || !ids || !pose || nb!=int(c->bones.size()) || capacity<6)return 0;
    std::vector<Cloth::Task>* lists[]={&c->stack,&c->hot,&c->next,&c->fresh};
    if(!load){
        ids[0]=c->tracking;ids[1]=c->refit;
        for(int k=0;k<4;k++)ids[2+k]=int(lists[k]->size());
    }
    if((ids[0]!=0 && ids[0]!=1) || ids[1]<0 || ids[1]>int(c->nodes.size()))return 0;
    int pos=6;
    for(int k=0;k<4;k++){
        int count=ids[2+k],limit=k==0?int(c->nodes.size()):c->nt;
        if(count<0 || count>512 || count>(capacity-pos)/2)return 0;
        for(int j=0;j<count;j++){
            if(load){
                if(ids[pos]<0 || ids[pos]>=limit || ids[pos+1]<0 || ids[pos+1]>=limit)return 0;
            }else{
                auto t=(*lists[k])[j];ids[pos]=t.i;ids[pos+1]=t.j;
            }
            pos+=2;
        }
    }
    if(load){
        if(pos!=capacity || (!ids[0] && (ids[1] || ids[2])))return 0;
        c->tracking=ids[0]!=0;c->refit=ids[1];c->resumeRefit=ids[2]!=0;
        pos=6;
        for(int k=0;k<4;k++){
            auto& list=*lists[k];list.clear();
            for(int j=0;j<ids[2+k];j++,pos+=2)list.push_back({ids[pos],ids[pos+1]});
        }
        c->support.clear();c->offsets.assign(1,0);
    }
    auto exchange=[&](double& value){if(load)value=*pose;else *pose=value;++pose;};
    auto vector=[&](V& v){exchange(v.x);exchange(v.y);exchange(v.z);};
    for(double& v:c->frozen)exchange(v);
    for(auto& m:c->rotations)for(auto& v:m.r)vector(v);
    for(auto& v:c->bones)vector(v);
    return pos;
}
API void body_movie(Body* h){h->passes=5;}
struct Candidate {Segment prev,cur;double radius,risk;};
API int body_start(Body* h,const M* d,const V* p,double dt,Candidate* out,int* selected){
    auto& b=h->b;
    std::copy(d,d+b.nb,h->D.begin());std::copy(p,p+b.nb,h->P.begin());
    for(int n=0;n<b.nb;n++)h->pack(n);
    const double decay=std::exp(-9*dt);
    for(int i=0;i<b.ng;i++){
        h->last[i]=d[b.parent[i]].mul(b.angle[i]); h->w[i]=h->last[i]*decay;
    }
    for(int j=0;j<b.nj;j++){
        int i=b.joint[j];h->a[j]=p[i]+d[i].mul(b.a0[j]);h->z[j]=p[i]+d[i].mul(b.b0[j]);
        auto& c=h->capsules[j];
        c.axis=h->z[j]-h->a[j];c.len2=std::max(dot(c.axis,c.axis),1e-20);
        Box box;box.add(h->a[j]);box.add(h->z[j]);c.lo=box.lo;c.hi=box.hi;
    }
    h->predict(d,p);
    if(!h->ready)return 0;
    // 同じ点やカプセルを複数の組で使う。変位は各1回だけ求める。
    for(int i=0;i<b.ns;i++)h->dx[i]=h->x[i]-h->prevX[i];
    for(int j=0;j<b.nj;j++){
        h->da[j]=h->a[j]-h->prevA[j];
        h->dz[j]=h->z[j]-h->prevZ[j];
    }
    int count=0;
    for(int k=0;k<b.np;k++){
        double r=b.rad[k],dist=h->dist[k];
        if(dist<=r+1e-8)continue;
        V dx=h->dx[b.si[k]],da=dx-h->da[b.sj[k]],db=dx-h->dz[b.sj[k]];
        double span=std::max(dot(da,da),dot(db,db));
        if(h->passes==2 && span<=(dist-r)*(dist-r))continue;
        Segment u=h->old(k),v=h->at(k);
        V n;double minLen=std::max(0.,dist+distance(v,n)-2*r);
        if(span<=minLen*minLen)continue;
        // 動画は従来の相対移動量を通った全候補をIPCに渡す。
        // 接近だけでも保守的な接触が返るため、実時間用の追加の除外を使わない。
        if(h->passes!=2){
            out[count]={u,v,r,std::sqrt(span)-minLen};selected[count++]=k;
            continue;
        }
        // 点から線分両端への相対ベクトルは時刻と線分係数の双線形補間。
        // 四隅全てが同じ分離面の外なら、途中で半径内へ入ることもない。
        auto outside=[&](V normal){
            double pad=r+1e-9;
            return dot(v.x-v.a,normal)>pad && dot(v.x-v.b,normal)>pad &&
                   dot(u.x-u.a,normal)>pad && dot(u.x-u.b,normal)>pad;
        };
        if(outside(n))continue;
        distance(u,n);
        if(outside(n))continue;
        distance({(u.x+v.x)*.5,(u.a+v.a)*.5,(u.b+v.b)*.5},n);
        if(outside(n))continue;
        out[count]={u,v,r,std::sqrt(span)-minLen};selected[count++]=k;
    }
    return count;
}
API int body_end(Body* h,M* d,V* p,double dt,int count,int* hits,double* times,double* stats){
    auto& b=h->b;
    auto& planes=h->planes;
    auto& offset=h->offset;
    for(int j=0;j<count;j++){
        int k=hits[j];Segment u=h->old(k),v=h->at(k);double t=times[j];
        distance({u.x+(v.x-u.x)*t,u.a+(v.a-u.a)*t,u.b+(v.b-u.b)*t},planes[j]);
        offset[j]=std::max(dot(planes[j],v.a),dot(planes[j],v.b))+b.rad[k];
    }
    stats[0]=stats[1]=0;
    bool changed=false;
    for(int pass=0;pass<h->passes;pass++){
        std::fill(h->norm.begin(),h->norm.end(),0.);
        std::fill(h->force.begin(),h->force.end(),V{});
        bool any=false;int j=0;
        for(int k=0;k<b.np;k++){
            V point=h->x[b.si[k]],n;
            double depth;
            if(j<count && k==hits[j]){n=planes[j];depth=offset[j++]-dot(n,point);}
            else{
                double r=b.rad[k];
                const auto& c=h->capsules[b.sj[k]];
                if(point.z<c.lo.z-r || point.z>c.hi.z+r || point.y<c.lo.y-r || point.y>c.hi.y+r ||
                   point.x<c.lo.x-r || point.x>c.hi.x+r)continue;
                double sq=h->squared(k,n);
                if(sq>r*r)continue;
                double len=std::sqrt(sq);
                depth=r-len;n=n*(1/std::max(len,1e-12));
            }
            if(depth<=1e-5)continue;
            any=true;
            if(!pass)stats[0]=std::max(stats[0],depth);
            int g=b.slot[k];V u=cross(point-p[b.roots[g]],n);
            double weight=depth*depth;
            h->norm[g]+=weight; h->force[g]=h->force[g]+u*(weight*depth/(dot(u,u)+.0004));
        }
        if(!any)break;
        for(int i=0;i<b.ng;i++){
            V w=limit(h->w[i]+h->force[i]*(1/std::max(h->norm[i],1e-16)),.56);
            h->w[i]=h->ready?h->last[i]+limit(w-h->last[i],dt*6.):w;
        }
        h->predict(d,p);
    }
    for(int i=0;i<b.ng;i++){
        V w=h->w[i];changed|=std::max({std::abs(w.x),std::abs(w.y),std::abs(w.z)})>1e-7;
    }
    if(!changed && std::any_of(h->w.begin(),h->w.end(),[](V w){return w.x!=0||w.y!=0||w.z!=0;})){
        std::fill(h->w.begin(),h->w.end(),V{});
        if(h->ready)h->predict(d,p);
    }
    for(int i=0;i<b.ng;i++)b.angle[i]=d[b.parent[i]].inv(h->w[i]);
    if(changed)for(int j=0;j<b.nk;j++){
        int n=b.bones[j];d[n]=h->D[n];p[n]=h->P[n];
    }
    for(int k=0;k<b.np;k++){
        V n;h->dist[k]=std::sqrt(h->squared(k,n));
        stats[1]=std::max(stats[1],b.rad[k]-h->dist[k]);
    }
    h->prevX.swap(h->x);h->prevA.swap(h->a);h->prevZ.swap(h->z);
    h->ready=true;return changed;
}

// 布の4重みと腰帯の補正。点ごとの回転は変位を休止座標へ戻すのにも使う。
struct Influence {int i[4];};
struct PoseInput {
    int n;
    const V* base;
    const Influence* ids;
    const double* weights;
    const V* heads;
    const M* D;
    const V* P;
    const V* waist;
    double l,r,left,right;
    M* local;
    V* out;
    V point(int i,bool current=true){
        V v=base[i],p{};M m{};
        if(l!=0)v=v+waist[i]*l;
        if(r!=0)v=v+waist[i+n]*r;
        if(left!=0)v=v+waist[i+2*n]*left;
        if(right!=0)v=v+waist[i+3*n]*right;
        for(int j=0;j<4;j++){
            double w=weights[4*i+j];if(w==0)continue;
            int k=ids[i].i[j];
            p=p+(P[k]+D[k].mul(v-heads[k]))*w;
            if(current)for(int a=0;a<3;a++)m.r[a]=m.r[a]+D[k].r[a]*w;
        }
        if(current){local[i]=m;out[i]=p;}
        return p;
    }
};
void Cloth::touch(int face){
    for(int i:tri[face].v)if(!posed[i]){
        pos[i]=pose->out[i]=pose->point(i,false);posed[i]=1;
    }
}
// 木を作る時刻の骨だけ保存し、葉を更新する刻みに頂点位置を計算。時刻は混ぜない。
API void cloth_bones(Cloth* c,int nb){c->bones.resize(nb);c->rotations.resize(nb);}
void Cloth::capture(int i){
    PoseInput old=*pose;
    old.D=rotations.data();old.P=bones.data();
    old.l=frozen[0];old.r=frozen[1];old.left=frozen[2];old.right=frozen[3];
    snapshot[i]=old.point(i,false);captured[i]=1;
}
API void cloth_pose(int n,const V* base,const Influence* ids,const double* weights,
        const V* heads,const M* D,const V* P,const V* waist,double l,double r,double left,double right,M* local,V* out){
    PoseInput input{n,base,ids,weights,heads,D,P,waist,l,r,left,right,local,out};
    for(int i=0;i<n;i++)input.point(i);
}
API double cloth_project(int n,const M* local,V* field,const V* modes,int count,double* coeff,int learn){
    for(int i=0;i<n;i++)field[i]=local[i].inv(field[i]);
    for(int k=0;k<count;k++){
        const V* mode=modes+n*k; double u=0;
        for(int i=0;i<n;i++)u+=dot(mode[i],field[i]);
        coeff[k]=u;
        if(learn)for(int i=0;i<n;i++)field[i]=field[i]-mode[i]*u;
    }
    double max2=0;
    if(learn)for(int i=0;i<n;i++)max2=std::max(max2,dot(field[i],field[i]));
    return std::sqrt(max2);
}

// 実時間用。現在の姿勢は接触候補の三角の頂点を共有する。
API double cloth_live(Cloth* c,int n,const V* base,const Influence* ids,const double* weights,
        const V* heads,const M* D,const V* P,const V* waist,double l,double r,double left,double right,M* local,V* out,
        double unit,int* stats,V* field,const V* modes,int count,double* coeff){
    if(n!=c->nv || count<0 || count>12)return -1;
    PoseInput input{n,base,ids,weights,heads,D,P,waist,l,r,left,right,local,out};
    if(c->stack.empty()){
        size_t nb=c->bones.size();
        if(!nb)return -1;
        std::copy(D,D+nb,c->rotations.begin());
        std::copy(P,P+nb,c->bones.begin());
        c->frozen[0]=l;c->frozen[1]=r;c->frozen[2]=left;c->frozen[3]=right;
    }
    std::fill(c->posed.begin(),c->posed.end(),0);
    c->pose=&input;
    cloth_step(c,out,field,.25*unit,2*unit,1,-c->liveBudget,512,stats);
    c->pose=nullptr;
    // 逆変換するのは接触で実際に動いた頂点だけ。
    for(int i:c->active){
        M m{};
        for(int j=0;j<4;j++){
            double w=weights[4*i+j];if(w==0)continue;
            const M& r=D[ids[i].i[j]];
            for(int a=0;a<3;a++)m.r[a]=m.r[a]+r.r[a]*w;
        }
        field[i]=m.inv(field[i]);
    }
    // 補正形の有効な頂点を初回だけ登録。掛け算の順序を維持。
    for(int k=0;k<count;k++){
        const V* mode=modes+n*k;
        if(int(c->offsets.size())==k+1){
            for(int i=0;i<n;i++)if(dot(mode[i],mode[i])>0)c->support.push_back(i);
            c->offsets.push_back(int(c->support.size()));
        }
        int start=c->offsets[k],end=c->offsets[k+1];
        double u=0;
        for(int j=start;j<end;j++){int i=c->support[j];u+=dot(mode[i],field[i]);}
        coeff[k]=u;
        if(count<12)for(int j=start;j<end;j++){
            int i=c->support[j];field[i]=field[i]-mode[i]*u;
        }
    }
    double max2=0;
    if(count<12)for(int i=0;i<n;i++)max2=std::max(max2,dot(field[i],field[i]));
    return std::sqrt(max2);
}
