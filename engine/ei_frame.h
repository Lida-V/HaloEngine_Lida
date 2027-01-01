// EI16: compact contact records and support state, owned by one box world.
#pragma once
#include <array>
#include <vector>
#include <algorithm>

struct BoxFrame {
    struct Entry { unsigned key; unsigned offset; };
    struct Support { int parent=-1,quiet=0; double massInv=0; };
    using Row=std::array<double,12>;
    static_assert(sizeof(Row)==12*sizeof(double));
    std::vector<Entry> keys,scratch;
    std::vector<Row> current,previous,output;
    std::vector<Support> support;
    std::vector<int> base;
    std::vector<unsigned char> wake;
    explicit BoxFrame(int n):support(n),base(n),wake(n){
        keys.reserve(4*n);current.reserve(3*n);previous.reserve(3*n);output.reserve(5*n);
    }
    // Keep the first sample, sum impulses in time order, emit disappeared pairs once.
    void merge(const std::vector<double>& samples) {
        keys.clear();
        for(unsigned j=0;j<samples.size();j+=11){
            unsigned a=unsigned(samples[j]),b=unsigned(samples[j+1]);
            keys.push_back({(std::min(a,b)<<16)|std::max(a,b),j});
        }
        // 破片番号と境界番号の範囲で安定な2段の計数ソート。
        // 同じ組の衝撃は、従来と同じく発生順に加算する。
        if(keys.size()<128){
            std::sort(keys.begin(),keys.end(),[](Entry a,Entry b){
                return a.key<b.key || (a.key==b.key && a.offset<b.offset);
            });
        }else{
            scratch.resize(keys.size());
            std::array<unsigned,1032> lo{},hi{};
            for(auto e:keys){++lo[e.key&65535];++hi[e.key>>16];}
            unsigned a=0,b=0;
            for(size_t i=0;i<support.size()+8;i++){
                auto x=lo[i],y=hi[i];
                lo[i]=a;hi[i]=b;
                a+=x;b+=y;
            }
            for(auto e:keys)scratch[lo[e.key&65535]++]=e;
            for(auto e:scratch)keys[hi[e.key>>16]++]=e;
        }
        current.clear();output.clear();
        unsigned last=~0u;
        for(auto e:keys){
            const double* p=samples.data()+e.offset;
            if(e.key==last){current.back()[9]+=p[9]; continue;}
            last=e.key;
            Row r{};
            std::copy_n(p,11,r.begin());
            if(r[0]>r[1]){
                std::swap(r[0],r[1]);
                for(int k=5;k<=7;++k)r[k]=-r[k];
            }
            current.push_back(r);
        }
        auto id=[](const Row& r){return (unsigned(r[0])<<16)|unsigned(r[1]);};
        size_t a=0,b=0;
        while(a<previous.size() || b<current.size()){
            unsigned old=a<previous.size()?id(previous[a]):~0u;
            unsigned now=b<current.size()?id(current[b]):~0u;
            if(old<now){
                auto row=previous[a++];row[9]=row[10]=0;row[11]=3;
                output.push_back(row);
            }else{
                auto row=current[b++];row[11]=1;
                if(old==now){++a;row[11]=2;}
                output.push_back(row);
            }
        }
        previous.swap(current);
    }

    template<class Gaps>
    bool rest(Body* b,int n,const Gaps& gaps,bool reset,unsigned char* asleep){
        if(reset)std::fill(support.begin(),support.end(),Support{});
        std::fill(wake.begin(),wake.end(),0);
        std::fill(base.begin(),base.end(),-1);
        for(auto& r:previous){
            int i=int(r[0]),j=int(r[1]);
            if(j>=n)continue;
            double impulse=r[9];
            if(impulse*support[i].massInv>.18)wake[i]=1;
            if(impulse*support[j].massInv>.18)wake[j]=1;
            if(abs(r[7])<.93)continue;
            if(r[7]<0)std::swap(i,j); // j rests above i
            if(support[i].parent<0 || b[j].p.z<=b[i].p.z)continue;
            V offset=b[j].p-b[i].p;
            offset.z=0;
            bool inside=true;
            for(int k=0;k<3;k++)if(abs(dot(offset,b[i].r[k]))>.82*b[i].h[k])inside=false;
            if(inside)base[j]=i;
        }
        // A boxed-in dynamic body must be allowed to displace its neighbours.
        bool trapped=false,repair=false;
        for(auto& g:gaps){
            double excess=g.target-dot(g.b->p-g.a->p,g.normal);
            if(excess<.00045)continue;
            if(excess>.0014)repair=true;
            trapped=true;
            int i=int(g.a-b),j=int(g.b-b);
            if(i<n)wake[i]=2;
            if(j<n)wake[j]=2;
        }
        // A wedged pair can have two awake members and sleeping neighbours
        // on both sides. Release the surrounding patch, not only the pair.
        if(trapped){
            for(int i=0;i<n;i++)if(wake[i]==2){
                for(int j=0;j<n;j++){
                    V d=b[i].p-b[j].p;
                    if(dot(d,d)<.64 && !wake[j])wake[j]=1;
                }
            }
        }
        // Waking a support propagates to every dependent before the next solve.
        bool changed;
        do{
            changed=false;
            for(int i=0;i<n;i++){
                auto& s=support[i];
                if(s.parent<0)continue;
                if(wake[i] || (s.parent<n && support[s.parent].parent<0)){
                    b[i].im=s.massInv;s=Support{};wake[i]=1;changed=true;
                }
            }
        }while(changed);
        for(int i=0;i<n;i++){
            auto& s=support[i];auto& body=b[i];
            if(s.parent<0 && body.im>0){
                int parent=base[i];
                double bottom=body.p.z-body.bounds().z;
                if(bottom>=-.00036 && bottom<=.0005)parent=n;
                if(wake[i] || parent<0 || (parent<n && support[parent].parent<0)){
                    s.quiet=0;continue;
                }
                double r2=0;for(double h:body.h)r2+=h*h;
                if(std::sqrt(dot(body.v,body.v))+std::sqrt(r2*dot(body.w,body.w))>=.12){
                    s.quiet=0;continue;
                }
                if(++s.quiet>=12){
                    s.parent=parent;s.massInv=body.im;
                    body.im=0;body.v={};body.w={};
                }
            }
        }
        for(int i=0;i<n;i++)asleep[i]=support[i].parent>=0;
        return repair;
    }
};
