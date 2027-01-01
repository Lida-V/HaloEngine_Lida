// 既存のTreeを動かさず、線分を登録時の座標に戻す。姿勢は発音時刻ごとに共用。
using Ray=void(*)(void*,int,const double*,const double*,double,double*,int*);
struct Obstacle {
    void* tree;
    const double* vertices;
    const int* faces;
    const unsigned char* edges;
    const double* bounds;
};
struct Pose {
    Vec origin,rest;
    double c,s,scale;
    Vec local(Vec p) const {
        Vec d=p-origin;
        return along(rest,{c*d[0]+s*d[1],-s*d[0]+c*d[1],d[2]},scale);
    }
    Vec world(Vec p) const {
        Vec d=p-rest;
        return along(origin,{c*d[0]-s*d[1],s*d[0]+c*d[1],d[2]},1./scale);
    }
};
struct Meshes {
    int count;
    Ray ray;
    const Obstacle* object;
    const Pose* pose;
    int hit(int i,Vec a,Vec b) const {
        if(pose[i].scale<=0) return -1;
        Vec x=pose[i].local(a),d=pose[i].local(b)-x;
        double low=0.,high=1.;
        auto box=object[i].bounds;
        for(int k=0;k<3;k++){
            if(d[k]==0.){
                if(x[k]<box[k] || x[k]>box[3+k]) return -1;
            }else{
                double p=(box[k]-x[k])/d[k],q=(box[3+k]-x[k])/d[k];
                low=std::max(low,std::min(p,q));
                high=std::min(high,std::max(p,q));
                if(low>high) return -1;
            }
        }
        double len=length(d);
        if(len<=.04) return -1;
        for(double& k:d) k/=len;
        x=along(x,d,.02);
        int face=-1;
        double dist;
        ray(object[i].tree,1,x.data(),d.data(),len-.04,&dist,&face);
        return face;
    }
    struct Contact {int index,face;};
    Contact first(Vec a,Vec b) const {
        for(int i=0;i<count;i++){
            int f=hit(i,a,b);
            if(f>=0) return {i,f};
        }
        return {count,-1};
    }
    bool blocked(Vec a,Vec b) const {return first(a,b).face>=0;}
    double edge(Vec a,Vec b,Contact direct,Vec& point) const {
        double best=INFINITY;
        // 直達音で調べた物体までは再探索しない。後続の物体の辺も候補に残す。
        for(int i=direct.index;i<count;i++){
            int f=i==direct.index ? direct.face : hit(i,a,b);
            if(f<0) continue;
            const auto& mesh=object[i];
            auto vertex=[&](int j){
                auto p=mesh.vertices+3*mesh.faces[3*f+j];
                return pose[i].world({p[0],p[1],p[2]});
            };
            for(int k=0;k<3;k++){
                if(!mesh.edges[3*f+k]) continue;
                Vec x=vertex(k),v=vertex((k+1)%3)-x;
                double len=length(v);
                if(len<1.e-8) continue;
                for(double& t:v) t/=len;
                double u=dot(a-x,v),w=dot(b-x,v);
                double da=length(a-along(x,v,u)),db=length(b-along(x,v,w));
                Vec h=along(x,v,std::clamp((db*u+da*w)/std::max(1.e-10,da+db),0.,len));
                double d=length(h-a)+length(b-h);
                if(d<best && !blocked(a,h) && !blocked(h,b)){point=h;best=d;}
            }
        }
        return best;
    }
};
