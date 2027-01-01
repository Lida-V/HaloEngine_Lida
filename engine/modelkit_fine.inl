/* Copyright (c) 2026 Lida. MC37 精密表示。finish.py と light.py が照合元。 */
typedef struct { double x,y,z; } V3;
typedef struct { double x,y; } V2;
typedef struct {
    const V2 *uv;
    const float *level[16];
    int w,h,wrapS,wrapT,minify,magnify,levels,channels;
} FineMap;
typedef struct {
    V3 base,emit;
    double alpha,cutoff,metal,rough,ao,scale,ior;
    int mode,both,unlit;
    FineMap maps[6]; /* 基本色・発光・法線・金属と粗さ・遮蔽・アルファ */
} FineMat;
typedef struct { double z,u,v; int face,next; } Hit;
typedef struct {
    int n,nv,nf,nm,side,capacity;
    const V3 *pos,*projected,*colors,*smooth;
    const double *tangent,*opacity;
    const int32_t *faces,*slots;
    const FineMat *mats;
    double *depth;
    Hit *pool;
    int32_t *head;
    uint8_t *rgb;
    const double *edges;
    const uint8_t *table;
    V3 light,halfway,background;
} Fine;

static inline V3 vec(double x,double y,double z){ V3 a={x,y,z}; return a; }
static inline V3 add(V3 a,V3 b){ return vec(a.x+b.x,a.y+b.y,a.z+b.z); }
static inline V3 sub(V3 a,V3 b){ return vec(a.x-b.x,a.y-b.y,a.z-b.z); }
static inline V3 mul(V3 a,V3 b){ return vec(a.x*b.x,a.y*b.y,a.z*b.z); }
static inline V3 times(V3 a,double s){ return vec(a.x*s,a.y*s,a.z*s); }
static inline double dot(V3 a,V3 b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline V3 cross(V3 a,V3 b){ return vec(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x); }
static inline V3 unit(V3 a){ return times(a,1./greater(1.e-15,sqrt(dot(a,a)))); }
static inline double sat(double a){ return lesser(1.,greater(0.,a)); }
static inline V3 mix3(V3 a,V3 b,double t){ return add(times(a,1-t),times(b,t)); }
static inline V3 interp(const V3 *v,const int *ids,V3 w){
    return add(add(times(v[ids[0]],w.x),times(v[ids[1]],w.y)),times(v[ids[2]],w.z));
}
static inline double opacity_at(const Fine *s,const int *ids,V3 w){
    return s->opacity[ids[0]]*w.x+s->opacity[ids[1]]*w.y+s->opacity[ids[2]]*w.z;
}
/* 変形後の法線は逆転置、接線は変形行列を掛けて法線と直交させる。 */
API int mk_skin_frame_v1(int count,int bones,const double *pos,const uint16_t *joint,
                         const float *weight,const double *matrix,double *out,
                         V3 *normal,V3 *tangent,double *handedness) {
    for(int i=0;i<count;++i) {
        double a[12]={0};
        if(!blend_matrix(i,bones,joint,weight,matrix,a)) return 0;
        move_point(pos+3LL*i,a,out+3LL*i);
        V3 x=vec(a[0],a[1],a[2]),y=vec(a[4],a[5],a[6]),z=vec(a[8],a[9],a[10]);
        V3 row=cross(y,z),n=normal[i];
        double det=dot(x,row),sign=(det>0)-(det<0);
        n=vec(dot(row,n),dot(cross(z,x),n),dot(cross(x,y),n));
        normal[i]=n=unit(unit(times(n,sign)));
        if(tangent) {
            V3 t=tangent[i];
            t=vec(dot(x,t),dot(y,t),dot(z,t));
            tangent[i]=unit(sub(t,times(n,dot(t,n))));
            handedness[i]*=sign;
        }
    }
    return 1;
}

static int wrap_index(int i,int n,int mode) {
    if ((unsigned)i<(unsigned)n) return i;
    if (mode==33071) return i<0?0:n-1;
    int period=mode==33648?2*n:n;
    i%=period;
    if (i<0) i+=period;
    return i>=n?period-1-i:i;
}
static inline V3 tap(const float *im,int x,int y,int w,int channels) {
    const float *p=im+((int64_t)y*w+x)*channels;
    return channels==1?vec(*p,0,0):vec(p[0],p[1],p[2]);
}
static V3 read_level(const FineMap *m,V2 p,int level,int nearest) {
    int w=m->w>>level,h=m->h>>level;
    if(!w) w=1;
    if(!h) h=1;
    const float *im=m->level[level];
    double x=p.x*w-(nearest?0:.5),y=p.y*h-(nearest?0:.5);
    int ix=(int)floor(x),iy=(int)floor(y);
    int l=wrap_index(ix,w,m->wrapS),t=wrap_index(iy,h,m->wrapT);
    V3 a=tap(im,l,t,w,m->channels);
    if(nearest) return a;
    int r=wrap_index(ix+1,w,m->wrapS),b=wrap_index(iy+1,h,m->wrapT);
    return mix3(mix3(a,tap(im,r,t,w,m->channels),x-ix),
                mix3(tap(im,l,b,w,m->channels),tap(im,r,b,w,m->channels),x-ix),y-iy);
}
static V3 fine_read(const FineMap *m,const int *ids,V3 weights,V3 ab,V3 ac,int shadow) {
    if (!m->uv) return vec(1,1,1);
    if (m->w==1 && m->h==1) return tap(m->level[0],0,0,1,m->channels);
    V2 a=m->uv[ids[0]],b=m->uv[ids[1]],c=m->uv[ids[2]];
    V2 p={a.x*weights.x+b.x*weights.y+c.x*weights.z,a.y*weights.x+b.y*weights.y+c.y*weights.z};
    int filter=m->magnify;
    double lod=0;
    if (!shadow) {
        V2 u={(b.x-a.x)*m->w,(b.y-a.y)*m->h},v={(c.x-a.x)*m->w,(c.y-a.y)*m->h};
        V2 dx={u.x*ac.y-v.x*ab.y,u.y*ac.y-v.y*ab.y},dy={v.x*ab.x-u.x*ac.x,v.y*ab.x-u.y*ac.x};
        double rho=sqrt(greater(dx.x*dx.x+dx.y*dx.y,dy.x*dy.x+dy.y*dy.y))/
                   greater(1.e-12,fabs(ab.x*ac.y-ab.y*ac.x));
        if (rho>1) {
            filter=m->minify;
            if(filter>=9984) lod=lesser(log2(rho),m->levels-1);
            if(filter==9984 || filter==9985) lod=nearbyint(lod);
        }
    } else if(!filter) filter=m->minify;
    int level=(int)lod,nearby=filter==9728 || filter==9984 || filter==9986;
    V3 value=read_level(m,p,level,nearby);
    if(lod>level) value=mix3(value,read_level(m,p,level+1,nearby),lod-level);
    return value;
}

static double shadow_at(const Fine *s,const int *ids,V3 w,double nl) {
    if (!s->side) return 1;
    V3 p=interp(s->projected,ids,w);
    int n=s->side;
    int x=(int)lesser(n-2,greater(0,floor(p.x))),y=(int)lesser(n-2,greater(0,floor(p.y)));
    const double *d=s->depth+y*n+x;
    double u=p.x-x,v=p.y-y,z=p.z+1.45/greater(.15,nl);
    return ((1-u)*(z>=d[0])+u*(z>=d[1]))*(1-v)+((1-u)*(z>=d[n])+u*(z>=d[n+1]))*v;
}

static V3 perturb(const Fine *s,const FineMat *m,const int *ids,V3 w,V3 ab,V3 ac,V3 n) {
    const FineMap *r=m->maps+2;
    V2 a=r->uv[ids[0]],b=r->uv[ids[1]],c=r->uv[ids[2]];
    double det=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
    double sign=det<0?-1.:1.;
    V3 t=times(sub(times(ab,c.y-a.y),times(ac,b.y-a.y)),sign);
    if (s->tangent) {
        const double *x=s->tangent+4LL*ids[0],*y=s->tangent+4LL*ids[1],*z=s->tangent+4LL*ids[2];
        double q[4];
        for(int i=0;i<4;i++) q[i]=x[i]*w.x+y[i]*w.y+z[i]*w.z;
        if(fabs(q[3])>.1) {t=vec(q[0],q[1],q[2]); sign=q[3]<0?-1.:1.; det=1.;}
    }
    if(fabs(det)<=1.e-12) return n;
    t=unit(sub(t,times(n,dot(n,t))));
    V3 local=sub(times(fine_read(r,ids,w,ab,ac,0),2),vec(1,1,1));
    V3 q=add(add(times(t,local.x*m->scale),times(cross(n,t),-sign*local.y*m->scale)),times(n,local.z));
    return dot(q,q)>1.e-12?unit(q):n;
}

static V3 fine_shade(const Fine *s,const FineMat *m,const int *ids,V3 w,V3 ab,V3 ac) {
    const FineMap *r=m->maps;
    V3 base=mul(m->base,fine_read(r,ids,w,ab,ac,0));
    if(s->colors) base=mul(base,interp(s->colors,ids,w));
    if(m->unlit) return base;
    V3 n=unit(cross(ab,ac));
    if(n.z<0) n=times(n,-1);
    if(s->smooth) {
        V3 q=interp(s->smooth,ids,w);
        if(dot(q,q)>1.e-12) n=times(unit(q),dot(q,n)<0?-1:1);
    }
    if(r[2].uv) n=perturb(s,m,ids,w,ab,ac,n);
    V3 mr=fine_read(r+3,ids,w,ab,ac,0);
    double rough=m->rough*mr.y,metal=m->metal*mr.z;
    double ao=1.+m->ao*(fine_read(r+4,ids,w,ab,ac,0).x-1.);
    double nl=sat(dot(n,s->light)),nv=greater(.001,sat(n.z)),nh=sat(dot(n,s->halfway));
    double a=greater(rough,.18),a2=a*a*a*a,d0=1.+nh*nh*(a2-1.);
    double d=a2/(3.141592653589793*d0*d0);
    double vis=.5/greater(1.e-9,nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2));
    double k=(m->ior-1.)/(m->ior+1.),f=k*k*(1.-metal),e=1.-s->halfway.z;
    V3 one=vec(1,1,1),f0=add(vec(f,f,f),times(base,metal));
    V3 fresnel=add(f0,times(sub(one,f0),e*e*e*e*e));
    V3 diffuse=mul(times(base,1.-metal),sub(one,fresnel));
    V3 direct=times(add(times(diffuse,.88),times(fresnel,2.6*d*vis)),nl*shadow_at(s,ids,w,nl));
    V3 ambient=mix3(vec(.18,.14,.11),vec(.24,.31,.40),.5-.5*n.y);
    V3 indirect=times(add(mul(ambient,diffuse),times(f0,.47-.24*rough)),ao);
    return add(add(direct,indirect),mul(m->emit,fine_read(r+1,ids,w,ab,ac,0)));
}

/* 深度と面番号を先に確定し、画素を分担しても重ね順を変えない。 */
/* 各帯は自分の行と作業領域だけに書く。元の面順と同じ深度の優先順を保つ。 */
static int fine_raster(const Fine *s,int shadow,int band,int bands,const uint8_t *mask) {
    int n=shadow?s->side:s->n;
    int begin=(n*band+bands-1)/bands,end=(n*(band+1)+bands-1)/bands;
    int used=(int)((int64_t)s->capacity*band/bands);
    int limit=(int)((int64_t)s->capacity*(band+1)/bands);
    const V3 *points=shadow?s->projected:s->pos;
    if(!n) return 1;
    if(shadow) for(int i=begin*n;i<end*n;i++) s->depth[i]=-INFINITY;
    else for(int i=begin*n;i<end*n;i++) s->head[i]=-1;
    for(int f=0;f<s->nf;f++) {
        if(mask && !(mask[f] & (1u<<band))) continue;
        const int *ids=s->faces+3LL*f;
        if((unsigned)s->slots[f]>=(unsigned)s->nm) return 0;
        for(int k=0;k<3;k++) if((unsigned)ids[k]>=(unsigned)s->nv) return 0;
        const FineMat *m=s->mats+s->slots[f];
        if(shadow && m->mode==2) continue;
        V3 a=points[ids[0]],b=points[ids[1]],c=points[ids[2]],ab=sub(b,a),ac=sub(c,a);
        double det=ab.x*ac.y-ab.y*ac.x;
        if(fabs(det)<1.e-12 || (!shadow && det>0 && !m->both)) continue;
        int left=lower(lesser(a.x,lesser(b.x,c.x)),n),right=upper(greater(a.x,greater(b.x,c.x)),n);
        int top=lower(lesser(a.y,lesser(b.y,c.y)),n),bottom=upper(greater(a.y,greater(b.y,c.y)),n);
        if(top<begin) top=begin;
        if(bottom>end) bottom=end;
        for(int y=top;y<bottom;y++) for(int x=left;x<right;x++) {
            double u=((x-a.x)*ac.y-(y-a.y)*ac.x)/det,v=(ab.x*(y-a.y)-ab.y*(x-a.x))/det;
            if(u < -1.e-9 || v < -1.e-9 || u+v>1.+1.e-9) continue;
            int i=y*n+x;
            double z=a.z+u*ab.z+v*ac.z;
            if(shadow) {
                if(z<=s->depth[i]) continue;
                if(m->mode==1) {
                    V3 w=vec(1-u-v,u,v);
                    if(opacity_at(s,ids,w)*m->alpha*fine_read(m->maps+5,ids,w,ab,ac,1).x<m->cutoff) continue;
                }
                s->depth[i]=z;
                continue;
            }
            int *link=s->head+i,steps=0;
            if(*link>=0) {
                Hit *first=s->pool+*link;
                if(!s->mats[s->slots[first->face]].mode && z<=first->z) continue;
                if(!m->mode) {
                    while(*link>=0 && s->pool[*link].z<=z) *link=s->pool[*link].next;
                } else {
                    while(*link>=0 && s->pool[*link].z<z) {
                        if(++steps>512) return -1;
                        link=&s->pool[*link].next;
                    }
                }
            }
            if(used>=limit) return -1;
            Hit *h=s->pool+used;
            h->z=z; h->u=u; h->v=v; h->face=f; h->next=*link; *link=used++;
        }
    }
    return 1;
}

/* band=-1 で面ごとに画素中心を含む帯を列挙。画面と影は独立に準備できる。 */
API int mk_fine_bands_v1(const Fine *s,int shadow,int band,int bands,uint8_t *mask) {
    if(!s || !mask || bands<1 || bands>8 || band < -1 || band>=bands ||
       s->nv<1 || s->nf<1 || s->nm<1 || s->capacity<1) return 0;
    int n=shadow?s->side:s->n;
    const V3 *points=shadow?s->projected:s->pos;
    if(n<1 || n>1024 || !points) return 0;
    if(band>=0) return fine_raster(s,shadow,band,bands,mask);
    for(int f=0;f<s->nf;++f) {
        const int *ids=s->faces+3LL*f;
        for(int k=0;k<3;k++) if((unsigned)ids[k]>=(unsigned)s->nv) return 0;
        double a=points[ids[0]].y,b=points[ids[1]].y,c=points[ids[2]].y;
        int top=lower(lesser(a,lesser(b,c)),n),bottom=upper(greater(a,greater(b,c)),n);
        mask[f]=top>=bottom ? 0 : (uint8_t)((2u<<((bottom-1)*bands/n))-(1u<<(top*bands/n)));
    }
    return 1;
}

API int mk_fine_v1(const Fine *s,int start,int end) {
    if(!s || s->n<1 || s->n>1024 || s->side<0 || s->side>1024 || s->nv<1 || s->nf<1 || s->nm<1) return 0;
    if(start==-1) {
        int ok=fine_raster(s,1,0,1,NULL);
        return ok==1?fine_raster(s,0,0,1,NULL):ok;
    }
    if(start<0 || end>s->n*s->n || start>end) return 0;
    for(int i=start;i<end;i++) {
        V3 out=s->background;
        int owner=-1,prev=-1;
        double last=0;
        if(s->head[i]<0) {
            s->rgb[3*i]=238; s->rgb[3*i+1]=241; s->rgb[3*i+2]=244;
            continue;
        }
        for(int j=s->head[i];j>=0;) {
            const Hit *hit=s->pool+j;
            int f=hit->face,slot=s->slots[f];
            const FineMat *m=s->mats+slot;
            j=hit->next;
            if(prev==slot && fabs(hit->z-last)<=1.e-9) {last=hit->z; continue;}
            prev=slot; last=hit->z;
            const int *ids=s->faces+3LL*f;
            V3 a=s->pos[ids[0]],ab=sub(s->pos[ids[1]],a),ac=sub(s->pos[ids[2]],a);
            V3 w=vec(1.-hit->u-hit->v,hit->u,hit->v);
            double alpha=1.;
            if(m->mode) {
                alpha=m->alpha*opacity_at(s,ids,w)*fine_read(m->maps+5,ids,w,ab,ac,0).x;
                alpha=m->mode==1?(alpha>=m->cutoff):sat(alpha);
            }
            if(alpha>0) {
                V3 color=fine_shade(s,m,ids,w,ab,ac);
                out=add(out,times(sub(color,out),alpha));
                owner=f;
            }
        }
        s->head[i]=owner;
        double rgb[3]={out.x,out.y,out.z};
        for(int k=0;k<3;k++) {
            if(!isfinite(rgb[k])) return 0;
            double value=sat(rgb[k]);
            int q=s->table[(int)(4096*value)];
            while(q<255 && value>s->edges[q]) ++q;
            s->rgb[3*i+k]=(uint8_t)q;
        }
    }
    return 1;
}
