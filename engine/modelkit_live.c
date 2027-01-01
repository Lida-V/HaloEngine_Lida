/* Copyright (c) 2026 Lida. MC36 opaque CPU playback, same edge and tie rules as Preview. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static int lower(double v, int n) { return v <= 0 ? 0 : v >= n ? n : (int)ceil(v); }
static int upper(double v, int n) { return v < 0 ? 0 : v >= n ? n : (int)v + 1; }

static inline double lesser(double a,double b) { return a<b?a:b; }
static inline double greater(double a,double b) { return a>b?a:b; }

/* 4本の骨を頂点ごとにまとめる。 */
static inline int blend_matrix(int i,int bones,const uint16_t *joint,const float *weight,
                               const double *matrix,double *a) {
    for(int j=0;j<4;++j) {
        double w=weight[4LL*i+j];
        int k=joint[4LL*i+j];
        if(k>=bones) return 0;
        if(!w) continue;
        for(int c=0;c<12;++c) a[c]+=w*matrix[16LL*k+c];
    }
    return 1;
}

static inline void move_point(const double *v,const double *a,double *out) {
    for(int j=0;j<3;++j) {
        const double *p=a+4*j;
        out[j]=v[0]*p[0]+v[1]*p[1]+v[2]*p[2]+p[3];
    }
}

API int mk_skin_v1(int count,int bones,const double *pos,const uint16_t *joint,
                   const float *weight,const double *matrix,double *out) {
    for(int i=0;i<count;++i) {
        double a[12]={0};
        if(!blend_matrix(i,bones,joint,weight,matrix,a)) return 0;
        move_point(pos+3LL*i,a,out+3LL*i);
    }
    return 1;
}

/* Bounded batches, restart at a triangle boundary. */
API int mk_samples_v1(int n,int count,const double *a,const double *b,const double *c,
                      const uint8_t *use,int *cursor,int capacity,double *out) {
    if(n<1 || n>4096 || capacity<n*n || *cursor<0) return -1;
    int hits=0;
    for(int i=*cursor;i<count;++i) {
        *cursor=i+1;
        if(!use[i]) continue;
        const double *p=a+3LL*i,*q=b+3LL*i,*r=c+3LL*i;
        double bx=q[0]-p[0],by=q[1]-p[1],cx=r[0]-p[0],cy=r[1]-p[1];
        double det=bx*cy-by*cx;
        if(fabs(det)<1e-12) continue;
        int left=lower(lesser(p[0],lesser(q[0],r[0])),n),right=upper(greater(p[0],greater(q[0],r[0])),n);
        int top=lower(lesser(p[1],lesser(q[1],r[1])),n),bottom=upper(greater(p[1],greater(q[1],r[1])),n);
        if(right<=left || bottom<=top) continue;
        if(capacity-hits<(right-left)*(bottom-top)) { *cursor=i; break; }
        for(int y=top;y<bottom;y++) for(int x=left;x<right;x++) {
            double s=((x-p[0])*cy-(y-p[1])*cx)/det,t=(bx*(y-p[1])-by*(x-p[0]))/det;
            if(s < -1e-9 || t < -1e-9 || s+t > 1+1e-9) continue;
            double *d=out+5LL*hits++;
            d[0]=y*n+x; d[1]=i; d[2]=s; d[3]=t; d[4]=p[2]+s*(q[2]-p[2])+t*(r[2]-p[2]);
        }
    }
    return hits;
}

typedef struct {
    const double *uv;
    const uint8_t *image;
    int width,height,wrap_s,wrap_t;
} Map;

static int coord(double p,int n,int wrap) {
    if (!isfinite(p)) return 0;
    if (wrap==33071) p=lesser(1.,greater(0.,p));
    else if (wrap==33648) p=1.-fabs(p-2.*floor(p*.5)-1.);
    else p-=floor(p);
    return p>=1.?n-1:(int)(p*n);
}

static const uint8_t *sample(const Map *m,const int32_t *t,double u,double w) {
    const double *a=m->uv+2LL*t[0], *b=m->uv+2LL*t[1], *c=m->uv+2LL*t[2];
    int x=coord((1-u-w)*a[0]+u*b[0]+w*c[0],m->width,m->wrap_s);
    int y=coord((1-u-w)*a[1]+u*b[1]+w*c[1],m->height,m->wrap_t);
    return m->image+3LL*(x+(int64_t)y*m->width);
}

static double shade(double x,double y,double z) {
    double light=(-.45*x-.57*y+.685*z)/greater(1e-15,sqrt(x*x+y*y+z*z));
    return .32+.68*lesser(1.,greater(0.,light));
}

typedef struct {
    int face,next;
    double z,alpha,lit[3];
} Layer;

typedef struct {
    const double *mode,*opacity;
    const uint8_t *const *alpha;
    Layer *pool;
    int capacity;
} Blend;

static int paint(int n, int nv, int nf, int nm, const double *xyz,
                   const int32_t *faces, const int32_t *slots, const double *palette,
                   double *depth, int32_t *owner, uint8_t *rgb,
                   const double *edges, const uint8_t *table, const Map *maps,
                   const double *colors, const double *linear, const Blend *blend) {
    int count=0;
    if (n < 1 || n > 4096 || nv <= 0 || nf <= 0 || nm <= 0) return 0;
    for (int i=0;i<n*n;i++) {
        depth[i]=-INFINITY;
        owner[i]=-1;
        rgb[3*i]=238; rgb[3*i+1]=241; rgb[3*i+2]=244;
    }
    for (int f=0; f<nf; ++f) {
        const int32_t *t = faces + 3LL*f;
        for (int k=0;k<3;k++) if ((unsigned)t[k] >= (unsigned)nv) return 0;
        if ((unsigned)slots[f] >= (unsigned)nm) return 0;
        const double *m=palette+11LL*slots[f];
        const Map *r=maps ? maps+5LL*slots[f] : 0;
        const double *a=xyz+3LL*t[0], *b=xyz+3LL*t[1], *c=xyz+3LL*t[2];
        double bx=b[0]-a[0], by=b[1]-a[1], bz=b[2]-a[2];
        double cx=c[0]-a[0], cy=c[1]-a[1], cz=c[2]-a[2];
        double det=bx*cy-by*cx;
        if (fabs(det)<1e-12 || (det>0 && !m[6])) continue;
        int l=lower(lesser(a[0],lesser(b[0],c[0])),n), right=upper(greater(a[0],greater(b[0],c[0])),n);
        int top=lower(lesser(a[1],lesser(b[1],c[1])),n), d=upper(greater(a[1],greater(b[1],c[1])),n);
        if (l>=right || top>=d) continue;
        uint8_t color[3];
        int ready=0;
        for (int y=top;y<d;++y) for (int x=l;x<right;++x) {
            double u=((x-a[0])*cy-(y-a[1])*cx)/det, w=(bx*(y-a[1])-by*(x-a[0]))/det;
            if (u < -1e-9 || w < -1e-9 || u+w > 1+1e-9) continue;
            int i=y*n+x;
            double z=a[2]+u*bz+w*cz;
            if (!blend && z<=depth[i]) continue;
            double opacity=1.,lit[3];
            if (blend) {
                const double *mode=blend->mode+3LL*slots[f];
                if (mode[0]) {
                    const double *a=blend->opacity;
                    opacity=mode[1]*((1-u-w)*a[t[0]]+u*a[t[1]]+w*a[t[2]]);
                    const uint8_t *alpha=blend->alpha[slots[f]];
                    if (alpha) opacity*=alpha[(sample(r,t,u,w)-r->image)/3]/255.;
                    if (mode[0]==1.) opacity=opacity>=mode[2];
                    if (!(opacity>0)) continue;
                }
            }
            if (!ready) {
                double nx=by*cz-bz*cy, ny=bz*cx-bx*cz;
                double sign=det>0?1:-1;
                double s=shade(nx*sign,ny*sign,fabs(det));
                const uint8_t *base=0,*emission=0;
                if (r) {
                    if (r[0].image) base=sample(r,t,u,w);
                    if (r[1].image) emission=sample(r+1,t,u,w);
                    if (r[2].image) {
                        const double *ua=r[2].uv+2LL*t[0], *ub=r[2].uv+2LL*t[1], *uc=r[2].uv+2LL*t[2];
                        double h=ub[1]-ua[1], k=uc[1]-ua[1], area=(ub[0]-ua[0])*k-(uc[0]-ua[0])*h;
                        if (fabs(area)>=1e-12) {
                            double tx=bx*k-cx*h,ty=by*k-cy*h,tz=bz*k-cz*h;
                            double direction=area<0?-1.:1.;
                            double inv=direction/greater(1e-15,sqrt(tx*tx+ty*ty+tz*tz));
                            tx*=inv; ty*=inv; tz*=inv;
                            inv=sign/sqrt(nx*nx+ny*ny+det*det);
                            nx*=inv; ny*=inv;
                            double nz=det*inv;
                            const uint8_t *p=sample(r+2,t,u,w);
                            double l=(p[0]/127.5-1)*m[7], j=(p[1]/127.5-1)*m[7]*direction, v=p[2]/127.5-1;
                            s=shade(tx*l-(ny*tz-nz*ty)*j+nx*v,
                                    ty*l-(nz*tx-nx*tz)*j+ny*v,
                                    tz*l-(nx*ty-ny*tx)*j+nz*v);
                        }
                    }
                    if (r[3].image) {
                        const uint8_t *p=sample(r+3,t,u,w);
                        double s2=s*s,s4=s2*s2;
                        s+=(.05+.45*(p[2]/255.)*m[8])*(1-(p[1]/255.)*m[9])*s4*s4;
                    }
                    if (r[4].image) s*=1+m[10]*(sample(r+4,t,u,w)[0]/255.-1);
                }
                for (int k=0;k<3;++k) {
                    double paint=m[k]*(base?linear[base[k]]:1);
                    if (colors) paint*=(1-u-w)*colors[3LL*t[0]+k]+u*colors[3LL*t[1]+k]+w*colors[3LL*t[2]+k];
                    double value=lesser(1.,greater(0.,paint*s+m[k+3]*(emission?linear[emission[k]]:1)));
                    if (!isfinite(value)) return 0;
                    if (blend) {lit[k]=value; continue;}
                    int q=table[(int)(4096*value)];
                    while (q<255 && value>edges[q]) ++q;
                    color[k]=(uint8_t)q;
                }
                ready=!blend && !r && !colors;
            }
            if (blend) {
                /* Far to near. A shared edge in one material contributes only once. */
                int *link=owner+i,skip=0;
                while (*link>=0) {
                    Layer *prev=blend->pool+*link;
                    if (fabs(prev->z-z)<=1.e-9 && slots[prev->face]==slots[f]) {skip=1; break;}
                    if (prev->z>=z) break;
                    link=&prev->next;
                }
                if (skip) continue;
                if (count>=blend->capacity) return -1;
                Layer *entry=blend->pool+count;
                entry->face=f; entry->next=*link; entry->z=z; entry->alpha=opacity;
                for(int k=0;k<3;k++) entry->lit[k]=lit[k];
                *link=count++;
                continue;
            }
            depth[i]=z;
            owner[i]=f;
            for (int k=0;k<3;++k) rgb[3*i+k]=color[k];
        }
    }
    if (blend) for (int i=0;i<n*n;i++) {
        if (owner[i]<0) continue;
        double out[3]={linear[238],linear[241],linear[244]};
        for (int j=owner[i];j>=0;) {
            Layer *v=blend->pool+j;
            for (int k=0;k<3;k++) out[k]+=(v->lit[k]-out[k])*v->alpha;
            owner[i]=v->face;
            j=v->next;
        }
        for (int k=0;k<3;k++) {
            double value=lesser(1.,greater(0.,out[k]));
            int q=table[(int)(4096*value)];
            while (q<255 && value>edges[q]) ++q;
            rgb[3*i+k]=(uint8_t)q;
        }
    }
    return 1;
}

API int mk_live_v3(int n,int nv,int nf,int nm,const double *xyz,
                   const int32_t *faces,const int32_t *slots,const double *palette,
                   double *depth,int32_t *owner,uint8_t *rgb,
                   const double *edges,const uint8_t *table,const Map *maps,
                   const double *colors,const double *linear) {
    return paint(n,nv,nf,nm,xyz,faces,slots,palette,depth,owner,rgb,edges,table,maps,colors,linear,0);
}

API int mk_layers_v1(int n,int nv,int nf,int nm,const double *xyz,
                     const int32_t *faces,const int32_t *slots,const double *palette,
                     double *depth,int32_t *owner,uint8_t *rgb,
                     const double *edges,const uint8_t *table,const Map *maps,
                     const double *colors,const double *linear,const Blend *blend) {
    return paint(n,nv,nf,nm,xyz,faces,slots,palette,depth,owner,rgb,edges,table,maps,colors,linear,blend);
}

#include "modelkit_fine.inl"
