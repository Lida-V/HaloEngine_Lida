// EI15/16: small software preview for rigid boxes. No graphics driver required.
// Projection is perspective, depth is reciprocal camera distance.
#pragma once
#include <cstdint>
namespace preview {
struct Point { double x,y,z; };
struct Pixel { unsigned char r,g,b; };
struct Raster {
    int w,h;
    Pixel* image;
    float* z;
    const double* camera;
    Point project(V p) const {
        auto t=[&](int k){auto a=camera+k;return p.x*a[0]+p.y*a[1]+p.z*a[2]+a[3];};
        double d=t(8);
        if(d<.05)return {};
        return {t(0)/d,t(4)/d,1./d};
    }
    // The four corners form a convex quad. Interpolate 1/z across each span.
    void quad(Point a,Point b,Point c,Point d,Pixel color,bool shadow){
        if(!a.z||!b.z||!c.z||!d.z)return;
        Point q[]={a,b,c,d,a};
        int ymin=int(std::ceil(clamp(std::min({a.y,b.y,c.y,d.y})-.5,0.,double(h))));
        int ymax=int(std::ceil(clamp(std::max({a.y,b.y,c.y,d.y})-.5,0.,double(h))));
        for(int y=ymin;y<ymax;y++){
            double v=y+.5,lo=1e20,hi=-1e20,z0=0,z1=0;
            for(int j=0;j<4;j++){
                const auto& p=q[j];const auto& r=q[j+1];
                if((p.y<=v)==(r.y<=v))continue;
                double t=(v-p.y)/(r.y-p.y);
                double x=p.x+(r.x-p.x)*t,depth=p.z+(r.z-p.z)*t;
                if(x<lo){lo=x;z0=depth;}
                if(x>hi){hi=x;z1=depth;}
            }
            if(hi<=lo)continue;
            int x0=int(std::ceil(clamp(lo-.5,0.,double(w))));
            int x1=int(std::ceil(clamp(hi-.5,0.,double(w))));
            float slope=float((z1-z0)/(hi-lo)),depth=float(z0+(x0+.5-lo)*slope);
            int end=y*w+x1;
            if(shadow){
                for(int i=y*w+x0;i<end;i++)if(!z[i]){
                    Pixel p=image[i];
                    image[i]={uint8_t(p.r*.55),uint8_t(p.g*.62),uint8_t(p.b*.73)};
                    z[i]=-1.f;
                }
            }else{
                for(int i=y*w+x0;i<end;i++,depth+=slope)if(depth>z[i]){
                    z[i]=depth;image[i]=color;
                }
            }
        }
    }
    void box(const double* pose,const double* h0,int seed,bool clay){
        V center={pose[0],pose[1],pose[2]},eye={camera[12],camera[13],camera[14]},light={-.55,-.7,1.};
        V axis[3];
        for(int i=0;i<3;i++)axis[i]={pose[3+i],pose[6+i],pose[9+i]};
        Point pt[8],floor[8];
        for(int i=0;i<8;i++){
            V p=center;
            for(int j=0;j<3;j++)p=p+axis[j]*((i&(1<<j))?h0[j]:-h0[j]);
            pt[i]=project(p);
            floor[i]=project(p-light*p.z);
        }
        const Pixel palette[]={{201,115,73},{218,146,93},{187,94,65},{223,157,108},{189,112,81}};
        Pixel base=clay?Pixel{214,211,205}:palette[(unsigned(seed)*2654435761U>>16)%5];
        for(int k=0;k<3;k++){
            int u=1<<((k+1)%3),v=1<<((k+2)%3);
            int side=dot(light,axis[k])>0?(1<<k):0;
            quad(floor[side],floor[side^u],floor[side^u^v],floor[side^v],{},true);
            double view=dot(eye-center,axis[k]);
            if(abs(view)<=h0[k])continue;
            side=view>0?(1<<k):0;
            V n=axis[k]*sign(view);
            double scale=.63+.30*std::max(0.,dot(n,light))+.10*n.z;
            Pixel color{uint8_t(scale*base.r),uint8_t(scale*base.g),uint8_t(scale*base.b)};
            quad(pt[side],pt[side^u],pt[side^u^v],pt[side^v],color,false);
        }
    }
};
}
API int ei_box_preview(const double* poses,const double* halves,int count,const double* camera,
                       int w,int h,preview::Pixel* out,float* depth,int clay){
    if(!poses||!halves||!camera||!out||!depth||w<1||h<1||w>4096||h>4096||count<1||count>1024)return -1;
    preview::Raster r{w,h,out,depth,camera};
    for(int i=0;i<count;i++)r.box(poses+12*i,halves+3*i,i,clay!=0);
    return 0;
}
