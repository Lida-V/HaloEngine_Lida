// Copyright (c) 2026 Lida
#include "halo_rubble_core.h"
extern "C" __declspec(dllexport) int hr_rubble(Body *b,int count,double bounce,double friction){
    if(!b||count<1||count>512)return 0;
    try{
        double ratio=0;
        for(int i=0;i<count;i++){
            Body &a=b[i];
            a.load=a.count=0; a.impulse={};
            if(!a.im)continue;
            double extent=std::min({a.h[0],a.h[1],a.h[2]});
            double speed=std::sqrt(dot(a.v,a.v))+std::sqrt(dot(a.w,a.w))*std::max({a.h[0],a.h[1],a.h[2]});
            ratio=std::max(ratio,speed/(120*extent));
        }
        int sub=int(std::ceil(clamp(ratio*1.5,2.,16.)));
        Solver solver{1./(120*sub),bounce,friction};
        for(int i=0;i<sub;i++)solver.step(b,count);
        return sub;
    }catch(...){return 0;}
}
