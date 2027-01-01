// Copyright (c) 2026 Lida
#define HALO_HISTORY
#include "shaders.hlsl"

cbuffer Previous : register(b6) {
    row_major float4x4 oldVP;
    float4 oldWind,oldSky,oldPos,oldOpt;
    float4 history;  // 前回のジッターxy、リセット、履歴の割合
    float4 oldBones[768];
}
struct MotionOut { float4 pos:SV_Position; float4 prior:PREV; };

float4 motionAt(float2 pixel,float z,float4 prior) {
    float2 before=(prior.xy/max(prior.w,.00001)*float2(.5,-.5)+.5)*size.xy;
    float2 motion=before-pixel+extra.zw-history.xy;
    if(history.z>0 || prior.w<=0) return float4(0,0,z,-1);
    return float4(clamp(motion,-16384,16384),z,prior.z/prior.w);
}
float4 BackgroundMotion(Q q):SV_Target {
    float z=depthMS.Load(int2(q.h.xy),0);
    float4 p=mul(IVP,float4(q.uv*float2(2,-2)+float2(-1,1),z,1));
    return motionAt(q.h.xy,z,mul(oldVP,p));
}
MotionOut movingPoint(VI v,float3 prev) {
    MotionOut o;
    o.pos=VSMain(v).h;
    if(v.ink==-37) { v.j=0; v.w=0; }
    float s=dot(v.w,1);
    if(s<.001) blowAt(prev,v.j,oldWind,oldSky,oldPos,oldOpt);
    else {
        float3 q=0;
        [unroll] for(int i=0;i<4;++i) {
            uint k=v.j[i]*3;
            float4 a=float4(prev,1);
            q+=v.w[i]*float3(dot(a,oldBones[k]),dot(a,oldBones[k+1]),dot(a,oldBones[k+2]));
        }
        prev=q/s;
    }
    o.prior=mul(oldVP,float4(prev,1));
    return o;
}
MotionOut MeshMotion(VI v,float3 prev:PREVIOUS) {return movingPoint(v,prev);}
MotionOut TreeMotion(uint start:PLACE0,uint id:SV_VertexID) {
    VI v=placed(start,id);
    return movingPoint(v,v.p);
}
MotionOut GrassMotion(uint start:INSTANCE0,uint id:SV_VertexID) {
    VO a=VSTuft(start,id);
    float3 p=a.r;
    blowAt(p,uint4(uint(a.uv.x),0,uint(a.uv.y),0),oldWind,oldSky,oldPos,oldOpt);
    MotionOut o;
    o.pos=a.h;
    o.prior=mul(oldVP,float4(p,1));
    return o;
}
float4 ObjectMotion(MotionOut m):SV_Target {
    float z=depthMS.Load(int2(m.pos.xy),0);
    clip(max(0.000002,abs(ddx(m.pos.z))+abs(ddy(m.pos.z)))-abs(m.pos.z-z));
    return motionAt(m.pos.xy,z,m.prior);
}
float4 FilterHistory(Q q):SV_Target {
    int2 p=int2(q.h.xy);
    float4 v=src2.Load(int3(p,0));
    float3 c=src.Load(int3(p,0)).rgb;
    float2 uv=q.uv+(v.xy+history.xy-extra.zw)/size.xy;
    if(history.z>0 || any(uv<=0) || any(uv>=1) || v.w<0) return float4(c,v.z);
    float4 prev=src3.SampleLevel(clampS,uv,0);
    if(abs(prev.a-v.w)>max(.00005,(1-v.w)*.02)) return float4(c,v.z);
    float3 lo=c,hi=c;
    [unroll] for(int y=-1;y<=1;y++) [unroll] for(int x=-1;x<=1;x++) {
        float3 a=src.Load(int3(clamp(p+int2(x,y),0,int2(size.xy)-1),0)).rgb;
        lo=min(lo,a);hi=max(hi,a);
    }
    float reactive=saturate(length(c-prev.rgb)*1.5);
    float weight=history.w*(1-.8*reactive)*saturate(1-length(v.xy)/64);
    return float4(lerp(c,clamp(prev.rgb,lo,hi),weight),v.z);
}
float4 HistoryColor(Q q):SV_Target {return float4(src.Load(int3(q.h.xy,0)).rgb,1);}
