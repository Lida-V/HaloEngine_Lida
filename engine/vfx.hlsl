// Copyright (c) 2026 Lida
// 座標と色はエンジンの世界軸・線形色。Frame は shaders.hlsl 冒頭と同じ配置。
cbuffer Frame : register(b0) {
  row_major float4x4 VP, LVP0, LVP1, IVP;
  float4 cam, sun, sunCol, horizon, top, headc, sky, look, post, fx, size, extra;
}
// VX28 透ける物の材質。p2 は shaders.hlsl の Mat と同じ位置
cbuffer Mat : register(b1) { float4 matHead[5], matP2; }
// VX28 立体の粒が落とす影。grain: 濃さ、奥行きの幅 m、1画素 m
cbuffer Cast : register(b11) { row_major float4x4 castVP; float4 grain; }
cbuffer Effect : register(b4) {
  float4 placement, style, boxCenter, field, colors[12];
}
struct Span { float4 a,b,c,d; };
StructuredBuffer<Span> parts : register(t21);
Texture3D<float> smoke : register(t22);
Texture2D<float4> behind : register(t20);   // 歪ませる前の絵
Texture2DMS<float,4> depthTex : register(t23);
Texture2D matTex : register(t1);
Texture2D<float> sun0 : register(t2), sun1 : register(t3);   // 場面の影
Texture2D<float> castMap : register(t33);
Texture2D<float> veil : register(t34);                       // VX28 透ける物の奥行き。無い所は1
Texture2D<float> actorMap : register(t35);                   // VX35 人物だけの奥行き。無い所は1
SamplerComparisonState cmp : register(s1);
SamplerState clampS : register(s2);
struct Output {
  float4 h : SV_Position;
  float2 uv : TEXCOORD0;
  nointerpolation float2 mode : TEXCOORD1;
  float3 world : TEXCOORD2;
  float3 side : TEXCOORD3;       // 歪みの向き。帯の幅方向、粒は中心から外へ
  float2 along : TEXCOORD4;      // VX19 帯の尾から先への割合、粒の削れ
  nointerpolation float4 plot[4] : TEXCOORD5;   // VX35 地面へ貼る升。角の世界の点（内側の両端、外側の両端）と、両端の割合・幅の範囲
  nointerpolation float onLand : TEXCOORD9;
};
// VX35 地面へ貼る升を覆う、画面の四角。深度は読むだけなので、近い側の面で隠れない
void covering(inout Output o,Span s,bool end,bool high) {
  uint k=(uint)round(-s.c.w)-4, n=max(k>>4,1u);
  float3 q[4]={s.a.xyz,s.b.xyz,s.c.xyz,s.d.xyz};
  float2 lo=1e9, hi=-1e9; float thick=-colors[0].w*placement.w; bool behind=false;
  [unroll] for(int i=0;i<4;i++) {
    q[i]=placement.xyz+placement.w*q[i];
    [unroll] for(int j=-1;j<=1;j+=2) {
      float4 h=mul(VP,float4(q[i]+float3(0,0,j*thick),1));
      if(h.w<.02) behind=true;
      float2 a=h.xy/max(h.w,.02); lo=min(lo,a); hi=max(hi,a);
    }
  }
  if(behind) { lo=-1; hi=1; }
  lo=clamp(lo,-1,1); hi=clamp(hi,-1,1);
  o.h=float4(end?hi.x:lo.x,high?hi.y:lo.y,.5,1);
  o.plot[0]=float4(q[0],s.a.w); o.plot[1]=float4(q[1],s.b.w);
  o.plot[2]=float4(q[2],lerp(-1,1,(k&15)/(float)n)); o.plot[3]=float4(q[3],lerp(-1,1,((k&15)+1)/(float)n));
  o.mode=float2(-1,s.d.w); o.onLand=1;
}

Output VfxVS(uint id:SV_VertexID, uint inst:SV_InstanceID) {
  Output o=(Output)0;
  if(style.w>0) {
    o.uv=float2((id<<1)&2,id&2);
    o.h=float4(o.uv*float2(2,-2)+float2(-1,1),0,1);
    return o;
  }
  Span s=parts[inst];
  bool end=(id==1 || id==4 || id==5), high=(id==2 || id==3 || id==5);
  o.uv=float2(end?1:-1,high?1:-1);
  o.mode=float2(s.c.w,s.d.w);
  float3 p;
  if(s.c.w<-3.5) { covering(o,s,end,high); return o; }
  if(s.c.w<0) {
    // 弧の内外両縁には別々の深度がある
    p=end?(high?s.d.xyz:s.b.xyz):(high?s.c.xyz:s.a.xyz);
    o.side=end?s.d.xyz-s.b.xyz:s.c.xyz-s.a.xyz;
    o.along.x=end?s.b.w:s.a.w;
    uint cut=s.c.w>-1.5?(uint)round((-1-s.c.w)*4096):0;   // VX28 前後の並べ替えで幅も分けた弧。番号＋16×本数
    if(cut>0) o.uv.y=lerp(-1,1,((cut&15)+(high?1:0))/(float)(cut>>4));
    if(s.c.w < -1.5) {
      float3 normal=cross(s.d.xyz-s.a.xyz,s.c.xyz-s.b.xyz);
      normal*=rsqrt(max(1e-24,dot(normal,normal)));
      float3 mid=(s.a.xyz+s.b.xyz+s.c.xyz+s.d.xyz)*.25;
      float3 eye=extra.x>0?cross(VP[0].xyz,VP[1].xyz):cam.xyz-(placement.xyz+placement.w*mid);
      eye*=rsqrt(max(1e-16,dot(eye,eye)));
      float f=1-saturate(abs(dot(normal,eye)));
      o.mode.y=lerp(1,f*f*f,s.a.w);
    }
  } else {
    float3 right=normalize(VP[0].xyz), up=normalize(VP[1].xyz);
    if(s.c.w>2.5) {
      o.along.x=end?s.c.y:s.c.x;                // VX20 線の道のり
      float3 tangent=s.b.xyz-s.a.xyz;
      float4 pos=end?s.b:s.a;
      float3 eyeAt=s.a.xyz;
      if(s.c.w>3.2) {                             // VX23 節の向き。隣の区間と同じ辺を使い、曲がり目を割らない
        float2 e=end?s.d.yz:float2(s.c.z,s.d.x);
        tangent=float3(e,1-abs(e.x)-abs(e.y));
        if(tangent.z<0) tangent.xy=(1-abs(tangent.yx))*(tangent.xy>=0?1:-1);
        eyeAt=pos.xyz;
      }
      float3 view=extra.x>0?cross(right,up):cam.xyz-(placement.xyz+placement.w*eyeAt);
      float3 side=cross(view,tangent);
      if(s.c.w>3.2) pos.w*=smoothstep(.03,.34,sqrt(dot(side,side)/max(1e-16,dot(view,view)*dot(tangent,tangent))));   // 視線に沿う所は細く絞る
      side*=rsqrt(max(1e-16,dot(side,side)));
      p=pos.xyz+side*o.uv.y*pos.w;
      o.side=side;
    } else {
      float2 r=s.c.w<1.5?float2(4,8):float2(1,1);
      if(s.c.w<1.5) {
        float2 axis=float2(dot(right,s.b.xyz),dot(up,s.b.xyz));
        if(dot(axis,axis)>1e-14) {
          axis=normalize(axis);
          float3 along=axis.x*right+axis.y*up;
          right=axis.y*right-axis.x*up;
          up=along;
        }
        if(s.b.w>0) r.y=4*s.b.w;
      }
      if(s.d.y>0) {                                // VX19 絵を貼る粒。d は 角度・縦横比・削れ
        float2 axis=float2(sin(s.d.x),cos(s.d.x));
        float2 way=float2(dot(right,s.b.xyz),dot(up,s.b.xyz));
        if(dot(way,way)>1e-14) axis=normalize(way);
        float3 along=axis.x*right+axis.y*up;
        right=axis.y*right-axis.x*up;
        up=along;
        r=float2(1-s.c.x,s.d.y);
        if(s.b.w>0) r.y*=max(.12,length(way));     // VX20 奥へ倒れた分だけ短い
        o.along=float2(s.c.y,s.d.z);               // VX33 連番の粒は、一生の割合（負なら左右を裏返す）
      }
      p=s.a.xyz+s.a.w*(o.uv.x*r.x*right+o.uv.y*r.y*up);
      o.side=o.uv.x*right+o.uv.y*up;
    }
  }
  o.world=placement.xyz+p*placement.w;
  o.h=mul(VP,float4(o.world,1));
  return o;
}

float4 paint(float k,float alpha) {
  float t=saturate(k)*(style.x-1);
  uint i=min(10u,(uint)t);
  float3 rgb=lerp(colors[i].rgb,colors[i+1].rgb,t-i);
  // 外縁の彩度を保ち、発光は芯に寄せる。にじみは場面のHDR処理が加える。
  rgb*=1+style.z*(.04+.67*k*k*k);
  if(look.x==2) rgb=.32+.58*k;
  return float4(rgb,saturate(alpha*style.y));
}

float4 VfxPS(Output o):SV_Target {
  float mode=o.mode.x, gain=o.mode.y;
  float2 d=abs(o.uv);
  if(mode < -1.5) return paint(gain,saturate(3.4*gain));
  if(mode<0) {
    float k=o.uv.y>.80?.59:o.uv.y>.30?1:o.uv.y>-.24?.62:.29;
    return paint(k,gain);
  }
  if(mode<1.5) {
    float x=d.x*4,y=d.y*8;
    float r=max(.08*x+y,.16*y+x);
    float edge=min(y+.19*x,x+.1*y);
    float a=1-smoothstep(.68,1,edge+max(0,r-1)*.03);
    return paint(saturate(1.4-edge),a*gain);
  }
  float radius=mode>2.5?d.y:length(d);
  float alpha=1-smoothstep(.75,1,radius);
  return paint(1-.68*smoothstep(.1,1,radius),alpha*gain);
}

float3 unproject(float2 uv,float z) {
  float4 p=mul(IVP,float4(uv*float2(2,-2)+float2(-1,1),z,1));
  return p.xyz/max(1e-9,p.w);
}

// VX35 画素の下の地面を探し、升の中の割合へ直す。戻り値は覆う割合
float side(float2 a,float2 b,float2 p) { return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x); }
static float aloft=0, wall=1;                            // 地面から浮いた面（草の葉、段の側面）ほど1
float landed(inout Output o) {
  int2 pixel=int2(o.h.xy), last=int2(size.xy*size.w)-1;
  float2 uv=o.h.xy/(size.xy*size.w);
  float z=depthTex.Load(pixel,0);
  float3 eye=unproject(uv,0), p=unproject(uv,min(z,.999999));
  float2 a=o.plot[0].xy, b=o.plot[1].xy, c=o.plot[2].xy, d=o.plot[3].xy, m=(a+b+c+d)*.25;
  // 隣の升と同じ式・同じ点の順で調べるので、境目が二重にも隙間にもならない
  float e0=side(a,c,p.xy)*(side(a,c,m)>=0?1:-1), e1=side(b,d,p.xy)*(side(b,d,m)>=0?1:-1);
  float e2=side(a,b,p.xy)*(side(a,b,m)>=0?1:-1), e3=side(c,d,p.xy)*(side(c,d,m)>=0?1:-1);
  if(z>=1 || !(e0>=0 && e1>0 && e2>=0 && e3>0)) discard;
  float lc=max(length(c-a),1e-5), ld=max(length(d-b),1e-5), lab=length(b-a), lcd=max(length(d-c),1e-5);
  float u=e0/lc/max(e0/lc+e1/ld,1e-6), inner=lab>1e-4?e2/lab:length(p.xy-a), v=inner/max(inner+e3/lcd,1e-6);
  float ground=lerp(lerp(o.plot[0].z,o.plot[1].z,u),lerp(o.plot[2].z,o.plot[3].z,u),v);
  float thick=-colors[0].w*placement.w, cover=1-smoothstep(.45,1,abs(p.z-ground)/thick);
  float3 dir=normalize(p-eye); float far=dot(p-eye,dir), body=1, same=0;
  [unroll] for(int i=0;i<5;i++) {
    int2 q=clamp(pixel+(i==0?int2(0,0):i==1?int2(1,0):i==2?int2(-1,0):i==3?int2(0,1):int2(0,-1)),0,last);
    body=min(body,actorMap.Load(int3(q,0)));
  }
  if(cover<=0 || body<1 && abs(dot(unproject(uv,body)-eye,dir)-far)<.05) discard;      // 人物には乗せない
  [unroll] for(int j=0;j<4;j++) { float w=depthTex.Load(pixel,j); same+=w<1 && abs(dot(unproject(uv,w)-eye,dir)-far)<.05+.05*far; }
  aloft=smoothstep(.015,.07,p.z-ground);
  // 平らな面が続くなら段や壁の側面、前後がばらつくなら草の葉
  // 調べる幅は世界の 8 cm。葉1枚の中だけを見て、壁と取り違えないため
  int reach=clamp((int)(.08/max(1e-6,length(unproject(uv+float2(1/(size.x*size.w),0),z)-p))),3,60);
  float2 bent=0; const int2 way[4]={int2(reach,0),int2(-reach,0),int2(0,reach),int2(0,-reach)}; float4 near4;
  [unroll] for(int m4=0;m4<4;m4++) near4[m4]=dot(unproject(uv+way[m4]/(size.xy*size.w),depthTex.Load(clamp(pixel+way[m4],0,last),0))-eye,dir);
  bent=abs(float2(near4.x+near4.y,near4.z+near4.w)-2*far)/far;
  wall=1-smoothstep(.0015,.008,max(bent.x,bent.y));
  o.world=p; o.along.x=lerp(o.plot[0].w,o.plot[1].w,u); o.uv=float2(0,lerp(o.plot[2].w,o.plot[3].w,v));
  return cover*same*.25;
}

float4 VfxGas(Output o):SV_Target {
  // 光線と気体の箱の共通区間を、不透明面までに制限する
  float3 start=unproject(o.uv,0);
  float3 dir=normalize(unproject(o.uv,.5)-start);
  float3 safeDir=sign(dir)*max(abs(dir),1e-8)+(dir==0)*1e-8;
  float span=boxCenter.w*placement.w;
  float3 lo=placement.xyz+boxCenter.xyz*placement.w-.5*span;
  float3 a=(lo-start)/safeDir, b=(lo+span-start)/safeDir;
  float3 nearT=min(a,b), farT=max(a,b);
  float first=max(0,max(nearT.x,max(nearT.y,nearT.z)));
  float last=min(farT.x,min(farT.y,farT.z));
  if(last<=first) discard;
  int2 pixel=int2(o.h.xy);
  float z=min(min(depthTex.Load(pixel,0),depthTex.Load(pixel,1)),
              min(depthTex.Load(pixel,2),depthTex.Load(pixel,3)));
  if(z<1) last=min(last,dot(unproject(o.uv,z)-start,dir));
  if(last<=first) discard;
  int steps=clamp((int)ceil((last-first)*field.z/span),1,112);
  float dt=(last-first)/steps;
  float3 uvw=(start-lo+(first+dt*.5)*dir)/span;
  float total=0;
  [loop] for(int j=0;j<steps;j++) {
    total+=smoke.SampleLevel(clampS,uvw.zyx,0);
    uvw+=dir*(dt/span);
  }
  float k=saturate(1-exp(-field.x*total*dt/placement.w));
  if(field.y>0) k=floor(k*field.y+.32)/field.y;
  return paint(k,saturate(k*3.4));
}


// ---- VX19 材質。模様を流し、削りながら消し、光を足し算で重ねる。式は halo/vfx/material.py と同じ
cbuffer Skin : register(b10) { float4 skin[8]; }
Texture2DArray<float2> maps : register(t32);
SamplerState wrapS : register(s0);
float3 ramp(float k) {
  float t=saturate(k)*(style.x-1);
  uint i=min(10u,(uint)t);
  return lerp(colors[i].rgb,colors[i+1].rgb,t-i);
}

// ---- VX33 流体から焼いた連番の粒。煙は太陽と空と自分の火に照らされ、火は自分で光る。式は halo/vfx/material.py の sheet と同じ
float2 flowAt(float page,float2 uv,float2 du,float2 dv) { return maps.SampleGrad(clampS,float3(uv,page),du,dv).rg; }
float4 flowing(Output o) {
  float age=abs(o.along.x)-1;
  bool mirror=o.along.x<0;
  float2 uv=o.uv*float2(.5,-.5)+.5, du=ddx(uv), dv=ddy(uv);
  // 粒の右と上を、画面の中の変わり方から求める
  float3 sx=ddx(o.side), sy=ddy(o.side);
  float2 ux=ddx(o.uv), uy=ddy(o.uv);
  float det=ux.x*uy.y-uy.x*ux.y;
  float3 right=normalize((sx*uy.y-sy*ux.y)/det), up=normalize((sy*ux.x-sx*uy.x)/det);
  float b=maps.SampleGrad(wrapS,float3(uv*skin[2].xy+skin[2].zw,skin[0].y),du*skin[2].xy,dv*skin[2].xy).r;
  float2 at=saturate(uv+skin[0].w*(b-.5));
  if(mirror) { at.x=1-at.x; du.x=-du.x; dv.x=-dv.x; right=-right; }
  // 写実の連番は 2×2 コマが12枚、ほかは 3×3 コマが4枚
  bool real=skin[0].x>0; int across=real?2:3, pages=real?12:4;
  float cell=real?.5:170./512.;
  at=clamp(at,.012,.988)*cell; du*=cell; dv*=cell;
  float f=saturate(lerp(skin[1].x,skin[1].y,saturate(age)))*(real?46.999:34.999), k=frac(f), first=skin[7].w-1;
  float4 a=0; float2 c=0; float wide=0;
  [unroll] for(int i=0;i<2;i++) {
    int n=(int)f+i, page=n/(across*across), j=n%(across*across);
    float2 p=at+float2(j%across,j/across)*cell;
    float w=i?k:1-k;
    float2 s0=flowAt(first+page,p,du,dv);
    wide+=w*maps.SampleLevel(clampS,float3(p,first+page),4).r;
    a.xy+=w*s0; a.zw+=w*s0.x*flowAt(first+pages+page,p,du,dv); c+=w*s0.x*flowAt(first+2*pages+page,p,du,dv);
  }
  float alpha=a.x, heat=a.y;
  a.zw/=max(alpha,1e-3); c/=max(alpha,1e-3);
  float cut=skin[3].x+o.along.y;
  float hole=smoothstep(cut,cut+skin[3].y,alpha*lerp(1,.35+1.3*b,skin[0].z)+(cut<=0?1:0));
  if(skin[4].y>0) alpha*=lerp(1,smoothstep(.22,.85,wide),skin[4].y);      // 縁のぼかし。まわりまで詰まった所だけを濃く残す
  alpha*=hole; heat*=hole*lerp(1,.55+.9*b,skin[0].z);
  float3 eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-o.world);
  float3 l=float3(dot(sun.xyz,right),dot(sun.xyz,up),dot(sun.xyz,eye));
  float mean=(a.z+a.w+c.x+c.y)*.25;
  float lit=l.x*l.x*(l.x>0?a.z:a.w)+l.y*l.y*(l.y>0?c.x:c.y)+l.z*l.z*(l.z>0?lerp(.55,1,mean):.30*(1-alpha)+.10);
  float pw=min(1.2,sun.w/3.2);
  float3 sky3=top.rgb*(.30+.55*c.x)+horizon.rgb*(.25+.45*c.y);
  float3 smoke=skin[6].rgb*(sunCol.rgb*pw*(1.5*lit)+max(sky3*.8,(real?.3:1+skin[0].x)*(.05+.17*(.4+.6*c.x))));
  float3 hot=colors[(uint)style.x-1].rgb;
  float glowing=saturate(1-1.35*lerp(skin[1].x,skin[1].y,saturate(age)));
  smoke+=skin[6].rgb*hot*(skin[3].w*glowing*glowing*(.35*c.y+.65*mean));      // 自分の火の照り返し
  float power=heat*skin[5].y;
  float3 fire=ramp(saturate(heat*1.15))*power*(.35+1.9*heat*heat);
  float fade=saturate(style.y*o.mode.y);
  if(real) {                                             // 温度の色。明るい所はなだらかに丸め、橙・黄を白く飛ばさない。薄れるときは、冷めて暗い赤から消える
    heat*=fade;
    float3 x=.8*ramp(saturate(heat))*(5.2*pow(max(heat,1e-4),1.65)*skin[5].y);
    fire=.96*x*(2.51*x+.03)/(x*(2.43*x+.59)+.14);
  }
  // 写実の煙と水は、低い太陽の色に染まりきらない
  float3 moon=saturate(horizon.rgb/max(1e-3,max(horizon.r,max(horizon.g,horizon.b)))), day=lerp(dot(sunCol.rgb,.3333),sunCol.rgb,.3);
  day=lerp(dot(sunCol.rgb,.3333)*1.35*lerp(moon,1,.74),day,smoothstep(.25,.75,pw))*pw;
  if(skin[0].x>2.5) smoke=skin[6].rgb*(day*1.75*pow(max(lit,0),1.2)+sky3*(.22+.55*c.x));
  else if(skin[0].x<0) smoke=skin[6].rgb*(day*1.5*lit+max(sky3*.8,(1+skin[0].x)*(.05+.17*(.4+.6*c.x))));
  else if(skin[0].x>1.5) {                               // 水。細かく砕けた所は白く、まとまった所は透けた水の色。縁に鋭いつや
    float foam=saturate(heat);
    float3 clear=skin[6].rgb*(sky3*(.55+.35*c.x)+day*.45*lit), white=.93*(day*1.25*lit+sky3*(.42+.45*c.x));
    float gleam=pow(saturate((lit-.58)/.34),2)*skin[5].y;
    float3 water=look.x==2?.30+.45*lit:lerp(clear,white,.25+.75*foam)+day*gleam*.9;
    return float4(water,saturate(alpha*skin[4].x*(.34+.66*foam)+.35*alpha*gleam)*fade);
  }
  if(look.x==2) { smoke=.30+.45*lit; fire=.4*heat; }
  float cover=max(saturate(alpha*skin[4].x),max(.04*saturate(heat*20),.72*smoothstep(.12,.75,heat)));   // 火も後ろを隠す。昼の明るい背景で白く飛ばない
  if(real) {                                             // 手前の炎が奥の炎を隠す。足し算で桃色に濁らせない
    cover=max(max(saturate(alpha*skin[4].x)*fade,.95*smoothstep(.03,.30,heat)),.05*saturate(heat*25));
    float shown=saturate(alpha*skin[4].x)*fade;
    return float4(smoke*saturate(shown/max(cover,1e-4))+fire/max(cover,.05),cover);
  }
  return float4(smoke*saturate(alpha*skin[4].x/max(cover,1e-4))+fire/max(cover,.04),cover*fade);
}
float4 material(Output o) {
  if(skin[7].w>0) return flowing(o);
  float mode=o.mode.x, u=o.along.x, v=o.uv.y;
  bool band=mode<0, thread=mode>2.5, woven=thread&&skin[7].x>0, flow=band||woven;
  float body, core;
  float2 uv=float2(u,v*.5+.5);
  if(band) {
    body=pow(smoothstep(-1,skin[4].y,v),skin[4].x)*(1-smoothstep(skin[4].y,min(1,skin[4].y+.42),v));
    core=skin[7].z>0?0:exp(-pow(abs(v-skin[4].y)/skin[4].z,2));
  } else if(thread) {
    body=pow(saturate(1-v*v),woven?skin[4].x:2); core=exp(-pow(abs(v)/(woven?skin[4].z:.35),2));
  } else {
    body=1; core=0; uv=o.uv*float2(.5,-.5)+.5;
  }
  // 繰り返しの継ぎ目で縮小版の選び方が跳ばないよう、勾配は折り返す前の値から取る
  float2 du=ddx(uv), dv=ddy(uv);
  float b=maps.SampleGrad(wrapS,float3(uv*skin[2].xy+skin[2].zw,skin[0].y),du*skin[2].xy,dv*skin[2].xy).r;
  float n=1, lit=1;
  if(flow) {
    float a=maps.SampleGrad(wrapS,float3(uv*skin[1].xy+skin[1].zw+float2(0,skin[0].w*(b-.5)),skin[0].x),
                            du*skin[1].xy,dv*skin[1].xy).r;
    n=lerp(a,b,skin[0].z);
  } else if(!thread) {
    float2 m=maps.SampleGrad(clampS,float3(clamp(uv+skin[0].w*(b-.5),.002,.998),skin[0].x),du,dv).rg;
    n=m.r*lerp(1,b,skin[0].z); lit=m.g;
  }
  float trail=band&&skin[7].y==0?sqrt(saturate(u)):1;   // 閉じた輪は一周同じ明るさ
  float cut=skin[3].x+(flow?skin[5].x*(1-u)*(1-u)-.22*core:o.along.y);
  float f=smoothstep(cut,cut+skin[3].y,n), mid=cut+.5*skin[3].y;
  float rim=f*(1-smoothstep(mid,mid+skin[3].z,n))*saturate(8*cut);
  float3 edge=skin[6].rgb*(rim*body*skin[3].w);
  if(skin[5].z>0) {
    float power=band||thread?saturate(body*(.30+.95*n)):n;
    float hot=core*trail*(flow?skin[4].w:1);
    float3 rgb=ramp(flow?power*.72+.55*core*trail:power)*((power+hot)*f)+edge;
    if(look.x==2) rgb=.55*saturate((power+hot)*f);
    return float4(rgb*skin[5].y,saturate(style.y*o.mode.y));
  }
  float3 rgb=ramp(band||thread?n:lit)+edge;
  if(look.x==2) rgb=.32+.58*(band||thread?n:lit);
  return float4(rgb,saturate(body*f*saturate(1.6*n)*skin[5].y)*style.y*o.mode.y);
}
float onSide(float3 p) {                         // 立った面には薄く。模様が縦に伸びて見えない
  float3 n=cross(ddx(p),ddy(p));
  return lerp(1,.25+.75*smoothstep(.1,.6,abs(n.z)*rsqrt(max(1e-20,dot(n,n)))),aloft);
}
float sunReach(float3 p,float3 n);
float meltHash(int3 p);
// VX35 広がる縁。中心から外へ、むらのある縁で広がる。x は覆う割合、y は縁の近さ
float2 spreading(Output o,float rough) {
  if(skin[6].w<=0) return float2(1,0);
  float2 w=(o.world.xy-placement.xy)/placement.w;
  float b=maps.Sample(wrapS,float3(w*.31,1)).r+.45*(maps.Sample(wrapS,float3(w*1.3+.3,1)).r-.5);
  float k=(skin[6].w-1)*1.04-(o.uv.y*.5+.5)-.62*rough*b, wide=.05+.5*fwidth(k);
  float m=smoothstep(0,wide,k);
  return float2(m,m*(1-smoothstep(.03,.17,k)));
}
float3 shards(float2 p) {                        // 不ぞろいの多角形。x 境目までの距離、y 番号、z 傾き
  int2 c=int2(floor(p)); float2 f=p-c; float d1=9,d2=9,id=0,lean=0; float2 at=0;
  [unroll] for(int i=-1;i<=1;i++) [unroll] for(int j=-1;j<=1;j++) {
    int2 g=c+int2(i,j); float a=meltHash(int3(g,3)), b=meltHash(int3(g,11));
    float2 r=int2(i,j)+.12+.76*float2(a,b)-f; float d=dot(r,r);
    if(d<d1) { d2=d1; d1=d; id=a; lean=b; } else d2=min(d2,d);
  }
  return float3(sqrt(d2)-sqrt(d1),id,lean);
}
// VX35 地面そのものを変える。1 氷、2 濡れ、3 焦げ。形は世界の座標で決めるので、坂でも伸びない
float4 surfaced(Output o,float3 n) {
  float kind=floor(skin[5].w), rough=frac(skin[5].w)/.99;
  float2 grown=spreading(o,rough);
  if(skin[6].w<=0) grown.x=1-smoothstep(.55,1,(o.uv.y*.5+.5)+rough*(maps.Sample(wrapS,float3((o.world.xy-placement.xy)/placement.w*.4,1)).r-.5));
  float2 w=(o.world.xy-placement.xy)/placement.w;
  float b=maps.Sample(wrapS,float3(w*.27+.2,1)).r, f=maps.Sample(wrapS,float3(w*.9,1)).r;
  float3 eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-o.world);
  if(dot(n,eye)<0) n=-n;
  n=normalize(lerp(float3(0,0,1),n,.75*(1-.85*aloft*(1-wall))));
  float pw=min(1,sun.w/3.2), lit=saturate(dot(n,sun.xyz)*3)*sunReach(o.world,n), heat=skin[5].y;
  if(look.x==0) lit=smoothstep(.35,.65,lit);
  float3 night=saturate(horizon.rgb/max(1e-3,max(horizon.r,max(horizon.g,horizon.b))));
  float3 light=lerp((.42+.18*look.x)*(.35+.65*pw)*lerp(night,1,.35),lerp(1,sunCol.rgb,.5)*min(1.05,.5+.55*pw),lit);
  float3 deep=colors[0].rgb, pale=colors[(uint)style.x-1].rgb, mid=ramp(.5);
  float nv=saturate(dot(n,eye)), fres=pow(1-nv,3);
  float3 c; float a;
  if(kind<1.5) {
    float3 s=shards(w*1.5+.35*(f-.5)), t=shards(w*4.1+7.7);
    float px=max(fwidth(w.x),fwidth(w.y)), still=1-.85*aloft, crack=(1-smoothstep(.012,.035+px*1.5,s.x))*still, fine=(1-smoothstep(.02,.05+px*4,t.x))*.3*still;
    float2 tilt=(float2(s.y,s.z)-.5)*.34; float3 g=normalize(n+float3(tilt,0));
    float3 r=reflect(-eye,g);
    float band=saturate(.30+.55*r.z*b+.5*fres+.35*(s.y-.5)); if(look.x==0) band=floor(band*4+.5)/4;
    c=lerp(lerp(deep,mid,saturate(band*2)),pale,saturate(band*2-1))*light;
    float frost=smoothstep(.45,.8,f*.6+b*.5); c=lerp(c,pale*light,.55*frost);
    c=lerp(c,(pale*.5+.55)*light,saturate(crack*.8+fine));
    float spec=pow(saturate(dot(g,normalize(eye+sun.xyz))),70); c+=sunCol.rgb*(look.x==0?smoothstep(.35,.5,spec):spec*1.6)*lit*pw*.9;
    float star=step(.985,meltHash(int3(floor(o.world*26))))*pow(saturate(sin(sky.w*2.6+40*meltHash(int3(floor(o.world*26))+5))),6); c+=star*.9*(.4+.6*pw);
    c+=skin[6].rgb*(grown.y*heat+crack*.35*heat);
    a=lerp(.80,.96,saturate(fres+frost*.5));
  } else if(kind<2.5) {
    float ring1=sin(length(w)*19-sky.w*3)*.5; float2 q=float2(ddx(f),ddy(f));
    float3 g=normalize(n+float3((maps.Sample(wrapS,float3(w*.9+float2(.012,0),1)).r-f),(maps.Sample(wrapS,float3(w*.9+float2(0,.012),1)).r-f),0)*.9);
    float3 r=reflect(-eye,g);
    float3 air=lerp(horizon.rgb,top.rgb,smoothstep(.05,.9,r.z));
    float k=saturate(.10+1.1*fres), spec=pow(saturate(dot(g,normalize(eye+sun.xyz))),110);
    if(look.x==0) k=.10+.62*smoothstep(.10,.16,fres*lerp(.3,1,saturate(n.z*2-1))+.20*(b-.55))+.2*smoothstep(.22,.3,fres);
    k*=(1-.8*aloft)*smoothstep(.2,.6,n.z);
    a=lerp(.48,.88,k); c=lerp(deep*light,air*lerp(1,pale,.35),k)+sunCol.rgb*(look.x==0?smoothstep(.3,.45,spec):spec*2)*lit*pw;
    c+=skin[6].rgb*grown.y*heat; a=max(a,.6*grown.y*saturate(heat));
  } else {
    float3 s=shards(w*3.3+.6*(f-.5));
    float hot=saturate(heat*(.15+1.25*b)-.2*(o.uv.y*.5+.5)), vein=(1-smoothstep(.01,.03+.13*hot,s.x))*(1-.7*aloft)*smoothstep(.02,.25,hot);
    c=lerp(deep,mid*.55,saturate(.55*f+.35*s.y-.1))*light;
    c+=ramp(saturate(.42+.38*vein*hot))*vein*(.35+hot)*1.5+lerp(ramp(.35),skin[6].rgb,saturate(heat*1.3))*grown.y*saturate(heat*1.6-.45)*2.4*(.55+.9*f);
    a=.94*saturate(.62+1.*b+.4*(1-(o.uv.y*.5+.5)));
    a=max(a,saturate(vein*hot+grown.y*saturate(heat*1.6-.45)));
  }
  if(look.x==2) c=.32+.4*lit+.2*(kind<1.5);
  return float4(c,saturate(a*grown.x*style.y*o.mode.y));
}
float4 patterned(Output o,float3 n) {
  if(skin[5].w>0) return surfaced(o,n);
  float4 c=material(o);
  if(skin[6].w>0) { float2 g=spreading(o,.45); c.rgb+=skin[6].rgb*g.y*skin[5].y*.8; c.a*=g.x; }
  return c;
}
float4 VfxSkin(Output o):SV_Target { return patterned(o,float3(0,0,1)); }
float4 VfxSkinSoft(Output o):SV_Target {
  if(o.onLand>.5) {
    float cover=landed(o);
    float4 c=patterned(o,normalize(cross(ddx(o.world),ddy(o.world))+float3(0,0,1e-9)));
    c.a*=cover*(skin[5].w>0?1-(1-onSide(o.world))*lerp(.12,1.25,wall):onSide(o.world));
    return c;
  }
  float4 c=material(o);
  int2 pixel=int2(o.h.xy);
  float2 uv=o.h.xy/(size.xy*size.w);
  float3 here=unproject(uv,o.h.z), eye=unproject(uv,0);
  float3 dir=normalize(here-eye);
  float gain=0;
  [unroll] for(int i=0;i<4;i++) {
    float z=depthTex.Load(pixel,i);
    gain+=z>=1?1:saturate(dot(unproject(uv,z)-here,dir)/(colors[0].w*placement.w));
  }
  c.a*=gain*.25;
  return c;
}

// ---- VX23 粒の立体モデル。形は1つ、粒ごとに位置・向き・反りが違う。式は halo/vfx/model.py と同じ
struct Corner { float3 p,n; float4 uv; };        // uv: 横 -1〜1、縦 0〜1、縁への近さ、部位
StructuredBuffer<Corner> shape : register(t24);
struct Solid {
  float4 h : SV_Position;
  float4 uv : TEXCOORD0;
  float3 world : TEXCOORD1;
  float3 n : TEXCOORD2;
  nointerpolation float shift : TEXCOORD3;
  float4 body : TEXCOORD4;                       // VX34 自作モデルの中の位置、床からの高さ
  nointerpolation float4 info : TEXCOORD5;       // 溶けた量、光の姿の強さ、印、輪郭線か
};
float3 turned(float4 q,float3 a) { return a+2*cross(q.xyz,cross(q.xyz,a)+q.w*a); }
// VX34 自作モデル。uv は色3と「かけら×64＋印」。印：光る量 0〜3、金属 0〜3 ×4、16 輪郭線、32 割れた断面
Solid ownAt(uint id,uint inst) {
  Corner c=shape[id];
  uint mark=(uint)round(c.uv.w), pieces=(uint)skin[3].x, total=(uint)skin[3].z;
  Solid o=(Solid)0;
  uint k=inst*pieces+(mark>>6);
  bool ink=(mark&16)!=0;
  o.h=float4(0,0,2,1);                           // 描かない三角は、奥の外へ畳む
  if(k>=total) return o;
  Span s=parts[k];
  if(s.c.x>=1) return o;
  o.n=turned(s.b,c.n);
  float3 local=s.a.xyz+turned(s.b,c.p)*s.a.w;
  o.world=placement.xyz+local*placement.w;
  o.h=mul(VP,float4(o.world,1));
  o.uv=float4(c.uv.xyz,saturate((length(c.n)-.25)/.75)); o.shift=s.d.x;      // w: この部品の透けやすさ
  o.body=float4(c.p,local.z-s.d.y);
  o.info=float4(s.c.x,s.c.y,(mark&63)+.99*saturate(s.d.z),ink?1:0);
  if(ink) {
    float2 way=mul((float3x3)VP,o.n).xy*size.xy;
    float wide=min(skin[2].w*size.w,.05*s.a.w*placement.w*length(VP[1].xyz)*size.y*size.w*.5/max(1e-4,abs(o.h.w)));
    float3 eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-o.world);
    float4 back=mul(VP,float4(o.world-eye*.03*s.a.w*placement.w,1));
    o.h.xy+=normalize(way+1e-6)*wide*2/(size.xy*size.w)*o.h.w;
    o.h.z=back.z/max(1e-6,back.w)*o.h.w;
  }
  return o;
}
Solid modelAt(uint id,uint inst) {
  Span s=parts[inst];
  Corner c=shape[id];
  float3 p=c.p, n=c.n;
  float bend=abs(s.c.x)<1e-3?1e-3:s.c.x, r=p.y;
  float2 d=float2(0,1);
  if(skin[0].y>0) { r=length(p.xy); d=p.xy/max(r,1e-6); }
  else {
    float k=cos(s.c.y*p.y), j=sin(s.c.y*p.y);
    p.xz=float2(p.x*k+p.z*j,p.z*k-p.x*j);
    n.xz=float2(n.x*k+n.z*j,n.z*k-n.x*j);
  }
  float k=cos(bend*r), j=sin(bend*r), z=p.z, along=dot(n.xy,d);
  p.xy+=d*(j/bend-z*j-r);
  p.z=(1-k)/bend+z*k;
  n.xy+=d*(along*k-n.z*j-along);
  n.z=along*j+n.z*k;
  Solid o;
  o.n=turned(s.b,n);
  o.world=placement.xyz+(s.a.xyz+turned(s.b,p)*s.a.w)*placement.w;
  o.h=mul(VP,float4(o.world,1));
  o.uv=c.uv;
  o.shift=s.d.x;
  return o;
}
Solid VfxModelVS(uint id:SV_VertexID, uint inst:SV_InstanceID) {
  if(skin[0].x>31.5) return ownAt(id,inst);
  return modelAt(id,inst);
}
float4 VfxCastVS(uint id:SV_VertexID, uint inst:SV_InstanceID) : SV_Position {
  if(skin[0].x>31.5) {
    Solid o=ownAt(id,inst);
    if(o.info.w>0 || o.info.x>.5 || o.h.z/o.h.w>1.5 || o.body.w<-1e-4) return float4(0,0,2,1);
    return mul(castVP,float4(o.world,1));
  }
  return mul(castVP,float4(modelAt(id,inst).world,1));
}
void VfxCastPS() {}
float ridge(float x,float wide) {                 // 幅の細い線。遠くでは画素より細くせず、薄くする
  float w=max(wide,fwidth(x)*.75);
  return (1-smoothstep(.35*w,w,abs(x)))*min(1,wide/w);
}
float meltHash(int3 p) {
  uint3 v=uint3(p)*uint3(1597334673u,3812015801u,2798796415u);
  uint n=(v.x^v.y^v.z)*1597334673u;
  n^=n>>15; n*=2246822519u; n^=n>>13;
  return (n&0xffffffu)/16777215.;
}
float meltNoise(float3 p) {
  int3 i=int3(floor(p)); float3 f=p-i; f=f*f*(3-2*f);
  float4 a=lerp(float4(meltHash(i),meltHash(i+int3(0,1,0)),meltHash(i+int3(0,0,1)),meltHash(i+int3(0,1,1))),
                float4(meltHash(i+int3(1,0,0)),meltHash(i+int3(1,1,0)),meltHash(i+int3(1,0,1)),meltHash(i+int3(1,1,1))),f.x);
  float2 b=lerp(a.xz,a.yw,f.y);
  return lerp(b.x,b.y,f.z);
}
// VX38 質感。skin[4] 透け・屈折・曇り・色の深さ、skin[5] なめらかさ+1（0は見た目の設定に従う）・虹・中の光・映り込み、skin[6].x 金属らしさ+1（0はモデルに従う）
float3 between(float3 a,float3 b,float t) { return t<=0?a:t>=1?b:lerp(a,b,t); }
float between(float a,float b,float t) { return t<=0?a:t>=1?b:lerp(a,b,t); }
float3 around(float3 r) {                          // 映り込む景色。空と地面、上と横からの柔らかい明かり
  float3 sky=lerp(horizon.rgb*.18,horizon.rgb*1.25,smoothstep(-.55,.85,r.z));
  float key=pow(saturate(dot(r,normalize(float3(.42,-.34,.84)))),46)*2.2+pow(saturate(dot(r,normalize(float3(-.78,.18,.34)))),20)*.7+smoothstep(.02,.10,r.z)*(1-smoothstep(.16,.30,r.z))*.22;
  return sky+key*lerp(1,colors[(uint)style.x-1].rgb,.45);
}
static float burning;                              // 溶ける縁と、割れたての断面の熱
float4 ownColor(Solid i) {
  burning=0;
  if(i.body.w<0) discard;
  uint mark=(uint)i.info.z;
  float hot=0, heat=frac(i.info.z)/.99;
  if(i.info.w>0) {                               // 輪郭線は、裏を向いた面だけ。手前の面へ黒くはみ出さない
    float3 f=cross(ddx(i.world),ddy(i.world)), e=extra.x>0?cross(VP[0].xyz,VP[1].xyz):cam.xyz-i.world;
    if(dot(f,i.n)*dot(f,e)>0) discard;
  }
  if(i.info.x>0) {
    float wide=skin[1].w, k=.62*meltNoise(i.body.xyz*3.3+7.1)+.38*meltNoise(i.body.xyz*8.7+2.3);
    k=saturate((k-.18)/.64)-(i.info.x*(1+wide)-wide);
    if(k<0) discard;
    hot=1-saturate(k/max(wide,1e-4));
  }
  if(look.x==2) return float4(i.info.w>0?.02.xxx:.18+.55*smoothstep(-.1,.4,dot(normalize(i.n),sun.xyz)).xxx,1);
  float pw=min(1,sun.w/3.2);
  float3 edge=colors[(uint)style.x-1].rgb, mid=colors[max((uint)style.x,2u)-2].rgb;
  if(i.info.w>0) return float4(lerp(skin[2].rgb*(.35+.65*pw),mid*.5,i.info.y),1);      // 輪郭線
  float3 b=i.uv.rgb*(1+.5*i.shift), n=normalize(i.n);
  float3 eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-i.world);
  if(dot(n,eye)<0) n=-n;
  float metal=skin[6].x>0?skin[6].x-1:((mark>>2)&3)/3., glow=(mark&3)*.75, d=dot(n,sun.xyz);
  float soft=skin[5].x>0?skin[5].x-1:look.x==1?1:0;          // 0 くっきり、1 なめらか
  float lit=between(smoothstep(-.04,.10,d),saturate(d)*.95+.05,soft);
  float3 night=saturate(horizon.rgb/max(1e-3,max(horizon.r,max(horizon.g,horizon.b))));
  float3 dark=b*lerp(skin[1].rgb,skin[1].rgb*.62,metal)*min(1,.45+.55*pw)*(.80+.20*night);
  float3 light=b*lerp(1,sunCol.rgb,.55)*min(1.08,.5+.5*pw);
  float3 c=lerp(dark,light,lit);
  // 金属は、上の空と下の地面を帯で映す。石や布は、日の当たる縁だけ少し明るい
  float3 r=reflect(-eye,n);
  float k=r.z+.45*r.x-.25*r.y;                   // 縦に立てた刃にも、映り込みの境が出る向き
  float band=between(smoothstep(-.02,.06,k)*(1-.55*smoothstep(.42,.48,k))+.8*smoothstep(.74,.78,k),smoothstep(-.4,.9,k),soft);
  c=lerp(c,c*.62+b*(.25+1.05*band)*lerp(night,1,.4)*(.35+.65*pw),metal);
  float shine=pow(saturate(dot(n,normalize(eye+sun.xyz))),lerp(24,60,metal));
  c+=lerp(sunCol.rgb,b+.3,metal)*between(smoothstep(.45,.6,shine),shine,soft)*skin[0].w*pw*.5;
  float f=pow(1-saturate(dot(n,eye)),3);
  c+=skin[0].y*f*(b*.6+.25)*between(smoothstep(-.2,.5,d),1,soft)*(.3+.7*pw);
  if(skin[5].w>0) c+=around(r)*lerp(.06+.94*pow(1-saturate(dot(n,eye)),4),b*1.3,metal)*skin[5].w*(1-.6*metal);
  c+=b*glow*1.6;
  if(mark&32) c+=lerp(mid,edge,heat)*skin[3].y*heat*(.35+.65*meltNoise(i.body.xyz*6));                       // 熱を持った断面
  float3 ghost=lerp(mid*.75,edge*1.5,saturate(f*1.2+.25*lit));                            // 光でできた姿
  c=lerp(c,ghost,i.info.y);
  c=lerp(c,edge*2.2,hot*hot);
  burning=max(hot*hot,(mark&32)?saturate(skin[3].y*heat)*.8:0);
  return float4(c,1);
}
// VX38 透ける立体。後ろの絵をずらして読み、色の付いた厚みで吸い、縁ほど景色を映す
float clearAt(Solid i) {
  uint mark=(uint)i.info.z;
  return saturate(skin[4].x*i.uv.w*(1-(skin[6].x>0?skin[6].x-1:((mark>>2)&3)/3.)));
}
float4 VfxGlassBack(Solid i):SV_Target {             // 裏側の面の光る縁。先に足しておくと、表の面を通して見える
  float clear=clearAt(i);
  if(i.info.w>0 || i.body.w<0 || clear<=0 || i.info.x>.02) discard;
  float3 n=normalize(i.n), eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-i.world);
  float d=-dot(n,eye);
  if(d<=0) discard;
  float3 edge=colors[(uint)style.x-1].rgb, b=i.uv.rgb;
  float f=pow(1-d,2.5), spark=pow(saturate(dot(reflect(eye,n),normalize(float3(.42,-.34,.84)))),24);
  float bright=dot(horizon.rgb,float3(.3,.6,.1));
  return float4((lerp(b,edge,.4)*f*.55+edge*spark*.8)*clear*(.3+.7*skin[5].w)/(1+2.2*bright),1);
}
float4 VfxGlassPS(Solid i):SV_Target {
  float4 c=ownColor(i);
  if(look.x==2) return c;
  float clear=clearAt(i)*(1-i.info.y)*(1-burning);
  float2 full=size.xy*size.w, uv=i.h.xy/full;
  if(i.info.w>0) return float4(lerp(c.rgb,behind.SampleLevel(clampS,uv,0).rgb,skin[4].x*.25),1);
  if(clear<=0) return c;
  float3 n=normalize(i.n), eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-i.world);
  if(dot(n,eye)<0) n=-n;
  float3 p=i.body.xyz, b=i.uv.rgb*(1+.5*i.shift), edge=colors[(uint)style.x-1].rgb;
  float v=saturate(dot(n,eye)), grainy=meltNoise(p*5.1+3.7), fine=meltNoise(p*13.+8.1);
  // 中の割れ目やうねりで、向きが少しずつ違う
  float3 m=normalize(n+(float3(grainy,fine,meltNoise(p*6.3+21.))-.5)*.5*saturate(.3+skin[5].z));
  float3 slide=(eye*dot(m,eye)-m)*skin[4].y;
  float2 way=mul((float3x3)VP,slide).xy*float2(.5,-.5)/max(1e-3,extra.x>0?1:dot(VP[3],float4(i.world,1)));      // SV_Position.w は、描画方式で逆数になる
  float3 back=0;
  if(skin[4].z>0) {                              // 曇り。まわりを広く読む
    float wide=skin[4].z*.035;
    [unroll] for(int k=0;k<14;k++) {
      float a=2.39996*k+6.283*meltHash(int3(i.h.xy,k)); float2 o=float2(cos(a),sin(a))*sqrt((k+.5)/14.)*wide*float2(size.y/size.x,1);
      back+=behind.SampleLevel(clampS,uv+way+o,0).rgb/14.;
    }
  } else {
    float s=.22*skin[5].y;                       // 色ごとに曲がり方が違う
    back=float3(behind.SampleLevel(clampS,uv+way*(1-s),0).r,behind.SampleLevel(clampS,uv+way,0).g,behind.SampleLevel(clampS,uv+way*(1+s),0).b);
  }
  float3 tint=saturate(b/max(1e-3,max(b.r,max(b.g,b.b))));
  float thick=(.35+.9*v)*(.8+.4*grainy);           // 正面ほど厚い
  float3 through=back*pow(max(tint,.02),skin[4].w*thick*1.8);
  through+=b*skin[4].w*thick*.10*(.4+.6*min(1,sun.w/3.2));   // 濁りの分だけ、自分の色が残る
  float quiet=1/(1+2.6*dot(back,float3(.3,.6,.1)));      // 後ろが明るい場所では、足す光を控えて白飛びさせない
  float f=.045+.955*pow(1-v,4);
  through*=1-f*min(1,skin[5].w)*.85;
  float3 r=reflect(-eye,n), shine=min(around(r),2.4)*f*skin[5].w*lerp(.7,1.6,quiet);
  float spot=pow(saturate(dot(n,normalize(eye+sun.xyz))),140)*2+pow(saturate(dot(m,normalize(eye+normalize(float3(-.3,-.5,.8))))),90)*1.1;
  shine+=lerp(1,edge,.3)*spot*skin[0].w*lerp(.5,1,quiet);
  // 面の裏で跳ね返った光。面ごとに明るさが変わり、カットが読める
  float3 deep=reflect(refract(-eye,m,.66),normalize(float3(-n.y+.3*n.z,n.x,.55*n.z+.25)));
  shine+=pow(max(min(around(deep),2.2)-1.05*dot(horizon.rgb,float3(.3,.6,.1)),0),1.4)*lerp(tint,1,.35)*skin[5].w*1.5*(1-f)*(1-.7*skin[4].z)*lerp(.45,1,quiet);
  float3 rainbow=.5+.5*cos(6.283*(float3(0,.33,.67)+v*1.7+grainy*.6));
  shine+=(rainbow-.35*(1-quiet))*skin[5].y*pow(1-v,2)*.35;
  float vein=pow(saturate(1-abs(fine-.5)*2.6),2);
  float3 inner=lerp(b,edge,.35+.4*vein)*skin[5].z*(.02+.75*pow(saturate(grainy*1.1),5)+.16*vein*grainy)*(.35+.65*v);
  float3 rim=lerp(b,edge,.6)*skin[0].y*pow(1-v,3.2)*1.2;
  float3 g=through+shine+(inner+rim+b*((((uint)i.info.z)&3)*.75)*.35)*quiet;
  return float4(lerp(c.rgb,g,clear),1);
}
float4 VfxModelPS(Solid i):SV_Target {
  if(skin[0].x>31.5) return ownColor(i);
  float u=i.uv.x, v=i.uv.y, rim=i.uv.z, rib=skin[2].w, k;
  bool flower=skin[0].x<1.5;
  if(flower) {
    k=.16+.74*smoothstep(0,.72,v)+.10*rim;
    k-=rib*.12*ridge(frac(u*3.5)-.5,.10)*(1-v);
  } else {
    float side=frac(v*(skin[0].x>3.5?5:7))-.5;
    k=.52+.20*rim+.10*v+rib*(.42*ridge(u,.06)+.22*ridge(side,.08)*(1-smoothstep(.80,1,abs(u))));
    k-=.20*smoothstep(.86,1,rim);
  }
  float3 b=ramp(saturate(k+.30*i.shift));
  if(i.uv.w>.5) b=i.uv.w>1.5?colors[0].rgb*.4+colors[(uint)style.x-1].rgb*.6:skin[2].rgb;
  float3 n=normalize(i.n), eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-i.world);
  if(dot(n,eye)<0) { n=-n; b+=(1-b)*.35*skin[1].w; }   // 裏は淡い
  float d=dot(n,sun.xyz), lit=smoothstep(-.06,.24,d);
  if(look.x==2) return float4((.30+.46*lit+.10*k).xxx,1);
  // 人物・背景のトゥーンと同じ明るさの決め方。夜は夜の色へ沈む
  float pw=sun.w/3.2;
  float3 dark=b*skin[1].rgb*min(1,.45+.55*pw)*(.80+.20*saturate(horizon.rgb/max(1e-3,max(horizon.r,max(horizon.g,horizon.b)))));
  float3 light=b*lerp(1,sunCol.rgb,.55)*min(1.08,.5+.5*pw);
  float3 c=lerp(dark,light,lit)+b*sunCol.rgb*(.45*saturate(-d)*min(1,pw));   // 裏から当たった光が透ける
  float shine=pow(saturate(dot(n,normalize(eye+sun.xyz))),36)*skin[0].w;
  c+=sunCol.rgb*shine*min(1,pw)*.5;
  c=lerp(c,b,skin[0].z);
  return float4(c,1);
}

// ---- VX18 境目をなじませる。床・壁・体までの奥行きが soft(m) より近い所を薄くする
float4 VfxSoft(Output o):SV_Target {
  if(o.onLand>.5) { float cover=landed(o); float4 c=VfxPS(o); c.a*=cover*onSide(o.world); return c; }
  float4 c=VfxPS(o);
  int2 pixel=int2(o.h.xy);
  float2 uv=o.h.xy/(size.xy*size.w);
  float3 here=unproject(uv,o.h.z), eye=unproject(uv,0);
  float3 dir=normalize(here-eye);
  float gain=0;
  [unroll] for(int i=0;i<4;i++) {
    float z=depthTex.Load(pixel,i);
    gain+=z>=1?1:saturate(dot(unproject(uv,z)-here,dir)/(colors[0].w*placement.w));
  }
  c.a*=gain*.25;
  return c;
}

// ---- VX18 後ろの絵を歪ませる。長さは m、強さは画面でなく世界で決める
float hash(int3 p) {
  uint3 v=uint3(p)*uint3(1597334673u,3812015801u,2798796415u);
  uint n=(v.x^v.y^v.z)*1597334673u;
  n^=n>>15; n*=2246822519u; n^=n>>13;
  return (n&0xffffffu)/8388607.5-1;
}
float smoothNoise(float3 p) {
  int3 i=int3(floor(p));
  float3 f=p-i;
  f=f*f*f*(f*(f*6-15)+10);
  float2 a=float2(lerp(hash(i),hash(i+int3(1,0,0)),f.x),lerp(hash(i+int3(0,1,0)),hash(i+int3(1,1,0)),f.x));
  float2 b=float2(lerp(hash(i+int3(0,0,1)),hash(i+int3(1,0,1)),f.x),lerp(hash(i+int3(0,1,1)),hash(i+int3(1,1,1)),f.x));
  float2 c=lerp(a,b,f.z);
  return lerp(c.x,c.y,f.y);
}
float2 ripple(float3 p) {
  p=p/(colors[3].w*placement.w)-float3(colors[4].w,colors[5].w,colors[6].w);
  return float2(smoothNoise(p)+.5*smoothNoise(p*2.1+7.3),smoothNoise(p+31.7)+.5*smoothNoise(p*2.1+53.1));
}
// VX28 手前の髪・薄布・硝子。深度を書かない面を、同じ形で別に描いておく。半分より薄い所は無い物とする
void VfxVeil(float4 h:SV_Position, float2 uv:TEXCOORD0) {
  float a=matP2.z;
  if(matP2.x>2.5) a*=matTex.Sample(wrapS,uv).a;
  clip(a-.5);
}
float nearest(int2 q) {
  return min(veil.Load(int3(q,0)),min(min(depthTex.Load(q,0),depthTex.Load(q,1)),min(depthTex.Load(q,2),depthTex.Load(q,3))));
}
bool inFront(float2 uv,float z) {               // 読む4画素のどれかに、効果より手前の物がある
  int2 n=int2(size.xy*size.w), p=int2(floor(uv*n-.5));
  [unroll] for(int k=0;k<4;k++) {
    int2 q=clamp(p+int2(k&1,k>>1),0,n-1);
    if(nearest(q)<z) return true;
  }
  return false;
}
float4 shifted(float2 uv,float3 at,float2 amount,float z) {
  // amount は画面の右・上へのずれ m
  float3 right=normalize(VP[0].xyz), up=normalize(VP[1].xyz);
  float4 h=mul(VP,float4(at+right*amount.x+up*amount.y,1)), g=mul(VP,float4(at,1));
  float2 d=(h.xy/max(h.w,1e-4)-g.xy/max(g.w,1e-4))*float2(.5,-.5);
  d*=min(1,.10/max(length(d*float2(size.x/size.y,1)),1e-6));
  // 画面の端へ近づくほどずれを0へ戻す。端の1列が引き伸びない
  float2 room=saturate(min(uv,1-uv)/(2.5*abs(d)+1e-6));
  room*=room*(3-2*room);
  d*=min(room.x,room.y);
  [unroll] for(int k=0;k<3;k++) {
    if(!inFront(uv+d,z)) return behind.SampleLevel(clampS,uv+d,0);
    d*=.45;
  }
  return behind.Load(int3(int2(uv*size.xy*size.w),0));
}
float4 VfxBend(Output o):SV_Target {
  float2 uv=o.h.xy/(size.xy*size.w);
  int2 pixel=int2(o.h.xy);
  if(nearest(pixel)<o.h.z) discard;                      // 手前の人物・物はそのまま
  float3 right=normalize(VP[0].xyz), up=normalize(VP[1].xyz), side=o.side;
  float lens, film, gain=colors[7].w;
  if(o.mode.x<-1.5) {
    float3 eye=extra.x>0?normalize(cross(VP[0].xyz,VP[1].xyz)):normalize(cam.xyz-o.world);
    side=normalize(o.world-placement.xyz-boxCenter.xyz*placement.w);
    float nv=dot(side,eye);
    if(nv<=0) discard;                          // 奥の面では歪ませない（二重になる）
    float f=1-nv*nv;                            // 画面での中心からの距離の2乗。縁で0へ戻る
    lens=6.75*f*f*(1-f);
    film=1-f*f;
  } else {
    float r=o.mode.x<0||o.mode.x>2.5?o.uv.y:length(o.uv);
    if(abs(r)>=1) discard;
    float a=1-r*r;
    lens=2.598*r*a;
    film=a*a;
    if(o.mode.x>=0&&o.mode.x<2.5) lens=2.598*a;  // side に半径が入っている
    gain*=o.mode.y;
  }
  float2 dir=float2(dot(side,right),dot(side,up));
  if(o.mode.x<0&&o.mode.x>-1.5||o.mode.x>2.5) dir/=max(length(side),1e-6);
  float2 amount=dir*lens*colors[1].w;
  if(colors[2].w>0) amount+=ripple(o.world)*film*colors[2].w;
  return shifted(uv,o.world,amount*gain*placement.w,o.h.z);
}
float4 VfxHaze(Output o):SV_Target {
  // 気体の濃さに応じて揺らす。区間は VfxGas と同じ箱と不透明面で切る
  float3 start=unproject(o.uv,0);
  float3 dir=normalize(unproject(o.uv,.5)-start);
  float3 safeDir=sign(dir)*max(abs(dir),1e-8)+(dir==0)*1e-8;
  float span=boxCenter.w*placement.w;
  float3 lo=placement.xyz+boxCenter.xyz*placement.w-.5*span;
  float3 a=(lo-start)/safeDir, b=(lo+span-start)/safeDir;
  float3 nearT=min(a,b), farT=max(a,b);
  float first=max(0,max(nearT.x,max(nearT.y,nearT.z)));
  float last=min(farT.x,min(farT.y,farT.z));
  int2 pixel=int2(o.h.xy);
  float z=nearest(pixel);
  if(z<1) last=min(last,dot(unproject(o.uv,z)-start,dir));
  if(last<=first) discard;
  const int steps=24;
  float dt=(last-first)/steps, total=0, moment=0;
  [loop] for(int j=0;j<steps;j++) {
    float t=first+(j+.5)*dt;
    float d=smoke.SampleLevel(clampS,((start+dir*t-lo)/span).zyx,0);
    total+=d; moment+=d*t;
  }
  if(total<=1e-4) discard;
  float k=saturate(1-exp(-field.x*total*dt/placement.w));
  float3 at=start+dir*(moment/total);           // 濃い所の奥行き
  float4 h=mul(VP,float4(at,1));
  float2 amount=ripple(at)*k*colors[2].w*colors[7].w*placement.w;
  return shifted(o.uv,at,amount,h.z/h.w);
}

// ---- VX28 立体の粒の影。描き終えた床・壁・人物の色へ、日なたと影の比を掛ける。粒自身には落とさない
static const float2 ring[16]={
  float2(.177,0),float2(-.226,.207),float2(.035,-.394),float2(.285,.371),float2(-.522,-.092),float2(.494,-.315),
  float2(-.166,.615),float2(-.316,-.607),float2(.684,.250),float2(-.712,.294),float2(.343,-.734),float2(.257,.808),
  float2(-.764,-.443),float2(.898,-.197),float2(-.547,.779),float2(-.126,-.976)};
float sunReach(float3 p,float3 n) {              // 場面の影の中では、もう暗くしない。shadowAt と同じ2枚
  p+=sun.xyz*.002+n*.004;
  float4 a=mul(LVP0,float4(p,1));
  bool far=any(abs(a.xy)>.97);
  if(far) { a=mul(LVP1,float4(p+n*.05,1)); if(any(abs(a.xy)>.98)) return 1; }
  float2 uv=a.xy*float2(.5,-.5)+.5;
  float s=0;
  [unroll] for(int x=-1;x<=1;x++) [unroll] for(int y=-1;y<=1;y++) {
    float2 q=uv+float2(x,y)/4096.;
    s+=far?sun1.SampleCmpLevelZero(cmp,q,a.z-.0012):sun0.SampleCmpLevelZero(cmp,q,a.z-.0006);
  }
  return s/9;
}
float3 inShade(float3 n,float nl) {              // 影の色 ÷ 日なたの色。式は shaders.hlsl の surface と同じ
  float pw=sun.w/3.2;
  if(look.x==0) {
    float3 air=lerp(horizon.rgb,top.rgb,.57);
    float3 amb=lerp(1,air/max(1e-3,max(horizon.r,max(horizon.g,horizon.b))),.35);
    float3 dark=(1-look.y*(1-float3(.56,.58,.81)))*amb*min(1,.45+.55*pw);
    return min(1,dark/max(1e-3,lerp(1,sunCol.rgb,sun.z>.26?.4:.75)*min(1.08,.5+.5*pw)));
  }
  float3 direct=sunCol.rgb*sun.w*.42*nl;
  float3 around=look.x==1?horizon.rgb*.55+top.rgb*.45:(.42+.12*n.z)*.9;
  float3 k=around/max(1e-3,around+direct);
  return lerp(k,dot(k,1./3),.15);
}
float covered(float3 p,float wide) {             // 粒までの距離で、縁がぼける
  float4 c=mul(castVP,float4(p,1));
  if(any(abs(c.xy)>=1)) return 0;
  float2 uv=c.xy*float2(.5,-.5)+.5;
  uint w,h; castMap.GetDimensions(w,h);
  float texel=1./w, z=min(c.z,1)-.0015/grain.y, reach=clamp(max(0,c.z)*grain.y*wide/grain.z,1.5,14)*texel;
  float sum=0,count=0;
  [loop] for(int i=0;i<16;i++) {
    float d=castMap.SampleLevel(clampS,uv+ring[i]*reach,0);
    if(d<z) { sum+=d; count++; }
  }
  if(count==0) return 0;
  float soft=clamp((c.z-sum/count)*grain.y*wide/grain.z,1.2,14)*texel;
  float open=0;
  [loop] for(int j=0;j<16;j++) open+=castMap.SampleCmpLevelZero(cmp,uv+ring[j]*soft,z);
  return 1-open/16;
}
float3 slopeAt(int2 q,int2 e,float z,float3 p) { // 面の傾き。両隣のうち奥行きの近い側から取り、物の縁をまたがない
  float a=depthTex.Load(q+e,0), b=depthTex.Load(q-e,0);
  bool back=abs(b-z)<abs(a-z);
  float3 s=unproject((q+(back?-e:e)+.5)/(size.xy*size.w),back?b:a)-p;
  return back?-s:s;
}
float4 VfxShade(float4 at:SV_Position):SV_Target {
  int2 pixel=int2(at.xy);
  float2 uv=at.xy/(size.xy*size.w);
  float z0=depthTex.Load(pixel,0);
  if(z0>=1) z0=depthTex.Load(pixel,1);
  float3 p0=unproject(uv,z0), dx=slopeAt(pixel,int2(1,0),z0,p0), dy=slopeAt(pixel,int2(0,1),z0,p0);
  float3 n=cross(dx,dy);
  n*=rsqrt(max(1e-24,dot(n,n)));
  float3 eye=extra.x>0?cross(VP[0].xyz,VP[1].xyz):cam.xyz-p0;
  if(dot(n,eye)<0) n=-n;
  float nl=dot(n,sun.xyz);
  float edge=look.x==0?smoothstep(.10,.22,nl):smoothstep(0,.05,nl);
  if(edge<=0) discard;
  // 今の明るさは 暗さ+(1-暗さ)×場面の影。粒の影は、その日なたの分だけを減らす
  float3 dark=inShade(n,saturate(nl)), total=0, value=1;
  float last=-1;
  bool any_=false;
  [loop] for(int i=0;i<4;i++) {
    float z=depthTex.Load(pixel,i);
    if(z>=1) { total+=1; continue; }
    if(abs(z-last)>2e-5) {                         // 同じ面の標本は計算し直さない
      last=z;
      float3 p=unproject(uv,z);
      value=1;
      float s=covered(p+n*.002,.020)*edge*grain.x;
      if(s>0) {
        any_=true;
        float sh=sunReach(p,n);
        if(look.x==0) sh=smoothstep(.35,.65,sh);
        value=(dark+(1-dark)*sh*(1-s))/max(1e-3,dark+(1-dark)*sh);
      }
    }
    total+=value;
  }
  if(!any_) discard;
  return float4(total*.25,1);
}
