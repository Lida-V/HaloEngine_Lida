// Copyright (c) 2026 Lida
// LT14 反射先が画面内で確定したときだけ、既存の環境反射との差を返す。
Texture2D ltMirror : register(t29);
float4 screenReflection(Q q) {
  float3 plane=lt[13].yzw;
  bool planar=dot(plane,plane)>.5;
  if(!planar && lt[12].z<=0) return PSReflect(q);
  int2 p=int2(q.h.xy);
  int n=(int)size.w;
  float4 g=infoMS.Load(p*n+n/2,0);
  float z=src.Load(int3(p,0)).r;
  if(g.z<.02 || z>200) return 0;
  float3 P=posAt(p), N=unoct(g.xy), V=normalize(P), R=reflect(V,N);
  if(dot(R,N)<=0) return 0;
  if(planar){
    float d=dot(cam.xyz,plane)+lt[1].w;
    if(d<=.001 || dot(plane,N)<.99 || abs(dot(P,plane)+d)>max(.002,2*z/size.y)) return 0;
    // 平面反射だけは差分を返さず、既存の像を置き換える。ぼかしで鏡の外に漏らさない。
    return float4(ltMirror.Load(int3(p,0)).rgb,mirr.x);
  }
  P+=N*max(.002,.002*z);
  float last=0,t=max(.01,.012*z),limit=lt[12].z;
  [loop] for(int i=0;i<96 && t<limit;i++){
    float4 h=mul(VP,float4(cam.xyz+P+R*t,1));
    if(h.w<=.05) break;
    float2 uv=float2(h.x,-h.y)/h.w*.5+.5;
    if(any(uv<=0) || any(uv>=1)) break;
    float dz=h.w-src.Load(int3(uv*size.xy,0)).r;
    if(dz>0){
      if(dz>1.4*(t-last)+lt[12].w) break;
      [unroll] for(int k=0;k<7;k++){
        float m=(last+t)*.5;
        float4 a=mul(VP,float4(cam.xyz+P+R*m,1));
        float2 u=float2(a.x,-a.y)/a.w*.5+.5;
        if(a.w>src.Load(int3(u*size.xy,0)).r){ t=m; uv=u; } else last=m;
      }
      int2 pixel=int2(uv*size.xy);
      float3 match=posAt(pixel);
      if(length(P+R*t-match)>lt[12].w+length(match)*3/size.y || dot(faceN(pixel,match),R)>.05) break;
      float2 e=min(uv,1-uv);
      float f=smoothstep(0,.08,min(e.x,e.y))*(1-smoothstep(limit*.75,limit,t));
      float3 change=min(src2.SampleLevel(clampS,uv,0).rgb,8)-env(R,.1);
      return float4(change*g.z*mirr.x*f,f);
    }
    last=t;
    t=t*1.085+.003*z;
  }
  return 0;
}

// LT16 箱の壁まで反射線を延ばし、撮影位置から壁への方向で環境を参照。
TextureCubeArray roomMaps : register(t30);
cbuffer Rooms : register(b8) { float4 roomCount; float4 boxes[16]; }
float4 PSReflectLT(Q q) : SV_Target {
  if(roomCount.x<1) return screenReflection(q);
  if(dot(lt[13].yzw,lt[13].yzw)>.5) return screenReflection(q);
  float4 ssr=0;
  if(lt[12].z>0) ssr=screenReflection(q);
  int2 p=int2(q.h.xy);
  int n=(int)size.w;
  float4 g=infoMS.Load(p*n+n/2,0);
  if(g.z<.02 || ssr.a>=.999) return ssr;
  float3 P=posAt(p),N=unoct(g.xy),R=reflect(normalize(P),N);
  float3 sum=0;
  float total=0;
  [loop] for(int j=0;j<(int)roomCount.x;j++){
    float4 box=boxes[j*2], sides=boxes[j*2+1];
    float3 rel=cam.xyz+P-box.xyz;
    float3 edge=sides.xyz-abs(rel);
    float wt=smoothstep(0,box.w,min(edge.x,min(edge.y,edge.z)));
    if(wt<=0)continue;
    float3 hit=(sides.xyz-rel*sign(R))/max(abs(R),1.e-6);
    float3 dir=rel+R*min(hit.x,min(hit.y,hit.z));
    sum+=wt*roomMaps.SampleLevel(lin,float4(dir.xzy,j),sides.w).rgb;
    total+=wt;
  }
  if(total<=0) return ssr;
  float3 delta=sum/total-env(R,.1);
  ssr.rgb+=delta*(saturate(total)*(1-ssr.a)*g.z*mirr.x);
  return ssr;
}

float4 PSComposeLT(Q q) : SV_Target {
  if(mirr.x<=0 || dot(lt[13].yzw,lt[13].yzw)<.5) return PSCompose(q);
  int2 pixel=int2(q.h.xy);
  float3 baseColor=together(src.Load(int3(pixel,0)),pixel,src4);
  float4 reflection=src2.Load(int3(pixel,0));
  return float4(lerp(baseColor,reflection.rgb,saturate(reflection.a)),1);
}

// LT23 各反復で直接光の絵を起点に戻し、前の照り返しを一度だけ載せる。
float4 PSIndirect(Q q) : SV_Target {
  int3 p=int3(q.h.xy,0);
  float4 surfaceColor=src.Load(p);
  float3 previous=src2.Load(p).rgb;
  surfaceColor.rgb*=1+clamp(gi.x*surfaceColor.a*previous,-.7,.7);
  return surfaceColor;
}

// MSAAの一部にだけ細い前景が掛かると、背景のぼけにその色が漏れる。
float4 PSDepthLT(Q q) : SV_Target {
  if(lt[544].x==0)return PSDepth(q);
  uint w,h,count; depthMS.GetDimensions(w,h,count);
  int n=int(size.w);
  float z=1;
  [loop] for(int y=0;y<n;y++) [loop] for(int x=0;x<n;x++)
    [loop] for(uint k=0;k<count;k++)z=min(z,depthMS.Load(int2(q.h.xy)*n+int2(x,y),k));
  return min(eyeR.w/min(z+eyeF.w,-1e-7),1e4);
}

// LT20 レンズ絞りの形を、ぼけを発生させる点の奥行きで決める。
float bokehRadius(float z){
  return .5*min(blurAt(z)*(z<lens.x?lt[544].z:lt[544].w),lens.z*2);
}
float polygonRadius(float angle){
  float blades=lt[544].x;
  if(blades<3)return 1;
  float halfArc=3.14159265/blades;
  float local=(frac((angle-lt[544].y)/(2*halfArc)+.5)-.5)*2*halfArc;
  return lerp(cos(halfArc)/cos(local),1,lt[545].x);
}
float4 PSLensLT(Q q) : SV_Target {
  if(lt[544].x==0)return PSLens(q);
  int2 p=int2(q.h.xy);
  float z=src.Load(int3(p,0)).x,r0=bokehRadius(z),R=r0;
  float3 original=src2.Load(int3(p,0)).rgb;
  [loop]for(int k=0;k<48;k++){
    float a=k*2.399963,rad=sqrt((k+.5)/48)*lens.z;
    int2 u=clamp(p+int2(round(float2(cos(a),sin(a))*rad)),0,int2(size.xy)-1);
    float t=src.Load(int3(u,0)).x,rr=bokehRadius(t);
    if(t<z*.98 && rr>rad-1) R=max(R,rr);
  }
  if(R<.6)return float4(original,1);
  float weight=0;
  float3 result=0;
  int samples=int(lt[545].y);
  [loop] for(int j=0;j<samples;j++){
    float a=j*2.399963;
    float rad=sqrt(j/(float)samples)*R;
    float2 uv=clamp(q.h.xy+rad*float2(cos(a),sin(a)),.5,size.xy-.5);
    float t=src.Load(int3(int2(uv),0)).x;
    float rr=bokehRadius(t);
    if(t<z*.98 && rr<.6)continue;
    if(t>z*1.02) rr=min(rr,r0);
    float w=saturate(rr*polygonRadius(a+3.14159265)-rad+.5)/max(rr*rr,.32);
    // 補間の隣の画素に別の深度の前景が入り込むのを防ぐ。
    result+=w*src2.Load(int3(int2(uv),0)).rgb;
    weight+=w;
  }
  return float4(result/max(weight,1e-8),1);
}

// LT03 ぼけを広げても標本の間隔は1画素以下に保つ。
float4 lightBlur(float2 uv,float2 d){
  if(lt[0].y<=0 || lt[1].z<=1) return blur(uv,d);
  float radius=lt[1].z;
  int n=(int)ceil(8*radius);
  float3 t=0;
  float sum=0;
  [loop] for(int i=-n;i<=n;i++){
    float w=exp(-i*i/(24*radius*radius));
    t+=w*src.SampleLevel(clampS,uv+d*i,0).rgb;
    sum+=w;
  }
  return float4(t/sum,1);
}
float4 PSBlurXLT(Q q) : SV_Target {
  uint w,h; src.GetDimensions(w,h); return lightBlur(q.uv,float2(1./w,0));
}
float4 PSBlurYLT(Q q) : SV_Target {
  uint w,h; src.GetDimensions(w,h); return lightBlur(q.uv,float2(0,1./h));
}
Texture2D<uint> ltVisibility : register(t27);
float4 PSNearLT(Q q) : SV_Target {
  if(lt[12].y==0) return PSNear(q);
  int2 p=int2(q.h.xy);
  float v=ltVisibility.Load(int3(p,0))*(1.5/255);
  return float4(1-saturate(v),src.Load(int3(p,0)).r,0,0);
}

// LT07〜11 深度で光源の可視率を求め、レンズ上の光と空間の散乱を分ける。
float visibility(float2 uv,float z,float radius){
  if(any(uv<0)||any(uv>=1)||z<.01) return 0;
  float edge=smoothstep(0,.055,min(min(uv.x,uv.y),min(1-uv.x,1-uv.y)));
  if(radius==0) return edge*step(z,ltZ.Load(int3(int2(uv*size.xy),0)));
  // 縦・横の縁で3点ずつ一斉に隠れないよう、円内で行と列をずらす。
  static const float2 offsets[9]={
    float2(0,0),float2(1,3),float2(-3,1),float2(-1,-3),float2(3,-1),
    float2(2,-4),float2(4,2),float2(-2,4),float2(-4,-2)};
  float v=0;
  [unroll] for(int k=0;k<9;k++){
    float2 p=uv*size.xy-.5+offsets[k]*(radius*.2);
    float2 f=frac(p);
    // 深度を混ぜると前後の物体の間に架空の面ができる。比較後の可視率を補間する。
    float4 a=step(z,ltZ.GatherRed(clampS,(floor(p)+1)/size.xy));
    v+=lerp(lerp(a.w,a.z,f.x),lerp(a.x,a.y,f.x),f.y);
  }
  return v*(edge/9);
}
float3 flareAt(float2 uv,int j) {
  float4 light=lt[j], tint=lt[j+1], shape=lt[j+2], rays=lt[j+3];
  float visible=visibility(light.xy,light.z,light.w);
  if(visible==0) return 0;
  float2 aspect=float2(size.x/size.y,1);
  float2 d=(uv-light.xy)*aspect;
  float r=length(d);
  float3 c=shape.x*(exp(-r*12)*.5+exp(-abs(r-.12)*160)*.2);
  [loop] for(int k=0;k<(int)shape.y;k++){
    float2 g=(uv-.5+(.5-light.xy)*(.54-.32*k))*aspect;
    float f=length(g)/(.022+.017*((k+2)%4));
    float3 hue=lerp(float3(.48,.72,1),float3(1,.6,.32),frac(k*.618));
    c+=shape.x*hue*(.12*(1-smoothstep(.88,1,f))+.2*exp(-abs(f-.85)*22));
  }
  if(shape.z>0) c+=shape.z*float3(.53,.76,1)*exp(-abs(d.y)*510-abs(d.x)/shape.w);
  if(rays.x>0){
    float a=atan2(d.y,d.x+1e-8)-rays.z;
    float blade=abs(sin(a*rays.y*.5));
    c+=rays.x*exp(-r/rays.w-blade*r*175);
  }
  return c*tint.rgb*tint.w*visible;
}
float3 scattered(float2 uv,float3 c){
  float4 fog=lt[14];
  float z=min(ltZ.Load(int3(int2(uv*size.xy),0)),fog.y);
  float3 dir=eyeF.xyz+eyeR.xyz*(uv.x*2-1)-eyeU.xyz*(uv.y*2-1);
  float lengthM=min(length(dir)*z,fog.y);
  dir=normalize(dir);
  float start=0, radius=lt[45].w;
  if(radius>0){
    float3 offset=cam.xyz-float3(lt[33].w,lt[37].w,lt[41].w);
    float a=dot(offset,dir),disc=a*a-dot(offset,offset)+radius*radius;
    if(disc<=0) return c;
    float t=sqrt(disc);
    start=max(0,-a-t);
    lengthM=min(lengthM,-a+t)-start;
    if(lengthM<=0) return c;
  }
  float trans=exp(-lengthM*fog.x);
  float3 accum=0;
  int count=(int)fog.z;
  float ds=lengthM/count;
  float gain=1-exp(-ds*fog.x);
  [loop] for(int k=0;k<count;k++){
    float u=(k+.5)/count;
    float3 p=cam.xyz+dir*(start+lengthM*u);
    float3 light=0;
    if(fog.w>0){
      float vis=shadowAt(p,0,.001);
      float phase=.18+.82*pow(saturate(dot(normalize(dir),sun.xyz)),8);
      light+=sunCol.rgb*sun.w*vis*phase*fog.w;
    }
    if(lt[15].w>0 && gi.w>0) light+=lamps(p,-normalize(dir),0,0,0,true)*lt[15].w;
    accum+=light*gain*exp(-lengthM*u*fog.x+.5*ds*fog.x);
  }
  return c*trans+lt[15].rgb*(1-trans+accum);
}
float4 PSOptics(Q q) : SV_Target {
  float4 c=src.Load(int3(q.h.xy,0));
  if(lt[14].x>0) c.rgb=scattered(q.uv,c.rgb);
  [loop] for(int i=0;i<(int)lt[13].x;i++) c.rgb+=flareAt(q.uv,16+4*i);
  return c;
}

// 線形色を保持し、測光には光学効果前の輝度を使う。
Texture2D meterSource : register(t28);
float4 PSLinear(Q q):SV_Target {
  int2 p=int2(q.h.xy);
  float4 c0=src.Load(int3(p,0));
  float3 c=lens.w>0 || mirr.x>0 || lt[0].x>0 || lt[0].z>0 ? c0.rgb : together(c0,p,src4);
  if(post.x>0) c+=post.x*(src2.SampleLevel(clampS,q.uv,0).rgb*.55+src3.SampleLevel(clampS,q.uv,0).rgb*.45);
  return float4(c,dot(meterSource.Load(int3(p,0)).rgb,float3(.2126,.7152,.0722)));
}
