// Copyright (c) 2026 Lida
// PSFlow / PSCrest のコンパイル時に shaders.hlsl の末尾へ追加。
// 隣の波に隠れる反射方向を地面の色で引くと、波の裏に暗い筋が伸びる。
// 地平に接する光と、手前の水で再散乱する光を面の粗さに応じてつなぐ。
float3 crestReflection(float3 ray,float rough,float3 scatter) {
  float width=.15+.65*rough;
  float altitude=.5*(ray.z+sqrt(ray.z*ray.z+width*width));
  float3 skyRay=normalize(float3(ray.xy,altitude));
  float3 skyLight=look.x==1 ? env(skyRay,rough) : skyColor(skyRay,false);
  float hidden=1-smoothstep(-width*1.3,width*.55,ray.z);
  return lerp(skyLight,scatter,.49*hidden);
}

// 毛管重力波の勾配。各波の角周波数は sqrt(g*k + 表面張力/密度*k^3)。
// 画素より細かな波は勾配ではなく反射の広がりとして残す。
float2 crestRipples(float2 xy,float seconds,out float lost) {
  float3 phase=float3(dot(xy,float2(72,19)),dot(xy,float2(-37,110)),dot(xy,float2(176,-82)))
               -seconds*float3(27.58,35.38,49.30);
  float3 fade=smoothstep(1.1,3.15,fwidth(phase));
  lost=dot(fade,float3(.48,.32,.20));
  float3 s=cos(phase)*(1-fade);
  return float2(.016*s.x-.004*s.y+.008*s.z,.004*s.x+.012*s.y-.004*s.z);
}

// 泡の内部に残る小さな水の窓。三次元で測り、波が立っても模様を引き伸ばさない。
float foamPores(float3 p,float density) {
  float pixel=length(fwidth(p));
  float3 grid=floor(p), f=frac(p);
  float gap=1;
  [branch] if(pixel<.82 && density>.02) {
    [unroll] for(int k=0;k<8;k++) {
      float3 cell=float3(k&1,(k>>1)&1,k>>2);
      float3 seed=grid+cell;
      float3 delta=cell+(float3(h31(seed),h31(seed+8.7),h31(seed+2.3))-.5)*.70-f;
      gap=min(gap,length(delta)-(.15+.27*h31(seed-17.1)));
    }
  }
  return (1-smoothstep(-pixel*.41,.044+pixel*.41,gap))*(1-smoothstep(.18,.82,pixel));
}

float4 PSFlow(FlowVertex i):SV_Target {
  float depth=i.field.x;
  clip(depth-.00012);
  float channel=spare[3].w;
  bool valley=channel>2.5;
  // 岸際の乾いた格子の標高を補間して護岸に水を描かない。
  if(valley) clip(.135+clamp(i.p.y,-80.,80.)*.009-i.p.z);
  float3 N=normalize(float3(i.field.yz,sqrt(max(.001,1-dot(i.field.yz,i.field.yz)))));
  float3 V=normalize(cam.xyz-i.p);
  float froth=0, turbulence=0, rough=.052, spread=0;
  [branch] if(spare[3].z>0) {
    // 揺れる泡のかたまりを流れに乗せる。遠くの細かい泡は平均化する。
    float3 p=float3(i.p.xy*9,i.p.z*11-sky.w*1.57);
    float2 warp=float2(vn(p),vn(p+17.2))-.5;
    float3 q=p*2.8+float3(warp*2.1,sky.w);
    float alias=saturate(length(fwidth(q.xy))*.78);
    float2 grain=(float2(vn(q),vn(q+11.8))-.5)*(1-alias);
    turbulence=saturate(i.foam*1.7+length(N.xy)*1.26);
    float micro=(vn(q*3)-.5)*(1-alias);
    float pores=foamPores(i.p*64+float3(warp*1.2,grain.y),i.foam);
    froth=smoothstep(.06,.83,i.foam*(1.42+warp.x+grain.y*1.9+micro*1.18-.42*pores));
    froth*=1-.24*pores;
    float lost;
    float2 capillary=crestRipples(i.p.xy+warp*.082,sky.w,lost);
    float2 slope=capillary*(.12+.91*turbulence)+(warp*.12+grain*.17)*turbulence;
    [branch] if(channel>.5){
      float2 drift=i.p.xy+float2(0,sky.w*(valley?.22:.46));
      float2 ripple=drift*float2(6.1,18.)+warp*1.68;
      float2 ripple2=drift*float2(15.,43.)+grain*.28;
      float falloff=1-smoothstep(.55,2.6,length(fwidth(ripple)));
      float fade2=1-smoothstep(.64,2.1,length(fwidth(ripple2)));
      float2 a=float2(vn(float3(ripple,sky.w)),vn(float3(ripple+5.,sky.w)))-.5;
      float2 b=float2(vn(float3(ripple2,sky.w*1.7)),vn(float3(ripple2+12.,sky.w*1.7)))-.5;
      slope+=(a*falloff+b*fade2*.69)*float2(.118,.21)+capillary*.81;
    }
    N=normalize(N+float3(slope,micro*.12*turbulence));
    spread=saturate(length(fwidth(N))*3.6);
    rough+=turbulence*.18+froth*.17+spread*.085+lost*.06;
  }
  float3 R=reflect(-V,N);
  float f=.026+.974*pow(1-saturate(dot(N,V)),5);
  // 砕波を無効にした浅水でも、波の背に地面の反射を出さない。
  float3 scattered=float3(.087,.225,.258)*(.58+horizon.rgb);
  float3 reflected=crestReflection(R,rough,scattered);
  // 画素内で傾きが変化する部分は、平らな水面のフレネル反射との平均に寄せる。
  float flat=.026+.974*pow(1-saturate(V.z),5);
  f=lerp(f,flat,(.18+.40*spread)*(1-smoothstep(.3,.7,V.z)));
  float3 H=normalize(V+sun.xyz);
  float sharpness=rcp(1+3*spread);
  float glint=pow(saturate(dot(N,H)),440*sharpness)*saturate(sun.z)*2.6*sharpness;
  float absorb=1-exp(-depth*24);
  float3 tint=float3(.033,.115,.152)*(.5+horizon.rgb);
  float a=saturate(.14+absorb*.8+f);
  float3 c=lerp(tint,reflected,saturate((f+.055)/a))+sunCol.rgb*glint*sun.w*.33;
  float light=.45+.46*saturate(dot(N,sun.xyz));
  c=lerp(c,float3(.13,.45,.47)*light,.31*turbulence);
  [branch] if(valley){
    float sunlit=shadowAt(i.p,float3(0,0,1),.006);
    float3 riverbed=float3(.029,.027,.016)*(.65+sunlit*.88);
    float3 mirror=env(normalize(float3(R.xy,max(R.z,.012))),.028+.052*spread);
    // 水面から見た岸までの距離で波紋の視差を変える。画端では全方位の背景につなぐ。
    [branch] if(look.x==1 && spare[1].z==0 && cam.z>.009*cam.y) {
      float3 plane=normalize(float3(0,-.009,1));
      float side=(R.x<0?-3.12:3.12);
      float distance=clamp(abs(side-i.p.x)/max(.001,abs(R.x)),.65,26.);
      float3 hitPos=i.p+R*distance;
      float4 clipPos=mul(VP,float4(hitPos-2*plane*dot(hitPos,plane),1));
      float2 uv=clipPos.xy/max(.01,clipPos.w)*float2(.5,-.5)+.5;
      float2 edge=min(uv,1-uv);
      float2 blur=(.45+1.7*spread)/size.xy;
      float3 local=(iceColor.SampleLevel(lin,uv+blur,0).rgb+iceColor.SampleLevel(lin,uv-blur,0).rgb+
                    iceColor.SampleLevel(lin,uv+blur*float2(1,-1),0).rgb+iceColor.SampleLevel(lin,uv-blur*float2(1,-1),0).rgb)*.25;
      mirror=lerp(mirror,local,smoothstep(.002,.052,min(edge.x,edge.y)));
    }
    float bank=abs(i.p.x-.92*sin((i.p.y-3)*.19)*smoothstep(3.,16.,i.p.y));
    froth*=smoothstep(.015,.09,depth)*smoothstep(.12,.46,i.foam)*(1-smoothstep(2.37,2.68,bank));
    float depthTint=1-exp(-depth*6.3);
    float3 bottom=lerp(riverbed,float3(.022,.025,.025),depthTint);
    c=lerp(bottom,mirror*float3(.96,1.,1.08),saturate((.27+f*.76)/max(a,.2)));
    a=max(a,.96);
    c+=sunCol.rgb*sun.w*sunlit*pow(saturate(dot(N,H)),680)*.57;
    light*=.52+.51*sunlit;
  }
  c=lerp(c,float3(.83,.96,.98)*light,froth*.93);
  a=lerp(a,1,froth);
  // 局所格子の外周は地面・池へなじませる。流量や雨滴の衝突面は変えない。
  float2 uv=(i.p.xy-spare[0].xy)/spare[0].zw;
  float2 rim=min(uv,1-uv)-.5/spare[1].x;
  float edge=min(rim.x,rim.y);
  float fade=1;
  [branch] if(edge<.21) fade=smoothstep(.006,.16,edge-(vn(float3(i.p.xy*2.2,2))-.5)*min(edge,.08));
  return float4(c,a*smoothstep(.00012,.001,depth)*fade);
}

float4 PSCrest(CrestV i):SV_Target {
  float3 V=normalize(cam.xyz-i.p);
  float3 N=dot(i.n,i.n)<1e-8 ? V : normalize(i.n);
  if (i.foam<0 && dot(N,V)<0) N=-N;
  clip(dot(N,V));
  float bubbles=abs(i.foam), mask=1;
  if(i.foam<0) {
    float3 q=i.p*float3(16,18,23)-float3(0,0,sky.w*2);
    q.xy+=float2(vn(q*.46+3.5),vn(q*.61-5.2))*.9;
    float fine=1-smoothstep(.24,1.,length(fwidth(q)));
    float grain=.60*vn(q)+.40*lerp(.5,vn(q*3.7),fine);
    float2 slope=float2(vn(q+4.1),vn(q-1.5))-.5;
    N=normalize(N+.21*float3(slope,grain-.5));
    // 薄い膜の自由端から先に穴が開き、穴の縁へ気泡が集まる。
    float stress=i.rim+.84*(grain-.5)+.38*slope.y;
    mask=1-smoothstep(.37,.99,stress);
    clip(mask-.06);
    bubbles=saturate(bubbles*.53+smoothstep(.37,.74,grain+.25*i.rim)*.68+.26*(1-mask));
  } else {
    bubbles*=.56;
    mask=.92;
  }
  float f=.02+.98*pow(1-saturate(dot(N,V)),5);
  float3 reflected=crestReflection(reflect(-V,N),.055+.21*bubbles,float3(.10,.27,.32)*(.65+horizon.rgb));
  float diffuse=.49+.51*saturate(dot(N,sun.xyz));
  float scatter=pow(saturate(dot(-V,sun.xyz)),3)*sun.w;
  float3 water=lerp(float3(.022,.152,.186)*(.75*diffuse+.42+scatter),reflected,.11+.89*f);
  float3 c=lerp(water,float3(.84,.955,.99)*diffuse,bubbles);
  c+=sunCol.rgb*sun.w*(.48-.34*bubbles)*pow(saturate(dot(N,normalize(V+sun.xyz))),182);
  return float4(c,mask*saturate(.34+.62*f+.61*bubbles));
}
