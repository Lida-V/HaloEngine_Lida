// Copyright (c) 2026 Lida
cbuffer MovingLight : register(b4) {
  float4 movingCount;
  float4 movingSource[96]; // 位置と半径、材色と所有物の番号
  float4 toRest[48];       // 世界から各原形への逆変換（3行×16物体）
}
StructuredBuffer<float4> blockers : register(t22);
cbuffer DynamicShade : register(b7) {
  float4 shadeCount;                // 体の個数、葉を含む総数
  float4 shadePart[288];            // 端点と半径、端点と密度、面の向きと平坦度または風
  uint4 shadeMask[192];             // 16×16ビット、1行16ビット
}

float occupied(int j,int2 xy) {
  uint k=uint(clamp(xy.y,0,15)*16+clamp(xy.x,0,15));
  uint4 words=shadeMask[2*j+(k>>7)];
  return (words[(k>>5)&3]>>(k&31))&1;
}
// 動く両端とスキン変形した法線から投影面を復元する。折り重なり・横向きは体積近似と混ぜる。
float sheet(int j,float3 p,float3 ray,float4 a,float3 axis,float maxT) {
  float4 h=shadePart[3*j+2];
  float l=dot(axis,axis);
  if(h.w<=0 || l<1e-9)return 1;
  float3 y=cross(h.xyz,axis);
  if(dot(y,y)<1e-10)return 1;
  y=normalize(y);
  float3 normal=cross(axis*rsqrt(l),y);
  float den=dot(normal,ray);
  if(abs(den)<1e-6)return 1;
  float t=dot(normal,a.xyz-p)/den;
  if(t<=0 || t>maxT)return 1;
  float3 v=p-a.xyz+t*ray;
  float2 uv=float2(dot(v,axis)/l,.5+.5*dot(v,y)/a.w);
  float2 cell=uv*16-.5;
  int2 c=int2(floor(cell));
  float2 f=frac(cell);
  float coverage=lerp(lerp(occupied(j,c),occupied(j,c+int2(1,0)),f.x),
                      lerp(occupied(j,c+int2(0,1)),occupied(j,c+1),f.x),f.y);
  float edge=max(abs(uv.x-.5),abs(uv.y-.5));
  coverage*=1-smoothstep(.48,.54,edge);
  return lerp(1,coverage,h.w*smoothstep(.12,.56,abs(den)*rsqrt(max(dot(ray,ray),1e-9))));
}

// 受光点から光源への有限線分と、動くカプセルの最短距離。
float visibility(float3 p,float3 d,float sourceRadius){
  float len2=max(dot(d,d),1e-9),transmit=1;
  [loop] for(int j=0;j<(int)shadeCount.y;j++){
    float4 a=shadePart[j*3],b=shadePart[j*3+1];
    float3 axis=b.xyz-a.xyz;
    float3 r=a.xyz-p;
    float along=dot(d,r);
    float3 near=r-d*saturate(along/len2);
    float pad=a.w+length(axis)+.24*sourceRadius+(j>=shadeCount.x?.85:0);
    if(dot(near,near)>pad*pad)continue;
    if(j>=shadeCount.x){
      blow(a.xyz,(uint4)shadePart[j*3+2]);
      r=a.xyz-p;
      along=dot(d,r);
    }
    float k=dot(d,axis),l=dot(axis,axis),m=dot(r,axis);
    float u=saturate((k*along-len2*m)/max(len2*l-k*k,1e-10));
    float t=saturate((along+k*u)/len2);
    u=saturate((k*t-m)/max(l,1e-10));
    float3 e=r+axis*u-d*t;
    float penumbra=max(.002,min(.55*a.w,.24*sourceRadius*t));
    float hit=1-smoothstep(a.w-penumbra,a.w+penumbra,length(e));
    if(hit>0 && j<shadeCount.x && shadeCount.z>0)hit*=sheet(j,p,d,a,axis,1);
    transmit*=1-hit*b.w;
    if(transmit<.005)break;
  }
  return transmit;
}

// 近い体と葉が塞ぐ半球の割合を、法線方向と見掛けの面積で重み付け。
float ambientShade(float3 p,float3 N){
  float occlusion=0;
  [loop] for(int j=0;j<(int)shadeCount.y;j++){
    float4 a=shadePart[j*3],b=shadePart[j*3+1];
    float3 axis=b.xyz-a.xyz,r=a.xyz-p;
    float limit=a.w*6+length(axis)+(j>=shadeCount.x?.85:0);
    if(dot(r,r)>limit*limit)continue;
    if(j>=shadeCount.x){
      blow(a.xyz,(uint4)shadePart[j*3+2]);
      r=a.xyz-p;
    }
    r+=axis*saturate(-dot(axis,r)/max(dot(axis,axis),1e-8));
    float q=dot(r,r)/max(a.w*a.w,1e-7);
    float facing=saturate(dot(N,r)*rsqrt(max(dot(r,r),1e-7)));
    // 葉の房は中まで光を遮る。体だけ内側の面を除いて自己遮蔽を抑える。
    float outside=j<shadeCount.x?smoothstep(.49,1.1,q):1;
    if(facing>0 && j<shadeCount.x && shadeCount.z>0 && shadePart[3*j+2].w>0){
      // 近い薄板では受光点の法線方向を優先。離れるにつれて広い半球へ混ぜる。
      float cover=sheet(j,p,N,a,axis,6*a.w);
      outside=lerp(outside,cover,1-smoothstep(2,24,q));
    }
    occlusion+=b.w*facing*outside*(1-smoothstep(16,36,q))/max(1,q);
  }
  return min(occlusion*.4,.36);
}

// 反射源と受光点の間だけを調べる。深さ優先順の木なのでスタックは不要。
bool blocked(float3 origin,float3 segment,float owner,float receiver) {
  [loop] for(int obj=0;obj<(int)movingCount.y;obj++){
    if(obj>0 && (obj==(int)owner || obj==(int)receiver))continue;
    uint k=(uint)blockers[obj].x;
    if(!k)continue;
    float3 a=origin,d=segment;
    if(obj>0){
      int j=3*(obj-1);
      float3x4 local=float3x4(toRest[j],toRest[j+1],toRest[j+2]);
      a=mul(local,float4(origin,1));
      d=mul(local,float4(segment,0));
    }
    float3 inv=(d<0?-1.:1.)/max(abs(d),1e-9);
    uint end=(uint)blockers[k].w;
    [loop] while(k<end){
      float4 lo=blockers[k],hi=blockers[k+1];
      float3 t0=(lo.xyz-.00003-a)*inv,t1=(hi.xyz+.00003-a)*inv;
      float3 nearT=min(t0,t1),farT=max(t0,t1);
      if(max(max(0,nearT.x),max(nearT.y,nearT.z))>min(min(1,farT.x),min(farT.y,farT.z))){
        k=(uint)lo.w;continue;
      }
      k+=2;
      [loop] for(uint f=0;f<(uint)hi.w;f++,k+=3){
        float3 s=a-blockers[k].xyz,b=blockers[k+1].xyz,c=blockers[k+2].xyz;
        float3 r=cross(d,c);
        float det=dot(b,r);
        if(abs(det)<1e-10)continue;
        float u=dot(s,r)/det;
        if(u<0||u>1)continue;
        float3 q=cross(s,b);
        float v=dot(d,q)/det,t=dot(c,q)/det;
        if(v>=0 && u+v<=1 && t>.0001 && t<.9999)return true;
      }
    }
  }
  return false;
}
// LT23 画面外の移動物の代表点どうしの拡散反射。48点の表を反射ごとに更新。
// 自身の所有物は除き、2点の間の静止面・他の移動面・人物・葉で遮蔽する。
float4 PSRelay(Q q) : SV_Target {
  int i=int(q.h.x);
  if(i>=int(movingCount.x))return 0;
  float4 dst=movingSource[2*i],material=movingSource[2*i+1];
  float3 sum=0;
  float weight=0;
  [loop]for(int j=0;j<int(movingCount.x);j++){
    float4 ball=movingSource[j*2],color=movingSource[j*2+1];
    if(i==j || (material.w>0 && material.w==color.w))continue;
    float3 ray=ball.xyz-dst.xyz;
    float rr=ball.w*ball.w;
    float d2=dot(ray,ray);
    if(d2<1e-8 || d2>81*rr)continue;
    float f=rr/max(d2,(ball.w+dst.w)*(ball.w+dst.w))*(1-smoothstep(36,81,d2/rr));
    f*=visibility(dst.xyz,ray,ball.w);
    if(f<.0001 || blocked(dst.xyz,ray,color.w,material.w))continue;
    float cosA=clamp(dot(-ray*rsqrt(d2),sun.xyz),-1,1);
    float phase=(sqrt(saturate(1-cosA*cosA))+(3.14159265-acos(cosA))*cosA)/3.14159265;
    float3 incident=.5*(horizon.rgb+top.rgb)+sunCol.rgb*sun.w*(.667*phase);
    sum+=f*(saturate(color.rgb)*incident+src.Load(int3(j,0,0)).rgb);
    weight+=f;
  }
  return float4(saturate(material.rgb)*sum*(.5/max(1.,weight)),1);
}
float3 movingIrr(float3 p,float3 N,float3 skyLight) {
  if(gi.x<=0 || movingCount.x==0) return skyLight;
  float coverage=0;
  float3 light=0;
  [loop] for(int i=0;i<(int)movingCount.x;i++) {
    float4 ball=movingSource[i*2], albedo=movingSource[i*2+1];
    float3 d=ball.xyz-p;
    float r2=ball.w*ball.w, d2=max(dot(d,d),1e-7);
    if(d2>r2*81 || d2<.55*r2) continue;
    float3 L=d*rsqrt(d2);
    float factor=saturate(r2/d2)*saturate(dot(N,L))*smoothstep(.55,1.1,d2/r2)
               *(1-smoothstep(36,81,d2/r2));
    if(factor<.001)continue;
    float3 start=p+N*.004;
    factor*=visibility(start,ball.xyz-start,ball.w);
    if(factor<.0001)continue;
    if(blocked(start,ball.xyz-start,albedo.w,0))continue;
    // 球の照らされた部分のうち受光面から見える割合。
    float c=clamp(dot(-L,sun.xyz),-1,1);
    float phase=(sqrt(saturate(1-c*c))+(3.14159265-acos(c))*c)/3.14159265;
    light+=factor*albedo.rgb*(.5*(horizon.rgb+top.rgb)+sunCol.rgb*sun.w*(.667*phase));
    light+=factor*src3.Load(int3(i,0,0)).rgb;
    coverage+=factor;
  }
  // 合成時には直接光にも掛かる。受光量のうち環境光に相当する分に抑える。
  float gain=.37*min(.78,coverage);
  return lerp(skyLight,light/max(coverage,1e-5),gain);
}

// 画面内の照り返しに、画面外を含む移動物の寄与を加える。
// 後段で受光面の色・gi.xを掛けるため、遮った天空光との差だけを返す。
float4 PSMovingBounce(Q q) : SV_Target {
  float4 baseGI=PSBounce(q);
  if((movingCount.x==0 && shadeCount.y==0) || baseGI.a>200 || gi.x<=0)return baseGI;
  int2 pixel=int2(q.h.xy);
  if(src2.Load(int3(pixel,0)).a<=0)return baseGI;
  float3 p=posAt(pixel),n=faceN(pixel,p);
  float3 skyLight=max(.55*horizon.rgb+.45*top.rgb,.06);
  float3 delta=movingIrr(cam.xyz+p,n,skyLight)-skyLight;
  baseGI.rgb+=clamp(delta/(skyLight*1.6),-.38,.68);
  float shade=ambientShade(cam.xyz+p,n);
  baseGI.rgb=baseGI.rgb*(1-shade)-.45*shade;
  return baseGI;
}
