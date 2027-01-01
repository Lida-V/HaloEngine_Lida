#define VA_SATURATE saturate
#define VA_PI 3.14159265
// 32bit 線形深度を既存の陰のぼかしへつなぐ。XeGTAOは制作機だけで選択。
#define XE_GTAO_USE_HALF_FLOAT_PRECISION 0
#define XE_GTAO_FP32_DEPTHS
#define XE_GTAO_GENERATE_NORMALS_INPLACE
#include "MainPass.hlsli"
cbuffer SceneFrame : register(b0) { float4 frameData[48]; }
Texture2D<lpfloat> depths : register(t0);
SamplerState nearest : register(s0);
RWTexture2D<uint> outputTerm : register(u0);
RWTexture2D<unorm float> edges : register(u1);
[numthreads(8,8,1)]
void CSAO(uint3 id:SV_DispatchThreadID){
  GTAOConstants a=(GTAOConstants)0;
  a.ViewportSize=int2(frameData[26].xy);
  if(any(id.xy>=uint2(a.ViewportSize)))return;
  a.ViewportPixelSize=1./a.ViewportSize;
  a.CameraTanHalfFOV=float2(length(frameData[46].xyz),length(frameData[47].xyz));
  a.NDCToViewMul=a.CameraTanHalfFOV*float2(2,-2);
  a.NDCToViewAdd=-a.NDCToViewMul*.5;
  a.NDCToViewMul_x_PixelSize=a.NDCToViewMul*a.ViewportPixelSize;
  a.EffectRadius=.26;
  float z=depths[id.xy];
  if(z>200){outputTerm[id.xy]=170;edges[id.xy]=0;return;}
  float2 noise=frac(float2(.754877666,.569840296)*(id.x+id.y*67));
  XeGTAO_MainPass(id.xy,3,3,noise,float3(0,0,-1),a,depths,nearest,outputTerm,edges);
}

