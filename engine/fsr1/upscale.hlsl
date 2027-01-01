// Copyright (c) 2026 Lida — thin wrapper for AMD FidelityFX FSR 1 (see bin/gpu/NOTICE.txt)
// AMD FidelityFX FSR 1, FP32. Input is the tone-mapped, anti-aliased image without HUD.
#define A_GPU 1
#define A_HLSL 1
#define FSR_EASU_F 1
#define FSR_RCAS_F 1
#include "ffx_a.h"
#include "ffx_fsr1.h"

Texture2D<float4> source : register(t4);
SamplerState edge : register(s2);
cbuffer Scale : register(b5) { float2 inputSize, outputSize; float sharpness; };
float4 FsrEasuRF(float2 p) { return source.GatherRed(edge,p); }
float4 FsrEasuGF(float2 p) { return source.GatherGreen(edge,p); }
float4 FsrEasuBF(float2 p) { return source.GatherBlue(edge,p); }
float4 FsrRcasLoadF(int2 p) { return source.Load(int3(clamp(p,0,int2(outputSize)-1),0)); }
void FsrRcasInputF(inout float r,inout float g,inout float b) {}

float4 ScaleLinear(float4 h:SV_Position):SV_Target {
  return source.SampleLevel(edge,h.xy/outputSize,0);
}
float4 Easu(float4 h:SV_Position):SV_Target {
  uint4 a,b,c,d;
  FsrEasuCon(a,b,c,d,inputSize.x,inputSize.y,inputSize.x,inputSize.y,outputSize.x,outputSize.y);
  float3 rgb;
  FsrEasuF(rgb,uint2(h.xy),a,b,c,d);
  return float4(saturate(rgb),1);
}
float4 Rcas(float4 h:SV_Position):SV_Target {
  uint4 a;
  FsrRcasCon(a,sharpness);
  float r,g,b;
  FsrRcasF(r,g,b,uint2(h.xy),a);
  return float4(saturate(float3(r,g,b)),1);
}
