// OS05 人物の骨の変形を計算シェーダーで行う。VSMain の skin() と同じ式。
cbuffer Count : register(b0) { uint count, stride; };
StructuredBuffer<uint> verts : register(t0);
StructuredBuffer<float4> bones : register(t1);
RWStructuredBuffer<float4> moved : register(u0);
[numthreads(64, 1, 1)]
void CSSkin(uint3 id : SV_DispatchThreadID) {
  if (id.x >= count) return;
  uint a = id.x * stride;
  float4 p = float4(asfloat(verts[a]), asfloat(verts[a + 1]), asfloat(verts[a + 2]), 1), w = 0;
  uint j = verts[a + 20], k;
  for (k = 0; k < 4; k++) w[k] = asfloat(verts[a + 16 + k]);
  float s = dot(w, 1);
  if (s < .001) { moved[id.x] = p; return; }
  float3 q = 0;
  for (k = 0; k < 4; k++) { uint b = (j >> (8 * k) & 255) * 3; q += w[k] * float3(dot(bones[b], p), dot(bones[b + 1], p), dot(bones[b + 2], p)); }
  moved[id.x] = float4(q / s, 1);
}
