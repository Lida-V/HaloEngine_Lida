RaytracingAccelerationStructure scene : register(t0);
struct InputRay { float3 origin; float minT; float3 direction; float maxT; };
StructuredBuffer<InputRay> rays : register(t1);
RWStructuredBuffer<uint2> result : register(u0);
cbuffer Size : register(b0){uint count;}
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID){
  uint i=tid.x;
  if(i>=count)return;
  InputRay q=rays[i];
  RayDesc ray={q.origin,q.minT,q.direction,q.maxT};
  RayQuery<RAY_FLAG_FORCE_OPAQUE> hit;
  hit.TraceRayInline(scene,0,255,ray);
  while(hit.Proceed()){}
  uint2 data=uint2(0x7f800000,0xffffffff);
  if(hit.CommittedStatus()==COMMITTED_TRIANGLE_HIT)
    data=uint2(asuint(hit.CommittedRayT()),hit.CommittedPrimitiveIndex());
  result[i]=data;
}
