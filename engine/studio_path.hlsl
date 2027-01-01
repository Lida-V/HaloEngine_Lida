// 1回の dispatch で画素ごとに1経路を追い、線形光量をGPU内で積算する。
RaytracingAccelerationStructure scene : register(t0);
struct Surface { float3 normal; float metal; float3 color; float rough; float3 emission; float ior; };
StructuredBuffer<Surface> faces : register(t1);
StructuredBuffer<float3> actorV : register(t2);
StructuredBuffer<uint3> actorT : register(t3);
RWStructuredBuffer<uint> pixels : register(u0);
RWStructuredBuffer<float4> history : register(u1);
cbuffer Camera : register(b0) {
    uint width, height, sampleIndex, depth;
    float3 eye; float spread;
    float3 right; float pad1;
    float3 up; float pad2;
    float3 forward; float pad3;
    float3 sun; uint gridBase;
    float3 solar; uint gridCount;
    float3 sky; float pad6;
}
float random(inout uint s) {
    s = s*747796405u + 2891336453u;
    uint v = ((s >> ((s >> 28u)+4u)) ^ s) * 277803737u;
    return float(((v >> 22u) ^ v) >> 8u) / 16777216.;
}
bool blocked(float3 o,float3 dir,float distanceToEnd) {
    RayDesc ray={o,.0005,dir,distanceToEnd};
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> test;
    test.TraceRayInline(scene,0,255,ray);
    while(test.Proceed()){}
    return test.CommittedStatus()==COMMITTED_TRIANGLE_HIT;
}
float3 focusAt(float3 p,float3 n){
    float3 flux=0;
    [loop] for(uint g=0;g<gridCount;g++){
        uint base=gridBase+g*(1+2*128*192);
        float3 center=faces[base].normal;
        float radius=faces[base].metal;
        if(radius<0){
            float3 u=normalize(cross(sun,abs(sun.x)<.9?float3(1,0,0):float3(0,1,0)));
            float3 w=(p-center)/(-radius);
            float3 grid=float3((dot(w,u)+1.5)*(32./3.),(dot(w,cross(sun,u))+1.5)*(32./3.),-dot(w,sun)*8);
            if(any(grid<0)||any(grid>=float3(32,32,48)))continue;
            float3 local=grid-.5;
            int3 corner=int3(floor(local));
            float3 f=frac(local), light=0;
            float best=1.e-7;
            Surface q=(Surface)0;
            [loop] for(uint j=0;j<8;j++){
                int3 offset=int3(j&1,(j>>1)&1,j>>2);
                uint3 cell3=uint3(clamp(corner+offset,int3(0,0,0),int3(31,31,47)));
                Surface s=faces[base+1+cell3.x+32*(cell3.y+32*cell3.z)];
                float3 weight=lerp(1-f,f,float3(offset));
                float cos3=max(0,dot(n,float3(s.emission.yz,s.ior)));
                float3 add=s.normal*(cos3*weight.x*weight.y*weight.z);
                light+=add;
                float score=max(add.x,max(add.y,add.z));
                if(score>best){best=score;q=s;}
            }
            if(best<=1.e-7)continue;
            float3 leave3=float3(q.metal,q.color.xy);
            float3 first3=float3(q.color.z,q.rough,q.emission.x);
            float3 path3=leave3-p;
            float len3=length(path3);
            if(len3<=.0015)continue;
            if(blocked(p,path3/len3,len3-.001)||blocked(first3+.001*sun,sun,100000.))continue;
            flux+=light;
            continue;
        }
        float3 delta=(p-center)/radius;
        float z=-dot(delta,sun);
        float3 side=delta+z*sun;
        float r=length(side);
        if(z<0 || z>=6 || r>=2)continue;
        float3 axis=side/max(r,1.e-8);
        uint cell=base+1+2*(uint(z*32)*128+uint(r*64));
        [loop] for(uint branch=0;branch<2;branch++){
            Surface e=faces[cell+branch];
            if(!any(e.normal>1.e-7))continue;
            float3 entry=center+radius*(e.metal*axis-e.color.x*sun);
            float3 leave=center+radius*(e.color.y*axis-e.color.z*sun);
            float3 v=leave-p;
            float dist=length(v);
            if(dist<=.0015)continue;
            v/=dist;
            float cosine=dot(n,v);
            if(cosine<=0)continue;
            if(blocked(p,v,dist-.001))continue;
            if(blocked(entry+.001*sun,sun,100000.))continue;
            flux+=e.normal*cosine;
        }
    }
    return flux;
}
[numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if(tid.x>=width || tid.y>=height) return;
    uint i=tid.x+width*tid.y;
    uint state=(i+1u)*2654435761u ^ (sampleIndex+47u)*2246822519u;
    float dx=random(state);
    float dy=random(state);
    float2 uv=(2.*(float2(tid.xy)+float2(dx,dy))-float2(width,height))*spread/height;
    float3 d=normalize(forward+right*uv.x-up*uv.y);
    float3 p=eye, energy=1, result=0;
    uint layers=0,interfaces=0,bounce=0;
    float media[4]={1,1,1,1};
    [loop] for(uint b=0;b<=depth+16;b++) {
        RayDesc ray={p,0.0005,d,100000.};
        RayQuery<RAY_FLAG_FORCE_OPAQUE> hit;
        hit.TraceRayInline(scene,0,255,ray);
        while(hit.Proceed()){}
        if(hit.CommittedStatus()!=COMMITTED_TRIANGLE_HIT){ result+=energy*sky; break; }
        uint localFace=hit.CommittedPrimitiveIndex();
        uint faceBase=hit.CommittedInstanceID();
        Surface f=faces[faceBase+localFace];
        if(faceBase!=0){
            uint3 t=actorT[localFace];
            float3 a=actorV[t.x];
            f.normal=normalize(cross(actorV[t.y]-a,actorV[t.z]-a));
        }
        float3 n=dot(f.normal,d)>0 ? -f.normal : f.normal;
        if(f.ior>0){
            if(++interfaces>16)break;
            bool entering=dot(d,f.normal)<0;
            float outside=layers>0?media[layers-1]:1.;
            float from=(!entering && layers==0)?f.ior:outside;
            float into=entering?f.ior:(layers>1?media[layers-2]:1.);
            float eta=from/into;
            float c=saturate(-dot(n,d));
            float k=1.-eta*eta*(1.-c*c);
            float R0=(from-into)/(from+into);
            float fr=R0*R0+(1.-R0*R0)*pow(1.-c,5.);
            float3 contact=p+d*hit.CommittedRayT();
            if(k<=0 || random(state)<fr){
                d=reflect(d,n);
                p=contact+.0003*n;
            }else{
                if(entering){
                    if(layers==4)break;
                    media[layers++]=f.ior;
                }else if(layers>0){layers--;}
                d=normalize(eta*d+(eta*c-sqrt(k))*n);
                p=contact-.0003*n;
                energy*=sqrt(saturate(f.color));
            }
            continue;
        }
        p+=d*hit.CommittedRayT()+.001*n;
        result+=energy*f.emission;
        float nl=dot(n,sun);
        if(nl>0) {
            RayDesc shadow={p,.0005,sun,100000.};
            float3 visibility=1;
            [loop] for(uint pass=0;pass<=16;pass++){
                RayQuery<RAY_FLAG_FORCE_OPAQUE> obstruction;
                obstruction.TraceRayInline(scene,0,255,shadow);
                while(obstruction.Proceed()){}
                if(obstruction.CommittedStatus()==COMMITTED_NOTHING){
                    result+=energy*visibility*f.color*(1-f.metal)*solar*(nl/3.14159265);
                    break;
                }
                Surface pane=faces[obstruction.CommittedInstanceID()+obstruction.CommittedPrimitiveIndex()];
                if(pane.ior<=0 || pane.rough<0)break;
                float r=(pane.ior-1)/(pane.ior+1);
                visibility*=(1-r*r)*sqrt(saturate(pane.color));
                shadow.Origin+=sun*(obstruction.CommittedRayT()+.0003);
            }
        }
        if(gridCount>0)
            result+=energy*focusAt(p,n)*f.color*(1-f.metal)*solar/3.14159265;
        if(bounce++==depth)break;
        float z=random(state)*2-1;
        float a=6.2831853*random(state);
        float3 jitter=float3(float2(cos(a),sin(a))*sqrt(saturate(1-z*z)),z);
        d=normalize(random(state)<f.metal ? reflect(d,n)+jitter*f.rough*f.rough : n+jitter);
        energy*=f.color;
        if(dot(n,d)<=0 || !any(energy)) break;
    }
    if(sampleIndex>0)result=lerp(history[i].rgb,result,1./(sampleIndex+1.));
    history[i]=float4(result,1);
    float3 rgb=max(result,0);
    uint3 bytes=uint3(255.*pow(rgb/(1.+rgb),1./2.2)+.5);
    pixels[i]=bytes.x | (bytes.y<<8) | (bytes.z<<16) | 0xff000000u;
}
