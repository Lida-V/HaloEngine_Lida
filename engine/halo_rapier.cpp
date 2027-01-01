// EI03〜05 公式のCヘッダを境界にし、姿勢はwxyz、世界はZ上のまま渡す。
#define RAPIER_DIM3
#define RAPIER_F64
#include "rapier.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct Scene {
    R3World* world = nullptr;
    std::vector<R3RigidBodyHandle> bodies;
    std::vector<size_t> ids;
    ~Scene() { if(world) r3FreeWorld(world); }
};
static R3Vector vec(const double* p) { return {p[0],p[1],p[2]}; }
static void write3(double* p, R3Vector v) { p[0]=v.x; p[1]=v.y; p[2]=v.z; }

API const char* ei_version(){
    if(r3CheckAbi(R3_ABI_VERSION,3,sizeof(double),sizeof(R3Vector),sizeof(R3Pose),R3_ABI_FEATURES)
       || !r3BuildFeatures().enhanced_determinism) return nullptr;
    return r3Version();
}
API const char* ei_error() { return r3LastError(); }
API void ei_free(Scene* s) { delete s; }
API Scene* ei_new(double* gravity, int substeps) {
    Scene* s = new Scene;
    s->world = r3NewWorld();
    if(!s->world) { delete s; return nullptr; }
    auto ip=r3DefaultIntegrationParameters();
    ip.dt=1.0/120;
    ip.maxCcdSubsteps=substeps;
    ip.normalizedAllowedLinearError=0.0001;
    if(r3SetGravity(s->world,vec(gravity)) || r3SetIntegrationParameters(s->world,&ip)) {
        delete s; return nullptr;
    }
    return s;
}
// EI16 並列版でもワールドごとにワーカー数を固定し、PC全体を占有しない。
API int ei_workers(Scene* s, int requested) {
    if (requested < 0 || requested > 32) return -1;
    if (!r3BuildFeatures().parallel) return requested <= 1 ? 1 : -1;
    if (r3SetNumThreads(s->world, requested ? requested : 4)) return -1;
    return static_cast<int>(r3NumThreads(s->world));
}
API int ei_add(Scene* s, int kind, const double* p, bool ccd, bool sleep,
               const R3Vector* v, size_t nv, const R3Triangle* f, size_t nf) {
    auto b=p[16]>0 ? r3DynamicRigidBodyDesc():r3FixedRigidBodyDesc();
    b.position.translation=vec(p);
    b.position.rotation={p[4],p[5],p[6],p[3]};
    b.linvel=vec(p+7); b.angvel=vec(p+10);
    b.ccdEnabled=ccd && p[16]>0; b.canSleep=sleep;
    b.allowFastRotation=ccd;
    b.linearDamping=p[19]; b.angularDamping=p[20]; b.gravityScale=p[21];
    auto c=kind==0 ? r3BallColliderDesc(p[13]):
           kind==1 ? r3CuboidColliderDesc(vec(p+13)):
           kind==2 ? r3HalfspaceColliderDesc(vec(p+13)):r3BallColliderDesc(1);
    if(r3LastStatus()) return -1;
    if(kind==3 && r3ShapeDesc_SetTrimesh(&c.shape,{v,nv},{f,nf},0)) return -1;
    if(p[16]>0){ c.massMode=R3_MASS_TOTAL; c.mass=p[16]; }
    c.restitution=p[17]; c.friction=p[18];
    c.restitutionCombineRule=R3_COMBINE_MAX;
    c.frictionCombineRule=R3_COMBINE_GEOMETRIC_MEAN;
    auto body=r3InsertRigidBody(s->world,&b);
    if(r3LastStatus()) return -1;
    auto collider=r3InsertCollider(body,&c);
    if(r3LastStatus()) return -1;
    if(collider.index>=s->ids.size()) s->ids.resize(collider.index+1);
    s->ids[collider.index]=s->bodies.size();
    s->bodies.push_back(body);
    return 0;
}
API int ei_link(Scene* s, size_t i, size_t j, double* a, double* b){
    if(i>=s->bodies.size() || j>=s->bodies.size() || i==j) return -1;
    auto desc=r3SphericalJointDesc();
    if(r3JointDesc_SetLocalAnchor1(&desc,vec(a)) || r3JointDesc_SetLocalAnchor2(&desc,vec(b))
        || r3JointDesc_SetContactsEnabled(&desc,0)) return -1;
    r3InsertImpulseJoint(s->bodies[i],s->bodies[j],&desc);
    return r3LastStatus();
}
API int ei_divide(Scene* s, int n) {
    auto ip=r3IntegrationParameters(s->world);
    ip.dt=1.0/(120*n);
    return r3SetIntegrationParameters(s->world,&ip);
}
API int ei_step(Scene* s, double* out, size_t count) {
    if(count!=s->bodies.size() || r3Step(s->world,nullptr,nullptr)) return -1;
    for(auto h:s->bodies) {
        auto pose=r3RigidBody_Position(h);
        auto q=pose.rotation;
        write3(out,pose.translation);
        out[3]=q.w; out[4]=q.x; out[5]=q.y; out[6]=q.z;
        write3(out+7,r3RigidBody_Linvel(h)); write3(out+10,r3RigidBody_Angvel(h));
        out[13]=r3RigidBody_IsSleeping(h);
        out+=14;
    }
    return r3LastStatus();
}
// 各組の最大力積の接触点と、組全体の力積を別に返す。
extern "C" int halo_contact_rows_v1(const R3World*, const size_t*, size_t, double*, size_t);
API int ei_contacts(Scene* s, double* out, size_t capacity) {
    return halo_contact_rows_v1(s->world, s->ids.data(), s->ids.size(), out, capacity);
}

// Update velocities after an input, before stepping. The last bodies are boundaries.
API int ei_velocities(Scene* s,const double* rows,size_t n) {
    if(!s || !rows || n>s->bodies.size())return -1;
    for(size_t i=0;i<n;i++,rows+=6) {
        if(r3RigidBody_SetLinvel(s->bodies[i],vec(rows),true) ||
           r3RigidBody_SetAngvel(s->bodies[i],vec(rows+3),true))return -1;
    }
    return 0;
}
#include "ei_boxes.h"
#include "ei_box_preview.h"
