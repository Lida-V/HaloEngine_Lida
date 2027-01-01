// Copyright (c) 2026 Lida
// Fixed-step player. Arrays are C-contiguous doubles. See halo/move/live_pose.py.
namespace {
V direction(V a){return a*(1/(len(a)+1e-12));}
V cross3(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
V rotationLog(M3 R){
  auto m=R.m;
  V v={.5*(m[7]-m[5]),.5*(m[2]-m[6]),.5*(m[3]-m[1])};
  double s=len(v), c=(m[0]+m[4]+m[8]-1)*.5, a=atan2(s,c);
  if(c<-.9999){
    int i=m[4]>m[0]?1:0;
    if(m[8]>m[4*i])i=2;
    m[4*i]+=1;
    return direction({m[i]*.5,m[i+3]*.5,m[i+6]*.5})*a;
  }
  return s>1e-7?v*(a/s):v;
}
}
API void hl_place(int n,const int* links,const V* offset,const M3* D,V* P){
  for(int i=0;i<n;i++){
    int p=links[2*i+1];
    P[links[2*i]]=P[p]+D[p]*offset[i];
  }
}
// Pack world-space chain anchors, body capsules and leg influence for both solver samples.
API void hl_swing(int F,const int* ids,const V* axes,const V* ends,const M3* D,const V* P,
                  V* A,V* B,V* root,M3* drive){
  int N=ids[0], C=ids[1];
  const int* cap=ids+5;
  const int* bones=cap+C;
  for(int f=0;f<F;f++){
    for(int i=0;i<C;i++){
      int j=F*cap[i]+f;
      A[f*C+i]=P[j]+D[j]*ends[i*2];
      B[f*C+i]=P[j]+D[j]*ends[i*2+1];
    }
    M3 hip=D[F*ids[2]+f];
    V delta[2], log[2];
    for(int k=0;k<2;k++){
      V v=(trans3(hip)*D[F*ids[3+k]+f])*axes[k];
      delta[k]=v-axes[k];
      log[k]=rotationLog(between(axes[k],v));
    }
    for(int i=0;i<N;i++){
      int j=i*F+f;
      root[j]=P[F*bones[2*i]+f];
      V dir=axes[i+2];
      if(!dir.z){drive[j]=D[F*bones[2*i+1]+f];continue;}
      double w[2];
      for(int k=0;k<2;k++){
        double push=dir.x*delta[k].x+dir.y*delta[k].y;
        w[k]=(.70+.24*ss(.30,.75,push))*ss(-.55,.35,k?-dir.y:dir.y)*ss(.02,.40,push);
      }
      double mid=1-.28*(1-ss(0,.45,fabs(dir.y)))*std::min(1.,2*std::min(w[0],w[1])/std::max({w[0],w[1],1e-9}));
      V v=(log[0]*w[0]+log[1]*w[1])*std::min(1.,.94*mid/std::max(w[0]+w[1],1e-9));
      drive[j]=hip*rot_axis(v,len(v));
    }
  }
}
// Same 5x5 maximum as clearance._angle. Visit only cells queried by the arm.
API double hl_clear(int n,const V* cloth,int m,const V* arm,double sign,double scale){
  struct Sample {int x,y;double angle;};
  std::vector<Sample> bins;
  double cell=.012*scale;
  auto sample=[&](V v){return Sample{int(floor(v.x/cell)),int(floor(hypot(v.y,v.z)/cell)),atan2(sign*v.y,-v.z)};};
  for(int i=0;i<n;i++)if(cloth[i].z<-.10*scale)bins.push_back(sample(cloth[i]));
  bool touch=false;
  double need=0;
  for(int i=0;i<m;i++){
    V v=arm[i];
    if(v.z>=-.10*scale)continue;
    auto p=sample(v);
    if(p.angle<=-28*PI_D/180)continue;
    double limit=-DBL_MAX;
    for(auto q:bins)if(abs(q.x-p.x)<=2 && abs(q.y-p.y)<=2)limit=std::max(limit,q.angle);
    if(limit==-DBL_MAX)continue;
    double r=hypot(v.y,v.z);
    touch|=abs(limit-p.angle)*r<2*cell;
    need=std::max(need,limit-p.angle+.005*scale/r);
  }
  return touch?need:0.;
}

// Ground support, including turns. state = point, anchor.xy, shift.xy.
API int hl_ground(int N,int pelvis,const int* ids,const double* lengths,const V* soles,
                const double* root,double scale,double dt,double* state,M3* D,V* P,
                  const double* steps,const M3* idle,double half){
  V goal[2];
  double drop=0;
  bool adjusted=false;
  for(int i=0;i<2;i++){
    auto q=ids+6*i;
    int u=q[0], f=q[2], t=q[3], count=q[4], tip=q[5];
    double* s=state+5*i;
    auto point=[&](int j){return D[f]*soles[2*j]+D[t]*soles[2*j+1];};
    V g=P[f];
    double reach=lengths[2*i]+lengths[2*i+1];
    if(steps){
      // Turning in place: roll around the foot's own forward axis.
      const double* step=steps+23*i;
      double x=step[0]-root[3],y=step[1]-root[7],blend=step[4];
      g.x=(root[0]*x+root[4]*y)/(scale*scale);
      g.y=(root[1]*x+root[5]*y)/(scale*scale);
      M3 R=rot_axis({0,0,1},step[2]*PI_D/180);
      D[f]=R*idle[f];D[t]=R*idle[t];
      double lo=DBL_MAX,hi=-DBL_MAX;
      for(int k=0;k<count;k++){
        double u=tmul(point(k),R).x;
        lo=std::min(lo,u);hi=std::max(hi,u);
      }
      V back{0,0,DBL_MAX},front=back;
      for(int k=0;k<count;k++){
        V v=tmul(point(k),R);
        V& best=v.x<lo+(hi-lo)*.33?back:front;
        if(v.z<best.z)best=v;
      }
      V diff=front-back;
      double w=clip((.018-fabs(diff.z)*scale)/.010,0.,1.);
      if(back.z<DBL_MAX && front.z<DBL_MAX && diff.x>half && w>0){
        M3 Q=R*between({-diff.z*w,0,diff.x},{0,0,1})*trans3(R);
        D[f]=Q*D[f];D[t]=Q*D[t];
      }
      if(blend<1){
        for(int k=0;k<2;k++){
          auto old=mat(step+5+9*k);
          auto& cur=D[k?t:f];
          V v=rotationLog(trans3(old)*cur)*blend;
          cur=old*rot_axis(v,len(v));
        }
      }
      double low=DBL_MAX;
      for(int k=0;k<count;k++)low=std::min(low,point(k).z);
      double lift=step[3]/scale;
      g.z=lift-low+(blend<1?lift:lift-low)*1e-12;
      s[0]=-1;s[3]=s[4]=0;
      if(!step[3]){
        V v=g+point(tip);
        s[0]=tip;
        s[1]=root[3]+root[0]*v.x+root[1]*v.y;
        s[2]=root[7]+root[4]*v.x+root[5]*v.y;
      }
      adjusted=true;
    }else{
      int j=0;
      double low=point(0).z;
      for(int k=1;k<count;k++){
        double z=point(k).z;
        if(z<low){j=k;low=z;}
      }
      double gap=std::max(0.,g.z+low)*scale;
      int pin=int(s[0]);
      bool nearTip=(point(tip).z-low)*scale<=.005;
      if(pin>=0 && (gap>.014 || (point(pin).z-low)*scale>.008 || (nearTip && pin!=tip)))pin=-1;
      if(pin<0 && gap<=.006){
        pin=nearTip?tip:j;
        V p=g+point(pin)+V{s[3],s[4],0};
        s[1]=root[3]+root[0]*p.x+root[1]*p.y;
        s[2]=root[7]+root[4]*p.x+root[5]*p.y;
      }
      if(pin>=0){
        V v=point(pin);
        double x=s[1]-root[3],y=s[2]-root[7];
        double dx=(root[0]*x+root[4]*y)/(scale*scale)-g.x-v.x;
        double dy=(root[1]*x+root[5]*y)/(scale*scale)-g.y-v.y;
        if(hypot(dx,dy)>.42*reach || hypot(g.x+dx,g.y+dy)>.68*reach)pin=-1;
        else{s[3]=dx;s[4]=dy;}
      }
      if(pin<0){double k=std::max(0.,1.-dt/.035);s[3]*=k;s[4]*=k;}
      s[0]=pin;
      adjusted|=hypot(s[3],s[4])>1e-7;
      g.x+=s[3];g.y+=s[4];
    }
    goal[i]=g;
    V d=P[u]-g;
    double lim=.9998*reach;
    drop=std::max(drop,d.z-sqrt(std::max(0.,lim*lim-d.x*d.x-d.y*d.y)));
    soles+=2*count;
  }
  if(!adjusted)return 0;
  for(int i=0;i<N;i++)P[i].z-=drop;
  for(int i=0;i<2;i++){
    auto q=ids+6*i;
    int u=q[0],k=q[1],f=q[2];
    double a=lengths[2*i],b=lengths[2*i+1];
    V axis=goal[i]-P[u],e=direction(axis),old=P[k]-P[u],dir=direction(P[f]-P[u]);
    double l=clip(len(axis),fabs(a-b)+1e-7,a+b-1e-7);
    V bend=old-dir*dot(old,dir);
    V pole=bend+(D[pelvis]*V{1,0,0})*std::max(0.,.035*a-len(bend));
    pole=direction(pole-e*dot(pole,e));
    double x=(a*a-b*b+l*l)/(2*l);
    V thigh=e*x+pole*sqrt(std::max(0.,a*a-x*x));
    D[u]=between(old,thigh)*D[u];
    D[k]=between(P[f]-P[k],e*l-thigh)*D[k];
  }
  return 1;
}

// BodyRig.helpers. Knees use the polar factor of the mean of the two rotations.
// A near singular mean is left to the original SVD.
API int hl_helpers(M3* D,const int* ids,const V* axes){
  M3 knees[2];
  for(int i=0;i<2;i++){
    auto p=ids+3*i;
    auto a=D[p[0]],b=D[p[1]];
    M3 rel=trans3(a)*b;
    if(rel.m[0]+rel.m[4]+rel.m[8]<-.9997)return 0;
    V v=rotationLog(rel);
    knees[i]=a*rot_axis(v,.5*len(v));
  }
  for(int i=0;i<2;i++)D[ids[3*i+2]]=knees[i];
  if(!axes)return 1;
  for(int i=0;i<6;i++){
    auto p=ids+6+4*i;
    M3 A=D[p[0]], R=trans3(A)*D[p[1]];
    V a=axes[i], x=unit(cross3(a,fabs(a.x)<.8?V{1,0,0}:V{0,1,0}));
    M3 S=between(a,R*a);
    V v=trans3(S)*(R*x);
    double t=atan2(dot(v,cross3(a,x)),dot(v,x));
    if(i%3==2){
      D[p[2]]=A*rot_axis(a,t*.36);
      D[p[3]]=A*rot_axis(a,t*.72);
    }else{
      D[p[2]]=A*S;
      D[p[3]]=A*S*rot_axis(a,t*.5);
    }
  }
  return 1;
}
