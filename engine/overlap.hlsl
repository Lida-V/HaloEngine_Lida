// Copyright (c) 2026 Lida
// 布の重なりを解く GPU の計算（halo/overlap/solver.py が halo_overlap.dll へ渡す）。XPBD ＋ 自己交差。1刻みの手順：
//   Predict → 升目へ面・辺・体の面を入れる → 近い組を集める → 伸び（色ごと）→ 押し離しと摩擦 → 体・床 → Cut（仕切りの面の手前で移動を切る）→ Finish
// 移動を仕切りの面で切る考え方は Divide and Truncate（Newton・NeDO の公開実装、どちらも Apache-2.0）による。式と実装はここで書き直した。
// 始めの形に交差が無く、組の数があふれなければ、点が仕切りを越えないので布どうしは交差しない。
cbuffer A:register(b0){uint n,first,count,nT; uint nE,nB,nG,maxPair; float h,mu,muB,floorZ; float thick,range,offBody,rangeB; float cellT,cellE,cellB,gam; float damp,grab,lowGap,halfE; float halfB,grabMax,gravity,give;}
cbuffer B:register(b1){uint frame0,frame1,gframe0,gframe1; float al0,al1,gal,time; uint seek,nBV; float carry,snap; }      // 体の動きの前後のコマと割合（刻みの始め・終わり）
struct Edge{uint a,b;float l,c;}; struct Pair{uint4 v;float4 c;float3 n;float d;};           // d<0 は辺どうし。c は「相手の点 − 自分の点」の係数
StructuredBuffer<Edge> E:register(t0); StructuredBuffer<uint3> CT:register(t1); StructuredBuffer<uint2> CE:register(t2); StructuredBuffer<float3> BV:register(t3); StructuredBuffer<uint3> BT_:register(t4); StructuredBuffer<float4> R:register(t5);      // R は休止形と、点ごとの摩擦

StructuredBuffer<uint> GI:register(t6); StructuredBuffer<float3> GP:register(t7); StructuredBuffer<float2> GR:register(t8);      // 放す時刻, 引く強さ
 StructuredBuffer<float3> BN:register(t10); StructuredBuffer<float3> CU:register(t11); StructuredBuffer<uint> BNb:register(t9);      // 体の面ごとの、点を共有する面 16 個
RWStructuredBuffer<float4> X:register(u0); RWStructuredBuffer<float4> P:register(u1); RWStructuredBuffer<float4> V:register(u2); RWStructuredBuffer<uint> Head:register(u3); RWStructuredBuffer<uint> Next:register(u4); RWStructuredBuffer<Pair> Q:register(u5); RWStructuredBuffer<int> Acc:register(u6); RWStructuredBuffer<uint> Cut_:register(u7);
#define H 32768u
#define NONE 0xffffffffu
uint3 BT(uint t){ return BT_[t]&0x3fffffffu; }      // 体の面の点。上の2ビットは縁の印：31＝次の点までの辺が縁、30＝点が縁
#define FX 16777216.0
#define ONE 1048576u
#define LIST 65536u      // 升目の列をたどる上限（壊れた時の歯止め）。途中で打ち切ると、入った順で結果が変わる
uint slot(int3 c){ return ((uint)(c.x*73856093)^(uint)(c.y*19349663)^(uint)(c.z*83492791))&(H-1); }
int3 cell(float3 p,float s){ return (int3)floor(p/s); }
uint cnt(){ return n+nBV+nB; }                                                                 // Next の後ろ：[組の数][間接の3つ]
float3 bodyAt(uint i,float a0){ return lerp(BV[frame0+i],BV[frame1+i],a0); }
float3 edgP(uint t){ uint2 q=CE[t]; return (P[q.x].xyz+P[q.y].xyz)*.5; }
float3 bodP(uint t){ uint3 q=BT(t); return (bodyAt(q.x,al1)+bodyAt(q.y,al1)+bodyAt(q.z,al1))/3; }

[numthreads(64,1,1)] void Predict(uint3 i:SV_DispatchThreadID){ if(i.x>=n)return; float4 x=X[i.x]; float3 v=V[i.x].xyz; v.z-=gravity*h; v*=damp; P[i.x]=x; X[i.x]=float4(x.xyz+v*h,x.w); Cut_[i.x]=ONE; }
[numthreads(256,1,1)] void Clear(uint3 i:SV_DispatchThreadID){ if(i.x<3*H)Head[i.x]=NONE; if(i.x==0)Next[cnt()]=0; }
void put(uint k,uint id,int3 c){ uint o; InterlockedExchange(Head[k*H+slot(c)],id,o); Next[id]=o; }
[numthreads(64,1,1)] void PutT(uint3 i:SV_DispatchThreadID){ if(i.x<n)put(0,i.x,cell(P[i.x].xyz,cellT)); }
// 辺は升目の順に並べ直して、続けて読む。Num[升目]＝数、Beg＝区切り 256 個ごとの中の始まり、Top＝区切りの始まり。升目の番号は x の向きに続くので、横の1列を1回で読める
struct Ent{float3 p;uint a;float3 q;uint b;float l;uint id;};
RWStructuredBuffer<uint> Num:register(u8); RWStructuredBuffer<uint> Beg:register(u9); RWStructuredBuffer<Ent> Ed:register(u10);
#define TOP(k) Beg[H+(k)]
uint row(int y,int z){ return (((uint)(y*73856093)^(uint)(z*19349663))*2654435761u>>8)%(H-258); }
uint col(int x){ return (uint)clamp(x+128,0,255); }
uint eslot(float3 m){ int3 c=cell(m,cellE); return row(c.y,c.z)+col(c.x); }
uint begin(uint k){ return Beg[k]+TOP(k>>8); }
[numthreads(64,1,1)] void CountE(uint3 i:SV_DispatchThreadID){ if(i.x<nE)InterlockedAdd(Num[eslot(edgP(i.x))],1); }
groupshared uint gs[256];
void scan(uint i){ for(uint b=1;b<256;b<<=1){ GroupMemoryBarrierWithGroupSync(); if(i&b)gs[i]+=gs[(i&~(b-1))-1]; } GroupMemoryBarrierWithGroupSync(); }
[numthreads(256,1,1)] void ScanA(uint3 g:SV_GroupID,uint i:SV_GroupIndex){ uint v=Num[g.x*256+i]; gs[i]=v; scan(i); Beg[g.x*256+i]=gs[i]-v; if(i==255)TOP(g.x)=gs[255]; }
[numthreads(256,1,1)] void ScanB(uint i:SV_GroupIndex){ uint v=i<H/256?TOP(i):0; gs[i]=v; scan(i); if(i<H/256)TOP(i)=gs[i]-v; }
[numthreads(64,1,1)] void SortE(uint3 i:SV_DispatchThreadID){ if(i.x>=nE)return; uint2 q=CE[i.x]; uint k=eslot(edgP(i.x)),o; InterlockedAdd(Num[k],0xffffffffu,o); Ent e; e.p=P[q.x].xyz; e.q=P[q.y].xyz; e.a=q.x; e.b=q.y; e.l=length(e.p-e.q); e.id=i.x; Ed[begin(k)+o-1]=e; }      // 数は 0 へ戻るので、消す段は要らない
[numthreads(64,1,1)] void PutB(uint3 i:SV_DispatchThreadID){ if(i.x<nB)put(2,n+nBV+i.x,cell(bodP(i.x),cellB)); }

float3 baryTri(float3 p,float3 a,float3 b,float3 c){      // 三角の上のいちばん近い点の割合
 float3 ab=b-a,ac=c-a,ap=p-a; float d1=dot(ab,ap),d2=dot(ac,ap); if(d1<=0&&d2<=0)return float3(1,0,0); float3 bp=p-b; float d3=dot(ab,bp),d4=dot(ac,bp); if(d3>=0&&d4<=d3)return float3(0,1,0);
 float vc=d1*d4-d3*d2; if(vc<=0&&d1>=0&&d3<=0){float v=d1/(d1-d3);return float3(1-v,v,0);} float3 cp=p-c; float d5=dot(ab,cp),d6=dot(ac,cp); if(d6>=0&&d5<=d6)return float3(0,0,1);
 float vb=d5*d2-d1*d6; if(vb<=0&&d2>=0&&d6<=0){float w=d2/(d2-d6);return float3(1-w,0,w);} float va=d3*d6-d5*d4; if(va<=0&&d4-d3>=0&&d5-d6>=0){float w=(d4-d3)/((d4-d3)+(d5-d6));return float3(0,1-w,w);}
 float q=1/(va+vb+vc); return float3(1-(vb+vc)*q,vb*q,vc*q); }
float2 segseg(float3 p1,float3 q1,float3 p2,float3 q2){ float3 d1=q1-p1,d2=q2-p2,r=p1-p2; float a=max(dot(d1,d1),1e-14),e=max(dot(d2,d2),1e-14),f=dot(d2,r),c=dot(d1,r),b=dot(d1,d2),de=a*e-b*b; float s=de>1e-6*a*e?saturate((b*f-c*e)/de):.5; float t=(b*s+f)/e; if(t<0){t=0;s=saturate(-c/a);}else if(t>1){t=1;s=saturate((b-c)/a);} return float2(s,t); }
void add(uint4 v,float4 c,float3 d,float l,bool ee){ if(X[v.x].w+X[v.y].w+X[v.z].w+X[v.w].w<=0)return; if(min(min(V[v.x].w,V[v.y].w),min(V[v.z].w,V[v.w].w))<-5)return; uint k; InterlockedAdd(Next[cnt()],1,k); if(k>=maxPair){ [unroll]for(uint j=0;j<4;j++)InterlockedMin(Cut_[v[j]],0u); return; }      // あふれたら、その点は動かさない
 Pair q; q.v=v; q.c=c; q.n=d/max(l,1e-9); q.d=ee?-l:l; Q[k]=q; }
// 面ごとに、面の箱を range だけ広げた中の点を探す。升目の名前が重なって同じ組が2度入っても、押す量は平均するので害はない
[numthreads(64,1,1)] void NearT(uint3 i:SV_DispatchThreadID){ if(i.x>=nT)return; uint3 q=CT[i.x]; float3 a=P[q.x].xyz,b=P[q.y].xyz,e=P[q.z].xyz,lo=min(a,min(b,e))-range,hi=max(a,max(b,e))+range; int3 c0=cell(lo,cellT),c1=min(cell(hi,cellT),c0+7); for(int z=c0.z;z<=c1.z;z++)for(int y=c0.y;y<=c1.y;y++)for(int x=c0.x;x<=c1.x;x++){ uint t=Head[slot(int3(x,y,z))]; for(uint g=0;t!=NONE&&g<LIST;g++){ float3 p=P[t].xyz; if(all(p>=lo)&&all(p<=hi)&&all(q!=t)){ float3 w=baryTri(p,a,b,e),d=a*w.x+b*w.y+e*w.z-p; float l=length(d); if(l<range)add(uint4(t,q),float4(-1,w),d,l,false); } t=Next[t]; } } }
// 長い方の辺が、自分より短い辺だけを探す。相手の半分の長さは自分の半分以下なので、短い辺は狭い所だけを見ればよい
[numthreads(64,1,1)] void NearE(uint3 i:SV_DispatchThreadID){ if(i.x>=nE)return; Ent m=Ed[i.x]; float3 lo=min(m.p,m.q)-range,hi=max(m.p,m.q)+range; float r=m.l*.5; int3 c0=cell(lo-r,cellE),c1=cell(hi+r,cellE); for(int z=c0.z;z<=c1.z;z++)for(int y=c0.y;y<=c1.y;y++){ uint w=row(y,z),e=begin(w+col(c1.x)+1); for(uint k=begin(w+col(c0.x));k<e;k++){ Ent o=Ed[k]; if(o.l>m.l||(o.l==m.l&&o.id>=m.id)||any(max(o.p,o.q)<lo)||any(min(o.p,o.q)>hi)||o.a==m.a||o.a==m.b||o.b==m.a||o.b==m.b)continue; float2 t=segseg(m.p,m.q,o.p,o.q); float3 d=lerp(o.p,o.q,t.y)-lerp(m.p,m.q,t.x); float l=length(d); if(l<range)add(uint4(m.a,m.b,o.a,o.b),float4(t.x-1,-t.x,1-t.y,t.y),d,l,true); } } }
[numthreads(1,1,1)] void Args(uint3 i:SV_DispatchThreadID){ uint k=min(Next[cnt()],maxPair); Next[cnt()+1]=(k+63)/64; Next[cnt()+2]=1; Next[cnt()+3]=1; }

[numthreads(64,1,1)] void Grab(uint3 i:SV_DispatchThreadID){ if(i.x>=nG||time>=GR[i.x].x)return; uint k=GI[i.x]; float4 x=X[k]; float3 t=lerp(GP[gframe0+i.x],GP[gframe1+i.x],gal); if(snap>0&&x.w>0){ float far=length(t-P[k].xyz); if(V[k].w>-5&&far>snap)V[k].w-=10; else if(V[k].w<-5&&far<.002)V[k].w+=10; }      // 目標から大きく離れた点は、突き抜けて引っ掛かったとみなし、戻るまで仕切りと体の当たりを外す（V.w に -10 の印）
 float3 m=(t-x.xyz)*GR[i.x].y; float l=length(m); X[k]=float4(x.xyz+m*min(1,grabMax/max(l,1e-9)),x.w); }
[numthreads(64,1,1)] void Stretch(uint3 i:SV_DispatchThreadID){ if(i.x>=count)return; Edge e=E[first+i.x]; float4 a=X[e.a],b=X[e.b]; float3 d=a.xyz-b.xyz; float L=max(length(d),1e-9),L_=e.l,w=a.w+b.w; if(w<=0)return; if(e.c==0)L_=clamp(L,e.l*(1-give),e.l*(1+give)); d*=(L-L_)/(w+e.c/(h*h))/L; X[e.a]=float4(a.xyz-d*a.w,a.w); X[e.b]=float4(b.xyz+d*b.w,b.w); }
[numthreads(64,1,1)] void Push(uint3 i:SV_DispatchThreadID){ if(i.x>=min(Next[cnt()],maxPair))return; Pair q=Q[i.x]; float3 g=0,m=0,r=0; float w=0; float4 iw; uint j; [unroll]for(j=0;j<4;j++){ float4 x=X[q.v[j]]; iw[j]=x.w; g+=q.c[j]*x.xyz; m+=q.c[j]*(x.xyz-P[q.v[j]].xyz); r+=q.c[j]*R[q.v[j]].xyz; w+=q.c[j]*q.c[j]*x.w; }
 float want=min(thick,.9*length(r)),pen=want-dot(q.n,g); if(pen<=0||w<=0)return; float3 t=m-q.n*dot(m,q.n); float tl=length(t); t*=min(1,max(mu,.25*(R[q.v.x].w+R[q.v.y].w+R[q.v.z].w+R[q.v.w].w))*pen/max(tl,1e-9)); float3 f=(q.n*pen-t)/w;
 [unroll]for(j=0;j<4;j++){ int3 a=(int3)round(f*q.c[j]*iw[j]*FX); uint k=q.v[j]*4; InterlockedAdd(Acc[k],a.x); InterlockedAdd(Acc[k+1],a.y); InterlockedAdd(Acc[k+2],a.z); InterlockedAdd(Acc[k+3],1); } }
// 同じ距離なら、直前まで当たっていた面 old、次に番号の小さい面。升目へ入る順は毎回違うので、先に見つけた方を選ぶと、解くたびに結果が変わる
void near(float3 x,uint t,uint old,inout float best,inout float3 bw,inout uint bt){ uint3 q=BT(t); float3 a=bodyAt(q.x,al1),b=bodyAt(q.y,al1),e=bodyAt(q.z,al1),u=baryTri(x,a,b,e); float l=length(a*u.x+b*u.y+e*u.z-x); if(l<best||(l==best&&bt!=old&&(t==old||t<bt))){best=l;bw=u;bt=t;} }
// 体のいちばん近い所 w が、体の面の縁（切り口・下着の裾など、隣の面が無い辺や点）に乗っているか
bool rim(uint t,float3 w){ uint3 e=BT_[t]>>31,p=(BT_[t]>>30)&1; bool3 z=w<=1e-6; if(z.x&&z.y)return p.z; if(z.y&&z.z)return p.x; if(z.z&&z.x)return p.y; return z.z?e.x:z.x?e.y:z.y?e.z:false; }
// 足した分を平均して動かし、続けて体と床へ当てる
[numthreads(64,1,1)] void Body(uint3 i:SV_DispatchThreadID){ if(i.x>=n)return; float4 x=X[i.x]; float3 p=P[i.x].xyz; uint k=i.x*4; int c=Acc[k+3]; if(c>0){ x.xyz+=float3(Acc[k],Acc[k+1],Acc[k+2])/FX/c*1.6; Acc[k]=Acc[k+1]=Acc[k+2]=Acc[k+3]=0; }
 // 体のいちばん近い面。seek のときだけ全部を探し、間は前の面とそのまわりだけを見る（番号は Cut_ の後ろ半分に覚える）
 float best=1e9; float3 bw=0; uint bt=Cut_[n+i.x],old=bt;
 if(seek){ best=rangeB; bt=NONE; int3 c0=cell(x.xyz-rangeB-halfB,cellB),c1=min(cell(x.xyz+rangeB+halfB,cellB),c0+7); for(int z=c0.z;z<=c1.z;z++)for(int y=c0.y;y<=c1.y;y++)for(int w=c0.x;w<=c1.x;w++){ uint t=Head[2*H+slot(int3(w,y,z))]; for(uint g=0;t!=NONE&&g<LIST;g++){ near(x.xyz,t-n-nBV,old,best,bw,bt); t=Next[t]; } } }
 else if(bt!=NONE){ uint c=bt; near(x.xyz,c,old,best,bw,bt); [loop]for(uint hop=0;hop<3;hop++){ uint from=bt; for(uint g=0;g<16;g++){ uint t=BNb[from*16+g]; if(t==NONE)break; near(x.xyz,t,old,best,bw,bt); } if(bt==from)break; } }
 Cut_[n+i.x]=bt;
 if(bt!=NONE){ uint3 q=BT(bt); float3 a=bodyAt(q.x,al1),b=bodyAt(q.y,al1),e=bodyAt(q.z,al1),s=a*bw.x+b*bw.y+e*bw.z,N=normalize(lerp(BN[frame0+q.x],BN[frame1+q.x],al1)*bw.x+lerp(BN[frame0+q.y],BN[frame1+q.y],al1)*bw.y+lerp(BN[frame0+q.z],BN[frame1+q.z],al1)*bw.z),d=x.xyz-s;      // 縁や角でも内外を取り違えないよう、点の向きを混ぜて使う
  bool in_=dot(d,N)<0; float sd=in_?-best:best; if(sd<V[i.x].w&&!(in_&&rim(bt,bw))){      // 縁の外へ回り込んだ点は、面の裏側に見えても体の中ではない。押すと何 cm も飛ぶ
   float3 u=best>1e-5?d/sd:N; if(dot(u,N)<.2)u=N; float pen=V[i.x].w-sd; x.xyz+=u*pen; float3 mv=(x.xyz-p)-(s-(bodyAt(q.x,al0)*bw.x+bodyAt(q.y,al0)*bw.y+bodyAt(q.z,al0)*bw.z)); mv-=u*dot(mv,u); x.xyz-=mv*min(1,max(muB,R[i.x].w)*pen/max(length(mv),1e-9)); } }
 if(x.z<floorZ+thick){ float pen=floorZ+thick-x.z; x.z=floorZ+thick; float2 m=x.xy-p.xy; x.xy-=m*min(1,.5*pen/max(length(m),1e-9)); } X[i.x]=x; }
// 組ごとの仕切り：点 j が仕切りへ向かう量 go と、進んでよい量 can
void plane(Pair q,out float4 go,out float4 can){ uint na=q.d<0?2:1,j; float a=0,b=0,top=-1e9,low=1e9; float4 s0,s1; [unroll]for(j=0;j<4;j++){ float3 p=P[q.v[j]].xyz; s0[j]=dot(p,q.n); s1[j]=dot(X[q.v[j]].xyz-p,q.n); if(j<na){top=max(top,s0[j]);a=max(a,s1[j]);}else{low=min(low,s0[j]);b=max(b,-s1[j]);} }
 bool fa=X[q.v.x].w<=0,fb=X[q.v.w].w<=0; float part=clamp(a/max(a+b,1e-9),.1,.9); if(fa&&!fb)part=.98; if(fb&&!fa)part=.02; float mid=lerp(top,low,part);      // 近づいてくる側へ、すき間を多く分ける
 [unroll]for(j=0;j<4;j++){ float room=j<na?mid-s0[j]:s0[j]-mid; go[j]=j<na?s1[j]:-s1[j]; can[j]=max(min(gam*room,room-lowGap*.5),0); } }
// 仕切りへ向かう分だけを取り除く。横へ滑る動きは残る。最後の Cut は、取り残しを確実に止めるため
[numthreads(64,1,1)] void Slide(uint3 i:SV_DispatchThreadID){ if(i.x>=min(Next[cnt()],maxPair))return; Pair q=Q[i.x]; uint na=q.d<0?2:1; float4 go,can; plane(q,go,can); [unroll]for(uint j=0;j<4;j++){ float o=go[j]-can[j]*.98; if(o>0&&X[q.v[j]].w>0){ float w=min(o*1e4,8)+.01; float3 m=q.n*(j<na?-o:o)*w; uint k=q.v[j]*4; int3 a=(int3)round(m*FX); InterlockedAdd(Acc[k],a.x); InterlockedAdd(Acc[k+1],a.y); InterlockedAdd(Acc[k+2],a.z); InterlockedAdd(Acc[k+3],(int)round(w*4096)); } } }      // 大きく越えた組ほど重く数える
[numthreads(64,1,1)] void Move(uint3 i:SV_DispatchThreadID){ if(i.x>=n)return; uint k=i.x*4; int c=Acc[k+3]; if(c>0){ X[i.x].xyz+=float3(Acc[k],Acc[k+1],Acc[k+2])/FX/(c/4096.0); Acc[k]=Acc[k+1]=Acc[k+2]=Acc[k+3]=0; } }
// 目標の動きの分だけ、先に全部をそろえて運ぶ（Carry）。運ぶ量の違いで縮んだすき間を、運ぶ前の向きで半分以上へ戻し（Mend）、そこを新しい出発点にする（Commit）
[numthreads(64,1,1)] void Carry(uint3 i:SV_DispatchThreadID){ if(i.x>=nG)return; uint k=GI[i.x]; X[k].xyz=P[k].xyz+CU[gframe0+i.x]*carry; }
[numthreads(64,1,1)] void Mend(uint3 i:SV_DispatchThreadID){ if(i.x>=min(Next[cnt()],maxPair))return; Pair q=Q[i.x]; uint na=q.d<0?2:1,j; float t0=-1e9,l0=1e9,t1=-1e9,l1=1e9; float4 s1; [unroll]for(j=0;j<4;j++){ float a=dot(P[q.v[j]].xyz-P[q.v.x].xyz,q.n),b=dot(X[q.v[j]].xyz-P[q.v.x].xyz,q.n); s1[j]=b; if(j<na){t0=max(t0,a);t1=max(t1,b);}else{l0=min(l0,a);l1=min(l1,b);} }
 float want=.6*max(l0-t0,lowGap); if(l1-t1>=want)return; float mid=(t1+l1)*.5; if(X[q.v.x].w<=0)mid=t1+want*.5; else if(X[q.v.w].w<=0)mid=l1-want*.5; [unroll]for(j=0;j<4;j++){ float o=(j<na?s1[j]-mid:mid-s1[j])+want*.5; if(o>0&&X[q.v[j]].w>0){ float w=min(o*1e4,8)+.01; float3 m=q.n*(j<na?-o:o)*w*1.1; uint k=q.v[j]*4; int3 a=(int3)round(m*FX); InterlockedAdd(Acc[k],a.x); InterlockedAdd(Acc[k+1],a.y); InterlockedAdd(Acc[k+2],a.z); InterlockedAdd(Acc[k+3],(int)round(w*4096)); } } }
[numthreads(64,1,1)] void Commit(uint3 i:SV_DispatchThreadID){ if(i.x<n)P[i.x].xyz=X[i.x].xyz; }
[numthreads(64,1,1)] void Cut(uint3 i:SV_DispatchThreadID){ if(i.x>=min(Next[cnt()],maxPair))return; Pair q=Q[i.x]; float4 go,can; plane(q,go,can); [unroll]for(uint j=0;j<4;j++)if(go[j]>can[j]&&X[q.v[j]].w>0)InterlockedMin(Cut_[q.v[j]],(uint)(saturate(can[j]/go[j])*ONE)); }
[numthreads(64,1,1)] void Finish(uint3 i:SV_DispatchThreadID){ if(i.x>=n)return; float4 x=X[i.x]; float3 p=P[i.x].xyz,m=x.xyz-p; float l=length(m),far=gam*.5*range; m*=min((float)Cut_[i.x]/ONE,l>far&&x.w>0?far/l:1); X[i.x]=float4(p+m,x.w); V[i.x]=float4(m/h,V[i.x].w); }
