// Copyright (c) 2026 Lida
// 足跡周辺の辺の細分化。halo_core.cpp から読み込む。
namespace halo_sole {
struct XY { double x,y; };
struct Face { int v[3],parent; };
struct Edge { int end, index, next; };
struct Rule {
  int64_t root;
  std::vector<XY> circles;
  std::vector<unsigned char> cuts;
  size_t cursor;
};
struct Patch {
  std::vector<uint64_t> pairs;
  std::vector<Face> faces;
  // 階層ごとに伸びる大きな作業領域は、次の更新でも同じ地面が使う。
  std::vector<XY> xy;
  std::vector<Face> work,next,groups[3][4];
  std::vector<Edge> edges;
  std::vector<int> middle,head;
  // 同じ地面の直前の分割判定だけを保持する。点番号は足跡が増減するたび振り直す。
  std::vector<Rule> history;
  double radius=0,spacing=0;
};
static double sq(double x) { return x*x; }
static bool close(XY p, XY q, double r) { return sq(p.x-q.x)+sq(p.y-q.y)<=r*r; }
static XY mid(XY a, XY b) { return {(a.x+b.x)*.5,(a.y+b.y)*.5}; }
static uint64_t key(int a, int b) {
  if (a>b) std::swap(a,b);
  return (uint64_t(a)<<32)|uint32_t(b);
}

// 元面の重心から最遠頂点までの距離の2倍を超えている円は、
// 細分後もその面内の辺の中点から「半径＋辺長の半分」より遠い。
static void refine(Patch& patch, int nv, const double* vertices, int nt, const int64_t* triangles,
                   int n, const XY* circles, double radius, double spacing, const int64_t* roots=nullptr) {
  patch.pairs.clear();
  patch.faces.clear();
  if (radius!=patch.radius || spacing!=patch.spacing) patch.history.clear();
  patch.radius=radius; patch.spacing=spacing;
  auto& xy=patch.xy;
  auto& work=patch.work;
  auto& next=patch.next;
  auto& groups=patch.groups;
  auto& edges=patch.edges;
  auto& middle=patch.middle;
  auto& head=patch.head;
  // 元頂点のXYは不変。高さは毎回 Python 側の元データから補間し直す。
  if (xy.size()<size_t(nv)) {
    xy.resize(nv);
    for (int i=0;i<nv;++i) xy[i] = {vertices[i*3],vertices[i*3+1]};
  } else xy.resize(nv);
  for (auto& group:groups) for (auto& run:group) run.clear();
  work.resize(nt);
  std::vector<Rule> rules(nt);
  size_t prev=0;
  std::vector<XY> nearby;
  for (int i=0;i<nt;++i) {
    const int64_t* t=triangles+3*i;
    Face f={{int(t[0]),int(t[1]),int(t[2])},i};
    work[i]=f;
    XY a=xy[f.v[0]], b=xy[f.v[1]], c=xy[f.v[2]];
    XY center={(a.x+b.x+c.x)/3,(a.y+b.y+c.y)/3};
    double extent=0;
    for (int j : f.v) extent=std::max(extent, sq(xy[j].x-center.x)+sq(xy[j].y-center.y));
    double limit=radius+2*std::sqrt(extent)+1e-10;
    nearby.clear();
    for (int j=0;j<n;++j) if (close(circles[j],center,limit)) nearby.push_back(circles[j]);
    auto& rule=rules[i];
    rule.root=roots?roots[i]:i;
    while (prev<patch.history.size() && patch.history[prev].root<rule.root) ++prev;
    if (prev<patch.history.size() && patch.history[prev].root==rule.root)
      rule=std::move(patch.history[prev++]);
    if (rule.circles.size()!=nearby.size() || (!nearby.empty() &&
        std::memcmp(nearby.data(),rule.circles.data(),sizeof(XY)*nearby.size()))) {
      rule.circles=nearby;
      rule.cuts.clear();
    }
    rule.cursor=0;
  }

  while (!work.empty()) {
    edges.clear();
    head.assign(xy.size(),-1);
    for (int i=0;i<int(work.size());++i) {
      const Face& f=work[i];
      // 親1面の中で子面を処理する順序は、別の親の分割状況に依存しない。
      auto& rule=rules[f.parent];
      unsigned char cuts=0;
      if (rule.cursor<rule.cuts.size()) cuts=rule.cuts[rule.cursor];
      else {
        for (int k=0;k<3;++k) {
          int a=f.v[k], b=f.v[(k+1)%3];
          double len2=sq(xy[a].x-xy[b].x)+sq(xy[a].y-xy[b].y);
          if (len2<=spacing*spacing) continue;
          XY m=mid(xy[a],xy[b]);
          double r=radius+.5*std::sqrt(len2);
          for (XY c:rule.circles) if (close(m,c,r)) {
            cuts|=1<<k;
            break;
          }
        }
        rule.cuts.push_back(cuts);
      }
      ++rule.cursor;
      // 始点で振り分け、同じ始点の数本だけを終点の昇順に挿入する。
      for (int k=0;k<3;++k) if (cuts&(1<<k)) {
        int a=f.v[k], b=f.v[(k+1)%3];
        if (a>b) std::swap(a,b);
        int* link=&head[a];
        while (*link>=0 && edges[*link].end<b) link=&edges[*link].next;
        int tail=*link;
        *link=int(edges.size());
        edges.push_back({b,3*i+k,tail});
      }
    }
    if (edges.empty()) {
      patch.faces.insert(patch.faces.end(),work.begin(),work.end());
      break;
    }
    // 元の点番号の組で並べる。共有辺に新しい点を1つだけ発行する。
    middle.assign(work.size()*3,-1);
    for (int a=0;a<int(head.size());++a) {
      int previous=-1;
      for (int j=head[a];j>=0;j=edges[j].next) {
        const Edge& e=edges[j];
        if (e.end!=previous) {
          patch.pairs.push_back(key(a,e.end));
          xy.push_back(mid(xy[a],xy[e.end]));
          previous=e.end;
        }
        middle[e.index]=int(xy.size())-1;
      }
    }
    // Python版と同じ分割順にそろえ、法線の加算順序も変えない。
    for (int i=0;i<int(work.size());++i) {
      const Face& t=work[i];
      const int* p=middle.data()+i*3;
      int count=(p[0]>=0)+(p[1]>=0)+(p[2]>=0);
      if (!count) { patch.faces.push_back(t); continue; }
      int j=0;
      if (count==1) j=p[0]>=0?0:p[1]>=0?1:2;
      if (count==2) j=p[0]<0?1:p[1]<0?2:0;
      int k=(j+1)%3,l=(j+2)%3;
      int a=t.v[j],b=t.v[k],c=t.v[l],d=p[j],e=p[k],f=p[l];
      auto& g=groups[count-1];
      g[0].push_back({{a,d,count==3?f:c},t.parent});
      if (count==1) g[1].push_back({{d,b,c},t.parent});
      else if (count==2) {
        g[1].push_back({{d,e,c},t.parent});
        g[2].push_back({{d,b,e},t.parent});
      } else {
        g[1].push_back({{d,b,e},t.parent});
        g[2].push_back({{f,e,c},t.parent});
        g[3].push_back({{d,e,f},t.parent});
      }
    }
    next.clear();
    for (auto& group:groups) for (auto& run:group) {
      next.insert(next.end(),run.begin(),run.end());
      run.clear();
    }
    next.swap(work);
  }
  if (roots) patch.history.swap(rules);
}
} // namespace halo_sole

API void* hf_workspace() {
  try { return new halo_sole::Patch; } catch (...) { return nullptr; }
}
// 足跡に触れない連続区間は面番号の一覧を作らず、そのまま転写する。
API void hf_untouched(int nt,const int64_t* t,const int64_t* mat,int n,const int64_t* selected,
                      int64_t* out,int64_t* colors) {
  int start=0;
  for (int i=0;i<=n;++i) {
    int end=i==n?nt:int(selected[i]);
    if (end>start) {
      std::memcpy(out+3*(start-i),t+3*start,3*(end-start)*sizeof(int64_t));
      std::memcpy(colors+start-i,mat+start,(end-start)*sizeof(int64_t));
    }
    start=end+1;
  }
}
// 足跡列の長い軸を等分し、各靴の外接範囲に入る点のみ返す。靴型の式はPythonと共通。
API int hf_windows(void* handle,int nv,const halo_sole::XY* xy,int axis,double lo,double hi,
                   int n,const double* boxes,int capacity,int* owner,int* window) {
  auto& patch=*static_cast<halo_sole::Patch*>(handle);
  auto& head=patch.head;
  auto& links=patch.middle;
  const int bins=std::min(4096,nv/16+1);
  const double scale=bins/std::max(hi-lo,1e-10);
  auto bin=[&](double x){return int(std::max(0.,std::min(double(bins-1),(x-lo)*scale)));};
  try { head.assign(bins,-1); links.resize(nv); } catch (...) { return -1; }
  for (int i=0;i<nv;++i) {
    int k=bin(axis?xy[i].y:xy[i].x);
    links[i]=head[k];
    head[k]=i;
  }
  int used=0;
  for (int i=0;i<n;++i) {
    const double* b=boxes+3*i;
    const int end=bin(b[axis]+b[2]);
    for (int k=bin(b[axis]-b[2]);k<=end;++k) for (int j=head[k];j>=0;j=links[j]) {
      if (std::abs(xy[j].x-b[0])>=b[2] || std::abs(xy[j].y-b[1])>=b[2]) continue;
      if (used==capacity) return -1;
      owner[used]=i;
      window[used]=j;
      ++used;
    }
  }
  return used;
}
API int hf_rebuild(void* handle,const int64_t* roots,int nv,const double* v,int nt,const int64_t* t,
                   int n,const halo_sole::XY* xy,double radius,double spacing,int64_t* sizes) {
  auto& patch=*static_cast<halo_sole::Patch*>(handle);
  try {
    halo_sole::refine(patch,nv,v,nt,t,n,xy,radius,spacing,roots);
    sizes[0]=int64_t(patch.pairs.size()); sizes[1]=int64_t(patch.faces.size());
    return 1;
  } catch (...) { patch.history.clear(); return 0; }
}

// 出力の実数に合わせて Python 側で配列を確保し、hf_emit 後は必ず hf_free する。
API void* hf_refine(int nv, const double* v, int nt, const int64_t* t, int n,
                    const halo_sole::XY* xy, double radius, double spacing, int64_t* sizes) {
  try {
    auto patch=std::make_unique<halo_sole::Patch>();
    halo_sole::refine(*patch,nv,v,nt,t,n,xy,radius,spacing);
    sizes[0]=int64_t(patch->pairs.size()); sizes[1]=int64_t(patch->faces.size());
    return patch.release();
  } catch (...) { return nullptr; }
}
API void hf_free(void* handle) { delete static_cast<halo_sole::Patch*>(handle); }
API void hf_emit(void* handle, int nv, double* v, double* col, double* ink, float* solid,
                 int64_t* t, const int64_t* original, int64_t* mat, int* head, int* next) {
  const auto& patch=*static_cast<halo_sole::Patch*>(handle);
  for (uint64_t pair : patch.pairs) {
    int a=int(pair>>32), b=int(uint32_t(pair));
    for (int k=0;k<3;++k) {
      v[3*nv+k]=.5*(v[3*a+k]+v[3*b+k]);
      col[3*nv+k]=.5*(col[3*a+k]+col[3*b+k]);
      solid[3*nv+k]=.5f*(solid[3*a+k]+solid[3*b+k]);
    }
    ink[nv]=.5*(ink[a]+ink[b]);
    ++nv;
  }
  for (int i=0;i<int(patch.faces.size());++i) {
    const auto& f=patch.faces[i];
    for (int j=0;j<3;++j) t[i*3+j]=f.v[j];
    mat[i]=original[f.parent];
    next[i]=head[f.parent];
    head[f.parent]=i;
  }
}
// 元の地面に当たった三角形の子だけを調べる。押し込み量を面内で線形補間する。
API void hf_offset(int n, const halo_sole::XY* points, const int* roots, const int* next,
                   const int64_t* faces, const double* v, const double* d, double* out) {
  for (int i=0;i<n;++i) for (int j=roots[i]; j>=0; j=next[j]) {
    const auto* t=faces+3*j;
    const double *a=v+3*t[0], *b=v+3*t[1], *c=v+3*t[2];
    double x=points[i].x-a[0], y=points[i].y-a[1];
    double bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1];
    double det=bx*cy-cx*by, u=x*cy-y*cx, w=bx*y-by*x;
    if (det<=0 || u < -1e-8*det || w < -1e-8*det || u+w > det*(1+1e-8)) continue;
    out[i]=d[t[0]]+((d[t[1]]-d[t[0]])*u+(d[t[2]]-d[t[0]])*w)/det;
    break;
  }
}
