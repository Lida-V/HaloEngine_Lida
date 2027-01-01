// Copyright (c) 2026 Lida
// 前のコマはシーンに所属させる。画面サイズで共有されるRTキャッシュには置かない。
struct PriorFrame {
  float vp[16],wind[4],sky[4],actor[8],flags[4],bones[256*12];
};
struct History {
  RT velocity,prev,next;
  RT xy,depth;
  std::shared_ptr<struct Ngx> ngx;
  std::shared_ptr<struct Fsr3> fsr;
  PriorFrame data{};
  ComPtr<ID3D11Buffer> cb;
  bool valid=false;
  int mode=0;
};
struct MotionShaders {
  ComPtr<ID3D11VertexShader> mesh,grass,tree;
  ComPtr<ID3D11InputLayout> layout;
  ComPtr<ID3D11PixelShader> background,object,filter,copy;
  bool load(const wchar_t* path) {
    if(copy) return true;
    auto compile=[&](const char* name,const char* target,ComPtr<ID3DBlob>& b) {
      ComPtr<ID3DBlob> err;
      HRESULT hr=D3DCompileFromFile(path,nullptr,D3D_COMPILE_STANDARD_FILE_INCLUDE,name,target,
                                    D3DCOMPILE_OPTIMIZATION_LEVEL3,0,b.ReleaseAndGetAddressOf(),&err);
      if(FAILED(hr)) g_err=std::string(name)+": "+(err?(const char*)err->GetBufferPointer():"履歴のシェーダーなし");
      return SUCCEEDED(hr);
    };
    ComPtr<ID3DBlob> b;
    auto vs=[&](const char* name,ComPtr<ID3D11VertexShader>& dst){
      return compile(name,"vs_5_0",b) && !bad(G.d->CreateVertexShader(b->GetBufferPointer(),b->GetBufferSize(),nullptr,dst.ReleaseAndGetAddressOf()),name);
    };
    auto ps=[&](const char* name,ComPtr<ID3D11PixelShader>& dst){
      return compile(name,"ps_5_0",b) && !bad(G.d->CreatePixelShader(b->GetBufferPointer(),b->GetBufferSize(),nullptr,dst.ReleaseAndGetAddressOf()),name);
    };
    if(!vs("MeshMotion",mesh)) return false;
    D3D11_INPUT_ELEMENT_DESC desc[]={
      {"POSITION",0,DXGI_FORMAT_R32G32B32_FLOAT,0,0,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"NORMAL",0,DXGI_FORMAT_R32G32B32_FLOAT,0,12,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"SNORMAL",0,DXGI_FORMAT_R32G32B32_FLOAT,0,24,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"TEXCOORD",0,DXGI_FORMAT_R32G32_FLOAT,0,36,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"COLOR",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,44,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"INK",0,DXGI_FORMAT_R32_FLOAT,0,60,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"WEIGHTS",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,64,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"JOINTS",0,DXGI_FORMAT_R8G8B8A8_UINT,0,80,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"PREVIOUS",0,DXGI_FORMAT_R32G32B32_FLOAT,1,0,D3D11_INPUT_PER_VERTEX_DATA,0}};
    if(bad(G.d->CreateInputLayout(desc,_countof(desc),b->GetBufferPointer(),b->GetBufferSize(),layout.ReleaseAndGetAddressOf()),"移動量の頂点")) return false;
    return vs("GrassMotion",grass)&&vs("TreeMotion",tree)&&ps("BackgroundMotion",background)&&
           ps("ObjectMotion",object)&&ps("FilterHistory",filter)&&ps("HistoryColor",copy);
  }
};
static MotionShaders motion;
API int hr_temporal(int mode,int reset,const wchar_t* file) {
  auto s=curScene();
  if(!s) return 0;
  if(!mode) {
    if(s->history) {
      s->history.reset();
      for(auto& m:s->mesh) m.previous.Reset();
    }
    return 1;
  }
  if(!motion.load(file)) return 0;
  if(!s->history) s->history=std::make_shared<History>();
  auto& h=*s->history;
  if(mode!=3) h.ngx.reset();
  if(mode!=4) h.fsr.reset();
  if(mode<3) {h.xy={};h.depth={};}
  if(reset || mode!=h.mode) h.valid=false;
  h.mode=mode;
  return 1;
}
static bool temporalFrame(Scene& s,RTSet& rt,const float* f) {
  auto& h=*s.history;
  auto c=G.c.Get();
  if(rt.ss!=1) {g_err="動きの履歴には等倍の入力が必要です";return false;}
  if(!h.cb) {
    D3D11_BUFFER_DESC d{}; d.BindFlags=D3D11_BIND_CONSTANT_BUFFER; d.ByteWidth=sizeof(h.data);
    if(bad(G.d->CreateBuffer(&d,nullptr,&h.cb),"履歴の定数")) return false;
  }
  if(h.mode!=2) { h.prev={}; h.next={}; }
  for(auto r:{&h.velocity,&h.prev,&h.next}) {
    if(h.mode!=2 && r!=&h.velocity) continue;
    if(r->s && r->w==rt.w && r->h==rt.h) continue;
    h.valid=false;
    if(!target(*r,rt.w,rt.h,DXGI_FORMAT_R32G32B32A32_FLOAT,1)) return false;
  }
  auto& p=h.data;
  auto remember=[&](){
    memcpy(p.vp,f,64); memcpy(p.wind,f+136,16); memcpy(p.sky,f+88,16);
    memcpy(p.actor,f+140,32); memcpy(p.bones,s.boneBuf,sizeof(p.bones));
    memcpy(p.flags,f+110,8);
  };
  if(!h.valid) remember();
  p.flags[2]=h.valid?0.f:1.f; p.flags[3]=.75f;
  c->UpdateSubresource(h.cb.Get(),0,nullptr,&p,0,0);
  c->PSSetConstantBuffers(6,1,h.cb.GetAddressOf());
  c->VSSetConstantBuffers(6,1,h.cb.GetAddressOf());
  quad(motion.background.Get(),h.velocity,{rt.depthV.Get()});
  c->PSSetShader(motion.object.Get(),nullptr,0);
  ID3D11ShaderResourceView* none=nullptr;
  for(auto& i:s.item) {
    auto& m=s.mesh[i.mesh];
    if((i.flags&152) || ((i.flags&512)&&m.box.farAway) || !(m.skinned||m.moved||m.changed||(i.flags&64))) continue;
    c->IASetIndexBuffer(m.ib.Get(),DXGI_FORMAT_R32_UINT,0);
    c->RSSetState(i.flags&1?G.rNone.Get():G.rBack.Get());
    UINT stride=4, offset=0;
    if(m.grove || m.instances) {
      bool tree=bool(m.grove);
      c->IASetInputLayout(tree?G.groveLayout.Get():G.tuftLayout.Get());
      c->VSSetShader(tree?motion.tree.Get():motion.grass.Get(),nullptr,0);
      c->IASetVertexBuffers(tree?0:1,1,tree?m.grove.GetAddressOf():m.instances.GetAddressOf(),&stride,&offset);
      c->VSSetShaderResources(tree?15:14,1,tree?m.groveFix.GetAddressOf():m.tuftDelta.GetAddressOf());
      if(tree) c->DrawIndexedInstanced(m.ni,i.count,0,0,i.start);
      else for(auto& group:m.groups) c->DrawIndexedInstanced(m.ni,group.count,0,0,group.start);
      c->VSSetShaderResources(tree?15:14,1,&none);
    } else {
      c->IASetInputLayout(motion.layout.Get());
      c->VSSetShader(motion.mesh.Get(),nullptr,0);
      ID3D11Buffer* streams[]={m.vb.Get(),h.valid&&m.previous?m.previous.Get():m.vb.Get()};
      UINT steps[]={sizeof(Vtx),sizeof(Vtx)}, zero[2]={};
      c->IASetVertexBuffers(0,2,streams,steps,zero);
      c->DrawIndexed(i.count,i.start,0);
    }
  }
  c->IASetInputLayout(nullptr); c->RSSetState(G.rNone.Get());
  c->VSSetShader(G.vsQuad.Get(),nullptr,0);
  ID3D11Buffer* blank[2]={}; UINT zero[2]={};
  c->IASetVertexBuffers(0,2,blank,zero,zero);
  for(auto& m:s.mesh) if(m.vb && (m.skinned || m.changed || m.moved)) {
    if(!m.previous) {
      D3D11_BUFFER_DESC d{};m.vb->GetDesc(&d);
      if(bad(G.d->CreateBuffer(&d,nullptr,&m.previous),"前の頂点")) return false;
    }
    c->CopyResource(m.previous.Get(),m.vb.Get());
  }
  if(h.mode==2) {
    quad(motion.filter.Get(),h.next,{rt.out.s.Get(),h.velocity.s.Get(),h.prev.s.Get()});
    quad(motion.copy.Get(),rt.out,{h.next.s.Get()});
    std::swap(h.prev,h.next);
  }
  remember();
  h.valid=true;
  return true;
}
API int hr_vectors(int w,int height,float* out) {
  auto s=curScene();
  if(!out || !s || !s->history || !s->history->valid) return 0;
  auto& rt=s->history->velocity;
  if(w!=rt.w || height!=rt.h) return 0;
  D3D11_TEXTURE2D_DESC d{};rt.t->GetDesc(&d);
  d.Usage=D3D11_USAGE_STAGING; d.BindFlags=0; d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
  ComPtr<ID3D11Texture2D> dst;
  if(FAILED(G.d->CreateTexture2D(&d,nullptr,&dst))) return 0;
  G.c->CopyResource(dst.Get(),rt.t.Get());
  D3D11_MAPPED_SUBRESOURCE m{};
  if(FAILED(G.c->Map(dst.Get(),0,D3D11_MAP_READ,0,&m))) return 0;
  for(int y=0;y<height;++y) memcpy(out+4*w*y,(uint8_t*)m.pData+y*m.RowPitch,16*w);
  G.c->Unmap(dst.Get(),0);
  return 1;
}
