// Copyright (c) 2026 Lida
// VX02。場面ごとに一度確保し、次の実描画用の層だけを更新する。
struct VfxLayer {
  ComPtr<ID3D11Buffer> settings, spans;
  ComPtr<ID3D11Texture3D> gas;
  ComPtr<ID3D11ShaderResourceView> strips, volume;
  int capacity=0, cells=0, count=0;
  bool land=false;                 // VX35 地面の奥行きへ貼る
  bool soft=false, bend=false, paint=true, skin=false, add=false;
  ComPtr<ID3D11Buffer> look;              // VX19 材質の定数
  int model=-1;                           // VX23 粒に使う立体の番号
  bool clear=false;                       // VX38 透ける立体。並びの順に、後ろの絵を読んで描く
  float shade=0, lo[3]={}, hi[3]={};      // VX28 影の濃さと、粒が収まる箱（世界）
};
struct VfxQueue {
  ComPtr<ID3D11VertexShader> vertex;
  ComPtr<ID3D11PixelShader> surface, flame, soft, bend, haze;
  std::vector<VfxLayer> layers;
  unsigned count=0;
  // VX17 このコマだけの灯り。cast は影の面へ最後に描いた行列。
  std::vector<Lamp> glow, cast;
  // VX19 模様の素材と足し算の合成。使う作品が来たときだけ作る。
  ComPtr<ID3D11PixelShader> skin, skinSoft;
  ComPtr<ID3D11Texture2D> maps;
  ComPtr<ID3D11ShaderResourceView> mapsV;
  ComPtr<ID3D11BlendState> add;
  // VX23 立体の粒。形は番号ごとに1度だけ送る。
  struct Model { ComPtr<ID3D11Buffer> b; ComPtr<ID3D11ShaderResourceView> v; int count=0; };
  ComPtr<ID3D11VertexShader> solid;
  ComPtr<ID3D11PixelShader> solidPS, glassPS, glassBack;
  Model model[16];
  // VX28 粒の影の面と、描き終えた色へ掛ける合成
  static constexpr int castSide=2048;
  ComPtr<ID3D11VertexShader> castVS;
  ComPtr<ID3D11PixelShader> shadePS, veilPS;
  ComPtr<ID3D11DepthStencilView> castD;
  ComPtr<ID3D11ShaderResourceView> castV;
  ComPtr<ID3D11Buffer> castB;
  ComPtr<ID3D11BlendState> times;
  bool bent() const { for(unsigned k=0;k<count;k++) if(layers[k].bend) return true; return false; }
};

API int hr_vfx_begin(const wchar_t* path) {
  auto s=curScene();
  if(!s) return 0;
  if(s->vfx) { s->vfx->count=0; s->vfx->glow.clear(); return 1; }
  if(!path) return 1;
  auto src=readFileBytes(path);
  if(src.empty()){ g_err="vfx.hlsl が読めません"; return 0; }
  auto q=std::make_shared<VfxQueue>();
  auto key=fnv1a(src.data(),src.size());
  auto dir=cacheDir();
  auto b=loadOrCompile(src,key,dir,"VfxVS","vs_5_0");
  if(b.empty() || bad(G.d->CreateVertexShader(b.data(),b.size(),nullptr,&q->vertex),"VfxVS")) return 0;
  b=loadOrCompile(src,key,dir,"VfxPS","ps_5_0");
  if(b.empty() || bad(G.d->CreatePixelShader(b.data(),b.size(),nullptr,&q->surface),"VfxPS")) return 0;
  b=loadOrCompile(src,key,dir,"VfxGas","ps_5_0");
  if(b.empty() || bad(G.d->CreatePixelShader(b.data(),b.size(),nullptr,&q->flame),"VfxGas")) return 0;
  struct { const char* name; ComPtr<ID3D11PixelShader>* to; } more[]={
    {"VfxSoft",&q->soft},{"VfxBend",&q->bend},{"VfxHaze",&q->haze},
    {"VfxSkin",&q->skin},{"VfxSkinSoft",&q->skinSoft},{"VfxShade",&q->shadePS},{"VfxVeil",&q->veilPS},
    {"VfxGlassPS",&q->glassPS},{"VfxGlassBack",&q->glassBack}};
  for(auto& m:more) {
    b=loadOrCompile(src,key,dir,m.name,"ps_5_0");
    if(b.empty() || bad(G.d->CreatePixelShader(b.data(),b.size(),nullptr,m.to->ReleaseAndGetAddressOf()),m.name)) return 0;
  }
  b=loadOrCompile(src,key,dir,"VfxModelVS","vs_5_0");
  if(b.empty() || bad(G.d->CreateVertexShader(b.data(),b.size(),nullptr,&q->solid),"VfxModelVS")) return 0;
  b=loadOrCompile(src,key,dir,"VfxCastVS","vs_5_0");
  if(b.empty() || bad(G.d->CreateVertexShader(b.data(),b.size(),nullptr,&q->castVS),"VfxCastVS")) return 0;
  b=loadOrCompile(src,key,dir,"VfxModelPS","ps_5_0");
  if(b.empty() || bad(G.d->CreatePixelShader(b.data(),b.size(),nullptr,&q->solidPS),"VfxModelPS")) return 0;
  s->vfx=q;
  return 1;
}

// 場面の灯りの後ろへ、次の実描画だけ足す。影の面の番号は場面の灯りの続き。
API int hr_vfx_lamps(int n, const Lamp* p) {
  auto s=curScene();
  if(!s || !s->vfx || n<0 || (n && !p) || n+int(s->lamp.size())>kLamps) {
    g_err="効果の灯りは、場面の灯りと合わせて128個までです"; return 0;
  }
  s->vfx->glow.assign(p,p+n);
  return 1;
}

// params は 16 x float4。count>0 は区間ごとに4組のfloat4、cells>0 はXYZ順の密度。
API int hr_vfx_layer(const float* params, int count, int cells, const void* data) {
  auto s=curScene();
  if(!s || !s->vfx || !params || !data || count<0 || count>102400 || cells<0 || cells>64 ||
      ((count>0)==(cells>0))) { g_err="VFXの層が不正です"; return 0; }
  auto& q=*s->vfx;
  if(q.layers.size()<=q.count) q.layers.emplace_back();
  auto& a=q.layers[q.count];
  D3D11_BUFFER_DESC b{};
  if(!a.settings) {
    b.ByteWidth=256; b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
    if(bad(G.d->CreateBuffer(&b,nullptr,&a.settings),"VFX定数")) return 0;
  }
  G.c->UpdateSubresource(a.settings.Get(),0,nullptr,params,0,0);
  a.count=count; a.skin=false; a.model=-1;
  a.shade=0;
  if(count && params[12]>0) a.shade=castBox(params,count,(const float*)data,a.lo,a.hi);
  // 色の4番目の成分。[0]境目 [7]歪みの強さ。面の色を描かない層は不透明度0
  a.land=params[19]<0; a.soft=params[19]!=0; a.bend=params[47]>0; a.paint=params[5]>0;
  if(count) {
    if(a.capacity<count) {
      a.capacity=0; a.strips.Reset(); a.spans.Reset();
      int capacity=(count+255)&~255;
      b.ByteWidth=64*capacity; b.BindFlags=D3D11_BIND_SHADER_RESOURCE;
      b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; b.StructureByteStride=64;
      if(bad(G.d->CreateBuffer(&b,nullptr,&a.spans),"VFX区間") ||
         bad(G.d->CreateShaderResourceView(a.spans.Get(),nullptr,&a.strips),"VFX区間参照")) return 0;
      a.capacity=capacity;
    }
    D3D11_BOX box{0,0,0,UINT(64*count),1,1};
    G.c->UpdateSubresource(a.spans.Get(),0,&box,data,0,0);
  } else {
    if(a.cells!=cells) {
      a.cells=0; a.volume.Reset(); a.gas.Reset();
      D3D11_TEXTURE3D_DESC t{};
      t.Width=t.Height=t.Depth=cells; t.MipLevels=1;
      t.Format=DXGI_FORMAT_R8_UNORM; t.BindFlags=D3D11_BIND_SHADER_RESOURCE;
      if(bad(G.d->CreateTexture3D(&t,nullptr,&a.gas),"VFX密度") ||
         bad(G.d->CreateShaderResourceView(a.gas.Get(),nullptr,&a.volume),"VFX密度参照")) return 0;
      a.cells=cells;
    }
    G.c->UpdateSubresource(a.gas.Get(),0,nullptr,data,cells,cells*cells);
  }
  ++q.count;
  return 1;
}

static bool addState(VfxQueue& q) {                 // 光を足す合成
  D3D11_BLEND_DESC b{}; auto& a=b.RenderTarget[0];
  a.BlendEnable=TRUE; a.SrcBlend=D3D11_BLEND_SRC_ALPHA; a.DestBlend=D3D11_BLEND_ONE; a.BlendOp=a.BlendOpAlpha=D3D11_BLEND_OP_ADD;
  a.SrcBlendAlpha=D3D11_BLEND_ZERO; a.DestBlendAlpha=D3D11_BLEND_ONE; a.RenderTargetWriteMask=15;
  return !bad(G.d->CreateBlendState(&b,q.add.ReleaseAndGetAddressOf()),"VFX足し算");
}

// VX19 模様の素材。rg は count 枚の size×size×2。rg が無ければ、登録済みかだけを返す。
API int hr_vfx_maps(int size, int count, const unsigned char* rg) {
  auto s=curScene();
  if(!s || !s->vfx) { g_err="VFXの準備前に素材は登録できません"; return 0; }
  auto& q=*s->vfx;
  if(!rg) return q.mapsV ? 1 : 0;
  if(size<16 || size>2048 || (size&(size-1)) || count<1 || count>256) { g_err="VFXの素材の大きさが不正です"; return 0; }
  D3D11_TEXTURE2D_DESC t{};
  t.Width=t.Height=size; t.ArraySize=count; t.Format=DXGI_FORMAT_R8G8_UNORM; t.SampleDesc.Count=1;
  t.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_RENDER_TARGET; t.MiscFlags=D3D11_RESOURCE_MISC_GENERATE_MIPS;
  ComPtr<ID3D11Texture2D> maps; ComPtr<ID3D11ShaderResourceView> view;
  if(bad(G.d->CreateTexture2D(&t,nullptr,&maps),"VFX素材") ||
     bad(G.d->CreateShaderResourceView(maps.Get(),nullptr,&view),"VFX素材参照")) return 0;
  D3D11_TEXTURE2D_DESC made{}; maps->GetDesc(&made);
  for(int i=0;i<count;i++)
    G.c->UpdateSubresource(maps.Get(),D3D11CalcSubresource(0,i,made.MipLevels),nullptr,rg+size_t(i)*size*size*2,size*2,0);
  G.c->GenerateMips(view.Get());
  if(!addState(q)) return 0;
  q.maps=maps; q.mapsV=view;
  return 1;
}

// VX19 直前に渡した層へ、材質の8組のfloat4を付ける。
API int hr_vfx_skin(const float* p) {
  auto s=curScene();
  if(!s || !s->vfx || !p || !s->vfx->count || !s->vfx->mapsV) { g_err="VFXの材質を付ける層か素材がありません"; return 0; }
  auto& a=s->vfx->layers[s->vfx->count-1];
  if(!a.count) { g_err="気体に材質は使えません"; return 0; }
  if(!a.look) {
    D3D11_BUFFER_DESC b{}; b.ByteWidth=128; b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
    if(bad(G.d->CreateBuffer(&b,nullptr,&a.look),"VFX材質")) return 0;
  }
  G.c->UpdateSubresource(a.look.Get(),0,nullptr,p,0,0);
  a.skin=true; a.add=p[22]>0;
  return 1;
}

// VX23 粒の立体。corners は 10個の float（位置3・向き3・uv4）。null なら、登録済みかだけを返す。
API int hr_vfx_mesh(int id, int count, const float* corners) {
  auto s=curScene();
  if(!s || !s->vfx || id<0 || id>=16) { g_err="VFXの立体の番号が不正です"; return 0; }
  auto& m=s->vfx->model[id];
  if(!corners) return m.count;
  if(count<3 || count%3 || count>30000) { g_err="VFXの立体は三角1〜10000枚です"; return 0; }
  D3D11_BUFFER_DESC b{}; b.ByteWidth=40*count; b.BindFlags=D3D11_BIND_SHADER_RESOURCE; b.Usage=D3D11_USAGE_IMMUTABLE;
  b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; b.StructureByteStride=40;
  D3D11_SUBRESOURCE_DATA d{corners,0,0};
  VfxQueue::Model made; made.count=count;
  if(bad(G.d->CreateBuffer(&b,&d,&made.b),"VFX立体") ||
     bad(G.d->CreateShaderResourceView(made.b.Get(),nullptr,&made.v),"VFX立体参照")) return 0;
  m=made;
  return count;
}

// VX23 直前に渡した層を立体の粒にする。p は4組の float4。
API int hr_vfx_model(int id, const float* p) {
  auto s=curScene();
  if(!s || !s->vfx || !p || !s->vfx->count || id<0 || id>=16 || !s->vfx->model[id].count) { g_err="VFXの立体が未登録です"; return 0; }
  auto& a=s->vfx->layers[s->vfx->count-1];
  if(!a.count) { g_err="気体に立体は使えません"; return 0; }
  if(!a.look) {
    D3D11_BUFFER_DESC b{}; b.ByteWidth=128; b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
    if(bad(G.d->CreateBuffer(&b,nullptr,&a.look),"VFX材質")) return 0;
  }
  float all[32]={};
  memcpy(all,p,64);
  G.c->UpdateSubresource(a.look.Get(),0,nullptr,all,0,0);
  a.model=id; a.clear=false;
  return 1;
}
// VX38 直前の立体の質感。p は材質の8組ぜんぶ。clear なら、後ろの絵を透かして描く
API int hr_vfx_finish(const float* p, int clear) {
  auto s=curScene();
  if(!s || !s->vfx || !p || !s->vfx->count || s->vfx->layers[s->vfx->count-1].model<0) { g_err="質感は立体の粒にだけ付けられます"; return 0; }
  auto& a=s->vfx->layers[s->vfx->count-1];
  if(!s->vfx->add && !addState(*s->vfx)) return 0;
  G.c->UpdateSubresource(a.look.Get(),0,nullptr,p,0,0);
  a.clear=clear!=0;
  return 1;
}

// VX28 深度の面。読み取りにも使う
static bool depthMap(int w, int h, ComPtr<ID3D11DepthStencilView>& d, ComPtr<ID3D11ShaderResourceView>& v, const char* name) {
  D3D11_TEXTURE2D_DESC t{};
  t.Width=w; t.Height=h; t.MipLevels=t.ArraySize=t.SampleDesc.Count=1;
  t.Format=DXGI_FORMAT_R32_TYPELESS; t.BindFlags=D3D11_BIND_DEPTH_STENCIL|D3D11_BIND_SHADER_RESOURCE;
  D3D11_DEPTH_STENCIL_VIEW_DESC a{}; a.Format=DXGI_FORMAT_D32_FLOAT; a.ViewDimension=D3D11_DSV_DIMENSION_TEXTURE2D;
  D3D11_SHADER_RESOURCE_VIEW_DESC b{}; b.Format=DXGI_FORMAT_R32_FLOAT; b.ViewDimension=D3D11_SRV_DIMENSION_TEXTURE2D; b.Texture2D.MipLevels=1;
  ComPtr<ID3D11Texture2D> m;
  return !bad(G.d->CreateTexture2D(&t,nullptr,&m),name) && !bad(G.d->CreateDepthStencilView(m.Get(),&a,&d),name) &&
         !bad(G.d->CreateShaderResourceView(m.Get(),&b,&v),name);
}

// VX28 立体の粒の影。粒だけを太陽から描き、床・壁・人物の色へ掛ける。頂点は粒と同じ計算。
static bool shadeVfx(VfxQueue& q, unsigned count, RTSet& rt, const float* f) {
  float lo[3]={1e30f,1e30f,1e30f}, hi[3]={-1e30f,-1e30f,-1e30f}, power=0;
  for(unsigned k=0;k<count;k++) if(q.layers[k].model>=0 && q.layers[k].shade>0) {
    auto& a=q.layers[k];
    power=std::max(power,a.shade);
    for(int i=0;i<3;i++) { lo[i]=std::min(lo[i],a.lo[i]); hi[i]=std::max(hi[i],a.hi[i]); }
  }
  if(power<=0 || f[71]<=0) return true;
  auto c=G.c.Get();
  if(!q.castD && !depthMap(q.castSide,q.castSide,q.castD,q.castV,"粒の影")) return false;
  if(!q.castB) {
    D3D11_BUFFER_DESC b{}; b.ByteWidth=80; b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
    if(bad(G.d->CreateBuffer(&b,nullptr,&q.castB),"粒の影の定数")) return false;
    D3D11_BLEND_DESC m{}; auto& a=m.RenderTarget[0];
    a.BlendEnable=TRUE; a.SrcBlend=D3D11_BLEND_ZERO; a.DestBlend=D3D11_BLEND_SRC_COLOR; a.BlendOp=a.BlendOpAlpha=D3D11_BLEND_OP_ADD;
    a.SrcBlendAlpha=D3D11_BLEND_ZERO; a.DestBlendAlpha=D3D11_BLEND_ONE; a.RenderTargetWriteMask=15;
    if(bad(G.d->CreateBlendState(&m,&q.times),"影の合成")) return false;
  }
  float cast[20];
  castView(f+68,lo,hi,power,q.castSide,cast);
  c->UpdateSubresource(q.castB.Get(),0,nullptr,cast,0,0);
  UINT n=1; D3D11_VIEWPORT back, v{0,0,float(q.castSide),float(q.castSide),0,1};
  c->RSGetViewports(&n,&back);
  c->IASetInputLayout(nullptr); c->RSSetState(G.rNone.Get()); c->RSSetViewports(1,&v);
  c->OMSetRenderTargets(0,nullptr,q.castD.Get());
  c->ClearDepthStencilView(q.castD.Get(),D3D11_CLEAR_DEPTH,1,0);
  c->OMSetBlendState(nullptr,nullptr,~0u); c->OMSetDepthStencilState(G.dOn.Get(),0);
  c->VSSetShader(q.castVS.Get(),nullptr,0); c->PSSetShader(nullptr,nullptr,0);
  c->VSSetConstantBuffers(11,1,q.castB.GetAddressOf());
  for(unsigned k=0;k<count;k++) {
    auto& a=q.layers[k];
    if(a.model<0 || a.shade<=0) continue;
    auto& m=q.model[a.model];
    c->VSSetConstantBuffers(4,1,a.settings.GetAddressOf()); c->VSSetConstantBuffers(10,1,a.look.GetAddressOf());
    c->VSSetShaderResources(21,1,a.strips.GetAddressOf()); c->VSSetShaderResources(24,1,m.v.GetAddressOf());
    c->DrawInstanced(m.count,a.count,0,0);
  }
  ID3D11ShaderResourceView* none[2]={};
  c->VSSetShaderResources(24,1,none);
  c->RSSetViewports(1,&back);
  c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),nullptr);
  c->OMSetBlendState(q.times.Get(),nullptr,~0u); c->OMSetDepthStencilState(G.dOff.Get(),0);
  ID3D11ShaderResourceView* sun[2]={G.sv[0].Get(),G.sv[1].Get()};
  c->PSSetShaderResources(2,2,sun); c->PSSetShaderResources(23,1,rt.depthV.GetAddressOf()); c->PSSetShaderResources(33,1,q.castV.GetAddressOf());
  c->PSSetConstantBuffers(11,1,q.castB.GetAddressOf());
  c->VSSetShader(G.vsQuad.Get(),nullptr,0); c->PSSetShader(q.shadePS.Get(),nullptr,0);
  c->Draw(3,0);
  c->PSSetShaderResources(23,1,none); c->PSSetShaderResources(33,1,none);
  c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),rt.dv.Get());
  c->OMSetBlendState(G.blend.Get(),nullptr,~0u); c->OMSetDepthStencilState(G.dRead.Get(),0);
  return true;
}

static void drawVfx(VfxQueue& q, unsigned count, RTSet& rt) {
  auto c=G.c.Get();
  c->IASetInputLayout(nullptr);
  c->RSSetState(G.rNone.Get());
  c->VSSetShader(q.vertex.Get(),nullptr,0);
  ID3D11ShaderResourceView* none[2]={};
  // 立体の粒は不透明。奥行きを書きながら先に描き、煙・光・歪みを後から重ねる。
  bool solid=false;
  for(unsigned k=0;k<count;k++) {
    auto& a=q.layers[k];
    if(a.model<0 || a.clear) continue;
    if(!solid) {
      c->OMSetBlendState(nullptr,nullptr,~0u); c->OMSetDepthStencilState(G.dOn.Get(),0);
      c->VSSetShader(q.solid.Get(),nullptr,0); c->PSSetShader(q.solidPS.Get(),nullptr,0);
      solid=true;
    }
    auto& m=q.model[a.model];
    ID3D11Buffer* look[]={a.look.Get()};
    c->VSSetConstantBuffers(4,1,a.settings.GetAddressOf()); c->PSSetConstantBuffers(4,1,a.settings.GetAddressOf());
    c->VSSetConstantBuffers(10,1,look); c->PSSetConstantBuffers(10,1,look);
    c->VSSetShaderResources(21,1,a.strips.GetAddressOf()); c->VSSetShaderResources(24,1,m.v.GetAddressOf());
    c->DrawInstanced(m.count,a.count,0,0);
  }
  if(solid) {
    c->VSSetShaderResources(24,1,none);
    c->OMSetBlendState(G.blend.Get(),nullptr,~0u); c->OMSetDepthStencilState(G.dRead.Get(),0);
    c->VSSetShader(q.vertex.Get(),nullptr,0);
  }
  for(unsigned k=0;k<count;k++) {
    auto& a=q.layers[k];
    if(a.model>=0) {
      if(!a.clear) continue;
      auto& m=q.model[a.model];
      c->VSSetConstantBuffers(4,1,a.settings.GetAddressOf()); c->PSSetConstantBuffers(4,1,a.settings.GetAddressOf());
      c->VSSetConstantBuffers(10,1,a.look.GetAddressOf()); c->PSSetConstantBuffers(10,1,a.look.GetAddressOf());
      c->VSSetShaderResources(21,1,a.strips.GetAddressOf()); c->VSSetShaderResources(24,1,m.v.GetAddressOf());
      c->VSSetShader(q.solid.Get(),nullptr,0); c->PSSetShader(q.glassBack.Get(),nullptr,0);
      c->OMSetBlendState(q.add.Get(),nullptr,~0u);
      c->DrawInstanced(m.count,a.count,0,0);
      c->OMSetRenderTargets(0,nullptr,nullptr);
      c->ResolveSubresource(rt.hdr.t.Get(),0,rt.ms.t.Get(),0,DXGI_FORMAT_R16G16B16A16_FLOAT);
      c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),rt.dv.Get());
      c->OMSetBlendState(nullptr,nullptr,~0u); c->OMSetDepthStencilState(G.dOn.Get(),0);
      c->PSSetShaderResources(20,1,rt.hdr.s.GetAddressOf()); c->PSSetShader(q.glassPS.Get(),nullptr,0);
      c->DrawInstanced(m.count,a.count,0,0);
      c->PSSetShaderResources(20,1,none); c->VSSetShaderResources(24,1,none);
      c->OMSetBlendState(G.blend.Get(),nullptr,~0u); c->OMSetDepthStencilState(G.dRead.Get(),0);
      c->VSSetShader(q.vertex.Get(),nullptr,0);
      continue;
    }
    c->VSSetConstantBuffers(4,1,a.settings.GetAddressOf());
    c->PSSetConstantBuffers(4,1,a.settings.GetAddressOf());
    if(a.count) c->VSSetShaderResources(21,1,a.strips.GetAddressOf());
    if(a.bend) {
      // VX18 ここまでに描いた絵を写し取り、ずらした場所の色で置き換える。
      c->OMSetRenderTargets(0,nullptr,nullptr);
      c->ResolveSubresource(rt.hdr.t.Get(),0,rt.ms.t.Get(),0,DXGI_FORMAT_R16G16B16A16_FLOAT);
      c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),nullptr);
      c->OMSetBlendState(nullptr,nullptr,~0u);
      c->PSSetShaderResources(20,1,rt.hdr.s.GetAddressOf());
      c->PSSetShaderResources(34,1,rt.veilV.GetAddressOf());
      ID3D11ShaderResourceView* inputs[]={a.count ? nullptr : a.volume.Get(),rt.depthV.Get()};
      c->PSSetShaderResources(22,2,inputs);
      c->PSSetShader((a.count ? q.bend : q.haze).Get(),nullptr,0);
      if(a.count) c->DrawInstanced(6,a.count,0,0); else c->Draw(3,0);
      c->PSSetShaderResources(20,1,none);
      c->PSSetShaderResources(34,1,none);
      c->PSSetShaderResources(22,2,none);
      c->OMSetBlendState(G.blend.Get(),nullptr,~0u);
      c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),rt.dv.Get());
    }
    if(!a.paint) continue;
    if(a.count) {
      if(a.soft) {                                  // 奥行きを読むため、深度の書き込み先から外す
        c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),nullptr);
        c->PSSetShaderResources(23,1,rt.depthV.GetAddressOf());
        if(a.land) c->PSSetShaderResources(35,1,rt.actorV.GetAddressOf());
      }
      if(a.skin) {
        c->PSSetConstantBuffers(10,1,a.look.GetAddressOf());
        c->PSSetShaderResources(32,1,q.mapsV.GetAddressOf());
        if(a.add) c->OMSetBlendState(q.add.Get(),nullptr,~0u);
        c->PSSetShader((a.soft ? q.skinSoft : q.skin).Get(),nullptr,0);
      } else
      c->PSSetShader((a.soft ? q.soft : q.surface).Get(),nullptr,0);
      c->DrawInstanced(6,a.count,0,0);
      if(a.skin) {
        c->PSSetShaderResources(32,1,none);
        if(a.add) c->OMSetBlendState(G.blend.Get(),nullptr,~0u);
      }
      if(a.soft) {
        c->PSSetShaderResources(23,1,none); c->PSSetShaderResources(35,1,none);
        c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),rt.dv.Get());
      }
    } else {
      // 深度を書き込み先から外し、光線の終端を決めるときだけ読む。
      c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),nullptr);
      ID3D11ShaderResourceView* inputs[]={a.volume.Get(),rt.depthV.Get()};
      c->PSSetShaderResources(22,2,inputs);
      c->PSSetShader(q.flame.Get(),nullptr,0);
      c->Draw(3,0);
      c->PSSetShaderResources(22,2,none);
      c->OMSetRenderTargets(1,rt.ms.r.GetAddressOf(),rt.dv.Get());
    }
  }
  c->VSSetShaderResources(21,1,none);
}
