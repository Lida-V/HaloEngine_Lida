// Copyright (c) 2026 Lida
// 仕上げた画像だけを拡大する。画面と読み出しは同じ出力を使う。
static struct PlayScale {
  ComPtr<ID3D11PixelShader> linear, easu, rcas;
  ComPtr<ID3D11Buffer> args;
  RT out, temp;
  RT intermediate;
  int generate=0;
  bool ready=false,selected=false;
  ComPtr<ID3D11Texture2D> read;
  int mode=0;
  std::wstring path;
  bool uav=false;
  float sharpness=.5f;

  bool init(const wchar_t* file,int method) {
    auto compile=[&](const char* name,ComPtr<ID3D11PixelShader>& ps) {
      if(ps) return true;
      ComPtr<ID3DBlob> b,err;
      if(FAILED(D3DCompileFromFile(file,nullptr,D3D_COMPILE_STANDARD_FILE_INCLUDE,name,"ps_5_0",
                                   D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&b,&err))) {
        g_err=std::string(name)+": "+(err?(const char*)err->GetBufferPointer():"FSRのファイルを読めません");
        return false;
      }
      return !bad(G.d->CreatePixelShader(b->GetBufferPointer(),b->GetBufferSize(),nullptr,&ps),name);
    };
    if(!args) {
      D3D11_BUFFER_DESC d{}; d.ByteWidth=32; d.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
      if(bad(G.d->CreateBuffer(&d,nullptr,&args),"拡大の設定")) return false;
    }
    return method==1 ? compile("ScaleLinear",linear) : compile("Easu",easu) && compile("Rcas",rcas);
  }
  bool setup(int w,int h,int method,float stops,const wchar_t* file) {
    mode=0;
    if(!method) return true;
    if(G.rtIdx<0 || method<1 || method>5 || !file) return false;
    auto& r=G.rtCache[G.rtIdx];
    if(w<r.w || h<r.h || w>2*r.w || h>2*r.h) {g_err="拡大率は各辺1〜2倍です";return false;}
    if(method<3 && !init(file,method)) return false;
    if(!out.s || out.w!=w || out.h!=h || uav!=(method>=3)) {
      read.Reset();
      uav=method>=3;
      if(!target(out,w,h,DXGI_FORMAT_R8G8B8A8_UNORM,1,uav)) return false;
    }
    if(method>=3) { mode=method;path=file;sharpness=1-stops*.5f;return true; }
    if(method==2 && (!temp.s || temp.w!=w || temp.h!=h) &&
        !target(temp,w,h,DXGI_FORMAT_R16G16B16A16_FLOAT,1)) return false;
    float p[8]={float(r.w),float(r.h),float(w),float(h),stops};
    G.c->UpdateSubresource(args.Get(),0,nullptr,p,0,0);
    mode=method;
    return true;
  }
  void apply(RT& src) {
    G.c->PSSetConstantBuffers(5,1,args.GetAddressOf());
    if(mode==1) quad(linear.Get(),out,{src.s.Get()});
    if(mode==2) {
      quad(easu.Get(),temp,{src.s.Get()});
      quad(rcas.Get(),out,{temp.s.Get()});
    }
  }
  bool staging() {
    if(read) return true;
    D3D11_TEXTURE2D_DESC d{}; out.t->GetDesc(&d);
    d.Usage=D3D11_USAGE_STAGING; d.BindFlags=0; d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
    return !bad(G.d->CreateTexture2D(&d,nullptr,&read),"拡大画像の読み出し");
  }
} scaleOutput;
