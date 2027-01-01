// Copyright (c) 2026 Lida
// halo_core.cpp の描画デバイスを共用する。影・描画用のシェーダーとは別に初回だけ作成。
namespace flow_compute {
static const char source[] = R"FLOW(
cbuffer Params : register(b0) {
    uint cols, rows;
    double ratio, gravityRatio, damping;
}
// 一続きの水深、X面流量、Y面流量、床標高。境界面は閉じている。
RWStructuredBuffer<double> state : register(u0);
struct Predicted { double right, up, scale; };
RWStructuredBuffer<Predicted> prediction : register(u1);

double face(double a, double b, double za, double zb, double oldFlow) {
    precise double depth = max(a,b) - max(za,zb);
    if (depth <= 0.0L) return 0.0L;
    precise double next = oldFlow * damping + gravityRatio * depth * (a-b);
    return next;
}

// 隣接点から流出量を評価する。ここでは水深も面流量も変更しない。
[numthreads(8,8,1)]
void FlowPredict(uint3 id : SV_DispatchThreadID) {
    if (id.x >= cols || id.y >= rows) return;
    uint p = id.y*cols+id.x, count = cols*rows;
    uint ix = count+p+id.y, iy = 2*count+rows+p, iz = 3*count+cols+rows+p;
    precise double h = state[p], z = state[iz], a = z+h;
    precise double left = 0.0L, right = 0.0L, down = 0.0L, up = 0.0L;
    if (id.x>0)
        left = face(state[iz-1]+state[p-1],a,state[iz-1],z,state[ix]);
    if (id.x+1<cols)
        right = face(a,state[iz+1]+state[p+1],z,state[iz+1],state[ix+1]);
    if (id.y>0)
        down = face(state[iz-cols]+state[p-cols],a,state[iz-cols],z,state[iy]);
    if (id.y+1<rows)
        up = face(a,state[iz+cols]+state[p+cols],z,state[iz+cols],state[iy+cols]);
    precise double outgoing = (max(right,0.0L)-min(left,0.0L)+max(up,0.0L)-min(down,0.0L))*ratio;
    Predicted v;
    v.right=right;
    v.up=up;
    v.scale = outgoing>h ? h/max(outgoing,1.e-30L) : 1.0L;
    prediction[p]=v;
}

double limitFlow(double q,uint a,uint b) {
    precise double limited = q * prediction[q>0.0L ? a : b].scale;
    return limited;
}

// 両側のセルは同一の面・同一の流出元を参照し、各面を書き込むのは片側だけ。
[numthreads(8,8,1)]
void FlowApply(uint3 id : SV_DispatchThreadID) {
    if (id.x >= cols || id.y >= rows) return;
    uint p = id.y*cols+id.x, count = cols*rows;
    precise double left = 0.0L, right = 0.0L, down = 0.0L, up = 0.0L;
    if (id.x>0)
        left = limitFlow(prediction[p-1].right,p-1,p);
    if (id.x+1<cols) {
        right = limitFlow(prediction[p].right,p,p+1);
        state[count+p+id.y+1]=right;
    }
    if (id.y>0)
        down = limitFlow(prediction[p-cols].up,p-cols,p);
    if (id.y+1<rows) {
        up = limitFlow(prediction[p].up,p,p+cols);
        state[2*count+rows+p+cols]=up;
    }
    precise double next = state[p]+ratio*(left-right+down-up);
    state[p] = max(next,0.0L);
}
)FLOW";

struct Params {
    UINT cols, rows;
    double ratio, gravityRatio, damping;
};
static_assert(sizeof(Params)==32);

struct Grid {
    UINT cells=0, words=0;
    std::vector<double> host;
    ComPtr<ID3D11Buffer> state, scratch, readback;
    ComPtr<ID3D11UnorderedAccessView> stateView, scratchView;
};

struct Solver {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11ComputeShader> predict, apply;
    ComPtr<ID3D11Buffer> params;
    Grid grid;

    bool init() {
        if (device.Get()==G.d.Get()) return true;
        D3D11_FEATURE_DATA_DOUBLES caps{};
        if (FAILED(G.d->CheckFeatureSupport(D3D11_FEATURE_DOUBLES,&caps,sizeof(caps))) ||
            !caps.DoublePrecisionFloatShaderOps) {
            g_err="浅水のGPU計算には倍精度対応が必要です"; return false;
        }
        const std::vector<uint8_t> text(source, source+sizeof(source)-1);
        const uint64_t hash=fnv1a(text.data(), text.size());
        auto compile=[&](const char* entry, ComPtr<ID3D11ComputeShader>& shader) {
            auto blob=loadOrCompile(text,hash,cacheDir(),entry,"cs_5_0");
            return !blob.empty() && !bad(G.d->CreateComputeShader(blob.data(),blob.size(),nullptr,
                                      shader.ReleaseAndGetAddressOf()),"浅水の倍精度シェーダー");
        };
        if (!compile("FlowPredict",predict) || !compile("FlowApply",apply)) return false;
        D3D11_BUFFER_DESC b{};
        b.ByteWidth=sizeof(Params); b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if (bad(G.d->CreateBuffer(&b,nullptr,params.ReleaseAndGetAddressOf()),"浅水の定数")) return false;
        device=G.d;
        grid={};
        return true;
    }

    bool allocate(UINT cells, UINT words) {
        if (grid.cells==cells && grid.words==words) return true;
        Grid next;
        next.cells=cells; next.words=words; next.host.resize(words);
        auto buffer=[&](UINT size, UINT stride, ComPtr<ID3D11Buffer>& dest,
                        ComPtr<ID3D11UnorderedAccessView>& view) {
            D3D11_BUFFER_DESC b{};
            b.ByteWidth=size*stride;
            b.StructureByteStride=stride; b.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
            b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            return !bad(G.d->CreateBuffer(&b,nullptr,&dest),"浅水の格子") &&
                   !bad(G.d->CreateUnorderedAccessView(dest.Get(),nullptr,&view),"浅水の格子の入出力");
        };
        if (!buffer(words,sizeof(double),next.state,next.stateView) ||
            !buffer(cells,3*sizeof(double),next.scratch,next.scratchView)) return false;
        D3D11_BUFFER_DESC b{};
        b.ByteWidth=(words-cells)*sizeof(double);
        b.Usage=D3D11_USAGE_STAGING; b.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        if (bad(G.d->CreateBuffer(&b,nullptr,&next.readback),"浅水の読み出し領域")) return false;
        grid=std::move(next);
        return true;
    }

    bool dispatch(const Params& args, int steps, double* h, double* qx, double* qy, const double* bed,
                  bool reuse=false, UINT* sent=nullptr) {
        const UINT n=args.cols*args.rows, nx=n+args.rows, ny=n+args.cols;
        if (!init() || !allocate(n, 2*n+nx+ny)) return false;
        auto* v=grid.host.data();
        auto* c=G.c.Get();
        if(!reuse) {
            memcpy(v,h,n*sizeof(double));
            memcpy(v+n,qx,nx*sizeof(double));
            memcpy(v+n+nx,qy,ny*sizeof(double));
            memcpy(v+n+nx+ny,bed,n*sizeof(double));
            c->UpdateSubresource(grid.state.Get(),0,nullptr,v,0,0);
            if(sent)*sent+=grid.words*8;
        } else {
            // 水面の連続更新では前回の結果がGPUに残る。雨や足跡などの変更だけを送る。
            auto update=[&](UINT at,UINT len,const double* src){
                if(memcmp(v+at,src,len*8)==0)return;
                D3D11_BOX box{at*8,0,0,(at+len)*8,1,1};
                c->UpdateSubresource(grid.state.Get(),0,&box,src,0,0);
                memcpy(v+at,src,len*8);
                if(sent)*sent+=len*8;
            };
            update(0,n,h); update(n,nx,qx); update(n+nx,ny,qy); update(n+nx+ny,n,bed);
        }
        c->UpdateSubresource(params.Get(),0,nullptr,&args,0,0);
        ID3D11UnorderedAccessView* views[]={grid.stateView.Get(),grid.scratchView.Get()};
        c->CSSetUnorderedAccessViews(0,2,views,nullptr);
        c->CSSetConstantBuffers(0,1,params.GetAddressOf());
        UINT x=(args.cols+7)/8, y=(args.rows+7)/8;
        for (int j=0; j<steps; ++j) {
            c->CSSetShader(predict.Get(),nullptr,0); c->Dispatch(x,y,1);
            c->CSSetShader(apply.Get(),nullptr,0); c->Dispatch(x,y,1);
        }
        views[0]=views[1]=nullptr;
        c->CSSetUnorderedAccessViews(0,2,views,nullptr);
        ID3D11Buffer* empty=nullptr;
        c->CSSetConstantBuffers(0,1,&empty);
        c->CSSetShader(nullptr,nullptr,0);
        return true;
    }

    bool advance(const Params& args, int steps, double* h, double* qx, double* qy, const double* bed) {
        if (!dispatch(args,steps,h,qx,qy,bed)) return false;
        const UINT n=args.cols*args.rows, nx=n+args.rows, ny=n+args.cols;
        auto* c=G.c.Get();
        // 床は不変。複数の細分ステップをまとめ、転送と同期は1回ずつにする。
        D3D11_BOX box{0,0,0,UINT((n+nx+ny)*sizeof(double)),1,1};
        c->CopySubresourceRegion(grid.readback.Get(),0,0,0,0,grid.state.Get(),0,&box);
        D3D11_MAPPED_SUBRESOURCE map{};
        if (bad(c->Map(grid.readback.Get(),0,D3D11_MAP_READ,0,&map),"浅水の読み出し")) return false;
        const auto* p=static_cast<const double*>(map.pData);
        memcpy(h,p,n*sizeof(double));
        memcpy(qx,p+n,nx*sizeof(double));
        memcpy(qy,p+n+nx,ny*sizeof(double));
        c->Unmap(grid.readback.Get(),0);
        return true;
    }
};
} // namespace flow_compute

API int hr_flow_advance(int cols, int rows, double* h, double* qx, double* qy, const double* bed,
                        double ratio, double gravityRatio, double damping, int steps) try {
    if (!G.d || !G.c || !G.blend || !curScene()) {
        g_err="浅水のGPU計算には描画の初期化が必要です"; return 0;
    }
    if (cols<1 || cols>256 || rows<1 || rows>256 || steps<1 || steps>65536 ||
        !h || !qx || !qy || !bed || !std::isfinite(ratio) || !std::isfinite(gravityRatio) ||
        !std::isfinite(damping) || ratio<=0. || gravityRatio<=0. || damping<0. || damping>1.) {
        g_err="浅水のGPU計算条件が範囲外です"; return 0;
    }
    static flow_compute::Solver solver;
    return solver.advance({UINT(cols),UINT(rows),ratio,gravityRatio,damping},steps,h,qx,qy,bed);
} catch (...) {
    g_err="浅水のGPU作業領域を確保できません"; return 0;
}
