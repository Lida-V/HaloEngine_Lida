// 連続出力用。描画と同じスレッドでコピーを積み、後続の描画を送ってから前の画像を読む。
// スロットは出力列ごとに所有する。ウィンドウ表示用の補間コマは記録しない。
struct ReadSlot {
  ComPtr<ID3D11Texture2D> stage;
  int capacityW=0, capacityH=0;
  int width=0, height=0;
  bool pending=false;
  PTP_WORK work=nullptr;
  const uint8_t* source=nullptr;
  uint8_t* target=nullptr;
  size_t pitch=0;
  LONG next=0;

  ~ReadSlot() { if (work) CloseThreadpoolWork(work); }
  template<bool stream> void rows() {
    // 呼び出し元も最後まで参加する。補助スレッドはGPUのコンテキストに触れない。
    constexpr int block=32;
    for (;;) {
      int first=InterlockedExchangeAdd(&next,block);
      if (first>=height) return;
      int end=std::min(first+block,height);
      for (int y=first;y<end;y++)
        rgbRow<stream>(source+(size_t)y*pitch,target+(size_t)y*width*3,width);
    }
  }
  void convert() {
#if defined(_M_X64)
    // 全行の書き込み先が16バイト境界にある場合だけキャッシュを経由せずに書く。
    // 補助側も含め各スレッドで書き込みを完了してから画像を返す。
    if (width%16==0 && reinterpret_cast<uintptr_t>(target)%16==0) {
      rows<true>();
      _mm_sfence();
      return;
    }
#endif
    rows<false>();
  }
  static void CALLBACK assist(PTP_CALLBACK_INSTANCE,void* context,PTP_WORK) {
    static_cast<ReadSlot*>(context)->convert();
  }
};

API int hr_read_push(ReadSlot** handle, int* size) {
  if (!handle || !size || G.rtIdx<0) return 0;
  if (!*handle) *handle=new(std::nothrow) ReadSlot;
  if (!*handle) return 0;
  auto& slot=**handle;
  if (slot.pending) return 0;
  auto& pic=scaleOutput.mode ? scaleOutput.out : G.rtCache[G.rtIdx].out;
  if (!pic.t) return 0;
  if (!slot.stage || slot.capacityW<pic.w || slot.capacityH<pic.h) {
    D3D11_TEXTURE2D_DESC desc{};
    pic.t->GetDesc(&desc);
    desc.Usage=D3D11_USAGE_STAGING;
    desc.BindFlags=desc.MiscFlags=0;
    desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
    if (bad(G.d->CreateTexture2D(&desc,nullptr,slot.stage.ReleaseAndGetAddressOf()),
            "連続出力用の画像を確保できません")) return 0;
    slot.capacityW=pic.w;
    slot.capacityH=pic.h;
  }
  G.c->OMSetRenderTargets(0,nullptr,nullptr);
  // 小さい画像は左上に転送する。読み出しは実寸と転送先の行間隔を使う。
  if (slot.capacityW==pic.w && slot.capacityH==pic.h)
    G.c->CopyResource(slot.stage.Get(),pic.t.Get());
  else
    G.c->CopySubresourceRegion(slot.stage.Get(),0,0,0,0,pic.t.Get(),0,nullptr);
  size[0]=slot.width=pic.w;
  size[1]=slot.height=pic.h;
  slot.pending=true;
  return 1;
}

API int hr_read_pop(ReadSlot* slot, int w, int h, uint8_t* pixels) {
  if (!pixels || !slot || !slot->pending || w!=slot->width || h!=slot->height) return 0;
  // 大きい画像だけ32行ずつ分担する。作業の準備はMapの前に済ませる。
  const bool large=(size_t)w*h>=2000000 && h>=128;
  if (large && !slot->work)
    slot->work=CreateThreadpoolWork(ReadSlot::assist,slot,nullptr);
  D3D11_MAPPED_SUBRESOURCE data{};
  if (bad(G.c->Map(slot->stage.Get(),0,D3D11_MAP_READ,0,&data),"連続出力を読み出せません")) return 0;
  if (large && slot->work) {
    slot->source=static_cast<const uint8_t*>(data.pData);
    slot->target=pixels;
    slot->pitch=data.RowPitch;
    slot->next=0;
    // フルHDは補助1本。4Kでも合流時の待ちが増えないよう補助は2本まで。
    static const unsigned cpus=std::thread::hardware_concurrency();
    const int helpers=(h>=512 && cpus>=6 && (size_t)w*h>=3600000) ? 2 : 1;
    for (int i=0;i<helpers;i++) SubmitThreadpoolWork(slot->work);
    slot->convert();
    // 未開始なら取り消す。実行中なら終了を待ってから転送元を解放する。
    WaitForThreadpoolWorkCallbacks(slot->work,TRUE);
    slot->source=nullptr;
    slot->target=nullptr;
  } else {
    for (int y=0;y<h;y++)
      rgbRow((const uint8_t*)data.pData+(size_t)y*data.RowPitch,pixels+(size_t)y*w*3,w);
  }
  G.c->Unmap(slot->stage.Get(),0);
  slot->pending=false;
  return 1;
}

API void hr_read_free(ReadSlot* slot) { delete slot; }
