// 窓に出して動かす部分。描いた絵をそのまま画面へ送り、鍵盤とマウスを読む。
// Copyright (c) 2026 Lida
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstring>
#pragma comment(lib, "user32.lib")
#define API extern "C" __declspec(dllexport)
using Microsoft::WRL::ComPtr;
IUnknown* hc_swap_device();
bool hc_present12(IDXGISwapChain3*,ID3D11Texture2D*);
ID3D11Device* hc_device(); ID3D11DeviceContext* hc_context(); ID3D11Texture2D* hc_picture(int* w, int* h);   // halo_core.cpp

struct Input { uint8_t down[256], hit[256]; float dx, dy, wheel; int left, right, w, h, closed, focused; };   // down 押している、hit 前回から押された
static struct Win { HWND h = 0; ComPtr<IDXGISwapChain3> s; Input in{}; POINT at{}; bool inside = false; int w = 0, height = 0; } W;

#include "halo_reflex.inl"

static LRESULT CALLBACK proc(HWND h, UINT m, WPARAM a, LPARAM b) {
  auto& i = W.in;
  switch (m) {
    case WM_CLOSE: i.closed = 1; return 0;
    case WM_KEYDOWN: case WM_SYSKEYDOWN: if (a < 256) { if (!i.down[a]) i.hit[a] = 1; i.down[a] = 1; } if (m == WM_KEYDOWN) return 0; break;
    case WM_KEYUP: case WM_SYSKEYUP: if (a < 256) i.down[a] = 0; break;
    case WM_KILLFOCUS: memset(i.down, 0, 256); i.left = i.right = i.focused = 0; ReleaseCapture(); return 0;
    case WM_SETFOCUS: i.focused = 1; return 0;
    case WM_LBUTTONDOWN: i.left = 1; SetCapture(h); W.at = {GET_X_LPARAM(b), GET_Y_LPARAM(b)}; return 0;
    case WM_RBUTTONDOWN: i.right = 1; SetCapture(h); W.at = {GET_X_LPARAM(b), GET_Y_LPARAM(b)}; return 0;
    case WM_LBUTTONUP: i.left = 0; if (!i.right) ReleaseCapture(); return 0;
    case WM_RBUTTONUP: i.right = 0; if (!i.left) ReleaseCapture(); return 0;
    case WM_MOUSEMOVE: { POINT p{GET_X_LPARAM(b), GET_Y_LPARAM(b)}; if (i.left || i.right) { i.dx += p.x - W.at.x; i.dy += p.y - W.at.y; } W.at = p; return 0; }
    case WM_MOUSEWHEEL: i.wheel += GET_WHEEL_DELTA_WPARAM(a) / 120.f; return 0;
    case WM_SIZE: if (LOWORD(b) >= 64 && HIWORD(b) >= 64) { i.w = LOWORD(b); i.h = HIWORD(b); } return 0;
    case WM_ERASEBKGND: return 1;
  }
  return DefWindowProcW(h, m, a, b);
}

API void hw_close() { hw_reflex_mode(0); W.s = nullptr; if (W.h) DestroyWindow(W.h); W = {}; }

// show=0 は非表示、2 はフォーカスを奪わない表示計測用
API int hw_open(int w, int h, const wchar_t* title, int show) {
  hw_close(); if (!hc_device()) return 0; SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
  static bool once = false; if (!once) { WNDCLASSW c{}; c.lpfnWndProc = proc; c.hInstance = GetModuleHandleW(0); c.lpszClassName = L"LidaHalo"; c.hCursor = LoadCursorW(0, (LPCWSTR)IDC_ARROW); once = RegisterClassW(&c) != 0; }
  RECT r{0, 0, w, h}; AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE); W.h = CreateWindowW(L"LidaHalo", title, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, 0, 0, GetModuleHandleW(0), 0); if (!W.h) return 0;
  GetClientRect(W.h, &r); W.w = r.right; W.height = r.bottom; W.in.w = W.w; W.in.h = W.height;
  ComPtr<IDXGIDevice> d; ComPtr<IDXGIAdapter> a; ComPtr<IDXGIFactory2> f; ComPtr<IDXGISwapChain1> s; if (FAILED(hc_device()->QueryInterface(IID_PPV_ARGS(&d))) || FAILED(d->GetAdapter(&a)) || FAILED(a->GetParent(IID_PPV_ARGS(&f)))) return 0;
  DXGI_SWAP_CHAIN_DESC1 q{}; q.Width = W.w; q.Height = W.height; q.Format = DXGI_FORMAT_R8G8B8A8_UNORM; q.SampleDesc.Count = 1; q.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; q.BufferCount = 2; q.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
  if (FAILED(f->CreateSwapChainForHwnd(hc_swap_device(), W.h, &q, 0, 0, &s)) || FAILED(s.As(&W.s))) { hw_close(); return 0; }
  f->MakeWindowAssociation(W.h, DXGI_MWA_NO_ALT_ENTER);
  if (show==2) ShowWindow(W.h, SW_SHOWNOACTIVATE);
  else if (show) { ShowWindow(W.h, SW_SHOW); SetForegroundWindow(W.h); }
  return 1;
}

API int hw_poll(Input* o) {   // 前回からの入力を返し、たまった分を消す
  MSG m; while (PeekMessageW(&m, 0, 0, 0, PM_REMOVE)) { TranslateMessage(&m); DispatchMessageW(&m); }
  reflexInput();
  *o = W.in; memset(W.in.hit, 0, 256); W.in.dx = W.in.dy = W.in.wheel = 0; return W.h != 0;
}
API void hw_title(const wchar_t* t) { if (W.h) SetWindowTextW(W.h, t); }
API int hw_minimized() { return W.h && IsIconic(W.h); }
// 排他的な全画面切替は使わず、現在のモニターを覆う。復帰寸法はクライアント領域。
API int hw_mode(int full, int w, int h) {
  if(!W.h || w<64 || h<64) return 0;
  MONITORINFO m{sizeof(m)};
  if(!GetMonitorInfoW(MonitorFromWindow(W.h,MONITOR_DEFAULTTONEAREST),&m)) return 0;
  DWORD style=full ? WS_POPUP : WS_OVERLAPPEDWINDOW;
  RECT r{0,0,w,h};
  if(full) r=m.rcMonitor;
  else {
    AdjustWindowRect(&r,style,FALSE);
    OffsetRect(&r,(m.rcWork.left+m.rcWork.right-r.right-r.left)/2,
                  (m.rcWork.top+m.rcWork.bottom-r.bottom-r.top)/2);
  }
  SetWindowLongPtrW(W.h,GWL_STYLE,style|(GetWindowLongPtrW(W.h,GWL_STYLE)&WS_VISIBLE));
  return SetWindowPos(W.h,0,r.left,r.top,r.right-r.left,r.bottom-r.top,
                      SWP_NOACTIVATE|SWP_NOZORDER|SWP_FRAMECHANGED)!=0;
}
API int hw_stats(unsigned* counters) {
  DXGI_FRAME_STATISTICS f{};
  if(!W.s || W.s->GetFrameStatistics(&f)!=S_OK || !f.PresentCount) return 0;
  counters[0]=f.PresentCount;
  counters[1]=f.PresentRefreshCount;
  return 1;
}

// 引き渡した番号と実際に表示された番号を分ける。統計の切れ目をまたいで時刻を推定しない。
API int hw_timeline(int64_t* data) {
  UINT last = 0;
  if (!data || !W.s || FAILED(W.s->GetLastPresentCount(&last))) return -1;
  data[0] = last;
  DXGI_FRAME_STATISTICS f{};
  HRESULT hr = W.s->GetFrameStatistics(&f);
  if (hr == DXGI_ERROR_FRAME_STATISTICS_DISJOINT) return 0;
  if (hr != S_OK) return -1;
  if (!f.PresentCount || !f.SyncQPCTime.QuadPart) return 0;
  data[1] = f.PresentCount;
  data[2] = f.PresentRefreshCount;
  data[3] = f.SyncRefreshCount;
  data[4] = f.SyncQPCTime.QuadPart;
  return 1;
}

API int hw_show(int vsync) {  // 直前に描いた絵を出す。大きさは描いた絵に合わせる
  int w, h; auto* p = hc_picture(&w, &h); if (!W.s || !p) return 0;
  if (w != W.w || h != W.height) { hc_context()->ClearState(); if (FAILED(W.s->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0))) return 0; W.w = w; W.height = h; }
  if(hc_swap_device()!=hc_device()) return hc_present12(W.s.Get(),p) && SUCCEEDED(present(vsync?1:0));
  ComPtr<ID3D11Texture2D> b; if (FAILED(W.s->GetBuffer(0, IID_PPV_ARGS(&b)))) return 0; hc_context()->CopyResource(b.Get(), p); return SUCCEEDED(present(vsync ? 1 : 0));
}
