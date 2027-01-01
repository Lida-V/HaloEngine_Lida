// Copyright (c) 2026 Lida
// halo package が作るゲームの起動用exe（GB01）。どのゲームでも同じ物を使い、題名とアイコンは build が書き込む。
// 隣の data フォルダにある Python を同じ処理の中で動かす。入っているPythonや環境変数には触れない。読み込みの間は小さい窓を出す。
#define UNICODE
#define _UNICODE
#define NOMINMAX
#include <windows.h>
#include <string>
#include <thread>
#include <atomic>
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")

// 2つのGPUがあるノートPCで、速い方を使う
extern "C" { __declspec(dllexport) DWORD NvOptimusEnablement = 1; __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1; }

static std::wstring title;
static std::atomic<bool> finished{false};
static HWND splash = nullptr;
static ULONGLONG began = 0;

static std::wstring readText(const std::wstring& path) {
  HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
  if (f == INVALID_HANDLE_VALUE) return L"";
  char b[1024]; DWORD n = 0; ReadFile(f, b, sizeof(b), &n, nullptr); CloseHandle(f);
  wchar_t w[1024]; int k = MultiByteToWideChar(CP_UTF8, 0, b, (int)n, w, 1023);
  std::wstring s(w, k > 0 ? k : 0);
  while (!s.empty() && (s.back() == L'\n' || s.back() == L'\r' || s.back() == L' ')) s.pop_back();
  return s;
}

static LRESULT CALLBACK splashProc(HWND h, UINT m, WPARAM w, LPARAM l) {
  if (m == WM_TIMER) { InvalidateRect(h, nullptr, FALSE); return 0; }
  if (m == WM_CLOSE) return 0;            // 読み込みの途中では閉じない（終えるときは本体が閉じる）
  if (m == WM_ERASEBKGND) return 1;
  if (m == WM_PAINT) {
    PAINTSTRUCT p; HDC out = BeginPaint(h, &p); RECT r; GetClientRect(h, &r);
    HDC d = CreateCompatibleDC(out); HBITMAP b = CreateCompatibleBitmap(out, r.right, r.bottom); HGDIOBJ keep = SelectObject(d, b);
    HBRUSH back = CreateSolidBrush(RGB(24, 28, 40)); FillRect(d, &r, back); DeleteObject(back);
    int dpi = GetDpiForWindow(h); auto px = [&](int v) { return MulDiv(v, dpi, 96); };
    SetBkMode(d, TRANSPARENT);
    auto line = [&](const std::wstring& s, int y, int size, int weight, COLORREF c) {
      HFONT f = CreateFontW(-px(size), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Yu Gothic UI");
      HGDIOBJ o = SelectObject(d, f); SetTextColor(d, c); RECT q{px(24), px(y), r.right - px(24), px(y + size * 2)};
      DrawTextW(d, s.c_str(), -1, &q, DT_CENTER | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX); SelectObject(d, o); DeleteObject(f); };
    line(title, 42, 24, FW_SEMIBOLD, RGB(245, 246, 250));
    line(L"読み込んでいます", 100, 13, FW_NORMAL, RGB(168, 176, 196));
    int x0 = px(60), x1 = r.right - px(60), y = px(146), wide = (x1 - x0) / 4;
    HBRUSH rail = CreateSolidBrush(RGB(50, 57, 78)), bar = CreateSolidBrush(RGB(126, 170, 255));
    RECT a{x0, y, x1, y + px(3)}; FillRect(d, &a, rail);
    double t = (GetTickCount64() - began) / 1400.0; t -= (long long)t; int at = x0 + (int)((x1 - x0 + wide) * t) - wide;
    RECT c{at > x0 ? at : x0, y, at + wide < x1 ? at + wide : x1, y + px(3)}; if (c.right > c.left) FillRect(d, &c, bar);
    DeleteObject(rail); DeleteObject(bar);
    BitBlt(out, 0, 0, r.right, r.bottom, d, 0, 0, SRCCOPY); SelectObject(d, keep); DeleteObject(b); DeleteDC(d); EndPaint(h, &p); return 0;
  }
  return DefWindowProcW(h, m, w, l);
}

static BOOL CALLBACK otherWindow(HWND h, LPARAM found) {
  DWORD id = 0; GetWindowThreadProcessId(h, &id);
  if (id == GetCurrentProcessId() && h != splash && IsWindowVisible(h) && !(GetWindowLongW(h, GWL_EXSTYLE) & WS_EX_TOOLWINDOW)) { *(bool*)found = true; return FALSE; }
  return TRUE;
}

// ゲームの窓が出たら閉じる
static void showSplash(HINSTANCE me) {
  WNDCLASSW c{}; c.lpfnWndProc = splashProc; c.hInstance = me; c.lpszClassName = L"HaloLoading"; c.hCursor = LoadCursorW(nullptr, IDC_APPSTARTING); c.hIcon = LoadIconW(me, MAKEINTRESOURCEW(1));
  RegisterClassW(&c);
  int dpi = GetDpiForSystem(), w = MulDiv(460, dpi, 96), h = MulDiv(190, dpi, 96);
  splash = CreateWindowExW(0, c.lpszClassName, title.c_str(), WS_POPUP, (GetSystemMetrics(SM_CXSCREEN) - w) / 2, (GetSystemMetrics(SM_CYSCREEN) - h) / 2, w, h, nullptr, nullptr, me, nullptr);
  if (!splash) return;
  SetTimer(splash, 1, 33, nullptr); ShowWindow(splash, SW_SHOW);
  while (!finished) {
    MSG m; while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&m); DispatchMessageW(&m); }
    bool game = false; EnumWindows(otherWindow, (LPARAM)&game); if (game) break;
    MsgWaitForMultipleObjects(0, nullptr, FALSE, 30, QS_ALLINPUT);
  }
  DestroyWindow(splash); splash = nullptr;
}

static int fail(const std::wstring& why) {
  finished = true; if (!GetEnvironmentVariableW(L"HALO_GAME_TEST", nullptr, 0)) MessageBoxW(nullptr, (why + L"\n\nフォルダごと置き直すと直ることがあります。").c_str(), title.empty() ? L"起動できません" : title.c_str(), MB_ICONERROR | MB_SETFOREGROUND); return 1;
}

int WINAPI wWinMain(HINSTANCE me, HINSTANCE, PWSTR, int) {
  wchar_t path[32768]; DWORD n = GetModuleFileNameW(nullptr, path, 32768); std::wstring exe(path, n), home = exe.substr(0, exe.find_last_of(L'\\')), data = home + L"\\data", run = data + L"\\runtime";
  title = readText(data + L"\\title.txt"); began = GetTickCount64();
  if (title.empty()) return fail(L"data フォルダが見つかりません。exe だけを別の場所へ移すと動きません。");
  // ほかで入れたPythonの設定を読まない
  for (const wchar_t* k : {L"PYTHONHOME", L"PYTHONPATH", L"PYTHONSTARTUP", L"PYTHONINSPECT", L"PYTHONOPTIMIZE", L"PYTHONWARNINGS", L"PYTHONVERBOSE", L"PYTHONDEBUG", L"PYTHONNOUSERSITE", L"PYTHONUSERBASE"}) SetEnvironmentVariableW(k, nullptr);
  SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS); AddDllDirectory(run.c_str());
  WIN32_FIND_DATAW q; std::wstring lib; HANDLE f = FindFirstFileW((run + L"\\python3??*.dll").c_str(), &q);
  if (f != INVALID_HANDLE_VALUE) { do { if (lstrcmpiW(q.cFileName, L"python3.dll")) lib = q.cFileName; } while (FindNextFileW(f, &q)); FindClose(f); }
  if (lib.empty()) return fail(L"実行に必要なファイル（data\\runtime）が足りません。");
  LoadLibraryExW((run + L"\\vcruntime140.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  LoadLibraryExW((run + L"\\vcruntime140_1.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  HMODULE py = LoadLibraryExW((run + L"\\" + lib).c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  auto start = py ? (int (*)(int, wchar_t**))GetProcAddress(py, "Py_Main") : nullptr;
  if (!start) return fail(L"実行に必要なファイル（data\\runtime）を読み込めません。");
  std::thread wait; if (!GetEnvironmentVariableW(L"HALO_GAME_TEST", nullptr, 0)) wait = std::thread(showSplash, me);
  std::wstring a0 = exe, a1 = L"-I", a2 = L"-B", a3 = L"-X", a4 = L"utf8", a5 = data + L"\\app\\start.pyc"; wchar_t* v[] = {&a0[0], &a1[0], &a2[0], &a3[0], &a4[0], &a5[0], nullptr};
  int r = start(6, v); finished = true; if (wait.joinable()) wait.join();
  if (r && r != 3) return fail(L"起動できませんでした（番号 " + std::to_wstring(r) + L"）。");      // 3 は、本体が理由を出した後
  return r;
}
