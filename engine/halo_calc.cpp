// Copyright (c) 2026 Lida
// 描画を含まない計算だけの共有ライブラリ（OS03）。揺れ・表情・空・草木の表は、それぞれの .cpp を一緒に組み込む。
// Windows は同じソースを halo_core.dll に含める。作り方は engine/build_calc.py。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "halo_api.h"

static std::string g_err;
API const char* hc_error() { return g_err.c_str(); }
API int hc_calc() { return 1; }   // 計算だけの版の番号。関数や引数の並びを変えたら上げる

#include "halo_tree.inl"
#include "crest_sheet.inl"
