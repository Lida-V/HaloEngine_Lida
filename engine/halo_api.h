// Copyright (c) 2026 Lida
// 公開する関数の印。Windows・Linux・macOS で同じソースを使う（OS03）。
#pragma once
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
