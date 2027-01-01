# Custom Build Guide / カスタムビルドガイド

[English](#english) | [日本語](#日本語)

Full source code for LidaHaloEngine's native libraries and shaders (`engine/`) is included so you can inspect, customize, and rebuild rendering, physics, audio, and cross-platform calculation modules yourself.

`engine/` のネイティブライブラリおよびシェーダーのソースコードを同梱しているため、描画・物理・音響・クロスプラットフォーム計算モジュールを自由に改変・再ビルドできます。

---

## English

### Prerequisites

| Target | Required Tools |
|---|---|
| **Windows Core DLLs & Launcher** | Visual Studio 2022 (or Build Tools) with **Desktop development with C++** (`vswhere.exe` + `vcvars64.bat`, C++17 / C11) |
| **Linux / macOS Native Libs** | `g++` / `clang++` (`c++`), `cc`, `pthread` (macOS: Xcode Command Line Tools via `xcode-select --install`) |
| **Cross-Platform Calc Libs** | Optional Zig toolchain (for `--cross` from Windows) or native compiler on each target OS |
| **SDL_GPU Shaders (SPIR-V)** | `dxc` (DirectX Shader Compiler) in `PATH` or `$VULKAN_SDK/bin/dxc` |
| **Optional Rust Modules** | `rustc` / Cargo (set `HALO_RUSTC` or add to `PATH`) |
| **Python Runtime** | Python 3.11+ with NumPy, SciPy, Pillow, OpenCV |

---

### 1. Windows Core Rendering DLL (`bin/halo_core.dll`)

Run after editing `engine/halo_core.cpp`, `halo_instances.cpp`, `halo_sway.cpp`, `halo_shape.cpp`, `halo_sky.cpp`, `halo_sound.cpp`, `halo_hud.cpp`, `halo_window.cpp`, or included `.inl` / `.h` files:

```powershell
engine\build.cmd          # Standard build -> bin/halo_core.dll (plus SDK build if optional SDKs exist)
engine\build.cmd min      # Minimal runtime DLL only -> bin/halo_core.dll
```

> **Note:** If a running process locks `bin/halo_core.dll`, `build.cmd` automatically renames the old DLL to `*.old` and moves the new one into place. Old `*.old` files are cleaned on the next build.

---

### 2. Shaders (Direct3D 11 & SDL_GPU)

Whenever you modify HLSL shaders (`engine/shaders.hlsl`, `lighting_post.hlsl`, `moving_bounce.hlsl`, `wave_surface.hlsl`, `vfx.hlsl`, `temporal.hlsl`, or `engine/fsr1/`):

- **Windows D3D11 Precompiled Shader Bundle (`bin/gpu/win32-amd64/d3d11.zip`):**
  ```powershell
  python -m halo.win_shaders
  ```
  Run this after editing any D3D11 HLSL source or changing DLL shader compile flags so startup does not wait for cold shader compilation.
  To force full O3 optimization during authoring, set `HALO_SHADER_O3=1` (otherwise the engine uses fast compile flags automatically).

- **Cross-Platform SDL_GPU Shader Bundle (`bin/gpu/shaders.bin`):**
  ```powershell
  python engine/build_gpu.py shaders
  ```
  On Linux/macOS, ensure `dxc` is available in `PATH` or via `VULKAN_SDK`.
  If you omit this step after editing HLSL, the SDL_GPU renderer will refuse to start with an outdated-shader error.

- **SDL_GPU Native Library (`engine/halo_gpu.cpp`):**
  ```powershell
  python engine/build_gpu.py library
  ```
  Whenever you update `hr_update` / `hr_update_part` or shader constant layouts in `engine/halo_core.cpp`, apply the matching change to `engine/halo_gpu.cpp` and rebuild the SDL_GPU library.

> **Shader Constraints for SDL_GPU Compatibility:**
> - Keep `PSMain` constant buffers at **≤ 4** and sampled textures at **≤ 16** (samplers **≤ 8**).
> - Prefer `StructuredBuffer` over typed `Buffer` for cross-compilation.
> - Apply `precise` to intermediate variables, not function return values.

---

### 3. Cross-Platform Calculation Libraries (`bin/calc/<OS>-<CPU>/`)

If you edit calculation sources (`halo_tree.inl`, `halo_shape.cpp`, `halo_sway.cpp`, `live_pose.inl`, `halo_sky.cpp`, `halo_instances.cpp`, `crest_sheet.inl`, `halo_calc.cpp`, or `halo_api.h`):

```bash
# On Linux or macOS (builds for current OS/CPU):
python3 engine/build_calc.py

# Or cross-compile Linux x64 and macOS arm64 from Windows (requires Zig):
python engine/build_calc.py --cross

# Output to a custom staging folder without overwriting bin/calc/:
python engine/build_calc.py --out path/to/output
```

---

### 4. Secondary Native DLLs & Launchers

#### Windows (MSVC)

| Script | Output | Purpose |
|---|---|---|
| `engine\build_audio.cmd` | `bin\halo_audio_mix.dll` (+ `NOTICE.txt`) | Spatial audio mixing, echo, and PFFFT FFT |
| `engine\build_rubble.cmd` | `bin\halo_rubble.dll` | Building demolition / rubble simulation |
| `engine\build_pierce.cmd` | `bin\halo_pierce.dll` | Fast mesh penetration / pierce checks |
| `engine\build_scan.cmd` | `bin\halo_scan.dll` | Geometry scan helper |
| `engine\build_launcher.cmd` | `bin\launcher\halo_launcher.exe` | Standalone Windows app launcher used by `halo package` |
| `engine\build_contact.cmd` | `halo_contact.dll` | Local cloth/body contact solver |
| `engine\build_geo.cmd` | `halo_meshopt.dll` + `halo_contact.dll` | Mesh simplification & contact solver |
| `engine\build_trace.cmd` | `halo_trace.dll` + `rays.dxil` | DXR ray-tracing lighting helper (requires `dxc`) |
| `engine\build_arcscan.cmd` | `halo_arcscan3.dll` | Arc scan geometry helper |
| `engine\build_studio_path.cmd` | `studio.dll` + `studio.dxil` | Path-traced lighting preview helper |
| `engine\build_studio_pose.cmd` | `studio_pose.dll` | Studio pose solver helper |

#### Linux & macOS

```bash
# Build native contact, rubble, pierce, scan, audio, footprint, and sound libs:
python3 engine/build_native.py

# Build a single library (e.g. contact):
python3 engine/build_native.py contact

# Build macOS arm64 standalone launcher (bin/launcher/darwin-arm64/halo_launcher):
sh engine/build_launcher_mac.sh
```

---

### 5. Optional Rust & ModelKit Builds

| Script | Source | Notes |
|---|---|---|
| `python engine/build_rs.py` | `engine/halo_rs.rs` | Optional Rust compute library (`--linux`, `--macos`, `--compare-only`). Uses `HALO_RUSTC` or `PATH`. |
| `python engine/build_cad_edges.py` | `engine/cad_edges.rs` | Optional Rust CAD edge checker |
| `python engine/build_modelkit.py` | `halo/modeling/`, `halo/kit/` | Package ModelKit Python zipapp |
| `python engine/build_modelkit_live.py` | `engine/modelkit_live.c` | Build ModelKit CPU live player |

---

### 6. Verifying Your Build

After rebuilding any DLL, shared library, or shader bundle, always verify with `doctor`:

```powershell
python -m halo doctor --run
python -m halo doctor --only movie --run   # Verify a single feature
```

On Windows, you can also compare the SDL_GPU backend against Direct3D 11 by setting:

```powershell
$env:HALO_RENDER="sdl"
python -m halo doctor --run
```

---

## 日本語

### 必要なツール

| 対象 | 必要な環境 |
|---|---|
| **Windows コア DLL・ランチャー** | Visual Studio 2022（または Build Tools）の **C++ によるデスクトップ開発**（`vswhere.exe` / `vcvars64.bat`、C++17 / C11） |
| **Linux / macOS ネイティブ版** | `g++` / `clang++`（`c++`）、`cc`、`pthread`（macOS は `xcode-select --install`） |
| **クロスプラットフォーム計算版** | 各 OS のネイティブコンパイラ、または Windows 上での `--cross` 用 Zig |
| **SDL_GPU シェーダー（SPIR-V）** | `PATH` または `$VULKAN_SDK/bin/dxc` の `dxc` |
| **任意の Rust モジュール** | `rustc` / Cargo（`HALO_RUSTC` 環境変数または `PATH`） |
| **Python 実行環境** | Python 3.11 以上（NumPy、SciPy、Pillow、OpenCV） |

---

### 1. Windows 描画コア DLL（`bin/halo_core.dll`）

`engine/halo_core.cpp`・`halo_instances.cpp`・`halo_sway.cpp`・`halo_shape.cpp`・`halo_sky.cpp`・`halo_sound.cpp`・`halo_hud.cpp`・`halo_window.cpp` や `.inl` / `.h` を変更したら再ビルドします。

```powershell
engine\build.cmd          # 通常ビルド -> bin/halo_core.dll（任意 SDK があれば併せてビルド）
engine\build.cmd min      # 最小ランタイム DLL のみ -> bin/halo_core.dll
```

> **補足：** 実行中プロセスが `halo_core.dll` を使用中でも、自動的に旧版を `*.old` にリネームして差し替えます。古い `*.old` は次回ビルド時に削除されます。

---

### 2. シェーダー（Direct3D 11 / SDL_GPU）

`engine/shaders.hlsl`・`lighting_post.hlsl`・`moving_bounce.hlsl`・`wave_surface.hlsl`・`vfx.hlsl`・`temporal.hlsl`・`engine/fsr1/` を編集したら、用途に応じて以下を実行してください。

- **Windows D3D11 事前コンパイル束（`bin/gpu/win32-amd64/d3d11.zip`）：**
  ```powershell
  python -m halo.win_shaders
  ```
  更新しておくと初回起動時の再コンパイル待ちを回避できます。最大最適化（O3）を明示したい場合のみ `HALO_SHADER_O3=1` を指定します。

- **クロスプラットフォーム SDL_GPU シェーダー束（`bin/gpu/shaders.bin`）：**
  ```powershell
  python engine/build_gpu.py shaders
  ```
  Linux / macOS では `PATH` または `VULKAN_SDK` に `dxc` が必要です。HLSL 変更後に実行しないと、SDL_GPU 描画が「古い版」エラーで停止します。

- **SDL_GPU ネイティブライブラリ（`engine/halo_gpu.cpp`）：**
  ```powershell
  python engine/build_gpu.py library
  ```
  `halo_core.cpp` の `hr_update` / `hr_update_part` や定数バッファ配置を変更したときは、`halo_gpu.cpp` も合わせて更新して再ビルドしてください。

> **SDL_GPU 互換のシェーダー制約：**
> - `PSMain` の定数バッファは **4 個以内**、テクスチャは **16 枚以内**（サンプラー **8 個以内**）。
> - 型付き `Buffer` より `StructuredBuffer` を推奨。
> - `precise` は関数の戻り値ではなく途中変数に付与してください。

---

### 3. クロスプラットフォーム計算ライブラリ（`bin/calc/<OS>-<CPU>/`）

`halo_tree.inl`・`halo_shape.cpp`・`halo_sway.cpp`・`live_pose.inl`・`halo_sky.cpp`・`halo_instances.cpp`・`crest_sheet.inl`・`halo_calc.cpp`・`halo_api.h` を変更したら再ビルドします。

```bash
# Linux / macOS 上で自端末向けにビルド
python3 engine/build_calc.py

# Windows から Linux x64 / macOS arm64 向けにクロスビルド（Zig が必要）
python engine/build_calc.py --cross

# bin/calc/ を上書きせず別ディレクトリへ出力
python engine/build_calc.py --out path/to/output
```

---

### 4. その他のネイティブ DLL・ランチャー

#### Windows（MSVC）

| スクリプト | 出力 | 用途 |
|---|---|---|
| `engine\build_audio.cmd` | `bin\halo_audio_mix.dll`（＋ `NOTICE.txt`） | 空間音響ミキシング・エコー・PFFFT FFT |
| `engine\build_rubble.cmd` | `bin\halo_rubble.dll` | 建物崩落・破砕シミュレーション |
| `engine\build_pierce.cmd` | `bin\halo_pierce.dll` | 高速貫通検査 |
| `engine\build_scan.cmd` | `bin\halo_scan.dll` | 形状スキャン補助 |
| `engine\build_launcher.cmd` | `bin\launcher\halo_launcher.exe` | `halo package` が同梱する Windows 起動ランチャー |
| `engine\build_contact.cmd` | `halo_contact.dll` | 局所布・身体接触ソルバー |
| `engine\build_geo.cmd` | `halo_meshopt.dll` + `halo_contact.dll` | メッシュ簡略化＆接触ソルバー |
| `engine\build_trace.cmd` | `halo_trace.dll` + `rays.dxil` | DXR レイトレーシング照明補助（`dxc` 必須） |
| `engine\build_arcscan.cmd` | `halo_arcscan3.dll` | 弧スキャン形状補助 |
| `engine\build_studio_path.cmd` | `studio.dll` + `studio.dxil` | パストレーシング確認補助 |
| `engine\build_studio_pose.cmd` | `studio_pose.dll` | スタジオ姿勢計算補助 |

#### Linux・macOS

```bash
# 接触・破砕・貫通・スキャン・音響・足跡などのネイティブライブラリを一括ビルド
python3 engine/build_native.py

# 1 種類だけビルド（例: contact）
python3 engine/build_native.py contact

# macOS arm64 用単体ランチャー（bin/launcher/darwin-arm64/halo_launcher）
sh engine/build_launcher_mac.sh
```

---

### 5. 任意の Rust・ModelKit ビルド

| スクリプト | ソース | 備考 |
|---|---|---|
| `python engine/build_rs.py` | `engine/halo_rs.rs` | 任意 Rust 計算ライブラリ（`--linux` / `--macos` / `--compare-only`）。`HALO_RUSTC` または `PATH` を参照 |
| `python engine/build_cad_edges.py` | `engine/cad_edges.rs` | 任意 Rust CAD エッジ検査 |
| `python engine/build_modelkit.py` | `halo/modeling/`・`halo/kit/` | ModelKit の Python zipapp パッケージ作成 |
| `python engine/build_modelkit_live.py` | `engine/modelkit_live.c` | ModelKit CPU ライブ再生器のビルド |

---

### 6. ビルド後の動作確認

DLL・共有ライブラリ・シェーダーを再ビルドした後は、必ず `doctor` で動作を確認してください。

```powershell
python -m halo doctor --run
python -m halo doctor --only movie --run   # 特定機能だけ確認
```

Windows で SDL_GPU バックエンドを Direct3D 11 と比較する場合：

```powershell
$env:HALO_RENDER="sdl"
python -m halo doctor --run
```
