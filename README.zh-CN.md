<p align="center">
  <img src="assets/ui/halo_hub_hero_banner.png" alt="LidaHaloEngine" width="100%" />
</p>

<h1 align="center">LidaHaloEngine</h1>

<p align="center">
  <strong>独立 AI 原生 3D 引擎</strong> — 角色 · 多物理场 · 流体 · 空间音频 · 影视 · CAD · 独立游戏<br />
  无需任何外部 3D 建模软件即可完成全流程创作。
</p>

<p align="center">
  <a href="https://github.com/Lida-V/HaloEngine_Lida/releases/tag/v1.2.0.2"><img src="https://img.shields.io/badge/release-v1.2.0.2-e2b86b?style=flat-square" alt="Release v1.2.0.2" /></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-8fb8f8?style=flat-square" alt="Platform Windows | macOS | Linux" />
  <img src="https://img.shields.io/badge/lang-EN%20%7C%20JA%20%7C%20%E4%B8%AD%E6%96%87-3a8f6e?style=flat-square" alt="Languages EN | JA | 中文" />
  <a href="https://lida-halo-engine.bang-band-produce.workers.dev/?lang=zh"><img src="https://img.shields.io/badge/%E5%AE%98%E6%96%B9LP-Visit%20Site-161920?style=flat-square&amp;labelColor=2a3140" alt="Official LP" /></a>
  <a href="https://lida-vt.fanbox.cc/plans"><img src="https://img.shields.io/badge/%E5%95%86%E7%94%A8%E8%AE%B8%E5%8F%AF-FANBOX-ff675c?style=flat-square" alt="FANBOX Commercial License" /></a>
  <a href="https://discord.gg/JdCBCNhVcc"><img src="https://img.shields.io/badge/%E5%AE%98%E6%96%B9-Discord-5865F2?style=flat-square" alt="Official Discord" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

---

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/studio-hub.png" alt="HaloStudio 集成启动器" width="100%" /><br />
      <sub><strong>HaloStudio</strong> — 全工作室启动 · 角色自动生成 · EN / JA / 中文 实时切换</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/world-landscape.png" alt="自然环境与光照场景" width="100%" /><br />
      <sub><strong>自然环境与光照</strong> — 程序化河流 · 浅水波 · 植被 · 大气散射 · 动态反弹 GI</sub>
    </td>
  </tr>
</table>

---

> **开始制作角色前** 请查阅 [按部位进行必需检查与交接](docs/CHARACTER_MODELING_GUIDE.md)。原则上每次会话仅制作一个部位，并在签署前保留几何检查、旋转图目视和动作模拟结果。

## 为什么选择 LidaHaloEngine？

**LidaHaloEngine**（`v1.2.0.2`）将角色创作、世界构建、多物理场仿真、流体特效、空间音频、精密 CAD、影视制作以及独立游戏打包集成于**同一个自包含引擎**，同时面向交互式创作与 AI 编程智能体。

- **零外部 3D 软件依赖** — Windows 采用原生 C++ / Direct3D 11，Linux 与 macOS 采用 SDL_GPU，编排与计算基于 Python / NumPy / SciPy。
- **统一坐标空间协同求解** — 角色、多层布料、刚体破坏、GPU 流体、天气、光学与 48 kHz 物理音频在同一世界空间中实时耦合。
- **兼顾桌面工作室与 AI 自动化** — 提供 9 个可视化工作室，并自带结构化 CLI / JSON 工作流，开箱适配 Claude Code、Codex 等 AI 工具。
- **开放可改写的 `engine/` 源码** — 内含完整的 C++ / C / Rust / HLSL 源码与构建脚本，支持按需扩展并重新编译。

---

## 集成多物理场、流体、天气与空间音频仿真

| 领域 | 核心仿真能力 |
| :--- | :--- |
| **120 Hz 布料、头发与软体** | 内置零配置 3 系统原生多层布料穿插求解器（Windows `bin/halo_contact.dll` 与 Linux/macOS `libhalo_contact.so`/`.dylib`）；固定步长惯性垂坠与多层 IPC 接触修正；`halo cloth-action`（腰部局部 60 Hz 预烘焙 → 游戏 120 Hz 球面插值，`play.cloth/`）；分镜级物理烘焙缓存 `film_bake`（头发、布料、软体、VFX 与 120 Hz 破碎段，Rust 加速碎片变换）。 |
| **24 体节 / 122 肌全身筋骨与动作** | 24 体节 / 122 块肌肉全身筋骨格求解器（接物、抓握、换握、反力传递）；基于落点与地面反力的质心步态、坡面鞋底贴合、双人舞防穿插牵手、剑戟格斗与日常道具交互。 |
| **120 Hz 刚体与结构破坏** | 种子可复现的 120 Hz 序贯冲量刚体与关节动力学（可选双精度求解器）；建筑崩塌、碎片飞散/碰撞/静止以及弹坑/地形变形。 |
| **GPU 浅水波、积雪与降雨** | 坡度驱动河流、海岸浅水波与碎浪泡沫、运动物体与水体 GPU 耦合；动态积雪与浸湿、可变形雪地/地面足迹、屋顶/头发/裙摆降雨碰撞、风场与草地拨动。 |
| **48 kHz 物理音频与 HRTF** | 免采样的 48 kHz 模态共振合成（金属、木材、玻璃、石材、橡胶），弹性撞击、脚步、衣料摩擦、气泡/流水合成、室内几何早期反射与混响、遮蔽衰减与 **MIT KEMAR 1994** 双耳立体声。 |
| **燃烧流体特效与路径追踪光学** | 燃烧/冷却火焰、爆炸与烟雾流体仿真，湍流气体网格、元球流体、冲击波折射、遮挡体积辉光、光谱大气多重散射、动态反弹 GI、水/冰焦散、次表面透射及线性 EXR 路径追踪输出。 |

---

## 快速开始

### Windows

```powershell
git clone https://github.com/Lida-V/HaloEngine_Lida.git
cd HaloEngine_Lida
python -m pip install -r requirements.txt
python -m halo version          # 查看当前版本 (1.2.0.2)
python -m halo doctor --run     # 检测当前系统就绪状态与可选功能
```

双击 **`HaloStudio.cmd`**（或运行 `python -m halo.ui.hub`）即可打开主工作室中心。

### macOS（Apple Silicon）

[下载 HaloStudio.app](https://github.com/Lida-V/HaloEngine_Lida/releases/download/v1.2.0.0/LidaHaloEngine-v1.2.0.0-macOS-arm64.zip)（支持 Apple Silicon，macOS 15.0 及以上）。解压后将 `HaloStudio.app` 拖入「应用程序」打开。已内置 Python、Tk、NumPy、SciPy、Pillow、SDL3 与 MoltenVK；MP4 导出与检验需另行安装 FFmpeg 与 ffprobe。

应用采用 ad-hoc 签名，未包含 Developer ID 签名与 Apple 公证，首次启动时 macOS 可能会拦截，可参考 [Apple 支持说明](https://support.apple.com/zh-cn/guide/mac-help/mh40616/mac)。新建项目默认保存在「文稿」下的 `LidaHaloProjects` 文件夹；删除旧版安装目录前，请先备份其中的项目文件。

#### 从源码运行

原生计算与渲染库仅面向 arm64。请将新建项目保存在引擎目录外，在仓库根目录（已安装 arm64 Python 3.13 + Tk 与 Homebrew）执行：

```sh
brew install sdl3 molten-vk ffmpeg
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import tkinter, numpy, scipy, PIL'
sh engine/HaloStudio.sh --check
sh engine/HaloStudio.sh
```

### Linux (x86_64)

请安装 Python 3.13（含 Tk）、SDL3、Vulkan 及用于视频导出的 FFmpeg，按上方步骤创建虚拟环境并安装依赖后，运行 `sh engine/HaloStudio.sh --check` 与 `sh engine/HaloStudio.sh`。如需重新编译计算库，请安装支持 C++17 的 g++ 并执行 `sh engine/HaloStudio.sh --build-calc`。

> 新建项目默认保存在引擎目录之外（可通过环境变量 `HALO_PROJECTS_DIR` 覆盖）。下方命令示例统一使用同级目录 `../LidaHaloProjects/...`。

### 9 个集成工作室与工具

| 工作室 / 工具 | 启动器 | 命令 | 主要功能 |
| :--- | :--- | :--- | :--- |
| <img src="assets/ui/cards/motion.png" width="22" align="absmiddle" /> **Motion Studio** | `MotionStudio.cmd` | `python -m halo motion-studio --gui` | 动作编辑、表演时间轴、物理与关节破损检查 |
| **Film Studio** | `FilmStudio.cmd` | `python -m halo.film.studio` | 镜头编排、**Reframe**（运镜路径、4 种特殊镜头投影、AI 指示箭头）、非破坏**片段剪辑**（`halo cut`）、口型表情与视频导出（EN / JA / 中文） |
| <img src="assets/ui/cards/layout.png" width="22" align="absmiddle" /> **World Studio** | `WorldStudio.cmd` | `python -m halo world-studio` | 地形雕刻、河流、道路、桥梁、散布与气候 |
| <img src="assets/ui/cards/sound.png" width="22" align="absmiddle" /> **Sound Studio** | `SoundStudio.cmd` | `python -m halo.acoustics.studio projects/sound_studio --open` | 48 kHz 空间音频、模态音效与混音（浏览器界面） |
| <img src="assets/ui/cards/vfx.png" width="22" align="absmiddle" /> **VFX Desk** | `VFX.cmd` | `python -m halo vfx crescent --edit` | 斩击、火焰、流体、地形破裂与建筑爆破特效 |
| <img src="assets/ui/cards/cad.png" width="22" align="absmiddle" /> **CAD Desk** | `CAD.cmd` | `python -m halo.cad.desk work/cad_editor/cad.json --new` | 精密 NURBS 与实体建模工作台 |
| <img src="assets/ui/cards/modelkit.png" width="22" align="absmiddle" /> **ModelKit** | `ModelKit.cmd` | `python -m halo.modelkit desk` | 道具与模块化网格 / UV / 绑定工作台 |
| <img src="assets/ui/cards/notes.png" width="22" align="absmiddle" /> **3D Notes** | `NOTES.cmd` | `python -m halo notes projects/lida` | 3D 批注、环绕转盘与多角度目视评审 |
| **游戏打包器** | CLI | `python -m halo package <dir> --zip` | 将 `halo play` 作品打包为独立 Windows `.exe` / macOS `.app` |

### AI 智能体首步必做（零依赖能力发现）

在开始规划、编写代码或生成资产之前，请先运行：

```powershell
python -m halo capabilities --lang zh     # 13 大内置领域能力总览（无需 pip install 即可运行）
python -m halo capabilities --json        # 结构化 JSON 及磁盘实时资产清单
python -m halo doctor --run               # 系统就绪状态检查
python -m halo params                     # 查看所有 project.json 参数与有效范围
```

### 常用 CLI 命令

```powershell
python -m halo new ../LidaHaloProjects/my_character          # 从模板创建新项目
python -m halo review ../LidaHaloProjects/my_character       # 渲染多角度、白模与表情评审图
python -m halo check ../LidaHaloProjects/my_character        # 检查几何、权重与布料穿插
python -m halo render ../LidaHaloProjects/my_character       # 渲染静帧图像
python -m halo movie ../LidaHaloProjects/my_character        # 渲染动画视频（mp4）
python -m halo play projects/treasure                        # 实时可玩演示（WASD、拖拽、滚轮）
python -m halo export ../LidaHaloProjects/my_character       # 导出带骨骼 GLB（--motion, --scene, --mode standard|replay）
python -m halo package ../LidaHaloProjects/my_character      # 打包为独立可执行应用
python -m halo cloth-action ../LidaHaloProjects/my_character # 预烘焙 60 Hz 裙摆（play.cloth/）供 120 Hz 游戏插值
python -m halo cut extract input.mp4 out_cut                 # 非破坏片段剪辑（edit|join|speed|titles|inset|mp4|info）
python -m halo params                                        # 查看 project.json 参数说明
```

---

## 程序化角色生成（`halo charagen`）与 14 轴体型变形（`halo morph`）

<p align="center">
  <img src="docs/images/charagen-lida-toon.png" alt="基于 lida_base 生成的三名原创角色" width="100%" />
</p>

基于 **`lida_base`**（完成版莉达的雕刻身体与面部素体，不含礼服、高跟鞋倾角、美甲、翅膀与皇冠），通过 CLI 或 **HaloStudio** 中的「角色自动生成」按钮生成种子可复现的原创角色。

- **5 级多边形 LOD 与批量生成** — 通过 `--poly crowd|low|medium|high|ultra`（纯 Python `slim.json`/`slim.npz` 减面，保护 `Head` 与 `Hand` 权重）或 `--max-tris` 控制面数预算，并使用 `--count N` 一键批量生成群演角色。
- **10 种风格预设** — `balanced`、`slender`、`athletic`、`petite`、`tall_model`、`curvy`、`cool`、`energetic`、`classic`、`random`。
- **16 款发型与 4 款服装模板** — 支持参数化发型/服装，并内置 16 款通用发型模板与 4 款缝制服装模板（`casual` / `travel` / `blouse` / `kimono`，支持中/英/日别名）。
- **清晰卡通着色** — 默认采用经典卡通着色器（`bloom=0.0`），开箱适用于游戏、预览与动画。
- **版权保护规则** — 程序化生成仅允许使用 `lida_base`；`elyse*`、`lida_face` 以及莉达专属礼服（`gown`）、翅膀、头羽、皇冠与发型均被拦截。生成的原创角色可用于个人游戏、视频等作品，但禁止作为独立 3D 资产转售或再分发引擎本体。

```powershell
# 查看所有预设、模板、LOD 等级、14 轴变形参数与禁用项
python -m halo charagen --list

# 生成单个角色并输出 4 视角预览图
python -m halo charagen ../LidaHaloProjects/heroine_01 `
  --preset athletic `
  --seed 42 `
  --base lida_base `
  --poly high `
  --height 1.72 `
  --hair ponytail `
  --outfit travel `
  --morph shoulders=0.2 waist=0.35 leg_length=0.25 `
  --preview ../LidaHaloProjects/heroine_01/preview.png

# 按面数上限批量生成 5 名群演角色
python -m halo charagen ../LidaHaloProjects/crowd --count 5 --poly crowd --max-tris 25000 --seed 100

# 导出带 28 个变形目标与骨骼偏移的 GLB
python -m halo charagen ../LidaHaloProjects/heroine_02 --preset classic --seed 7 --glb hero.glb --sliders
```

### 14 轴非破坏性体型变形

<p align="center">
  <img src="docs/images/morph-lida-toon.png" alt="14 轴体型变形对照表（weight / waist / hips）" width="88%" />
</p>

随时通过 `morph.json`（`-1.0` 至 `+1.0`，`0` 为原始体型）无损调整身材比例，皮肤、服装、骨骼与物理碰撞体将同步跟随：

`weight`（体态丰满度）· `muscle`（肌肉）· `shoulders`（肩宽）· `torso`（躯干厚度）· `waist`（腰线）· `hips`（胯宽）· `seat`（臀型）· `thighs`（大腿）· `calves`（小腿）· `arms`（手臂）· `leg_length`（腿长）· `bust`（胸围）· `bust_height`（胸高）· `bust_gap`（胸距）

```powershell
python -m halo morph ../LidaHaloProjects/my_character                               # 查看当前数值
python -m halo morph ../LidaHaloProjects/my_character --set hips=0.4 bust=-0.3      # 设置滑块（支持中/英/日名称）
python -m halo morph ../LidaHaloProjects/my_character --look                        # 输出 360° 前后对比图
python -m halo morph ../LidaHaloProjects/my_character --sheet hips bust waist       # 输出 -1 / 0 / +1 对照图
python -m halo morph ../LidaHaloProjects/my_character --glb out.glb --sliders       # 导出 28 个变形目标
python -m halo morph ../LidaHaloProjects/my_character --reset                       # 全部重置为 0
```

---

## 内置角色模型（`Lida` / `Elyse`）

<p align="center">
  <img src="docs/images/lida-showcase.png" alt="正本 72 部件莉达 4 视角展示" width="100%" />
</p>

| 模型 / 素体 | 路径 | 用途 | 使用条款 |
| :--- | :--- | :--- | :--- |
| **Lida（莉达）**（正本约 20 万面，72 部件） | `projects/lida` | 包含皇冠、羽翼与专属礼服的完成角色模型，同时作为唯一的 3D 拓扑与多角度结构参考。**正本莉达仅限 `projects/lida`。** | 可作为莉达本人及结构参考使用。**在任何作品（视频、图像、游戏、直播等，不论非商用或商用）中使用时，必须同时注明角色名（`Lida` / `莉达`）与来源（`LidaHaloEngine`）。禁止修改后转售或再分发。** |
| **`lida_base`**（雕刻身体与面部素体） | `assets/base/lida_base` | 不含礼服、高跟倾角、美甲、翅膀与皇冠，用于 `halo charagen` 及原创角色制作。 | 生成的角色可用于个人作品；禁止作为独立 3D 资产转售或再分发引擎。 |
| **`lida_face`** | `assets/base/lida_face` | 用于组装正本 `projects/lida` 的内部输入数据。 | 不用于 `halo charagen`。 |
| **Elyse（爱丽丝）** | `assets/base/elyse`, `assets/base/elyse_body63` | 完成角色模型（仅限作为爱丽丝本人及必要的功能/回归测试使用）。 | **由于建模质量问题，请勿用作建模、拓扑或结构参考。** 在任何作品（不论非商用或商用）中使用爱丽丝时，**必须同时注明角色名（`Elyse` / `爱丽丝`）与来源（`LidaHaloEngine`）。禁止修改后转售或再分发。** |

> **建模理念：** 制作原创角色时，**始终以目标角色设计稿为最高优先级**（剪影、头身比例、面部特征与标志性细节）。如需参考布线流向与缺失角度体积，请仅参考正本 **Lida（`projects/lida`）**。详见 [角色建模指南（英文）](docs/CHARACTER_MODELING_GUIDE.md) 与 [日文指南](docs/キャラクターモデリングガイド/README.md)。

---

## 语言切换（EN / JA / 简体中文）

发布版默认语言为**英语**（`release_edition.json`），支持随时在 **English / 日本語 / 简体中文** 三种语言间切换：

| 方式 | 示例 | 生效范围 |
| :--- | :--- | :--- |
| **环境变量** | `HALO_LANG=zh python -m halo --help` | 当前终端 / 进程 |
| **全局 CLI 参数** | `python -m halo --lang zh license` | 单次命令执行 |
| **持久化 CLI 命令** | `python -m halo lang zh --save` | 保存至用户配置 |
| **GUI 顶部按钮** | 点击 HaloStudio 或各工作室标题栏的 **`EN / JA / 中文`** 按钮 | 保存并实时刷新界面 |

*优先级：* `--lang` / `HALO_LANG` → 用户配置文件（`lang.json`）→ `release_edition.json` → 操作系统区域语言。

---

## AI 编程智能体开箱即用

仓库已内置面向 **Claude Code**、**Codex**、Cursor、GitHub Copilot 等工具的引导文件：

- **`AGENTS.md` / `CLAUDE.md`** — 精简操作手册，涵盖独立引擎准则、首步 `halo capabilities` 检查、核心命令、建模理念、版权规范与强制 4 视角 + 白模目视检查。
- **`.agents/skills/lida-halo-engine/SKILL.md`** — 供支持 `.agents/skills/` 自动发现的工具直接加载。
- **`.cursorrules` / `.github/copilot-instructions.md`** — 自动接入常见编辑器 AI 助手。
- **全功能目录：** [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md)。
- **影视剪辑流水线升级（`v1.2.0.0`）：** Film Studio 现已集成逐镜 **Reframe**（`follow`/`fixed`/`path` 运镜路径、角色偏移/朝向、AI 指示箭头与备注、4 种特殊镜头投影：`fisheye` 等距 / `circular` / `stereographic` / `cylindrical`、`halo notes --shot <N> --ask`）及非破坏**片段剪辑**第 5 标签页 / **`halo cut`** CLI（`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`：抽帧提取、裁剪/重排/叠化拼接、变速/倒放/定格、UTF-8 SRT 字幕烧录、画中画叠加与 MP4 导出），全面支持 **EN / JA / 简体中文**。

---

## 自定义与重新编译 `engine/` 原生源码

`engine/` 目录下包含面向 Windows、Linux 与 macOS 的完整 C++、C、Rust 与 HLSL 源码及构建脚本。请参阅 [自定义构建指南 (EN / JA)](docs/CUSTOM_BUILD_GUIDE.md) 了解如何修改并重新编译原生库与着色器。

---

## 内置动作与必需署名

内置姿势（`P001`–`P005`）、格斗（`K001`–`K004`）、剑术动作与道具（`S001`–`S005`、`PROP_sword`）以及运动动作包（`packs/sports/`）。

发布使用 **`SP_*`** 运动动作（**Booca All Sports**, CC BY 4.0）的作品时，**必须**附带以下署名：

> Motions: Booca All Sports, booca.org, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), changed

视频导出器会在需要时自动生成 `<输出名>.credits.txt`。包含 **MIT KEMAR 1994** HRTF 数据与 **Lumbar_C_210**（MIT 躯干肌肉参数）在内的完整第三方署名见 [assets/motions/README.md](assets/motions/README.md) 与 [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)。

---

## 许可证、商用许可（FANBOX）与 Tripo 合作伙伴福利

- **免费版 / 非商用：** 从 **GitHub** 免费获取 — **https://github.com/Lida-V/HaloEngine_Lida**
- **商用许可：** 需通过官方 **FANBOX** 获取**个人商用许可证**或**企业商用许可证** — [https://lida-vt.fanbox.cc/plans](https://lida-vt.fanbox.cc/plans)
  - **1 次赞助**即可持续涵盖全部 **`v1.x.y.z`** 更新（`v2.0.0.0+` 需更新许可证，v1.x 无需持续订阅）。
  - 商用使用除作品创作外，亦涵盖**将本引擎工具或模块集成至自有工具、应用或服务中进行商用使用与提供（含付费提供与销售）**（持有有效商用许可证即可使用与销售）。
  - 使用本引擎（或集成工具）创作的一般**制作作品**本身（图像、视频、音频、游戏、原创角色作品等）**无需注明出处（`LidaHaloEngine`）**（仅在使用内置成品角色 **莉达** / **爱丽丝本人** 时须同时标注角色名与 `LidaHaloEngine`）。集成引擎工具或模块的**自有工具、应用、服务及其派生物（派生工具、嵌入式软件等）**在公开、分发或提供（含非商用、商用与付费销售）时，**必须明确注明出处（`LidaHaloEngine`）**。
  - 即使持有商用许可证，仍禁止原样再分发、转售、出借或再授权引擎本体（代码、DLL、着色器、内置资产、示例与许可证补丁文件）。
  - 在任何作品（无论非商用或商用）中使用内置 **Lida（莉达）** 或 **Elyse（爱丽丝本人）** 时，必须同时注明**角色名与来源（`LidaHaloEngine`）**。
  - 月度赞助者可使用 **Discord 专属技术支持频道**。因可提前免费试用，赞助权益**不予退款**。
  - 其他开发者认定禁止的行为均在禁止之列。
  - 将 `halo_license.json` 放置于仓库根目录后，可运行 `python -m halo license` 查看状态。
- **更新日志与完整条款：** [CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)。

### 免费版合作伙伴福利 — Tripo 3D

免费版在 HaloStudio 及 `python -m halo license` 中提供可选的 Tripo 3D 合作伙伴优惠链接：

- **注册 Tripo** — 立得 **500 积分** + Pro/Max 首月 **6 折（60% OFF）** + **1,000 API 积分**：
  https://tripo.pxf.io/c/7830352/3975844/55781?p.invite_code=VQRZ86
- **API 积分充值** — 享 **9 折（10% OFF）** 额外优惠：
  https://developers.tripo3d.ai/?invite=U2UHUNVKWZ

---

## 社区与支持

- **官方展示页（LP）：** https://lida-halo-engine.bang-band-produce.workers.dev/?lang=zh
- **官方 Discord：** https://discord.gg/JdCBCNhVcc — 交流提问、作品展示、反馈与版本公告。

---

<p align="center"><sub>Copyright &copy; 2026–2027 Lida. All Rights Reserved.</sub></p>
