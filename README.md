# BlackFlow Map Perception

BlackFlow Map Perception 用于从黑流树海肉鸽棋盘截图中恢复固定棋盘、节点类型和相邻节点连通关系。项目提供可复用的 C++ 接口、命令行采集入口和 Win32 测试 GUI。

本文档描述 `feature/blackflow-perception-gui-onnx` 分支的当前实现与构建方式。`main` 分支可能尚未包含本文列出的 GUI、ONNX 边识别和节点恢复功能。

## 当前能力

- 通过 MAA Core 连接模拟器并获取截图。
- 将 16:9 输入归一化到 1280×720 逻辑坐标。
- 使用固定层数棋盘坐标恢复所有格位。
- 使用模板识别空节点、当前位置、终点、boss 和“险路小径”节点。
- 使用 MAA OCR 识别普通大节点名称。
- 清除 OCR 结果中的非中文字符，再按完整字符串相似度映射到节点名称。
- 使用 CorridorNet ONNX 模型判断相邻格位间的连线。
- 使用高置信边反推节点存在性，再通过跨连通分量补边保证最终图连通，并保留 CNN 原始分数和强制连接来源。
- 生成透明识别蒙版、原图合成预览和结构化 JSON。
- 分别记录截图阶段、后续识别阶段和产物写入阶段的累计耗时，并输出实际尝试次数和重试次数。

地图策略、路径选择和关卡内容决策不在本项目范围内。

## 棋盘规格

| 层数 | 行数 | 列数 | 初始左上节点 | 横纵间距 |
|---|---:|---:|---:|---:|
| 第一层 | 3 | 5 | (438, 242) | (101, 101) |
| 第二层 | 4 | 5 | (438, 194) | (101, 101) |
| 第三层 | 5 | 7 | (337.5, 144) | (100.75, 101) |
| 第四层 | 5 | 8 | (286.75, 145) | (100.75, 99.5) |
| 第五层 | 5 | 10 | (121, 141) | (100.75, 100.25) |

空节点模板命中用于计算全局中位平移修正，横纵修正分别限制在 4 逻辑像素内。模板命中分配到格位时使用 25 逻辑像素容差，不执行二维平移搜索。

## 节点识别

`resources/blackflow/templates_1/manifest.json` 描述模板角色、节点类型、显示名称、尺寸和文件哈希。

普通大节点模板统一为 50×40，只提供 OCR 名称映射与可视尺寸元数据，不参与普通节点模板匹配。普通大节点通过 MAA OCR 获取文字，随后执行以下处理：

1. 按 Unicode 汉字范围过滤输入，只保留中文字符。
2. 对清洗后的完整字符串计算归一化 Levenshtein 相似度。
3. 精确匹配直接接受。
4. 较短名称要求精确匹配；其它名称需要同时达到最低相似度与第一、第二候选分差。

默认相似度阈值、候选分差和短名称长度位于 `config/edge.default.json`。

`manifest.json` 顶层的 `ocr_labels` 用于补充特殊节点或文字别名到节点类型的显式映射。普通节点仍从模板条目的 `display_name` 自动生成 OCR 名称；显式条目与自动名称相同时，以显式条目为准。

空节点、当前位置、`final`、boss 和 `evacuate` 节点继续使用 MAA Ccoeff 模板匹配。`battle_mid_boss_` 与 `battle_boss_` 文件名前缀统一映射为 `battle_boss`，显示名称为“险路恶敌”；`evacuate` 对应超大节点“险路小径”。这些特殊节点也可以通过 `ocr_labels` 中的文字映射确定类型。

## 边识别

`resources/blackflow/models/corridor_net.onnx` 是相邻节点连线分类模型。`corridor_net.runtime.json` 固定记录输入名称、输入尺寸、RGB 归一化、走廊裁剪几何、温度、概率阈值、原始 logit 阈值、模型大小和 SHA-256。

每对横向或纵向相邻格位会生成一个候选边。程序按模型训练时的几何规则截取节点之间的走廊，缩放到 160×40，并在一个动态 batch 中完成 ONNX 推理。达到校准概率阈值的边直接成立，其两个端点同时被视为存在节点；原先缺少 OCR 或模板证据的 `null` 格位会提升为 `exists=true`、`type=unclassified`，名称保持为空。只有达到正常 CNN 阈值的边能够创造节点存在性。

阈值边加入后，程序使用并查集统计全部存在节点的连通分量。剩余候选边按 CNN 校准概率从高到低排列，只允许连接两个已经存在且分属不同连通分量的端点。该类补边标记为 `forced_by_connectivity_constraint`，其 `decision_source` 为 `connectivity_constraint_cross_component_highest_cnn_score`，并且不能继续创造节点。候选边耗尽后仍有多个连通分量时，本次识别失败。

默认每次尝试只截取一帧归一化截图，节点识别与 CorridorNet 边识别都使用这一帧。帧数保留为可配置参数（`frames_per_run` 与引擎的 `frames_per_recognition`），供后续多帧实验使用；节点亮暗字段仍会输出，但只来自这一帧，属于低置信附带信息。一次识别最多执行两次完整尝试；截图、归一化、节点恢复或边恢复失败后会重新截图并重跑。阶段耗时累计所有尝试，结果同时记录 `attempt_count` 和 `retry_count`。

## 测试 GUI

构建目标 `blackflow_map_perception_gui` 提供以下控件：

- 连接目标：自动检测 MuMu、MuMuEmulator12、通用 ADB、BlueStacks 或 LDPlayer。
- 自动回填实际使用的 ADB 地址与可执行文件路径，同时允许手动编辑。
- 第一层至第五层的手动层数选择。
- 连接、识别和导出按钮。
- 截图耗时、后续识别耗时和“重试了 x 次”状态显示。
- 原图和识别蒙版的合成预览。

GUI 启动后会自动加载模板、OCR 资源和 CorridorNet，并尝试自动连接 MuMu。连接成功后，界面会回填本次实际使用的 ADB 地址和 `adb.exe` 绝对路径，默认场景无需手动填写。点击“识别”后，程序在后台按每次尝试一帧执行识别；首次失败时重新截图，最多总共尝试两次。

蒙版在透明 BGRA 图像上绘制：棋盘格中心使用绿色实心小点，连通边使用 2 像素绿色虚线。普通大节点名称以棋盘中心为基准上移 30 逻辑像素；终点、boss 与“险路小径”名称上移 45 逻辑像素。空节点不显示文字。

每次成功识别会在系统临时目录的 `BlackFlow_map_perception` 子目录生成独立结果目录，内容包括：

- `captured_original.png`
- `normalized_source.png`
- `recognition_mask.png`
- `recognition_composite.png`
- `nodes.json`
- `edges.json`
- `result.json`

“导出”会将最近一次完整结果复制到用户选择的目录，已有同名目标时会停止并报告。

## C++ 接口

公共入口位于 `include/blackflow_edge/perception_engine.h`。

- `BlackflowPerceptionEngine::initialize`：加载模板清单、视觉配置和 ONNX 模型。
- `BlackflowPerceptionEngine::connect`：按 `MaaConnectionOptions` 建立 MAA 截图连接。
- `BlackflowPerceptionEngine::recognize`：按手动层数完成截图、节点识别、边识别、蒙版渲染和临时产物写入。
- `BlackflowPerceptionEngine::export_last`：导出最近一次成功识别的完整目录。

`RecognitionResult` 直接返回原始截图、归一化图、透明蒙版、合成图、节点结果、边结果、阶段累计耗时、尝试次数、重试次数和临时目录路径。

## 命令行入口

`blackflow_map_perception_mvp_cli` 保留批量采集、保留策略、逐会话结果和延迟分位数功能。每个批次会话由 `max_attempts_per_run` 控制总尝试次数，默认值为 2。它与 GUI 共享节点识别、CorridorNet 边识别、模型清单和结果序列化代码。

命令行参数 `--floor` 接受 1 至 5。`--rows` 与 `--columns` 可以成对提供，用于覆盖内置规格。

## 从源码构建

### 支持的环境

构建环境必须为 64 位 Windows，并安装以下工具：

- Visual Studio 2022，包含“使用 C++ 的桌面开发”工作负载、MSVC v143 工具集和 Windows 10 或 Windows 11 SDK。
- CMake 3.28 或更高版本。
- Git；配置和构建阶段都需要使用 Git 读取固定版本的 MAA 运行资源。
- 支持 C++23 的 MSVC。项目使用 Visual Studio 17 2022 的 x64 生成器。

本项目只构建 BlackFlow Map Perception，不在 CMake 中编译 MAA。开始配置前，必须先准备同一份 MAA 源码对应的 MuMuExtras-enabled `RelWithDebInfo` 构建产物。MAA 源码与二进制库不匹配时，可能在编译、链接或运行阶段失败。

### 四个依赖路径

CMake 配置需要以下绝对路径：

- `MAA_SOURCE_ROOT`：MAA 源码根目录。至少应包含 `include/AsstCaller.h`、`src/MaaCore` 和 `src/MaaUtils/include`。
- `MAA_BUILD_ROOT`：已启用 MuMuExtras 的 MAA `RelWithDebInfo` 构建目录。
- `MAADEPS_ROOT`：MaaDeps 的 `maa-x64-windows` 安装目录，通常位于 `MAA_SOURCE_ROOT/src/MaaUtils/MaaDeps/vcpkg/installed/maa-x64-windows`。
- `MAA_RESOURCE_GIT_ROOT`：包含 MAA 资源提交的 Git 仓库或工作树。该目录必须能够解析提交 `9df49e5cf0d1ab01f0fabaf26cbd4a1ef91bc56c`，且该提交中必须存在 `resource/config.json`。它可以与 `MAA_SOURCE_ROOT` 不同。

配置前应确认下列文件存在：

```text
MAA_SOURCE_ROOT/include/AsstCaller.h
MAA_BUILD_ROOT/lib/RelWithDebInfo/MaaCore.lib
MAA_BUILD_ROOT/lib/RelWithDebInfo/MaaUtils.lib
MAA_BUILD_ROOT/bin/RelWithDebInfo/MaaCore.dll
MAA_BUILD_ROOT/bin/RelWithDebInfo/MaaUtils.dll
MAA_BUILD_ROOT/bin/RelWithDebInfo/opencv_world4_maa.dll
MAA_BUILD_ROOT/bin/RelWithDebInfo/fastdeploy_ppocr_maa.dll
MAA_BUILD_ROOT/bin/RelWithDebInfo/onnxruntime_maa.dll
MAA_BUILD_ROOT/bin/RelWithDebInfo/DirectML.dll
MAADEPS_ROOT/lib/opencv_world4.lib
MAADEPS_ROOT/lib/onnxruntime.lib
MAADEPS_ROOT/bin/onnxruntime_providers_shared_maa.dll
```

CMake 会在配置阶段检查头文件、静态库、模型和模板清单；缺少其中任何一项时会报告对应的绝对路径。

### 配置

以下示例使用统一的 `C:\dev` 目录布局。若仓库或依赖位于其它位置，需要将命令中的路径替换为对应的绝对路径。

```powershell
& 'C:\Program Files\CMake\bin\cmake.exe' -S 'C:\dev\BlackFlow_map_perception' -B 'C:\dev\BlackFlow_map_perception\build' -G 'Visual Studio 17 2022' -A x64 -DMAA_SOURCE_ROOT='C:\dev\maa_extras_source' -DMAA_BUILD_ROOT='C:\dev\maa_extras_build' -DMAADEPS_ROOT='C:\dev\maa_extras_source\src\MaaUtils\MaaDeps\vcpkg\installed\maa-x64-windows' -DMAA_RESOURCE_GIT_ROOT='C:\dev\MaaAssistantArknights'
```

`MAA_RESOURCE_COMMIT` 已由项目固定为 `9df49e5cf0d1ab01f0fabaf26cbd4a1ef91bc56c`。只有在明确需要使用另一套运行资源时才应覆盖该值。

### 编译

项目固定链接 MAA 的 `RelWithDebInfo` 库，因此应使用同一配置完成编译：

```powershell
& 'C:\Program Files\CMake\bin\cmake.exe' --build 'C:\dev\BlackFlow_map_perception\build' --config RelWithDebInfo
```

已有配置完成的构建目录时，修改源码后重复执行上面的编译命令即可；依赖路径发生变化时需要重新执行配置命令。

默认构建会生成以下三个程序：

```text
build/bin/blackflow_map_perception_gui.exe
build/bin/blackflow_map_perception_mvp_cli.exe
build/bin/corridor_parity_cli.exe
```

### 构建完成后的运行目录

`build/bin` 是完整运行目录。成功构建后至少应包含：

- 三个可执行文件。
- `MaaCore.dll`、`MaaUtils.dll`、`opencv_world4_maa.dll`、`fastdeploy_ppocr_maa.dll`、`onnxruntime_maa.dll`、`onnxruntime_providers_shared_maa.dll` 和 `DirectML.dll`。
- app-local VC++ 运行库。
- `config/edge.default.json` 与 `config/tester.default.json`。
- `resources/blackflow/models` 和 `resources/blackflow/templates_1`。
- `runtime/resource/config.json` 以及同一 MAA 提交中的完整 `resource` 目录。

构建阶段会重新整理 `build/bin/config`、`build/bin/resources/blackflow` 和 `build/bin/runtime/resource`，保证运行目录中的配置、模型、模板和 MAA 资源与本次构建一致。最终用户只需完整的 `build/bin` 目录、64 位 Windows 和正在运行的模拟器，不需要安装编译工具或项目依赖。

## 目录结构

- `app`：命令行入口与 Win32 测试 GUI。
- `include/blackflow_edge/perception_engine.h`：公共识别接口。
- `src/capture`：MAA 连接、MuMu 发现、截图与归一化。
- `src/maarin`：MAA Matcher、OCR 与模板清单桥接。
- `src/nodes`：固定棋盘恢复和节点分类。
- `src/vision`：CorridorNet 候选边裁剪、推理与连通约束。
- `src/render`：透明蒙版与合成图渲染。
- `src/model`：节点、边和清单序列化。
- `resources/blackflow/templates_1`：节点模板、OCR 名称元数据和模板清单。
- `resources/blackflow/models`：CorridorNet ONNX 模型与运行清单。
- `schemas`：节点、边、GUI 结果和批次清单结构。

## 许可证与第三方组件

代码以 GNU Affero General Public License v3.0 only 发布，完整文本见 `LICENSE`。

本项目依赖 MaaAssistantArknights，并遵循 MAA 的 AGPL-3.0-only 许可证及相关用户协议。OpenCV、ONNX Runtime、nlohmann/json 等依赖的许可证信息见 `THIRD_PARTY_NOTICES.md`。

`resources/blackflow/templates_1` 中的游戏画面裁剪仅用于图像识别、测试与算法研究。相关游戏名称、图像和素材的权利归其原权利人所有，这些素材不因本仓库代码采用 AGPL-3.0-only 而改变其权利归属。
