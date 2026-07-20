# BlackFlow Map Perception

BlackFlow Map Perception 用于从黑流树海肉鸽棋盘截图中恢复固定棋盘、节点类型和相邻节点连通关系。项目提供可复用的 C++ 接口、命令行采集入口和 Win32 测试 GUI。

## 当前能力

- 通过 MAA Core 连接模拟器并获取截图。
- 将 16:9 输入归一化到 1280×720 逻辑坐标。
- 使用固定层数棋盘坐标恢复所有格位。
- 使用模板识别空节点、当前位置、终点和 boss 节点。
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

空节点、当前位置、`final` 和 boss 节点继续使用 MAA Ccoeff 模板匹配。`battle_mid_boss_` 与 `battle_boss_` 文件名前缀统一映射为 `battle_boss`，显示名称为“险路恶敌”。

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

蒙版在透明 BGRA 图像上绘制：棋盘格中心使用绿色实心小点，连通边使用 2 像素绿色虚线。普通大节点名称以棋盘中心为基准上移 30 逻辑像素；终点与 boss 名称上移 45 逻辑像素。空节点不显示文字。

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

## 构建要求

项目使用 CMake 3.28、C++23 和 MSVC，依赖以下本地组件：

- MaaAssistantArknights 源码头文件。
- 已启用 MuMuExtras 的 MaaCore 与 MaaUtils RelWithDebInfo 构建产物。
- MaaDeps 中的 OpenCV、ONNX Runtime 和 nlohmann/json。

配置 CMake 时需要提供 `MAA_SOURCE_ROOT`、`MAA_BUILD_ROOT`、`MAADEPS_ROOT` 与 `MAA_RESOURCE_GIT_ROOT` 四个绝对路径变量。前三项只提供编译依赖，`MAA_RESOURCE_GIT_ROOT` 只用于从 `MAA_RESOURCE_COMMIT` 指定的提交导出运行资源。当前资源提交固定为 `9df49e5cf0d1ab01f0fabaf26cbd4a1ef91bc56c`。构建目标包括 `blackflow_map_perception_mvp_cli`、`blackflow_map_perception_gui` 与 `corridor_parity_cli`，完整运行目录写入所选构建目录下的 `bin`。

源码仓库不直接提交 MAA runtime。构建阶段会验证并导出指定提交的完整 MAA `resource`，再与本项目的 `config`、模板和 CorridorNet 模型一起放入 `bin`。`MAA_SOURCE_ROOT` 不参与资源版本判断。本机源码路径只参与构建，不会编译进 GUI。`bin/runtime/resource/config.json` 是 MAA 资源入口；`bin/config` 和 `bin/resources/blackflow` 分别保存本项目配置与识别资源。

三个可执行目标都会获得 MaaCore、MaaUtils、OpenCV、OCR、ONNX Runtime、ONNX Runtime provider、DirectML 与 app-local VC++ 运行库，因此单独构建 `corridor_parity_cli` 时也会形成完整的 DLL 集合。最终用户只需 Windows、正在运行的 MuMu 模拟器和完整 `bin` 目录，无需安装 MAA、ADB、Git、CMake、Python、Visual Studio 或 MaaDeps。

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
