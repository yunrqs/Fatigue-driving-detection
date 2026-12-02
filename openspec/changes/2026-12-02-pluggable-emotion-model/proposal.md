# Proposal: 情绪模型可插拔与模型切换弹窗

## Why

上一次替换情绪模型时，架构、输入尺寸、归一化与标签顺序都不同，改动散落在 `use_model.py`
的 `EmotionRecognizer` 业务类里：`__init__` / `preprocess_face` / `predict` 三处按
`self.backend` 分支。换模型等于改业务代码，回归风险高，也无法在界面上选择模型。

用户确认的三项决策：

1. 模型切换**下次启动生效**，不做即时热加载；
2. **只改进 emotion 模块**，dlib / openpose 不改，前端弹窗也只展示 emotion；
3. 选择控件用**下拉框**，不用 radio 展开列表。

## What Changes

- **抽出模型层**：新增 `backend/src/app/emotion/adapters.py`，承载网络结构定义、前处理、
  标签重映射与 checkpoint 签名识别。业务类 `EmotionRecognizer` 只保留 ROI → 推理 →
  平滑 → 绘制，删除全部 `backend` 分支。
- **新增模型目录服务**：`backend/src/config/model_catalog.py` 扫描
  `backend/models/emotion/`，提供可选清单、选择持久化与路径安全校验。
- **新增两个接口**：`GET /api/models` 返回 emotion 模块的当前模型与可选项；
  `POST /api/models/selection` 保存选择。
- **启动期重载**：`AnalysisSession.start()` 对比「已加载模型」与「已保存选择」，
  不一致时先 `close()` 再加载。这样前端「停止分析 → 开始分析」即可生效，无需新增关闭接口。
- **前端**：高级选项展开区新增「模型切换」按钮，弹出只含 emotion 一行的弹窗，
  名称后为下拉框；保存后提示「下次开始分析时生效」。
- **文档与测试**：同步 README / 开发文档 / setup 校验，新增目录服务、适配器判别与
  接口的单元测试。

## Capabilities

### New Capabilities

- `emotion-model-plugability`：情绪识别业务与模型实现解耦；新增与已支持架构同构的权重时，
  只需把文件放入 `backend/models/emotion/` 并在界面选择，业务代码零改动。
- `emotion-model-switch-ui`：高级选项内的模型切换弹窗，以单模块单行 + 下拉框呈现，
  选择保存后在下次启动分析时生效。

### Modified Capabilities

- `sidebar-controls`：工具组的「高级选项」展开区新增一个操作按钮。

## Impact

- 代码：`backend/src/app/emotion/{use_model,adapters}.py`、
  `backend/src/config/model_catalog.py`、`backend/src/adapt/routes.py`、
  `backend/src/app/monitoring/service.py`；前端 `api.ts`、`types.ts`、
  `components/{Sidebar,ModelSwitchModal,Icon}.tsx`、`pages/Monitor/index.tsx`、
  `styles/global.css`。
- 运行时：新增 `backend/outputs/model_selection.json` 持久化文件（不入库）；
  切换模型时 `start()` 会重新加载 321 MB 权重并重建 MediaPipe/dlib 资源，
  本次启动会有明显加载延迟。
- 兼容性：`EmotionRecognizer.predict()` 返回值、`/api/analyze` 响应字段、
  疲劳权重与走神融合逻辑均不变；`recognizer.backend` 保留为适配器名以兼容演示脚本。
- 范围外：不新增/训练权重文件，不改动 dlib 与 openpose 加载链路，
  不改动识别算法与前端其余交互。
