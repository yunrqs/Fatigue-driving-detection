# Proposal

## Why

监测页面的实时画面、录屏与「保存截图」导出都会呈现用户的真实人脸，而侧栏现有的隐私说明只承诺「不保存视频」，覆盖不到屏幕可见与文件导出这两条泄露路径。同时识别链路必须继续拿到真实人脸，否则情绪、眨眼、疲劳与视线预测全部失效。需要在不改采集与分析链路的前提下，让显示层与导出文件都不出现人脸，且不引入逐帧图像处理开销。

## What Changes

- 新增显示层人脸遮挡：在现有 `#overlay` canvas 上，按后端返回的 `face_box` 绘制不透明奶蛙贴图，覆盖整个面部区域并外扩至额头、下巴与边缘。
- 新增 14 个状态槽位：7 类 FER-2013 情绪（angry / disgust / fear / happy / sad / surprise / neutral）× 睁眼 / 闭眼，各对应一张贴图；状态由 `emotion` 与 `eye_state` 归并得到，首帧与异常值有确定性降级。
- 新增资源加载与失败兜底：14 张贴图启动时预加载一次；`face_box` 缺失、图片未加载、未开始分析时一律绘制不透明遮挡，不允许跳过绘制。
- 修正截图导出：`saveCapture` 当前直接取 `video` 像素，会绕过 overlay 导出真实人脸；导出结果必须合成遮挡层。
- 新增侧栏开关（默认开启）与界面隐私边界说明，明确原始帧仍送本机后端分析，不宣称全链路隐私。
- 新增状态映射纯函数与单元测试，覆盖 14 槽位完整性、状态归并、异常降级与资源缺失。

**BREAKING**：无。后端接口、`AnalysisResult` 字段语义与既有面板行为均不变。

## Capabilities

### New Capabilities

- `face-privacy-mask`: 显示层人脸遮挡行为——状态到贴图的映射、遮挡覆盖与外扩、异常与资源缺失时的失败即遮挡、截图导出同步、开关与隐私边界说明。

### Modified Capabilities

（无。`attention-fusion-ui` 的需求只涉及注意力结论的呈现，不涉及显示层遮挡，本次不改其 REQUIREMENTS。）

## Impact

- `web-react/public/`：新增 14 张奶蛙贴图资源。
- `web-react/src/features/monitoring/`：新增状态映射纯函数与贴图加载模块。
- `web-react/src/pages/Monitor/index.tsx`：overlay 绘制逻辑与 `saveCapture` 截图合成。
- `web-react/src/features/monitoring/components/Sidebar.tsx`：新增遮挡开关。
- `web-react/src/styles/global.css`：开关复用既有 `point-toggle` 样式，按需补充。
- `web-react/tests/unit/`：新增映射与降级分支测试，沿用项目 `.mjs` 纯函数 + `node --test` 约定。
- 后端、`/api/analyze` 协议、`AnalysisResult` 类型、视线预测 / 疲劳 / 注意力面板：不变。
- 依赖：不新增 npm 包，不新增运行时网络请求；贴图随前端静态资源发布。
