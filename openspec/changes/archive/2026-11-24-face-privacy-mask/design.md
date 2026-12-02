# Design

## Context

动机见 `proposal.md` — Why。设计前已核实的现状事实，直接约束以下每个决策：

1. **坐标系已对齐，无需换算**。`camera.ts:35-46` 的 `captureVideo` 把帧水平镜像后上传；`global.css:247-255` 给 `#camera` 设 `scaleX(-1)`，`#overlay` 无变换且 `z-index:2`。因此 overlay canvas 的内容与屏幕所见是同一朝向。`pages/Monitor/index.tsx:468-476` 把 canvas 尺寸设为 `frame_width` / `frame_height`，与 video 同为 `position:absolute; inset:0; object-fit:contain`，`service.py:168-175` 返回的 `face_box` 已在该分析帧坐标系内。贴图可直接按 `face_box` 坐标绘制。
2. **后端状态形状**。`types.ts:4` 定义 7 类 FER-2013 情绪；`blink_types.py:14-20` 定义 `UNKNOWN / OPEN / CLOSING / CLOSED` 四态；`service.py:175-180` 同时返回 `eye_state`、`blink_detected` 与可空的 `emotion`。`blink_detected` 是单帧事件，不适合驱动贴图。
3. **截图是当前漏洞**。`pages/Monitor/index.tsx:562-573` 的 `saveCapture` 直接 `captureVideo(video, video.videoWidth)` 取像素，完全不读 overlay，导出的是未遮挡真脸。
4. **帧循环与重绘点**。`index.tsx:407-466` 串行发帧（约 220ms/帧），`468-508` 的 effect 每次 `result` 变化重绘 overlay。遮挡必须挂在这个 effect 里，不能新开定时器或渲染循环。
5. **既有约定**。侧栏「画面标注」组（`Sidebar.tsx:103-109`）用 `label.point-toggle` + checkbox；隐私说明在 `Sidebar.tsx:134-136`。归档变更 `2026-10-27-attention-fusion-ui/design.md` 决策 6 已确立「`.mjs` 纯函数 + `node --test` 单测」模式（`core/attention-view.mjs`），可复用。
6. **范围边界**。Gate A 已确认：遮挡只在显示层；原始帧继续送至本机后端；7 类情绪 × 2 眼部状态 = 14 张贴图（不是 12 张）。

## Goals / Non-Goals

**Goals**

- 让「漏出真脸」在代码路径上不可能发生：正常、检测失败、资源缺失、未分析、截图导出五类情形都有确定的遮挡绘制。
- 遮挡逻辑与既有标注共存，且不增加每帧的算法开销。
- 所有分支判断可写成真实断言，而非只靠肉眼验收。

**Non-Goals**

- 不阻止摄像头采集、不加密或改写上传帧、不引入浏览器内推理。
- 不新增 npm 依赖、不新增后端接口、不改 `AnalysisResult` 既有字段语义。
- 不做人脸跟踪平滑算法或多人脸支持（后端当前只返回单框）。
- 不把贴图做成动画序列或 WebGL 层。

## Decisions

### 决策 1：遮挡绘制在既有 `#overlay` canvas，不新增 DOM 层

坐标、层级、缩放、镜像已由现状保证；贴图、人脸框、情绪标签、肢体关键点共用一次 `clearRect` + 一次重绘。绘制顺序：先贴图（不透明覆盖），再人脸框与标签，再关键点，保证分析结果不被遮掉。

*备选*：新增一个绝对定位的 `<img>` 或独立 canvas 覆盖在 video 上。否决原因：需要重新处理 `object-fit: contain` 的留黑边、CSS 镜像与 z-index，且截图导出要再多合成一层；现有 overlay 已经解决全部这些问题。

### 决策 2：14 个槽位，文件名即映射表

资源放 `web-react/public/frog-mask/`，命名 `frog-<emotion>-open.png` 与 `frog-<emotion>-closed.png`，`emotion` 取 `angry / disgust / fear / happy / sad / surprise / neutral`。7 × 2 = 14 个槽位，槽位 key 由纯函数生成，加载模块按同一 key 建立索引，两边共用一份常量表，避免「映射有一格、资源少一张」的静默漏挡。

*备选*：12 张 + 把 `neutral` 降级到某张已有图。否决原因：Gate A 已定全覆盖；降级会让中性（最常见的识别结果）长期显示别的情绪贴图，且掩盖资源缺失。

*备选*：按数字编号 `01–14`。否决原因：编号与状态的关系只存在于注释里，无法在测试中断言槽位完整性。

### 决策 3：状态归并抽为纯函数，用 `eye_state` 而非 `blink_detected`

新增 `core/face-mask-state.mjs`（沿用归档决策 6 的 `.mjs` 约定），输入 `{ emotion, eyeState, previous }`，输出槽位 key 与新的 `previous`。规则：

| 输入 | 归并 |
| --- | --- |
| `eyeState === 'OPEN'` | `open` |
| `CLOSING` / `CLOSED` | `closed` |
| `UNKNOWN` / 其他 | 沿用 `previous.eye`，无历史取 `open` |
| `emotion` 为 `null` / 未知值 | 沿用 `previous.emotion`，无历史取 `neutral` |

`blink_detected` 完全不参与。它在一次眨眼过程中逐帧翻转，会让贴图高频抖动；`eye_state` 是带连续帧约束的状态机输出，视觉稳定。

*备选*：直接用 `blink_detected ? closed : open`。否决原因：单帧布尔无时序约束，闭眼瞬间也可能为假，且会让「闭眼」贴图每帧闪一次。

### 决策 4：外扩 + cover 绘制，不留缝隙

以 `face_box = [x, y, w, h]` 为基准外扩：宽度约 1.25 倍、高度约 1.35 倍，并向上偏移以覆盖额头/发际，向下覆盖下巴；结果 clamp 到 canvas 边界。贴图按「cover」方式绘制（等比缩放至填满外扩矩形，超出部分裁剪），保证不透明铺满、不拉伸变形。常量集中在一处，便于实测后调整。

*备选*：精确按 `face_box` 贴一张等尺寸图。否决原因：dlib 框通常只覆盖眉眼到下巴，额头、脸侧、发际会露出真脸，隐私目标是失效的。

### 决策 5：失败即遮挡，兜底也画在同一 canvas

模块内用 ref 保存 `lastFaceBox` 与 `lastSeenAt`。`face_box` 为 null 时沿用最近框；超过约 1 秒（约 4–5 帧）改为覆盖画面中央区域的不透明矩形。任一槽位图片未加载、图片解码失败、未开始分析、摄像头刚开启时，一律用不透明纯色矩形兜底。所有兜底都画在 overlay canvas 上——这样截图合成自动带上遮挡，不需要为导出再实现一套降级。

*备选*：缺框或缺图时跳过绘制。驳回：`face_detected=false` 常见于侧脸、遮挡、低光，此时画面里往往仍有人脸，跳过等于直接泄露。

### 决策 6：截图合成复用 overlay，注意镜像变换

`saveCapture` 在 `captureVideo` 之后，把 overlay canvas 按导出尺寸等比绘制上去。关键坑：`captureVideo` 内已 `translate + scale(-1,1)`，而 overlay 的内容本身就是镜像帧的内容，二次镜像会错位。实现须 `save()` → 重置变换 → `drawImage(overlay, 0, 0, canvas.width, canvas.height)` → `restore()`。导出 canvas 与分析帧宽高比一致，等比缩放即可。

*备选*：导出时重新按 `face_box` 画一次贴图。否决原因：会产生两套绘制逻辑，兜底状态与实时画面可能不一致，正是隐私功能最容易出错的地方。

### 决策 7：预加载一次，状态切换只换引用

模块级维护 14 个 `Image` 对象的索引，会话启动时（摄像头开启前后均可）一次性加载，命中浏览器缓存。每帧在既有 overlay effect 中最多一次 `drawImage`；状态切换不改 React state、不发新请求、不做 `getImageData` / 滤镜。遮挡开关本身是低频 UI 状态，加入 effect 依赖即可，不构成逐帧刷新。

*备选*：每帧用 CSS 模糊或 canvas 像素化。否决原因：这正是「保证性能」要避开的逐帧像素运算；静态贴图切换是 O(1) 引用更换。

### 决策 8：默认开启开关 + 真实边界文案

`Sidebar` 的「画面标注」组加一个 `point-toggle` checkbox（沿用 `showPoseKeypoints` 写法），默认 `true`。`privacy-note` 文案改为说明「人脸在显示与截图中被遮挡；识别仍需原始帧，画面仅在本机分析、不保存视频」。关闭时恢复原有人脸框与标注行为，截图也恢复原行为。

*备选*：无开关、强制开启。否决原因：调试、演示与既有 e2e 测试需要看到原始画面与标注。

### 决策 9：贴图资源由实现阶段生成，缺失即阻塞

14 张图使用同一套角色与构图描述模板分别生成，尽量收敛风格差异；全部落到同一目录并按决策 2 命名。若图像生成能力不可用，按流水线规则上报为阻塞，不静默替换为占位图。资源清单本身纳入单测断言（14 个 key 齐全）。

## Risks / Trade-offs

- **[14 张图角色一致性不足]** → 统一描述模板与固定构图；视觉差异不影响遮挡功能与状态映射，资源可后续按同名替换。
- **[`.mjs` 与 TypeScript 混用导致构建报错]** → 沿用项目既有 `core/*.mjs` 约定，必要时补同名 `.d.ts`；实现后立刻跑 `npm run build`，不与组件编辑混在一次改动里。
- **[导出 canvas 尺寸与 overlay 不一致]** → 用 `drawImage` 的目标宽高参数等比缩放，不假定两者同尺寸；见决策 6。
- **[人脸框抖动导致贴图跳动]** → 沿用最近框 + 1 秒超时；本次不引入平滑滤波，避免新增逐帧状态计算。
- **[letterbox 留黑边时视觉偏移]** → video 与 overlay 同为 `object-fit: contain`、同容器同尺寸，二者留边一致；验收时用一个非 16:9 视频源人工核对。
- **[用户主动关闭遮挡]** → 开关文案与隐私说明同时提示真实边界，避免误以为仍受保护。
- **[旧版后端无 `eye_state` 或字段形状不同]** → 归并函数把缺失值按 `UNKNOWN` 处理，走沿用/兜底路径，不抛异常。
- **[e2e 虚拟摄像头测试受影响]** → 遮挡默认开启会改变画面像素；测试若断言原始画面，需显式关闭开关，见 tasks.md。
- **[工作区基线差异：既有 e2e 失败与后端未提交改动]** → 实现与验收时工作区已存在两类与本变更无关的基线状态：`tests/e2e/app.spec.ts` 的 3 个用例因「视图切换」功能在默认 camera 视图隐藏数据面板（`global.css` 中 `.dashboard .state-panel` 等 `display:none`）而失败；`backend/` 下 4 个文件有先前阶段未提交的改动（提供 `face_box` 数据源）。二者均非本变更引入，禁止清理或撤销。验收以「本次变更前后 `git diff -- backend/` 哈希一致」判定后端零改动，并把 3 个既有失败登记为基线 UI 问题、不纳入本变更的通过条件；新增的遮挡 e2e 用例独立通过。后来者不要把它们误判为本能力引入的回归。

## Migration Plan

纯前端增量，无接口版本变更、无数据迁移。顺序：资源与常量表 → 纯函数 + 单测 → 加载与绘制模块 → 接入 overlay effect 与开关 → 截图合成 → 文案与样式 → 构建与测试。

回滚：删除新增资源目录与新增模块，还原 `pages/Monitor/index.tsx`、`Sidebar.tsx`、`global.css` 的改动即可；后端与 `AnalysisResult` 未变，回滚后行为等同当前版本。

## Open Questions

无阻塞项。贴图外扩系数与兜底超时时长为可调常量，可按真人实测微调，不影响 spec 与任务分解。
