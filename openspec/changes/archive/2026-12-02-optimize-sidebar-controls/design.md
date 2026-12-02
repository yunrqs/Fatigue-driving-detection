# Design

## Context

侧边栏（`Sidebar.tsx`）为纯展示组件，所有行为通过 props 回调由 `Monitor/index.tsx` 提供。现有「开始识别」`onStart` 与「暂停分析」`onPause` 是两个互斥按钮（前者在 `analyzing` 时 disabled，后者仅在 `analyzing` 时可用）。页面已有 `role="switch"` 的成熟模式（`gaze-switch` / `option-switch`，含 switch-track 滑块与 switch-status 文案）。间距问题源于五类控件各自携带不同 margin（8/10/4/0/10px）。视频测试按钮当前位于主区 `video-placeholder` 内（`Monitor/index.tsx:770-775`），由 hidden file input + `loadVideoFile` 驱动，仅摄像头关闭时可见。

## Goals / Non-Goals

**Goals:**
- 融合开关、间距统一、视频测试迁移、语义分组、灵敏度分段样式，全部在前端 `web-react` 内完成。

**Non-Goals:**
- 不改后端、API 契约、识别算法链路。
- 不实现 collapsed（收起）模式下融合开关的专项适配（仅验证不回归，见 Risks）。
- 不调整侧边栏以外的页面布局。

## Decisions

**1. 融合开关：Sidebar 内聚合，不新增状态**
`Sidebar.tsx` 内将 `onStart` / `onPause` 合并为 `onToggleAnalysis: () => void`（由 Monitor 传 `() => (analyzing ? pauseAnalysis() : startAnalysis())`）。开关组件沿用 `gaze-switch` 的结构（`role="switch"` + `aria-checked={analyzing}` + switch-track + switch-status），不引入新的内部 state。三态由现有 props 派生：`modelLoading` → 「正在加载模型」文案；`analyzing` → checked；否则 unchecked。
*理由*：保持 Sidebar 无状态纯展示；Monitor 侧判断逻辑集中一处，便于复用 `startAnalysis` 中的守卫条件。
*备选*：在 Monitor 新增 `toggleAnalysis` 函数——语义相同但多一层转发，被否。

**2. 运行徽标：复用已有运行时长**
徽标显示 `driveSeconds`（Monitor 已有、每秒更新的行程时长），格式 `mm:ss`，放在 switch-status 位置旁。Sidebar 新增 `runSeconds: number` prop。
*理由*：不新增计时器；FPS 抖动大，不适合徽标展示。

**3. 间距统一：`.group-content` 改 flex + gap，删除各控件 margin**
```css
.group-content { display: flex; flex-direction: column; gap: 8px; padding: 0 10px 10px; }
```
并移除 `.side-button`（`margin: 0 0 8px`）、`.gaze-switch`（`margin-bottom: 10px`）、`.option-switch`（`margin-bottom: 4px`）、`.sensitivity-row`（`margin: 10px 0`）的自带 margin；`.view-switcher` 的 `margin: 0 0 10px` 改为由父 gap 承接（保留其内部 `gap: 8px` 与左边框缩进）。`.point-toggle` 原本无 margin，统一 gap 后补齐为 8px。
*理由*：单一 gap 源，任何控件类型入组即获得一致间距；`:last-child` 规则可删（flex gap 不产生尾距）。
*备选*：逐项统一 margin 值为 8px —— 规则分散、新增控件易漏，被否。

**4. 视频测试迁移：Monitor 保留 input，Sidebar 只收回调**
hidden `<input type="file">` 与 `loadVideoFile` 留在 `Monitor/index.tsx`；Sidebar 新增 `onVideoTest: () => void` prop，按钮 `disabled={cameraLoading}`（与原按钮一致）。占位层中原按钮、提示文案 `video-fallback-hint` 及相关 CSS（`.video-fallback-btn` / `.video-fallback-hint`）移除，占位层保留「开启摄像头」引导文案。
*理由*：`loadVideoFile` 依赖 `stopSource`/`closeSource` 等页面内部函数，整体迁移会拉扯 ref 链路。

**5. 语义分组：截图移入采集控制组**
「保存截图」（`onCapture`，`disabled={!cameraOn}`）移入「采集控制」组（摄像头按钮 + 识别开关 + 截图），「工具」组保留：高级选项开关、视图切换、载入视频测试、重置统计。
*理由*：截图是采集动作；重置统计面向数据面板。

**6. 灵敏度分段控件：紧凑胶囊分段条**
`sensitivity-row` 重构为分段控件：容器圆角胶囊背景，选中段用 `--cyan-soft` 填充 + 青色文字，段内 padding 收窄（6px 10px），整体高度小于 side-button（约 32px），形成层级差。按钮仍为 `aria-pressed`，无交互语义变化。
*理由*：纯 CSS 层级调整，不动 props。

## Risks / Trade-offs

- [collapsed 收起模式下 switch 类控件靠 button-label 隐藏文案，融合开关状态需靠 switch-track 颜色辨识] → 实现后人工验证收起模式无回归；不专项优化（用户已决定不纳入范围）。
- [移除 `.point-toggle` 相关 margin 后组内 checkbox 行间距从 0 变 8px，视觉密度略降] → 符合「间距一致」需求，接受。
- [视频测试按钮常驻后，用户可在摄像头运行中点击并直接切换到视频源（`loadVideoFile` 内 `stopSource` 会停掉摄像头）] → 行为与原设计一致（原逻辑即先 stopSource），按钮 title 中说明「将替换当前画面源」。
- [flex gap 在旧浏览器（<84 Chrome）不支持] → 项目为本地实验台，现代浏览器场景，接受。

## Migration Plan

纯前端样式与组件改动，单次构建部署即可；回滚 = revert 提交。
