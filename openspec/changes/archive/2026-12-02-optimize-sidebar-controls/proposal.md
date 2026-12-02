# Proposal

## Why

侧边栏「采集控制」组中「开始识别」与「暂停分析」两个按钮互斥冗余，操作路径割裂；各控件组内项间距由五套不同 margin 值拼凑（8px/10px/4px/0px），视觉不齐；「载入视频测试」按钮藏在主区占位层中，仅在摄像头关闭时可见，可发现性差。

## What Changes

- **融合识别开关**：「开始识别」与「暂停分析」合并为单一 `role="switch"` 开关，覆盖三态（待开始 / 加载模型中 / 运行中→点击暂停），运行中在开关上显示微型状态徽标（运行时长）。
- **统一控件组间距**：`.group-content` 改为 flex 布局 + 统一 `gap`，移除 `.side-button` / `.gaze-switch` / `.option-switch` / `.point-toggle` / `.sensitivity-row` 各自的 margin，消除间距不一致。
- **视频测试按钮迁移**：从主区 `video-placeholder` 移入侧边栏「工具」组并常驻（原位置按钮与提示文案移除），`loadVideoFile` 逻辑与 hidden file input 保留在 Monitor 页，通过新增 `onVideoTest` prop 触发。
- **工具组语义分组**：「保存截图」按语义移入「采集控制」组，「重置统计」保留在「工具」组。
- **灵敏度分段控件样式统一**：视觉层级与 `side-button` 拉开，作为紧凑分段控件呈现。

## Capabilities

### New Capabilities

- `sidebar-controls`: 侧边栏控件的结构、间距一致性与采集/分析开关的交互行为。

### Modified Capabilities

（无 — `attention-fusion-ui` 与 `face-privacy-mask` 的需求不受本变更影响。）

## Impact

- `web-react/src/features/monitoring/components/Sidebar.tsx`：采集控制组融合开关、工具组按钮调整、新增 `onVideoTest` prop。
- `web-react/src/pages/Monitor/index.tsx`：移除占位层视频测试按钮，向 Sidebar 传 `onVideoTest`；`onStart`/`onPause` 合并为单一 toggle 回调。
- `web-react/src/styles/global.css`：间距统一（group-content flex gap）、开关徽标样式、灵敏度分段控件样式。
- 无后端、API、依赖变更；不涉及数据库。
