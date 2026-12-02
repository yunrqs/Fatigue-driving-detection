# Tasks

## 1. 融合识别开关

- [x] 1.1 在 `web-react/src/features/monitoring/components/Sidebar.tsx` 中将「开始识别」「暂停分析」两个 SideButton 合并为一个 `role="switch"` 开关（沿用 gaze-switch 结构：switch-track 滑块 + switch-status 文案），`aria-checked={analyzing}`，`disabled` 条件 = `!cameraOn || modelLoading || resetting`；文案三态：`modelLoading` →「正在加载模型」、`analyzing` →「识别运行中」、否则「开始识别」。Props 变更：`onStart`/`onPause` 替换为 `onToggleAnalysis`。验证：开启摄像头后开关可启动分析，运行中再点击即暂停，暂停后再点击恢复且行程时长不重置；无画面源时开关禁用。
- [x] 1.2 在 `web-react/src/pages/Monitor/index.tsx` 中向 Sidebar 传 `onToggleAnalysis={() => (analyzing ? pauseAnalysis() : void startAnalysis())}`，移除原 `onStart`/`onPause` 传参（`startAnalysis`/`pauseAnalysis` 函数本体保留）。验证：TS 编译无 unused 报错。
- [x] 1.3 运行状态徽标：Sidebar 新增 `runSeconds: number` prop（Monitor 传 `driveSeconds`），开关 checked 时在 switch-status 旁显示 `mm:ss` 格式徽标（新增 `switch-badge` 样式）。验证：分析运行中徽标随秒更新，暂停后消失。

## 2. 间距统一

- [x] 2.1 在 `web-react/src/styles/global.css` 中将 `.group-content` 改为 `display: flex; flex-direction: column; gap: 8px;`，删除 `.group-content > :last-child { margin-bottom: 0; }`，移除 `.side-button` 的 `margin: 0 0 8px`、`.gaze-switch` 的 `margin-bottom: 10px`、`.option-switch` 的 `margin-bottom: 4px`、`.sensitivity-row` 的 `margin: 10px 0`，`.view-switcher` 的 `margin: 0 0 10px` 改为 0（内部 gap 保留）。验证：展开各控件组，相邻控件垂直间距一致（8px），组末项无多余空隙。

## 3. 视频测试按钮迁移

- [x] 3.1 Sidebar 新增 `onVideoTest: () => void` prop，在「工具」组加入「载入视频测试」SideButton（icon 用 `image`，`disabled={cameraLoading}`，title 提示「将替换当前画面源」）。验证：按钮常驻工具组。
- [x] 3.2 在 `web-react/src/pages/Monitor/index.tsx` 中移除 `video-placeholder` 内的「载入视频测试」按钮、`video-fallback-hint` 提示文案；hidden file input 与 `loadVideoFile` 保留，向 Sidebar 传 `onVideoTest={() => videoFileInputRef.current?.click()}`。验证：占位层无残留按钮，侧边栏点击可选择视频并正常载入播放。
- [x] 3.3 在 `web-react/src/styles/global.css` 中清理不再使用的 `.video-fallback-btn`、`.video-fallback-hint` 样式规则。验证：全局搜索这两个类名无引用。

## 4. 语义分组

- [x] 4.1 将「保存截图」SideButton（`onCapture`，`disabled={!cameraOn}`）从「工具」组移入「采集控制」组（置于识别开关之后）。验证：采集组含 摄像头按钮/识别开关/保存截图，工具组不再含截图按钮。

## 5. 灵敏度分段控件样式

- [x] 5.1 在 `web-react/src/styles/global.css` 中将 `.sensitivity-row` 重构为紧凑胶囊分段控件：容器圆角胶囊底色、段间 2px 间隔、选中段 `--cyan-soft` 填充 + 青色文字加粗、整体高度约 32px（低于 side-button 的 44px）；`.sensitivity-btn` padding 收窄为 `6px 10px`。验证：三档切换选中态即时变化，视觉层级与主按钮明确区分。

## 6. 构建与回归验证

- [x] 6.1 在 `web-react` 目录运行 `npm run build`，确认无编译错误；人工核对 collapsed（收起）模式下侧边栏开关与按钮无布局回归（flex gap 变更影响面检查：`.sidebar-collapsed .group-content` padding 规则仍生效）。验证：构建通过 + 收起模式截图/目视检查。

## Workflow follow-up

- 全部任务完成后进入 code-review 评审环与 verify 校验，随后 archive。
