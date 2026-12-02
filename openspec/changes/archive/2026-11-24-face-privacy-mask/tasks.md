# Tasks

## 1. 贴图资源与槽位常量

- [x] 1.1 生成 14 张奶蛙表情贴图，按 `frog-<emotion>-<open|closed>.png` 命名放入 `web-react/public/frog-mask/`，`emotion` 覆盖 angry / disgust / fear / happy / sad / surprise / neutral；验证：目录内恰有 14 个文件，文件名与 7×2 槽位一一对应，且各文件可被浏览器解码。
- [x] 1.2 新增槽位常量表模块，导出 14 个 key 与对应资源路径，供映射函数与加载模块共用；验证：单测断言 key 数量为 14、无重复、每条路径非空且指向 1.1 的实际文件。

## 2. 状态映射纯函数与单测

- [x] 2.1 新增 `src/features/monitoring/core/face-mask-state.mjs`，实现 `OPEN→open`、`CLOSING/CLOSED→closed`、`UNKNOWN` 沿用上一帧、情绪缺失沿用上一帧、首帧默认 `neutral+open` 的归并，且不接受 `blink_detected` 作为输入；验证：2.2 的单测覆盖上述全部分支且全部通过。
- [x] 2.2 新增 `tests/unit/face-mask-state.test.mjs`，断言 14 个槽位可达、四态眼部归并、情绪缺失/未知值降级、首帧默认、同一 `blink_detected` 值不改变结果；验证：`npm --prefix web-react run test:unit` 通过且新测试用例全部列出。
- [x] 2.3 为 `.mjs` 模块补类型声明（同名 `.d.ts` 或 JSDoc），保证 TypeScript 侧导入不报错；验证：`npm --prefix web-react run build` 无类型错误。

## 3. 加载、几何与绘制

- [x] 3.1 新增贴图加载模块：会话启动时一次性预加载 14 张，建立模块级索引，缺图/解码失败可被检出；验证：单测断言索引键齐全、加载失败有显式状态，且状态切换不触发第二次加载调用。
- [x] 3.2 抽出遮挡几何纯函数：按人脸框外扩（宽约 1.25 倍、高约 1.35 倍、上移覆盖额头）、clamp 到画面边界、cover 比例绘制参数，以及 `lastFaceBox` 超时后的中央兜底矩形；验证：`tests/unit/face-mask-geometry.test.mjs` 覆盖贴边、越界、零尺寸框与超时分支并全部通过。
- [x] 3.3 在 `pages/Monitor/index.tsx` 的 overlay effect 中接入遮挡绘制，顺序为贴图 → 人脸框与情绪标签 → 肢体关键点；`face_box` 为 null、图片未加载、未开始分析时一律走不透明兜底，不跳过绘制；验证：`npm --prefix web-react run build` 通过，且代码审查确认五类失败路径都有绘制分支。

## 4. 开关、隐私说明与样式

- [x] 4.1 在 `Sidebar.tsx` 的「画面标注」组用 `label.point-toggle` 加遮挡开关并接线到 Monitor，默认开启；验证：构建通过，初始值为 `true`，关闭后 overlay 不再绘制贴图且原人脸框/标注行为恢复。
- [x] 4.2 更新 `Sidebar.tsx` 的 `privacy-note` 文案，写明「人脸在显示与截图中被遮挡；识别仍需原始帧，画面仅在本机分析、不保存视频」；验证：文案不含「不采集人脸」「人脸不进入处理」等失真表述，包含原始帧仍用于分析的说明。
- [x] 4.3 按需补充 `global.css` 样式并确认开关复用既有 `point-toggle`；验证：窄视口与常规视口下侧栏控件无错位、无溢出。

## 5. 截图合成与集成验收

- [x] 5.1 修正 `saveCapture`：在 `captureVideo` 之后重置镜像变换并把 overlay canvas 等比绘制到导出 canvas，兜底遮挡同样生效；验证：新增或更新测试断言导出图像含遮挡、且变换未发生二次镜像，`npm --prefix web-react run build` 通过。
- [x] 5.2 集成验收：确认 14 槽位齐全、五类失败路径不漏脸、情绪/眨眼/疲劳/注意力/视线面板结果与帧率无可观测退化；验证：`npm --prefix web-react run build`、`npm --prefix web-react run test:unit` 与新增的遮挡 e2e 用例通过；本次变更未引入后端改动（以变更前后 `git diff -- backend/` 哈希对比为准，不要求工作区基线干净）；既有 `app.spec.ts` 的 3 个失败确认为基线 UI 问题并登记（见 design.md Risks / Trade-offs），不在本次修复范围。

## Workflow follow-up

- 代码审查与有界修复循环由编排层执行。
- `openspec-verify-change` 与归档由编排层在审查通过后执行。
