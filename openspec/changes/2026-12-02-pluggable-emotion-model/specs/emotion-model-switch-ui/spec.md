# emotion-model-switch-ui Specification Delta

## ADDED Requirements

### Requirement: 模型切换弹窗只展示 emotion 一行

点击「模型切换」后 SHALL 弹出 `role="dialog"` 的模态弹窗，弹窗 MUST 只展示
`emotion` 一个模块，单行呈现；MUST NOT 出现 dlib 或 openpose 的行或占位。

#### Scenario: 打开弹窗

- **WHEN** 用户在高级选项中点击「模型切换」
- **THEN** 弹窗显示 `emotion` 标签、当前模型名称与一个下拉框，选项来自 `GET /api/models`

#### Scenario: 弹窗可关闭

- **WHEN** 用户点击「关闭」、按 ESC 或点击遮罩
- **THEN** 弹窗关闭且未提交任何选择变更

### Requirement: 以下拉框选择模型

模型选项 SHALL 以 `<select>` 下拉框呈现，MUST NOT 使用 radio 列表或点击展开的自定义列表。
下拉框变更先更新本地状态，点击「保存选择」才提交。

#### Scenario: 选择后保存

- **WHEN** 用户在下拉框选中另一权重并点击「保存选择」
- **THEN** 调用 `POST /api/models/selection`，成功后弹窗内当前模型名更新，并提示「已保存，下次开始分析时生效」

#### Scenario: 保存失败

- **WHEN** 接口返回错误（如文件已被移除）
- **THEN** 弹窗内显示可读错误信息，保留当前选择且不关闭

#### Scenario: 仅列出可用权重

- **WHEN** 目录清单中存在 `available=false` 的项
- **THEN** 该选项在下拉框中禁用，不可提交

### Requirement: 明确提示生效时机

弹窗 SHALL 常驻说明「选择将在下次开始分析时生效」；当 `session_active=true` 时
SHALL 追加「当前正在分析，停止并重新开始分析后生效」提示。

#### Scenario: 运行中打开弹窗

- **WHEN** 分析正在运行时打开弹窗
- **THEN** 显示运行中提示，且保存成功后不触发任何即时重载
