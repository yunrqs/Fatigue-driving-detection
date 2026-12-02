# emotion-model-plugability Specification Delta

## ADDED Requirements

### Requirement: 情绪模型实现与识别业务分离

情绪识别的业务代码 SHALL 只依赖 `EmotionModel` 协议（`infer(roi) -> 七类 logits`），
MUST NOT 包含网络结构定义、输入前处理、标签顺序重映射或按模型类型分支的判断。
上述职责 SHALL 全部由 `backend/src/app/emotion/adapters.py` 的模型适配器承担。

#### Scenario: 新增同构权重无需改业务代码

- **WHEN** 一个与已注册架构同构的新权重被放入 `backend/models/emotion/`，用户在界面选中它并重新开始分析
- **THEN** 系统按 checkpoint 签名自动选择匹配的适配器并加载成功，`use_model.py` 与 `monitoring/service.py` 的业务逻辑无需任何改动

#### Scenario: 输出顺序统一

- **WHEN** 任一受支持适配器完成一次推理
- **THEN** 返回的 logits 顺序恒为 `angry, disgust, fear, happy, sad, surprise, neutral`，业务层可直接 `softmax` 后取 `argmax`

#### Scenario: 新增全新架构的扩展位置

- **WHEN** 需要接入一种现有适配器都不支持的网络架构
- **THEN** 扩展点位于 `adapters.py` 的适配器注册表（签名判别器 + 适配器工厂），`EmotionRecognizer` 业务类保持零改动

### Requirement: emotion 模型目录清单

后端 SHALL 提供 `GET /api/models`，仅返回 `emotion` 模块的当前模型、可选权重清单与会话状态。
dlib 与 openpose 的模型 MUST NOT 出现在该接口的清单中，其加载链路 MUST NOT 被改动。

#### Scenario: 列出可用权重

- **WHEN** 前端请求 `GET /api/models`
- **THEN** 响应包含 `module=emotion`、`current`、`options`（每项含 `file`、`size`、`size_label`、`available`）与 `session_active`

#### Scenario: 目录新增权重后自动出现

- **WHEN** 新权重文件放入 `backend/models/emotion/` 后再次请求清单
- **THEN** 该文件的文件名出现在 `options` 中，无需重启服务或修改任何配置

### Requirement: 模型选择持久化与路径安全

`POST /api/models/selection` SHALL 只接受纯文件名，MUST 校验后缀白名单、文件存在性，
且解析后的绝对路径 MUST 位于 `backend/models/emotion/` 之内。选择 SHALL 持久化到
`backend/outputs/model_selection.json`；读取时若记录已失效 MUST 回退到默认模型。

#### Scenario: 保存合法选择

- **WHEN** 提交 `{"module":"emotion","file":"resemotenet_fer2013.pth"}`
- **THEN** 返回 200、`current` 为该文件名、`applies` 为 `next_start`，且选择被写入持久化文件

#### Scenario: 拒绝路径穿越

- **WHEN** 提交的 `file` 含 `..`、路径分隔符、绝对路径、非白名单后缀或指向目录外文件
- **THEN** 接口返回 400 与可读错误说明，且不修改已保存的选择

#### Scenario: 记录失效时回退

- **WHEN** 持久化文件记录了一个已被删除或不再满足过滤条件的权重
- **THEN** `current` 回退为 `DEFAULT_EMOTION_MODEL` 的文件名

### Requirement: 选择在下一次启动分析时生效

模型切换 SHALL 在用户下一次点击「开始分析」时生效，MUST NOT 即时热加载。
`AnalysisSession.start()` SHALL 对比已加载模型与已保存选择，不一致时先释放旧资源再加载新权重。
运行中 MUST 允许保存选择但不得打断当前帧循环。

#### Scenario: 停止后重新开始生效

- **WHEN** 用户在弹窗保存了另一个模型，停止分析后再次点击「开始分析」
- **THEN** 服务端 `start()` 检测到选择变化，释放旧模型并加载新权重，后续 `/api/analyze` 使用新模型

#### Scenario: 选择未变时跳过重载

- **WHEN** 用户未修改选择、重复点击「开始分析」
- **THEN** 服务端不重新加载 321 MB 权重，会话状态与统计保持不变

#### Scenario: 运行中保存

- **WHEN** 分析正在运行，用户保存了新的模型选择
- **THEN** 接口返回成功且 `session_active=true`，当前帧循环继续使用原模型，界面提示「停止并重新开始分析后生效」

#### Scenario: 不受支持的权重加载失败

- **WHEN** 选中的权重没有任何适配器能加载，用户点击「开始分析」
- **THEN** `start()` 抛出带文件路径与适配器信息的可读错误，`/api/session/start` 返回 500，用户可改回原模型重试
