# Design: 情绪模型可插拔与模型切换弹窗

## Technical Decisions

### D1: 模型层 / 业务层边界

`adapters.py` 定义 `EmotionModel` 协议，仅暴露：

- `name: str` — 适配器名（兼容旧 `recognizer.backend`）；
- `emotions: tuple[str, ...]` — 恒为项目统一 FER-2013 顺序；
- `infer(face_img: np.ndarray) -> torch.Tensor` — 输入 BGR / 灰度人脸 ROI，
  输出**已按 FER-2013 顺序重排**的七类 logits（一维，未过 softmax）。

网络结构（`ImprovedEmotionCNN`、`ResEmoteNet` 及 SE/Residual 块）、前处理
（48×48 单通道 /255；64×64 三通道灰度 + ImageNet 归一化）、标签重映射
（`RESEMOTE_TO_FER = (3,4,5,0,2,1,6)`）全部属于模型层，移入 `adapters.py`。

`use_model.py` 的业务类只做：`build_adapter(path, device)` → `adapter.infer(roi)` →
`softmax` → `argmax` → 历史平滑 → 绘制。`predict()` 签名与返回三元组不变。

**边界说明（必须写进文档）**：新增一个**与已注册架构同构**的权重，只需放文件 + 选路径；
新增一种**全新架构**，需要在 `adapters.py` 的 `ADAPTER_SPECS` 注册一个签名判别器与
适配器工厂——这是模型层的扩展，不是业务代码的改动。

### D2: 按 checkpoint 签名自动判别

`build_adapter()` 用 `torch.load(..., weights_only=True)` 读 checkpoint，取出
`model_state_dict`（若存在），交给 `detect_adapter(state_dict)`：

- `'fc4.weight' in sd` 且 `sd['conv1.weight'].shape[1] == 3` → `resemotenet`；
- 否则 → `cnn`。

判别与实例化分离，使单元测试无需加载 321 MB 权重。权重加载失败时抛出带文件路径与
适配器名的可读错误，由 `/api/session/start` 转成 500。

### D3: 目录服务与路径安全

`model_catalog.py` 只扫描 `EMOTION_MODELS`（不扫描 dlib / openpose）。

- 选项过滤：后缀 ∈ `{'.pth', '.pt'}`、普通文件、体积 ≥ 1 MiB；
  不做 `torch.load` 深度探测，避免每次 `GET /api/models` 重复载入 321 MB。
  `available` 表示「文件层面可选」，架构是否受支持在 `start()` 加载时判定。
- 选择持久化在 `OUTPUTS_ROOT / "model_selection.json"`，原子写（`os.replace`），
  读时校验文件仍在选项清单中，否则回退 `DEFAULT_EMOTION_MODEL`。
- 路径安全 `safe_emotion_path(name)` MUST 拒绝：含 `/`、`\`、`..`、绝对路径、
  非白名单后缀、越出 `EMOTION_MODELS.resolve()` 的符号链接目标、不存在的文件。
  用户可控输入只允许是纯文件名。

### D4: 下次启动生效的实现

前端「停止分析」只暂停帧循环，不释放后端模型；`session.start()` 内 `if self.ready: return`
也会直接跳过加载。因此 MUST 由服务端处理：

```
start():
  selected = catalog.selected_emotion_model()      # Path + filename
  if self.ready and self._emotion_model_file == selected.name: return
  if self.ready: self.close()                       # 释放并递增 generation
  generation_at_start = self._generation
  ... 正常加载，model = selected ...
  publish: self._emotion_model_file = selected.name
```

`close()` 同时释放 MediaPipe / dlib 资源，重建成本可接受，且避免新旧模型状态混杂。
`reset()` 不清空 `_emotion_model_file`。运行中允许保存选择（不打断当前帧），
接口返回 `session_active` 让前端提示「停止并重新开始分析后生效」。

### D5: 前端交互

- 入口：工具组「高级选项」展开区（`.view-switcher` 内）新增 `side-button`，
  与既有「摄像头画面 / 数据面板」并列；新增 `Icon` 名 `model`。
- 弹窗复用 `.trip-modal-backdrop` / `.trip-modal` 视觉基座，追加 `.model-*` 修饰类；
  `role="dialog"` + `aria-modal`，支持 ESC 与遮罩点击关闭。
- 只有一行：`emotion` 标签 + 当前模型名 + `<select>` 下拉框，选项来自
  `GET /api/models`；下拉变更先写本地状态，点「保存选择」才提交
  `POST /api/models/selection`，避免误触。
- 明确展示「选择将在下次开始分析时生效」；`session_active` 时追加提示。

## Risks & Mitigations

| 风险 | 处置 |
|---|---|
| 用户选中不受支持的架构 | `start()` 抛可读错误，界面 toast 显示；弹窗可改回原模型 |
| 路径穿越读取任意本地文件 | 纯文件名 + 后缀白名单 + `resolve().is_relative_to()` 三重校验 |
| 分发时只带了非默认权重 | `setup.ps1` 改为「emotion 目录至少存在一个可用权重」 |
| 切换后概率分布变化影响走神融合 | 文档注明：换模型后须重新提取情绪特征并重训分类器；`reset()` 仍清校准基线 |
| 321 MB 重载阻塞 | 仅在 `start()` 发生，前端已有 `modelLoading` 禁用态与提示 |
| 弹窗新增按钮破坏 e2e 断言 | 按钮放在高级选项展开区内，默认折叠，既有断言不变 |

## Out of Scope

- 新增 / 训练 / 转换权重文件；
- dlib、openpose 的加载链路与切换 UI；
- 即时热加载、并发帧串行化协议；
- 修改识别算法、疲劳权重、走神融合与前端其余交互。
