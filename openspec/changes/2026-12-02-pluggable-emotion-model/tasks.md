# Tasks

## 1. 模型层与业务层解耦

- [x] 1.1 新增 `backend/src/app/emotion/adapters.py`：`EmotionModel` 协议、
      `ImprovedEmotionCNN` / `ResEmoteNet` 结构、`RESEMOTE_TO_FER` 重映射、
      `detect_adapter()` 与 `build_adapter()`。
- [x] 1.2 重构 `use_model.py`：删除结构与分支，业务层只调 `adapter.infer()`；
      保留 `EMOTIONS` 导出、`recognizer.backend`、`preprocess_face()` 委托与 `predict()` 签名。

## 2. 目录服务与接口

- [x] 2.1 新增 `backend/src/config/model_catalog.py`：扫描、过滤、选择持久化、
      路径安全校验与 `emotion_catalog()` 组装。
- [x] 2.2 `routes.py` 增加 `GET /api/models` 与 `POST /api/models/selection`，
      非法输入返回 400，保存返回 `applies: "next_start"`。

## 3. 启动期重载

- [x] 3.1 `service.py` 记录 `_emotion_model_file`；`start()` 对比选择，
      不一致时 `close()` 后重新加载；`reset()` 保留该字段。

## 4. 前端

- [x] 4.1 `types.ts` / `api.ts` 增加模型清单与选择接口类型及请求函数。
- [x] 4.2 新增 `ModelSwitchModal.tsx`：单行 emotion + 下拉框，保存/关闭、ESC 与遮罩关闭、
      生效时机提示。
- [x] 4.3 `Icon.tsx` 增加 `model` 图标；`Sidebar.tsx` 高级选项展开区增加「模型切换」按钮。
- [x] 4.4 `Monitor/index.tsx` 管理弹窗状态、加载清单、提交选择与提示；`global.css` 追加样式。

## 5. 测试与文档

- [x] 5.1 新增 `backend/tests/unit/test_model_catalog.py`（扫描、路径安全、持久化、回退、
      适配器判别）与 `test_api.py` 的接口用例。
- [x] 5.2 同步 `README.md`、`backend/src/app/emotion/README.md`、
      `util/docs/development.md`、`setup.ps1`。
- [x] 5.3 全量验证：后端 30+ 项、走神 20 项、`tsc --noEmit` + `vite build`、
      与 fuxian2 参考实现逐图比对概率、切换/回退冒烟。

## 验收

- 把第三个与已支持架构同构的权重放入 `backend/models/emotion/` 后，弹窗出现该选项，
  选中并重新开始分析即生效，`use_model.py` / `service.py` 业务代码零改动。
- 非法文件名（`../secret.pth`、绝对路径、非白名单后缀）被 400 拒绝。
- 既有 `/api/analyze` 响应字段与前端交互不变，全部既有测试通过。
