# 架构与迁移映射

```text
.
├── web-react/                       # React + TypeScript 前端
│   ├── src/
│   │   ├── pages/Monitor/           # 监测页面和交互流程
│   │   ├── features/monitoring/     # 请求、摄像头、类型、业务组件
│   │   ├── features/gaze/           # 后端视线预测的校准与展示
│   │   │   ├── components/         # 面板、校准验证、落点标记
│   │   │   ├── hooks/              # useGazePrediction.ts
│   │   │   ├── services/           # 历史浏览器推理服务，当前流程不引用
│   │   │   ├── core/               # 历史浏览器特征与回归实现，当前流程不引用
│   │   │   └── types.ts            # 视线业务类型
│   │   ├── features/bodyrecognition/  # 疲劳驾驶识别展示
│   │   │   ├── components/         # FatiguePanel.tsx 面板
│   │   │   └── types.ts            # FatigueStatus 类型
│   │   ├── components/             # 通用图标
│   │   ├── styles/                 # 全局样式
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── tests/e2e/                  # Playwright 浏览器测试
│   ├── tests/unit/                 # 视线回归算法测试
│   ├── public/mediapipe/face_mesh/  # 历史浏览器运行资源，当前流程不引用
│   └── package.json                # Vite / TypeScript 构建配置同级
├── util/                           # 非代码资源与独立演示模块
│   ├── docs/                       # 架构、接口、开发、部署说明
│   │   ├── papers/                 # 论文
│   │   └── specifications/         # 眨眼与视线模块规格说明
│   ├── data/                       # 训练数据
│   │   ├── raw/                    # fer2013、mwdet、eegmeditation
│   │   └── processed/              # 特征 CSV
│   ├── video/                      # 本地录制视频
│   ├── driver-gaze-demo/           # 独立驾驶视频注视点演示
│   └── pytorch-openpose-master/    # OpenPose 原始参考实现（代码已内联到 backend）
├── backend/
│   ├── src/
│   │   ├── config/                 # paths.py 统一资源路径、model_assets.py 模型寻址
│   │   ├── adapt/                  # 外部接口层
│   │   │   ├── app.py              # 生命周期与静态页面托管
│   │   │   ├── server.py           # 服务入口
│   │   │   ├── index.py            # API 路由注册
│   │   │   └── routes.py           # HTTP 请求映射
│   │   └── app/                    # 内部业务层
│   │       ├── emotion/            # 情绪模型训练与推理
│   │       ├── blink_detection/    # EAR 和眨眼检测
│   │       ├── bodyrecognition/    # dlib 关键点 + 打哈欠 + 头部姿态疲劳识别 + 打电话检测
│   │       ├── gaze_following/     # GazeFollower 推理适配器 + 分心滑动窗评估
│   │       ├── mind_wandering/     # 离线数据、特征、训练、推理及测试
│   │       └── monitoring/         # service.py 分析会话、demo_video.py
│   ├── models/emotion/             # 情绪模型权重
│   ├── models/dlib/                # dlib 68 点关键点模型
│   ├── outputs/                    # 实验结果、模型和训练图
│   ├── tests/unit/                 # 眨眼单元测试
│   ├── tests/integration/          # HTTP 契约测试
│   ├── requirements.txt            # 在线识别依赖
│   └── requirements-dev.txt        # 接口测试依赖

├── .gitignore
└── README.md

```

依赖方向：前端页面 → monitoring 功能；HTTP 路由（adapt）→ 识别服务（app/monitoring）→ app 业务模块。
离线 mind_wandering 也调用其他 app 业务模块；业务模块不依赖 FastAPI 或前端。
`adapt/` 是接口适配层，`app/` 是内部业务层，业务层不反向依赖接口层。
config/paths.py 统一定位数据、模型、输出和前端构建目录。

视线预测与分心评估依赖方向：Monitor 页面捕获帧 → `/api/analyze` → 后端 GazeFollower
输出归一化落点 → `DistractionAssessor` 在 5 秒滑动窗内融合落点时序、dlib 头姿角度和
后端 attention 状态 → `/api/analyze` 返回视线、分心风险分值与 distracted 状态 → 前端综合
疲劳/分心分级，驱动 HUD、声音告警、热区图和行程统计。

驾驶启动时暂时释放网页摄像头，并通过 `/api/gaze/session/start` 启动 GazeFollower 的
OpenCV 摄像头采集线程；前端只轮询 `/api/gaze/session/state` 显示目标进度。采集线程
只运行 MediaPipe FaceLandmarker、GazeFollower MNN 推理和原生回归采样，不调用疲劳、
情绪或分心分析，也不逐帧截图、JPEG 编码和发送 HTTP。每个校准点采集 20 帧，前端
58 秒超时会取消校准；校准完成后停止原生采集、恢复网页摄像头，再加载其他分析模型
并启动 EyeCue 视频推理。模型文件位于 `util/driver-gaze-demo/GazeFollower`，不进入前端构建。
后端在首次创建推理引擎时将 sibling 项目源码根目录加入 `sys.path`，以避免运行其
`setup.py` 时产生构建副作用；运行时依赖由 `backend/requirements.txt` 显式声明。
`distraction_probability` 是可解释规则加权的 0–100 风险分值，未用标注数据集做概率校准，
因此不能解释为统计学概率或医学诊断。

```mermaid
flowchart LR
  F[前端摄像头帧] --> A[节点 8：疲劳 / 头姿 / attention]
  F --> G[节点 9：后端 GazeFollower]
  G --> D[认知分心评估：5 秒滑动窗]
  A --> D
  D --> S[节点 10：视线状态综合判定]
  A --> M[节点 11：多模态综合评估]
  S --> M
  M --> R{节点 12：疲劳等级或分心风险}
  R --> H[节点 13：HUD / 声音 / 语音 / 视线热区]
  R --> T[节点 14：行程总结与分心统计]
```

HUD 在检测到人脸且疲劳评分低于 10 时显示绿色“暂未发现疲劳现象”。MP4 播放期间，EyeCue 分心风险低于 25% 时按正常疲劳状态展示，25%–40%（不含 40%）显示黄色“请专心驾驶”，达到 40% 时判定为认知分心并显示红色“请勿走神”。分心提示独立于疲劳评分，优先显示且每次只显示一条主提示；驾驶演示进入综合危险级别时，视频边缘周期性泛红光。

疲劳驾驶依赖方向：Monitor 页面 → features/bodyrecognition/components/FatiguePanel；
后端 app/monitoring/service.py → app/bodyrecognition → dlib。
bodyrecognition 在 Python 后端计算，结果与眨眼、情绪、视线与分心评估一起打包在 /api/analyze 响应中返回；
前端 features/bodyrecognition 仅负责展示，连续张嘴（MAR）超过阈值达到 yawn_seconds 即置 is_drowsy 并触发疲劳驾驶预警。

| 原位置 | 新位置 |
| --- | --- |
| web-react/backend/main.py | backend/src/adapt/{app.py,index.py,routes.py} |
| web-react/backend/analysis.py | backend/src/app/monitoring/service.py |
| emo/emotion | backend/src/app/emotion |
| zhayan/blink_detection | backend/src/app/blink_detection |
| mind_wandering | backend/src/app/mind_wandering |
| emo/models | backend/models/emotion |
| outputs | backend/outputs |
| emo/emotion/FER-2013 | util/data/raw/fer2013 |
| web-react/src/App.tsx 的页面实现 | web-react/src/pages/Monitor/index.tsx |
| web | 删除，唯一前端为 web-react |
| web-react/src/features/gaze/useGazePrediction.ts | web-react/src/features/gaze/hooks/useGazePrediction.ts |
| web-react/src/features/gaze/service.ts | web-react/src/features/gaze/services/gazeService.ts |
| web-react/tests/gaze-regression.test.mjs | web-react/tests/unit/gaze-regression.test.mjs |
| openface-master/demos/fatigue_detector.py | backend/src/app/bodyrecognition/fatigue_detector.py |
| openface-master/models/dlib/shape_predictor_68_face_landmarks.dat | backend/models/dlib/shape_predictor_68_face_landmarks.dat |

视线预测已迁移到后端部署；历史浏览器推理实现仍在源码中供参考，但不由应用导入。
算法计算和训练参数保持原样；其他调整仅涉及模块组织、包导入、资源路径与入口配置。
Python 采用从根目录运行 `python -m backend.src...` 的包入口，避免普通模块的 sys.path 注入和同名 config 冲突；
仅 GazeFollower sibling 源码加载例外，见上文。
源码、数据、权重和生成产物分开管理。保留已有本地虚拟环境和前端依赖目录，不将缓存视为源码。

`backend/models/` 不在版本库中，因此 dlib 关键点模型的取用统一由
`backend/src/config/model_assets.py` 负责：按“环境变量 → 显式路径 → 仓库目录 → 用户缓存”的顺序查找，
全部缺失时下载官方 `.bz2`、流式解压、校验体积后原子落盘；仍失败则抛出含搜索路径与手动下载方式的可执行错误。
OpenPose 上半身权重没有稳定直链，属于可选增强，缺失时 `FatigueDetector` 降级为打哈欠 + 头部姿态。
