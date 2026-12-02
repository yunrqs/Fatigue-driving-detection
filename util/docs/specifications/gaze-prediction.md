# 后端视线预测与校准

视线推理由 FastAPI 后端的 GazeFollower 执行。前端仍持有摄像头帧，通过
`/api/analyze` 上传，与疲劳和情绪分析共用同一帧；校准界面将图像帧和屏幕归一化
目标坐标发给后端。后端返回视口归一化的视线坐标，视口外预测保留原值，供展示和分心评估。

## 驾驶校准

点击「开始驾驶」后，页面自动进入全屏并启动校准，无需单独打开校准模块。保持头部、座位和
照明稳定，按目标点顺序注视即可，无需点击。后端使用 GazeFollower 原生
`CalibrationController` 的目标序列和自动采样模式；控制器自动采集各点的有效视线特征，
然后由 `MultivariateRidgeCalibration` 拟合视线模型。

校准完成后自动开始播放驾驶演示视频，并用同步的 GazeFollower 注视点和视频帧运行 EyeCue。
EyeCue 分心概率达到 40% 时判定为分心，语音提示“请专心驾驶”，HUD 仅显示“请勿走神”。
疲劳与分心互相独立；疲劳由 EyeCue 注意力、眼部/肢体和情绪信号加权融合判定。按 Esc
退出全屏并停止驾驶流程。座位或头部位置明显改变后，停止并重新开始驾驶以重新校准；
服务重启会清除校准。

## 数据与边界

`GazePoint` 提供 x/y、normalizedX/Y、viewportWidth/Height、timestamp
及 inViewport；无有效预测时 `frame.point` 为 null。x/y 为网页可视区域的
CSS 像素，原点在左上角，不是操作系统桌面坐标，也不是摄像头图像坐标。
归一化坐标按视口宽高计算，区域外预测保留原值，不截断伪装成边缘落点。
界面和对外结果使用同一滤波坐标。标记不拦截事件，不控制鼠标、不自动点击。

摄像头帧仅在监测和校准请求期间传输到本机 FastAPI 后端，不持久化。
视线功能不自动调用离线 MWDET 分类器。
普通摄像头的实际误差依赖个人、光照和头部姿态，需真人校准验证。

## 实现与部署

- `backend/src/algorithms/gaze_following/engine.py` 载入 FaceLandmarker 与 GazeFollower MNN 模型，
  并通过 GazeFollower 原生 `CalibrationController` 和 `MultivariateRidgeCalibration`
  执行自动校准与后端推理。
- `backend/src/algorithms/gaze_following/eyecue.py` 启动相邻 `eyecue.code` 项目中的
  `.venv312` Python、EyeCue 流式推理脚本和 checkpoint；驾驶页面按视频帧同步提交 GazeFollower
  注视点。
- `backend/src/algorithms/gaze_following/distraction.py` 基于 5 秒滑动窗融合视线偏离、
  周边注视停滞、dlib 头姿和 attention 信号。
- `web-react/src/features/gaze/hooks/useGazePrediction.ts` 负责校准请求和后端结果展示，
  不在浏览器端执行模型推理。
- 后端运行依赖 `MNN`、`pygame`、`screeninfo`、`mediapipe`；模型文件在
  `driver-gaze-demo/GazeFollower/gazefollower/res/model_weights/`。
- 浏览器需支持摄像头，通过 localhost/127.0.0.1 或 HTTPS 使用。

旧 WebGazer 浏览器实现仍保留作参考，但当前应用不导入其服务或算法实现。
