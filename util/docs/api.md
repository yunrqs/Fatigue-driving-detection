# 监测 API

基础地址：http://127.0.0.1:8001。

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| GET | /api/health | 返回 ok、模型 ready 状态及 api_contract 版本标识 |
| GET | /api/drive-demo-video | 提供 GazeFollower 默认 20 秒视频；首次请求会缓存转码为浏览器兼容的 H.264 |
| POST | /api/gaze/session/start | 暂停网页摄像头采集后，由后端 OpenCV 摄像头线程仅运行 GazeFollower |
| GET | /api/gaze/session/state | 获取摄像头线程最新的 GazeFollower 校准状态 |
| POST | /api/gaze/session/stop | 停止校准摄像头线程，保留已完成的校准映射 |
| POST | /api/session/start | 加载模型、启动识别会话 |
| POST | /api/session/reset | 重置疲劳、情绪、attention、分心时序及帧统计（保留本次会话的视线校准） |
| POST | /api/analyze | multipart/form-data 上传 frame；仅模拟驾驶视频播放时设置 `distraction_enabled=true` |
| POST | /api/gaze/calibration/start | 清空并开始 GazeFollower 原生自动采样 13 点校准，返回当前目标 |
| POST | /api/gaze/calibration/finish | 拟合校准映射，返回目标/预测点与误差数据 |
| POST | /api/gaze/calibration/cancel | 取消并清除未完成的校准样本 |

图像上限仍为 5 MiB。缺失、空或损坏图片返回 400，超限返回 413，模型未就绪返回 409。
自动校准仅运行 GazeFollower，每个校准点采集 20 帧。校准使用与
`watch_and_assess.py` 相同的后端 OpenCV 摄像头采集线程，避免逐帧 JPEG/HTTP 上传；
完成后释放该摄像头，再恢复网页摄像头并加载其余检测模型。前端在 58 秒时取消超时校准。
模型加载、重置或分析异常返回 500，错误说明在 detail 字段。
分析返回疲劳、头姿、情绪及 `gaze` 归一化落点。普通分析仅运行疲劳检测；attention 与分心
评估只在模拟驾驶视频播放期间启用。启用后，`distracted` 仅在分心风险分值达到 60% 时为
`true`；未启用或视线未完成校准时，attention 与分心概率为 `null` 且 `distracted` 为 `false`。
`phone_call_detection_available` 表示 OpenPose 权重是否已加载；不可用时电话手势判断不会触发。
`phone_call_detected` 和 `phone_call_duration_seconds` 表示 OpenPose 肢体姿态估算到的
持续打电话手势；这是手腕靠近耳部且手肘弯曲的姿态启发式，不代表确认检测到手机物体。
校准过程中 `/api/analyze` 持续返回当前自动采样目标和进度；校准完成后 fit 结果包含
每个点的目标坐标、训练样本预测均值以及平均误差。
分心值为基于 5 秒滑动窗的启发式风险分值，并非经数据集校准的统计概率。
离线 MWDET 分类模型仍使用独立特征输入。
前端要求 health 响应的 `api_contract` 为 `gaze-distraction-v5`，启动脚本不会复用旧后端。
默认视频文件位于同级 `eyecue.code/driving_continuous_groups/TrafficGaze_12_432-831.mp4`。
后端运行还需安装 `backend/requirements.txt` 中声明的 GazeFollower 依赖和
`driver-gaze-demo/GazeFollower` 中的模型文件。
