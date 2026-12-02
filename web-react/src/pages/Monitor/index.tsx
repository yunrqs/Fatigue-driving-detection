import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import * as api from '../../features/monitoring/api';
import { captureVideo, playCamera, toJpeg } from '../../features/monitoring/camera';
import Sidebar from '../../features/monitoring/components/Sidebar';
import ResultPanels from '../../features/monitoring/components/ResultPanels';
import DriverHud from '../../features/monitoring/components/DriverHud';
import TripSummaryModal from '../../features/monitoring/components/TripSummaryModal';
import ModelSwitchModal from '../../features/monitoring/components/ModelSwitchModal';
import Icon from '../../components/Icon';
import type {
  AnalysisResult, ChartPoint, DriverEvent, Emotion, EmotionModelCatalog, FatigueAssessment,
  FatigueLevel, Sensitivity, TripSummary,
} from '../../features/monitoring/types';
import {
  DISTRACTION_DANGER_THRESHOLD,
  RiskLeveler,
  SENSITIVITY_CONFIG,
} from '../../features/monitoring/fatigueScoring';
import { playAlarm, playChime, primeAudio, speak } from '../../features/monitoring/alerts';
import GazePanel from '../../features/gaze/components/GazePanel';
import { useGazePrediction } from '../../features/gaze/hooks/useGazePrediction';
import type { BodyPoseStatus } from '../../features/bodyrecognition/types';
import {
  GAZE_HEATMAP_CELL_COUNT, gazeHeatmapCellIndex,
} from '../../features/monitoring/components/GazeHeatmap';
import { getFrogImageLoader } from '../../features/monitoring/core/face-mask-loader.mjs';
import { resolveFaceMaskState } from '../../features/monitoring/core/face-mask-state.mjs';
import { coverDrawParams, FACE_MASK_GEOMETRY, resolveMaskRect } from '../../features/monitoring/core/face-mask-geometry.mjs';
import type { FaceMaskPrevious } from '../../features/monitoring/core/face-mask-state.mjs';
import type { FaceBoxTuple } from '../../features/monitoring/core/face-mask-geometry.mjs';

// 情绪中文标签，供摄像头画面人脸框叠加显示（与 ResultPanels 的情绪映射一致）。
const EMOTION_LABEL: Record<Emotion, string> = {
  angry: '愤怒', disgust: '厌恶', fear: '恐惧', happy: '愉悦',
  sad: '悲伤', surprise: '惊讶', neutral: '中性',
};

// 遮挡兜底纯色：不透明，任何失败路径都用它铺满遮挡矩形，不允许透出真实人脸。
const MASK_FALLBACK_COLOR = '#10243a';

// 人脸框与情绪标签的绘制逻辑。原样抽出，供「遮挡开启」与「遮挡关闭」两条分支共用，
// 保证关闭遮挡后既有人脸框与标注行为完全不变。
function drawFaceAnnotation(context: CanvasRenderingContext2D, result: AnalysisResult) {
  if (!result.face_box) return;
  const [x, y, width, height] = result.face_box;
  const color = result.blink_detected ? '#ffbd68' : '#42e8d1';
  context.strokeStyle = color;
  context.lineWidth = 2;
  context.setLineDash([12, 7]);
  context.strokeRect(x, y, width, height);
  context.setLineDash([]);

  // 人脸框上方叠加情绪标签：情绪 + 置信度 + 睁/闭眼状态，与框绑定显示。
  const emotionText = result.emotion ? EMOTION_LABEL[result.emotion] : '—';
  const confText = result.emotion_confidence != null ? `${Math.round(result.emotion_confidence * 100)}%` : '';
  const stateText = result.blink_detected ? '闭眼' : '睁眼';
  const label = `${emotionText}${confText ? ` ${confText}` : ''} · ${stateText}`;

  context.font = '12px "Microsoft YaHei", system-ui, sans-serif';
  const textWidth = context.measureText(label).width;
  const padX = 8;
  const boxHeight = 21;
  const labelX = x;
  const labelY = Math.max(0, y - boxHeight - 4);
  context.fillStyle = 'rgba(7,16,29,.85)';
  context.fillRect(labelX, labelY, textWidth + padX * 2, boxHeight);
  context.fillStyle = color;
  context.textBaseline = 'middle';
  context.fillText(label, labelX + padX, labelY + boxHeight / 2 + 1);
  context.textBaseline = 'alphabetic';
}

// 上传到后端的帧做了水平镜像（captureVideo 内 scale(-1,1)），OpenPose 返回的
// left/right 与用户真实左右相反；这里交换左右字段让面板数据与真实肢体一致。
// 坐标值本身不改动，因此画面上的骨架标注位置不受影响。
function alignPoseSides(pose: BodyPoseStatus | null): BodyPoseStatus | null {
  if (!pose) return pose;
  return {
    ...pose,
    left_ear: pose.right_ear,
    right_ear: pose.left_ear,
    left_shoulder: pose.right_shoulder,
    right_shoulder: pose.left_shoulder,
    left_elbow: pose.right_elbow,
    right_elbow: pose.left_elbow,
    left_wrist: pose.right_wrist,
    right_wrist: pose.left_wrist,
    left_hip: pose.right_hip,
    right_hip: pose.left_hip,
    left_elbow_angle: pose.right_elbow_angle,
    right_elbow_angle: pose.left_elbow_angle,
    left_wrist_raise: pose.right_wrist_raise,
    right_wrist_raise: pose.left_wrist_raise,
  };
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : '操作失败，请重试';
}

function mapGazeToEyeCuePoint(
  normalizedX: number,
  normalizedY: number,
  video: HTMLVideoElement,
  frameWidth: number,
  frameHeight: number,
): [number, number] | null {
  if (!video.videoWidth || !video.videoHeight) return null;
  const rect = video.getBoundingClientRect();
  const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
  const contentWidth = video.videoWidth * scale;
  const contentHeight = video.videoHeight * scale;
  const left = rect.left + (rect.width - contentWidth) / 2;
  const top = rect.top + (rect.height - contentHeight) / 2;
  const gazeX = normalizedX * window.innerWidth;
  const gazeY = normalizedY * window.innerHeight;
  if (gazeX < left || gazeY < top || gazeX >= left + contentWidth || gazeY >= top + contentHeight) {
    return null;
  }
  return [
    ((gazeX - left) / contentWidth) * frameWidth,
    ((gazeY - top) / contentHeight) * frameHeight,
  ];
}

// OpenPose 上半身关键点名称，与后端 BodyPoseResult 字段保持一致。
type PoseKey = 'nose' | 'neck' | 'left_shoulder' | 'right_shoulder'
  | 'left_elbow' | 'right_elbow' | 'left_wrist' | 'right_wrist'
  | 'left_hip' | 'right_hip';

// 连接顺序决定了骨架连线；相邻两点画一条线。
const POSE_BONES: ReadonlyArray<[PoseKey, PoseKey]> = [
  ['nose', 'neck'],
  ['neck', 'left_shoulder'], ['neck', 'right_shoulder'],
  ['left_shoulder', 'right_shoulder'],
  ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'],
  ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'],
  ['left_hip', 'right_hip'],
];

function drawPoseKeypoints(context: CanvasRenderingContext2D, pose: BodyPoseStatus) {
  const points: Record<PoseKey, [number, number] | null> = {
    nose: pose.nose, neck: pose.neck,
    left_shoulder: pose.left_shoulder, right_shoulder: pose.right_shoulder,
    left_elbow: pose.left_elbow, right_elbow: pose.right_elbow,
    left_wrist: pose.left_wrist, right_wrist: pose.right_wrist,
    left_hip: pose.left_hip, right_hip: pose.right_hip,
  };
  const color = '#b48cff';
  context.strokeStyle = color;
  context.fillStyle = color;
  context.lineWidth = 2;
  context.setLineDash([]);
  for (const [a, b] of POSE_BONES) {
    const start = points[a];
    const end = points[b];
    if (!start || !end) continue;
    context.beginPath();
    context.moveTo(start[0], start[1]);
    context.lineTo(end[0], end[1]);
    context.stroke();
  }
  for (const key of Object.keys(points) as PoseKey[]) {
    const point = points[key];
    if (!point) continue;
    context.beginPath();
    context.arc(point[0], point[1], 3, 0, Math.PI * 2);
    context.fill();
  }
}

const LEVEL_RANK: Record<FatigueLevel, number> = { none: 0, mild: 1, moderate: 2, severe: 3 };

export default function App() {
  // useState 保存需要显示到页面的数据；useRef 保存视频、媒体流和请求等对象。
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [gazeSessionActive, setGazeSessionActive] = useState(false);
  const [driving, setDriving] = useState(false);
  const [driveStarting, setDriveStarting] = useState(false);
  const [driveCalibrationStarted, setDriveCalibrationStarted] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [service, setService] = useState({ online: false, text: '服务检查中' });
  const [clock, setClock] = useState(new Date().toLocaleTimeString('zh-CN', { hour12: false }));
  const [resolution, setResolution] = useState('—');
  const [videoAspectRatio, setVideoAspectRatio] = useState(16 / 9);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [fps, setFps] = useState('0.0');
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [history, setHistory] = useState<ChartPoint[]>([]);
  const [toast, setToast] = useState({ message: '', error: false });
  const [showPoseKeypoints, setShowPoseKeypoints] = useState(false);
  // 人脸遮挡开关，默认开启；关闭后恢复原有人脸框与标注行为。
  const [faceMaskEnabled, setFaceMaskEnabled] = useState(true);
  // 遮挡开关的同步镜像：clearOverlay 是命令式路径，必须读到最新开关值，
  // 不能依赖 effect 闭包（可能滞后一帧）。每次渲染同步更新。
  const faceMaskEnabledRef = useRef(faceMaskEnabled);
  faceMaskEnabledRef.current = faceMaskEnabled;
  // 状态归并的历史值，以及最近一次有效人脸框与其时间戳（供缺框时短时沿用）。
  const maskPreviousRef = useRef<FaceMaskPrevious | null>(null);
  const lastFaceBoxRef = useRef<FaceBoxTuple | null>(null);
  const lastFaceSeenAtRef = useRef<number | null>(null);
  // 视图切换：摄像头页放实时画面与控制，数据页放结果面板。视频元素始终挂载，切换不影响采集与分析。
  const [view, setView] = useState<'camera' | 'data'>('camera');

  // —— 驾驶辅助（真实驾驶场景）相关状态 ——
  const [muted, setMuted] = useState(false);
  const [nightMode, setNightMode] = useState(false);
  const [sensitivity, setSensitivity] = useState<Sensitivity>('standard');
  const [fatigueAssessment, setFatigueAssessment] = useState<FatigueAssessment | null>(null);
  const [driveSeconds, setDriveSeconds] = useState(0);
  const [events, setEvents] = useState<DriverEvent[]>([]);
  const [tripSummary, setTripSummary] = useState<TripSummary | null>(null);
  const [eyeCueProbability, setEyeCueProbability] = useState<number | null>(null);

  // 模型切换弹窗：清单从后端拉取，选择保存后在下次「开始分析」时生效。
  const [modelSwitchOpen, setModelSwitchOpen] = useState(false);
  const [modelCatalog, setModelCatalog] = useState<EmotionModelCatalog | null>(null);
  const [modelBusy, setModelBusy] = useState(false);
  const [modelError, setModelError] = useState('');
  const [modelNotice, setModelNotice] = useState('');

  const cameraVideoRef = useRef<HTMLVideoElement>(null);
  const driveVideoRef = useRef<HTMLVideoElement>(null);
  const gazeSessionActiveRef = useRef(false);
  const gaze = useGazePrediction(cameraOn, analyzing, gazeSessionActive);
  const [gazeHeatmapCounts, setGazeHeatmapCounts] = useState<number[]>(
    () => Array(GAZE_HEATMAP_CELL_COUNT).fill(0),
  );
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const facePreviewRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  // 视频文件回退：摄像头不可用时用本地视频播放，video 元素作为同一采集源。
  const videoUrlRef = useRef<string | null>(null);
  const videoFileInputRef = useRef<HTMLInputElement>(null);
  const mountedRef = useRef(true);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const pendingFrameRef = useRef<Promise<void> | null>(null);
  // 每次停止时更新编号，旧请求返回后发现编号不同，就不再更新页面。
  const runIdRef = useRef(0);

  // 帧循环里读这些值用 ref，避免异步分析闭包读到过期的行程统计。
  const mutedRef = useRef(false);
  const sensitivityRef = useRef<Sensitivity>('standard');
  const riskLevelerRef = useRef(new RiskLeveler());
  const lastRiskAtRef = useRef<number | null>(null);
  const lastModerateAlarmAtRef = useRef<number>(-Infinity);
  const lastSevereAlarmAtRef = useRef<number>(-Infinity);
  const lastFatigueLevelRef = useRef<FatigueLevel>('none');
  const lastDriverRiskRef = useRef<'safe' | 'caution' | 'danger'>('safe');
  const lastHighDistractionRef = useRef(false);
  const lastPhoneCallRef = useRef(false);
  const distractionEventCountRef = useRef(0);
  const distractionProbabilitySumRef = useRef(0);
  const distractionProbabilityCountRef = useRef(0);
  const tripStartedAtRef = useRef<number | null>(null);
  const eventIdRef = useRef(0);
  const driveSessionActiveRef = useRef(false);
  const driveStartIdRef = useRef(0);
  const fullAnalysisReadyRef = useRef(false);
  const eyeCueSessionStartedRef = useRef(false);
  const eyeCueStopPromiseRef = useRef<Promise<void> | null>(null);
  const eyeCueProbabilityRef = useRef<number | null>(null);
  const eyeCueMetadataRef = useRef<{ fps: number; frame_count: number; width: number; height: number } | null>(null);
  const eyeCueWindowRef = useRef<Array<{ frameIndex: number; point: [number, number] }>>([]);
  const lastEyeCueSubmittedFrameRef = useRef(-1);
  const lastEyeCueResultFrameRef = useRef(-1);
  const distractionProbability = driving ? eyeCueProbability : null;

  // 会话启动时一次性预加载 14 张奶娃表情贴图，命中浏览器缓存；后续状态切换只换引用。
  useEffect(() => { getFrogImageLoader(); }, []);

  useEffect(() => { mutedRef.current = muted; }, [muted]);
  useEffect(() => { sensitivityRef.current = sensitivity; }, [sensitivity]);

  // 连续驾驶时长：以一次行程开始时刻为起点每秒推进，结束监测或重置统计时清零。
  useEffect(() => {
    const timer = setInterval(() => {
      if (tripStartedAtRef.current != null) {
        setDriveSeconds(Math.floor((Date.now() - tripStartedAtRef.current) / 1000));
      }
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  function addEvent(kind: DriverEvent['kind'], label: string) {
    const entry: DriverEvent = {
      id: ++eventIdRef.current,
      time: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
      kind,
      label,
    };
    setEvents((previous) => [entry, ...previous].slice(0, 100));
  }

  // 疲劳事件只在等级跃迁时记录；分心事件在 EyeCue 预测结果到达时记录。
  useEffect(() => {
    const level = fatigueAssessment?.level ?? 'none';
    const previousLevel = lastFatigueLevelRef.current;
    const fatigueEscalated = LEVEL_RANK[level] > LEVEL_RANK[previousLevel];
    if (level !== lastFatigueLevelRef.current) {
      if (level !== 'none') {
        const label = level === 'severe' ? '重度疲劳' : level === 'moderate' ? '中度疲劳' : '轻度疲劳';
        addEvent(level as DriverEvent['kind'], label);
      }
      lastFatigueLevelRef.current = level;
    }
    const highDistraction = driving
      && (distractionProbability ?? 0) >= DISTRACTION_DANGER_THRESHOLD;

    const phoneCallDetected = result?.phone_call_detected ?? false;
    const phoneCallStarted = phoneCallDetected && !lastPhoneCallRef.current;
    if (phoneCallStarted && !mutedRef.current) {
      playAlarm();
      if (!highDistraction) speak('请勿驾驶时打电话');
    }

    const risk = fatigueAssessment?.driverRiskLevel ?? 'safe';
    const riskEscalated = risk !== lastDriverRiskRef.current || (risk === 'danger' && fatigueEscalated);
    if (riskEscalated && !mutedRef.current && !phoneCallDetected) {
      const nowMs = performance.now();
      const config = SENSITIVITY_CONFIG[sensitivityRef.current];
      if (risk === 'caution' && nowMs - lastModerateAlarmAtRef.current >= config.moderateCooldownSec * 1000) {
        lastModerateAlarmAtRef.current = nowMs;
        playChime();
      } else if (risk === 'danger' && nowMs - lastSevereAlarmAtRef.current >= config.severeCooldownSec * 1000) {
        lastSevereAlarmAtRef.current = nowMs;
        playAlarm();
        if (!highDistraction) speak('检测到疲劳驾驶，请立即靠边停车休息');
      }
    }
    lastDriverRiskRef.current = risk;
    lastPhoneCallRef.current = phoneCallDetected;
  }, [driving, fatigueAssessment, result, distractionProbability]);

  function notify(message: string, error = false) {
    if (!mountedRef.current) return;
    clearTimeout(toastTimerRef.current);
    setToast({ message, error });
    toastTimerRef.current = setTimeout(() => setToast({ message: '', error: false }), 3200);
  }

  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    async function refreshHealth() {
      try {
        const health = await api.checkHealth();
        const compatible = health.ok && api.isBackendCompatible(health);
        if (!cancelled) {
          setService({
            online: compatible,
            text: compatible
              ? health.ready ? '识别服务就绪' : '服务在线 · 模型待加载'
              : '后端版本不匹配 · 需重启',
          });
        }
      } catch {
        if (!cancelled) setService({ online: false, text: '识别服务离线' });
      }
    }
    void refreshHealth();
    const healthTimer = setInterval(refreshHealth, 10000);
    const clockTimer = setInterval(() => setClock(new Date().toLocaleTimeString('zh-CN', { hour12: false })), 1000);
    return () => {
      cancelled = true;
      mountedRef.current = false;
      runIdRef.current += 1;
      clearInterval(healthTimer);
      clearInterval(clockTimer);
      clearTimeout(toastTimerRef.current);
      closeSource();
      if (gazeSessionActiveRef.current) {
        void api.cancelGazeCalibration().catch(() => undefined);
        gazeSessionActiveRef.current = false;
      }
      if (driveVideoRef.current) driveVideoRef.current.pause();
    };
  }, []);

  // 把 canvas 同步铺满不透明兜底色，并重置变换，避免沿用镜像/缩放导致覆盖不全。
  // 用于命令式清空路径（暂停/重置/停止）与导出降级：任意时刻都不留下透明、露出真脸的窗口。
  function paintOpaqueFallback(context: CanvasRenderingContext2D, width: number, height: number) {
    context.save();
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.fillStyle = MASK_FALLBACK_COLOR;
    context.fillRect(0, 0, width, height);
    context.restore();
  }

  /**
   * 同步绘制整层 overlay（遮挡 / 人脸框 / 情绪标签 / 关键点）。
   * 抽成函数供 overlay effect 复用，避免重复绘制逻辑。
   * 返回 true 表示 overlay 上已确定存在不透明遮挡（或遮挡关闭、本就无需遮挡）；
   * 返回 false 表示遮挡开启却无法绘制，调用方必须在导出 canvas 上补不透明兜底色。
   */
  function renderOverlay(): boolean {
    const canvas = overlayRef.current;
    if (!canvas) return false;
    const context = canvas.getContext('2d');
    if (!context) return false;
    context.clearRect(0, 0, canvas.width, canvas.height);

    // 遮挡关闭：完全恢复原有绘制（人脸框/情绪标签/关键点），不画任何遮挡。
    if (!faceMaskEnabledRef.current) {
      if (!analyzing || !cameraOn || !result) return true;
      canvas.width = result.frame_width;
      canvas.height = result.frame_height;
      drawFaceAnnotation(context, result);
      if (showPoseKeypoints && result.pose?.person_detected) {
        drawPoseKeypoints(context, result.pose);
      }
      return true;
    }

    // 遮挡开启但摄像头未开：画面是占位图（z-index 高于 overlay）、无真实人脸；
    // 仍同步铺满兜底色，保证 overlay 自身不透明，杜绝任何透明窗口。
    if (!cameraOn) {
      paintOpaqueFallback(context, canvas.width, canvas.height);
      return true;
    }

    // 统一 overlay 尺寸：有分析结果用分析帧尺寸，否则用视频尺寸。
    // 不假定两个 canvas 同尺寸，后续截图合成按导出尺寸等比缩放。
    const video = cameraVideoRef.current;
    const frameWidth = result ? result.frame_width : (video?.videoWidth || canvas.width);
    const frameHeight = result ? result.frame_height : (video?.videoHeight || canvas.height);
    if (canvas.width !== frameWidth) canvas.width = frameWidth;
    if (canvas.height !== frameHeight) canvas.height = frameHeight;

    // 记录最近一次有效人脸框，供 face_box 缺失时短时沿用。
    const faceBox = result?.face_box ?? null;
    if (faceBox && faceBox[2] > 0 && faceBox[3] > 0) {
      lastFaceBoxRef.current = faceBox;
      lastFaceSeenAtRef.current = performance.now();
    }

    // 状态归并：用 eye_state（带连续帧约束）而非单帧 blink_detected 选择贴图槽位。
    const { key, previous } = resolveFaceMaskState({
      emotion: result?.emotion ?? null,
      eyeState: result?.eye_state ?? null,
      previous: maskPreviousRef.current,
    });
    maskPreviousRef.current = previous;

    // 本帧遮挡矩形：有框用外扩，无框短时沿用最近框，超时/从未有框用中央兜底。
    const { rect, source } = resolveMaskRect({
      faceBox,
      lastFaceBox: lastFaceBoxRef.current,
      lastSeenAt: lastFaceSeenAtRef.current,
      now: performance.now(),
      frameWidth: canvas.width,
      frameHeight: canvas.height,
      timeoutMs: FACE_MASK_GEOMETRY.lastBoxTimeoutMs,
    });

    // 从未有框/超时/未开始分析时人脸位置未知，先铺满整个画面不透明底色，杜绝漏脸。
    if (source === 'center') {
      paintOpaqueFallback(context, canvas.width, canvas.height);
    }

    const loader = getFrogImageLoader();
    const image = loader.select(key);
    const params = image ? coverDrawParams(image.naturalWidth, image.naturalHeight, rect) : null;
    if (image && params) {
      // 不透明贴图按 cover 铺满外扩矩形，盖住额头、下巴与脸侧。
      context.drawImage(
        image, params.sx, params.sy, params.sw, params.sh,
        params.dx, params.dy, params.dw, params.dh,
      );
    } else {
      // 失败即遮挡：图片未加载、解码失败或槽位缺失时，一律画不透明兜底，不跳过绘制。
      context.fillStyle = MASK_FALLBACK_COLOR;
      context.fillRect(rect.x, rect.y, rect.width, rect.height);
    }

    // 绘制顺序：贴图 → 人脸框与情绪标签 → 肢体关键点，保证分析结果不被遮掉。
    // result 存在即绘制标注：暂停/未分析但仍有上一帧结果时，人脸框与标签仍显示在贴图之上。
    if (result) drawFaceAnnotation(context, result);
    if (result && showPoseKeypoints && result.pose?.person_detected) {
      drawPoseKeypoints(context, result.pose);
    }
    return true;
  }

  function clearOverlay() {
    const canvas = overlayRef.current;
    const faceCanvas = facePreviewRef.current;
    if (faceCanvas) faceCanvas.getContext('2d')?.clearRect(0, 0, faceCanvas.width, faceCanvas.height);
    if (!canvas) return;
    const context = canvas.getContext('2d');
    if (!context) return;
    // 遮挡开启时，命令式清空会留下透明帧：passive effect 要等 paint 之后才重绘，
    // 暂停/重置/停止的一瞬间会漏出真脸。改为同步铺满不透明兜底；
    // 只操作 canvas、不读视频源，因此 stopSource 关闭视频后也不会异常。
    if (faceMaskEnabledRef.current) {
      paintOpaqueFallback(context, canvas.width, canvas.height);
    } else {
      context.clearRect(0, 0, canvas.width, canvas.height);
    }
  }

  function pauseAnalysis() {
    const stopEyeCue = eyeCueSessionStartedRef.current;
    eyeCueSessionStartedRef.current = false;
    driveStartIdRef.current += 1;
    driveSessionActiveRef.current = false;
    setDriveStarting(false);
    setDriveCalibrationStarted(false);
    eyeCueMetadataRef.current = null;
    eyeCueWindowRef.current = [];
    lastEyeCueSubmittedFrameRef.current = -1;
    lastEyeCueResultFrameRef.current = -1;
    eyeCueProbabilityRef.current = null;
    setEyeCueProbability(null);
    lastHighDistractionRef.current = false;
    if (gazeSessionActiveRef.current) {
      gazeSessionActiveRef.current = false;
      setGazeSessionActive(false);
      void api.cancelGazeCalibration().catch((error: unknown) => {
        notify(`停止 GazeFollower 校准失败：${errorMessage(error)}`, true);
      });
    }
    runIdRef.current += 1;
    setAnalyzing(false);
    setDriving(false);
    driveVideoRef.current?.pause();
    setFps('0.0');
    clearOverlay();
    if (document.fullscreenElement) {
      void document.exitFullscreen().catch((error: unknown) => {
        notify(`退出全屏失败：${errorMessage(error)}`, true);
      });
    }
    if (stopEyeCue) {
      eyeCueStopPromiseRef.current = api.stopEyeCueSession().catch((error: unknown) => {
        notify(`停止 EyeCue 失败：${errorMessage(error)}`, true);
      });
    }
  }

  async function openCamera() {
    if (streamRef.current) return;
    setCameraLoading(true);
    try {
      if (!navigator.mediaDevices) throw new Error('请通过 localhost、127.0.0.1 或 HTTPS 打开页面');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false,
      });
      const video = cameraVideoRef.current;
      if (!mountedRef.current || !video) {
        stream.getTracks().forEach((track) => track.stop());
        throw new Error('摄像头预览尚未就绪');
      }
      streamRef.current = stream;
      video.srcObject = stream;
      await playCamera(video);
      if (!mountedRef.current) return;
      setResolution(`${video.videoWidth}×${video.videoHeight}`);
      setVideoAspectRatio(video.videoWidth / video.videoHeight);
      setCameraOn(true);
    } catch (error) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      if (cameraVideoRef.current) cameraVideoRef.current.srcObject = null;
      throw error;
    } finally {
      if (mountedRef.current) setCameraLoading(false);
    }
  }

  // 释放当前画面源（摄像头流或本地视频），两条路径共用。
  function closeSource() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoUrlRef.current) {
      URL.revokeObjectURL(videoUrlRef.current);
      videoUrlRef.current = null;
    }
    if (cameraVideoRef.current) {
      cameraVideoRef.current.srcObject = null;
      cameraVideoRef.current.removeAttribute('src');
      cameraVideoRef.current.load();
    }
  }

  function stopSource() {
    pauseAnalysis();
    closeSource();
    setCameraOn(false);
    setResolution('—');
  }

  async function toggleCamera() {
    if (streamRef.current || videoUrlRef.current) {
      stopSource();
      return;
    }
    try {
      await openCamera();
      notify('摄像头已开启，画面只在本机处理。');
    } catch (error) {
      notify(`无法开启摄像头：${errorMessage(error)}`, true);
    }
  }

  // 摄像头不可用时的回退：播放用户选择的本地视频文件，复用同一采集/分析链路。
  async function loadVideoFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = ''; // 允许重复选择同一文件
    if (!file) return;
    stopSource();
    setCameraLoading(true);
    try {
      const url = URL.createObjectURL(file);
      videoUrlRef.current = url;
      const video = cameraVideoRef.current;
      if (!mountedRef.current || !video) {
        closeSource();
        return;
      }
      video.src = url;
      video.loop = true;
      video.muted = true;
      await playCamera(video);
      if (!mountedRef.current) return;
      setResolution(`${video.videoWidth}×${video.videoHeight}`);
      setCameraOn(true);
      notify(`已载入视频「${file.name}」，可开始分析。`);
    } catch (error) {
      closeSource();
      notify(`无法播放该视频：${errorMessage(error)}`, true);
    } finally {
      if (mountedRef.current) setCameraLoading(false);
    }
  }

  async function startAnalysis(): Promise<boolean> {
    if (!(streamRef.current || videoUrlRef.current) || analyzing || modelLoading || resetting) return false;
    const runId = runIdRef.current;
    // 在用户手势内激活音频上下文，否则疲劳告警音会被浏览器静音策略拦截。
    primeAudio();
    setModelLoading(true);
    try {
      // 先等暂停前的请求结束，确保服务器不会同时处理两帧。
      await pendingFrameRef.current;
      const health = await api.checkHealth();
      if (!api.isBackendCompatible(health)) throw new Error(api.BACKEND_VERSION_ERROR);
      await api.startSession();
      if (!mountedRef.current || runId !== runIdRef.current
        || !(streamRef.current || videoUrlRef.current)) return false;
      fullAnalysisReadyRef.current = true;
      setService({ online: true, text: '识别服务就绪' });
      setAnalyzing(true);
      // 首次开始分析视为一次行程的起点；暂停后继续不重置时长。
      if (tripStartedAtRef.current == null) tripStartedAtRef.current = Date.now();
      notify('疲劳与注意力监测已启动；开始驾驶时会自动全屏校准视线。');
      return true;
    } catch (error) {
      if (runId === runIdRef.current) notify(errorMessage(error), true);
      return false;
    } finally {
      if (mountedRef.current) setModelLoading(false);
    }
  }

  async function startGazeCalibrationSession(): Promise<boolean> {
    if (gazeSessionActiveRef.current || resetting) return false;
    const runId = runIdRef.current;
    try {
      await pendingFrameRef.current;
      const health = await api.checkHealth();
      if (!api.isBackendCompatible(health)) throw new Error(api.BACKEND_VERSION_ERROR);
      await api.startGazeSession();
      if (!mountedRef.current || runId !== runIdRef.current) return false;
      gazeSessionActiveRef.current = true;
      setGazeSessionActive(true);
      setService({ online: true, text: 'GazeFollower 校准就绪' });
      if (tripStartedAtRef.current == null) tripStartedAtRef.current = Date.now();
      return true;
    } catch (error) {
      if (runId === runIdRef.current) notify(errorMessage(error), true);
      return false;
    }
  }

  async function startDriving() {
    if (driving || driveStarting || cameraLoading || modelLoading || resetting) return;
    const analysisWasActive = analyzing;
    const browserCameraWasOn = cameraOn || streamRef.current !== null;
    const driveStartId = ++driveStartIdRef.current;
    primeAudio();
    driveSessionActiveRef.current = true;
    setDriveStarting(true);
    eyeCueProbabilityRef.current = null;
    setEyeCueProbability(null);
    lastHighDistractionRef.current = false;
    eyeCueWindowRef.current = [];
    lastEyeCueSubmittedFrameRef.current = -1;
    lastEyeCueResultFrameRef.current = -1;
    let fullscreenRequest: Promise<void>;
    try {
      fullscreenRequest = document.fullscreenElement
        ? Promise.resolve()
        : document.documentElement.requestFullscreen();
      await fullscreenRequest;
      if (driveStartId !== driveStartIdRef.current) return;
      if (analysisWasActive) {
        runIdRef.current += 1;
        setAnalyzing(false);
        await pendingFrameRef.current;
      }
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      if (cameraVideoRef.current) cameraVideoRef.current.srcObject = null;
      setCameraOn(false);
      if (driveStartId !== driveStartIdRef.current) return;
      if (browserCameraWasOn) {
        await new Promise<void>((resolve) => setTimeout(resolve, 150));
      }
      const analysisReady = await startGazeCalibrationSession();
      if (!analysisReady) throw new Error('无法启动驾驶员分析');
      if (driveStartId !== driveStartIdRef.current) return;
      if (!await gaze.beginCalibration()) throw new Error('GazeFollower 视线校准无法启动');
      if (driveStartId !== driveStartIdRef.current) {
        await gaze.cancelCalibration();
        return;
      }
      setDriveCalibrationStarted(true);
      notify('正在全屏校准视线；完成后将自动播放驾驶视频。');
    } catch (error) {
      if (driveStartId !== driveStartIdRef.current) return;
      driveSessionActiveRef.current = false;
      setDriveStarting(false);
      setDriveCalibrationStarted(false);
      driveVideoRef.current?.pause();
      eyeCueMetadataRef.current = null;
      if (gazeSessionActiveRef.current) {
        gazeSessionActiveRef.current = false;
        setGazeSessionActive(false);
        await api.cancelGazeCalibration().catch((stopError: unknown) => {
          notify(`停止 GazeFollower 校准失败：${errorMessage(stopError)}`, true);
        });
      }
      if (browserCameraWasOn) {
        try {
          await openCamera();
          if (analysisWasActive) setAnalyzing(true);
        } catch (cameraError) {
          notify(`恢复摄像头失败：${errorMessage(cameraError)}`, true);
        }
      }
      if (!analysisWasActive) pauseAnalysis();
      if (document.fullscreenElement) {
        void document.exitFullscreen().catch((exitError: unknown) => {
          notify(`退出全屏失败：${errorMessage(exitError)}`, true);
        });
      }
      notify(`无法开始驾驶：${errorMessage(error)}`, true);
    }
  }

  function stopDriving() {
    setDriveStarting(false);
    setDriveCalibrationStarted(false);
    eyeCueMetadataRef.current = null;
    eyeCueWindowRef.current = [];
    setEyeCueProbability(null);
    pauseAnalysis();
    notify('驾驶模拟已停止。');
  }

  useEffect(() => {
    if (!gazeSessionActive) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    async function pollGazeState() {
      try {
        const state = await api.getGazeSessionState();
        if (cancelled || !driveSessionActiveRef.current) return;
        if (state.gaze) gaze.observe(state.gaze);
        timer = setTimeout(pollGazeState, 30);
      } catch (error) {
        if (!cancelled && driveSessionActiveRef.current) {
          stopDriving();
          notify(`GazeFollower 校准采集失败：${errorMessage(error)}`, true);
        }
      }
    }
    void pollGazeState();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [gazeSessionActive]);

  useEffect(() => {
    if (!driveStarting || !driveCalibrationStarted || !driveSessionActiveRef.current) return;
    if (gaze.calibrating) return;
    if (!gaze.calibrated) {
      stopDriving();
      notify(gaze.message.includes('超过 58 秒')
        ? gaze.message
        : '视线校准已取消，驾驶模拟已停止。', true);
      return;
    }

    let cancelled = false;
    async function playCalibratedDrive() {
      const player = driveVideoRef.current;
      if (!player) {
        stopDriving();
        notify('驾驶视频播放器尚未就绪。', true);
        return;
      }
      try {
        if (!fullAnalysisReadyRef.current) {
          runIdRef.current += 1;
          setAnalyzing(false);
          await pendingFrameRef.current;
          if (cancelled || !driveSessionActiveRef.current) return;
          await api.stopGazeSession();
          gazeSessionActiveRef.current = false;
          setGazeSessionActive(false);
          await openCamera();
          if (cancelled || !driveSessionActiveRef.current) return;
          await api.startSession();
          fullAnalysisReadyRef.current = true;
          if (cancelled || !driveSessionActiveRef.current) return;
          setService({ online: true, text: '识别服务就绪' });
          setAnalyzing(true);
        } else {
          await api.stopGazeSession();
          gazeSessionActiveRef.current = false;
          setGazeSessionActive(false);
          await openCamera();
          if (cancelled || !driveSessionActiveRef.current) return;
          setAnalyzing(true);
        }

        await eyeCueStopPromiseRef.current;
        if (cancelled || !driveSessionActiveRef.current) return;
        notify('正在加载 EyeCue 分心预测模型，请稍候。');
        const eyeCueMetadata = await api.startEyeCueSession();
        if (cancelled || !driveSessionActiveRef.current) {
          await api.stopEyeCueSession();
          return;
        }
        eyeCueSessionStartedRef.current = true;
        eyeCueMetadataRef.current = eyeCueMetadata;
        if (player.ended) player.currentTime = 0;
        await player.play();
        if (cancelled || !driveSessionActiveRef.current) return;
        if (player.videoWidth && player.videoHeight) {
          setVideoAspectRatio(player.videoWidth / player.videoHeight);
        }
        setDriveStarting(false);
        setDriveCalibrationStarted(false);
        setDriving(true);
        notify('视线校准完成，驾驶视频与多模态分析已启动。');
      } catch (error) {
        if (!cancelled) {
          stopDriving();
          notify(`驾驶分析启动失败：${errorMessage(error)}`, true);
        }
      }
    }

    void playCalibratedDrive();
    return () => { cancelled = true; };
  }, [driveStarting, driveCalibrationStarted, gaze.calibrating, gaze.calibrated]);

  useEffect(() => {
    function exitDriveOnEscape(event: KeyboardEvent) {
      if (event.key === 'Escape' && driveSessionActiveRef.current) {
        event.preventDefault();
        stopDriving();
      }
    }
    function exitDriveOnFullscreenChange() {
      if (driveSessionActiveRef.current && !document.fullscreenElement) stopDriving();
    }
    document.addEventListener('keydown', exitDriveOnEscape, true);
    document.addEventListener('fullscreenchange', exitDriveOnFullscreenChange);
    return () => {
      document.removeEventListener('keydown', exitDriveOnEscape, true);
      document.removeEventListener('fullscreenchange', exitDriveOnFullscreenChange);
    };
  }, [driving, driveStarting]);

  useEffect(() => {
    if (!analyzing) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const runId = runIdRef.current;
    const frameTimes: number[] = [];
    let lastCompleted = performance.now();

    async function sendFrame() {
      const video = cameraVideoRef.current;
      if (!video || cancelled || runId !== runIdRef.current) return;
      const started = performance.now();
      try {
        const blob = await toJpeg(captureVideo(video, 640));
        if (cancelled || runId !== runIdRef.current) return;
        const driveVideo = driveVideoRef.current;
        const driveVideoPlaying = driveSessionActiveRef.current
          && driveVideo !== null
          && !driveVideo.paused
          && !driveVideo.ended;
        const nextResult = await api.analyzeFrame(blob, driveVideoPlaying);
        if (cancelled || runId !== runIdRef.current) return;
        setResult({ ...nextResult, pose: alignPoseSides(nextResult.pose) });
        gaze.observe(nextResult.gaze);
        const eyeCueMetadata = eyeCueMetadataRef.current;
        const gazeX = nextResult.gaze.normalized_x;
        const gazeY = nextResult.gaze.normalized_y;
        if (
          eyeCueMetadata
          && driveSessionActiveRef.current
          && driveVideo
          && !driveVideo.paused
          && !driveVideo.ended
          && nextResult.gaze.calibrated
          && gazeX != null
          && gazeY != null
        ) {
          const point = mapGazeToEyeCuePoint(
            gazeX,
            gazeY,
            driveVideo,
            eyeCueMetadata.width,
            eyeCueMetadata.height,
          );
          const frameIndex = Math.floor(driveVideo.currentTime * eyeCueMetadata.fps);
          const samples = eyeCueWindowRef.current;
          if (point && frameIndex < eyeCueMetadata.frame_count
            && (samples.length === 0 || frameIndex > samples[samples.length - 1].frameIndex)) {
            samples.push({ frameIndex, point });
            if (samples.length > 8) samples.shift();
          }
          if (
            samples.length === 8
            && samples[7].frameIndex - lastEyeCueSubmittedFrameRef.current >= 8
          ) {
            const window = [...samples];
            lastEyeCueSubmittedFrameRef.current = window[7].frameIndex;
            void api.predictEyeCueWindow({
              frame_indices: window.map(sample => sample.frameIndex),
              gaze_points: window.map(sample => sample.point),
            }).then((prediction) => {
              const activeVideo = driveVideoRef.current;
              if (!driveSessionActiveRef.current || runId !== runIdRef.current
                || !activeVideo || activeVideo.paused || activeVideo.ended) return;
              if (prediction.end_frame < lastEyeCueResultFrameRef.current) return;
              lastEyeCueResultFrameRef.current = prediction.end_frame;
              const probability = prediction.probability * 100;
              distractionProbabilitySumRef.current += probability;
              distractionProbabilityCountRef.current += 1;
              const highDistraction = probability >= DISTRACTION_DANGER_THRESHOLD;
              if (highDistraction && !lastHighDistractionRef.current) {
                distractionEventCountRef.current += 1;
                addEvent('distract', `分心事件 · ${probability.toFixed(0)}%`);
                if (!mutedRef.current) speak('请专心驾驶');
              }
              lastHighDistractionRef.current = highDistraction;
              eyeCueProbabilityRef.current = probability;
              setEyeCueProbability(probability);
            }).catch((error: unknown) => {
              if (driveSessionActiveRef.current && runId === runIdRef.current) {
                notify(`EyeCue 分心预测失败：${errorMessage(error)}`, true);
                stopDriving();
              }
            });
          }
        }
        if (nextResult.gaze.calibrated && gazeX != null && gazeY != null) {
          const cellIndex = gazeHeatmapCellIndex(gazeX, gazeY);
          if (cellIndex != null) {
            setGazeHeatmapCounts((previous) => previous.map((count, index) =>
              index === cellIndex ? count + 1 : count));
          }
        }
        setHistory((previous) => [...previous, { ear: nextResult.ear, threshold: nextResult.threshold }].slice(-80));

        // 综合评分同时吸收疲劳信号、持续分心状态与后端分心概率。
        const nowMs = performance.now();
        const dtSec = lastRiskAtRef.current == null ? 0 : (nowMs - lastRiskAtRef.current) / 1000;
        lastRiskAtRef.current = nowMs;
        const driveElapsedSec = tripStartedAtRef.current != null
          ? (Date.now() - tripStartedAtRef.current) / 1000
          : 0;
        setFatigueAssessment(riskLevelerRef.current.evaluate(
          {
            eyeClosed: nextResult.eye_drowsy ?? false,
            yawnOrLean: nextResult.is_drowsy ?? false,
            distracted: driveVideoPlaying
              && (eyeCueProbabilityRef.current ?? 0) >= DISTRACTION_DANGER_THRESHOLD,
            distractionProbability: driveVideoPlaying ? eyeCueProbabilityRef.current : null,
            emotionProbabilities: nextResult.emotion_probabilities,
            attentionScore: driveVideoPlaying
              ? (eyeCueProbabilityRef.current ?? 0) / 100
              : 0,
          },
          dtSec,
          SENSITIVITY_CONFIG[sensitivityRef.current],
          driveElapsedSec,
        ));

        const completed = performance.now();
        frameTimes.push(completed - lastCompleted);
        lastCompleted = completed;
        if (frameTimes.length > 20) frameTimes.shift();
        const average = frameTimes.reduce((sum, value) => sum + value, 0) / frameTimes.length;
        setFps((1000 / average).toFixed(1));
        // 请求完成后再安排下一帧，慢速模型不会造成请求堆积。
        const calibrationFrame = nextResult.gaze.calibration_target !== null
          || (driveSessionActiveRef.current && !fullAnalysisReadyRef.current);
        const minimumInterval = calibrationFrame ? 0 : 220;
        timer = setTimeout(tick, Math.max(0, minimumInterval - (completed - started)));
      } catch (error) {
        if (!cancelled && runId === runIdRef.current) {
          pauseAnalysis();
          notify(errorMessage(error), true);
        }
      }
    }

    function tick() { pendingFrameRef.current = sendFrame(); }
    tick();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [analyzing]);

  useEffect(() => {
    const faceCanvas = facePreviewRef.current;
    if (faceCanvas) {
      const faceContext = faceCanvas.getContext('2d');
      if (faceContext) {
        faceCanvas.width = 180;
        faceCanvas.height = 180;
        if (faceMaskEnabled) {
          paintOpaqueFallback(faceContext, faceCanvas.width, faceCanvas.height);
        } else {
          faceContext.clearRect(0, 0, faceCanvas.width, faceCanvas.height);
        }
        const cameraVideo = cameraVideoRef.current;
        if (!faceMaskEnabled && driving && analyzing && cameraOn && result?.face_box
          && cameraVideo?.videoWidth && cameraVideo.videoHeight
          && result.frame_width && result.frame_height) {
          const [x, y, width, height] = result.face_box;
          const scaleX = cameraVideo.videoWidth / result.frame_width;
          const scaleY = cameraVideo.videoHeight / result.frame_height;
          const paddingX = width * 0.3;
          const paddingY = height * 0.3;
          const left = Math.max(0, (result.frame_width - x - width - paddingX) * scaleX);
          const top = Math.max(0, (y - paddingY) * scaleY);
          const right = Math.min(cameraVideo.videoWidth, (result.frame_width - x + paddingX) * scaleX);
          const bottom = Math.min(cameraVideo.videoHeight, (y + height + paddingY) * scaleY);
          if (right > left && bottom > top) {
            faceContext.save();
            faceContext.translate(faceCanvas.width, 0);
            faceContext.scale(-1, 1);
            faceContext.drawImage(cameraVideo, left, top, right - left, bottom - top,
              0, 0, faceCanvas.width, faceCanvas.height);
            faceContext.restore();
          }
        }
      }
    }
    renderOverlay();
  }, [result, analyzing, cameraOn, showPoseKeypoints, driving, faceMaskEnabled]);

  function clearTripState() {
    riskLevelerRef.current.reset();
    lastRiskAtRef.current = null;
    lastModerateAlarmAtRef.current = -Infinity;
    lastSevereAlarmAtRef.current = -Infinity;
    lastFatigueLevelRef.current = 'none';
    lastDriverRiskRef.current = 'safe';
    lastHighDistractionRef.current = false;
    lastPhoneCallRef.current = false;
    distractionEventCountRef.current = 0;
    distractionProbabilitySumRef.current = 0;
    distractionProbabilityCountRef.current = 0;
    tripStartedAtRef.current = null;
    setFatigueAssessment(null);
    setDriveSeconds(0);
    setEvents([]);
    setGazeHeatmapCounts(Array(GAZE_HEATMAP_CELL_COUNT).fill(0));
  }

  async function resetStats() {
    if (resetting || modelLoading) return;
    setResetting(true);
    pauseAnalysis();
    try {
      // 旧帧完成后再重置后端，避免旧帧把计数重新加回来。
      await pendingFrameRef.current;
      await api.resetSession();
      if (!mountedRef.current) return;
      setResult(null);
      setHistory([]);
      clearTripState();
      notify('统计已重置，点击“开始分析”继续。');
    } catch (error) {
      notify(`重置失败：${errorMessage(error)}`, true);
    } finally {
      if (mountedRef.current) setResetting(false);
    }
  }

  function endTrip() {
    const fatigueEvents = events.filter((event) => event.kind === 'mild' || event.kind === 'moderate' || event.kind === 'severe');
    const maxLevel = fatigueEvents.reduce<FatigueLevel>((max, event) => {
      const kind = event.kind as FatigueLevel;
      return LEVEL_RANK[kind] > LEVEL_RANK[max] ? kind : max;
    }, 'none');
    const summary: TripSummary = {
      startedAt: tripStartedAtRef.current
        ? new Date(tripStartedAtRef.current).toLocaleTimeString('zh-CN', { hour12: false })
        : '—',
      endedAt: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
      durationSeconds: driveSeconds,
      fatigueEventCount: fatigueEvents.length,
      distractionEventCount: distractionEventCountRef.current,
      averageDistractionProbability: distractionProbabilityCountRef.current
        ? distractionProbabilitySumRef.current / distractionProbabilityCountRef.current
        : null,
      maxLevel,
    };
    setTripSummary(summary);
    void resetStats();
  }

  async function openModelSwitch() {
    setModelSwitchOpen(true);
    setModelError('');
    setModelNotice('');
    setModelBusy(true);
    try {
      setModelCatalog(await api.getModelCatalog());
    } catch (error) {
      // 清掉旧清单，避免接口失败时把上一次的结果当成当前目录状态展示。
      setModelCatalog(null);
      setModelError(errorMessage(error));
    } finally {
      setModelBusy(false);
    }
  }

  async function saveModelSelection(file: string) {
    if (modelBusy) return;
    setModelBusy(true);
    setModelError('');
    setModelNotice('');
    try {
      const result = await api.selectEmotionModel(file);
      setModelCatalog((previous) => previous
        ? { ...previous, current: result.current, session_active: result.session_active }
        : previous);
      setModelNotice(`已选择 ${result.current}，下次开始分析时生效。`);
      notify(`已保存模型选择：${result.current}，下次开始分析时生效。`);
    } catch (error) {
      setModelError(errorMessage(error));
    } finally {
      setModelBusy(false);
    }
  }

  function updateVideoSize() {
    const video = cameraVideoRef.current;
    if (video?.videoWidth && video.videoHeight) {
      if (!driving) setVideoAspectRatio(video.videoWidth / video.videoHeight);
      setResolution(`${video.videoWidth}×${video.videoHeight}`);
    }
  }

  function updateDriveVideoSize() {
    const video = driveVideoRef.current;
    if (driving && video?.videoWidth && video.videoHeight) {
      setVideoAspectRatio(video.videoWidth / video.videoHeight);
    }
  }

  const fatigued = (result?.is_fatigued ?? false)
    || Boolean(fatigueAssessment && fatigueAssessment.level !== 'none');
  const highDistraction = driving
    && (distractionProbability ?? 0) >= DISTRACTION_DANGER_THRESHOLD;
  const distracted = highDistraction;
  const phoneCallDetected = result?.phone_call_detected ?? false;
  const driverRisk = fatigueAssessment?.driverRiskLevel ?? 'safe';
  const faceDetected = analyzing && (result?.face_detected ?? false);

  return <div className={`app-shell${sidebarCollapsed ? ' sidebar-collapsed' : ''}${view === 'data' ? ' view-data' : ''}${nightMode ? ' night-mode' : ''}`}>
    <Sidebar cameraOn={cameraOn} cameraLoading={cameraLoading} modelLoading={modelLoading}
      driveStarting={driveStarting} collapsed={sidebarCollapsed} onToggleCollapsed={() => setSidebarCollapsed(value => !value)}
      serviceOnline={service.online} serviceText={service.text}
      analyzing={analyzing} driving={driving} driveVideoName="TrafficGaze_12_432-831.mp4 · 20 秒"
      resetting={resetting} onCamera={toggleCamera}
      onToggleAnalysis={() => (analyzing ? pauseAnalysis() : void startAnalysis())}
      runSeconds={driveSeconds}
      onStartDriving={() => { void startDriving(); }}
      onStopDriving={stopDriving}
      onReset={resetStats}
      onVideoTest={() => videoFileInputRef.current?.click()}
      showPoseKeypoints={showPoseKeypoints} onTogglePoseKeypoints={setShowPoseKeypoints}
      faceMaskEnabled={faceMaskEnabled} onToggleFaceMask={setFaceMaskEnabled}
      muted={muted} onToggleMuted={() => setMuted(value => !value)}
      nightMode={nightMode} onToggleNightMode={() => setNightMode(value => !value)}
      sensitivity={sensitivity} onSensitivityChange={setSensitivity}
      onEndTrip={endTrip}
      view={view} onViewChange={setView}
      onOpenModelSwitch={() => void openModelSwitch()} />
    <main className="workspace">
      <header className="topbar">
        <div><p className="eyebrow">FOCUSLENS / 视觉状态实验台</p><h1>多模态驾驶状态监测</h1></div>
        <div className="top-status">
          <span className={`status-pill ${service.online ? 'online' : 'offline'}`}><i />{service.text}</span>
          <time id="clock">{clock}</time>
        </div>
      </header>
      <section className="dashboard">
        <article className="panel camera-panel">
          <div className="panel-heading">
            <h2>实时画面</h2>
            <span className={`fatigue-status${phoneCallDetected ? ' danger' : driverRisk !== 'safe' ? ` ${driverRisk}` : ''}`}>
              {result ? (phoneCallDetected ? '电话告警' : driverRisk === 'danger' ? '高风险' : fatigued ? '疲劳' : distracted ? '分心' : driverRisk === 'caution' ? '低风险' : '正常') : '—'}
            </span>
            <div className={`live-badge${analyzing ? ' live' : ''}`}><i /><span>{analyzing ? '实时分析' : cameraOn ? '已暂停' : '待机'}</span></div>
          </div>
          <div className={`video-stage${driving ? ' is-driving' : ''}${driving && (driverRisk === 'danger' || highDistraction || phoneCallDetected) ? ' is-danger' : ''}`} style={{ aspectRatio: videoAspectRatio }}>
            <video ref={cameraVideoRef} id="camera" className={driving ? 'camera-source-hidden' : ''}
              playsInline muted onLoadedMetadata={updateVideoSize} onResize={updateVideoSize} />
            <video ref={driveVideoRef} id="drive-video" src="/api/drive-demo-video"
              playsInline muted preload="none" onLoadedMetadata={updateDriveVideoSize}
              onEnded={() => { if (driving) endTrip(); }}
              onError={() => { notify('默认 EyeCue 演示视频无法加载，请检查本机视频文件和后端。', true); }} />
            <canvas ref={overlayRef} id="overlay" aria-hidden="true" />
            <div className="driver-face-preview" aria-label="驾驶员人脸预览">
              <canvas ref={facePreviewRef} />
              {!faceDetected && <span>等待人脸</span>}
            </div>
            <div className={`video-placeholder${cameraOn ? ' hidden' : ''}`}>
              <div className="scan-symbol"><Icon name="camera" /></div><strong>摄像头尚未开启</strong>
              <p>点击左侧「开启摄像头」开始采集</p>
              <input ref={videoFileInputRef} type="file" accept="video/*" hidden
                onChange={loadVideoFile} aria-label="选择本地视频文件" />
            </div>
            <div className="frame-corners" aria-hidden="true"><i /><i /><i /><i /></div>
            <DriverHud assessment={fatigueAssessment}
              distractionProbability={distractionProbability}
              phoneCallDetected={phoneCallDetected}
              faceDetected={faceDetected} driveSeconds={driveSeconds} analyzing={analyzing} />
            {driveStarting && !gaze.calibrating && <div className="drive-start-overlay" role="status">
              <strong>{gaze.calibrated ? '正在准备驾驶分析模型' : '正在准备视线校准'}</strong>
              <span>{gaze.calibrated
                ? '校准已完成，模型就绪后将开始播放视频。'
                : '准备完成后将进入全屏视线校准。'}</span>
            </div>}
          </div>
          <div className="camera-footer">
            <span>分辨率 <b>{resolution}</b></span><span>分析 FPS <b>{fps}</b></span>
            <span>人脸状态 <b style={{ color: analyzing && result?.face_detected ? 'var(--cyan)' : undefined }}>{!analyzing ? '未检测' : result?.face_detected ? '已锁定' : '未检测'}</b></span>
            <span>电话手势检测 <b style={{ color: result?.phone_call_detection_available ? 'var(--cyan)' : undefined }}>
              {result ? result.phone_call_detection_available ? '已启用' : '不可用（缺少肢体模型）' : '—'}
            </b></span>
          </div>
        </article>
        <ResultPanels result={result} history={history} gazeHeatmapCounts={gazeHeatmapCounts}
          distractionProbability={distractionProbability}
          attentionEnabled={driving}
          assessment={fatigueAssessment} events={events} driveSeconds={driveSeconds} />
        <GazePanel gaze={gaze} driving={driving} />
      </section>
      <p className={`toast${toast.message ? ' show' : ''}${toast.error ? ' error' : ''}`} role="status">{toast.message}</p>
      {tripSummary && <TripSummaryModal summary={tripSummary} onClose={() => setTripSummary(null)} />}
      {modelSwitchOpen && (
        <ModelSwitchModal
          catalog={modelCatalog ?? {
            module: 'emotion', current: '', default: '', options: [],
            session_active: analyzing, applies: 'next_start',
          }}
          busy={modelBusy} error={modelError} notice={modelNotice}
          loadFailed={modelCatalog === null && Boolean(modelError)}
          onSave={(file) => void saveModelSelection(file)}
          onRetry={() => void openModelSwitch()}
          onClose={() => setModelSwitchOpen(false)} />
      )}
    </main>
  </div>;
}