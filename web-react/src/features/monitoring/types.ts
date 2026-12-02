// 字段名与 FastAPI 返回的 JSON 保持一致，便于对照前后端代码。
import type { FatigueStatus } from '../bodyrecognition/types';

export type Emotion = 'angry' | 'disgust' | 'fear' | 'happy' | 'sad' | 'surprise' | 'neutral';

export interface HealthResponse {
  ok: boolean;
  ready: boolean;
  api_contract?: string;
}

/** 后端注意力融合层的三态判定；`unknown` 并非「出错」，而是证据不足。 */
export type AttentionState = 'focused' | 'deliberate_mw' | 'spontaneous_mw' | 'unknown';

/** 三态各自的分数，用于解释「为什么判成这一类」。 */
export interface AttentionScores {
  focused: number;
  deliberate_mw: number;
  spontaneous_mw: number;
}

/** 融合层各分量的中间量，保留下来便于解释判定依据。 */
export interface AttentionSignals {
  blink_ratio: number;
  score_margin: number;
  negative_valence: number;
}

/**
 * 一次窗口判决。注意 `confidence` 是判定强度（Hill 函数映射后的分差），
 * 不是概率，界面不能按百分比呈现，否则会被读成准确率。
 */
export interface AttentionResult {
  state: AttentionState;
  /** 持续性约束生效前的瞬时判定。 */
  raw_state: AttentionState;
  confidence: number;
  scores: AttentionScores;
  signals: AttentionSignals;
  reason: string;
  calibrated: boolean;
}

/**
 * 个体基线校准进度。`blinks` 仅在校准未完成时由后端返回，
 * 已校准时整个键缺失，因此标为可选。
 */
export interface AttentionCalibration {
  calibrated: boolean;
  /** 0 到 1 之间的比例。 */
  progress: number;
  remaining_sec?: number;
  blinks?: number;
}

export interface AnalysisResult extends FatigueStatus {
  frame_width: number;
  frame_height: number;
  face_detected: boolean;
  face_box: [number, number, number, number] | null;
  ear: number | null;
  threshold: number | null;
  eye_state: string;
  blink_detected: boolean;
  blink_count: number;
  blink_rate_per_min: number;
  valid_face_ratio: number;
  emotion: Emotion | null;
  emotion_confidence: number | null;
  emotion_probabilities: Partial<Record<Emotion, number>>;
  /** 首个分析窗口产出前后端显式返回 null，键本身一定存在。 */
  attention: AttentionResult | null;
  /** 旧版后端可能整键缺失，因此可选；缺失时整个注意力面板不渲染。 */
  attention_calibration?: AttentionCalibration | null;
  gaze: BackendGazeResult;
  distraction_probability: number | null;
  distracted: boolean;
  distraction: DistractionAssessment;
  phone_call_detection_available: boolean;
  phone_call_detected: boolean;
  phone_call_duration_seconds: number;
}

export interface GazeCalibrationTarget {
  x: number;
  y: number;
  index: number;
  total: number;
  progress: number;
}

export interface BackendGazeResult {
  status: 'tracking' | 'uncalibrated' | 'face_missing' | 'unavailable';
  face_detected: boolean;
  calibrated: boolean;
  normalized_x: number | null;
  normalized_y: number | null;
  fps: number;
  calibration_target: GazeCalibrationTarget | null;
}

export interface GazeCalibrationFitPoint {
  index: number;
  target_x: number;
  target_y: number;
  predicted_x: number;
  predicted_y: number;
}

export interface GazeCalibrationFit {
  mean_error: number;
  points: GazeCalibrationFitPoint[];
}

export interface DistractionAssessment {
  available: boolean;
  probability: number | null;
  distracted: boolean;
  gaze_outside: boolean;
  gaze_deviation_seconds: number;
  gaze_outside_ratio: number;
  fixation_stagnation: boolean;
  head_pose_score: number;
  attention_state: AttentionState;
}

export interface EyeCueSessionInfo {
  ok: boolean;
  fps: number;
  frame_count: number;
  width: number;
  height: number;
}

export interface EyeCuePredictionRequest {
  frame_indices: number[];
  gaze_points: [number, number][];
}

export interface EyeCuePrediction {
  probability: number;
  start_frame: number;
  end_frame: number;
}

export interface ChartPoint {
  ear: number | null;
  threshold: number | null;
}

/* —— 模型切换（当前仅 emotion 模块） —— */

/** `backend/models/emotion/` 下的一个权重文件。 */
export interface EmotionModelOption {
  file: string;
  size: number;
  size_label: string;
  /** 文件层面的可选用性；架构是否受支持在启动加载时才判定。 */
  available: boolean;
}

/** `GET /api/models` 的响应。 */
export interface EmotionModelCatalog {
  module: 'emotion';
  current: string;
  default: string;
  options: EmotionModelOption[];
  /** 后端会话是否已加载模型（前端据此提示生效时机）。 */
  session_active: boolean;
  applies: 'next_start';
}

/** `POST /api/models/selection` 的响应。 */
export interface ModelSelectionResult {
  ok: boolean;
  module: 'emotion';
  current: string;
  session_active: boolean;
  applies: 'next_start';
}

/* —— 驾驶辅助（真实驾驶场景）相关类型 —— */

/** 疲劳分级：无 / 轻度 / 中度 / 重度，用于 HUD 颜色与告警强弱。 */
export type FatigueLevel = 'none' | 'mild' | 'moderate' | 'severe';

/** 灵敏度档位：宽松 / 标准 / 严格，映射到前端告警阈值。 */
export type Sensitivity = 'calm' | 'standard' | 'strict';

/** 一次驾驶事件（疲劳等级跃迁、走神等），记录到时间线。 */
export interface DriverEvent {
  id: number;
  /** HH:mm:ss 形式的时刻，来自前端时钟。 */
  time: string;
  kind: 'mild' | 'moderate' | 'severe' | 'distract' | 'info';
  label: string;
}

/** 综合疲劳评估：0~100 评分 + 分级 + 触发信号。 */
export interface FatigueAssessment {
  score: number;
  level: FatigueLevel;
  activeSignals: string[];
  emotionScore: number;
  distractionProbability: number | null;
  distracted: boolean;
  driverRiskLevel: 'safe' | 'caution' | 'danger';
}

/** 一次行程结束后的总结报告。 */
export interface TripSummary {
  startedAt: string;
  endedAt: string;
  durationSeconds: number;
  fatigueEventCount: number;
  distractionEventCount: number;
  averageDistractionProbability: number | null;
  maxLevel: FatigueLevel;
}
