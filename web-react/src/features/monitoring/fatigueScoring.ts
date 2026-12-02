import type {
  AttentionResult,
  Emotion,
  FatigueAssessment,
  FatigueLevel,
  Sensitivity,
} from './types';

// 情绪对疲劳的权重，与后端 service.py 的 EMOTION_FATIGUE_WEIGHTS 保持一致：
// 前端用同一份权重把情绪概率折成 0~1 的困倦分，参与疲劳评分（单一事实来源，避免两边漂移）。
export const EMOTION_FATIGUE_WEIGHTS: Record<Emotion, number> = {
  angry: 0.1,
  disgust: 0.1,
  fear: 0.0,
  happy: 0.7,
  sad: 1.0,
  surprise: 0.0,
  neutral: 0.3,
};

// 情绪概率按权重加权，得到 0~1 的困倦近似分（概率和为 1、权重最大为 1，故值域 [0,1]）。
export function emotionWeightedScore(probabilities?: Partial<Record<Emotion, number>>): number {
  if (!probabilities) return 0;
  let score = 0;
  (Object.keys(EMOTION_FATIGUE_WEIGHTS) as Emotion[]).forEach((label) => {
    score += (probabilities[label] ?? 0) * EMOTION_FATIGUE_WEIGHTS[label];
  });
  return Math.min(1, score);
}

// 情绪困倦分达到该值即视为一个「情绪」疲劳信号（与后端 EMOTION_DROWSY_SCORE_THRESHOLD 一致）。
const EMOTION_SIGNAL_THRESHOLD = 0.5;
export const SAFE_SCORE_THRESHOLD = 10;
export const DISTRACTION_CAUTION_THRESHOLD = 25;
export const DISTRACTION_DANGER_THRESHOLD = 40;

export function attentionFatigueScore(attention: AttentionResult | null | undefined): number {
  if (!attention || (attention.state !== 'deliberate_mw' && attention.state !== 'spontaneous_mw')) {
    return 0;
  }
  const strength = Math.min(1, Math.max(0, attention.confidence));
  return attention.state === 'deliberate_mw' ? strength * 0.8 : strength;
}

// 等级序，用于迟滞判定里的「升级 / 降级」比较。
const LEVEL_RANK: Record<FatigueLevel, number> = { none: 0, mild: 1, moderate: 2, severe: 3 };

/**
 * 泄漏桶式风险评分配置（按灵敏度档位）。
 *
 * 不再用「信号数 + 固定持续时长」的硬门槛，而是让每个信号以各自的「风险速率」往一个
 * 积分器里累加，信号消失后积分按 decayLambda 指数衰减（泄漏）：
 *   - 单帧抖动贡献极小且快速衰减，不会触发误报；
 *   - 强信号（闭眼）单独就能在数秒内冲到强告警阈值，保证及时性。
 *
 * 阈值是「0~100 的风险分」，评分直接取 risk，便于观察与标定。
 */
export interface RiskConfig {
  /** 闭眼：最强疲劳证据，单信号即可触发。 */
  rateEyeClosed: number;
  /** 打哈欠 / 身体侧倾。 */
  rateYawnLean: number;
  /** 情绪困倦（乘 emotionScore 0~1）。 */
  rateEmotion: number;
  /** 注意力信号强度（驾驶时使用 EyeCue 概率，其他场景使用后端注意力分数）。 */
  rateAttention: number;
  /** 泄漏衰减系数 λ：risk *= exp(-λ·dt)。 */
  decayLambda: number;
  /** 轻度提示阈值（HUD 黄灯并播放提示音）。 */
  mildThreshold: number;
  /** 温和提醒阈值（chime + 语音）。 */
  moderateThreshold: number;
  /** 强告警阈值（alarm + 语音）。 */
  severeThreshold: number;
  /** 强告警冷却：上次强告警后该秒数内不再重复强告警。 */
  severeCooldownSec: number;
  /** 温和提醒节流：上次温和提醒后该秒数内不再重复温和提醒。 */
  moderateCooldownSec: number;
  /** 连续驾驶时长对疲劳的累积上限（随时间单调增加，不参与衰减）。 */
  timeOnTaskCap: number;
  /** 达到 timeOnTaskCap 所需的连续驾驶秒数。 */
  timeOnTaskFullSec: number;
}

export const SENSITIVITY_CONFIG: Record<Sensitivity, RiskConfig> = {
  calm: {
    rateEyeClosed: 18, rateYawnLean: 8, rateEmotion: 7, rateAttention: 6,
    decayLambda: 0.3,
    mildThreshold: 18, moderateThreshold: 34, severeThreshold: 52,
    severeCooldownSec: 60, moderateCooldownSec: 25,
    timeOnTaskCap: 40, timeOnTaskFullSec: 4 * 3600,
  },
  standard: {
    rateEyeClosed: 22, rateYawnLean: 10, rateEmotion: 8, rateAttention: 8,
    decayLambda: 0.35,
    mildThreshold: 15, moderateThreshold: 30, severeThreshold: 45,
    severeCooldownSec: 45, moderateCooldownSec: 20,
    timeOnTaskCap: 40, timeOnTaskFullSec: 4 * 3600,
  },
  strict: {
    rateEyeClosed: 26, rateYawnLean: 12, rateEmotion: 9, rateAttention: 10,
    decayLambda: 0.4,
    mildThreshold: 12, moderateThreshold: 26, severeThreshold: 38,
    severeCooldownSec: 30, moderateCooldownSec: 15,
    timeOnTaskCap: 40, timeOnTaskFullSec: 4 * 3600,
  },
};

/** 传入风险积分器的单帧输入，各字段来自后端同帧返回。 */
export interface RiskInput {
  eyeClosed: boolean;
  yawnOrLean: boolean;
  distracted: boolean;
  distractionProbability: number | null;
  emotionProbabilities?: Partial<Record<Emotion, number>>;
  attentionScore: number;
}

/**
 * 泄漏桶式疲劳风险积分器。分心概率独立输出，不参与疲劳分级。
 *
 * 每帧调用 evaluate()：
 *   1. risk 按 decayLambda 衰减；
 *   2. 加上当前信号的加权速率 × dt；
 *   3. 用带迟滞的阈值把 risk 映射为疲劳等级（升级即时，降级需回落到低一档阈值之下）。
 *
 * 声音/冷却策略不在本类处理：这里只负责给出「真实、稳定」的等级与评分，
 * 由调用方决定何时响、响多响。
 */
export class RiskLeveler {
  private risk = 0;
  private level: FatigueLevel = 'none';

  reset(): void {
    this.risk = 0;
    this.level = 'none';
  }

  evaluate(input: RiskInput, dtSec: number, config: RiskConfig, driveSeconds: number): FatigueAssessment {
    // 帧间隔可能因网络/解码抖动，钳到 [0, 1.5s]，避免长时间无帧时 dt 爆炸。
    const dt = Math.min(Math.max(dtSec, 0), 1.5);

    // 1) 泄漏衰减。
    this.risk *= Math.exp(-config.decayLambda * dt);

    // 2) 信号加权累加。
    const emotionScore = emotionWeightedScore(input.emotionProbabilities);
    let inflow = 0;
    if (input.eyeClosed) inflow += config.rateEyeClosed;
    if (input.yawnOrLean) inflow += config.rateYawnLean;
    inflow += config.rateEmotion * emotionScore;
    inflow += config.rateAttention * Math.min(1, Math.max(0, input.attentionScore));
    this.risk += inflow * dt;

    // 3) 连续驾驶时长：随时间单调累积、不参与衰减——长时间驾驶即使信号平稳也会缓慢逼近疲劳。
    const timeOnTask = config.timeOnTaskCap * Math.min(1, Math.max(0, driveSeconds) / config.timeOnTaskFullSec);
    const total = this.risk + timeOnTask;

    // 4) 带迟滞的分级（基于 total）。
    let target: FatigueLevel;
    if (total >= config.severeThreshold) target = 'severe';
    else if (total >= config.moderateThreshold) target = 'moderate';
    else if (total >= config.mildThreshold) target = 'mild';
    else target = 'none';

    if (target !== this.level) {
      if (target === 'none') {
        this.level = 'none';
      } else if (LEVEL_RANK[target] > LEVEL_RANK[this.level]) {
        this.level = target;
      } else {
        // 降级需迟滞：只有 total 回落到当前等级的低一档阈值之下才真正降级。
        if (total < this._releaseThreshold(this.level, config)) {
          this.level = target;
        }
      }
    }

    return this._build(emotionScore, input, total);
  }

  private _releaseThreshold(level: FatigueLevel, config: RiskConfig): number {
    // 退出 severe 需低于 moderate 阈值，退出 moderate 需低于 mild 阈值，退出 mild 需到 0。
    switch (level) {
      case 'severe': return config.moderateThreshold;
      case 'moderate': return config.mildThreshold;
      default: return 0;
    }
  }

  private _build(emotionScore: number, input: RiskInput, total: number): FatigueAssessment {
    const activeSignals: string[] = [];
    if (input.eyeClosed) activeSignals.push('闭眼');
    if (input.yawnOrLean) activeSignals.push('打哈欠');
    if (emotionScore >= EMOTION_SIGNAL_THRESHOLD) activeSignals.push('情绪');
    if (input.attentionScore >= EMOTION_SIGNAL_THRESHOLD) activeSignals.push('EyeCue 注意力异常');
    const score = Math.round(Math.min(100, Math.max(0, total)));
    const driverRiskLevel = this.level === 'moderate' || this.level === 'severe'
      ? 'danger'
      : score >= SAFE_SCORE_THRESHOLD ? 'caution' : 'safe';
    return {
      score,
      level: this.level,
      activeSignals,
      emotionScore,
      distractionProbability: input.distractionProbability,
      distracted: input.distracted,
      driverRiskLevel,
    };
  }
}

// 把秒数格式化成「x 小时 y 分 / x 分 y 秒 / x 秒」，用于连续驾驶时长展示。
export function formatDuration(totalSeconds: number): string {
  const s = Math.max(0, Math.floor(totalSeconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h} 小时 ${m} 分`;
  if (m > 0) return `${m} 分 ${sec} 秒`;
  return `${sec} 秒`;
}

// 连续驾驶超过该秒数（4 小时，交规常见上限）时给出强提醒。
export const LONG_DRIVE_SECONDS = 4 * 3600;
