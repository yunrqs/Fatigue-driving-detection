import type { FatigueAssessment } from '../types';
import {
  DISTRACTION_CAUTION_THRESHOLD,
  DISTRACTION_DANGER_THRESHOLD,
  formatDuration,
  LONG_DRIVE_SECONDS,
  SAFE_SCORE_THRESHOLD,
} from '../fatigueScoring';

/**
 * 摄像头页的「驾驶 HUD」：为真实驾驶场景设计的一眼反馈层。
 * 驾驶员开车时不能读表格，因此只呈现：
 *   1. 一个大字状态 + 一句明确指令（该做什么）
 *   2. 触发告警的具体信号（闭眼 / 打哈欠 / 情绪 / 视线偏离）
 *   3. 疲劳评分（0~100）与连续驾驶时长（超 4 小时提醒）
 * 颜色用青(正常)/琥珀(需注意)/红(危险)三级编码，不展示任何需要盯着读的数值。
 */
interface DriverHudProps {
  assessment: FatigueAssessment | null;
  distractionProbability: number | null;
  phoneCallDetected: boolean;
  faceDetected: boolean;
  driveSeconds: number;
  analyzing: boolean;
}

type HudLevel = 'idle' | 'safe' | 'caution' | 'danger';

interface HudView {
  level: HudLevel;
  title: string;
  instruction: string;
  reasons: string[];
  score: number | null;
}

function deriveHud(props: DriverHudProps): HudView {
  const { assessment, distractionProbability, phoneCallDetected, faceDetected, driveSeconds, analyzing } = props;
  if (!analyzing) {
    return { level: 'idle', title: '待启动', instruction: '开始识别后实时监测', reasons: [], score: null };
  }

  const level = assessment?.level ?? 'none';
  const highDistraction = distractionProbability != null
    && distractionProbability >= DISTRACTION_DANGER_THRESHOLD;
  const distractionWarning = distractionProbability != null
    && distractionProbability >= DISTRACTION_CAUTION_THRESHOLD
    && distractionProbability < DISTRACTION_DANGER_THRESHOLD;

  if (phoneCallDetected) {
    return {
      level: 'danger',
      title: '检测到疑似打电话动作',
      instruction: '请勿驾驶时打电话',
      reasons: [],
      score: assessment?.score ?? null,
    };
  }

  if (highDistraction) {
    return {
      level: 'danger',
      title: '认知分心',
      instruction: '请勿走神',
      reasons: [],
      score: assessment?.score ?? null,
    };
  }
  if (level === 'moderate' || level === 'severe') {
    return {
      level: 'danger',
      title: '疲劳驾驶',
      instruction: '请立即靠边停车休息',
      reasons: assessment?.activeSignals.filter((signal) => signal !== '分心风险' && signal !== '认知分心' && signal !== '视线偏离') ?? [],
      score: assessment?.score ?? null,
    };
  }
  if (distractionWarning) {
    return {
      level: 'caution',
      title: '分心风险提示',
      instruction: '请专心驾驶',
      reasons: [],
      score: assessment?.score ?? null,
    };
  }
  if (assessment && assessment.score < SAFE_SCORE_THRESHOLD && faceDetected) {
    return {
      level: 'safe',
      title: '暂未发现疲劳现象',
      instruction: '请继续保持专注',
      reasons: [],
      score: assessment.score,
    };
  }
  if (assessment && (level === 'mild' || assessment.score >= SAFE_SCORE_THRESHOLD)) {
    return {
      level: 'caution',
      title: level === 'mild' ? '轻度疲劳' : '注意驾驶状态',
      instruction: level === 'mild' ? '请保持专注，注意休息' : '请保持专注，注视前方',
      reasons: assessment.activeSignals.filter((signal) => signal !== '分心风险' && signal !== '认知分心' && signal !== '视线偏离'),
      score: assessment.score,
    };
  }
  if (!faceDetected) {
    return { level: 'caution', title: '未检测到人脸', instruction: '请正对摄像头', reasons: [], score: assessment?.score ?? null };
  }
  if (driveSeconds >= LONG_DRIVE_SECONDS) {
    return { level: 'caution', title: '连续驾驶较久', instruction: '建议尽快休息', reasons: ['疲劳驾驶'], score: assessment?.score ?? null };
  }

  return { level: 'safe', title: '状态正常', instruction: '保持专注，谨慎驾驶', reasons: [], score: assessment?.score ?? null };
}

export default function DriverHud(props: DriverHudProps) {
  if (props.distractionProbability != null
    && props.distractionProbability >= DISTRACTION_DANGER_THRESHOLD) {
    return <div className="driver-hud is-danger is-distraction-only" role="status" aria-live="assertive">
      <strong>请勿走神</strong>
    </div>;
  }

  const hud = deriveHud(props);
  const ariaLabel = hud.reasons.length > 0 ? `触发信号：${hud.reasons.join('、')}` : hud.title;

  return (
    <div className={`driver-hud is-${hud.level}`} role="status" aria-live="polite" aria-label={ariaLabel}>
      <span className="hud-dot" aria-hidden="true" />
      <div className="hud-main">
        <strong>{hud.title}</strong>
        <p>{hud.instruction}</p>
      </div>
      <div className="hud-stats">
        <div className="hud-score">
          <span>疲劳</span>
          <b>{hud.score != null ? hud.score : '—'}</b>
        </div>
        <div className="hud-time">
          <span>驾驶</span>
          <b>{formatDuration(props.driveSeconds)}</b>
        </div>
      </div>
      {hud.reasons.length > 0 && (
        <div className="hud-reasons">
          {hud.reasons.map((reason) => <span key={reason}>{reason}</span>)}
        </div>
      )}
    </div>
  );
}