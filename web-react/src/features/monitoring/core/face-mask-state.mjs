// 状态归并：把后端返回的情绪与眼部时序状态归并为唯一贴图槽位。
// 抽成纯函数是为了让规格里每条分支都能被 node --test 断言，组件本身只负责绘制。
import {
  FROG_EMOTIONS,
  FROG_EYE_STATES,
  faceMaskSlotKey,
} from './face-mask-slots.mjs';

/** 首帧默认：中性 + 睁眼。 */
export const DEFAULT_MASK_PREVIOUS = Object.freeze({ emotion: 'neutral', eye: 'open' });

/**
 * 眼部时序状态 → 睁眼/闭眼。
 * OPEN→open，CLOSING/CLOSED→closed；UNKNOWN、其他未知值、null/undefined 一律沿用上一帧，
 * 无历史取 open。旧版后端可能整个键缺失，这里不能抛异常。
 */
export function resolveEyeState(eyeState, previous) {
  if (eyeState === 'OPEN') return 'open';
  if (eyeState === 'CLOSING' || eyeState === 'CLOSED') return 'closed';
  const fallback = previous?.eye;
  return FROG_EYE_STATES.includes(fallback) ? fallback : DEFAULT_MASK_PREVIOUS.eye;
}

/** 情绪有效则用之，null/未知值沿用上一帧，无历史取 neutral。 */
export function resolveEmotion(emotion, previous) {
  if (FROG_EMOTIONS.includes(emotion)) return emotion;
  const fallback = previous?.emotion;
  return FROG_EMOTIONS.includes(fallback) ? fallback : DEFAULT_MASK_PREVIOUS.emotion;
}

/**
 * 归并主函数：输入 { emotion, eyeState, previous }，输出 { key, previous }。
 * previous 保存本次最终采用的有效情绪与眼部状态，供下一帧在 UNKNOWN / 情绪缺失时沿用。
 * 刻意不接受 blink_detected：它是单帧事件，会让贴图高频抖动；
 * 眼部状态以带连续帧约束的 eye_state 为准。即便调用方多传了 blink_detected 也不会影响结果。
 */
export function resolveFaceMaskState({ emotion, eyeState, previous } = {}) {
  const nextEmotion = resolveEmotion(emotion, previous);
  const nextEye = resolveEyeState(eyeState, previous);
  return {
    key: faceMaskSlotKey(nextEmotion, nextEye),
    previous: { emotion: nextEmotion, eye: nextEye },
  };
}
