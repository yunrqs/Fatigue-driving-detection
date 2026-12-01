// 状态归并的全部分支断言：14 槽位可达、四态眼部、情绪降级、首帧默认、
// 眨眼事件不影响结果。纯函数不依赖 DOM，可在 node --test 下直接跑。
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  FROG_EMOTIONS,
  FROG_EYE_STATES,
  FROG_SLOT_KEYS,
  faceMaskSlotKey,
} from '../../src/features/monitoring/core/face-mask-slots.mjs';
import {
  DEFAULT_MASK_PREVIOUS,
  resolveEmotion,
  resolveEyeState,
  resolveFaceMaskState,
} from '../../src/features/monitoring/core/face-mask-state.mjs';

// 14 个槽位都必须能被某组输入命中，否则「映射有一格、贴图永远用不上」。
test('14 个槽位均可达：7×2 组合各产生唯一且存在于常量表的 key', () => {
  const seen = new Set();
  for (const emotion of FROG_EMOTIONS) {
    for (const eye of FROG_EYE_STATES) {
      const eyeState = eye === 'open' ? 'OPEN' : 'CLOSED';
      const { key } = resolveFaceMaskState({ emotion, eyeState, previous: null });
      assert.ok(FROG_SLOT_KEYS.includes(key), `${key} 不在槽位表`);
      assert.equal(key, faceMaskSlotKey(emotion, eye));
      seen.add(key);
    }
  }
  assert.equal(seen.size, 14);
});

test('四态眼部状态归并：OPEN→open，CLOSING/CLOSED→closed', () => {
  for (const [state, expected] of [['OPEN', 'open'], ['CLOSING', 'closed'], ['CLOSED', 'closed']]) {
    assert.equal(resolveEyeState(state, null), expected);
    assert.equal(
      resolveFaceMaskState({ emotion: 'happy', eyeState: state, previous: null }).key,
      `happy-${expected}`,
    );
  }
  // 正在闭眼必须视为闭眼，不能按睁眼处理。
  assert.equal(resolveFaceMaskState({ emotion: 'happy', eyeState: 'CLOSING', previous: null }).key, 'happy-closed');
});

test('UNKNOWN 与其他未知眼部状态沿用上一帧，无历史取 open', () => {
  const closed = { emotion: 'sad', eye: 'closed' };
  assert.equal(resolveEyeState('UNKNOWN', closed), 'closed');
  assert.equal(resolveEyeState('UNKNOWN', null), 'open');
  assert.equal(resolveEyeState('NOT_A_STATE', closed), 'closed');
  assert.equal(resolveEyeState(null, closed), 'closed');
  assert.equal(resolveEyeState(undefined, null), 'open');
  // 未知状态且上一帧为闭眼 → 槽位仍取闭眼。
  assert.equal(
    resolveFaceMaskState({ emotion: 'happy', eyeState: 'UNKNOWN', previous: closed }).key,
    'happy-closed',
  );
});

test('情绪缺失或未知值沿用上一帧，无历史取 neutral', () => {
  const prev = { emotion: 'sad', eye: 'closed' };
  assert.equal(resolveEmotion(null, prev), 'sad');
  assert.equal(resolveEmotion('not_an_emotion', prev), 'sad');
  assert.equal(resolveEmotion(null, null), 'neutral');
  assert.equal(resolveEmotion(undefined, null), 'neutral');
  // 本帧情绪为空且上一帧悲伤 → 悲伤对应的闭眼贴图。
  assert.equal(
    resolveFaceMaskState({ emotion: null, eyeState: 'CLOSED', previous: prev }).key,
    'sad-closed',
  );
});

test('首帧无历史时默认「中性 + 睁眼」', () => {
  assert.deepEqual(DEFAULT_MASK_PREVIOUS, { emotion: 'neutral', eye: 'open' });
  assert.deepEqual(resolveFaceMaskState(), { key: 'neutral-open', previous: { emotion: 'neutral', eye: 'open' } });
  assert.equal(resolveFaceMaskState({}).key, 'neutral-open');
  assert.equal(resolveFaceMaskState({ emotion: null, eyeState: 'UNKNOWN', previous: null }).key, 'neutral-open');
});

test('中性情绪有专属贴图，不静默映射为其他情绪', () => {
  const { key } = resolveFaceMaskState({
    emotion: 'neutral', eyeState: 'OPEN', previous: { emotion: 'angry', eye: 'closed' },
  });
  assert.equal(key, 'neutral-open');
  assert.notEqual(key, 'angry-open');
});

test('单帧眨眼事件 blink_detected 不改变归并结果', () => {
  const base = { emotion: 'happy', eyeState: 'OPEN', previous: { emotion: 'sad', eye: 'closed' } };
  const withTrue = resolveFaceMaskState({ ...base, blink_detected: true });
  const withFalse = resolveFaceMaskState({ ...base, blink_detected: false });
  const withNone = resolveFaceMaskState(base);
  assert.deepEqual(withTrue, withFalse);
  assert.deepEqual(withTrue, withNone);
  assert.equal(withTrue.key, 'happy-open');
  // 即便 blink_detected 为假，eye_state=CLOSED 仍应取闭眼贴图。
  assert.equal(
    resolveFaceMaskState({ emotion: 'happy', eyeState: 'CLOSED', blink_detected: false, previous: null }).key,
    'happy-closed',
  );
});
