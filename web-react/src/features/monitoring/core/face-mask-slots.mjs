// 奶蛙遮挡贴图的槽位常量表。7 类 FER-2013 情绪 × 睁眼/闭眼 = 14 个槽位。
// 文件名即映射表：状态映射、加载模块与单测共用这一份列表，避免「映射有一格、资源少一张」的静默漏挡。

/** 7 类情绪，与后端 Emotion 类型逐一对应。 */
export const FROG_EMOTIONS = Object.freeze([
  'angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral',
]);

/** 两种眼部状态。 */
export const FROG_EYE_STATES = Object.freeze(['open', 'closed']);

/** 贴图资源目录（位于 public 下，按站点根路径访问）。 */
export const FROG_MASK_BASE_PATH = '/frog-mask/';

/** 槽位 key 形如 `happy-closed`，由情绪与眼部状态拼接得到。 */
export function faceMaskSlotKey(emotion, eye) {
  return `${emotion}-${eye}`;
}

/** key → 贴图路径，文件名与资源文件 frog-<key>.png 一一对应。 */
export function faceMaskSlotPath(key) {
  return `${FROG_MASK_BASE_PATH}frog-${key}.png`;
}

/** 14 个槽位 key，顺序固定，供加载与单测遍历。 */
export const FROG_SLOT_KEYS = Object.freeze(
  FROG_EMOTIONS.flatMap((emotion) => FROG_EYE_STATES.map((eye) => faceMaskSlotKey(emotion, eye))),
);

/** key → 资源路径的只读映射。 */
export const FROG_SLOT_PATHS = Object.freeze(
  Object.fromEntries(FROG_SLOT_KEYS.map((key) => [key, faceMaskSlotPath(key)])),
);
