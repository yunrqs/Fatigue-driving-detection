// 与 face-mask-slots.mjs 配套的类型声明。tsconfig 未开启 allowJs，
// TS 会优先解析同名 .d.mts，因此这里必须与实现逐项对齐。
export type FrogEmotion = 'angry' | 'disgust' | 'fear' | 'happy' | 'sad' | 'surprise' | 'neutral';
export type FrogEyeState = 'open' | 'closed';
export type FrogSlotKey = `${FrogEmotion}-${FrogEyeState}`;

export const FROG_EMOTIONS: readonly FrogEmotion[];
export const FROG_EYE_STATES: readonly FrogEyeState[];
export const FROG_MASK_BASE_PATH: string;
export function faceMaskSlotKey(emotion: FrogEmotion, eye: FrogEyeState): FrogSlotKey;
export function faceMaskSlotPath(key: string): string;
export const FROG_SLOT_KEYS: readonly FrogSlotKey[];
export const FROG_SLOT_PATHS: Readonly<Record<FrogSlotKey, string>>;
