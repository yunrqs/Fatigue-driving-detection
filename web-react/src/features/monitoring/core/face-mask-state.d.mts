// 与 face-mask-state.mjs 配套的类型声明。tsconfig 未开启 allowJs，
// TS 会优先解析同名 .d.mts，因此这里必须与实现逐项对齐。
export interface FaceMaskPrevious {
  emotion: string;
  eye: string;
}

export interface FaceMaskStateInput {
  emotion?: string | null;
  eyeState?: string | null;
  previous?: FaceMaskPrevious | null;
}

export interface FaceMaskStateResult {
  key: string;
  previous: FaceMaskPrevious;
}

export const DEFAULT_MASK_PREVIOUS: Readonly<FaceMaskPrevious>;
export function resolveEyeState(
  eyeState?: string | null,
  previous?: FaceMaskPrevious | null,
): string;
export function resolveEmotion(
  emotion?: string | null,
  previous?: FaceMaskPrevious | null,
): string;
export function resolveFaceMaskState(input?: FaceMaskStateInput): FaceMaskStateResult;
