// 与 face-mask-geometry.mjs 配套的类型声明。tsconfig 未开启 allowJs，
// TS 会优先解析同名 .d.mts，因此这里必须与实现逐项对齐。
export interface MaskRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CoverDrawParams {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

export type FaceBoxTuple = [number, number, number, number];

export interface ResolveMaskRectInput {
  faceBox?: FaceBoxTuple | null;
  lastFaceBox?: FaceBoxTuple | null;
  lastSeenAt?: number | null;
  now?: number;
  frameWidth: number;
  frameHeight: number;
  timeoutMs?: number;
}

export interface MaskRectResult {
  rect: MaskRect;
  source: 'face' | 'last' | 'center';
}

export const FACE_MASK_GEOMETRY: Readonly<{
  widthScale: number;
  heightScale: number;
  topShiftRatio: number;
  lastBoxTimeoutMs: number;
}>;
export const CENTER_FALLBACK_RATIO: Readonly<{ width: number; height: number }>;

export function isValidFaceBox(faceBox: unknown): boolean;
export function expandFaceBox(faceBox: FaceBoxTuple, frameWidth: number, frameHeight: number): MaskRect;
export function coverDrawParams(imageWidth: number, imageHeight: number, rect: MaskRect): CoverDrawParams | null;
export function centerFallbackRect(frameWidth: number, frameHeight: number): MaskRect;
export function resolveMaskRect(input: ResolveMaskRectInput): MaskRectResult;
