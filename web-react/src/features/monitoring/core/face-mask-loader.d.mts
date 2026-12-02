// 与 face-mask-loader.mjs 配套的类型声明。tsconfig 未开启 allowJs，
// TS 会优先解析同名 .d.mts，因此这里必须与实现逐项对齐。
export type ImageLoadStatus = 'pending' | 'loaded' | 'failed';

export interface FrogImageEntry {
  key: string;
  src: string;
  image: HTMLImageElement | null;
  status: ImageLoadStatus;
}

export interface FrogImageIndex {
  entries: Map<string, FrogImageEntry>;
  keys(): string[];
  get(key: string): FrogImageEntry | null;
  statusOf(key: string): ImageLoadStatus | 'missing';
  isDrawable(key: string): boolean;
  missingKeys(): string[];
}

export interface FrogImageLoader {
  ensureLoaded(): FrogImageIndex;
  readonly loadCalls: number;
  keys(): string[];
  statusOf(key: string): ImageLoadStatus | 'missing';
  isDrawable(key: string): boolean;
  missingKeys(): string[];
  select(key: string): HTMLImageElement | null;
}

export const IMAGE_STATUS: Readonly<{ pending: 'pending'; loaded: 'loaded'; failed: 'failed' }>;
export function createFrogImageIndex(imageFactory?: () => HTMLImageElement): FrogImageIndex;
export function createFrogImageLoader(imageFactory?: () => HTMLImageElement): FrogImageLoader;
export function getFrogImageLoader(): FrogImageLoader;
