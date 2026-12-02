// 与 face-mask-capture.mjs 配套的类型声明。tsconfig 未开启 allowJs，
// TS 会优先解析同名 .d.mts，因此这里必须与实现逐项对齐。
export function composeCaptureOverlay(
  context: CanvasRenderingContext2D,
  overlayCanvas: HTMLCanvasElement,
  exportWidth: number,
  exportHeight: number,
): void;
