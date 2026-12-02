// 遮挡几何：人脸框外扩、clamp 到画面边界、cover 比例绘制参数，
// 以及人脸框缺失/超时后的中央兜底矩形。抽成纯函数便于 node --test 覆盖
// 贴边、越界、零尺寸框与超时分支。

/** 外扩系数与兜底超时，集中在一处便于实测后微调。 */
export const FACE_MASK_GEOMETRY = Object.freeze({
  widthScale: 1.25,
  heightScale: 1.35,
  topShiftRatio: 0.12, // 相对框高上移，覆盖额头/发际
  lastBoxTimeoutMs: 1000,
});

/** 中央兜底矩形占画面的比例（以画面中心为锚，取值较大以尽量覆盖人脸可能出现的区域）。 */
export const CENTER_FALLBACK_RATIO = Object.freeze({ width: 0.9, height: 0.95 });

function clampRect(rect, frameWidth, frameHeight) {
  const fw = Math.max(1, Number(frameWidth) || 1);
  const fh = Math.max(1, Number(frameHeight) || 1);
  // 先把宽高约束为正且不超过画面，再把左上角 clamp 到画面内，
  // 保证矩形始终落在可见区域，绘制不会因越界裁剪而中断。
  const width = Math.max(1, Math.min(rect.width, fw));
  const height = Math.max(1, Math.min(rect.height, fh));
  const x = Math.max(0, Math.min(rect.x, fw - width));
  const y = Math.max(0, Math.min(rect.y, fh - height));
  return { x, y, width, height };
}

/** 有效人脸框：长度为 4 的数组，四个数值有限，且宽高均为正。零尺寸框视为无效。 */
export function isValidFaceBox(faceBox) {
  if (!Array.isArray(faceBox) || faceBox.length !== 4) return false;
  const [x, y, w, h] = faceBox;
  return [x, y, w, h].every(Number.isFinite) && w > 0 && h > 0;
}

/** 以人脸框为基准外扩并上移覆盖额头，结果 clamp 到画面边界。 */
export function expandFaceBox(faceBox, frameWidth, frameHeight) {
  const [x, y, w, h] = faceBox;
  const width = Math.max(1, w) * FACE_MASK_GEOMETRY.widthScale;
  const height = Math.max(1, h) * FACE_MASK_GEOMETRY.heightScale;
  const centerX = x + w / 2;
  const centerY = y + h / 2 - Math.max(1, h) * FACE_MASK_GEOMETRY.topShiftRatio;
  return clampRect(
    { x: centerX - width / 2, y: centerY - height / 2, width, height },
    frameWidth,
    frameHeight,
  );
}

/**
 * cover 绘制参数：等比缩放贴图填满目标矩形，超出部分通过源矩形裁剪，不拉伸变形。
 * 返回 9 参数 drawImage 所需的 { sx, sy, sw, sh, dx, dy, dw, dh }；
 * 图片尺寸无效时返回 null，由绘制层走不透明兜底。
 */
export function coverDrawParams(imageWidth, imageHeight, rect) {
  if (!(imageWidth > 0) || !(imageHeight > 0)) return null;
  const scale = Math.max(rect.width / imageWidth, rect.height / imageHeight);
  const sourceWidth = rect.width / scale;
  const sourceHeight = rect.height / scale;
  return {
    sx: (imageWidth - sourceWidth) / 2,
    sy: (imageHeight - sourceHeight) / 2,
    sw: sourceWidth,
    sh: sourceHeight,
    dx: rect.x,
    dy: rect.y,
    dw: rect.width,
    dh: rect.height,
  };
}

/** 画面中央的兜底矩形，长时间无人脸框或从未有框时使用。 */
export function centerFallbackRect(frameWidth, frameHeight) {
  const fw = Math.max(1, Number(frameWidth) || 1);
  const fh = Math.max(1, Number(frameHeight) || 1);
  const width = fw * CENTER_FALLBACK_RATIO.width;
  const height = fh * CENTER_FALLBACK_RATIO.height;
  return clampRect(
    { x: (fw - width) / 2, y: (fh - height) / 2, width, height },
    fw,
    fh,
  );
}

/**
 * 综合决策本帧该在哪个矩形里遮挡：
 * - 有有效 faceBox：按它外扩（source='face'）
 * - 无框但短时阈值内有最近框：沿用最近框外扩（source='last'）
 * - 超时或从未有框：中央兜底（source='center'）
 */
export function resolveMaskRect({
  faceBox,
  lastFaceBox = null,
  lastSeenAt = null,
  now = 0,
  frameWidth,
  frameHeight,
  timeoutMs = FACE_MASK_GEOMETRY.lastBoxTimeoutMs,
}) {
  if (isValidFaceBox(faceBox)) {
    return { rect: expandFaceBox(faceBox, frameWidth, frameHeight), source: 'face' };
  }
  const fresh = lastSeenAt != null && now - lastSeenAt <= timeoutMs;
  if (fresh && isValidFaceBox(lastFaceBox)) {
    return { rect: expandFaceBox(lastFaceBox, frameWidth, frameHeight), source: 'last' };
  }
  return { rect: centerFallbackRect(frameWidth, frameHeight), source: 'center' };
}
