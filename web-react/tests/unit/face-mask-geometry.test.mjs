// 遮挡几何单测：正常外扩、贴边、越界、零尺寸框、cover 绘制参数、中央兜底与超时分支。
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CENTER_FALLBACK_RATIO,
  FACE_MASK_GEOMETRY,
  centerFallbackRect,
  coverDrawParams,
  expandFaceBox,
  isValidFaceBox,
  resolveMaskRect,
} from '../../src/features/monitoring/core/face-mask-geometry.mjs';

const FRAME_W = 640;
const FRAME_H = 480;

function insideFrame(rect) {
  assert.ok(rect.x >= 0, 'x 不得为负');
  assert.ok(rect.y >= 0, 'y 不得为负');
  assert.ok(rect.width > 0 && rect.height > 0, '宽高必须为正');
  assert.ok(rect.x + rect.width <= FRAME_W + 1e-6, '右边界不得越界');
  assert.ok(rect.y + rect.height <= FRAME_H + 1e-6, '下边界不得越界');
}

test('正常人脸框按 1.25/1.35 外扩、上移覆盖额头与下巴', () => {
  const faceBox = [200, 150, 100, 120];
  const rect = expandFaceBox(faceBox, FRAME_W, FRAME_H);
  assert.ok(Math.abs(rect.width - 100 * FACE_MASK_GEOMETRY.widthScale) < 1e-6);
  assert.ok(Math.abs(rect.height - 120 * FACE_MASK_GEOMETRY.heightScale) < 1e-6);
  assert.ok(rect.x < 200, '外扩后左边界应超过原框');
  assert.ok(rect.x + rect.width > 300, '外扩后右边界应超过原框');
  assert.ok(rect.y < 150, '应向上偏移以覆盖额头');
  assert.ok(rect.y + rect.height > 270, '应向下覆盖下巴');
  insideFrame(rect);
});

test('人脸框贴近左上边缘时 clamp 后仍在画面内且绘制不中断', () => {
  const rect = expandFaceBox([0, 0, 100, 100], FRAME_W, FRAME_H);
  assert.equal(rect.x, 0);
  assert.equal(rect.y, 0);
  insideFrame(rect);
});

test('人脸框部分越出右下边界时 clamp 到画面边界', () => {
  const rect = expandFaceBox([600, 400, 100, 100], FRAME_W, FRAME_H);
  assert.ok(rect.x + rect.width <= FRAME_W + 1e-6);
  assert.ok(rect.y + rect.height <= FRAME_H + 1e-6);
  insideFrame(rect);
});

test('零尺寸框与非法框判为无效', () => {
  assert.equal(isValidFaceBox([100, 100, 0, 100]), false);
  assert.equal(isValidFaceBox([100, 100, 100, 0]), false);
  assert.equal(isValidFaceBox([100, 100, -10, 100]), false);
  assert.equal(isValidFaceBox(null), false);
  assert.equal(isValidFaceBox([100, 100, 100]), false);
  assert.equal(isValidFaceBox([NaN, 100, 100, 100]), false);
  assert.equal(isValidFaceBox([100, 100, 100, 100]), true);
});

test('零尺寸框走兜底：有最近有效框时沿用，无则中央兜底', () => {
  const last = [220, 160, 100, 120];
  const withLast = resolveMaskRect({
    faceBox: [100, 100, 0, 0], lastFaceBox: last, lastSeenAt: 1000, now: 1200,
    frameWidth: FRAME_W, frameHeight: FRAME_H,
  });
  assert.equal(withLast.source, 'last');
  insideFrame(withLast.rect);

  const noLast = resolveMaskRect({
    faceBox: [100, 100, 0, 0], lastFaceBox: null, lastSeenAt: null, now: 1200,
    frameWidth: FRAME_W, frameHeight: FRAME_H,
  });
  assert.equal(noLast.source, 'center');
  insideFrame(noLast.rect);
});

test('lastFaceBox 未超时沿用、超时后改用中央兜底矩形', () => {
  const last = [220, 160, 100, 120];
  const fresh = resolveMaskRect({
    faceBox: null, lastFaceBox: last, lastSeenAt: 1000, now: 1000 + 900,
    frameWidth: FRAME_W, frameHeight: FRAME_H, timeoutMs: 1000,
  });
  assert.equal(fresh.source, 'last');

  const stale = resolveMaskRect({
    faceBox: null, lastFaceBox: last, lastSeenAt: 1000, now: 1000 + 1500,
    frameWidth: FRAME_W, frameHeight: FRAME_H, timeoutMs: 1000,
  });
  assert.equal(stale.source, 'center');
  insideFrame(stale.rect);
});

test('有效 faceBox 优先于 lastFaceBox，source 为 face', () => {
  const result = resolveMaskRect({
    faceBox: [200, 150, 100, 120], lastFaceBox: [10, 10, 20, 20], lastSeenAt: 1000, now: 1000,
    frameWidth: FRAME_W, frameHeight: FRAME_H,
  });
  assert.equal(result.source, 'face');
  insideFrame(result.rect);
});

test('cover 绘制参数保持等比、源矩形在图片内、目标矩形等于遮挡矩形', () => {
  const rect = { x: 10, y: 20, width: 200, height: 100 };
  const params = coverDrawParams(1000, 1000, rect);
  assert.ok(params);
  assert.equal(params.dx, rect.x);
  assert.equal(params.dy, rect.y);
  assert.equal(params.dw, rect.width);
  assert.equal(params.dh, rect.height);
  assert.ok(params.sx >= 0 && params.sy >= 0);
  assert.ok(params.sx + params.sw <= 1000 + 1e-6);
  assert.ok(params.sy + params.sh <= 1000 + 1e-6);
  // cover：源矩形与目标矩形宽高比一致，缩放覆盖而非拉伸。
  assert.ok(Math.abs(params.sw / params.sh - rect.width / rect.height) < 1e-6);
  assert.equal(coverDrawParams(0, 1000, rect), null);
  assert.equal(coverDrawParams(1000, 0, rect), null);
});

test('中央兜底矩形居中、比例符合常量且落在画面内', () => {
  const rect = centerFallbackRect(FRAME_W, FRAME_H);
  assert.ok(Math.abs(rect.width - FRAME_W * CENTER_FALLBACK_RATIO.width) < 1e-6);
  assert.ok(Math.abs(rect.height - FRAME_H * CENTER_FALLBACK_RATIO.height) < 1e-6);
  assert.ok(Math.abs(rect.x + rect.width / 2 - FRAME_W / 2) < 1e-6);
  assert.ok(Math.abs(rect.y + rect.height / 2 - FRAME_H / 2) < 1e-6);
  insideFrame(rect);
});
