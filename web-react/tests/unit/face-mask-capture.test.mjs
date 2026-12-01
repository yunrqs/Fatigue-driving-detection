// 截图合成单测：用记录调用的 context 桩验证「重置镜像变换后合成 overlay」，
// 从而在代码层断言导出图像含遮挡层、且没有发生二次镜像。
import test from 'node:test';
import assert from 'node:assert/strict';
import { composeCaptureOverlay } from '../../src/features/monitoring/core/face-mask-capture.mjs';

function makeContext() {
  const calls = [];
  return {
    calls,
    save() { calls.push(['save']); },
    setTransform(...args) { calls.push(['setTransform', ...args]); },
    drawImage(...args) { calls.push(['drawImage', ...args]); },
    restore() { calls.push(['restore']); },
  };
}

test('按 save→重置变换→合成 overlay→restore 顺序执行', () => {
  const context = makeContext();
  const overlay = { width: 640, height: 480, tag: 'overlay' };
  composeCaptureOverlay(context, overlay, 1280, 960);

  assert.deepEqual(context.calls.map((call) => call[0]), [
    'save', 'setTransform', 'drawImage', 'restore',
  ]);
  // 重置为单位变换：证明没有沿用 captureVideo 的 scale(-1,1)，遮挡不会二次镜像错位。
  assert.deepEqual(context.calls[1], ['setTransform', 1, 0, 0, 1, 0, 0]);
  // 合成的第一个源必须是 overlay，即导出图像带上遮挡层。
  const draw = context.calls[2];
  assert.equal(draw[1], overlay);
  assert.deepEqual(draw.slice(2), [0, 0, 1280, 960]);
});

test('不假定两个 canvas 同尺寸：按导出尺寸等比绘制 overlay', () => {
  const context = makeContext();
  const overlay = { width: 320, height: 240, tag: 'overlay' };
  composeCaptureOverlay(context, overlay, 1920, 1080);
  const draw = context.calls[2];
  assert.equal(draw[1], overlay);
  // 目标宽高取导出尺寸，而非 overlay 自身尺寸。
  assert.deepEqual(draw.slice(2), [0, 0, 1920, 1080]);
  assert.notDeepEqual(draw.slice(4), [overlay.width, overlay.height]);
});

test('重置变换发生在 drawImage 之前，save/restore 成对包裹', () => {
  const context = makeContext();
  composeCaptureOverlay(context, { tag: 'overlay' }, 640, 480);
  const names = context.calls.map((call) => call[0]);
  assert.equal(names[0], 'save');
  assert.equal(names[names.length - 1], 'restore');
  assert.ok(names.indexOf('setTransform') < names.indexOf('drawImage'));
});
