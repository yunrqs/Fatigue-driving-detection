import { expect, test } from './fixtures';
import type { Page } from '@playwright/test';

// 读取 #overlay 的像素证据：不透明像素数、总像素、中央与人脸框中心的 RGBA。
// 隐私场景必须可观测，不能只靠「无 pageerror」。
async function overlayStats(page: Page) {
  return page.evaluate(() => {
    const canvas = document.getElementById('overlay') as HTMLCanvasElement | null;
    if (!canvas) return null;
    const context = canvas.getContext('2d');
    if (!context) return null;
    const { width, height } = canvas;
    const data = context.getImageData(0, 0, width, height).data;
    let opaque = 0;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] === 255) opaque++;
    }
    const sample = (x: number, y: number) => {
      const d = context.getImageData(x, y, 1, 1).data;
      return { r: d[0], g: d[1], b: d[2], a: d[3] };
    };
    return {
      width, height, total: width * height, opaque,
      center: sample(Math.floor(width / 2), Math.floor(height / 2)),
      // 与下方 mock 的 face_box [120,80,160,200] 中心 (200,180) 对齐，按帧比例取点。
      face: sample(Math.floor(width * 0.3125), Math.floor(height * 0.375)),
    };
  });
}

const fixedResult = {
  frame_width: 640, frame_height: 480, face_detected: true,
  face_box: [120, 80, 160, 200], ear: 0.3, threshold: 0.2, eye_state: 'OPEN',
  blink_detected: false, blink_count: 3, blink_rate_per_min: 12,
  valid_face_ratio: 1, emotion: 'happy', emotion_confidence: 0.9,
  emotion_probabilities: { happy: 0.9, neutral: 0.1 },
};

function routeApi(page: Page, withResult = false) {
  return page.route('**/api/**', async (route) => {
    if (withResult && route.request().url().endsWith('/analyze')) {
      await route.fulfill({ json: fixedResult });
    } else {
      await route.fulfill({ json: { ok: true, ready: true } });
    }
  });
}

// 人脸遮挡开关：默认开启；两种状态下的截图导出都不应引入页面错误。
// 演示/调试、虚拟摄像头场景需要看原始画面时，按约定在测试里显式关闭开关。
test('人脸遮挡默认开启，可关闭，截图导出在两种状态下都不报错', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await routeApi(page);
  await page.goto('/');

  const maskToggle = page.getByRole('checkbox', { name: '遮挡人脸' });
  await expect(maskToggle).toBeChecked(); // 首次进入默认开启

  await page.getByRole('button', { name: '开启摄像头' }).click();
  await expect(page.getByRole('button', { name: '保存截图' })).toBeEnabled();
  // 等 overlay effect 完成一次绘制，再构造导出竞态。
  await expect.poll(async () => (await overlayStats(page))!.opaque, { timeout: 10000 }).toBeGreaterThan(0);

  // C2 证据：故意清空 overlay（模拟 passive effect 尚未执行、或刚被命令式清空），
  // 保存截图必须同步重绘遮挡，overlay 重新变为大面积不透明，导出才不会拿到真脸。
  await page.evaluate(() => {
    const c = document.getElementById('overlay') as HTMLCanvasElement;
    c.getContext('2d')!.clearRect(0, 0, c.width, c.height);
  });
  expect((await overlayStats(page))!.opaque).toBe(0);

  let download = page.waitForEvent('download');
  await page.getByRole('button', { name: '保存截图' }).click();
  expect((await download).suggestedFilename()).toMatch(/^focuslens-.*\.jpg$/);
  const afterSave = await overlayStats(page);
  expect(afterSave!.opaque / afterSave!.total).toBeGreaterThan(0.5); // 同步重绘生效

  // 显式关闭遮挡开关，恢复原有画面标注与导出行为。
  await maskToggle.uncheck();
  await expect(maskToggle).not.toBeChecked();
  download = page.waitForEvent('download');
  await page.getByRole('button', { name: '保存截图' }).click();
  expect((await download).suggestedFilename()).toMatch(/^focuslens-.*\.jpg$/);

  expect(errors).toEqual([]);
});

// W2：遮挡开启时 overlay 指定区域存在不透明像素，关闭后不再有大面积不透明填充。
test('遮挡开启时 overlay 大面积不透明，关闭后不再有大面积不透明填充', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await routeApi(page);
  await page.goto('/');
  await page.getByRole('button', { name: '开启摄像头' }).click();

  await expect.poll(async () => (await overlayStats(page))!.opaque, { timeout: 10000 }).toBeGreaterThan(0);
  const on = await overlayStats(page);
  // 未开始分析、人脸位置未知 → 中央兜底铺满整帧，不透明像素占绝大多数。
  expect(on!.opaque / on!.total).toBeGreaterThan(0.5);
  // 中央像素完全不透明（alpha=255），且不是 clearRect 之后的透明黑 (0,0,0,0)。
  expect(on!.center.a).toBe(255);
  expect([on!.center.r, on!.center.g, on!.center.b]).not.toEqual([0, 0, 0]);

  await page.getByRole('checkbox', { name: '遮挡人脸' }).uncheck();
  await expect.poll(async () => (await overlayStats(page))!.opaque, { timeout: 10000 })
    .toBeLessThan(on!.total * 0.05);
  const off = await overlayStats(page);
  expect(off!.opaque / off!.total).toBeLessThan(0.05);
  expect(errors).toEqual([]);
});

// C1 回归：旧实现在暂停时 clearOverlay() 同步清空 overlay，passive effect 尚未重绘的一帧会漏出真脸。
// 修复后清空路径同步铺满不透明兜底，暂停后 overlay 必须始终保持遮挡。
test('点击暂停分析后 overlay 仍保持不透明遮挡（C1 回归）', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await routeApi(page, true);
  await page.goto('/');
  await page.getByRole('button', { name: '开启摄像头' }).click();
  const analyzeResponse = page.waitForResponse('**/api/analyze');
  await page.getByRole('button', { name: '开始识别' }).click();
  await analyzeResponse;

  await expect.poll(async () => {
    const s = await overlayStats(page);
    return s ? s.opaque : 0;
  }, { timeout: 10000 }).toBeGreaterThan(0);
  const before = await overlayStats(page);
  expect(before!.face.a).toBe(255); // 人脸框中心被不透明遮挡覆盖

  await page.getByRole('button', { name: '暂停分析' }).click();
  // 暂停后连续采样，确保整个暂停路径上没有出现 overlay 全透明的窗口。
  for (let i = 0; i < 5; i++) {
    const s = await overlayStats(page);
    expect(s, `第 ${i + 1} 次采样`).not.toBeNull();
    expect(s!.opaque).toBeGreaterThan(0);
    expect(s!.face.a).toBe(255);
    await page.waitForTimeout(30);
  }
  expect(errors).toEqual([]);
});
