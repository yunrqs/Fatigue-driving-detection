import type { Page } from '@playwright/test';
import { expect, test } from './fixtures';

// 浏览器测试返回固定识别结果，单独检查页面操作，不依赖模型速度。
const result = {
  frame_width: 640, frame_height: 480, face_detected: true,
  face_box: [120, 80, 160, 200], ear: 0.3, threshold: 0.2, eye_state: 'OPEN',
  blink_detected: false, blink_count: 3, blink_rate_per_min: 12,
  valid_face_ratio: 1, emotion: 'happy', emotion_confidence: 0.9,
  emotion_probabilities: { happy: 0.9, neutral: 0.1 },
};

// 当前 UI 把结果面板放在「数据面板」视图：摄像头页只显示实时画面，结果面板隐藏。
// 断言情绪结果前需切换视图；操作完切回并收起高级选项，保持用例后续状态不变。
async function showDataView(page: Page) {
  const advanced = page.getByRole('switch', { name: '高级选项' });
  if (await advanced.getAttribute('aria-checked') !== 'true') await advanced.click();
  await page.getByRole('button', { name: '切换到数据面板' }).click();
}

async function restoreCameraView(page: Page) {
  await page.getByRole('button', { name: '切换到摄像头画面' }).click();
  const advanced = page.getByRole('switch', { name: '高级选项' });
  if (await advanced.getAttribute('aria-checked') === 'true') await advanced.click();
}

test('摄像头、识别、暂停、截图和重置', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/api/**', async (route) => {
    if (route.request().url().endsWith('/analyze')) {
      expect(route.request().headers()['content-type']).toContain('multipart/form-data');
      await route.fulfill({ json: result });
    } else await route.fulfill({ json: { ok: true, ready: true } });
  });
  await page.goto('/');
  await expect(page.getByRole('heading', { name: '情绪与眨眼监测' })).toBeVisible();
  await expect(page.getByRole('button', { name: '开始分析' })).toBeDisabled();
  await page.getByRole('button', { name: '开启摄像头' }).click();
  await expect(page.getByRole('button', { name: '开始分析' })).toBeEnabled();
  await page.getByRole('button', { name: '开始分析' }).click();
  await showDataView(page);
  await expect(page.getByRole('heading', { name: 'happy' })).toBeVisible();
  await expect(page.getByText('置信度 90.0%')).toBeVisible();
  await page.screenshot({ path: 'test-results/desktop-running.png', fullPage: true, animations: 'disabled' });
  // 保持在数据视图，直到「等待分析」断言完成，再切回摄像头视图。
  await page.getByRole('button', { name: '停止分析' }).click();
  // 单一启停按钮：停止后回到「开始分析」且可再次开始，不再有独立的暂停按钮。
  await expect(page.getByRole('button', { name: '开始分析' })).toBeEnabled();
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: '保存截图' }).click();
  expect((await download).suggestedFilename()).toMatch(/^focuslens-.*\.jpg$/);
  await page.getByRole('button', { name: '重置统计' }).click();
  await expect(page.getByRole('heading', { name: '等待分析' })).toBeVisible();
  await restoreCameraView(page);
  await page.getByRole('button', { name: '关闭摄像头' }).click();
  await expect(page.getByRole('button', { name: '保存截图' })).toBeDisabled();
  await expect(page.locator('.toast')).not.toHaveClass(/show/);
  await page.screenshot({ path: 'test-results/desktop.png', fullPage: true, animations: 'disabled' });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByRole('button', { name: '开启摄像头' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: 'test-results/mobile.png', fullPage: true, animations: 'disabled' });
  expect(errors).toEqual([]);
});

test('模块独立收起、侧栏展开和实际视频比例适配', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.route('**/api/**', route => route.fulfill({ json: { ok: true, ready: true } }));
  await page.goto('/');
  const camera = page.getByRole('button', { name: '开启摄像头' });
  await camera.click();
  await expect(page.getByRole('button', { name: '关闭摄像头' })).toBeVisible();
  const checkRatio = async () => {
    const dimensions = await page.locator('#camera').evaluate((element: HTMLVideoElement) => ({
      actual: element.videoWidth / element.videoHeight,
      display: element.getBoundingClientRect().width / element.getBoundingClientRect().height,
    }));
    expect(Math.abs(dimensions.actual - dimensions.display)).toBeLessThan(.01);
  };
  await checkRatio();
  // 摄像头视图与数据视图互斥：同屏并列布局断言已不适用，改为验证两态显隐与尺寸。
  await expect(page.locator('.camera-panel')).toBeVisible();
  await expect(page.locator('.state-panel')).toBeHidden();
  const cameraBox = await page.locator('.camera-panel').boundingBox();
  expect(cameraBox!.width).toBeGreaterThan(0);
  await showDataView(page);
  await expect(page.locator('.state-panel')).toBeVisible();
  await expect(page.locator('.camera-panel')).toBeHidden();
  const emotionBox = await page.locator('.state-panel').boundingBox();
  expect(emotionBox!.y).toBeGreaterThan(0);
  await restoreCameraView(page);
  await page.evaluate(() => (window as typeof window & { resizeCamera: (width: number, height: number) => void }).resizeCamera(1280, 720));
  await expect(page.locator('.camera-footer')).toContainText('1280×720');
  await checkRatio();
  await page.getByRole('button', { name: '采集控制', exact: true }).click();
  await expect(page.getByRole('button', { name: '关闭摄像头' })).toBeHidden();
  await expect(page.getByRole('switch', { name: '视线预测' })).toBeEnabled();
  await page.getByRole('button', { name: '采集控制', exact: true }).click();
  await page.getByRole('button', { name: '视线预测', exact: true }).click();
  await expect(page.getByRole('switch', { name: '视线预测' })).toBeHidden();
  await expect(page.getByRole('button', { name: '保存截图' })).toBeEnabled();
  await page.getByRole('button', { name: '视线预测', exact: true }).click();
  await page.getByRole('button', { name: '工具', exact: true }).click();
  // 「保存截图」在采集控制组，工具组折叠后应隐藏的是工具组内的按钮。
  await expect(page.getByRole('button', { name: '载入视频测试' })).toBeHidden();
  await page.getByRole('button', { name: '工具', exact: true }).click();
  await page.getByRole('button', { name: '收起侧边栏' }).click();
  await expect(page.getByRole('button', { name: '展开侧边栏' })).toBeVisible();
  await checkRatio();
  await page.screenshot({ path: 'test-results/sidebar-collapsed.png', fullPage: true });
  await page.getByRole('button', { name: '展开侧边栏' }).click();
  const sidebar = await page.locator('.sidebar').boundingBox();
  const tools = await page.locator('.tools-group').boundingBox();
  expect(sidebar!.y + sidebar!.height - tools!.y - tools!.height).toBeLessThan(30);
  await page.setViewportSize({ width: 1440, height: 640 });
  const shortTools = await page.locator('.tools-group').boundingBox();
  expect(shortTools!.y + shortTools!.height).toBeLessThanOrEqual(640);
  await expect(page.getByRole('button', { name: '保存截图' })).toBeInViewport();
  await page.setViewportSize({ width: 390, height: 844 });
  await checkRatio();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.getByRole('button', { name: '收起侧边栏' }).click();
  await checkRatio();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: 'test-results/mobile-collapsed.png', fullPage: true });
});

test('暂停后忽略迟到的结果，重置失败时保留已有统计', async ({ page }) => {
  let releaseFrame: () => void = () => {};
  const waitingFrame = new Promise<void>((resolve) => { releaseFrame = resolve; });
  let frameRequested: () => void = () => {};
  const frameStarted = new Promise<void>((resolve) => { frameRequested = resolve; });
  await page.route('**/api/**', async (route) => {
    const url = route.request().url();
    if (url.endsWith('/analyze')) {
      frameRequested();
      await waitingFrame;
      await route.fulfill({ json: result });
    } else if (url.endsWith('/reset')) {
      await route.fulfill({ status: 500, json: { detail: '后端重置失败' } });
    } else await route.fulfill({ json: { ok: true, ready: true } });
  });
  await page.goto('/');
  await page.getByRole('button', { name: '开启摄像头' }).click();
  await page.getByRole('button', { name: '开始分析' }).click();
  await frameStarted;
  await page.getByRole('button', { name: '停止分析' }).click();
  const response = page.waitForResponse('**/api/analyze');
  releaseFrame();
  await response;
  await showDataView(page);
  await expect(page.getByRole('heading', { name: '等待分析' })).toBeVisible();
  await page.getByRole('button', { name: '开始分析' }).click();
  await expect(page.getByRole('heading', { name: 'happy' })).toBeVisible();
  await page.getByRole('button', { name: '重置统计' }).click();
  await expect(page.locator('.toast')).toContainText('重置失败');
  await expect(page.getByRole('heading', { name: 'happy' })).toBeVisible();
});
