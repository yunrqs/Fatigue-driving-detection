import type { Page } from '@playwright/test';
import { expect, test } from './fixtures';

// 浏览器测试返回固定识别结果，单独检查页面操作，不依赖模型速度。
const result = {
  frame_width: 640, frame_height: 480, face_detected: true,
  face_box: [120, 80, 160, 200], ear: 0.3, threshold: 0.2, eye_state: 'OPEN',
  blink_detected: false, blink_count: 3, blink_rate_per_min: 12,
  valid_face_ratio: 1, emotion: 'happy', emotion_confidence: 0.9,
  emotion_probabilities: { happy: 0.9, neutral: 0.1 },
  gaze: {
    status: 'tracking', face_detected: true, calibrated: false,
    normalized_x: null, normalized_y: null, fps: 0, calibration_target: null,
  },
  distraction_probability: null, distracted: false,
  phone_call_detection_available: true,
  phone_call_detected: false, phone_call_duration_seconds: 0,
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

async function mockDrivingApi(
  page: Page,
  getResult: () => typeof result | Record<string, unknown> = () => result,
  targetCount = 1,
) {
  const state = {
    calibrationStarts: 0,
    finishRequests: 0,
    calibrating: false,
    calibrated: false,
    targetIndex: 0,
    framesOnTarget: 0,
    observedTargets: [] as number[],
    predictions: [] as number[],
    calls: [] as string[],
  };
  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    state.calls.push(path);
    if (path.endsWith('/gaze/session/state')) {
      const gaze: Record<string, unknown> = { ...result.gaze };
      if (state.calibrating && state.targetIndex < targetCount) {
        gaze.calibration_target = {
          x: 0.5,
          y: 0.5,
          index: state.targetIndex,
          total: targetCount,
          progress: 50,
        };
        gaze.calibrated = false;
        if (state.observedTargets[state.observedTargets.length - 1] !== state.targetIndex) {
          state.observedTargets.push(state.targetIndex);
        }
        state.framesOnTarget++;
        if (state.framesOnTarget === 2) {
          state.targetIndex++;
          state.framesOnTarget = 0;
        }
      } else {
        if (state.targetIndex >= targetCount) state.calibrating = false;
        gaze.calibration_target = null;
        gaze.calibrated = state.calibrated;
        gaze.status = state.calibrated ? 'tracking' : 'uncalibrated';
        gaze.normalized_x = state.calibrated ? 0.5 : null;
        gaze.normalized_y = state.calibrated ? 0.5 : null;
      }
      await route.fulfill({ json: { gaze } });
    } else if (path.endsWith('/gaze/session/stop')) {
      await route.fulfill({ json: { ok: true } });
    } else if (path.endsWith('/analyze')) {
      const current = getResult() as Record<string, unknown>;
      const gaze: Record<string, unknown> = {
        ...result.gaze,
        calibrated: state.calibrated,
        calibration_target: null,
        status: state.calibrated ? 'tracking' : 'uncalibrated',
        normalized_x: state.calibrated ? 0.5 : null,
        normalized_y: state.calibrated ? 0.5 : null,
      };
      await route.fulfill({ json: { ...current, gaze } });
    } else if (path.endsWith('/eyecue/start')) {
      await route.fulfill({ json: { ok: true, fps: 30, frame_count: 600, width: 960, height: 720 } });
    } else if (path.endsWith('/eyecue/predict')) {
      const current = getResult() as Record<string, unknown>;
      const probability = Number(current.distraction_probability ?? 0);
      state.predictions.push(probability);
      const request = route.request().postDataJSON() as { frame_indices: number[] };
      await route.fulfill({
        json: {
          probability: probability / 100,
          start_frame: request.frame_indices[0],
          end_frame: request.frame_indices[request.frame_indices.length - 1],
        },
      });
    } else if (path.endsWith('/eyecue/stop')) {
      await route.fulfill({ json: { ok: true } });
    } else if (path.endsWith('/gaze/calibration/start')) {
      state.calibrationStarts++;
      state.calibrating = true;
      state.calibrated = false;
      state.targetIndex = 0;
      state.framesOnTarget = 0;
      await route.fulfill({
        json: { target: { x: 0.5, y: 0.5, index: 0, total: targetCount, progress: 0 } },
      });
    } else if (path.endsWith('/gaze/calibration/finish')) {
      state.finishRequests++;
      state.calibrating = false;
      state.calibrated = true;
      await route.fulfill({ json: { mean_error: 0.04, points: [] } });
    } else if (path.endsWith('/gaze/calibration/cancel')) {
      state.calibrating = false;
      state.calibrated = false;
      await route.fulfill({ json: { ok: true } });
    } else if (path.endsWith('/health')) {
      await route.fulfill({ json: { ok: true, ready: true, api_contract: 'gaze-distraction-v5' } });
    } else {
      await route.fulfill({ json: { ok: true } });
    }
  });
  return state;
}

test('摄像头、识别、暂停、截图和重置', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/api/**', async (route) => {
    if (route.request().url().endsWith('/analyze')) {
      expect(route.request().headers()['content-type']).toContain('multipart/form-data');
      await route.fulfill({ json: result });
    } else await route.fulfill({ json: { ok: true, ready: true, api_contract: 'gaze-distraction-v5' } });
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
  // 停止后「开始分析」重新启用，可再次开始分析。
  await expect(page.getByRole('button', { name: '开始分析' })).toBeEnabled();
  await page.getByRole('button', { name: '重置统计' }).click();
  await expect(page.getByRole('heading', { name: '等待分析' })).toBeVisible();
  await restoreCameraView(page);
  await page.getByRole('button', { name: '关闭摄像头' }).click();
  await expect(page.locator('.toast')).not.toHaveClass(/show/);
  await page.screenshot({ path: 'test-results/desktop.png', fullPage: true, animations: 'disabled' });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByRole('button', { name: '开启摄像头' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: 'test-results/mobile.png', fullPage: true, animations: 'disabled' });
  expect(errors).toEqual([]);
});

test('旧版后端分析结果显示版本提示而不是页面异常', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/api/**', async (route) => {
    if (route.request().url().endsWith('/analyze')) {
      await route.fulfill({ json: { face_detected: true, emotion: 'happy' } });
    } else await route.fulfill({ json: { ok: true, ready: true, api_contract: 'gaze-distraction-v4' } });
  });
  await page.goto('/');
  await page.getByRole('button', { name: '开启摄像头' }).click();
  await page.getByRole('button', { name: '开始分析' }).click();
  await expect(page.locator('.toast')).toContainText('后端进程是旧版接口');
  await expect(page.getByRole('button', { name: '停止分析' })).toBeDisabled();
  expect(errors).toEqual([]);
});

test('旧版后端健康检查不通过时不启动分析会话', async ({ page }) => {
  let startRequests = 0;
  await page.route('**/api/**', async (route) => {
    const url = route.request().url();
    if (url.endsWith('/health')) await route.fulfill({ json: { ok: true, ready: true } });
    else if (url.endsWith('/session/start')) {
      startRequests += 1;
      await route.fulfill({ json: { ok: true, ready: true } });
    } else await route.fulfill({ json: { ok: true } });
  });
  await page.goto('/');
  await page.getByRole('button', { name: '开启摄像头' }).click();
  await page.getByRole('button', { name: '开始分析' }).click();
  await expect(page.locator('.toast')).toContainText('后端进程是旧版接口');
  await expect(page.getByRole('main').getByText('后端版本不匹配 · 需重启')).toBeVisible();
  expect(startRequests).toBe(0);
});

test('开始驾驶后自动全屏校准，再播放 MP4；Esc 退出监测', async ({ page }) => {
  const apiState = await mockDrivingApi(page);
  await page.goto('/');
  await expect(page.getByText('TrafficGaze_12_432-831.mp4 · 20 秒')).toBeVisible();
  await page.getByRole('button', { name: '开始驾驶' }).click();
  await expect(page.getByRole('dialog', { name: 'GazeFollower 视线校准' })).toBeVisible();
  await expect.poll(() => apiState.calibrationStarts).toBe(1);
  await expect.poll(() => apiState.finishRequests).toBe(1);
  await expect(page.locator('.video-stage')).toHaveClass(/is-driving/);
  await expect(page.locator('.driver-face-preview')).toBeVisible();
  await expect(page.locator('#drive-video')).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.fullscreenElement !== null)).toBe(true);
  expect(apiState.calls.indexOf('/api/gaze/session/start')).toBeLessThan(
    apiState.calls.indexOf('/api/gaze/calibration/start'),
  );
  expect(apiState.calls.indexOf('/api/gaze/calibration/finish')).toBeLessThan(
    apiState.calls.indexOf('/api/gaze/session/stop'),
  );
  expect(apiState.calls.slice(0, apiState.calls.indexOf('/api/gaze/calibration/finish')))
    .not.toContain('/api/analyze');
  expect(apiState.calls.indexOf('/api/gaze/session/stop')).toBeLessThan(
    apiState.calls.indexOf('/api/session/start'),
  );
  expect(apiState.calls.indexOf('/api/session/start')).toBeLessThan(
    apiState.calls.indexOf('/api/eyecue/start'),
  );
  await page.keyboard.press('Escape');
  await expect(page.locator('.video-stage')).not.toHaveClass(/is-driving/);
  await expect.poll(() => page.evaluate(() => document.fullscreenElement === null)).toBe(true);
});

test('分心概率边界驱动底部HUD颜色和提示', async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as typeof window & { spokenAlerts: string[] };
    state.spokenAlerts = [];
    Object.defineProperty(window, 'speechSynthesis', {
      configurable: true,
      value: {
        cancel() {},
        speak(utterance: SpeechSynthesisUtterance) { state.spokenAlerts.push(utterance.text); },
      },
    });
  });
  let analysisResult: Record<string, unknown> = {
    ...result,
    emotion_probabilities: {},
    distraction_probability: 24,
    distracted: false,
  };
  const apiState = await mockDrivingApi(page, () => analysisResult);
  await page.goto('/');
  await page.getByRole('button', { name: '开始驾驶' }).click();

  const hud = page.locator('.driver-hud');
  await expect(page.locator('.video-stage')).toHaveClass(/is-driving/);
  await expect.poll(() => apiState.predictions.length, { timeout: 15000 }).toBeGreaterThan(0);
  await expect(hud).toHaveClass(/is-safe/);
  await expect(hud.locator('.hud-main strong')).toHaveText('暂未发现疲劳现象');
  await expect(hud.locator('.hud-main p')).toHaveCSS('color', 'rgb(107, 234, 154)');
  expect(Number(await hud.locator('.hud-score b').innerText())).toBeLessThan(10);

  analysisResult = { ...analysisResult, distraction_probability: 25 };
  await expect.poll(() => apiState.predictions[apiState.predictions.length - 1], { timeout: 15000 }).toBe(25);
  await expect(hud).toHaveClass(/is-caution/);
  await expect(hud.locator('.hud-main p')).toHaveText('请专心驾驶');
  await expect(hud.locator('.hud-main p')).toHaveCSS('color', 'rgb(255, 189, 104)');

  analysisResult = { ...analysisResult, distraction_probability: 39.9 };
  await expect.poll(() => apiState.predictions[apiState.predictions.length - 1], { timeout: 15000 }).toBe(39.9);
  await expect(hud).toHaveClass(/is-caution/);

  analysisResult = { ...analysisResult, distraction_probability: 40 };
  await expect.poll(() => apiState.predictions[apiState.predictions.length - 1], { timeout: 15000 }).toBe(40);
  await expect(hud).toHaveClass(/is-danger/);
  await expect(hud).toHaveText('请勿走神');
  await expect.poll(() => page.evaluate(
    () => (window as typeof window & { spokenAlerts: string[] }).spokenAlerts,
  )).toEqual(['请专心驾驶']);

  analysisResult = { ...analysisResult, distraction_probability: 40.1, is_fatigued: true };
  await expect.poll(() => apiState.predictions[apiState.predictions.length - 1], { timeout: 15000 }).toBe(40.1);
  await expect(hud).toHaveClass(/is-danger/);
  await expect(hud).toHaveText('请勿走神');
  await expect(hud.locator('.hud-main')).toHaveCount(0);
  expect(await page.evaluate(
    () => (window as typeof window & { spokenAlerts: string[] }).spokenAlerts,
  )).toEqual(['请专心驾驶']);
  const videoStage = page.locator('.video-stage');
  await expect(videoStage).toHaveClass(/is-danger/, { timeout: 10000 });
  await expect(videoStage).toHaveCSS('animation-name', 'video-stage-danger-glow');
  await page.keyboard.press('Escape');
});

test('打电话姿势告警优先于低风险分心并仅播报一次', async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as typeof window & { spokenAlerts: string[] };
    state.spokenAlerts = [];
    Object.defineProperty(window, 'speechSynthesis', {
      configurable: true,
      value: {
        cancel() {},
        speak(utterance: SpeechSynthesisUtterance) {
          state.spokenAlerts.push(utterance.text);
        },
      },
    });
  });
  const alertResult = {
    ...result,
    is_fatigued: true,
    distraction_probability: 30,
    phone_call_detected: true,
    phone_call_detection_available: true,
    phone_call_duration_seconds: 5.2,
  };
  await mockDrivingApi(page, () => alertResult);
  await page.goto('/');
  await page.getByRole('button', { name: '开始驾驶' }).click();

  const hud = page.locator('.driver-hud');
  await expect(hud).toHaveClass(/is-danger/);
  await expect(hud.locator('.hud-main p')).toHaveText('请勿驾驶时打电话');
  await expect(hud.locator('.hud-reasons')).toHaveCount(0);
  await expect.poll(() => page.evaluate(
    () => (window as typeof window & { spokenAlerts: string[] }).spokenAlerts,
  )).toEqual(['请勿驾驶时打电话']);
  await page.waitForTimeout(700);
  expect(await page.evaluate(
    () => (window as typeof window & { spokenAlerts: string[] }).spokenAlerts,
  )).toEqual(['请勿驾驶时打电话']);
  await page.keyboard.press('Escape');
});

test('模块独立收起、侧栏展开和实际视频比例适配', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.route('**/api/**', route => route.fulfill({
    json: { ok: true, ready: true, api_contract: 'gaze-distraction-v5' },
  }));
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
  await expect(page.getByRole('button', { name: '开始视线校准' })).toHaveCount(0);
  await page.getByRole('button', { name: '采集控制', exact: true }).click();
  await page.getByRole('button', { name: '工具', exact: true }).click();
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
    } else await route.fulfill({ json: { ok: true, ready: true, api_contract: 'gaze-distraction-v5' } });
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
