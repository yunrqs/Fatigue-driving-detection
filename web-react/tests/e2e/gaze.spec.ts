import { expect, test } from './fixtures';

function calibrationTarget(index: number) {
  if (index === 0) {
    return { x: 0.5, y: 0.5, index, total: 13, progress: 0 };
  }
  return {
    x: 0.1 + (index % 5) * 0.17,
    y: 0.1 + Math.floor(index / 5) * 0.35,
    index,
    total: 13,
    progress: Math.round(index * 100 / 13),
  };
}

function analysisResult(calibrating: boolean, calibrated: boolean, index: number, faceDetected: boolean) {
  return {
    frame_width: 640,
    frame_height: 480,
    face_detected: faceDetected,
    face_box: null,
    ear: null,
    threshold: null,
    eye_state: 'OPEN',
    blink_detected: false,
    blink_count: 0,
    blink_rate_per_min: 0,
    valid_face_ratio: 1,
    emotion: null,
    emotion_confidence: null,
    emotion_probabilities: {},
    mar: null,
    pitch: null,
    yaw: null,
    roll: null,
    is_yawning: false,
    yawn_duration: 0,
    is_drowsy: false,
    is_fatigued: false,
    eye_drowsy: false,
    emotion_drowsy: false,
    pose_drowsy: false,
    pose_lean_duration: 0,
    pose: null,
    attention: null,
    gaze: {
      status: faceDetected ? (calibrated ? 'tracking' : 'uncalibrated') : 'face_missing',
      face_detected: faceDetected,
      calibrated,
      normalized_x: calibrated && faceDetected ? 0.5 : null,
      normalized_y: calibrated && faceDetected ? 0.5 : null,
      fps: 12,
      calibration_target: calibrating ? calibrationTarget(index) : null,
    },
    distraction_probability: null,
    distracted: false,
    distraction: {
      available: calibrated,
      probability: null,
      distracted: false,
      gaze_outside: false,
      gaze_deviation_seconds: 0,
      gaze_outside_ratio: 0,
      fixation_stagnation: false,
      head_pose_score: 0,
      attention_state: 'unknown',
    },
    phone_call_detected: false,
    phone_call_detection_available: true,
    phone_call_duration_seconds: 0,
  };
}

function calibrationFitPoints() {
  return Array.from({ length: 13 }, (_, index) => {
    const target = calibrationTarget(index + 1);
    return {
      index: index + 1,
      target_x: target.x,
      target_y: target.y,
      predicted_x: target.x + 0.01,
      predicted_y: target.y + 0.01,
    };
  });
}

test('开始驾驶时自动完成 GazeFollower 13 点校准并进入全屏视频', async ({ page }) => {
  test.setTimeout(90000);
  let calibrating = false;
  let calibrated = false;
  let targetIndex = 0;
  let framesOnTarget = 0;
  let faceDetected = true;
  let calibrationSampleRequests = 0;
  let finishRequests = 0;
  const observedTargets: number[] = [];

  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('/health')) {
      await route.fulfill({ json: { ok: true, ready: true, api_contract: 'gaze-distraction-v5' } });
    } else if (path.endsWith('/gaze/session/state')) {
      const currentResult = analysisResult(calibrating, calibrated, targetIndex, faceDetected);
      if (calibrating) {
        if (observedTargets[observedTargets.length - 1] !== targetIndex) {
          observedTargets.push(targetIndex);
        }
        framesOnTarget++;
        if (framesOnTarget === 2) {
          framesOnTarget = 0;
          targetIndex++;
          if (targetIndex > 12) calibrating = false;
        }
      }
      await route.fulfill({ json: { gaze: currentResult.gaze } });
    } else if (path.endsWith('/session/start')) {
      await route.fulfill({ json: { ok: true, ready: true } });
    } else if (path.endsWith('/gaze/session/stop')) {
      await route.fulfill({ json: { ok: true } });
    } else if (path.endsWith('/eyecue/start')) {
      await route.fulfill({ json: { ok: true, fps: 30, frame_count: 600, width: 960, height: 720 } });
    } else if (path.endsWith('/eyecue/predict')) {
      const request = route.request().postDataJSON() as { frame_indices: number[] };
      await route.fulfill({
        json: {
          probability: 0.2,
          start_frame: request.frame_indices[0],
          end_frame: request.frame_indices[request.frame_indices.length - 1],
        },
      });
    } else if (path.endsWith('/eyecue/stop')) {
      await route.fulfill({ json: { ok: true } });
    } else if (path.endsWith('/analyze')) {
      const currentResult = analysisResult(calibrating, calibrated, targetIndex, faceDetected);
      await route.fulfill({ json: currentResult });
    } else if (path.endsWith('/gaze/calibration/start')) {
      calibrating = true;
      calibrated = false;
      targetIndex = 0;
      framesOnTarget = 0;
      await route.fulfill({ json: { ok: true, target: calibrationTarget(targetIndex) } });
    } else if (path.endsWith('/gaze/calibration/finish')) {
      finishRequests++;
      calibrated = true;
      await route.fulfill({ json: { ok: true, mean_error: 0.04, points: calibrationFitPoints() } });
    } else if (path.endsWith('/gaze/calibration/cancel')) {
      calibrating = false;
      calibrated = false;
      await route.fulfill({ json: { ok: true } });
    } else if (path.endsWith('/gaze/calibration/sample')) {
      calibrationSampleRequests++;
      await route.fulfill({ status: 404 });
    } else {
      await route.fulfill({ json: { ok: true } });
    }
  });

  await page.goto('/');
  await expect(page.getByRole('button', { name: '开始视线校准' })).toHaveCount(0);
  await page.getByRole('button', { name: '开始驾驶' }).click();
  const target = page.locator('.gaze-target');
  await expect(target).toHaveAttribute('style', /left: 50%; top: 50%/);
  const calibrationDialog = page.getByRole('dialog', { name: 'GazeFollower 视线校准' });
  await expect(calibrationDialog).toContainText('无需点击');
  await expect(calibrationDialog.getByRole('button', { name: '记录校准点' })).toHaveCount(0);
  await expect(page.locator('.video-stage')).toHaveClass(/is-driving/, { timeout: 30000 });
  expect(observedTargets).toEqual(Array.from({ length: 13 }, (_, index) => index));
  expect(calibrationSampleRequests).toBe(0);
  expect(finishRequests).toBe(1);
  await expect(page.locator('#drive-video')).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.fullscreenElement !== null)).toBe(true);
  await expect(page.locator('.gaze-panel')).toContainText('校准完成');
  await expect(page.locator('.gaze-panel')).toContainText('正在预测落点坐标');

  faceDetected = false;
  await expect(page.locator('.gaze-panel')).toContainText('跟踪丢失');
  faceDetected = true;
  await expect(page.locator('.gaze-panel')).toContainText('正在预测');

  await page.keyboard.press('Escape');
  await expect.poll(() => page.evaluate(() => document.fullscreenElement === null)).toBe(true);
  await expect(page.getByRole('button', { name: '开始识别' })).toBeEnabled();
  await page.getByRole('button', { name: '开始识别' }).click();
  expect(await page.evaluate(() => (window as typeof window & { cameraRequests: number }).cameraRequests)).toBe(1);
  await page.getByRole('button', { name: '关闭摄像头' }).click();
});

test('旧版后端接口会阻止开始识别并明确提示重启', async ({ page }) => {
  let startRequests = 0;
  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('/health')) {
      await route.fulfill({ json: { ok: true, ready: true, api_contract: 'gaze-distraction-v3' } });
    } else if (path.endsWith('/session/start')) {
      startRequests++;
      await route.fulfill({ json: { ok: true, ready: true } });
    } else {
      await route.fulfill({ json: { ok: true } });
    }
  });
  await page.goto('/');
  await page.getByRole('button', { name: '开启摄像头' }).click();
  await page.getByRole('button', { name: '开始识别' }).click();
  await expect(page.locator('.toast')).toContainText('后端进程是旧版接口');
  expect(startRequests).toBe(0);
});
