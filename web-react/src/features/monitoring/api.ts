import type {
  AnalysisResult,
  BackendGazeResult,
  EyeCuePrediction,
  EyeCuePredictionRequest,
  EyeCueSessionInfo,
  GazeCalibrationFit,
  GazeCalibrationTarget,
  HealthResponse,
} from './types';

export const API_CONTRACT = 'gaze-distraction-v5';
export const BACKEND_VERSION_ERROR =
  '后端进程是旧版接口。请关闭旧后端终端，再重新运行 start.cmd。';

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object';
}

export function isBackendCompatible(health: HealthResponse): boolean {
  return health.ok && health.api_contract === API_CONTRACT;
}

// 所有 HTTP 请求集中在这里；组件只关心结果，不必重复处理状态码。
async function request(path: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `请求失败（HTTP ${response.status}）`;
    try {
      const body = await response.json();
      if (typeof body.detail === 'string') message = body.detail;
      else if (typeof body.error === 'string') message = body.error;
    } catch {
      // 代理错误可能返回 HTML，此时保留上面的 HTTP 状态提示。
    }
    throw new Error(message);
  }
  return response;
}

export async function checkHealth(): Promise<HealthResponse> {
  const response = await request('/api/health');
  return response.json();
}

export async function startSession(): Promise<void> {
  await request('/api/session/start', { method: 'POST' });
}

export async function startGazeSession(): Promise<void> {
  await request('/api/gaze/session/start', { method: 'POST' });
}

export async function getGazeSessionState(): Promise<{ gaze: BackendGazeResult | null }> {
  const response = await request('/api/gaze/session/state');
  return response.json();
}

export async function stopGazeSession(): Promise<void> {
  await request('/api/gaze/session/stop', { method: 'POST' });
}

export async function resetSession(): Promise<void> {
  await request('/api/session/reset', { method: 'POST' });
}

export async function analyzeFrame(frame: Blob, distractionEnabled = false): Promise<AnalysisResult> {
  const form = new FormData();
  form.append('frame', frame, 'frame.jpg');
  form.append('distraction_enabled', String(distractionEnabled));
  // FormData 的 Content-Type 由浏览器设置，不能手动省略 boundary。
  const response = await request('/api/analyze', { method: 'POST', body: form });
  const rawPayload = await response.json();
  const payload: unknown = rawPayload;
  const gaze = isRecord(payload) ? payload.gaze : null;
  const validGaze = isRecord(gaze)
    && typeof gaze.status === 'string'
    && typeof gaze.face_detected === 'boolean'
    && typeof gaze.calibrated === 'boolean'
    && (typeof gaze.normalized_x === 'number' || gaze.normalized_x === null)
    && (typeof gaze.normalized_y === 'number' || gaze.normalized_y === null)
    && typeof gaze.fps === 'number'
    && (gaze.calibration_target === null
      || (isRecord(gaze.calibration_target)
        && typeof gaze.calibration_target.x === 'number'
        && typeof gaze.calibration_target.y === 'number'
        && typeof gaze.calibration_target.index === 'number'
        && typeof gaze.calibration_target.total === 'number'
        && typeof gaze.calibration_target.progress === 'number'));
  const validPhoneCall = isRecord(payload)
    && typeof payload.phone_call_detection_available === 'boolean'
    && typeof payload.phone_call_detected === 'boolean'
    && typeof payload.phone_call_duration_seconds === 'number';
  if (!validGaze || !validPhoneCall) {
    throw new Error(BACKEND_VERSION_ERROR);
  }
  return rawPayload as AnalysisResult;
}

export async function beginGazeCalibration(): Promise<{ target: GazeCalibrationTarget }> {
  const response = await request('/api/gaze/calibration/start', { method: 'POST' });
  return response.json();
}

export async function finishGazeCalibration(): Promise<GazeCalibrationFit> {
  const response = await request('/api/gaze/calibration/finish', { method: 'POST' });
  return response.json();
}

export async function cancelGazeCalibration(): Promise<void> {
  await request('/api/gaze/calibration/cancel', { method: 'POST' });
}

export async function startEyeCueSession(): Promise<EyeCueSessionInfo> {
  const response = await request('/api/eyecue/start', { method: 'POST' });
  return response.json();
}

export async function stopEyeCueSession(): Promise<void> {
  await request('/api/eyecue/stop', { method: 'POST' });
}

export async function predictEyeCueWindow(window: EyeCuePredictionRequest): Promise<EyeCuePrediction> {
  const response = await request('/api/eyecue/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(window),
  });
  return response.json();
}
