import type {
  AnalysisResult, EmotionModelCatalog, HealthResponse, ModelSelectionResult,
} from './types';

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

export async function resetSession(): Promise<void> {
  await request('/api/session/reset', { method: 'POST' });
}

export async function analyzeFrame(frame: Blob): Promise<AnalysisResult> {
  const form = new FormData();
  form.append('frame', frame, 'frame.jpg');
  // FormData 的 Content-Type 由浏览器设置，不能手动省略 boundary。
  const response = await request('/api/analyze', { method: 'POST', body: form });
  return response.json();
}

/** 列出 emotion 模块的当前模型与 backend/models/emotion/ 下的可选权重。 */
export async function getModelCatalog(): Promise<EmotionModelCatalog> {
  // 不走通用 request()：接口不可用时必须区分「请求失败」与「目录为空」，
  // 否则弹窗会把后端未启动/旧版本误报成「找不到权重文件」。
  let response: Response;
  try {
    response = await fetch('/api/models');
  } catch {
    throw new Error('无法连接后端服务（/api/models）。请启动后端后点「重试」。');
  }
  if (!response.ok) {
    throw new Error(`无法读取模型清单（HTTP ${response.status}）。请确认后端已启动；若刚更新过后端代码，请重启后端服务后点「重试」。`);
  }
  return response.json();
}

/** 保存模型选择；不即时重载，下次调用 startSession 时生效。 */
export async function selectEmotionModel(file: string): Promise<ModelSelectionResult> {
  const response = await request('/api/models/selection', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ module: 'emotion', file }),
  });
  return response.json();
}
