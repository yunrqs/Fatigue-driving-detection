import type { Page } from '@playwright/test';
import { expect, test } from './fixtures';

// 模型切换是纯前端交互 + 两个 HTTP 接口，浏览器测试用固定响应，
// 不加载任何真实权重。后端目录扫描与路径安全由 backend/tests 覆盖。
const catalog = {
  module: 'emotion',
  current: 'resemotenet_fer2013.pth',
  default: 'resemotenet_fer2013.pth',
  options: [
    { file: 'fer2013_best_model.pth', size: 31_000_000, size_label: '29.6 MB', available: true },
    { file: 'resemotenet_fer2013.pth', size: 321_000_000, size_label: '306.1 MB', available: true },
    { file: 'broken.pth', size: 100, size_label: '0.1 KB', available: false },
  ],
  session_active: false,
  applies: 'next_start',
};

type Posted = { module: string; file: string };

function routeModelApi(page: Page, options: {
  payload?: typeof catalog;
  selectionStatus?: number;
  selectionBody?: unknown;
  posted?: Posted[];
}) {
  const { payload = catalog, selectionStatus = 200, posted = [] } = options;
  const selectionBody = options.selectionBody ?? null;
  return page.route('**/api/**', async (route) => {
    const request = route.request();
    const url = request.url();
    if (url.endsWith('/api/models') && request.method() === 'GET') {
      await route.fulfill({ json: payload });
      return;
    }
    if (url.endsWith('/api/models/selection') && request.method() === 'POST') {
      const body = JSON.parse(request.postData() || '{}') as Posted;
      posted.push(body);
      await route.fulfill({
        status: selectionStatus,
        json: selectionBody ?? {
          ok: true, module: 'emotion', current: body.file,
          session_active: payload.session_active, applies: 'next_start',
        },
      });
      return;
    }
    await route.fulfill({ json: { ok: true, ready: true } });
  });
}

test('高级选项中切换 emotion 模型：列出权重、下拉选择、保存后提示下次生效', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const posted: Posted[] = [];
  await routeModelApi(page, { posted });
  await page.goto('/');

  // 模型切换按钮只在高级选项展开后出现。
  await expect(page.getByRole('button', { name: '模型切换' })).toHaveCount(0);
  await page.getByRole('switch', { name: '高级选项' }).click();
  await expect(page.getByRole('button', { name: '模型切换' })).toBeVisible();
  await page.getByRole('button', { name: '模型切换' }).click();

  const dialog = page.getByRole('dialog', { name: '模型切换' });
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText('emotion 模块');
  await expect(dialog).toContainText('当前：resemotenet_fer2013.pth');
  await expect(dialog).toContainText('选择将在下次点击「开始分析」时生效');

  const select = dialog.getByRole('combobox', { name: 'emotion 模型' });
  await expect(select).toHaveValue('resemotenet_fer2013.pth');
  await expect(select.locator('option[value="broken.pth"]')).toBeDisabled();
  await select.selectOption('fer2013_best_model.pth');
  await expect(select).toHaveValue('fer2013_best_model.pth');

  await dialog.getByRole('button', { name: '保存选择' }).click();
  await expect(dialog.getByRole('status')).toContainText('下次开始分析时生效');
  await expect(dialog).toContainText('当前：fer2013_best_model.pth');
  expect(posted).toEqual([{ module: 'emotion', file: 'fer2013_best_model.pth' }]);

  // ESC 关闭弹窗，且没有产生未捕获异常。
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('模型清单接口不可用时提示后端问题而非误报无权重，重试后可恢复', async ({ page }) => {
  let modelRequests = 0;
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    if (request.url().endsWith('/api/models') && request.method() === 'GET') {
      modelRequests++;
      // 首次模拟旧版本后端：只响应 /api/health，/api/models 返回 404。
      if (modelRequests === 1) {
        await route.fulfill({ status: 404, json: { detail: 'Not Found' } });
      } else {
        await route.fulfill({ json: catalog });
      }
      return;
    }
    await route.fulfill({ json: { ok: true, ready: true } });
  });
  await page.goto('/');
  await page.getByRole('switch', { name: '高级选项' }).click();
  await page.getByRole('button', { name: '模型切换' }).click();

  const dialog = page.getByRole('dialog', { name: '模型切换' });
  await expect(dialog.getByRole('alert')).toContainText('无法读取模型清单');
  await expect(dialog.getByRole('alert')).toContainText('HTTP 404');
  await expect(dialog).not.toContainText('未找到可用权重');
  await expect(dialog).toContainText('并非没有权重文件');
  await expect(dialog.getByRole('combobox', { name: 'emotion 模型' })).toBeDisabled();
  await expect(dialog.getByRole('button', { name: '保存选择' })).toBeDisabled();

  await dialog.getByRole('button', { name: '重试' }).click();
  await expect(dialog.getByRole('combobox', { name: 'emotion 模型' })).toHaveValue('resemotenet_fer2013.pth');
  await expect(dialog.getByRole('button', { name: '保存选择' })).toBeEnabled();
  await expect(dialog.getByRole('alert')).toHaveCount(0);
  expect(modelRequests).toBe(2);
});

test('模型切换弹窗：分析中提示需停止、保存失败显示后端错误、遮罩可关闭', async ({ page }) => {
  const active = { ...catalog, session_active: true };
  await routeModelApi(page, {
    payload: active,
    selectionStatus: 400,
    selectionBody: { detail: '模型文件不存在：missing.pth' },
  });
  await page.goto('/');
  await page.getByRole('switch', { name: '高级选项' }).click();
  await page.getByRole('button', { name: '模型切换' }).click();

  const dialog = page.getByRole('dialog', { name: '模型切换' });
  await expect(dialog).toContainText('当前正在分析，需停止并重新开始分析后生效');
  await expect(dialog.getByRole('combobox', { name: 'emotion 模型' })).toHaveValue('resemotenet_fer2013.pth');

  await dialog.getByRole('button', { name: '保存选择' }).click();
  await expect(dialog.getByRole('alert')).toContainText('模型文件不存在');
  await expect(dialog.getByRole('alert')).not.toContainText('请求失败');

  // 点击遮罩空白处关闭（弹窗内部点击不应关闭）。
  await page.mouse.click(4, 4);
  await expect(dialog).toHaveCount(0);
});
