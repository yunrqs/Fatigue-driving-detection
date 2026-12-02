import { useEffect, useState } from 'react';
import type { EmotionModelCatalog } from '../types';

interface Props {
  catalog: EmotionModelCatalog;
  busy: boolean;
  error: string;
  notice: string;
  /** 清单接口请求失败（含后端为旧版本返回 404），与「目录里没有权重」是两回事。 */
  loadFailed: boolean;
  onSave: (file: string) => void;
  onRetry: () => void;
  onClose: () => void;
}

// 只展示 emotion 一个模块：一行模块名 + 当前模型 + 下拉框。
// 选择不即时热加载，保存后由服务端在下次「开始分析」时切换。
export default function ModelSwitchModal({ catalog, busy, error, notice, loadFailed, onSave, onRetry, onClose }: Props) {
  const [selected, setSelected] = useState(catalog.current);

  useEffect(() => { setSelected(catalog.current); }, [catalog.current]);
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  return (
    <div className="trip-modal-backdrop model-modal-backdrop" role="dialog" aria-modal="true"
      aria-label="模型切换"
      onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <div className="trip-modal model-modal">
        <div className="trip-modal-head">
          <div>
            <h2>模型切换</h2>
            <p>emotion 模块 · 权重位于 backend/models/emotion/</p>
          </div>
          <button type="button" className="trip-close" onClick={onClose} aria-label="关闭">×</button>
        </div>

        <div className="model-row">
          <span className="model-module-name">emotion</span>
          <span className="model-current">当前：<b>{catalog.current || '—'}</b></span>
          <label className="model-select-label" htmlFor="emotion-model-select">选择模型</label>
          <select id="emotion-model-select" className="model-select" value={selected}
            aria-label="emotion 模型" disabled={busy || loadFailed || catalog.options.length === 0}
            onChange={(event) => setSelected(event.target.value)}>
            {catalog.options.map((option) => (
              <option key={option.file} value={option.file} disabled={!option.available}>
                {option.file}（{option.size_label}）{option.available ? '' : ' · 不可用'}
              </option>
            ))}
          </select>
        </div>

        {busy && catalog.options.length === 0 ? (
          <p className="model-empty">正在读取模型清单…</p>
        ) : loadFailed ? (
          <div className="model-load-failed">
            <p className="model-empty">模型清单读取失败，并非没有权重文件。请确认后端服务已启动，且版本与当前前端一致（改动后端代码后需重启后端）。</p>
            <button type="button" className="model-cancel" onClick={onRetry} disabled={busy}>重试</button>
          </div>
        ) : catalog.options.length === 0 && (
          <p className="model-empty">未找到可用权重，请将 .pth / .pt 文件放入 backend/models/emotion/。</p>
        )}
        <p className="model-hint">选择将在下次点击「开始分析」时生效，不会中断当前分析。</p>
        {catalog.session_active && (
          <p className="model-hint warn">当前正在分析，需停止并重新开始分析后生效。</p>
        )}
        {error && <p className="model-error" role="alert">{error}</p>}
        {notice && <p className="model-notice" role="status">{notice}</p>}

        <div className="model-actions">
          <button type="button" className="model-cancel" onClick={onClose}>关闭</button>
          <button type="button" className="trip-confirm" disabled={busy || loadFailed || !selected || catalog.options.length === 0}
            onClick={() => onSave(selected)}>
            {busy ? '处理中…' : '保存选择'}
          </button>
        </div>
      </div>
    </div>
  );
}
