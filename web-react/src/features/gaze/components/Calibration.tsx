import type { GazeCalibrationTarget } from '../../monitoring/types';

export function Calibration({ cancel, target }: {
  cancel: () => void;
  target: GazeCalibrationTarget | null;
}) {
  return <div className="gaze-calibration" role="dialog" aria-modal="true" aria-label="GazeFollower 视线校准">
    <div className={`gaze-instructions${target && target.y > 0.65 ? ' at-top' : ' at-bottom'}`}>
      <strong>{target
        ? target.index === 0
          ? 'GazeFollower 原生校准 · 准备'
          : `GazeFollower 原生校准 · ${target.index}/${target.total}`
        : 'GazeFollower 正在拟合校准模型'}</strong>
        <span>{target ? '持续注视圆点，无需点击。' : '全部目标点已采样，正在拟合视线模型。'}</span>
      {target && <span className="gaze-target-progress">当前点采样 {target.progress}%</span>}
      <button onClick={cancel}>取消校准</button>
    </div>
    {target && <div
      className="gaze-target"
      role="img"
      aria-label={`注视校准目标 ${target.index}/${target.total}`}
      style={{ left: `${target.x * 100}%`, top: `${target.y * 100}%` }}
    />}
  </div>;
}
