import { createPortal } from 'react-dom';
import type { GazePrediction } from '../hooks/useGazePrediction';
import { Calibration } from './Calibration';
import GazeOverlay from './GazeOverlay';

export default function GazePanel({ gaze, driving = false }: { gaze: GazePrediction; driving?: boolean }) {
  const running = gaze.status === 'running';
  const point = gaze.frame.point;
  return <article className="panel gaze-panel">
    <div className="panel-heading"><h2>视线预测结果</h2><span className="model-tag">后端 GazeFollower</span></div>
    <p className="gaze-description">点击“开始驾驶”后自动全屏校准，完成后播放视频并进行分心评估。</p>
    <div className="gaze-kpis">
      <div><span>跟踪状态</span><strong>{!running ? (gaze.status === 'error' ? '运行失败' : '未运行') : !gaze.frame.faceDetected ? '跟踪丢失' : gaze.calibrated ? '正在预测' : '等待校准'}</strong></div>
      <div><span>落点坐标（CSS 像素）</span><strong>{point ? `${point.x.toFixed(0)}, ${point.y.toFixed(0)}${point.inViewport ? '' : ' · 区域外'}` : '—'}</strong></div>
      <div><span>归一化坐标</span><strong>{point ? `${point.normalizedX.toFixed(3)}, ${point.normalizedY.toFixed(3)}` : '—'}</strong></div>
      <div><span>后端预测 FPS</span><strong>{gaze.frame.fps.toFixed(1)}</strong></div>
    </div>
    <p className="gaze-message" role="status">{gaze.message}</p>
    {createPortal(<>
      {gaze.showPoint && !driving && running && !gaze.calibrating && <GazeOverlay point={point} />}
      {gaze.calibrating && <Calibration
        cancel={gaze.cancelCalibration} target={gaze.calibrationTarget} />}
    </>, document.body)}
  </article>;
}
