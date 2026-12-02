import { useCallback, useEffect, useRef, useState } from 'react';
import * as api from '../../monitoring/api';
import type {
  BackendGazeResult,
  GazeCalibrationTarget,
} from '../../monitoring/types';
import type { GazeFrame } from '../types';

const emptyFrame: GazeFrame = { point: null, faceDetected: false, fps: 0 };
const CALIBRATION_TIMEOUT_MS = 58_000;

export function useGazePrediction(
  cameraOn: boolean,
  analyzing: boolean,
  nativeGazeSession = false,
) {
  const [status, setStatus] = useState<'idle' | 'running' | 'paused' | 'error'>('idle');
  const [frame, setFrame] = useState<GazeFrame>(emptyFrame);
  const [calibrated, setCalibrated] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const [calibrationTarget, setCalibrationTarget] = useState<GazeCalibrationTarget | null>(null);
  const [showPoint, setShowPoint] = useState(false);
  const [message, setMessage] = useState('开始驾驶后将自动校准视线并启用分心评估。');
  const calibrationActiveRef = useRef(false);
  const calibrationTargetSeenRef = useRef(false);
  const calibrationFinishStartedRef = useRef(false);
  const calibrationTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const active = analyzing || nativeGazeSession;
  const hasCamera = cameraOn || nativeGazeSession;

  function clearCalibrationTimeout() {
    if (calibrationTimeoutRef.current !== null) {
      clearTimeout(calibrationTimeoutRef.current);
      calibrationTimeoutRef.current = null;
    }
  }

  useEffect(() => {
    if (active && hasCamera) {
      setStatus('running');
      setMessage(calibrated
        ? 'GazeFollower 已校准，正在输出归一化落点。'
        : '请完成视线校准以启用分心评估。');
      return;
    }
    setStatus(hasCamera ? 'paused' : 'idle');
    setFrame(emptyFrame);
    setCalibrating(false);
    setCalibrationTarget(null);
    clearCalibrationTimeout();
    calibrationActiveRef.current = false;
    calibrationTargetSeenRef.current = false;
    calibrationFinishStartedRef.current = false;
  }, [active, hasCamera, calibrated]);

  const observe = useCallback((gaze: BackendGazeResult) => {
    const width = window.innerWidth;
    const height = window.innerHeight;
    const x = gaze.normalized_x;
    const y = gaze.normalized_y;
    const point = x != null && y != null
      ? {
        x: x * width, y: y * height,
        normalizedX: x, normalizedY: y,
        viewportWidth: width, viewportHeight: height,
        timestamp: Date.now(),
        inViewport: x >= 0 && y >= 0 && x < 1 && y < 1,
      }
      : null;
    setFrame({ point, faceDetected: gaze.face_detected, fps: gaze.fps });
    setCalibrated(gaze.calibrated);

    if (gaze.calibration_target) {
      if (calibrationActiveRef.current) calibrationTargetSeenRef.current = true;
      setCalibrationTarget(gaze.calibration_target);
    } else if (calibrationActiveRef.current && calibrationTargetSeenRef.current) {
      setCalibrationTarget(null);
      if (!calibrationFinishStartedRef.current) {
        calibrationFinishStartedRef.current = true;
        setMessage('全部校准点已自动采样，正在拟合 GazeFollower 模型。');
        void api.finishGazeCalibration().then(() => {
          clearCalibrationTimeout();
          calibrationActiveRef.current = false;
          setCalibrating(false);
          setCalibrated(true);
          setMessage('GazeFollower 校准完成，正在启动驾驶视频分析。');
        }).catch((error: unknown) => {
          clearCalibrationTimeout();
          calibrationActiveRef.current = false;
          setCalibrating(false);
          setMessage(error instanceof Error ? error.message : 'GazeFollower 校准拟合失败，请重新校准。');
        });
      }
    } else if (gaze.calibrated || !calibrationActiveRef.current) {
      setCalibrationTarget(null);
    }

    if (!calibrationFinishStartedRef.current || calibrationActiveRef.current) {
      if (gaze.status === 'face_missing') setMessage('未检测到可追踪的人脸，请正对摄像头。');
      else if (calibrationActiveRef.current && calibrationFinishStartedRef.current) {
        setMessage('全部校准点已自动采样，正在拟合 GazeFollower 模型。');
      } else if (calibrationActiveRef.current && gaze.calibration_target) {
        setMessage(`请持续注视校准点 ${gaze.calibration_target.index}/${gaze.calibration_target.total}，无需点击。`);
      } else if (gaze.status === 'uncalibrated' && !calibrationActiveRef.current) {
        setMessage('GazeFollower 已运行；请完成视线校准。');
      } else if (gaze.status === 'tracking') {
        setMessage(gaze.calibrated
          ? 'GazeFollower 校准完成，正在后端追踪并输出归一化落点。'
          : 'GazeFollower 正在后端追踪并输出归一化落点。');
      }
    }
  }, []);

  async function beginCalibration(): Promise<boolean> {
    try {
      const { target } = await api.beginGazeCalibration();
      clearCalibrationTimeout();
      calibrationActiveRef.current = true;
      calibrationTargetSeenRef.current = false;
      calibrationFinishStartedRef.current = false;
      setCalibrated(false);
      setCalibrating(true);
      setCalibrationTarget(target);
      setMessage('注视圆点即可，GazeFollower 会自动采样，无需点击。');
      calibrationTimeoutRef.current = setTimeout(() => {
        calibrationTimeoutRef.current = null;
        if (!calibrationActiveRef.current) return;
        calibrationActiveRef.current = false;
        calibrationTargetSeenRef.current = false;
        calibrationFinishStartedRef.current = false;
        setCalibrated(false);
        setCalibrating(false);
        setCalibrationTarget(null);
        setMessage('视线校准超过 58 秒，已自动取消，请检查光线和摄像头后重试。');
        void api.cancelGazeCalibration().catch((error: unknown) => {
          setMessage(`校准超时且取消失败：${error instanceof Error ? error.message : '未知错误'}`);
        });
      }, CALIBRATION_TIMEOUT_MS);
      return true;
    } catch (error) {
      setMessage(error instanceof Error ? error.message : '无法开始视线校准');
      return false;
    }
  }

  async function cancelCalibration() {
    clearCalibrationTimeout();
    try {
      await api.cancelGazeCalibration();
      calibrationActiveRef.current = false;
      calibrationTargetSeenRef.current = false;
      calibrationFinishStartedRef.current = false;
      setCalibrated(false);
      setCalibrating(false);
      setCalibrationTarget(null);
      setFrame(emptyFrame);
      setMessage('校准已取消，请重新校准。');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : '取消视线校准失败');
    }
  }

  return {
    status, frame, calibrated, calibrating, calibrationTarget, message,
    showPoint, setShowPoint, beginCalibration, cancelCalibration,
    observe,
  };
}

export type GazePrediction = ReturnType<typeof useGazePrediction>;
