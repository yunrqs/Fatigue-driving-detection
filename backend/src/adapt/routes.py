"""Monitoring HTTP endpoints, including gaze calibration and distraction results."""
import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from ..app.monitoring.service import AnalysisSession
from ..app.monitoring.demo_video import get_browser_video
from ..config import model_catalog

router = APIRouter()
session = AnalysisSession()
MAX_FRAME_BYTES = 5 * 1024 * 1024
API_CONTRACT = "gaze-distraction-v5"


class EyeCuePredictionRequest(BaseModel):
    frame_indices: list[int]
    gaze_points: list[tuple[float, float]]



class ModelSelectionRequest(BaseModel):
    module: str = "emotion"
    file: str

@router.get("/api/health")
def health():
    return {"ok": True, "ready": session.ready, "api_contract": API_CONTRACT}


@router.get("/api/drive-demo-video", include_in_schema=False)
def drive_demo_video():
    try:
        video_path = get_browser_video()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FileResponse(video_path, media_type="video/mp4")


@router.post("/api/session/start")
def start_session():
    try:
        session.start()
        return {"ok": True, "ready": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"模型加载失败：{exc}") from exc


@router.post("/api/gaze/session/start")
def start_gaze_session():
    try:
        session.start_gaze()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"GazeFollower 启动失败：{exc}") from exc


@router.get("/api/gaze/session/state")
def gaze_session_state():
    try:
        return session.get_gaze_state() or {"gaze": None}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/api/gaze/session/stop")
def stop_gaze_session():
    try:
        session.stop_gaze_capture()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GazeFollower 摄像头停止失败：{exc}") from exc


@router.post("/api/session/reset")
def reset_session():
    try:
        session.reset()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"统计重置失败：{exc}") from exc


@router.post("/api/gaze/calibration/start")
def start_gaze_calibration():
    try:
        target = session.begin_gaze_calibration()
        return {"ok": True, "target": target}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"视线校准无法开始：{exc}") from exc


@router.post("/api/gaze/calibration/finish")
def finish_gaze_calibration():
    try:
        result = session.finish_gaze_calibration()
        return {"ok": True, **result}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"视线校准失败：{exc}") from exc


@router.post("/api/gaze/calibration/cancel")
def cancel_gaze_calibration():
    try:
        session.cancel_gaze_calibration()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"取消视线校准失败：{exc}") from exc


@router.post("/api/eyecue/start")
def start_eyecue():
    try:
        return {"ok": True, **session.start_eyecue()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"EyeCue 模型启动失败：{exc}") from exc


@router.post("/api/eyecue/stop")
def stop_eyecue():
    try:
        session.stop_eyecue()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"EyeCue 推理停止失败：{exc}") from exc


@router.post("/api/eyecue/predict")
def predict_eyecue(request: EyeCuePredictionRequest):
    try:
        return session.predict_eyecue(request.frame_indices, request.gaze_points)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"EyeCue 推理失败：{exc}") from exc


# 普通 def 接口由 FastAPI 放在线程池执行，模型计算不会阻塞健康检查。
@router.post("/api/analyze")
def analyze(
    frame: UploadFile | None = File(default=None),
    distraction_enabled: bool = Form(default=False),
):
    if frame is None:
        raise HTTPException(status_code=400, detail="请求中缺少 frame 图像")
    try:
        data = frame.file.read(MAX_FRAME_BYTES + 1)
    finally:
        frame.file.close()
    if not data:
        raise HTTPException(status_code=400, detail="上传的图像为空")
    if len(data) > MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="图像不能超过 5 MB")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise HTTPException(status_code=400, detail="无法解码摄像头帧") from exc
    if image is None:
        raise HTTPException(status_code=400, detail="无法解码摄像头帧")
    if not session.can_analyze:
        raise HTTPException(status_code=409, detail="请先启动 GazeFollower 或识别会话")
    try:
        return session.analyze(image, distraction_enabled=distraction_enabled)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"分析失败：{exc}") from exc


@router.get("/api/models")
def list_models():
    """列出 emotion 模块的当前模型与可选权重；dlib / openpose 不在此清单内。"""
    return model_catalog.emotion_catalog(session_active=session.ready)


@router.post("/api/models/selection")
def select_model(payload: ModelSelectionRequest):
    """保存选择，不即时重载；下次调用 /api/session/start 时生效。"""
    if payload.module != model_catalog.MODULE_NAME:
        raise HTTPException(status_code=400, detail="当前仅支持切换 emotion 模块的模型")
    try:
        current = model_catalog.set_selection(payload.file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "module": model_catalog.MODULE_NAME,
        "current": current,
        "session_active": session.ready,
        "applies": "next_start",
    }


