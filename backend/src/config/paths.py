"""Filesystem resources resolved independently of the working directory."""
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "util" / "data"
MODELS_ROOT = BACKEND_ROOT / "models"
OUTPUTS_ROOT = BACKEND_ROOT / "outputs"
EMOTION_MODELS = MODELS_ROOT / "emotion"
# 线上情绪模型：ResEmoteNet FER2013 权重（来源 fuxian2/Models/fer2013_model.pth）。
# 旧自训 CNN 权重 fer2013_best_model.pth 仍保留，改回此行即可回退。
DEFAULT_EMOTION_MODEL = EMOTION_MODELS / "resemotenet_fer2013.pth"
DLIB_MODELS = MODELS_ROOT / "dlib"
DEFAULT_FACE_PREDICTOR = DLIB_MODELS / "shape_predictor_68_face_landmarks.dat"
OPENPOSE_MODELS = MODELS_ROOT / "openpose"
DEFAULT_BODY_POSE_MODEL = OPENPOSE_MODELS / "body_pose_model.pth"
FER2013_ROOT = DATA_ROOT / "raw" / "fer2013"
DIST = PROJECT_ROOT / "web-react" / "dist"
