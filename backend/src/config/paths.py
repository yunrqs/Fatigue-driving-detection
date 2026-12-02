"""Filesystem resources resolved independently of the working directory."""
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data"
MODELS_ROOT = BACKEND_ROOT / "models"
OUTPUTS_ROOT = BACKEND_ROOT / "outputs"
EMOTION_MODELS = MODELS_ROOT / "emotion"
DEFAULT_EMOTION_MODEL = EMOTION_MODELS / "fer2013_best_model.pth"
DLIB_MODELS = MODELS_ROOT / "dlib"
DEFAULT_FACE_PREDICTOR = DLIB_MODELS / "shape_predictor_68_face_landmarks.dat"
OPENPOSE_MODELS = MODELS_ROOT / "openpose"
DEFAULT_BODY_POSE_MODEL = OPENPOSE_MODELS / "body_pose_model.pth"
GAZE_FOLLOWER_ROOT = PROJECT_ROOT / "driver-gaze-demo" / "GazeFollower"
GAZE_FOLLOWER_MODEL = GAZE_FOLLOWER_ROOT / "gazefollower" / "res" / "model_weights" / "base.mnn"
GAZE_FOLLOWER_FACE_MODEL = GAZE_FOLLOWER_ROOT / "gazefollower" / "res" / "model_weights" / "face_landmarker.task"
DEFAULT_DRIVE_VIDEO = (
    PROJECT_ROOT.parent
    / "eyecue.code"
    / "driving_continuous_groups"
    / "TrafficGaze_12_432-831.mp4"
)
EYECUE_ROOT = PROJECT_ROOT.parent / "eyecue.code" / "EyeCue-main"
EYECUE_PYTHON = EYECUE_ROOT / ".venv312" / "Scripts" / "python.exe"
EYECUE_LIVE_SCRIPT = EYECUE_ROOT / "live_assess.py"
EYECUE_CHECKPOINT = EYECUE_ROOT / "checkpoints" / "best_model.pth"
FER2013_ROOT = DATA_ROOT / "raw" / "fer2013"
DIST = PROJECT_ROOT / "web-react" / "dist"
