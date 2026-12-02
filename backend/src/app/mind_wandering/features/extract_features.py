"""Extract blink and emotion features before each attention probe.

离线特征必须与线上推理使用同一个情绪权重：未显式传 ``--emotion-model`` 时
跟随界面当前选择（``model_selection.json``），避免 ``prob_*`` 分布漂移导致
走神分类器静默降精度。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd

from backend.src.app.mind_wandering.config import EMOTIONS
from backend.src.app.mind_wandering.features.aggregation import aggregate_window
from backend.src.config import model_catalog
from backend.src.config.paths import DATA_ROOT


def _load_detectors(emotion_model: Path):
    from backend.src.app.blink_detection.blink_detector import BlinkDetector
    from backend.src.app.blink_detection.config import BlinkConfig
    from backend.src.app.emotion.use_model import EmotionRecognizer

    return BlinkDetector(BlinkConfig(mode="robust")), EmotionRecognizer(str(emotion_model))


def extract_probe(video_path: Path, probe_sec: float, window_sec: float, sample_fps: float, emotion_model: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_sec = max(0.0, probe_sec - window_sec)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    stride = max(1, round(native_fps / sample_fps))
    detector, emotion = _load_detectors(emotion_model)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    rows, decoded = [], 0
    try:
        while cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 < probe_sec:
            ok, frame = cap.read()
            if not ok:
                break
            decoded += 1
            if (decoded - 1) % stride:
                continue
            blink = detector.process_frame(frame)
            row = {"face_detected": blink.face_detected, "ear": blink.ear, "blink": blink.blink_detected}
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5)
            if len(faces):
                x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
                label, _, probabilities = emotion.predict(frame[y:y+h, x:x+w])
                row["emotion"] = label
                for name in EMOTIONS:
                    row[f"prob_{name}"] = probabilities.get(name) if probabilities else None
            rows.append(row)
    finally:
        cap.release()
        detector.close()
    return aggregate_window(rows, window_sec)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract paper-compatible features from probe windows")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "processed" / "features.csv")
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--emotion-model", type=Path, default=None,
                        help="显式指定情绪权重；不传则跟随前端当前选择（model_selection.json）")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    # 未显式指定时跟随当前选择，保证离线特征与线上会话使用同一权重。
    emotion_model = model_catalog.resolve_emotion_model(args.emotion_model)
    if not emotion_model.is_file():
        parser.error(f"情绪模型不存在：{emotion_model}")
    print(f"情绪模型：{emotion_model}")
    manifest = pd.read_csv(args.manifest)
    records = []
    for index, probe in manifest.iterrows():
        features = extract_probe(Path(probe.video_path), float(probe.probe_time_sec), args.window_sec, args.sample_fps, emotion_model)
        records.append({**probe.to_dict(), "window_sec": args.window_sec, **features})
        print(f"[{index + 1}/{len(manifest)}] {probe.subject_id} @ {probe.probe_time_sec}s")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"Wrote {len(records)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
