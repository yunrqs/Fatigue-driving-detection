"""线上情绪识别业务层。

本模块只负责「人脸 ROI -> 推理 -> 结果平滑 -> 绘制」。网络结构、输入前处理、
训练标签重映射与权重格式判别全部在 :mod:`adapters.py`（模型层）里；
换模型只需切换 ``model_path``，业务代码无需改动。
"""
from backend.src.config.model_catalog import resolve_emotion_model
# re-export：兼容既有脚本 ``from use_model import ImprovedEmotionCNN`` 等导入。
from .adapters import (  # noqa: F401
    EMOTIONS, RESEMOTE_TO_FER, ImprovedEmotionCNN, ResEmoteNet, build_adapter,
)
import cv2
import torch
from collections import Counter, deque
import time


class EmotionRecognizer:
    """线上情绪识别器（业务层）。

    ``build_adapter`` 按 checkpoint 结构自动选择适配器：ResEmoteNet FER2013
    权重走 ``resemotenet``，旧自训权重走 ``cnn``。``backend`` 保留为适配器名，
    供演示脚本与诊断输出使用，不参与任何业务分支。
    """

    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.emotions = EMOTIONS

        # 未显式指定时跟随前端当前选择，保证离线入口与线上会话使用同一权重。
        model_path = str(resolve_emotion_model(model_path))
        self.model = build_adapter(model_path, self.device)
        self.backend = self.model.name
        print(f"✓ 模型加载成功: {model_path} ({self.backend})")

        self.history = deque(maxlen=10)  # 平滑结果

        # 颜色映射
        self.colors = {
            'angry': (0, 0, 255),
            'disgust': (0, 255, 255),
            'fear': (255, 0, 255),
            'happy': (0, 255, 0),
            'sad': (255, 0, 0),
            'surprise': (255, 255, 0),
            'neutral': (200, 200, 200)
        }

    def preprocess_face(self, face_img):
        """兼容旧调用：前处理委托给当前模型适配器。"""
        return self.model.preprocess(face_img)

    def predict(self, face_img):
        """预测情绪，返回 (平滑后情绪, 置信度, 七类概率字典)。"""
        if face_img is None or face_img.size == 0:
            return None, None, None

        # 适配器已把 logits 重排为项目统一的 FER-2013 顺序。
        logits = self.model.infer(face_img)
        probabilities = torch.softmax(logits, dim=0)
        predicted_idx = torch.argmax(probabilities).item()

        emotion = self.emotions[predicted_idx]
        confidence = probabilities[predicted_idx].item()

        # 获取所有情绪的概率
        all_probs = {self.emotions[i]: probabilities[i].item()
                     for i in range(len(self.emotions))}

        # 历史平滑
        self.history.append(emotion)
        smooth_emotion = Counter(self.history).most_common(1)[0][0]

        return smooth_emotion, confidence, all_probs

    def draw_results(self, frame, face_rect, emotion, confidence):
        """在图像上绘制结果"""
        x, y, w, h = face_rect
        color = self.colors.get(emotion, (255, 255, 255))

        # 绘制人脸框
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # 显示情绪和置信度
        text = f"{emotion.upper()} ({confidence * 100:.1f}%)"
        label_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        # 绘制背景框
        cv2.rectangle(frame, (x, y - label_size[1] - 10), (x + label_size[0], y), color, -1)
        cv2.putText(frame, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        return frame


def main():
    print("=" * 60)
    print("FER2013情绪识别系统")
    print("=" * 60)

    # 初始化识别器
    recognizer = EmotionRecognizer()

    # 初始化人脸检测器
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    # 打开摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n✓ 摄像头启动成功")
    print("\n情绪类别: angry, disgust, fear, happy, sad, surprise, neutral")
    print("\n按键控制:")
    print("  q - 退出")
    print("  s - 截图")
    print("  d - 显示详细概率")
    print("=" * 60)

    # 统计
    stats = {emotion: 0 for emotion in recognizer.emotions}
    frame_count = 0
    last_time = time.time()
    fps_counter = deque(maxlen=30)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        # 对每个人脸进行情绪识别
        for (x, y, w, h) in faces:
            face_roi = frame[y:y + h, x:x + w]
            emotion, confidence, all_probs = recognizer.predict(face_roi)

            if emotion:
                # 更新统计
                stats[emotion] += 1

                # 绘制结果
                frame = recognizer.draw_results(frame, (x, y, w, h), emotion, confidence)

        # 计算FPS
        current_time = time.time()
        fps = 1 / (current_time - last_time) if current_time != last_time else 0
        last_time = current_time
        fps_counter.append(fps)
        avg_fps = sum(fps_counter) / len(fps_counter)

        # 显示FPS和统计
        frame_count += 1
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # 显示实时统计
        y_offset = frame.shape[0] - 80
        cv2.putText(frame, "Statistics:", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        top_emotions = sorted(stats.items(), key=lambda x: x[1], reverse=True)[:3]
        for i, (emotion, count) in enumerate(top_emotions):
            color = recognizer.colors.get(emotion, (255, 255, 255))
            cv2.putText(frame, f"{emotion}: {count}", (10, y_offset + 20 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # 显示图像
        cv2.imshow('Emotion Recognition System', frame)

        # 按键处理
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"emotion_screenshot_{timestamp}.png"
            cv2.imwrite(filename, frame)
            print(f"✓ 截图保存: {filename}")
        elif key == ord('d') and len(faces) > 0:
            print(f"\n详细概率 (帧 {frame_count}):")
            for emotion, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
                bar = "█" * int(prob * 50)
                print(f"  {emotion:10}: {prob * 100:5.1f}% {bar}")

    # 清理
    cap.release()
    cv2.destroyAllWindows()

    # 最终统计
    print("\n" + "=" * 60)
    print("最终统计")
    print("=" * 60)
    total = sum(stats.values())
    for emotion, count in stats.items():
        percentage = (count / total * 100) if total > 0 else 0
        bar = "█" * int(percentage / 2)
        print(f"  {emotion:10}: {count:5} ({percentage:5.1f}%) {bar}")
    print("=" * 60)


if __name__ == "__main__":
    main()
