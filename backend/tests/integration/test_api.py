"""测试 HTTP 契约与错误处理，不加载大型模型、不访问摄像头。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.src.adapt import routes as main
from backend.src.adapt.app import app
from backend.src.config.paths import DIST


class FakeSession:
    def __init__(self):
        self.ready = False
        self.count = 0
        self.gaze_state = None
        self.distraction_enabled = None

    @property
    def can_analyze(self):
        return self.ready

    def begin_gaze_calibration(self):
        return {"x": 0.5, "y": 0.5, "index": 0, "total": 13, "progress": 0}

    def start_gaze(self):
        self.gaze_state = {"status": "uncalibrated"}

    def get_gaze_state(self):
        return {"gaze": self.gaze_state} if self.gaze_state else None

    def stop_gaze_capture(self, cancel_calibration=False):
        self.gaze_state = None

    def start(self):
        self.ready = True

    def reset(self):
        self.count = 0

    def analyze(self, frame, distraction_enabled=False):
        self.count += 1
        self.distraction_enabled = distraction_enabled
        return {"frame_width": frame.shape[1], "frame_height": frame.shape[0], "blink_count": self.count}

    def finish_gaze_calibration(self):
        return {
            "mean_error": 0.04,
            "points": [{
                "index": 1,
                "target_x": 0.5,
                "target_y": 0.5,
                "predicted_x": 0.49,
                "predicted_y": 0.51,
            }],
        }

    def close(self):
        self.ready = False


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.patch = patch.object(main, "session", self.session)
        self.patch.start()
        self.client = TestClient(app)
        _, encoded = cv2.imencode('.jpg', np.zeros((48, 64, 3), dtype=np.uint8))
        self.jpeg = encoded.tobytes()

    def tearDown(self):
        self.client.close()
        self.patch.stop()

    def upload(self, data):
        return self.client.post('/api/analyze', files={"frame": ("frame.jpg", data, "image/jpeg")})

    def test_start_analyze_reset(self):
        self.assertEqual(self.client.get('/api/health').json(), {
            "ok": True, "ready": False, "api_contract": "gaze-distraction-v5",
        })
        self.assertEqual(self.upload(self.jpeg).status_code, 409)
        self.assertEqual(self.client.post('/api/session/start').status_code, 200)
        result = self.upload(self.jpeg)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {"frame_width": 64, "frame_height": 48, "blink_count": 1})
        self.assertFalse(self.session.distraction_enabled)
        self.assertEqual(self.client.post('/api/session/reset').status_code, 200)
        self.assertEqual(self.session.count, 0)

    def test_distraction_assessment_can_be_enabled_for_drive_video(self):
        self.client.post('/api/session/start')
        result = self.client.post(
            '/api/analyze',
            data={"distraction_enabled": "true"},
            files={"frame": ("frame.jpg", self.jpeg, "image/jpeg")},
        )

        self.assertEqual(result.status_code, 200)
        self.assertTrue(self.session.distraction_enabled)

    def test_default_drive_video_is_served_and_missing_asset_is_reported(self):
        with TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "TrafficGaze_12_432-831.mp4"
            video_path.write_bytes(b"test-video")
            with patch.object(main, "get_browser_video", return_value=video_path):
                response = self.client.get('/api/drive-demo-video')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "video/mp4")
            self.assertEqual(response.content, b"test-video")

        with patch.object(main, "get_browser_video", side_effect=FileNotFoundError("missing")):
            response = self.client.get('/api/drive-demo-video')
        self.assertEqual(response.status_code, 404)

    def test_reject_invalid_uploads(self):
        self.assertEqual(self.client.post('/api/analyze').status_code, 400)
        for data in [b'', b'not an image']:
            self.assertEqual(self.upload(data).status_code, 400)
        self.assertEqual(self.upload(b'x' * (main.MAX_FRAME_BYTES + 1)).status_code, 413)

    def test_model_failure_is_readable(self):
        with patch.object(self.session, 'start', side_effect=RuntimeError('模型文件不存在')):
            response = self.client.post('/api/session/start')
        self.assertEqual(response.status_code, 500)
        self.assertIn('模型文件不存在', response.json()['detail'])

    def test_calibration_uses_backend_targets_and_returns_native_fit_points(self):
        response = self.client.post('/api/gaze/calibration/start')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "ok": True,
            "target": {"x": 0.5, "y": 0.5, "index": 0, "total": 13, "progress": 0},
        })

    def test_native_gaze_session_state_and_stop_endpoints(self):
        self.assertEqual(self.client.post('/api/gaze/session/start').status_code, 200)
        self.assertEqual(self.client.get('/api/gaze/session/state').json(), {
            "gaze": {"status": "uncalibrated"},
        })
        self.assertEqual(self.client.post('/api/gaze/session/stop').json(), {"ok": True})
        self.assertEqual(self.client.get('/api/gaze/session/state').json(), {"gaze": None})

        response = self.client.post('/api/gaze/calibration/finish')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "ok": True,
            "mean_error": 0.04,
            "points": [{
                "index": 1,
                "target_x": 0.5,
                "target_y": 0.5,
                "predicted_x": 0.49,
                "predicted_y": 0.51,
            }],
        })

    def test_reset_failure_is_not_reported_as_success(self):
        with patch.object(self.session, 'reset', side_effect=RuntimeError('重置失败')):
            response = self.client.post('/api/session/reset')
        self.assertEqual(response.status_code, 500)
        self.assertIn('重置失败', response.json()['detail'])

    def test_built_page_and_api_docs(self):
        if (DIST / 'index.html').exists():
            response = self.client.get('/')
            self.assertEqual(response.status_code, 200)
            self.assertIn('/assets/', response.text)
        self.assertEqual(self.client.get('/openapi.json').status_code, 200)
        self.assertEqual(self.client.get('/api/not-found').status_code, 404)

    def test_model_catalog_route_is_registered(self):
        # 不 patch 目录服务：真实校验路由已注册，防止旧进程/漏挂 router 时返回 404。
        response = self.client.get('/api/models')
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['module'], 'emotion')
        self.assertIsInstance(payload['options'], list)
        self.assertIn('current', payload)
        self.assertEqual(payload['applies'], 'next_start')

    def test_model_catalog_endpoint(self):
        payload = {"module": "emotion", "current": "a.pth", "default": "a.pth",
                   "options": [], "session_active": False, "applies": "next_start"}
        with patch.object(main.model_catalog, "emotion_catalog", return_value=payload) as scan:
            response = self.client.get('/api/models')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), payload)
        scan.assert_called_once_with(session_active=False)

    def test_model_selection_rejects_invalid_path(self):
        with patch.object(main.model_catalog, "set_selection",
                          side_effect=ValueError("模型名必须是纯文件名")):
            response = self.client.post('/api/models/selection',
                                        json={"module": "emotion", "file": "../secret.pth"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("纯文件名", response.json()['detail'])

    def test_model_selection_rejects_other_modules(self):
        response = self.client.post('/api/models/selection',
                                    json={"module": "dlib", "file": "a.pth"})
        self.assertEqual(response.status_code, 400)

    def test_model_selection_saves_for_next_start(self):
        with patch.object(main.model_catalog, "set_selection", return_value="a.pth") as save:
            response = self.client.post('/api/models/selection',
                                        json={"module": "emotion", "file": "a.pth"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['applies'], 'next_start')
        self.assertEqual(response.json()['current'], 'a.pth')
        save.assert_called_once_with("a.pth")

    def test_gaze_runtime_is_served_after_build(self):
        if not (DIST / 'mediapipe').exists():
            self.skipTest('Frontend has not been built with gaze resources')
        for name in ['face_mesh.js', 'face_mesh.binarypb', 'face_mesh_solution_wasm_bin.wasm']:
            response = self.client.get('/mediapipe/face_mesh/' + name)
            self.assertEqual(response.status_code, 200)
            self.assertGreater(len(response.content), 100)


if __name__ == '__main__':
    unittest.main()
