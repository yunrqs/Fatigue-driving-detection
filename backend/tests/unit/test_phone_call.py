import unittest

from backend.src.algorithms.bodyrecognition.phone_call import PhoneCallDetector
from backend.src.algorithms.bodyrecognition.types import BodyPoseResult


def phone_gesture():
    return BodyPoseResult(
        person_detected=True,
        nose=[100.0, 60.0],
        left_ear=[75.0, 60.0],
        right_ear=[125.0, 60.0],
        left_shoulder=[70.0, 110.0],
        right_shoulder=[130.0, 110.0],
        left_elbow=[55.0, 95.0],
        left_wrist=[77.0, 64.0],
        left_elbow_angle=80.0,
    )


class PhoneCallDetectorTests(unittest.TestCase):
    def test_requires_phone_call_gesture_to_continue_for_more_than_five_seconds(self):
        detector = PhoneCallDetector()

        self.assertEqual(detector.update(phone_gesture(), 0.0), (False, 0.0))
        for timestamp in range(1, 6):
            detected, _ = detector.update(phone_gesture(), float(timestamp))
        self.assertFalse(detected)
        detected, duration = detector.update(phone_gesture(), 5.01)

        self.assertTrue(detected)
        self.assertAlmostEqual(duration, 5.01)

    def test_distant_hand_and_missing_person_do_not_trigger(self):
        detector = PhoneCallDetector()
        pose = phone_gesture()
        pose.left_wrist = [200.0, 200.0]

        self.assertFalse(detector.update(pose, 0.0)[0])
        self.assertFalse(detector.update(pose, 6.0)[0])
        self.assertFalse(detector.update(None, 7.0)[0])

    def test_pose_gap_restarts_the_duration(self):
        detector = PhoneCallDetector()

        detector.update(phone_gesture(), 0.0)
        self.assertFalse(detector.update(phone_gesture(), 4.0)[0])
        self.assertFalse(detector.update(None, 5.6)[0])
        self.assertFalse(detector.update(phone_gesture(), 6.0)[0])
        self.assertFalse(detector.update(phone_gesture(), 10.9)[0])


if __name__ == "__main__":
    unittest.main()
