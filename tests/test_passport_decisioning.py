import sys
import types
import unittest
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

if "cv2" not in sys.modules:
    sys.modules["cv2"] = types.ModuleType("cv2")

if "numpy" not in sys.modules:
    numpy_stub = types.ModuleType("numpy")
    numpy_stub.ndarray = object
    sys.modules["numpy"] = numpy_stub

if "face_recognition" not in sys.modules:
    sys.modules["face_recognition"] = types.ModuleType("face_recognition")

from services.passport_service import (  # noqa: E402
    DECISION_APPROVE,
    DECISION_MANUAL_REVIEW,
    DECISION_REJECT,
    THRESHOLD_AUTO_APPROVE,
    THRESHOLD_MANUAL_REVIEW,
    classify_reference_passport_distance,
)


class PassportDecisioningTests(unittest.TestCase):
    def test_approve_when_distance_is_at_or_below_approve_threshold(self):
        self.assertEqual(
            classify_reference_passport_distance(THRESHOLD_AUTO_APPROVE),
            DECISION_APPROVE,
        )
        self.assertEqual(
            classify_reference_passport_distance(0.40),
            DECISION_APPROVE,
        )

    def test_manual_review_when_distance_is_between_thresholds(self):
        self.assertEqual(
            classify_reference_passport_distance(0.50),
            DECISION_MANUAL_REVIEW,
        )
        self.assertEqual(
            classify_reference_passport_distance(THRESHOLD_MANUAL_REVIEW),
            DECISION_MANUAL_REVIEW,
        )

    def test_reject_when_distance_exceeds_manual_threshold(self):
        self.assertEqual(
            classify_reference_passport_distance(THRESHOLD_MANUAL_REVIEW + 0.0001),
            DECISION_REJECT,
        )


if __name__ == "__main__":
    unittest.main()

