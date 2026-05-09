import sys
import unittest
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from services.verification_result import (  # noqa: E402
    PROCESS_STATUS_PENDING_MANUAL_REVIEW,
    PROCESS_STATUS_REJECTED_AUTOMATICALLY,
    PROCESS_STATUS_VERIFIED_AUTOMATICALLY,
    SCHEMA_VERSION,
    build_verification_result,
)


class VerificationResultPayloadTests(unittest.TestCase):
    def test_build_payload_for_manual_review_includes_nested_sections(self):
        liveness = {"ok": True, "reason": "ok"}
        passport = {
            "ok": False,
            "decision": "manual_review",
            "reason": "band",
            "distances": {"reference_passport": 0.5},
        }

        payload = build_verification_result(
            process_status=PROCESS_STATUS_PENDING_MANUAL_REVIEW,
            final_status=None,
            reason="manual",
            liveness=liveness,
            passport=passport,
            passport_data=None,
            passport_ocr=None,
        )

        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["processStatus"], PROCESS_STATUS_PENDING_MANUAL_REVIEW)
        self.assertIsNone(payload["finalStatus"])
        self.assertEqual(payload["distances"], {"reference_passport": 0.5})
        self.assertEqual(payload["liveness"], liveness)
        self.assertEqual(payload["passport"], passport)
        self.assertIsNone(payload["passport_data"])
        self.assertNotIn("decision", payload)
        self.assertNotIn("status", payload)

    def test_build_payload_for_approve_keeps_passport_data(self):
        payload = build_verification_result(
            process_status=PROCESS_STATUS_VERIFIED_AUTOMATICALLY,
            reason="ok",
            liveness={"ok": True},
            passport={"ok": True, "distances": {"reference_passport": 0.42}},
            passport_data={"first_name": "JOHN"},
            passport_ocr={"dob": "1990-01-01"},
        )

        self.assertEqual(payload["processStatus"], PROCESS_STATUS_VERIFIED_AUTOMATICALLY)
        self.assertEqual(payload["passport_data"]["first_name"], "JOHN")
        self.assertIsNone(payload["finalStatus"])
        self.assertNotIn("status", payload)
        self.assertIn("timestamp", payload)
        self.assertTrue(payload["timestamp"].endswith("Z"))

    def test_build_payload_for_reject_without_passport_has_no_distances(self):
        payload = build_verification_result(
            process_status=PROCESS_STATUS_REJECTED_AUTOMATICALLY,
            reason="liveness failed",
            liveness={"ok": False, "reason": "spoof"},
            passport=None,
        )

        self.assertEqual(payload["processStatus"], PROCESS_STATUS_REJECTED_AUTOMATICALLY)
        self.assertIsNone(payload["finalStatus"])
        self.assertIsNone(payload["distances"])
        self.assertIsNone(payload["passport"])


if __name__ == "__main__":
    unittest.main()

