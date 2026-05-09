from datetime import datetime, timezone
from typing import Any, Optional

SCHEMA_VERSION = "v1"

# Java VerificationProcessStatus values
PROCESS_STATUS_VERIFIED_AUTOMATICALLY = "VERIFIED_AUTOMATICALLY"
PROCESS_STATUS_REJECTED_AUTOMATICALLY = "REJECTED_AUTOMATICALLY"
PROCESS_STATUS_PENDING_MANUAL_REVIEW = "PENDING_MANUAL_REVIEW"


def build_verification_result(
    *,
    process_status: str,
    reason: str,
    liveness: Optional[dict[str, Any]] = None,
    passport: Optional[dict[str, Any]] = None,
    passport_data: Optional[dict[str, Any]] = None,
    passport_ocr: Optional[dict[str, Any]] = None,
    final_status: Optional[str] = None,
) -> dict[str, Any]:
    """Build a unified payload sent to Java for every verification outcome."""
    distances = None
    if isinstance(passport, dict):
        distances = passport.get("distances")

    return {
        "schema_version": SCHEMA_VERSION,
        "processStatus": process_status,
        "finalStatus": final_status,
        "reason": reason,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "distances": distances,
        "liveness": liveness,
        "passport": passport,
        "passport_data": passport_data,
        "passport_ocr": passport_ocr,
    }
