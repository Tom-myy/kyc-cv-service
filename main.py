from fastapi import FastAPI, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware

from services.liveness_service import check_liveness
from services.passport_service import verify_passport_match
from services.passport_ocr import extract_passport_dob
from services.verification_result import (
    PROCESS_STATUS_PENDING_MANUAL_REVIEW,
    PROCESS_STATUS_REJECTED_AUTOMATICALLY,
    PROCESS_STATUS_VERIFIED_AUTOMATICALLY,
    build_verification_result,
)
from utils.image_utils import decode_upload_to_rgb

from PIL import Image
from datetime import datetime
import json
import logging
import httpx
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_properties(path: Path) -> dict[str, str]:
    """Parse a minimal Java .properties file (key=value pairs)."""
    props: dict[str, str] = {}
    if not path.exists():
        return props

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("!") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        props[key.strip()] = value.strip()

    return props


APP_PROPERTIES = load_properties(Path(__file__).with_name("application.properties"))
JAVA_BACKEND_HOST = APP_PROPERTIES.get("java.backend.host", "127.0.0.1")
JAVA_BACKEND_URL = f"http://{JAVA_BACKEND_HOST}:8080"
PASSPORT_DATA_ENDPOINT = f"{JAVA_BACKEND_URL}/api/internal/kyc/passport-data"

# Last received auth values are kept only for local debug/trace purposes.
# Do not expose these values in API responses or logs.
LAST_RECEIVED_BEARER_TOKEN: Optional[str] = None
LAST_RECEIVED_AUTHORIZATION_HEADER: Optional[str] = None


def extract_bearer_token(authorization_header: Optional[str]) -> Optional[str]:
    """Extract token from `Authorization: Bearer <token>` header."""
    if not authorization_header:
        return None

    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2:
        return None

    scheme, token = parts[0], parts[1].strip()
    if scheme.lower() != "bearer" or not token:
        return None

    return token


async def send_passport_data_to_java(verification_result: dict, authorization_header: Optional[str] = None) -> None:
    """Send final verification result (all outcomes) to the Java backend asynchronously."""
    try:
        headers = {"Content-Type": "application/json"}
        if authorization_header:
            headers["Authorization"] = authorization_header

        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                PASSPORT_DATA_ENDPOINT,
                json=verification_result,
                headers=headers,
            )
            logger.info(
                "[VERIFICATION RESULT] Sent to Java backend: http_status=%s process_status=%s final_status=%s auth_forwarded=%s",
                response.status_code,
                verification_result.get("processStatus"),
                verification_result.get("finalStatus"),
                bool(authorization_header),
            )
    except Exception as e:
        logger.error("[VERIFICATION RESULT] Failed to send result to Java backend: %s", e)

app = FastAPI()

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/verify-face")
async def verify_face(
        photo1: UploadFile = File(...),
        photo2: UploadFile = File(...),
        photo3: UploadFile = File(...),
        lmk1: str = Form(...),
        lmk2: str = Form(...),
        lmk3: str = Form(...),
        passport_photo: UploadFile = File(...),
        authorization: Optional[str] = Header(default=None),
):
    global LAST_RECEIVED_BEARER_TOKEN, LAST_RECEIVED_AUTHORIZATION_HEADER

    normalized_authorization = authorization.strip() if authorization else None
    bearer_token = extract_bearer_token(normalized_authorization)
    LAST_RECEIVED_BEARER_TOKEN = bearer_token
    LAST_RECEIVED_AUTHORIZATION_HEADER = normalized_authorization
    logger.info(
        "[AUTH] /api/verify-face authorization_received=%s token_received=%s",
        bool(normalized_authorization),
        bool(bearer_token),
    )

    async def finalize_response(
        *,
        status: str,
        process_status: str,
        reason: str,
        liveness: Optional[dict] = None,
        passport: Optional[dict] = None,
        passport_data: Optional[dict] = None,
        passport_ocr: Optional[dict] = None,
    ) -> dict:
        verification_result = build_verification_result(
            process_status=process_status,
            final_status=None,
            reason=reason,
            liveness=liveness,
            passport=passport,
            passport_data=passport_data,
            passport_ocr=passport_ocr,
        )
        await send_passport_data_to_java(
            verification_result,
            authorization_header=normalized_authorization,
        )

        response = {
            "status": status,
            "reason": reason,
            "liveness": liveness,
            "passport": passport,
            "passport_ocr": passport_ocr,
        }
        return {k: v for k, v in response.items() if v is not None}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # --- Read 3 liveness face photos ---
    face_images = []
    for i, photo in enumerate([photo1, photo2, photo3], start=1):
        try:
            img = decode_upload_to_rgb(photo)
            face_images.append(img)

            filename = f"debug_face_{i}_{timestamp}.jpg"
            Image.fromarray(img).save(filename)
            print(f"[DEBUG] Saved face crop: {filename}")

        except Exception as e:
            return await finalize_response(
                status="failed",
                process_status=PROCESS_STATUS_REJECTED_AUTOMATICALLY,
                reason=f"Image {i} read error: {e}",
            )

    # --- Parse landmarks from frontend ---
    try:
        landmarks = [
            json.loads(lmk1),
            json.loads(lmk2),
            json.loads(lmk3),
        ]
    except json.JSONDecodeError as e:
        return await finalize_response(
            status="failed",
            process_status=PROCESS_STATUS_REJECTED_AUTOMATICALLY,
            reason=f"Landmarks JSON parse error: {e}",
        )

    # --- Read passport document photo ---
    try:
        passport_img = decode_upload_to_rgb(passport_photo)

        filename_p = f"debug_passport_{timestamp}.jpg"
        Image.fromarray(passport_img).save(filename_p)
        print(f"[DEBUG] Saved passport crop: {filename_p}")

    except Exception as e:
        return await finalize_response(
            status="failed",
            process_status=PROCESS_STATUS_REJECTED_AUTOMATICALLY,
            reason=f"Passport image read error: {e}",
        )

    # ---------- LIVENESS ----------
    liveness_result = check_liveness(face_images, landmarks)

    if not liveness_result["ok"]:
        return await finalize_response(
            status="failed",
            process_status=PROCESS_STATUS_REJECTED_AUTOMATICALLY,
            reason=liveness_result["reason"],
            liveness=liveness_result,
        )

    # ---------- FACE vs PASSPORT ----------
    passport_result = verify_passport_match(
        user_face_imgs=face_images,
        passport_img=passport_img,
    )

    if passport_result.get("decision") == "manual_review":
        return await finalize_response(
            status="manual_review",
            process_status=PROCESS_STATUS_PENDING_MANUAL_REVIEW,
            reason=passport_result["reason"],
            liveness=liveness_result,
            passport=passport_result,
        )

    if not passport_result["ok"]:
        return await finalize_response(
            status="failed",
            process_status=PROCESS_STATUS_REJECTED_AUTOMATICALLY,
            reason=passport_result["reason"],
            liveness=liveness_result,
            passport=passport_result,
        )

    # ---------- All OK — извлекаем данные из паспорта ----------
    ocr_result = extract_passport_dob(passport_img)
    dob = ocr_result.get("dob")

    if dob:
        logger.info(f"[PASSPORT OCR] date_of_birth={dob}")
        print(f"[PASSPORT OCR] date_of_birth={dob}")
    else:
        logger.warning(f"[PASSPORT OCR] date_of_birth not found | details={ocr_result}")
        print(f"[PASSPORT OCR] date_of_birth not found | details={ocr_result}")

    # ---------- Собираем паспортные поля и отправляем на Java-бэкенд ----------
    mrz = ocr_result.get("mrz", {}) or {}
    line1 = mrz.get("line1", {}) or {}
    line2 = mrz.get("line2", {}) or {}

    passport_fields = {
        "last_name":       line1.get("last_name"),
        "first_name":      line1.get("first_name"),
        "country_code":    line1.get("country_code"),
        "passport_number": line2.get("passport_number"),
        "nationality":     line2.get("nationality"),
        "birth_date":      line2.get("birth_date"),
        "sex":             line2.get("sex"),
        "expiry_date":     line2.get("expiry_date"),
        "date_of_birth":   dob,
    }

    logger.info("[PASSPORT DATA] Passport fields prepared: %s", passport_fields)
    return await finalize_response(
        status="passed",
        process_status=PROCESS_STATUS_VERIFIED_AUTOMATICALLY,
        reason="Liveness and passport match passed",
        liveness=liveness_result,
        passport=passport_result,
        passport_data=passport_fields,
        passport_ocr=ocr_result,
    )
