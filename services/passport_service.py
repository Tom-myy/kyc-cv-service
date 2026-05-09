import cv2
import logging
import numpy as np
import face_recognition

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

THRESHOLD_AUTO_APPROVE = 0.46  # <= auto-approve
THRESHOLD_MANUAL_REVIEW = 0.55  # (0.46, 0.55] manual review

# Backward-compatible alias for older logs/code paths.
THRESHOLD_MAIN = THRESHOLD_AUTO_APPROVE

DECISION_APPROVE = "approve"
DECISION_MANUAL_REVIEW = "manual_review"
DECISION_REJECT = "reject"


def classify_reference_passport_distance(distance: float) -> str:
    """Classify face distance into approve/manual/reject bands."""
    if distance <= THRESHOLD_AUTO_APPROVE:
        return DECISION_APPROVE
    if distance <= THRESHOLD_MANUAL_REVIEW:
        return DECISION_MANUAL_REVIEW
    return DECISION_REJECT


# ---------------------------------------------------------------------------
# Image quality helpers
# ---------------------------------------------------------------------------

def is_blurry(image: np.ndarray) -> bool:
    """Return True if Laplacian variance is below the blur threshold (50)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < 50


def is_too_dark(image: np.ndarray) -> bool:
    """Return True if mean pixel brightness is below the darkness threshold (50)."""
    return np.mean(image) < 50


def check_image_quality(image: np.ndarray, label: str) -> None:
    """
    Raise ValueError if the image fails blur or darkness quality checks.
    """
    if is_blurry(image):
        raise ValueError(f"{label}: image is too blurry (Laplacian variance < 50)")
    if is_too_dark(image):
        raise ValueError(f"{label}: image is too dark (mean brightness < 50)")


# ---------------------------------------------------------------------------
# Document validation helpers
# ---------------------------------------------------------------------------

def _shape_ratio_ok(img: np.ndarray) -> bool:
    """Check document proportions (should look like a passport, not a face)."""
    h, w = img.shape[:2]
    ratio = w / h
    print(f"[DOC] ratio={ratio:.3f}")
    return 1.20 <= ratio <= 1.70


def _find_mrz(img: np.ndarray) -> bool:
    """Detect MRZ zone via edge density in the lower 30% of the document image."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h = gray.shape[0]
    mrz_region = gray[int(h * 0.70):h, :]
    sobel = cv2.Sobel(mrz_region, cv2.CV_64F, 1, 0, ksize=3)
    score = float(np.mean(np.abs(sobel)))
    print(f"[MRZ] edge score={score:.2f}")
    return score > 18.0


def _document_not_face(passport_img: np.ndarray) -> bool:
    """Ensure the passport image is not a full-face close-up photo."""
    faces = face_recognition.face_locations(passport_img)
    if not faces:
        print("[DOC] no faces detected - OK (expected for document)")
        return True
    top, right, bottom, left = faces[0]
    ratio = (bottom - top) / passport_img.shape[0]
    print(f"[DOC] face/doc ratio={ratio:.3f}")
    return ratio < 0.40


def _color_profile_ok(img: np.ndarray) -> bool:
    """Reject if image has excessive skin-tone content (looks like a face, not a document)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lower_skin = np.array([0, 20, 70])
    upper_skin = np.array([25, 255, 255])
    mask_skin = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_ratio = float(np.sum(mask_skin > 0)) / (img.shape[0] * img.shape[1])
    print(f"[DOC] skin ratio={skin_ratio:.3f}")
    return skin_ratio < 0.80
    """ TODO it was 30, change it back after all and mb also adjust """


# ---------------------------------------------------------------------------
# Face encoding helpers
# ---------------------------------------------------------------------------

def extract_face_encoding(image: np.ndarray) -> np.ndarray:
    """
    Extract a single 128-d face encoding from an RGB image.

    Raises:
        ValueError: if zero faces are detected.
        ValueError: if more than one face is detected.
    """
    encodings = face_recognition.face_encodings(image)

    if len(encodings) == 0:
        raise ValueError("No face detected")

    if len(encodings) > 1:
        raise ValueError("Multiple faces detected")

    return encodings[0]


def validate_passport_face_size(image: np.ndarray) -> None:
    """
    Validate that a passport face crop contains exactly one face and
    that the face does not occupy more than 50% of the image area.
    """
    h, w = image.shape[:2]
    image_area = h * w

    boxes = face_recognition.face_locations(image)
    if len(boxes) != 1:
        raise ValueError(
            f"Invalid passport face: expected exactly one face, found {len(boxes)}"
        )

    top, right, bottom, left = boxes[0]
    face_area = (bottom - top) * (right - left)

    if face_area / image_area > 0.5:
        raise ValueError("Passport face too large - possible spoof")


def build_reference_embedding(images: list) -> np.ndarray:
    """
    Compute mean face embedding from multiple liveness frames.

    - Skips frames with no face detected.
    - Fails fast if multiple faces are detected in a frame.
    - Requires at least 2 valid encodings.
    """
    valid_encodings = []
    for idx, img in enumerate(images, start=1):
        try:
            enc = extract_face_encoding(img)
            valid_encodings.append(enc)
            logger.debug(f"build_reference_embedding: frame {idx} - OK")
        except ValueError as e:
            msg = str(e)
            if "Multiple faces" in msg:
                logger.error(f"build_reference_embedding: frame {idx} - {msg}, aborting")
                raise ValueError(f"Liveness frame {idx}: {msg}")
            logger.warning(f"build_reference_embedding: frame {idx} - no face detected, skipping")

    if len(valid_encodings) < 2:
        raise ValueError(
            f"Could not build reference embedding: only {len(valid_encodings)} valid "
            f"face detection(s) out of {len(images)}; need at least 2"
        )

    reference = np.mean(valid_encodings, axis=0)
    logger.info(
        f"build_reference_embedding: built reference from "
        f"{len(valid_encodings)}/{len(images)} frames"
    )
    return reference


# ---------------------------------------------------------------------------
# Main verification function
# ---------------------------------------------------------------------------

def verify_passport_match(
    user_face_imgs: list,
    passport_img: np.ndarray,
) -> dict:
    """
    Face matching pipeline for passport-only document capture.

    Steps:
      1. Image quality checks (blur + darkness) for liveness frames and passport
      2. Document validation (shape ratio, MRZ, not a face, color profile)
      3. Build mean reference embedding from liveness frames
      4. Passport face size sanity check + encoding extraction
      5. Compare liveness reference against the face on the passport
    """

    # --- 1. Image quality checks ---
    try:
        for idx, img in enumerate(user_face_imgs, start=1):
            check_image_quality(img, f"Liveness frame {idx}")
        check_image_quality(passport_img, "Passport document")
    except ValueError as e:
        logger.error(f"[QUALITY] {e}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": str(e),
            "distances": None,
        }

    # --- 2. Document validation ---
    if not _shape_ratio_ok(passport_img):
        reason = "Document shape ratio incorrect (not a passport)"
        logger.error(f"[DOC] {reason}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": reason,
            "distances": None,
        }

    if not _find_mrz(passport_img):
        reason = "MRZ not detected in passport image"
        logger.error(f"[DOC] {reason}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": reason,
            "distances": None,
        }

    if not _document_not_face(passport_img):
        reason = "Passport image looks like a real person, not a document"
        logger.error(f"[DOC] {reason}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": reason,
            "distances": None,
        }

    if not _color_profile_ok(passport_img):
        reason = "Document color pattern invalid (looks like a face, not a document)"
        logger.error(f"[DOC] {reason}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": reason,
            "distances": None,
        }

    # --- 3. Build reference embedding from liveness frames ---
    try:
        reference_embedding = build_reference_embedding(user_face_imgs)
    except ValueError as e:
        logger.error(f"[REFERENCE] {e}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": str(e),
            "distances": None,
        }

    # --- 4. Passport face: size sanity check + encoding ---
    try:
        validate_passport_face_size(passport_img)
        passport_face_enc = extract_face_encoding(passport_img)
    except ValueError as e:
        logger.error(f"[PASSPORT FACE] {e}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": f"Passport face validation failed: {e}",
            "distances": None,
        }

    # --- 5. Reference vs passport comparison ---
    dist_ref_passport = float(
        face_recognition.face_distance([reference_embedding], passport_face_enc)[0]
    )

    logger.info(
        f"[FACE MATCH] ref->passport={dist_ref_passport:.4f}"
    )
    print(
        f">>> face distance: ref->passport={dist_ref_passport:.4f}"
    )

    distances = {
        "reference_passport": round(dist_ref_passport, 4),
    }

    decision = classify_reference_passport_distance(dist_ref_passport)
    logger.info(
        "[FACE MATCH] decision=%s approve<=%.2f manual<=%.2f",
        decision,
        THRESHOLD_AUTO_APPROVE,
        THRESHOLD_MANUAL_REVIEW,
    )

    if decision == DECISION_REJECT:
        reason = (
            f"Face does not match passport "
            f"(distance={dist_ref_passport:.4f}, manual_threshold={THRESHOLD_MANUAL_REVIEW})"
        )
        logger.error(f"[FAIL-A] {reason}")
        return {
            "ok": False,
            "decision": DECISION_REJECT,
            "reason": reason,
            "distances": distances,
        }

    if decision == DECISION_MANUAL_REVIEW:
        reason = (
            "Face similarity is in the manual-review band "
            f"(distance={dist_ref_passport:.4f}, approve_threshold={THRESHOLD_AUTO_APPROVE}, "
            f"manual_threshold={THRESHOLD_MANUAL_REVIEW})"
        )
        logger.warning(f"[REVIEW] {reason}")
        return {
            "ok": False,
            "decision": DECISION_MANUAL_REVIEW,
            "reason": reason,
            "distances": distances,
        }

    result: dict = {
        "ok": True,
        "decision": DECISION_APPROVE,
        "reason": "Passport face matches liveness reference",
        "distances": distances,
    }

    return result
