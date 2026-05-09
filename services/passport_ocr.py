import cv2
import numpy as np
import re
import logging
import os
from datetime import datetime
from typing import List, Optional, Tuple, Dict

logger = logging.getLogger(__name__)

MRZ_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
MRZ_BOTTOM_CROP_START = 0.68  # Keep bottom 32% as MRZ fallback crop.

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _save_debug_image(name: str, img: np.ndarray) -> Optional[str]:
    try:
        service_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        debug_dir = os.path.join(service_root, "debug_frames")
        os.makedirs(debug_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = os.path.join(debug_dir, f"{name}_{ts}.jpg")

        if img.ndim == 2:
            ok = cv2.imwrite(path, img)
        else:
            ok = cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        if ok:
            logger.info("[OCR] Saved debug image: %s", path)
            return path
    except Exception as e:
        logger.warning("[OCR] Failed to save debug image '%s': %s", name, e)
    return None


def _extract_mrz_roi(img: np.ndarray, start_ratio: float = MRZ_BOTTOM_CROP_START) -> Tuple[np.ndarray, int]:
    """Fallback MRZ crop: bottom 30-35% of passport image."""
    h = img.shape[0]
    y1 = max(0, min(h - 1, int(h * start_ratio)))
    return img[y1:h, :], y1


def _refine_mrz_crop_with_contours(mrz_roi: np.ndarray) -> Optional[np.ndarray]:
    """Optional refinement: detect dense horizontal text band and crop tighter."""
    if mrz_roi.size == 0:
        return None

    gray = cv2.cvtColor(mrz_roi, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7)),
    )
    grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = cv2.convertScaleAbs(grad_x)
    grad_x = cv2.morphologyEx(
        grad_x,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5)),
    )
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    h, w = gray.shape[:2]
    best = None
    best_area = 0

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if cw < int(w * 0.55):
            continue
        if ch < int(h * 0.10) or ch > int(h * 0.70):
            continue
        if y < int(h * 0.10):
            continue
        if area > best_area:
            best_area = area
            best = (x, y, cw, ch)

    if not best:
        return None

    x, y, cw, ch = best
    pad_y = max(2, int(ch * 0.20))
    pad_x = max(2, int(cw * 0.04))
    y1 = max(0, y - pad_y)
    y2 = min(h, y + ch + pad_y)
    x1 = max(0, x - pad_x)
    x2 = min(w, x + cw + pad_x)

    refined = mrz_roi[y1:y2, x1:x2]
    if refined.size == 0:
        return None
    return refined


def _preprocess_mrz(mrz_img: np.ndarray) -> np.ndarray:
    """MRZ preprocessing: gray -> equalize -> blur -> Otsu threshold -> 2x upscale."""
    gray = cv2.cvtColor(mrz_img, cv2.COLOR_RGB2GRAY)
    equalized = cv2.equalizeHist(gray)
    denoised = cv2.GaussianBlur(equalized, (3, 3), 0)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    upscaled = cv2.resize(binary, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return upscaled


def _preprocess_mrz_variants(mrz_img: np.ndarray) -> List[np.ndarray]:
    """Generate OCR-friendly MRZ variants from cropped MRZ only."""
    gray = cv2.cvtColor(mrz_img, cv2.COLOR_RGB2GRAY)
    equalized = cv2.equalizeHist(gray)
    denoised = cv2.GaussianBlur(equalized, (3, 3), 0)

    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )
    adaptive_inv = cv2.bitwise_not(adaptive)

    variants = [gray, equalized, otsu, adaptive, adaptive_inv]
    upscaled = [cv2.resize(v, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC) for v in variants]
    return upscaled


# ---------------------------------------------------------------------------
# OCR backends
# ---------------------------------------------------------------------------

def _ocr_pytesseract(img: np.ndarray) -> str:
    import pytesseract
    import os

    TESSERACT_PATHS = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\{}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe".format(
            os.environ.get("USERNAME", "")
        ),
    ]
    for p in TESSERACT_PATHS:
        if os.path.exists(p):
            pytesseract.pytesseract.tesseract_cmd = p
            break

    config = (
        "--oem 1 --psm 6 "
        f"-c tessedit_char_whitelist={MRZ_ALLOWLIST}"
    )
    return pytesseract.image_to_string(img, config=config).strip()


def _line_center_y(bbox) -> float:
    try:
        ys = [pt[1] for pt in bbox]
        return float(sum(ys) / len(ys))
    except Exception:
        return 0.0


def _is_mrz_candidate_line(line: str) -> bool:
    if not (40 <= len(line) <= 48):
        return False
    if "<" not in line:
        return False
    return bool(re.fullmatch(r"[A-Z0-9<]+", line))


def _score_td3_line1(line: str) -> int:
    score = 0
    if 40 <= len(line) <= 48:
        score += 2
    if line.startswith("P<"):
        score += 8
    if re.match(r"^P<[A-Z]{3}", line):
        score += 6
    if "<<" in line:
        score += 2
    score += min(line.count("<"), 12)
    return score


def _classify_td3_line_role(line: str) -> str:
    if _looks_like_td3_line1(line):
        return "line1"
    if _looks_like_td3_line2(line):
        return "line2"
    return "other"


def _mrz_similarity_ratio(line_a: str, line_b: str) -> float:
    max_len = max(len(line_a), len(line_b), 1)
    same_positions = sum(1 for ch_a, ch_b in zip(line_a, line_b) if ch_a == ch_b)
    return same_positions / max_len


def _pick_best_td3_pair(lines_with_y: List[Dict[str, object]]) -> List[str]:
    if not lines_with_y:
        logger.debug("[MRZ][pair] NO VALID PAIR FOUND: empty input")
        return []

    ordered = sorted(lines_with_y, key=lambda item: float(item["y"]))
    aggregated: Dict[str, Dict[str, object]] = {}
    for item in ordered:
        text = _normalize_mrz_line(str(item["text"]))
        if not _is_mrz_candidate_line(text):
            continue
        y = float(item["y"])
        variant = int(item.get("variant", 0)) if isinstance(item, dict) else 0
        if text not in aggregated:
            aggregated[text] = {
                "text": text,
                "y_sum": y,
                "count": 1,
                "variants": {variant},
            }
        else:
            aggregated[text]["y_sum"] = float(aggregated[text]["y_sum"]) + y
            aggregated[text]["count"] = int(aggregated[text]["count"]) + 1
            aggregated[text]["variants"].add(variant)

    unique: List[Dict[str, object]] = []
    for entry in aggregated.values():
        count = int(entry["count"])
        unique.append({
            "text": str(entry["text"]),
            "y": float(entry["y_sum"]) / max(1, count),
            "count": count,
            "variant_count": len(entry["variants"]),
        })

    logger.debug("[MRZ][pair] Aggregated candidates before filtering: total=%s", len(unique))
    for item in sorted(unique, key=lambda cand: (float(cand["y"]), str(cand["text"]))):
        logger.debug(
            "[MRZ][pair][agg] text=%s | count=%s | variant_count=%s | y=%.2f",
            str(item["text"]),
            int(item.get("count", 1)),
            int(item.get("variant_count", 1)),
            float(item["y"]),
        )

    logger.debug("[MRZ][pair] TD3 line2 diagnostics for all aggregated candidates:")
    for item in sorted(unique, key=lambda cand: (float(cand["y"]), str(cand["text"]))):
        text = str(item["text"])
        diagnostics = _td3_line2_diagnostics(text)
        line2_ok = _looks_like_td3_line2(text)
        logger.debug(
            "[MRZ][pair][line2-check] text=%s | pass=%s | len=%s(len_ok=%s) | digits=%s(has_digits=%s) | dob=%s(dob_digits=%s) | sex=%s(sex_ok=%s) | checks_passed=%s",
            text,
            line2_ok,
            len(text),
            diagnostics["length_ok"],
            diagnostics["digit_count"],
            diagnostics["has_digits"],
            diagnostics["dob_field"],
            diagnostics["dob_digit_count"],
            diagnostics["sex_char"],
            diagnostics["sex_ok"],
            diagnostics["checks_passed"],
        )

    line1_candidates = [item for item in unique if _looks_like_td3_line1(str(item["text"]))]
    line2_candidates = [item for item in unique if _looks_like_td3_line2(str(item["text"]))]

    logger.debug("[MRZ][pair] Classified line1 candidates (P<...): %s", [str(item["text"]) for item in line1_candidates])
    logger.debug("[MRZ][pair] Classified line2 candidates (relaxed TD3): %s", [str(item["text"]) for item in line2_candidates])

    if not line1_candidates or not line2_candidates:
        logger.debug(
            "[MRZ][pair] NO VALID PAIR FOUND: line1_candidates=%s line2_candidates=%s",
            len(line1_candidates),
            len(line2_candidates),
        )
        return []

    ranked_line1 = sorted(
        line1_candidates,
        key=lambda item: (
            _score_td3_line1(str(item["text"])),
            int(item.get("count", 1)),
            int(item.get("variant_count", 1)),
            str(item["text"]),
        ),
        reverse=True,
    )
    ranked_line2 = sorted(
        line2_candidates,
        key=lambda item: (
            _score_td3_line2(str(item["text"])),
            int(item.get("count", 1)),
            int(item.get("variant_count", 1)),
            str(item["text"]),
        ),
        reverse=True,
    )

    logger.debug("[MRZ][pair] Top line1 candidates after scoring (max 5):")
    for item in ranked_line1[:5]:
        logger.debug(
            "[MRZ][pair][line1-rank] score=%s | count=%s | variant_count=%s | y=%.2f | text=%s",
            _score_td3_line1(str(item["text"])),
            int(item.get("count", 1)),
            int(item.get("variant_count", 1)),
            float(item["y"]),
            str(item["text"]),
        )

    logger.debug("[MRZ][pair] Top line2 candidates after scoring (max 5):")
    for item in ranked_line2[:5]:
        logger.debug(
            "[MRZ][pair][line2-rank] score=%s | count=%s | variant_count=%s | y=%.2f | text=%s",
            _score_td3_line2(str(item["text"])),
            int(item.get("count", 1)),
            int(item.get("variant_count", 1)),
            float(item["y"]),
            str(item["text"]),
        )

    best_pair = None
    best_pair_key = None

    for line1 in ranked_line1[:5]:
        for line2 in ranked_line2[:5]:
            line1_text = str(line1["text"])
            line2_text = str(line2["text"])
            y1 = float(line1["y"])
            y2 = float(line2["y"])
            line1_role = _classify_td3_line_role(line1_text)
            line2_role = _classify_td3_line_role(line2_text)
            similarity_ratio = _mrz_similarity_ratio(line1_text, line2_text)

            if str(line1["text"]) == str(line2["text"]):
                logger.debug(
                    "[MRZ][pair][test] REJECT same text | line1=%s | line2=%s | y1=%.2f | y2=%.2f | pair_score=n/a",
                    line1_text,
                    line2_text,
                    y1,
                    y2,
                )
                continue

            if line1_role != "line1" or line2_role != "line2" or line1_role == line2_role:
                logger.debug(
                    "[MRZ][pair][test] REJECT invalid roles | line1=%s(role=%s) | line2=%s(role=%s) | y1=%.2f | y2=%.2f | pair_score=n/a",
                    line1_text,
                    line1_role,
                    line2_text,
                    line2_role,
                    y1,
                    y2,
                )
                continue

            if similarity_ratio > 0.80:
                logger.debug(
                    "[MRZ][pair][test] REJECT too similar | line1=%s | line2=%s | similarity=%.3f | y1=%.2f | y2=%.2f | pair_score=n/a",
                    line1_text,
                    line2_text,
                    similarity_ratio,
                    y1,
                    y2,
                )
                continue

            vertical_gap = abs(y2 - y1)
            line_order_ok = y2 > y1
            pair_score_preview = (
                _score_td3_line1(line1_text)
                + _score_td3_line2(line2_text)
                + min(int(line1.get("count", 1)), 5) * 0.3
                + min(int(line2.get("count", 1)), 5) * 0.6
                + (2 if line_order_ok else -4)
                - min(vertical_gap, 100.0) * 0.15
            )

            if not line_order_ok:
                logger.debug(
                    "[MRZ][pair][test] REJECT wrong order (line2 above/equal line1) | line1=%s | line2=%s | y1=%.2f | y2=%.2f | pair_score=%.3f",
                    line1_text,
                    line2_text,
                    y1,
                    y2,
                    pair_score_preview,
                )
                continue

            pair_score = (
                _score_td3_line1(line1_text)
                + _score_td3_line2(line2_text)
                + min(int(line1.get("count", 1)), 5) * 0.3
                + min(int(line2.get("count", 1)), 5) * 0.6
                + (2 if line_order_ok else -4)
                - min(vertical_gap, 100.0) * 0.15
            )

            logger.debug(
                "[MRZ][pair][test] ACCEPT candidate pair | line1=%s | line2=%s | y1=%.2f | y2=%.2f | pair_score=%.3f",
                line1_text,
                line2_text,
                y1,
                y2,
                pair_score,
            )

            pair_key = (
                pair_score,
                int(line2.get("count", 1)),
                int(line2.get("variant_count", 1)),
                -vertical_gap,
                str(line1["text"]),
                str(line2["text"]),
            )
            if best_pair_key is None or pair_key > best_pair_key:
                best_pair_key = pair_key
                best_pair = (line1, line2)

    if best_pair is None:
        logger.debug("[MRZ][pair] NO VALID PAIR FOUND after pair testing")
        return []

    pair = sorted(best_pair, key=lambda item: float(item["y"]))
    logger.debug(
        "[MRZ][pair] FINAL selected pair | line1=%s | line2=%s",
        str(pair[0]["text"]),
        str(pair[1]["text"]),
    )
    return [str(pair[0]["text"]), str(pair[1]["text"])]


def _postprocess_mrz_text(raw_text: str) -> str:
    entries: List[Dict[str, object]] = []
    for idx, line in enumerate(raw_text.splitlines()):
        cleaned = _normalize_mrz_line(line)
        if not _is_mrz_candidate_line(cleaned):
            continue
        entries.append({"text": cleaned, "y": float(idx)})

    filtered_pair = _pick_best_td3_pair(entries)
    logger.info("[OCR] post-processed MRZ candidates (%s): %s", len(filtered_pair), filtered_pair)
    return "\n".join(filtered_pair)


def _ocr_easyocr(mrz_img: np.ndarray) -> str:
    import easyocr

    if not hasattr(_ocr_easyocr, "_reader"):
        print("[OCR] Загружаю easyocr модель (первый раз ~30с)...")
        _ocr_easyocr._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    reader = _ocr_easyocr._reader
    variants = _preprocess_mrz_variants(mrz_img)
    raw_entries: List[Dict[str, object]] = []

    for idx, variant in enumerate(variants, start=1):
        try:
            results = reader.readtext(
                variant,
                detail=1,
                paragraph=False,
                allowlist=MRZ_ALLOWLIST,
            )
            for result in results:
                bbox, text, _conf = result
                cleaned = _normalize_mrz_line(str(text))
                if not _is_mrz_candidate_line(cleaned):
                    continue
                raw_entries.append({
                    "text": cleaned,
                    "y": _line_center_y(bbox),
                    "variant": idx,
                })
        except Exception as e:
            logger.warning("[OCR] easyocr variant#%s failed: %s", idx, e)

    raw_lines = [entry["text"] for entry in raw_entries]
    logger.info("[OCR] easyocr raw lines (%s): %s", len(raw_lines), raw_lines)

    filtered_pair = _pick_best_td3_pair(raw_entries)
    logger.info("[OCR] easyocr filtered MRZ candidates (%s): %s", len(filtered_pair), filtered_pair)

    return "\n".join(filtered_pair)


# ---------------------------------------------------------------------------
# MRZ parsing
# ---------------------------------------------------------------------------

def _mrz_check_digit(field: str) -> str:
    weights = [7, 3, 1]

    def _mrz_char_value(ch: str) -> int:
        if "0" <= ch <= "9":
            return ord(ch) - ord("0")
        if "A" <= ch <= "Z":
            return ord(ch) - ord("A") + 10
        if ch == "<":
            return 0
        return 0

    total = 0
    for idx, ch in enumerate(field.upper()):
        total += _mrz_char_value(ch) * weights[idx % 3]
    return str(total % 10)


def fix_ocr_errors(line: str) -> str:
    replacements = str.maketrans({
        "O": "0",
        "I": "1",
        "L": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
    })
    return line.translate(replacements)


def _normalize_mrz_line(line: str) -> str:
    line = line.strip().upper().replace(" ", "")
    line = fix_ocr_errors(line)
    line = re.sub(r"[^A-Z0-9<]", "", line)
    return line


def _clean_name_part(value: str) -> str:
    return value.rstrip("<").replace("<", " ").strip()


def _fix_td3_name_ocr_digits(value: str) -> str:
    # Name fields may be normalized with letter->digit substitutions; restore common OCR confusions.
    return value.translate(str.maketrans({
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B",
    }))


def _cleanup_td3_line1_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Z ]", " ", value)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned else value


def _parse_td3_line1(line1: str) -> Dict[str, str]:
    names_section = line1[5:]

    # Strict: '<<' separator is mandatory. No fallback if missing or corrupted.
    if "<<" not in names_section:
        logger.warning("[MRZ] line1 names section missing '<<' separator — names not parsed")
        return {
            "document_type": line1[0],
            "country_code": line1[2:5],
            "last_name": "",
            "first_name": "",
        }

    parts = names_section.split("<<", 1)

    last_name_raw = _fix_td3_name_ocr_digits(parts[0])
    first_name_raw = _fix_td3_name_ocr_digits(parts[1])
    last_name = _clean_name_part(last_name_raw)
    first_name = _clean_name_part(first_name_raw)

    return {
        "document_type": line1[0],
        "country_code": line1[2:5],
        "last_name": _cleanup_td3_line1_name(last_name),
        "first_name": _cleanup_td3_line1_name(first_name),
    }


def _parse_td3_line2(line2: str) -> Dict[str, str]:
    return {
        "passport_number": line2[0:9],
        "passport_number_check": line2[9],
        "nationality": line2[10:13],
        "birth_date": line2[13:19],
        "birth_date_check": line2[19],
        "sex": line2[20],
        "expiry_date": line2[21:27],
        "expiry_date_check": line2[27],
        "optional_data": line2[28:42],
        "optional_data_check": line2[42],
        "final_check": line2[43],
    }


def _validate_td3_checks(line2_fields: Dict[str, str]) -> Dict[str, bool]:
    passport_number_ok = (
        _mrz_check_digit(line2_fields["passport_number"]) == line2_fields["passport_number_check"]
    )
    birth_date_ok = (
        _mrz_check_digit(line2_fields["birth_date"]) == line2_fields["birth_date_check"]
    )
    expiry_date_ok = (
        _mrz_check_digit(line2_fields["expiry_date"]) == line2_fields["expiry_date_check"]
    )
    optional_data_ok = (
        _mrz_check_digit(line2_fields["optional_data"]) == line2_fields["optional_data_check"]
    )

    final_payload = (
        line2_fields["passport_number"]
        + line2_fields["passport_number_check"]
        + line2_fields["birth_date"]
        + line2_fields["birth_date_check"]
        + line2_fields["expiry_date"]
        + line2_fields["expiry_date_check"]
        + line2_fields["optional_data"]
        + line2_fields["optional_data_check"]
    )
    final_ok = _mrz_check_digit(final_payload) == line2_fields["final_check"]

    return {
        "passport_number": passport_number_ok,
        "birth_date": birth_date_ok,
        "expiry_date": expiry_date_ok,
        "optional_data": optional_data_ok,
        "final": final_ok,
    }


def _keep_mrz_alnum(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value).upper().replace("<", ""))


def _normalize_parsed_passport_number(value: str) -> str:
    cleaned = _keep_mrz_alnum(value)
    if not cleaned:
        return ""

    pass1 = cleaned
    chars: List[str] = []
    for idx, ch in enumerate(pass1):
        if ch in {"6", "0", "1"}:
            prev_alpha = idx > 0 and pass1[idx - 1].isalpha()
            next_alpha = idx + 1 < len(pass1) and pass1[idx + 1].isalpha()
            if prev_alpha or next_alpha:
                if ch == "6":
                    ch = "G"
                elif ch == "0":
                    ch = "O"
                else:
                    ch = "I"
        chars.append(ch)
    return "".join(chars)


def _normalize_parsed_optional_data(value: str) -> str:
    return _keep_mrz_alnum(value)


def _empty_td3_result(line1: str, line2: str) -> Dict[str, object]:
    return {
        "valid": False,
        "line1": {
            "document_type": line1[0] if len(line1) >= 1 else "",
            "country_code": line1[2:5] if len(line1) >= 5 else "",
            "last_name": "",
            "first_name": "",
        },
        "line2": {
            "passport_number": _normalize_parsed_passport_number(line2[0:9]),
            "nationality": line2[10:13] if len(line2) >= 13 else "",
            "birth_date": line2[13:19] if len(line2) >= 19 else "",
            "sex": line2[20] if len(line2) >= 21 else "",
            "expiry_date": line2[21:27] if len(line2) >= 27 else "",
            "optional_data": _normalize_parsed_optional_data(line2[28:42] if len(line2) >= 42 else ""),
        },
        "checks": {
            "passport_number": False,
            "birth_date": False,
            "expiry_date": False,
            "optional_data": False,
            "final": False,
        },
    }


def parse_td3_mrz(mrz_text: str) -> Dict[str, object]:
    """Parse and validate ICAO 9303 TD3 MRZ (2 lines x 44 chars)."""
    lines = _extract_mrz_lines(mrz_text)

    paired_lines = _pick_best_td3_pair([
        {"text": line, "y": float(idx)}
        for idx, line in enumerate(lines)
    ])

    line1 = paired_lines[0] if len(paired_lines) == 2 else ""
    line2 = paired_lines[1] if len(paired_lines) == 2 else ""

    if not line1 or not line2:
        return _empty_td3_result(line1 or (lines[0] if lines else ""), line2)

    if len(line1) != 44 or len(line2) != 44:
        return _empty_td3_result(line1, line2)

    if _classify_td3_line_role(line1) != "line1" or _classify_td3_line_role(line2) != "line2":
        return _empty_td3_result(line1, line2)

    if _mrz_similarity_ratio(line1, line2) > 0.80:
        return _empty_td3_result(line1, line2)

    # Strict: '<<' separator must be present in the names section of line1.
    if "<<" not in line1[5:]:
        logger.warning("[MRZ] line1 missing '<<' separator — MRZ marked invalid")
        return _empty_td3_result(line1, line2)

    line1_fields = _parse_td3_line1(line1)
    line2_full = _parse_td3_line2(line2)
    checks = _validate_td3_checks(line2_full)

    line2_fields = {
        "passport_number": _normalize_parsed_passport_number(line2_full["passport_number"]),
        "nationality": line2_full["nationality"],
        "birth_date": line2_full["birth_date"],
        "sex": line2_full["sex"],
        "expiry_date": line2_full["expiry_date"],
        "optional_data": _normalize_parsed_optional_data(line2_full["optional_data"]),
    }

    return {
        "valid": all(checks.values()),
        "line1": line1_fields,
        "line2": line2_fields,
        "checks": checks,
    }


def _char_digit_options(ch: str) -> List[str]:
    ch = ch.upper()
    mapping = {
        "O": ["0"],
        "Q": ["0"],
        "D": ["0"],
        "I": ["1"],
        "L": ["1"],
        "J": ["1"],
        "Z": ["2"],
        "S": ["5"],
        "B": ["8"],
        "<": ["0"],
    }
    if ch.isdigit():
        return [ch]
    return mapping.get(ch, [])


def _expand_numeric_field(field: str, max_variants: int = 128) -> List[str]:
    variants = [""]
    for ch in field:
        options = _char_digit_options(ch)
        if not options:
            return []
        next_variants = []
        for prefix in variants:
            for option in options:
                next_variants.append(prefix + option)
                if len(next_variants) >= max_variants:
                    break
            if len(next_variants) >= max_variants:
                break
        variants = next_variants
    return variants


def _yy_to_year(yy: int) -> int:
    current_yy = datetime.now().year % 100
    return 1900 + yy if yy > current_yy else 2000 + yy


def _format_yymmdd(value: str) -> Optional[str]:
    if not re.fullmatch(r"\d{6}", value):
        return None

    yy, mm, dd = int(value[0:2]), int(value[2:4]), int(value[4:6])
    year = _yy_to_year(yy)

    try:
        return datetime(year, mm, dd).strftime("%d.%m.%Y")
    except ValueError:
        return None


def _restore_td3_line1_padding_symbols(line: str) -> str:
    if not line.startswith("P<"):
        return line

    prefix = line[:5]
    names_section = line[5:]

    def _replace_padding_noise(match: re.Match) -> str:
        token = match.group(0)
        if "4" not in token:
            return token
        return "<" * len(token)

    names_section = re.sub(r"[4<]{2,}", _replace_padding_noise, names_section)
    return prefix + names_section


def _extract_mrz_lines(mrz_text: str) -> List[str]:
    lines = [_normalize_mrz_line(line) for line in mrz_text.splitlines() if line.strip()]
    lines = [line for line in lines if len(line) >= 24]

    expanded: List[str] = []
    for line in lines:
        if len(line) >= 88:
            expanded.extend([line[:44], line[44:88]])
        elif len(line) > 44:
            expanded.extend([line[:44], line[44:]])
        else:
            expanded.append(line)

    expanded = [_restore_td3_line1_padding_symbols(line) for line in expanded]

    # Deduplicate and prefer lines that look like TD3 MRZ lines (around 44 chars).
    dedup = list(dict.fromkeys(expanded))
    dedup.sort(key=lambda s: (abs(len(s) - 44), -s.count("<")))
    return dedup


def _looks_like_td3_line1(line: str) -> bool:
    if not (40 <= len(line) <= 48):
        return False
    return line.startswith("P<")


def _td3_line2_diagnostics(line: str) -> Dict[str, object]:
    normalized = str(line)
    length_ok = len(normalized) == 44
    charset_ok = bool(re.fullmatch(r"[A-Z0-9<]{44}", normalized)) if length_ok else False
    digit_count = sum(1 for ch in normalized if ch.isdigit())
    dob_field = normalized[13:19] if len(normalized) >= 19 else ""
    dob_digit_count = sum(1 for ch in dob_field if ch.isdigit())
    sex_char = normalized[20] if len(normalized) >= 21 else ""
    sex_ok = sex_char in {"M", "F", "<"}
    checks_passed = 0

    if length_ok and charset_ok:
        try:
            checks = _validate_td3_checks(_parse_td3_line2(normalized))
            checks_passed = sum(1 for ok in checks.values() if ok)
        except Exception:
            checks_passed = 0

    return {
        "length_ok": length_ok,
        "charset_ok": charset_ok,
        "digit_count": digit_count,
        "has_digits": digit_count > 0,
        "dob_field": dob_field,
        "dob_digit_count": dob_digit_count,
        "sex_char": sex_char,
        "sex_ok": sex_ok,
        "checks_passed": checks_passed,
    }


def _looks_like_td3_line2(line: str) -> bool:
    diagnostics = _td3_line2_diagnostics(line)
    if not diagnostics["length_ok"]:
        return False
    if str(line).startswith("P<"):
        return False
    if not diagnostics["charset_ok"]:
        return False
    return bool(diagnostics["has_digits"])


def _score_td3_line2(line: str) -> int:
    score = 0
    if _looks_like_td3_line2(line):
        diagnostics = _td3_line2_diagnostics(line)
        score += 3
        score += min(int(diagnostics["digit_count"]), 12)
        score += int(diagnostics["dob_digit_count"]) * 2
        if diagnostics["sex_ok"]:
            score += 3
        score += int(diagnostics["checks_passed"]) * 2
    score += min(line.count("<"), 8)
    return score


def _select_td3_line2_candidates(mrz_lines: List[str]) -> List[str]:
    line1_present = any(_looks_like_td3_line1(line) for line in mrz_lines)
    candidates = [line for line in mrz_lines if _looks_like_td3_line2(line)]

    candidates.sort(key=lambda line: (_score_td3_line2(line), line), reverse=True)

    if line1_present:
        # Usually TD3 has one line2 candidate; keep only top few to reduce false positives.
        return candidates[:3]
    return candidates[:5]


def _parse_dob_from_line2(line2: str) -> Optional[str]:
    if len(line2) < 20:
        return None

    dob_field = line2[13:19]
    check_field = line2[19]
    dob_variants = _expand_numeric_field(dob_field)
    check_variants = _expand_numeric_field(check_field, max_variants=8)

    print(f"[MRZ] DOB raw: {dob_field!r}, check={check_field!r}")
    if not dob_variants:
        return None

    # First pass: require check-digit match if check char is readable.
    if check_variants:
        for dob_raw in dob_variants:
            for check in check_variants:
                if _mrz_check_digit(dob_raw) != check:
                    continue
                formatted = _format_yymmdd(dob_raw)
                if formatted:
                    return formatted
        print("[MRZ] DOB check-digit mismatch, trying date-only fallback")

    # Second pass: date-only fallback from exact DOB field (still constrained to MRZ position).
    candidates = []
    for dob_raw in dob_variants:
        formatted = _format_yymmdd(dob_raw)
        if not formatted:
            continue
        yy = int(dob_raw[0:2])
        year = _yy_to_year(yy)
        age = datetime.now().year - year
        if 14 <= age <= 110:
            candidates.append((age, formatted, dob_raw))

    if candidates:
        # Prefer realistic adult age in KYC (closest to 35 as neutral prior).
        candidates.sort(key=lambda item: abs(item[0] - 35))
        chosen = candidates[0]
        print(f"[MRZ] DOB fallback from field: {chosen[2]}")
        return chosen[1]
    return None


def _parse_dob(mrz_text: str):
    td3_result = parse_td3_mrz(mrz_text)
    if td3_result["valid"]:
        dob_candidate = _format_yymmdd(td3_result["line2"]["birth_date"])
        if dob_candidate:
            return dob_candidate

    mrz_lines = _extract_mrz_lines(mrz_text)
    line2_candidates = _select_td3_line2_candidates(mrz_lines)

    print(f"[MRZ] OCR unique lines: {len(mrz_lines)}")
    print(f"[MRZ] TD3 line2 candidates: {len(line2_candidates)}")
    for i, line in enumerate(line2_candidates[:2]):
        print(f"[MRZ] candidate_line2_{i + 1}: {line}")

    for line2 in line2_candidates:
        candidate = _parse_dob_from_line2(line2)
        if candidate:
            return candidate

    # Last fallback: try generic date patterns from OCR output.
    normalized_text = _normalize_mrz_line(mrz_text)
    for m in re.finditer(r"\d{6}", normalized_text):
        candidate = m.group(0)
        formatted = _format_yymmdd(candidate)
        if formatted:
            year = _yy_to_year(int(candidate[0:2]))
            age = datetime.now().year - year
            if 14 <= age <= 110:
                print(f"[MRZ] generic YYMMDD fallback: {candidate}")
                return formatted

    visual_patterns = [
        r"(\d{2})[./-](\d{2})[./-](\d{4})",
        r"(\d{4})[./-](\d{2})[./-](\d{2})",
    ]
    for pattern in visual_patterns:
        for m in re.finditer(pattern, mrz_text):
            groups = m.groups()
            if len(groups[0]) == 4:
                year, mm, dd = map(int, groups)
            else:
                dd, mm, year = map(int, groups)
            try:
                return datetime(year, mm, dd).strftime("%d.%m.%Y")
            except ValueError:
                continue

    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_passport_dob(passport_img: np.ndarray) -> dict:
    """
    Извлекает дату рождения из паспорта через OCR MRZ зоны.
    Пробует pytesseract, затем easyocr.
    """
    raw_text = None
    backend_used = None
    backend_available = False

    fallback_mrz, fallback_y = _extract_mrz_roi(passport_img)
    _save_debug_image("debug_mrz_crop_fallback", fallback_mrz)
    mrz_img = fallback_mrz

    refined_mrz = _refine_mrz_crop_with_contours(fallback_mrz)
    if refined_mrz is not None:
        logger.info("[OCR] MRZ crop: contour-refined ROI saved for debug only")
        _save_debug_image("debug_mrz_crop_refined", refined_mrz)
    else:
        logger.info("[OCR] MRZ crop: fallback bottom crop selected (y=%s)", fallback_y)

    _save_debug_image("debug_mrz_crop", mrz_img)
    _save_debug_image("debug_mrz_preprocessed", _preprocess_mrz(mrz_img))

    # Попытка 1: pytesseract
    try:
        raw_text = _postprocess_mrz_text(_ocr_pytesseract(_preprocess_mrz(mrz_img)))
        backend_used = "pytesseract"
        backend_available = True
        logger.info("[OCR] Backend: pytesseract")
    except Exception as e:
        logger.warning("[OCR] pytesseract unavailable: %s", e)

    # Попытка 2: easyocr
    if not raw_text:
        try:
            raw_text = _ocr_easyocr(mrz_img)
            backend_used = "easyocr"
            backend_available = True
            logger.info("[OCR] Backend: easyocr")
        except Exception as e:
            logger.warning("[OCR] easyocr unavailable: %s", e)

    if not backend_available:
        logger.error("[OCR] No available OCR backend")
        return {"dob": None, "raw_mrz": None,
                "backend": None,
                "error": "No OCR backend available (install tesseract or easyocr)"}

    raw_text = (raw_text or "").strip()
    if not raw_text:
        logger.warning("[OCR] Backend worked but MRZ text was empty (backend=%s)", backend_used)
        return {
            "dob": None,
            "raw_mrz": "",
            "backend": backend_used,
            "error": "OCR completed but no MRZ text was recognized",
        }

    logger.info("[OCR] Raw MRZ text:\n%s\n%s", raw_text, "-" * 40)

    dob = _parse_dob(raw_text)
    mrz_parsed = parse_td3_mrz(raw_text)

    line1 = mrz_parsed.get("line1", {}) if isinstance(mrz_parsed, dict) else {}
    line2 = mrz_parsed.get("line2", {}) if isinstance(mrz_parsed, dict) else {}
    checks = mrz_parsed.get("checks", {}) if isinstance(mrz_parsed, dict) else {}

    logger.info("[MRZ] Parsed summary: valid=%s", mrz_parsed.get("valid") if isinstance(mrz_parsed, dict) else None)
    logger.info(
        "[MRZ] Parsed line1: document_type=%s country_code=%s last_name=%s first_name=%s",
        line1.get("document_type"),
        line1.get("country_code"),
        line1.get("last_name"),
        line1.get("first_name"),
    )
    logger.info(
        "[MRZ] Parsed line2: passport_number=%s nationality=%s birth_date=%s sex=%s expiry_date=%s optional_data=%s",
        line2.get("passport_number"),
        line2.get("nationality"),
        line2.get("birth_date"),
        line2.get("sex"),
        line2.get("expiry_date"),
        line2.get("optional_data"),
    )
    logger.info(
        "[MRZ] Parsed checks: passport_number=%s birth_date=%s expiry_date=%s optional_data=%s final=%s",
        checks.get("passport_number"),
        checks.get("birth_date"),
        checks.get("expiry_date"),
        checks.get("optional_data"),
        checks.get("final"),
    )

    if dob:
        logger.info("[OCR] DOB parsed: %s", dob)
    else:
        logger.warning("[OCR] DOB could not be parsed from MRZ")

    return {
        "dob": dob,
        "raw_mrz": raw_text,
        "backend": backend_used,
        "mrz": mrz_parsed,
    }




