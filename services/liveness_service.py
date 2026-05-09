from typing import List, Dict, Any

import numpy as np


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Обычное евклидово расстояние между двумя точками."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return (dx * dx + dy * dy) ** 0.5


def _check_movement(landmarks: List[dict]) -> Dict[str, Any]:
    """
    Проверка движения головы по координате носа:
    смотрим смещение между 1 и 3 кадром.
    """
    noses = [(lm["nose"]["x"], lm["nose"]["y"]) for lm in landmarks]
    (x1, y1), (_, _), (x3, y3) = noses

    total_dx = abs(x3 - x1)
    total_dy = abs(y3 - y1)

    print(f">>> movement: total_dx={total_dx:.2f}, total_dy={total_dy:.2f}")

    min_shift = 20.0  # пикселей — можешь потом подкрутить

    if total_dx < min_shift and total_dy < min_shift:
        return {
            "ok": False,
            "status": "fail",
            "reason": "Head movement too small",
            "score": 0,
        }

    return {
        "ok": True,
        "status": "ok",
        "reason": "Sufficient head movement detected",
        "score": 40,
    }


def _check_parallax(landmarks: List[dict]) -> Dict[str, Any]:
    """
    Псевдо-3D: смотрим отношение расстояний nose->leftEye / nose->rightEye.
    При повороте головы ratio должен заметно меняться между кадрами.
    """
    ratios = []

    for lm in landmarks:
        nose = (lm["nose"]["x"], lm["nose"]["y"])
        left_eye = (lm["leftEye"]["x"], lm["leftEye"]["y"])
        right_eye = (lm["rightEye"]["x"], lm["rightEye"]["y"])

        d_left = _dist(nose, left_eye)
        d_right = _dist(nose, right_eye)

        if d_left == 0 or d_right == 0:
            continue

        ratio = d_left / d_right
        ratios.append(ratio)

    if len(ratios) < 2:
        return {
            "ok": False,
            "status": "fail",
            "reason": "Not enough data for parallax",
            "score": 0,
        }

    r_min = min(ratios)
    r_max = max(ratios)
    delta = r_max - r_min

    print(f">>> parallax ratios={ratios}, delta={delta:.4f}")

    # Порог подбирается опытно; пока поставим достаточно жёстко
    if delta < 0.05:
        return {
            "ok": False,
            "status": "fail",
            "reason": "No significant parallax change detected (possible flat object)",
            "score": 0,
        }

    return {
        "ok": True,
        "status": "ok",
        "reason": "Parallax change detected",
        "score": 30,
    }


def _check_direction_consistency(landmarks: List[dict]) -> Dict[str, Any]:
    """
    Проверка, что голова реально поворачивается в одну сторону,
    а не просто дёргается туда-сюда.

    Смотрим знаки смещения носа по X между кадрами.
    """
    noses = [(lm["nose"]["x"], lm["nose"]["y"]) for lm in landmarks]
    (x1, _), (x2, _), (x3, _) = noses

    dx12 = x2 - x1
    dx23 = x3 - x2

    print(f">>> direction: dx12={dx12:.2f}, dx23={dx23:.2f}")

    # Ожидаем смену направления: dx12 и dx23 должны иметь противоположные знаки (для прямо->влево->вправо)
    if dx12 * dx23 > 0:  # Если знаки одинаковы — подозрительно (не соответствует последовательности)
        return {
            "ok": False,
            "status": "fail",
            "reason": "Head direction does not match expected sequence (straight->left->right)",
            "score": 0,
        }

    # Проверяем минимальное смещение между кадрами
    if abs(dx12) < 10 or abs(dx23) < 10:  # Увеличен порог с 5 до 10 для надёжности
        return {
            "ok": False,
            "status": "fail",
            "reason": "Head movement too small between intermediate frames",
            "score": 0,
        }

    return {
        "ok": True,
        "status": "ok",
        "reason": "Head direction looks consistent",
        "score": 30,
    }


def check_liveness(face_images: List[np.ndarray], landmarks: List[dict]) -> Dict[str, Any]:
    """
    Главная функция liveness:
    - face_images сейчас нужны только для совместимости сигнатуры, внутри НЕ используются.
    - landmarks — список из 3 словарей вида:
        {
          "nose": { "x": ..., "y": ... },
          "leftEye": { "x": ..., "y": ... },
          "rightEye": { "x": ..., "y": ... }
        }
    """
    if len(face_images) != 3:
        return {
            "ok": False,
            "reason": "Exactly 3 photos are required for liveness check",
            "checks": {},
            "score": 0,
        }

    if len(landmarks) != 3:
        return {
            "ok": False,
            "reason": "Exactly 3 landmarks sets are required",
            "checks": {},
            "score": 0,
        }

    # Быстрая валидация структуры landmarks
    for i, lm in enumerate(landmarks, start=1):
        if not all(k in lm for k in ("nose", "leftEye", "rightEye")):
            return {
                "ok": False,
                "reason": f"Invalid landmarks structure on photo {i}",
                "checks": {},
                "score": 0,
            }

    checks_results: Dict[str, Dict[str, str]] = {}

    # --- 1. Движение головы ---
    movement_res = _check_movement(landmarks)
    checks_results["movement"] = {
        "status": movement_res["status"],
        "reason": movement_res["reason"],
    }
    if not movement_res["ok"]:
        return {
            "ok": False,
            "reason": movement_res["reason"],
            "checks": checks_results,
            "score": movement_res["score"],
        }

    # --- 2. Parallax ---
    parallax_res = _check_parallax(landmarks)
    checks_results["parallax"] = {
        "status": parallax_res["status"],
        "reason": parallax_res["reason"],
    }
    if not parallax_res["ok"]:
        return {
            "ok": False,
            "reason": parallax_res["reason"],
            "checks": checks_results,
            "score": movement_res["score"] + parallax_res["score"],
        }

    # --- 3. Направление движения ---
    dir_res = _check_direction_consistency(landmarks)
    checks_results["direction"] = {
        "status": dir_res["status"],
        "reason": dir_res["reason"],
    }

    total_score = movement_res["score"] + parallax_res["score"] + dir_res["score"]

    pass_threshold = 60  # можно подкрутить

    ok = total_score >= pass_threshold and all(
        r["status"] != "fail" for r in [movement_res, parallax_res, dir_res]
    )

    return {
        "ok": ok,
        "reason": "Liveness passed" if ok else "Liveness suspicious/failed",
        "score": total_score,
        "checks": checks_results,
    }
