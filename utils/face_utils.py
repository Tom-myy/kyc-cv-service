from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple

import numpy as np
import cv2
import face_recognition
import math


@dataclass
class FrameData:
    rgb: np.ndarray
    bgr: np.ndarray
    gray: np.ndarray
    face_box: Tuple[int, int, int, int]  # (top, right, bottom, left)
    landmarks: Dict[str, Any]
    face_region_gray: np.ndarray
    edges: np.ndarray
    nose: Tuple[float, float]
    left_jaw: Tuple[float, float]
    right_jaw: Tuple[float, float]


def _get_first_face_box_and_landmarks(rgb_img: np.ndarray) -> Optional[Tuple[Tuple[int, int, int, int], Dict[str, Any]]]:
    locations = face_recognition.face_locations(rgb_img)
    if not locations:
        return None

    landmarks_list = face_recognition.face_landmarks(rgb_img)
    if not landmarks_list:
        return None

    return locations[0], landmarks_list[0]


def _get_nose_point(landmarks: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    points = landmarks.get("nose_tip")
    if not points:
        return None
    avg_x = sum(p[0] for p in points) / len(points)
    avg_y = sum(p[1] for p in points) / len(points)
    return avg_x, avg_y


def _get_jaw_points(landmarks: Dict[str, Any]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    chin = landmarks.get("chin")
    if not chin or len(chin) < 2:
        return None
    left = chin[0]
    right = chin[-1]
    return (float(left[0]), float(left[1])), (float(right[0]), float(right[1]))


def _crop_face_region_gray(gray_img: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    top, right, bottom, left = box
    h, w = gray_img.shape[:2]

    top = max(0, top)
    left = max(0, left)
    bottom = min(h, bottom)
    right = min(w, right)

    face_region = gray_img[top:bottom, left:right]
    if face_region.size == 0:
        return gray_img  # fallback, but this is unlikely

    resized = cv2.resize(face_region, (128, 128), interpolation=cv2.INTER_AREA)
    return resized


def build_frame_data(rgb_img: np.ndarray) -> Optional[FrameData]:
    """
    Готовит все данные по одному кадру.
    Возвращает None, если не нашли лицо / landmarks.
    """
    rgb_img = rgb_img.copy()
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    face_info = _get_first_face_box_and_landmarks(rgb_img)
    if face_info is None:
        print(">>> build_frame_data: no face / landmarks")
        return None

    face_box, landmarks = face_info
    nose = _get_nose_point(landmarks)
    jaw_points = _get_jaw_points(landmarks)

    if nose is None or jaw_points is None:
        print(">>> build_frame_data: nose or jaw not found")
        return None

    left_jaw, right_jaw = jaw_points
    face_region_gray = _crop_face_region_gray(gray, face_box)
    edges = cv2.Canny(face_region_gray, 100, 200)

    return FrameData(
        rgb=rgb_img,
        bgr=bgr,
        gray=gray,
        face_box=face_box,
        landmarks=landmarks,
        face_region_gray=face_region_gray,
        edges=edges,
        nose=nose,
        left_jaw=left_jaw,
        right_jaw=right_jaw,
    )


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
