from typing import Tuple

import numpy as np


def variance_of_diff(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Простейшая метрика изменения текстуры: дисперсия разности.
    """
    diff = img1.astype("float32") - img2.astype("float32")
    var = float(np.var(diff))
    return var


def brightness_mean(img: np.ndarray) -> float:
    return float(np.mean(img))


def brightness_bands_stats(face_gray: np.ndarray, bands: int = 3) -> Tuple[float, ...]:
    """
    Делим лицо на горизонтальные полосы и считаем среднюю яркость по каждой.
    """
    h, w = face_gray.shape[:2]
    band_h = h // bands
    means = []
    for i in range(bands):
        y1 = i * band_h
        y2 = h if i == bands - 1 else (i + 1) * band_h
        region = face_gray[y1:y2, :]
        means.append(brightness_mean(region))
    return tuple(means)


def edge_similarity(edge1: np.ndarray, edge2: np.ndarray) -> float:
    """
    Оценка похожести карт границ:
    |E1 ∧ E2| / |E1 ∨ E2|
    """
    e1 = edge1 > 0
    e2 = edge2 > 0
    union = (e1 | e2).sum()
    if union == 0:
        return 0.0
    inter = (e1 & e2).sum()
    return float(inter / union)
