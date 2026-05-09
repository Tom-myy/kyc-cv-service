import io
from typing import Tuple

import numpy as np
from PIL import Image
from fastapi import UploadFile
import cv2


def decode_upload_to_rgb(file: UploadFile) -> np.ndarray:
    """
    Чтение UploadFile → numpy array (RGB, uint8)
    """
    bytes_data = file.file.read()
    image = Image.open(io.BytesIO(bytes_data)).convert("RGB")
    image_np = np.array(image)

    print(">>> decode_upload_to_rgb: image shape:", image_np.shape)
    return image_np


def rgb_to_bgr(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


def to_gray(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def resize_keep_aspect(img: np.ndarray, max_width: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    scale = max_width / w
    new_w = max_width
    new_h = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized
#     return np.clip(sharpened, 0, 255).astype(np.uint8)
