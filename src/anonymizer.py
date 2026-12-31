"""Anonimizacion de regiones faciales en imagenes BGR de OpenCV."""

import cv2


def pixelate_region(image, bbox, pixel_size=12):
    """Pixeliza una caja (x1, y1, x2, y2) y devuelve la imagen modificada."""
    x1, y1, x2, y2 = (int(value) for value in bbox)
    h, w = image.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x1 >= x2 or y1 >= y2:
        return image
    if pixel_size < 1:
        raise ValueError("pixel_size debe ser al menos 1")

    roi = image[y1:y2, x1:x2]
    small_w = max(1, (x2 - x1) // pixel_size)
    small_h = max(1, (y2 - y1) // pixel_size)
    pixelated = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    image[y1:y2, x1:x2] = cv2.resize(
        pixelated, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST
    )
    return image