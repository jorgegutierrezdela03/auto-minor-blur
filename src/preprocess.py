"""Preprocesado clasico de las caras detectadas, antes del clasificador de edad.

Tres pasos, todos con OpenCV:

1. square_crop   Recorte cuadrado alrededor de la caja de YOLO. Las caras de
                 FairFace son cuadradas; un recorte rectangular se deformaria
                 al redimensionarlo para la red.
2. check_quality Tamano minimo y nitidez (varianza del Laplaciano). Una cara
                 demasiado pequena o borrosa no se puede clasificar con
                 fiabilidad: la politica es desenfocarla siempre.
3. apply_clahe   Ecualizacion adaptativa del contraste (opcional, desactivada
                 por defecto): el modelo se entreno sin ella, asi que hay que
                 comprobar con validacion si ayuda o perjudica.

Uso:

    from src.preprocess import preprocess_face
    face, info = preprocess_face(img_bgr, bbox)
    if not info["ok"]:
        ...  # desenfocar por precaucion
"""

import cv2

MIN_FACE_PX = 40      # lado minimo (px) de la caja para intentar clasificar
MIN_SHARPNESS = 30.0  # varianza del Laplaciano minima (medida a 112x112)


def square_crop(image, bbox, padding=0.0):
    """Recorta un cuadrado centrado en la caja y añade padding relativo por lado.

    Si el cuadrado se sale de la imagen, se rellena con negro en vez de
    desplazarlo, para que la cara siga centrada.
    """
    sx1, sy1, sx2, sy2 = square_crop_bbox(bbox, padding)

    h, w = image.shape[:2]
    pad_l, pad_t = max(0, -sx1), max(0, -sy1)
    pad_r, pad_b = max(0, sx2 - w), max(0, sy2 - h)
    crop = image[max(0, sy1):min(h, sy2), max(0, sx1):min(w, sx2)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r,
                                  cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return crop


def square_crop_bbox(bbox, padding=0.0):
    """Devuelve los limites del recorte cuadrado, incluso si salen de la imagen."""
    if padding < 0:
        raise ValueError("padding no puede ser negativo")
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(1, int(round(max(x2 - x1, y2 - y1) * (1 + 2 * padding))))
    sx1, sy1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return sx1, sy1, sx1 + side, sy1 + side


def sharpness(face):
    """Varianza del Laplaciano en gris, a tamano fijo para que no dependa
    de la resolucion del recorte. Valores bajos = imagen borrosa."""
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def check_quality(face, bbox, min_px=MIN_FACE_PX, min_sharp=MIN_SHARPNESS):
    """Devuelve {"ok": bool, "size": px, "sharpness": float, "reasons": [...]}."""
    x1, y1, x2, y2 = bbox
    size = min(x2 - x1, y2 - y1)
    sharp = sharpness(face)
    reasons = []
    if size < min_px:
        reasons.append(f"cara pequena ({size}px < {min_px}px)")
    if sharp < min_sharp:
        reasons.append(f"cara borrosa (nitidez {sharp:.0f} < {min_sharp:.0f})")
    return {"ok": not reasons, "size": size, "sharpness": sharp, "reasons": reasons}


def apply_clahe(face, clip_limit=2.0, tile=8):
    """CLAHE solo sobre la luminancia (canal L de LAB), sin alterar el color."""
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


# Padding elegido con FairFace valid (recortes YOLO, 5.477 caras): 0.5 dio la
# mejor PR-AUC (0.909) frente a 0.0 (0.824) y 1.25 (0.817).
DEFAULT_PADDING = 0.50


def preprocess_face(image, bbox, use_clahe=False, padding=DEFAULT_PADDING):
    """Recorte cuadrado con padding FairFace + control de calidad (+ CLAHE).

    image: imagen completa en BGR (OpenCV). bbox: (x1, y1, x2, y2) del detector.
    padding=0.5 por lado sobre la caja de YOLO es el recorte que mas se parece
    a las imagenes de FairFace (elegido en validacion); no alinea landmarks.
    Devuelve (cara_bgr, info). La nitidez se mide sobre el recorte sin padding.
    """
    face = square_crop(image, bbox, padding=padding)
    quality_face = square_crop(image, bbox)
    info = check_quality(quality_face, bbox)
    if use_clahe:
        face = apply_clahe(face)
    return face, info
