"""Deteccion facial con YOLOv8 entrenado para caras.

Uso basico:

    from src.detector import FaceDetector

    detector = FaceDetector()
    caras = detector.detect("foto.jpg")          # lista de dicts con bbox y conf
    recortes = detector.crop_faces("foto.jpg")   # lista de (cara_np, dict)
"""

from pathlib import Path

import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# Pesos YOLOv8 entrenados para deteccion de caras, publicados en Hugging Face
HF_REPO = "arnabdhar/YOLOv8-Face-Detection"
HF_FILE = "model.pt"


def _load_image(image):
    """Acepta ruta o array BGR (formato OpenCV) y devuelve array BGR."""
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise FileNotFoundError(f"No se pudo leer la imagen: {image}")
        return img
    return image


class FaceDetector:
    def __init__(self, weights=None, conf=0.25, margin=0.25):
        """
        weights: ruta local a un .pt; si es None se descarga de Hugging Face.
        conf:    confianza minima para aceptar una deteccion. Baja (0.25) a
                 proposito: en privacidad es peor perder una cara que
                 detectar alguna de mas.
        margin:  ampliacion relativa de la caja (0.25 = 25% por lado), porque
                 FairFace usa caras con algo de contexto alrededor.
        """
        if weights is None:
            weights = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
        self.model = YOLO(weights)
        self.conf = conf
        self.margin = margin

    def detect(self, image):
        """Devuelve una lista de caras: {"bbox": (x1, y1, x2, y2), "conf": float}.

        "bbox" incluye el margen configurado; "face_bbox" es la caja facial
        original. Ambas estan recortadas a la imagen.
        """
        img = _load_image(image)
        h, w = img.shape[:2]
        result = self.model.predict(img, conf=self.conf, verbose=False)[0]

        faces = []
        for (x1, y1, x2, y2), c in zip(result.boxes.xyxy.cpu().numpy(),
                                       result.boxes.conf.cpu().numpy()):
            face_box = (
                int(max(0, x1)),
                int(max(0, y1)),
                int(min(w, x2)),
                int(min(h, y2)),
            )
            dx, dy = (x2 - x1) * self.margin, (y2 - y1) * self.margin
            box = (
                int(max(0, x1 - dx)),
                int(max(0, y1 - dy)),
                int(min(w, x2 + dx)),
                int(min(h, y2 + dy)),
            )
            faces.append({"bbox": box, "face_bbox": face_box, "conf": float(c)})
        return faces

    def crop_faces(self, image):
        """Devuelve [(recorte_bgr, cara_dict), ...] listo para el clasificador."""
        img = _load_image(image)
        return [(img[y1:y2, x1:x2].copy(), f)
                for f in self.detect(img)
                for (x1, y1, x2, y2) in [f["bbox"]]]

    @staticmethod
    def draw(image, faces, color=(0, 255, 0)):
        """Dibuja las cajas sobre una copia de la imagen (para depurar)."""
        img = _load_image(image).copy()
        for f in faces:
            x1, y1, x2, y2 = f["bbox"]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"{f['conf']:.2f}", (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return img


if __name__ == "__main__":
    # Prueba rapida: python -m src.detector ruta/imagen.jpg
    import sys

    path = sys.argv[1]
    det = FaceDetector()
    caras = det.detect(path)
    print(f"{len(caras)} caras detectadas")
    for c in caras:
        print(c)
    out = Path(path).with_name(Path(path).stem + "_faces.jpg")
    cv2.imwrite(str(out), det.draw(path, caras))
    print(f"Guardado: {out}")
