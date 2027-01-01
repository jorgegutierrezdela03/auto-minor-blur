"""App web (Gradio) de Auto Minor Blur: sube una foto y pixela las caras de menores."""

import cv2
import gradio as gr

from src.age_classifier import PIPELINE_THRESHOLDS, AgeClassifier
from src.anonymizer import pixelate_region
from src.detector import FaceDetector
from src.preprocess import preprocess_face

# Los modelos se cargan una sola vez, al arrancar la app
detector = FaceDetector()
classifier = AgeClassifier()

NIVELES = {
    "Recall 85 % (pixela menos adultos)": PIPELINE_THRESHOLDS["recall85"],
    "Recall 90 % (recomendado)": PIPELINE_THRESHOLDS["recall90"],
    "Recall 95 % (mas prudente)": PIPELINE_THRESHOLDS["recall95"],
}
NIVEL_DEFECTO = "Recall 90 % (recomendado)"


def anonimizar(imagen_rgb, nivel):
    if imagen_rgb is None:
        raise gr.Error("Sube una imagen primero.")
    img = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)  # Gradio da RGB; OpenCV usa BGR
    umbral = NIVELES[nivel]
    filas = []
    caras = sorted(detector.detect(img), key=lambda d: d["face_bbox"][0])
    for i, det in enumerate(caras, start=1):
        bbox = det["face_bbox"]
        cara, calidad = preprocess_face(img, bbox)
        p = float(classifier.predict_proba([cara])[0])
        pixelar = p >= umbral or not calidad["ok"]
        if pixelar:
            pixelate_region(img, bbox)
        motivo = ("menor" if p >= umbral else "calidad insuficiente") if pixelar else "adulto"
        filas.append([i, round(p, 3), "Pixelada" if pixelar else "Visible", motivo,
                      ", ".join(calidad["reasons"]) or "-"])
    resumen = f"{len(caras)} caras detectadas, {sum(f[2] == 'Pixelada' for f in filas)} pixeladas (umbral {umbral:.3f})."
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), filas, resumen


demo = gr.Interface(
    fn=anonimizar,
    inputs=[
        gr.Image(label="Foto", type="numpy"),
        gr.Radio(list(NIVELES), value=NIVEL_DEFECTO, label="Sensibilidad"),
    ],
    outputs=[
        gr.Image(label="Resultado"),
        gr.Dataframe(headers=["Cara", "P(menor)", "Decision", "Motivo", "Calidad"],
                     label="Caras detectadas (de izquierda a derecha)"),
        gr.Textbox(label="Resumen"),
    ],
    title="Auto Minor Blur",
    description=(
        "Detecta caras con YOLO, estima con un EfficientNet-B0 entrenado en FairFace "
        "si son de menores y las pixela. Las caras demasiado pequenas o borrosas se "
        "pixelan por precaucion."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
