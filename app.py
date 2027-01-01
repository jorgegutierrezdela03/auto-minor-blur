"""CLI para anonimizar imagenes y videos."""

import argparse
from pathlib import Path

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


def _parser():
    parser = argparse.ArgumentParser(
        description="Detecta caras, clasifica menores y pixeliza las regiones."
    )
    parser.add_argument("input", type=Path, help="Imagen o video de entrada")
    parser.add_argument("-o", "--output", type=Path, help="Ruta de salida")
    parser.add_argument("--threshold", type=float, help="Umbral provisional de P(menor)")
    parser.add_argument("--track-vote-percent", type=float, default=10.0,
                        help="Porcentaje minimo de votos de menor para pixelar un track")
    parser.add_argument("--short-track-inference-limit", type=int, default=3,
                        help="Con menos inferencias, basta un voto de menor")
    parser.add_argument("--no-tta", action="store_true",
                        help="Desactivar el promedio con la cara volteada (mas rapido)")
    parser.add_argument("--device", default="cpu", help="Dispositivo PyTorch, p. ej. cpu o cuda")
    parser.add_argument("--model-weights", type=Path, help="Ruta al modelo .pkl entrenado")
    parser.add_argument("--model-label",
                        help="Nombre del modelo para identificarlo en la auditoria")
    parser.add_argument("--detector-weights", type=Path, help="Ruta local a pesos YOLO")
    parser.add_argument("--detector-confidence", type=float, default=0.25,
                        help="Confianza minima del detector (bajarla puede recuperar caras)")
    parser.add_argument("--padding", type=float, default=0.50,
                        help="Padding relativo por lado del recorte de clasificacion")
    parser.add_argument("--pixel-size", type=int, default=12,
                        help="Tamano aproximado de los bloques de pixelado")
    parser.add_argument("--detection-interval", type=int, default=5,
                        help="Detectar cada N fotogramas del video")
    parser.add_argument("--classification-interval", type=int, default=15,
                        help="Volver a clasificar un track cada N fotogramas")
    parser.add_argument("--max-track-gap", type=float, default=1.0,
                        help="Segundos para mantener un track durante una oclusion")
    parser.add_argument("--drop-audio", action="store_true",
                        help="Descartar el audio; por defecto se conserva con FFmpeg")
    parser.add_argument("--audit", action="store_true",
                        help="Generar video anotado y CSV de diagnostico en vez de pixelar")
    parser.add_argument("--audit-csv", type=Path,
                        help="Ruta del CSV (solo con --audit; por defecto junto al video)")
    return parser


def main():
    args = _parser().parse_args()
    input_path = args.input
    if not input_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de entrada: {input_path}")
    extension = input_path.suffix.lower()
    if extension not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        raise ValueError(f"Formato no admitido: {extension or '(sin extension)'}")
    if args.audit and extension in IMAGE_EXTENSIONS:
        raise ValueError("--audit requiere un video; para imagenes usa el modo normal")
    if args.audit_csv and not args.audit:
        raise ValueError("--audit-csv solo se puede usar junto con --audit")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        raise ValueError("--threshold debe estar entre 0 y 1")
    if not 0 <= args.track_vote_percent <= 100:
        raise ValueError("--track-vote-percent debe estar entre 0 y 100")
    if args.short_track_inference_limit < 1:
        raise ValueError("--short-track-inference-limit debe ser >= 1")
    if not 0 <= args.detector_confidence <= 1:
        raise ValueError("--detector-confidence debe estar entre 0 y 1")
    if args.padding < 0:
        raise ValueError("--padding no puede ser negativo")
    if args.pixel_size < 1:
        raise ValueError("--pixel-size debe ser al menos 1")
    if args.detection_interval < 1 or args.classification_interval < 1:
        raise ValueError("Los intervalos de deteccion y clasificacion deben ser >= 1")
    if args.max_track_gap < 0:
        raise ValueError("--max-track-gap no puede ser negativo")
    output_path = args.output or input_path.with_name(
        f"{input_path.stem}_{'audit' if args.audit else 'anonymized'}{input_path.suffix}"
    )

    from src.age_classifier import AgeClassifier
    from src.detector import FaceDetector
    from src.pipeline import process_image, process_video

    detector = FaceDetector(
        weights=args.detector_weights, conf=args.detector_confidence
    )
    classifier_options = {"weights": args.model_weights, "device": args.device,
                          "tta": not args.no_tta}
    if args.threshold is not None:
        classifier_options["threshold"] = args.threshold
    classifier = AgeClassifier(**classifier_options)
    threshold = classifier.threshold
    if input_path.suffix.lower() in IMAGE_EXTENSIONS:
        result = process_image(
            input_path, output_path, detector, classifier, threshold=threshold,
            padding=args.padding, pixel_size=args.pixel_size,
        )
        print(
            f"Imagen guardada en {output_path}: {result['anonymized']} de "
            f"{result['faces']} caras pixeladas (umbral {threshold:.6f})."
        )
        return

    result = process_video(
        input_path, output_path, detector, classifier, threshold=threshold,
        detection_interval=args.detection_interval,
        classification_interval=args.classification_interval,
        max_track_gap_seconds=args.max_track_gap, padding=args.padding,
        pixel_size=args.pixel_size, preserve_audio=not args.drop_audio,
        audit=args.audit, audit_csv_path=args.audit_csv,
        track_vote_percent=args.track_vote_percent,
        short_track_inference_limit=args.short_track_inference_limit,
        model_label=(
            args.model_label
            or (args.model_weights.stem if args.model_weights else "cv_menores_mc_bin")
        ),
    )
    if args.audit:
        print(
            f"Auditoria guardada: video {output_path}, CSV {result['audit_csv']}. "
            f"{result['tracks']} tracks; {result['anonymized_tracks']} marcados "
            f"para anonimizar ({args.track_vote_percent:g}% votos; "
            f"<{args.short_track_inference_limit} inferencias: 1 voto; "
            f"umbral por inferencia {threshold:.6f})."
        )
    else:
        print(
            f"Video guardado en {output_path}: {result['anonymized_tracks']} de "
            f"{result['tracks']} tracks pixelados en {result['frames']} fotogramas "
            f"({args.track_vote_percent:g}% votos; "
            f"<{args.short_track_inference_limit} inferencias: 1 voto; "
            f"umbral por inferencia "
            f"{threshold:.6f})."
        )


if __name__ == "__main__":
    main()