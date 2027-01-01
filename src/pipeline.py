"""Procesamiento offline de imagenes y videos para anonimizar caras de menores."""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


BBox = tuple[int, int, int, int]


@dataclass
class TrackObservation:
    frame_index: int
    bbox: BBox
    detector_confidence: float | None = None
    overlap_iou: float = 0.0
    inference_probability: float | None = None
    last_probability: float | None = None
    mean_probability: float | None = None
    inference_count: int = 0
    minor_votes: int = 0
    last_inference_frame: int | None = None
    quality_checked: bool = False
    quality_frame_index: int | None = None
    quality_ok: bool | None = None
    quality_reasons: tuple[str, ...] = ()
    quality_size: int | None = None
    sharpness: float | None = None


@dataclass
class FaceTrack:
    track_id: int
    observations: list[TrackObservation] = field(default_factory=list)
    probabilities: list[float] = field(default_factory=list)
    probability_sum: float = 0.0
    minor_votes_total: int = 0
    force_anonymize: bool = False
    last_classified_frame: int = -1
    last_probability: float | None = None
    last_inference_frame: int | None = None
    latest_quality_ok: bool | None = None
    latest_quality_frame: int | None = None
    latest_quality_reasons: tuple[str, ...] = ()
    latest_quality_size: int | None = None
    latest_sharpness: float | None = None

    @property
    def last_seen_frame(self):
        return self.observations[-1].frame_index

    def should_anonymize(self, vote_percent, short_track_inference_limit):
        if self.force_anonymize or not self.probabilities:
            return True
        if len(self.probabilities) < short_track_inference_limit:
            return self.minor_votes_total > 0
        return (
            100 * self.minor_votes_total / len(self.probabilities)
            >= vote_percent
        )

    def bbox_at(self, frame_index):
        """Interpola las cajas observadas para cubrir los fotogramas intermedios."""
        left, right = 0, len(self.observations)
        while left < right:
            middle = (left + right) // 2
            if self.observations[middle].frame_index <= frame_index:
                left = middle + 1
            else:
                right = middle
        right = left
        if right == 0:
            return self.observations[0].bbox
        if right == len(self.observations):
            return self.observations[-1].bbox

        obs_a = self.observations[right - 1]
        obs_b = self.observations[right]
        frame_a, box_a = obs_a.frame_index, obs_a.bbox
        frame_b, box_b = obs_b.frame_index, obs_b.bbox
        ratio = (frame_index - frame_a) / (frame_b - frame_a)
        return tuple(
            round(a + (b - a) * ratio) for a, b in zip(box_a, box_b)
        )

    def observation_at(self, frame_index):
        """Devuelve el estado mas reciente observado hasta el fotograma indicado."""
        left, right = 0, len(self.observations)
        while left < right:
            middle = (left + right) // 2
            if self.observations[middle].frame_index <= frame_index:
                left = middle + 1
            else:
                right = middle
        return self.observations[max(0, left - 1)]

    def decision_reason(self, vote_percent, short_track_inference_limit):
        if self.force_anonymize:
            return "low_quality"
        if not self.probabilities:
            return "no_valid_inference"
        if len(self.probabilities) < short_track_inference_limit:
            return (
                "short_track_has_minor_vote"
                if self.minor_votes_total else "short_track_no_minor_votes"
            )
        if self.should_anonymize(vote_percent, short_track_inference_limit):
            return "vote_rate_at_or_above_threshold"
        return "vote_rate_below_threshold"


def _intersection_over_union(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _association_cost(previous, current):
    iou = _intersection_over_union(previous, current)
    center_a = ((previous[0] + previous[2]) / 2, (previous[1] + previous[3]) / 2)
    center_b = ((current[0] + current[2]) / 2, (current[1] + current[3]) / 2)
    scale = max(
        1.0,
        math.hypot(previous[2] - previous[0], previous[3] - previous[1]),
        math.hypot(current[2] - current[0], current[3] - current[1]),
    )
    distance = math.dist(center_a, center_b) / scale
    if iou < 0.05 and distance > 1.0:
        return None
    return 1 - iou + distance


def _match_detections(detections, tracks, frame_index, max_gap):
    """Asocia detecciones a tracks por solapamiento y distancia entre centros."""
    candidates = []
    for detection_index, detection in enumerate(detections):
        box = detection.get("face_bbox", detection["bbox"])
        for track in tracks.values():
            if frame_index - track.last_seen_frame > max_gap:
                continue
            cost = _association_cost(track.observations[-1].bbox, box)
            if cost is not None:
                candidates.append((cost, track.track_id, detection_index))

    matches = {}
    used_tracks = set()
    used_detections = set()
    for _, track_id, detection_index in sorted(candidates):
        if track_id not in used_tracks and detection_index not in used_detections:
            matches[detection_index] = track_id
            used_tracks.add(track_id)
            used_detections.add(detection_index)
    return matches


def _classification_due(track, frame_index, interval):
    return (
        track.last_classified_frame < 0
        or frame_index - track.last_classified_frame >= interval
    )


def _face_box(detection):
    return tuple(int(value) for value in detection.get("face_bbox", detection["bbox"]))


def _probability(value):
    probability = float(value)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"El clasificador devolvio una probabilidad invalida: {probability}")
    return probability


def process_image(input_path, output_path, detector, classifier, threshold=None,
                  padding=0.50, pixel_size=12):
    """Procesa una imagen y pixeliza las caras menores o no clasificables."""
    import cv2

    from src.anonymizer import pixelate_region
    from src.preprocess import preprocess_face

    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("La imagen de salida debe ser distinta de la imagen original")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("threshold debe estar entre 0 y 1")
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("padding debe ser finito y no negativo")
    if pixel_size < 1:
        raise ValueError("pixel_size debe ser al menos 1")
    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {input_path}")

    threshold = classifier.threshold if threshold is None else threshold
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold debe ser finito y estar entre 0 y 1")
    detections = detector.detect(image)
    anonymized = 0
    for detection in detections:
        bbox = _face_box(detection)
        face, quality = preprocess_face(image, bbox, padding=padding)
        if not quality["ok"]:
            pixelate_region(image, bbox, pixel_size)
            anonymized += 1
            continue
        probability = _probability(classifier.predict_proba([face])[0])
        if probability >= threshold:
            pixelate_region(image, bbox, pixel_size)
            anonymized += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"No se pudo guardar la imagen: {output_path}")
    return {"faces": len(detections), "anonymized": anonymized}


def _collect_tracks(input_path, detector, classifier, detection_interval,
                    classification_interval, max_track_gap, padding, threshold):
    import cv2

    from src.preprocess import preprocess_face

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"No se pudo abrir el video: {input_path}")

    tracks = {}
    detection_counts = {}
    next_track_id = 1
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % detection_interval:
                detection_counts[frame_index] = None
                frame_index += 1
                continue

            detections = detector.detect(frame)
            detection_counts[frame_index] = len(detections)
            matches = _match_detections(detections, tracks, frame_index, max_track_gap)
            overlap_by_detection = [
                max(
                    (
                        _intersection_over_union(_face_box(detection), _face_box(other))
                        for other_index, other in enumerate(detections)
                        if other_index != detection_index
                    ),
                    default=0.0,
                )
                for detection_index, detection in enumerate(detections)
            ]
            pending = []
            frame_observations = []
            for detection_index, detection in enumerate(detections):
                track_id = matches.get(detection_index)
                if track_id is None:
                    track_id = next_track_id
                    next_track_id += 1
                    tracks[track_id] = FaceTrack(track_id)

                track = tracks[track_id]
                bbox = _face_box(detection)
                confidence = detection.get("conf")
                observation = TrackObservation(
                    frame_index=frame_index,
                    bbox=bbox,
                    detector_confidence=(
                        float(confidence) if confidence is not None else None
                    ),
                    overlap_iou=overlap_by_detection[detection_index],
                )
                track.observations.append(observation)
                frame_observations.append((track, observation))
                if not _classification_due(track, frame_index, classification_interval):
                    continue

                track.last_classified_frame = frame_index
                observation.quality_checked = True
                face, quality = preprocess_face(frame, bbox, padding=padding)
                track.latest_quality_ok = bool(quality["ok"])
                track.latest_quality_frame = frame_index
                track.latest_quality_reasons = tuple(quality["reasons"])
                track.latest_quality_size = int(quality["size"])
                track.latest_sharpness = float(quality["sharpness"])
                if quality["ok"]:
                    pending.append((track, observation, face))
                else:
                    track.force_anonymize = True

            if pending:
                probabilities = classifier.predict_proba(
                    [face for _, _, face in pending]
                )
                if len(probabilities) != len(pending):
                    raise ValueError("El clasificador devolvio un numero inesperado de predicciones")
                for (track, observation, _), probability in zip(pending, probabilities):
                    probability = _probability(probability)
                    track.probabilities.append(probability)
                    track.probability_sum += probability
                    if probability >= threshold:
                        track.minor_votes_total += 1
                    track.last_probability = probability
                    track.last_inference_frame = frame_index
                    observation.inference_probability = probability

            for track, observation in frame_observations:
                observation.last_probability = track.last_probability
                observation.mean_probability = (
                    track.probability_sum / len(track.probabilities)
                    if track.probabilities else None
                )
                observation.inference_count = len(track.probabilities)
                observation.minor_votes = track.minor_votes_total
                observation.last_inference_frame = track.last_inference_frame
                observation.quality_frame_index = track.latest_quality_frame
                observation.quality_ok = track.latest_quality_ok
                observation.quality_reasons = track.latest_quality_reasons
                observation.quality_size = track.latest_quality_size
                observation.sharpness = track.latest_sharpness
            frame_index += 1
    finally:
        capture.release()

    if frame_index == 0:
        raise ValueError(f"El video no contiene fotogramas legibles: {input_path}")
    return tracks, frame_index, detection_counts


def _write_anonymized_video(input_path, video_path, output_path, tracks, frame_count,
                            fps, width, height, pixel_size, vote_percent,
                            short_track_inference_limit, preserve_audio):
    import cv2

    from src.anonymizer import pixelate_region

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"No se pudo reabrir el video: {input_path}")
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"No se pudo crear el video temporal: {video_path}")

    active_tracks = []
    starts = {}
    for track in tracks.values():
        if track.should_anonymize(vote_percent, short_track_inference_limit):
            start = track.observations[0].frame_index
            starts.setdefault(start, []).append(track)

    frame_index = 0
    try:
        while frame_index < frame_count:
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Lectura incompleta del video en el fotograma {frame_index}")
            if frame.shape[1] != width or frame.shape[0] != height:
                raise ValueError("Las dimensiones del video cambiaron entre pasadas")

            active_tracks.extend(starts.get(frame_index, ()))
            for track in active_tracks:
                pixelate_region(frame, track.bbox_at(frame_index), pixel_size)
            writer.write(frame)
            active_tracks = [
                track for track in active_tracks
                if track.last_seen_frame != frame_index
            ]
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    _finalize_video(input_path, video_path, output_path, preserve_audio)


def _finalize_video(input_path, video_path, output_path, preserve_audio):
    if preserve_audio:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError(
                "No se encontro ffmpeg. Instala FFmpeg para conservar el audio, "
                "o ejecuta la aplicacion con --drop-audio."
            )
        command = [
            ffmpeg, "-y", "-i", str(video_path), "-i", str(input_path),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac",
            "-b:a", "192k", str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            details = result.stderr[-2000:] if result.stderr else "sin detalles"
            raise RuntimeError(f"FFmpeg no pudo conservar el audio: {details}")
    else:
        shutil.copy2(video_path, output_path)


def _decision_label(track, vote_percent, short_track_inference_limit):
    if track.force_anonymize or not track.probabilities:
        return "UNCERTAIN / ANON"
    if len(track.probabilities) < short_track_inference_limit:
        return (
            "SHORT ANON"
            if track.should_anonymize(
                vote_percent, short_track_inference_limit
            )
            else "SHORT KEEP"
        )
    return (
        "FINAL MINOR"
        if track.should_anonymize(vote_percent, short_track_inference_limit)
        else "FINAL ADULT"
    )


def _write_audit_csv(csv_path, tracks, detection_counts, frame_count, fps,
                     width, height, padding, threshold, vote_percent,
                     short_track_inference_limit, run_metadata=None):
    from src.preprocess import square_crop_bbox

    by_frame = {}
    for track in tracks.values():
        for observation in track.observations:
            by_frame.setdefault(observation.frame_index, []).append((track, observation))

    columns = [
        "row_type", "frame", "timestamp_seconds", "detection_ran",
        "model_label", "detector_confidence_threshold", "detection_interval",
        "classification_interval", "max_track_gap_seconds", "padding",
        "detections_in_frame", "track_id", "x1", "y1", "x2", "y2",
        "bbox_width", "bbox_height", "bbox_aspect_ratio",
        "detector_confidence", "overlap_max_iou", "crop_x1", "crop_y1",
        "crop_x2", "crop_y2", "crop_clipped", "quality_checked_this_frame",
        "quality_frame", "frames_since_quality_check", "quality_ok_latest",
        "quality_size_px", "sharpness_latest",
        "quality_reasons_latest", "p_minor_this_frame", "p_minor_latest",
        "p_minor_mean", "minor_votes", "inference_count", "vote_rate",
        "p_minor_final_mean", "final_minor_votes", "final_inference_count",
        "final_vote_rate",
        "frames_since_inference", "inference_minor_threshold",
        "track_vote_percent", "short_track_inference_limit", "track_decision",
        "decision_reason", "forced_anonymize",
    ]
    with Path(csv_path).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for frame_index in range(frame_count):
            count = detection_counts[frame_index]
            common = {
                "frame": frame_index,
                "timestamp_seconds": round(frame_index / fps, 4),
                "detection_ran": count is not None,
                "detections_in_frame": count,
                **(run_metadata or {}),
            }
            frame_observations = by_frame.get(frame_index, [])
            if not frame_observations:
                writer.writerow({"row_type": "frame", **common})
                continue

            for track, observation in frame_observations:
                x1, y1, x2, y2 = observation.bbox
                crop_x1, crop_y1, crop_x2, crop_y2 = square_crop_bbox(
                    observation.bbox, padding
                )
                outside = (
                    crop_x1 < 0 or crop_y1 < 0
                    or crop_x2 > width or crop_y2 > height
                )
                votes = observation.minor_votes
                count_inferences = observation.inference_count
                writer.writerow({
                    "row_type": "face",
                    **common,
                    "track_id": track.track_id,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "bbox_width": x2 - x1,
                    "bbox_height": y2 - y1,
                    "bbox_aspect_ratio": (
                        round((x2 - x1) / (y2 - y1), 4) if y2 > y1 else ""
                    ),
                    "detector_confidence": observation.detector_confidence,
                    "overlap_max_iou": round(observation.overlap_iou, 4),
                    "crop_x1": crop_x1,
                    "crop_y1": crop_y1,
                    "crop_x2": crop_x2,
                    "crop_y2": crop_y2,
                    "crop_clipped": outside,
                    "quality_checked_this_frame": observation.quality_checked,
                    "quality_frame": observation.quality_frame_index,
                    "frames_since_quality_check": (
                        frame_index - observation.quality_frame_index
                        if observation.quality_frame_index is not None else ""
                    ),
                    "quality_ok_latest": observation.quality_ok,
                    "quality_size_px": observation.quality_size,
                    "sharpness_latest": observation.sharpness,
                    "quality_reasons_latest": "|".join(observation.quality_reasons),
                    "p_minor_this_frame": observation.inference_probability,
                    "p_minor_latest": observation.last_probability,
                    "p_minor_mean": observation.mean_probability,
                    "minor_votes": votes,
                    "inference_count": count_inferences,
                    "vote_rate": (
                        round(votes / count_inferences, 4)
                        if count_inferences else ""
                    ),
                    "p_minor_final_mean": (
                        track.probability_sum / len(track.probabilities)
                        if track.probabilities else ""
                    ),
                    "final_minor_votes": track.minor_votes_total,
                    "final_inference_count": len(track.probabilities),
                    "final_vote_rate": (
                        round(
                            track.minor_votes_total / len(track.probabilities), 4
                        )
                        if track.probabilities else ""
                    ),
                    "frames_since_inference": (
                        frame_index - observation.last_inference_frame
                        if observation.last_inference_frame is not None else ""
                    ),
                    "inference_minor_threshold": threshold,
                    "track_vote_percent": vote_percent,
                    "short_track_inference_limit": short_track_inference_limit,
                    "track_decision": (
                        "ANONYMIZE"
                        if track.should_anonymize(
                            vote_percent, short_track_inference_limit
                        )
                        else "KEEP_SHORT"
                        if len(track.probabilities) < short_track_inference_limit
                        else "KEEP"
                    ),
                    "decision_reason": track.decision_reason(
                        vote_percent, short_track_inference_limit
                    ),
                    "forced_anonymize": track.force_anonymize,
                })


def _clip_box(bbox, width, height):
    x1, y1, x2, y2 = bbox
    return (
        max(0, min(width - 1, x1)),
        max(0, min(height - 1, y1)),
        max(0, min(width - 1, x2)),
        max(0, min(height - 1, y2)),
    )


def _draw_audit_track(frame, track, frame_index, vote_percent,
                      short_track_inference_limit, padding):
    import cv2

    from src.preprocess import square_crop_bbox

    height, width = frame.shape[:2]
    observation = track.observation_at(frame_index)
    bbox = track.bbox_at(frame_index)
    crop_bbox = square_crop_bbox(bbox, padding)
    decision = _decision_label(
        track, vote_percent, short_track_inference_limit
    )
    color = (
        (0, 0, 255) if decision in {"FINAL MINOR", "SHORT ANON"}
        else (0, 200, 0) if decision == "FINAL ADULT"
        else (0, 165, 255)
    )

    clipped_crop = _clip_box(crop_bbox, width, height)
    clipped_face = _clip_box(bbox, width, height)
    cv2.rectangle(frame, clipped_crop[:2], clipped_crop[2:], (0, 255, 255), 1)
    cv2.rectangle(
        frame, clipped_face[:2], clipped_face[2:], color, 2,
    )

    if observation.inference_probability is not None:
        probability_label = f"P={observation.inference_probability:.2f}"
    elif (
        observation.last_probability is not None
        and observation.last_inference_frame is not None
    ):
        age = frame_index - observation.last_inference_frame
        probability_label = f"LAST={observation.last_probability:.2f}/{age}f"
    else:
        probability_label = "P=--"
    mean_label = (
        f"AVG_T={observation.mean_probability:.2f}"
        if observation.mean_probability is not None else "AVG_T=--"
    )
    vote_rate = (
        100 * observation.minor_votes / observation.inference_count
        if observation.inference_count else 0.0
    )
    votes_label = (
        f"VOTOS={observation.minor_votes}/{observation.inference_count}"
        f" ({vote_rate:.0f}%)"
    )
    confidence_label = (
        f"DET={observation.detector_confidence:.2f}/"
        f"{frame_index - observation.frame_index}f"
        if observation.detector_confidence is not None else "DET=--"
    )
    if observation.quality_frame_index is None or observation.quality_ok is None:
        quality_label = "Q=--"
    else:
        quality_age = frame_index - observation.quality_frame_index
        quality_status = "OK" if observation.quality_ok else "FAIL"
        quality_label = f"Q={quality_status}/{quality_age}f"
    overlap_label = (
        f"OVERLAP={observation.overlap_iou:.2f}/"
        f"{frame_index - observation.frame_index}f"
        if observation.overlap_iou >= 0.05 else "OVERLAP=--"
    )
    sharpness_label = (
        f"SHARP={observation.sharpness:.0f}"
        if observation.sharpness is not None else "SHARP=--"
    )
    x1, y1, x2, y2 = bbox
    aspect_ratio = (x2 - x1) / (y2 - y1) if y2 > y1 else 0.0
    label = (
        f"ID {track.track_id} {decision} | {probability_label} | "
        f"{mean_label} | {votes_label}"
    )
    details = (
        f"{confidence_label} | {quality_label} | {sharpness_label} | "
        f"{overlap_label} | AR={aspect_ratio:.2f}"
    )
    x1, y1, _, _ = _clip_box(bbox, width, height)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale, thickness = 0.48, 1
    label_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    details_size = cv2.getTextSize(details, font, font_scale, thickness)[0]
    text_width = max(label_size[0], details_size[0])
    x = min(max(0, x1), max(0, width - text_width - 10))
    y = max(label_size[1] + details_size[1] + 12, y1)
    cv2.rectangle(
        frame, (x, y - label_size[1] - details_size[1] - 10),
        (min(width - 1, x + text_width + 8), y + 3), (0, 0, 0), -1,
    )
    cv2.putText(frame, label, (x + 4, y - details_size[1] - 5),
                font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(frame, details, (x + 4, y),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _write_audit_video(input_path, video_path, output_path, tracks, detection_counts,
                       frame_count, fps, width, height, threshold, vote_percent,
                       short_track_inference_limit, padding, preserve_audio):
    import cv2

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"No se pudo reabrir el video: {input_path}")
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"No se pudo crear el video de auditoria: {video_path}")

    starts = {}
    for track in tracks.values():
        starts.setdefault(track.observations[0].frame_index, []).append(track)
    active_tracks = []
    frame_index = 0
    try:
        while frame_index < frame_count:
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Lectura incompleta del video en el fotograma {frame_index}")
            if frame.shape[1] != width or frame.shape[0] != height:
                raise ValueError("Las dimensiones del video cambiaron entre pasadas")
            active_tracks.extend(starts.get(frame_index, ()))
            for track in active_tracks:
                _draw_audit_track(
                    frame, track, frame_index, vote_percent,
                    short_track_inference_limit, padding,
                )

            detection_count = detection_counts[frame_index]
            detection_text = (
                "deteccion omitida" if detection_count is None
                else f"caras detectadas: {detection_count}"
            )
            cv2.putText(
                frame,
                f"FOTOGRAMA {frame_index} | {detection_text} | "
                f"P>={threshold:.3f} | TRACK>={vote_percent:g}% | "
                f"<{short_track_inference_limit} inf: >=1 voto",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            active_tracks = [
                track for track in active_tracks
                if track.last_seen_frame != frame_index
            ]
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    _finalize_video(input_path, video_path, output_path, preserve_audio)


def process_video(input_path, output_path, detector, classifier, threshold=None,
                  detection_interval=5, classification_interval=15,
                  max_track_gap_seconds=1.0, padding=0.50, pixel_size=12,
                  preserve_audio=True, audit=False, audit_csv_path=None,
                  model_label=None, track_vote_percent=10.0,
                  short_track_inference_limit=3):
    """Procesa un video o crea una salida visual/CSV de auditoria."""
    import cv2

    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("El video de salida debe ser distinto del video original")
    if detection_interval < 1 or classification_interval < 1:
        raise ValueError("Los intervalos de deteccion y clasificacion deben ser >= 1")
    if max_track_gap_seconds < 0:
        raise ValueError("max_track_gap_seconds no puede ser negativo")
    if not math.isfinite(max_track_gap_seconds):
        raise ValueError("max_track_gap_seconds debe ser finito")
    if pixel_size < 1:
        raise ValueError("pixel_size debe ser al menos 1")
    if (
        not math.isfinite(track_vote_percent)
        or not 0 <= track_vote_percent <= 100
    ):
        raise ValueError("track_vote_percent debe estar entre 0 y 100")
    if short_track_inference_limit < 1:
        raise ValueError("short_track_inference_limit debe ser >= 1")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("threshold debe estar entre 0 y 1")
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("padding debe ser finito y no negativo")
    if audit_csv_path is not None and not audit:
        raise ValueError("audit_csv_path solo se puede usar con audit=True")
    if preserve_audio and shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "No se encontro ffmpeg. Instala FFmpeg para conservar el audio, "
            "o ejecuta la aplicacion con --drop-audio."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"No se pudo abrir el video: {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("El video tiene metadatos de fps o dimensiones invalidos")

    threshold = classifier.threshold if threshold is None else threshold
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold debe ser finito y estar entre 0 y 1")
    max_track_gap = round(fps * max_track_gap_seconds)
    tracks, frame_count, detection_counts = _collect_tracks(
        input_path, detector, classifier, detection_interval,
        classification_interval, max_track_gap, padding, threshold,
    )

    if audit:
        model_label = (
            model_label or getattr(classifier, "model_label", None)
            or classifier.__class__.__name__
        )
        run_metadata = {
            "model_label": model_label,
            "detector_confidence_threshold": getattr(detector, "conf", None),
            "detection_interval": detection_interval,
            "classification_interval": classification_interval,
            "max_track_gap_seconds": max_track_gap_seconds,
            "padding": padding,
            "inference_minor_threshold": threshold,
            "track_vote_percent": track_vote_percent,
            "short_track_inference_limit": short_track_inference_limit,
        }
        audit_csv_path = (
            Path(audit_csv_path) if audit_csv_path is not None
            else output_path.with_suffix(".csv")
        )
        if audit_csv_path.resolve() in {
            input_path.resolve(), output_path.resolve(),
        }:
            raise ValueError("El CSV de auditoria debe tener una ruta distinta a entrada y video")
        audit_csv_path.parent.mkdir(parents=True, exist_ok=True)
        _write_audit_csv(
            audit_csv_path, tracks, detection_counts, frame_count, fps,
            width, height, padding, threshold, track_vote_percent,
            short_track_inference_limit, run_metadata,
        )

    suffix = output_path.suffix or ".mp4"
    with tempfile.TemporaryDirectory(
        dir=output_path.parent, prefix=f".{output_path.stem}_"
    ) as temp_dir:
        video_path = Path(temp_dir) / f"processed{suffix}"
        staged_output = Path(temp_dir) / f"final{suffix}"
        if audit:
            _write_audit_video(
                input_path, video_path, staged_output, tracks, detection_counts,
                frame_count, fps, width, height, threshold, track_vote_percent,
                short_track_inference_limit, padding, preserve_audio,
            )
        else:
            _write_anonymized_video(
                input_path, video_path, staged_output, tracks, frame_count, fps,
                width, height, pixel_size, track_vote_percent,
                short_track_inference_limit, preserve_audio,
            )
        os.replace(staged_output, output_path)

    result = {
        "frames": frame_count,
        "tracks": len(tracks),
        "anonymized_tracks": sum(
            track.should_anonymize(
                track_vote_percent, short_track_inference_limit
            )
            for track in tracks.values()
        ),
        "threshold": threshold,
        "track_vote_percent": track_vote_percent,
        "short_track_inference_limit": short_track_inference_limit,
    }
    if audit:
        result["audit_csv"] = str(audit_csv_path)
    return result