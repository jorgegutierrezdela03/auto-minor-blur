import csv
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from src.pipeline import (
    FaceTrack,
    TrackObservation,
    _classification_due,
    _match_detections,
    _probability,
    _write_audit_csv,
    process_video,
)


class FaceTrackTests(unittest.TestCase):
    def test_interpolates_boxes_between_detection_frames(self):
        track = FaceTrack(
            track_id=1,
            observations=[
                TrackObservation(0, (10, 10, 30, 30)),
                TrackObservation(10, (30, 20, 50, 40)),
            ],
        )

        self.assertEqual(track.bbox_at(5), (20, 15, 40, 35))

    def test_track_decision_uses_vote_rate_and_short_track_rule(self):
        track = FaceTrack(
            track_id=1,
            probabilities=[0.9] + [0.1] * 9,
            probability_sum=1.8,
            minor_votes_total=1,
        )
        self.assertTrue(track.should_anonymize(10, 3))
        self.assertFalse(track.should_anonymize(20, 3))
        self.assertEqual(
            track.decision_reason(20, 3), "vote_rate_below_threshold"
        )

        short_track = FaceTrack(
            track_id=2,
            probabilities=[0.1, 0.9],
            probability_sum=1.0,
            minor_votes_total=1,
        )
        self.assertTrue(short_track.should_anonymize(100, 3))
        short_track.minor_votes_total = 0
        self.assertFalse(short_track.should_anonymize(10, 3))

        track.force_anonymize = True
        self.assertTrue(track.should_anonymize(100, 3))

    def test_matches_nearby_detection_to_existing_track(self):
        track = FaceTrack(
            track_id=4,
            observations=[TrackObservation(0, (10, 10, 30, 30))],
        )
        detections = [{"bbox": (0, 0, 50, 50), "face_bbox": (12, 10, 32, 30)}]

        self.assertEqual(
            _match_detections(detections, {4: track}, frame_index=5, max_gap=10),
            {0: 4},
        )

    def test_audit_csv_includes_face_decision_and_frames_without_detections(self):
        observation = TrackObservation(
            frame_index=0,
            bbox=(10, 10, 30, 30),
            detector_confidence=0.9,
            inference_probability=0.8,
            last_probability=0.8,
            mean_probability=0.8,
            inference_count=1,
            minor_votes=1,
            last_inference_frame=0,
            quality_checked=True,
            quality_ok=True,
            quality_size=20,
            sharpness=45.0,
        )
        track = FaceTrack(
            track_id=7,
            observations=[observation],
            probabilities=[0.8],
            probability_sum=0.8,
            minor_votes_total=1,
            last_probability=0.8,
            last_inference_frame=0,
            latest_quality_ok=True,
        )
        preprocessing = types.ModuleType("src.preprocess")
        preprocessing.square_crop_bbox = lambda _bbox, _padding: (-15, -15, 55, 55)

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "audit.csv"
            with patch.dict(sys.modules, {"src.preprocess": preprocessing}):
                _write_audit_csv(
                    csv_path,
                    {7: track},
                    {0: 1, 1: None, 2: 0},
                    frame_count=3,
                    fps=30,
                    width=40,
                    height=40,
                    padding=0.50,
                    threshold=0.5,
                    vote_percent=10,
                    short_track_inference_limit=3,
                    run_metadata={
                        "model_label": "test-model",
                        "detection_interval": 1,
                        "classification_interval": 15,
                    },
                )

            with csv_path.open(newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(rows[0]["track_id"], "7")
        self.assertEqual(rows[0]["track_decision"], "ANONYMIZE")
        self.assertEqual(rows[0]["minor_votes"], "1")
        self.assertEqual(rows[0]["crop_clipped"], "True")
        self.assertEqual(rows[0]["model_label"], "test-model")
        self.assertEqual(rows[0]["detection_interval"], "1")
        self.assertEqual(rows[0]["p_minor_final_mean"], "0.8")
        self.assertEqual(rows[0]["final_minor_votes"], "1")
        self.assertEqual(rows[1]["detection_ran"], "False")
        self.assertEqual(rows[2]["detections_in_frame"], "0")

    def test_classifies_track_on_first_observation_and_then_periodically(self):
        track = FaceTrack(track_id=1)
        self.assertTrue(_classification_due(track, 0, interval=15))

        track.last_classified_frame = 0
        self.assertFalse(_classification_due(track, 10, interval=15))
        self.assertTrue(_classification_due(track, 15, interval=15))

    def test_rejects_invalid_classifier_probabilities(self):
        with self.assertRaises(ValueError):
            _probability(float("nan"))
        with self.assertRaises(ValueError):
            _probability(1.01)


class VideoPipelineTests(unittest.TestCase):
    def test_anonymizes_minor_track_retroactively_between_detections(self):
        written_frames = []
        pixelated_frames = []
        drawn_boxes = []

        class Frame:
            shape = (8, 8, 3)

            def __init__(self, index):
                self.index = index

        class Capture:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    fake_cv2.CAP_PROP_FPS: 30,
                    fake_cv2.CAP_PROP_FRAME_WIDTH: 8,
                    fake_cv2.CAP_PROP_FRAME_HEIGHT: 8,
                }[prop]

            def read(self):
                if self.index == 6:
                    return False, None
                frame = Frame(self.index)
                self.index += 1
                return True, frame

            def release(self):
                pass

        class Writer:
            def __init__(self, path, *_args):
                Path(path).touch()

            def isOpened(self):
                return True

            def write(self, frame):
                written_frames.append(frame.index)

            def release(self):
                pass

        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.CAP_PROP_FPS = 1
        fake_cv2.CAP_PROP_FRAME_WIDTH = 2
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 3
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        fake_cv2.LINE_AA = 0
        fake_cv2.VideoCapture = lambda _path: Capture()
        fake_cv2.VideoWriter = Writer
        fake_cv2.VideoWriter_fourcc = lambda *_args: 0
        fake_cv2.rectangle = lambda *_args: drawn_boxes.append(True)
        fake_cv2.getTextSize = lambda text, *_args: ((len(text) * 6, 10), 0)
        fake_cv2.putText = lambda *_args: None

        preprocessing = types.ModuleType("src.preprocess")
        preprocessing.preprocess_face = lambda *_args, **_kwargs: (
            "face",
            {"ok": True, "reasons": [], "size": 30, "sharpness": 45.0},
        )
        preprocessing.square_crop_bbox = lambda _bbox, _padding: (-15, -15, 55, 55)
        anonymizer = types.ModuleType("src.anonymizer")
        anonymizer.pixelate_region = lambda frame, _bbox, _size: pixelated_frames.append(
            frame.index
        )

        class Detector:
            def detect(self, frame):
                x = frame.index // 2
                return [{"bbox": (x, 1, x + 4, 5), "face_bbox": (x, 1, x + 4, 5)}]

        class Classifier:
            threshold = 0.75

            def __init__(self):
                self.calls = 0

            def predict_proba(self, _faces):
                self.calls += 1
                return [0.9, 0.8, 0.7][self.calls - 1:self.calls]

        classifier = Classifier()
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "input.mp4"
            output_path = Path(temp_dir) / "output.mp4"
            input_path.touch()
            with patch.dict(
                sys.modules,
                {"cv2": fake_cv2, "src.preprocess": preprocessing, "src.anonymizer": anonymizer},
            ):
                result = process_video(
                    input_path,
                    output_path,
                    Detector(),
                    classifier,
                    detection_interval=2,
                    classification_interval=2,
                    preserve_audio=False,
                )

                self.assertEqual(result["anonymized_tracks"], 1)
                self.assertEqual(classifier.calls, 3)
                self.assertEqual(written_frames, list(range(6)))
                self.assertEqual(pixelated_frames, list(range(5)))
                self.assertTrue(output_path.is_file())

                written_frames.clear()
                pixelated_frames.clear()
                audit_video = Path(temp_dir) / "audit.mp4"
                audit_csv = Path(temp_dir) / "audit.csv"
                audit_classifier = Classifier()
                audit_result = process_video(
                    input_path,
                    audit_video,
                    Detector(),
                    audit_classifier,
                    detection_interval=2,
                    classification_interval=2,
                    preserve_audio=False,
                    audit=True,
                    audit_csv_path=audit_csv,
                )

            self.assertEqual(audit_result["audit_csv"], str(audit_csv))
            self.assertEqual(written_frames, list(range(6)))
            self.assertFalse(pixelated_frames)
            self.assertTrue(drawn_boxes)
            with audit_csv.open(newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            face_rows = [row for row in rows if row["row_type"] == "face"]
            self.assertEqual(len(face_rows), 3)
            self.assertEqual(face_rows[-1]["minor_votes"], "2")
            self.assertEqual(face_rows[-1]["track_decision"], "ANONYMIZE")


if __name__ == "__main__":
    unittest.main()
