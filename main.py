from __future__ import annotations

import json
import os
import csv
import queue
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

import cv2
import numpy as np
import supervision as sv
from flask import Flask, Response, jsonify, render_template, request, send_file
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CROPS_DIR = BASE_DIR / "static" / "crops"
ZONE_FILE = DATA_DIR / "zone.json"
EVENTS_FILE = DATA_DIR / "events.json"
HISTORY_CSV_FILE = DATA_DIR / "history.csv"

RTSP_URL = os.getenv("RTSP_URL", "rtsp://127.0.0.1:8554/restricted-area")
TEST_VIDEO = Path(os.getenv("TEST_VIDEO", BASE_DIR / "test.mp4"))
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo11n.pt")

PROCESS_WIDTH = int(os.getenv("PROCESS_WIDTH", "960"))
MODEL_IMAGE_SIZE = int(os.getenv("MODEL_IMAGE_SIZE", "640"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))
PERSON_CLASS_ID = 0
CROP_COOLDOWN_SECONDS = float(os.getenv("CROP_COOLDOWN_SECONDS", "8"))
CROP_PADDING_RATIO = float(os.getenv("CROP_PADDING_RATIO", "0.18"))
CROP_MIN_PADDING_PX = int(os.getenv("CROP_MIN_PADDING_PX", "16"))
MAX_EVENTS = int(os.getenv("MAX_EVENTS", "200"))
STREAM_SLEEP_SECONDS = float(os.getenv("STREAM_SLEEP_SECONDS", "0.03"))
DEFAULT_REFERENCE_FRAME = int(os.getenv("DEFAULT_REFERENCE_FRAME", "120"))
REFERENCE_SCAN_LIMIT = int(os.getenv("REFERENCE_SCAN_LIMIT", "180"))
DARK_FRAME_MEAN_THRESHOLD = float(os.getenv("DARK_FRAME_MEAN_THRESHOLD", "25"))
FRAME_QUEUE_SIZE = int(os.getenv("FRAME_QUEUE_SIZE", "2"))
MODEL_WARMUP_RUNS = int(os.getenv("MODEL_WARMUP_RUNS", "1"))

# Keep RTSP reconnect attempts short when MediaMTX is not running.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;3000000|max_delay;500000",
)

DATA_DIR.mkdir(exist_ok=True)
CROPS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def resize_to_processing_width(frame: np.ndarray) -> np.ndarray:
    if PROCESS_WIDTH <= 0 or frame.shape[1] == PROCESS_WIDTH:
        return frame
    scale = PROCESS_WIDTH / frame.shape[1]
    height = max(1, int(frame.shape[0] * scale))
    return cv2.resize(frame, (PROCESS_WIDTH, height), interpolation=cv2.INTER_AREA)


def encode_jpeg(frame: np.ndarray, quality: int = 84) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Cannot encode frame as JPEG")
    return buffer.tobytes()


def frame_brightness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def test_video_metadata() -> dict[str, Any]:
    capture = cv2.VideoCapture(str(TEST_VIDEO), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            return {"frame_count": 0, "fps": 0.0, "duration_seconds": 0.0}
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        duration = frame_count / fps if fps > 0 else 0.0
        return {
            "frame_count": frame_count,
            "fps": round(fps, 2),
            "duration_seconds": round(duration, 2),
        }
    finally:
        capture.release()


def make_placeholder(message: str) -> bytes:
    frame = np.full((540, 960, 3), (28, 30, 34), dtype=np.uint8)
    cv2.putText(
        frame,
        message[:70],
        (42, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (236, 238, 240),
        2,
        cv2.LINE_AA,
    )
    return encode_jpeg(frame)


def normalize_points(points: list[dict[str, Any]]) -> list[dict[str, int]]:
    normalized: list[dict[str, int]] = []
    for point in points:
        x = int(round(float(point["x"])))
        y = int(round(float(point["y"])))
        normalized.append({"x": x, "y": y})
    return normalized


def points_to_numpy(points: list[dict[str, int]]) -> np.ndarray:
    return np.array([[point["x"], point["y"]] for point in points], dtype=np.int32)


def bottom_center(box: np.ndarray) -> tuple[int, int]:
    x1, _, x2, y2 = box.astype(int)
    return int((x1 + x2) / 2), int(y2)


def point_in_polygon(point: tuple[int, int], polygon: np.ndarray | None) -> bool:
    if polygon is None or len(polygon) < 3:
        return False
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def expand_bbox(
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    padding_ratio: float = CROP_PADDING_RATIO,
    min_padding_px: int = CROP_MIN_PADDING_PX,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    height, width = frame_shape[:2]
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    pad_x = max(min_padding_px, int(box_width * padding_ratio))
    pad_y = max(min_padding_px, int(box_height * padding_ratio))
    return (
        int(max(0, x1 - pad_x)),
        int(max(0, y1 - pad_y)),
        int(min(width, x2 + pad_x)),
        int(min(height, y2 + pad_y)),
    )


class LatestFrameQueue:
    def __init__(self, maxsize: int) -> None:
        self.queue: queue.Queue[tuple[np.ndarray, str, str]] = queue.Queue(maxsize=max(1, maxsize))
        self.dropped = 0
        self.lock = Lock()

    def put_latest(self, item: tuple[np.ndarray, str, str]) -> None:
        while self.queue.full():
            try:
                self.queue.get_nowait()
                with self.lock:
                    self.dropped += 1
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            with self.lock:
                self.dropped += 1

    def get(self, timeout: float) -> tuple[np.ndarray, str, str]:
        return self.queue.get(timeout=timeout)

    def qsize(self) -> int:
        return self.queue.qsize()

    def dropped_count(self) -> int:
        with self.lock:
            return self.dropped


class ZoneStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = Lock()
        self.payload = read_json(self.path, self._empty_zone())

    @staticmethod
    def _empty_zone() -> dict[str, Any]:
        return {
            "points": [],
            "frame_size": None,
            "updated_at": None,
        }

    def get(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.payload))

    def get_points(self) -> list[dict[str, int]]:
        with self.lock:
            return list(self.payload.get("points", []))

    def set(self, points: list[dict[str, Any]], frame_size: dict[str, Any] | None) -> dict[str, Any]:
        normalized = normalize_points(points)
        payload = {
            "points": normalized,
            "frame_size": frame_size,
            "updated_at": utc_now_iso(),
        }
        with self.lock:
            self.payload = payload
            write_json(self.path, self.payload)
            return json.loads(json.dumps(self.payload))


class EventStore:
    def __init__(self, path: Path, history_csv_path: Path) -> None:
        self.path = path
        self.history_csv_path = history_csv_path
        self.lock = Lock()
        self.events = read_json(self.path, [])
        self.io_queue: queue.Queue[tuple[np.ndarray, Path, dict[str, Any]]] = queue.Queue(maxsize=256)
        self.ensure_history_csv()
        Thread(target=self._io_worker, name="restricted-area-event-logger", daemon=True).start()

    def ensure_history_csv(self) -> None:
        if self.history_csv_path.exists():
            return
        with self.history_csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "timestamp",
                    "event_id",
                    "tracker_id",
                    "confidence",
                    "source",
                    "bbox",
                    "image_url",
                ]
            )

    def list(self) -> list[dict[str, Any]]:
        with self.lock:
            return [self._json_safe_event(event) for event in self.events]

    @staticmethod
    def _json_safe_event(event: dict[str, Any]) -> dict[str, Any]:
        safe = dict(event)
        if safe.get("tracker_id") is not None:
            safe["tracker_id"] = int(safe["tracker_id"])
        safe["confidence"] = float(safe.get("confidence", 0.0))
        safe["bbox"] = [int(value) for value in safe.get("bbox", [])]
        return safe

    def add(
        self,
        crop: np.ndarray,
        tracker_id: int | None,
        confidence: float,
        bbox: list[int],
        source: str,
    ) -> dict[str, Any]:
        event_id = uuid.uuid4().hex[:12]
        timestamp = utc_now_iso()
        file_name = f"{timestamp.replace(':', '-').replace('+', 'Z')}_{event_id}.jpg"
        file_path = CROPS_DIR / file_name
        event = {
            "id": event_id,
            "timestamp": timestamp,
            "tracker_id": int(tracker_id) if tracker_id is not None else None,
            "confidence": round(float(confidence), 3),
            "bbox": [int(value) for value in bbox],
            "source": source,
            "image_url": f"/static/crops/{file_name}",
        }
        with self.lock:
            self.events.insert(0, event)
            self.events = self.events[:MAX_EVENTS]
            write_json(self.path, self.events)
        try:
            self.io_queue.put_nowait((crop.copy(), file_path, event))
        except queue.Full:
            self._write_event_assets(crop, file_path, event)
        return event

    def _io_worker(self) -> None:
        while True:
            crop, file_path, event = self.io_queue.get()
            try:
                self._write_event_assets(crop, file_path, event)
            finally:
                self.io_queue.task_done()

    def _write_event_assets(
        self,
        crop: np.ndarray,
        file_path: Path,
        event: dict[str, Any],
    ) -> None:
        cv2.imwrite(str(file_path), crop)
        self.ensure_history_csv()
        with self.history_csv_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    event["timestamp"],
                    event["id"],
                    event["tracker_id"] if event["tracker_id"] is not None else "",
                    event["confidence"],
                    event["source"],
                    " ".join(str(value) for value in event["bbox"]),
                    event["image_url"],
                ]
            )


class RestrictedAreaDetector:
    def __init__(self, zone_store: ZoneStore, event_store: EventStore) -> None:
        self.zone_store = zone_store
        self.event_store = event_store
        self.lock = Lock()
        self.stop_event = Event()
        self.capture_thread: Thread | None = None
        self.processing_thread: Thread | None = None
        self.frame_queue = LatestFrameQueue(FRAME_QUEUE_SIZE)
        self.model: YOLO | None = None
        self.tracker = self._new_tracker()
        self.source_mode = "auto"
        self.active_source = ""
        self.active_source_kind = ""
        self.last_error = ""
        self.last_jpeg = make_placeholder("Waiting for stream")
        self.last_clean_jpeg = self.last_jpeg
        self.last_frame_at: str | None = None
        self.last_capture_at: str | None = None
        self.frame_size: dict[str, int] | None = None
        self.fps = 0.0
        self.frames_captured = 0
        self.frames_processed = 0
        self.reconnect_count = 0
        self.warming_up = False
        self.warmup_complete = False
        self._last_alert_by_track: dict[int, float] = {}

    @staticmethod
    def _new_tracker() -> sv.ByteTrack:
        return sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=45,
            minimum_matching_threshold=0.8,
            frame_rate=30,
            minimum_consecutive_frames=2,
        )

    def start(self, source_mode: str = "auto") -> None:
        source_mode = source_mode if source_mode in {"auto", "rtsp", "file"} else "auto"
        with self.lock:
            if self._is_running_unlocked():
                self.source_mode = source_mode
                return
            self.source_mode = source_mode
            self.stop_event.clear()
            self.frame_queue = LatestFrameQueue(FRAME_QUEUE_SIZE)
            self.tracker = self._new_tracker()
            self._last_alert_by_track = {}
            self.last_error = ""
            self.fps = 0.0
            self.frames_captured = 0
            self.frames_processed = 0
            self.reconnect_count = 0
            self.warming_up = False
            self.warmup_complete = False
            self.capture_thread = Thread(
                target=self._capture_loop,
                name="restricted-area-capture",
                daemon=True,
            )
            self.processing_thread = Thread(
                target=self._processing_loop,
                name="restricted-area-ai-consumer",
                daemon=True,
            )
            self.capture_thread.start()
            self.processing_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        for thread in (self.capture_thread, self.processing_thread):
            if thread and thread.is_alive():
                thread.join(timeout=2.5)

    def status(self) -> dict[str, Any]:
        with self.lock:
            running = self._is_running_unlocked()
            return {
                "running": running,
                "source_mode": self.source_mode,
                "active_source": self.active_source,
                "active_source_kind": self.active_source_kind,
                "last_error": self.last_error,
                "last_frame_at": self.last_frame_at,
                "last_capture_at": self.last_capture_at,
                "frame_size": self.frame_size,
                "fps": round(self.fps, 1),
                "model": YOLO_MODEL,
                "zone_points": len(self.zone_store.get_points()),
                "rtsp_url": RTSP_URL,
                "test_video": str(TEST_VIDEO),
                "pipeline": {
                    "queue_size": self.frame_queue.qsize(),
                    "queue_max_size": FRAME_QUEUE_SIZE,
                    "frames_captured": self.frames_captured,
                    "frames_processed": self.frames_processed,
                    "frames_dropped": self.frame_queue.dropped_count(),
                    "reconnects": self.reconnect_count,
                    "warming_up": self.warming_up,
                    "warmup_complete": self.warmup_complete,
                },
            }

    def _is_running_unlocked(self) -> bool:
        return bool(
            (self.capture_thread and self.capture_thread.is_alive())
            or (self.processing_thread and self.processing_thread.is_alive())
        )

    def get_stream_jpeg(self) -> bytes:
        with self.lock:
            return self.last_jpeg

    def get_clean_jpeg(self) -> bytes:
        with self.lock:
            return self.last_clean_jpeg

    def _load_model(self) -> YOLO:
        if self.model is None:
            self.model = YOLO(YOLO_MODEL)
        return self.model

    def _warmup_model(self, model: YOLO) -> None:
        if MODEL_WARMUP_RUNS <= 0:
            with self.lock:
                self.warmup_complete = True
            return

        with self.lock:
            self.warming_up = True
            self.warmup_complete = False

        dummy_frame = np.zeros((MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3), dtype=np.uint8)
        for _ in range(MODEL_WARMUP_RUNS):
            model(dummy_frame, imgsz=MODEL_IMAGE_SIZE, conf=CONFIDENCE_THRESHOLD, verbose=False)

        with self.lock:
            self.warming_up = False
            self.warmup_complete = True

    def _source_candidates(self, mode: str) -> list[tuple[str, str]]:
        candidates: list[tuple[str, str]] = []
        if mode in {"auto", "rtsp"}:
            candidates.append(("rtsp", RTSP_URL))
        if mode in {"auto", "file"}:
            candidates.append(("file", str(TEST_VIDEO)))
        return candidates

    def _connect_capture(self, mode: str) -> tuple[cv2.VideoCapture, str, str, np.ndarray]:
        for kind, source in self._source_candidates(mode):
            capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                capture.release()
                continue

            ok, frame = capture.read()
            if ok and frame is not None:
                return capture, kind, source, frame
            capture.release()

        raise RuntimeError(
            "No readable source. Start MediaMTX/FFmpeg RTSP stream or use the file source."
        )

    def _capture_loop(self) -> None:
        capture: cv2.VideoCapture | None = None
        while not self.stop_event.is_set():
            try:
                capture, source_kind, source, pending_frame = self._connect_capture(self.source_mode)
                with self.lock:
                    self.active_source = source
                    self.active_source_kind = source_kind
                    self.last_error = ""

                self._publish_frame(pending_frame, source_kind, source)

                while not self.stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        if source_kind == "file":
                            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        break

                    self._publish_frame(frame, source_kind, source)
                    if source_kind == "file":
                        time.sleep(STREAM_SLEEP_SECONDS)

                capture.release()
                capture = None
                if source_kind != "file":
                    with self.lock:
                        self.reconnect_count += 1
                    time.sleep(1.0)

            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)
                    self.last_jpeg = make_placeholder(str(exc))
                    self.reconnect_count += 1
                time.sleep(1.0)
            finally:
                if capture is not None:
                    capture.release()

        with self.lock:
            self.active_source = ""
            self.active_source_kind = ""

    def _publish_frame(self, frame: np.ndarray, source_kind: str, source: str) -> None:
        self.frame_queue.put_latest((frame, source_kind, source))
        with self.lock:
            self.frames_captured += 1
            self.last_capture_at = utc_now_iso()

    def _processing_loop(self) -> None:
        frames = 0
        fps_started_at = time.time()
        try:
            model = self._load_model()
            self._warmup_model(model)
            while not self.stop_event.is_set():
                try:
                    frame, source_kind, _ = self.frame_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                self._process_frame(model, frame, source_kind)
                frames += 1
                now = time.time()
                with self.lock:
                    self.frames_processed += 1
                if now - fps_started_at >= 1.0:
                    with self.lock:
                        self.fps = frames / (now - fps_started_at)
                    frames = 0
                    fps_started_at = now
        except Exception as exc:  # Keep Flask alive and show the issue in /api/status.
            with self.lock:
                self.last_error = str(exc)
                self.last_jpeg = make_placeholder(str(exc))
            self.stop_event.set()

    def _process_frame(self, model: YOLO, frame: np.ndarray, source_kind: str) -> np.ndarray:
        frame = resize_to_processing_width(frame)
        clean_frame = frame.copy()
        zone_points = self.zone_store.get_points()
        polygon = points_to_numpy(zone_points) if len(zone_points) >= 3 else None

        result = model(
            frame,
            imgsz=MODEL_IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False,
        )[0]
        detections = sv.Detections.from_ultralytics(result)
        if len(detections) > 0:
            detections = detections[
                (detections.class_id == PERSON_CLASS_ID)
                & (detections.confidence >= CONFIDENCE_THRESHOLD)
            ]
        else:
            detections = sv.Detections.empty()

        tracked = self.tracker.update_with_detections(detections)
        annotated = clean_frame.copy()
        self._draw_zone(annotated, polygon)
        self._draw_tracks_and_capture(annotated, clean_frame, tracked, polygon, source_kind)

        last_frame_at = utc_now_iso()
        height, width = clean_frame.shape[:2]
        with self.lock:
            self.last_jpeg = encode_jpeg(annotated)
            self.last_clean_jpeg = encode_jpeg(clean_frame)
            self.last_frame_at = last_frame_at
            self.frame_size = {"width": width, "height": height}
            self.last_error = ""

        return annotated

    @staticmethod
    def _draw_zone(frame: np.ndarray, polygon: np.ndarray | None) -> None:
        if polygon is None:
            return
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon], (46, 97, 214))
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, dst=frame)
        cv2.polylines(frame, [polygon], True, (46, 97, 214), 2, cv2.LINE_AA)

    def _draw_tracks_and_capture(
        self,
        annotated: np.ndarray,
        clean_frame: np.ndarray,
        detections: sv.Detections,
        polygon: np.ndarray | None,
        source_kind: str,
    ) -> None:
        if len(detections) == 0:
            return

        tracker_ids = detections.tracker_id
        confidences = detections.confidence
        now = time.time()

        for index, box in enumerate(detections.xyxy):
            x1, y1, x2, y2 = [int(value) for value in box]
            x1 = int(max(0, min(x1, clean_frame.shape[1] - 1)))
            x2 = int(max(0, min(x2, clean_frame.shape[1] - 1)))
            y1 = int(max(0, min(y1, clean_frame.shape[0] - 1)))
            y2 = int(max(0, min(y2, clean_frame.shape[0] - 1)))
            if x2 <= x1 or y2 <= y1:
                continue

            tracker_id = int(tracker_ids[index]) if tracker_ids is not None else None
            confidence = float(confidences[index]) if confidences is not None else 0.0
            foot_point = bottom_center(np.array([x1, y1, x2, y2]))
            inside = point_in_polygon(foot_point, polygon)
            color = (54, 71, 220) if inside else (48, 180, 113)
            label = f"ID {tracker_id if tracker_id is not None else '-'} {confidence:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, foot_point, 4, color, -1)
            self._draw_label(annotated, label, x1, y1, color)

            if inside and tracker_id is not None:
                last_alert_at = self._last_alert_by_track.get(tracker_id, 0.0)
                if now - last_alert_at >= CROP_COOLDOWN_SECONDS:
                    crop_x1, crop_y1, crop_x2, crop_y2 = expand_bbox(
                        (x1, y1, x2, y2),
                        clean_frame.shape,
                    )
                    crop = clean_frame[crop_y1:crop_y2, crop_x1:crop_x2]
                    if crop.size > 0:
                        self.event_store.add(
                            crop=crop,
                            tracker_id=tracker_id,
                            confidence=confidence,
                            bbox=[crop_x1, crop_y1, crop_x2, crop_y2],
                            source=source_kind,
                        )
                        self._last_alert_by_track[tracker_id] = now

    @staticmethod
    def _draw_label(
        frame: np.ndarray,
        label: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
        top = max(0, y - text_height - baseline - 8)
        cv2.rectangle(
            frame,
            (x, top),
            (x + text_width + 10, top + text_height + baseline + 8),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x + 5, top + text_height + 3),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


zone_store = ZoneStore(ZONE_FILE)
event_store = EventStore(EVENTS_FILE, HISTORY_CSV_FILE)
detector = RestrictedAreaDetector(zone_store, event_store)


def read_reference_frame(
    capture: cv2.VideoCapture,
    *,
    start_frame: int | None,
    scan_for_visible: bool,
) -> np.ndarray | None:
    if start_frame is not None:
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame))

    best_frame: np.ndarray | None = None
    best_score = -1.0
    attempts = REFERENCE_SCAN_LIMIT if scan_for_visible else 1

    for _ in range(max(1, attempts)):
        ok, frame = capture.read()
        if not ok or frame is None:
            break

        score = frame_brightness(frame)
        if score > best_score:
            best_score = score
            best_frame = frame
        if not scan_for_visible or score >= DARK_FRAME_MEAN_THRESHOLD:
            return frame

    return best_frame


def capture_reference_frame(source_mode: str, frame_index: int | None = None) -> bytes:
    if source_mode == "live":
        return detector.get_clean_jpeg()

    candidates = detector._source_candidates(source_mode if source_mode in {"auto", "rtsp", "file"} else "auto")
    last_error = ""
    for kind, source in candidates:
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        try:
            if not capture.isOpened():
                last_error = f"Cannot open {source}"
                continue

            start_frame = frame_index
            if kind == "file" and start_frame is None:
                start_frame = DEFAULT_REFERENCE_FRAME

            frame = read_reference_frame(
                capture,
                start_frame=start_frame if kind == "file" else None,
                scan_for_visible=True,
            )
            if frame is not None:
                frame = resize_to_processing_width(frame)
                return encode_jpeg(frame, quality=90)
            last_error = f"Cannot read frame from {source}"
        finally:
            capture.release()

    return make_placeholder(last_error or "No reference frame")


@app.get("/")
def index() -> str:
    metadata = test_video_metadata()
    frame_count = metadata["frame_count"]
    default_reference_frame = min(DEFAULT_REFERENCE_FRAME, max(0, frame_count - 1))
    return render_template(
        "index.html",
        rtsp_url=RTSP_URL,
        test_video=str(TEST_VIDEO),
        process_width=PROCESS_WIDTH,
        test_video_frame_count=frame_count,
        test_video_max_frame=max(0, frame_count - 1),
        test_video_fps=metadata["fps"],
        default_reference_frame=default_reference_frame,
    )


@app.get("/reference_frame")
def reference_frame() -> Response:
    source_mode = request.args.get("source", "auto")
    frame_index: int | None = None
    frame_arg = request.args.get("frame")
    if frame_arg is not None and frame_arg != "":
        try:
            frame_index = int(frame_arg)
        except ValueError:
            frame_index = None

    jpeg = capture_reference_frame(source_mode, frame_index)
    return Response(jpeg, mimetype="image/jpeg")


@app.get("/video_feed")
def video_feed() -> Response:
    def generate() -> bytes:
        while True:
            frame = detector.get_stream_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.05)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def api_status() -> Response:
    return jsonify(detector.status())


@app.post("/api/start")
def api_start() -> Response:
    payload = request.get_json(silent=True) or {}
    if detector.status()["running"]:
        detector.stop()
    detector.start(payload.get("source_mode", "auto"))
    return jsonify({"ok": True, "status": detector.status()})


@app.post("/api/stop")
def api_stop() -> Response:
    detector.stop()
    return jsonify({"ok": True, "status": detector.status()})


@app.get("/api/zone")
def api_get_zone() -> Response:
    return jsonify(zone_store.get())


@app.post("/api/zone")
def api_set_zone() -> Response:
    payload = request.get_json(force=True)
    points = payload.get("points", [])
    if len(points) not in {0} and len(points) < 3:
        response = jsonify({"ok": False, "error": "Zone needs at least 3 points."})
        response.status_code = 400
        return response
    zone = zone_store.set(points, payload.get("frame_size"))
    return jsonify({"ok": True, "zone": zone})


@app.get("/api/crops")
def api_crops() -> Response:
    return jsonify({"events": event_store.list()})


@app.get("/api/history")
def api_history() -> Response:
    events = event_store.list()
    return jsonify(
        {
            "events": events,
            "count": len(events),
            "csv_url": "/api/history.csv",
        }
    )


@app.get("/api/history.csv")
def api_history_csv() -> Response:
    event_store.ensure_history_csv()
    return send_file(
        HISTORY_CSV_FILE,
        mimetype="text/csv",
        as_attachment=True,
        download_name="restricted_area_history.csv",
    )


@app.get("/api/config")
def api_config() -> Response:
    metadata = test_video_metadata()
    return jsonify(
        {
            "rtsp_url": RTSP_URL,
            "test_video": str(TEST_VIDEO),
            "process_width": PROCESS_WIDTH,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "crop_cooldown_seconds": CROP_COOLDOWN_SECONDS,
            "test_video_frame_count": metadata["frame_count"],
            "test_video_fps": metadata["fps"],
            "default_reference_frame": DEFAULT_REFERENCE_FRAME,
        }
    )


@app.get("/health")
def health() -> Response:
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(
        host=os.getenv("FLASK_HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        threaded=True,
    )
