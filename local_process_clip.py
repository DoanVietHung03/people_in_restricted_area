from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "test.mp4"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_ZONE_FILE = BASE_DIR / "data" / "zone.json"
PERSON_CLASS_ID = 0
RNG = np.random.default_rng(42)


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return default


def load_zone_polygon(path: Path) -> np.ndarray | None:
    payload = read_json(path, {})
    points = payload.get("points", [])
    if len(points) < 3:
        return None
    return np.array([[int(point["x"]), int(point["y"])] for point in points], dtype=np.int32)


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or frame.shape[1] == width:
        return frame
    scale = width / frame.shape[1]
    height = max(1, int(frame.shape[0] * scale))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def add_noise(frame: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return frame
    noise = RNG.normal(0, sigma, frame.shape).astype(np.float32)
    noisy = frame.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_vignette(frame: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return frame
    height, width = frame.shape[:2]
    x_kernel = cv2.getGaussianKernel(width, width * 0.55)
    y_kernel = cv2.getGaussianKernel(height, height * 0.55)
    mask = y_kernel @ x_kernel.T
    mask = mask / mask.max()
    mask = (1.0 - strength) + strength * mask
    vignette = frame.astype(np.float32) * mask[..., None]
    return np.clip(vignette, 0, 255).astype(np.uint8)


def simulate_night(frame: np.ndarray, strength: str) -> np.ndarray:
    settings = {
        "dusk": {
            "alpha": 0.82,
            "beta": -24,
            "saturation": 0.70,
            "value": 0.96,
            "tint_weight": 0.06,
            "vignette": 0.18,
            "noise": 2.5,
        },
        "night": {
            "alpha": 0.72,
            "beta": -34,
            "saturation": 0.58,
            "value": 0.90,
            "tint_weight": 0.09,
            "vignette": 0.30,
            "noise": 4.0,
        },
        "deep-night": {
            "alpha": 0.58,
            "beta": -58,
            "saturation": 0.42,
            "value": 0.82,
            "tint_weight": 0.14,
            "vignette": 0.58,
            "noise": 7.0,
        },
    }
    config = settings[strength]

    dark = cv2.convertScaleAbs(frame, alpha=config["alpha"], beta=config["beta"])
    hsv = cv2.cvtColor(dark, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= config["saturation"]
    hsv[..., 2] *= config["value"]
    dark = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    blue_tint = np.zeros_like(dark)
    blue_tint[:] = (26, 18, 4)
    dark = cv2.addWeighted(dark, 1.0 - config["tint_weight"], blue_tint, config["tint_weight"], 0)
    dark = apply_vignette(dark, config["vignette"])
    return add_noise(dark, config["noise"])


def simulate_ir(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.convertScaleAbs(gray, alpha=1.18, beta=12)

    height, width = gray.shape[:2]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    illuminator = np.exp(-((xx * 1.05) ** 2 + (yy * 1.35) ** 2) * 1.8)
    gray = np.clip(gray.astype(np.float32) * (0.76 + 0.42 * illuminator), 0, 255)
    gray = add_noise(gray.astype(np.uint8), 5.0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def apply_input_effect(frame: np.ndarray, effect: str, night_strength: str) -> np.ndarray:
    if effect == "night":
        return simulate_night(frame, night_strength)
    if effect == "ir":
        return simulate_ir(frame)
    return frame


def scale_polygon(
    polygon: np.ndarray | None,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray | None:
    if polygon is None:
        return None
    source_width, source_height = source_size
    target_width, target_height = target_size
    if source_width <= 0 or source_height <= 0:
        return polygon

    scaled = polygon.astype(np.float32).copy()
    scaled[:, 0] *= target_width / source_width
    scaled[:, 1] *= target_height / source_height
    return scaled.astype(np.int32)


def bottom_center(box: np.ndarray) -> tuple[int, int]:
    x1, _, x2, y2 = box.astype(int)
    return int((x1 + x2) / 2), int(y2)


def point_in_polygon(point: tuple[int, int], polygon: np.ndarray | None) -> bool:
    if polygon is None or len(polygon) < 3:
        return False
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def draw_zone(frame: np.ndarray, polygon: np.ndarray | None) -> None:
    if polygon is None:
        return
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon], (46, 97, 214))
    cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, dst=frame)
    cv2.polylines(frame, [polygon], True, (46, 97, 214), 2, cv2.LINE_AA)


def draw_label(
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


def detect_and_track_people(
    model: YOLO,
    tracker: sv.ByteTrack,
    frame: np.ndarray,
    confidence_threshold: float,
    image_size: int,
) -> sv.Detections:
    result = model(
        frame,
        imgsz=image_size,
        conf=confidence_threshold,
        verbose=False,
    )[0]
    detections = sv.Detections.from_ultralytics(result)
    if len(detections) > 0:
        detections = detections[
            (detections.class_id == PERSON_CLASS_ID)
            & (detections.confidence >= confidence_threshold)
        ]
    else:
        detections = sv.Detections.empty()
    return tracker.update_with_detections(detections)


def annotate_frame(
    frame: np.ndarray,
    tracked: sv.Detections,
    polygon: np.ndarray | None,
    frame_index: int,
    fps: float,
) -> tuple[np.ndarray, bool, bool]:
    annotated = frame.copy()
    draw_zone(annotated, polygon)

    has_person = len(tracked) > 0
    has_zone_hit = False
    tracker_ids = tracked.tracker_id
    confidences = tracked.confidence

    for index, box in enumerate(tracked.xyxy):
        x1, y1, x2, y2 = [int(value) for value in box]
        x1 = int(max(0, min(x1, frame.shape[1] - 1)))
        x2 = int(max(0, min(x2, frame.shape[1] - 1)))
        y1 = int(max(0, min(y1, frame.shape[0] - 1)))
        y2 = int(max(0, min(y2, frame.shape[0] - 1)))
        if x2 <= x1 or y2 <= y1:
            continue

        tracker_id = int(tracker_ids[index]) if tracker_ids is not None else None
        confidence = float(confidences[index]) if confidences is not None else 0.0
        foot_point = bottom_center(np.array([x1, y1, x2, y2]))
        inside_zone = point_in_polygon(foot_point, polygon)
        has_zone_hit = has_zone_hit or inside_zone
        color = (54, 71, 220) if inside_zone else (48, 180, 113)
        label = f"ID {tracker_id if tracker_id is not None else '-'} {confidence:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, foot_point, 4, color, -1)
        draw_label(annotated, label, x1, y1, color)

    timestamp = frame_index / fps if fps > 0 else 0.0
    cv2.putText(
        annotated,
        f"Frame {frame_index} | {timestamp:.1f}s",
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated, has_person, has_zone_hit


def build_output_path(input_path: Path, output_path: Path | None) -> Path:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path
    DEFAULT_OUTPUT_DIR.mkdir(exist_ok=True)
    return DEFAULT_OUTPUT_DIR / f"{input_path.stem}_processed_person_clip.mp4"


def process_clip(args: argparse.Namespace) -> Path:
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    output_path = build_output_path(input_path, Path(args.output).resolve() if args.output else None)
    capture = cv2.VideoCapture(str(input_path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_path}")

    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or args.fallback_fps)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    model = YOLO(args.model)
    tracker = sv.ByteTrack(
        track_activation_threshold=0.25,
        lost_track_buffer=45,
        minimum_matching_threshold=0.8,
        frame_rate=max(1, int(round(fps))),
        minimum_consecutive_frames=1,
    )

    zone_payload = read_json(Path(args.zone), {})
    zone_polygon = load_zone_polygon(Path(args.zone))
    zone_frame_size = zone_payload.get("frame_size") or {}

    writer: cv2.VideoWriter | None = None
    clip_started = False
    start_frame: int | None = None
    end_frame: int | None = None
    written_frames = 0
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            frame = resize_to_width(frame, args.width)
            frame = apply_input_effect(frame, args.effect, args.night_strength)
            target_height, target_width = frame.shape[:2]

            source_zone_size = (
                int(zone_frame_size.get("width") or source_width or target_width),
                int(zone_frame_size.get("height") or source_height or target_height),
            )
            target_zone = scale_polygon(
                zone_polygon,
                source_zone_size,
                (target_width, target_height),
            )

            tracked = detect_and_track_people(
                model=model,
                tracker=tracker,
                frame=frame,
                confidence_threshold=args.conf,
                image_size=args.imgsz,
            )
            annotated, has_person, has_zone_hit = annotate_frame(
                frame=frame,
                tracked=tracked,
                polygon=target_zone,
                frame_index=frame_index,
                fps=fps,
            )

            trigger_hit = has_zone_hit if args.trigger == "zone" else has_person
            if not clip_started and trigger_hit:
                clip_started = True
                start_frame = frame_index
                end_frame = min(
                    total_frames - 1 if total_frames > 0 else frame_index + int(args.duration * fps),
                    frame_index + int(args.duration * fps),
                )
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(output_path),
                    fourcc,
                    fps,
                    (target_width, target_height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create output video: {output_path}")
                print(
                    f"Clip starts at frame {start_frame} ({start_frame / fps:.2f}s), "
                    f"ends at frame {end_frame} ({end_frame / fps:.2f}s)."
                )

            if clip_started and writer is not None:
                writer.write(annotated)
                written_frames += 1
                if end_frame is not None and frame_index >= end_frame:
                    break

            if frame_index % args.progress_every == 0:
                print(f"Processed frame {frame_index}/{total_frames or '?'}")

            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if not clip_started:
        raise RuntimeError(
            "No matching segment found. Try lowering --conf or use --trigger person."
        )

    print(f"Saved {written_frames} frames to: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run local person detection/tracking on an MP4 and save an annotated clip "
            "from the first matching frame to N seconds later."
        )
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input MP4 path.")
    parser.add_argument("--output", default="", help="Output MP4 path.")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model path/name.")
    parser.add_argument("--zone", default=str(DEFAULT_ZONE_FILE), help="Saved zone JSON path.")
    parser.add_argument("--trigger", choices=["person", "zone"], default="person")
    parser.add_argument(
        "--effect",
        choices=["none", "night", "ir"],
        default="none",
        help="Apply an input simulation before detection and output.",
    )
    parser.add_argument(
        "--night-strength",
        choices=["dusk", "night", "deep-night"],
        default="night",
        help="Intensity used when --effect night is enabled.",
    )
    parser.add_argument("--duration", type=float, default=60.0, help="Clip duration after trigger, in seconds.")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--width", type=int, default=960, help="Processing/output width. Use 0 for original.")
    parser.add_argument("--fallback-fps", type=float, default=25.0)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    process_clip(parse_args())
