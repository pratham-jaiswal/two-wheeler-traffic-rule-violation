from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from inference_sdk.http.utils import executors as inference_executors


RIDER_HELMET_PLATE_MODEL = "helmet-rider-anpr-detection/12"
MOTORCYCLE_MODEL = "helmet-detection-project/13"
LANE_DIRECTION_MODEL = "two-wheeler-lane-detection/3"
PLATE_CLASSES = {"number_plate", "platenumber", "license_plate", "licence_plate"}
PLATE_CONFIDENCE = 0.2
LANE_DIRECTION_CONFIDENCE = {"front": 0.1, "rear": 0.4}
OTHER_CONFIDENCE = 0.4
ROBOFLOW_URL = "https://detect.roboflow.com"
OCR_URL = "https://api.ocr.space/parse/image"


class RequestLimitReached(RuntimeError):
    pass


@dataclass(frozen=True)
class PlatePreprocessConfig:
    padding_fraction: float = 0.08
    minimum_padding_pixels: int = 1
    low_resolution_width: int = 160
    low_resolution_height: int = 48
    blurry_variance_threshold: float = 50.0
    bright_clip_value: int = 250
    overexposed_fraction: float = 0.95
    target_height: int = 96
    max_upscale: float = 2.0
    max_dimension: int = 1600
    ocr_clahe: bool = False
    preview_clahe: bool = True
    clahe_clip_limit: float = 1.5
    clahe_tile_grid: tuple[int, int] = (8, 8)
    max_upload_bytes: int = 1_000_000
    png_compression: int = 3
    upload_resize_factor: float = 0.9

    def __post_init__(self):
        if not (0 <= self.padding_fraction <= 0.5 and self.minimum_padding_pixels >= 0):
            raise ValueError("Invalid plate padding settings")
        if not (self.low_resolution_width > 0 and self.low_resolution_height > 0 and self.blurry_variance_threshold >= 0):
            raise ValueError("Invalid plate quality settings")
        if not (0 <= self.bright_clip_value <= 255 and 0 <= self.overexposed_fraction <= 1):
            raise ValueError("Invalid plate exposure settings")
        if not (self.target_height > 0 and self.max_upscale >= 1 and self.max_dimension > 0):
            raise ValueError("Invalid plate resizing settings")
        if not (0 < self.clahe_clip_limit <= 1.5 and all(value > 0 for value in self.clahe_tile_grid)):
            raise ValueError("Invalid plate contrast settings")
        if not (self.max_upload_bytes > 0 and 0 <= self.png_compression <= 9 and 0 < self.upload_resize_factor < 1):
            raise ValueError("Invalid OCR upload settings")


class PlateQuality(TypedDict):
    quality_status: Literal["ok", "low_res", "blurry", "overexposed"]
    original_width: int
    original_height: int
    laplacian_variance: float
    bright_clipping_ratio: float
    applied_steps: list[str]


DEFAULT_PLATE_PREPROCESS_CONFIG = PlatePreprocessConfig()


@dataclass
class RequestBudget:
    roboflow_limit: int | None = 100
    ocr_limit: int | None = 10
    counts: dict[str, int] = field(default_factory=lambda: {"roboflow": 0, "ocr": 0})

    def __post_init__(self):
        if any(limit is not None and limit < 0 for limit in (self.roboflow_limit, self.ocr_limit)):
            raise ValueError("Request limits must not be negative")

    def consume(self, service: str):
        limit = self.roboflow_limit if service == "roboflow" else self.ocr_limit
        if limit is not None and self.counts[service] >= limit:
            raise RequestLimitReached(f"{service} request limit reached")
        self.counts[service] += 1


class BudgetedSession(requests.Session):
    def __init__(self, budget: RequestBudget):
        super().__init__()
        self.budget = budget

    def send(self, request, **kwargs):
        self.budget.consume("roboflow")
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = (10, 30)
        return super().send(request, **kwargs)


def sample_frame_indices(total_frames: int, frame_count: int, fps: float | None = None,
                         interval_seconds: float = 2.0) -> list[int]:
    if total_frames <= 0 or frame_count < 0:
        raise ValueError("Video frame count must be positive and requested frame count cannot be negative")
    if frame_count == 0:
        if fps is None or not math.isfinite(fps) or fps <= 0:
            raise ValueError("A valid video frame rate is required for interval sampling")
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("Frame interval must be a positive finite number")
        if interval_seconds >= total_frames / fps:
            return [0]
        return list(range(0, total_frames, max(1, round(fps * interval_seconds))))
    count = min(total_frames, frame_count)
    if count == 1:
        return [0]
    return [index * (total_frames - 1) // (count - 1) for index in range(count)]


def box(prediction: dict, width: int, height: int) -> tuple[int, int, int, int]:
    center_x, center_y = float(prediction["x"]), float(prediction["y"])
    half_width = float(prediction["width"]) / 2
    half_height = float(prediction["height"]) / 2
    return (
        max(0, min(width, int(center_x - half_width))),
        max(0, min(height, int(center_y - half_height))),
        max(0, min(width, int(center_x + half_width))),
        max(0, min(height, int(center_y + half_height))),
    )


def crop_prediction_to_frame(prediction: dict, left: int, top: int, scale_x: float, scale_y: float) -> dict:
    return {
        **prediction,
        "x": left + prediction["x"] * scale_x,
        "y": top + prediction["y"] * scale_y,
        "width": prediction["width"] * scale_x,
        "height": prediction["height"] * scale_y,
    }


def intersection_fraction(subject: dict, other: dict) -> float:
    left = max(subject["x"] - subject["width"] / 2, other["x"] - other["width"] / 2)
    top = max(subject["y"] - subject["height"] / 2, other["y"] - other["height"] / 2)
    right = min(subject["x"] + subject["width"] / 2, other["x"] + other["width"] / 2)
    bottom = min(subject["y"] + subject["height"] / 2, other["y"] + other["height"] / 2)
    area = subject["width"] * subject["height"]
    return max(0, right - left) * max(0, bottom - top) / area if area > 0 else 0.0


def associate_objects(motorcycles: list[dict], objects: list[dict]) -> list[list[dict]]:
    associations = [[] for _ in motorcycles]
    for item in objects:
        candidates = [
            (intersection_fraction(item, motorcycle), index)
            for index, motorcycle in enumerate(motorcycles)
        ]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= 0.5:
                associations[index].append(item)
    return associations


def associate_plates(motorcycles: list[dict], plates: list[dict]) -> list[list[dict]]:
    associations = [[] for _ in motorcycles]
    for plate in plates:
        candidates = sorted(
            ((intersection_fraction(plate, motorcycle), index) for index, motorcycle in enumerate(motorcycles)),
            reverse=True,
        )
        if not candidates or candidates[0][0] < 0.5:
            continue
        if len(candidates) > 1 and candidates[1][0] >= 0.5 and candidates[0][0] - candidates[1][0] < 0.15:
            continue
        associations[candidates[0][1]].append(plate)
    return associations


def normalized_class(prediction: dict) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(prediction.get("class", "")).casefold()).strip("_")


def classify_direction(predictions: list[dict], expected_direction: str) -> tuple[str, bool]:
    if expected_direction not in {"front", "rear"}:
        raise ValueError("Expected direction must be front or rear")
    observed = {normalized_class(item) for item in predictions} & {"front", "rear"}
    if "front" in observed:
        return "front", expected_direction != "front"
    if "rear" in observed:
        return "rear", expected_direction != "rear"
    return "uncertain", False


def filter_direction_predictions(predictions: list[dict]) -> list[dict]:
    return [item for item in predictions
            if item.get("confidence", 0) >= LANE_DIRECTION_CONFIDENCE.get(normalized_class(item), 1)]


def filter_predictions(predictions: list[dict]) -> list[dict]:
    return [item for item in predictions if item.get("confidence", 0) >= (
        PLATE_CONFIDENCE if normalized_class(item) in PLATE_CLASSES else OTHER_CONFIDENCE
    )]


def plate_crop(frame: np.ndarray, prediction: dict, config: PlatePreprocessConfig = DEFAULT_PLATE_PREPROCESS_CONFIG) -> np.ndarray:
    height, width = frame.shape[:2]
    left, top, right, bottom = box(prediction, width, height)
    if right <= left or bottom <= top:
        return frame[0:0, 0:0]
    padding_x = max(config.minimum_padding_pixels, round((right - left) * config.padding_fraction))
    padding_y = max(config.minimum_padding_pixels, round((bottom - top) * config.padding_fraction))
    return frame[max(0, top - padding_y):min(height, bottom + padding_y),
                 max(0, left - padding_x):min(width, right + padding_x)]


def helmet_status_boxes_overlap(first: dict, second: dict) -> bool:
    overlap = max(intersection_fraction(first, second), intersection_fraction(second, first))
    return overlap >= 0.6


def group_overlapping_helmet_statuses(predictions: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for prediction in sorted(predictions, key=lambda item: item.get("confidence", 0), reverse=True):
        matching_group = next(
            (group for group in groups if helmet_status_boxes_overlap(prediction, group[0])),
            None,
        )
        if matching_group is None:
            groups.append([prediction])
        else:
            matching_group.append(prediction)
    return groups


def classify_helmet_status_group(group: list[dict]) -> str | None:
    classes = {normalized_class(prediction) for prediction in group}
    has_no_helmet = bool(classes & {"without_helmet", "no_helmet", "nohelmet"})
    has_helmet = bool(classes & {"with_helmet", "helmet", "withhelmet"})
    if has_no_helmet and has_helmet:
        return "helmet_uncertain"
    if has_no_helmet:
        return "possible_no_helmet"
    return None


def classify_helmet_statuses(predictions: list[dict]) -> tuple[list[str], int]:
    groups = group_overlapping_helmet_statuses(predictions)
    flags = []
    for group in groups:
        flag = classify_helmet_status_group(group)
        if flag and flag not in flags:
            flags.append(flag)
    if len(groups) > 2:
        flags.append("possible_triple_riding")
    return flags, len(groups)


def prepare_plate_for_ocr(image: np.ndarray, config: PlatePreprocessConfig = DEFAULT_PLATE_PREPROCESS_CONFIG) -> tuple[np.ndarray, PlateQuality, bytes]:
    if image.size == 0:
        raise ValueError("Empty plate crop")
    if image.dtype != np.uint8:
        raise ValueError("Plate crop must contain 8-bit pixels")
    if image.ndim == 2:
        gray = image.copy()
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Plate crop must be grayscale or BGR")
    height, width = gray.shape
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    clipping_ratio = float(np.count_nonzero(gray >= config.bright_clip_value) / gray.size)
    if clipping_ratio >= config.overexposed_fraction:
        quality_status = "overexposed"
    elif width < config.low_resolution_width or height < config.low_resolution_height:
        quality_status = "low_res"
    elif blur_score < config.blurry_variance_threshold:
        quality_status = "blurry"
    else:
        quality_status = "ok"
    steps = ["grayscale"]
    scale = min(config.max_upscale, config.max_dimension / max(height, width), max(1.0, config.target_height / height))
    if scale != 1:
        interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
        dimensions = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, dimensions, interpolation=interpolation)
        steps.append("resize_linear" if scale > 1 else "resize_area")
    if config.ocr_clahe:
        gray = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=config.clahe_tile_grid).apply(gray)
        steps.append("gentle_clahe")
    while True:
        success, encoded = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, config.png_compression])
        if not success:
            raise ValueError("Plate image could not be encoded")
        if len(encoded) <= config.max_upload_bytes:
            break
        encoded_height, encoded_width = gray.shape
        if min(encoded_height, encoded_width) <= 1:
            raise ValueError("Plate image could not be prepared within the OCR upload limit")
        upload_scale = min(config.upload_resize_factor, config.upload_resize_factor * (config.max_upload_bytes / len(encoded)) ** 0.5)
        gray = cv2.resize(gray, (max(1, int(encoded_width * upload_scale)), max(1, int(encoded_height * upload_scale))), interpolation=cv2.INTER_AREA)
        if "resize_for_upload" not in steps:
            steps.append("resize_for_upload")
    quality: PlateQuality = {
        "quality_status": quality_status, "original_width": width, "original_height": height,
        "laplacian_variance": blur_score, "bright_clipping_ratio": clipping_ratio, "applied_steps": steps,
    }
    return gray, quality, encoded.tobytes()


def plate_preview(image: np.ndarray, config: PlatePreprocessConfig = DEFAULT_PLATE_PREPROCESS_CONFIG) -> np.ndarray:
    if not config.preview_clahe:
        return image.copy()
    return cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=config.clahe_tile_grid).apply(image)


def enhance_plate(image: np.ndarray, config: PlatePreprocessConfig = DEFAULT_PLATE_PREPROCESS_CONFIG) -> np.ndarray:
    ocr_image, _, _ = prepare_plate_for_ocr(image, config)
    return plate_preview(ocr_image, config)


def preprocess_plate(image: np.ndarray, config: PlatePreprocessConfig = DEFAULT_PLATE_PREPROCESS_CONFIG) -> bytes:
    _, _, encoded = prepare_plate_for_ocr(image, config)
    return encoded


def read_plate(image: np.ndarray, api_key: str, budget: RequestBudget) -> str:
    image_bytes = preprocess_plate(image)
    budget.consume("ocr")
    response = requests.post(
        OCR_URL,
        headers={"apikey": api_key},
        data={"isOverlayRequired": "false", "OCREngine": 2, "language": "eng"},
        files={"file": ("plate.png", image_bytes, "image/png")},
        timeout=(10, 30),
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("IsErroredOnProcessing"):
        raise ValueError("OCR service could not process the plate")
    results = payload.get("ParsedResults") or []
    return re.sub(r"\s+", "", (results[0].get("ParsedText") or "")) if results else ""


def draw_detections(frame: np.ndarray, predictions: list[dict]) -> np.ndarray:
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    line_width = max(3, round(max(height, width) / 720))
    text_scale = max(0.55, max(height, width) / 2400)
    colors = {"motorcyclist": (35, 155, 40), "rider": (35, 155, 40), "helmet": (210, 115, 20), "with helmet": (210, 115, 20), "without helmet": (20, 35, 220), "license_plate": (25, 100, 235), "number plate": (25, 100, 235), "face": (180, 90, 160), "head": (180, 90, 160)}
    for prediction in predictions:
        left, top, right, bottom = box(prediction, width, height)
        color = colors.get(prediction.get("class"), (100, 100, 100))
        cv2.rectangle(annotated, (left, top), (right, bottom), color, line_width)
        label = f"{prediction.get('class', 'object')} {prediction.get('confidence', 0):.2f}"
        cv2.putText(annotated, label, (left, max(16, top - 5)), cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, max(2, line_width // 2))
    return annotated


def emit(kind: str, data: dict):
    print(f"{kind} {json.dumps(data, ensure_ascii=True)}", flush=True)


def create_client(api_key: str, confidence: float, overlap: float) -> InferenceHTTPClient:
    client = InferenceHTTPClient(api_url=ROBOFLOW_URL, api_key=api_key)
    client.configure(InferenceConfiguration(confidence_threshold=confidence, iou_threshold=overlap, max_concurrent_requests=1))
    return client


def write_jpeg(path: Path, image: np.ndarray):
    if image.size == 0:
        raise ValueError("Evidence crop is empty")
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("Evidence image could not be encoded")
    path.write_bytes(encoded.tobytes())


def save_event(output_dir: Path, frame: np.ndarray, subject: dict, predictions: list[dict], plate: dict | None,
               flags: list[str], rider_count: int | None, frame_number: int, fps: float, plate_text: str, ocr_status: str,
               plate_source: str | None = None, direction: str = "uncertain",
               expected_direction: str | None = None):
    event_id = uuid4().hex
    event_dir = output_dir / event_id
    event_dir.mkdir(parents=True, exist_ok=False)
    height, width = frame.shape[:2]
    left, top, right, bottom = box(subject, width, height)
    write_jpeg(event_dir / "original.jpg", frame[top:bottom, left:right])
    write_jpeg(event_dir / "annotated.jpg", draw_detections(frame, predictions))
    plate_image_available = False
    plate_quality = None
    if plate is not None:
        original_plate = plate_crop(frame, plate)
        if original_plate.size:
            ocr_image, plate_quality, _ = prepare_plate_for_ocr(original_plate)
            write_jpeg(event_dir / "plate.jpg", original_plate)
            write_jpeg(event_dir / "plate_enhanced.jpg", plate_preview(ocr_image))
            plate_image_available = True
    metadata = {
        "id": event_id, "frame": frame_number, "video_time_seconds": frame_number / fps if fps > 0 else None,
        "violations": flags, "direction": direction, "expected_direction": expected_direction,
        "rider_count_estimate": rider_count,
        "plate_text": plate_text, "ocr_status": ocr_status, "review_status": "unreviewed",
        "plate_source": plate_source,
        "plate_quality": plate_quality,
        "plate_image_available": plate_image_available, "plate_enhanced_available": plate_image_available,
        "models": {
            "motorcycle": MOTORCYCLE_MODEL,
            "rider_helmet_plate": RIDER_HELMET_PLATE_MODEL,
            **({"lane_direction": LANE_DIRECTION_MODEL} if expected_direction else {}),
        }, "detections": predictions,
        "created_at": datetime.now().astimezone().isoformat(),
    }
    (event_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    emit("EVENT", {"id": event_id, "violations": flags})


@dataclass(frozen=True)
class MotorcycleCrop:
    image: np.ndarray
    left: int
    top: int
    scale_x: float
    scale_y: float


@dataclass(frozen=True)
class VideoAnalysisContext:
    rider_client: InferenceHTTPClient
    direction_client: InferenceHTTPClient
    expected_direction: str | None
    ocr_key: str | None
    budget: RequestBudget
    destination: Path
    fps: float
    sample_count: int


def emit_progress(processed: int, context: VideoAnalysisContext, stage: str, **details):
    progress = {
        "processed": processed,
        "total": context.sample_count,
        "requests": context.budget.counts,
        "stage": stage,
    }
    progress.update(details)
    emit("PROGRESS", progress)


def read_sampled_frame(capture: cv2.VideoCapture, frame_number: int) -> tuple[np.ndarray, np.ndarray]:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, original = capture.read()
    if not success:
        raise ValueError("A selected video frame could not be read")
    height, width = original.shape[:2]
    scale = min(1.0, 1280 / max(width, height))
    inference_frame = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else original
    return original, inference_frame


def detect_frame_motorcycles(inference_frame: np.ndarray, original: np.ndarray,
                             client: InferenceHTTPClient) -> tuple[list[dict], list[dict], list[list[dict]]]:
    height, width = original.shape[:2]
    predictions = filter_predictions(client.infer(inference_frame, model_id=MOTORCYCLE_MODEL)["predictions"])
    original_predictions = [
        crop_prediction_to_frame(item, 0, 0, width / inference_frame.shape[1], height / inference_frame.shape[0])
        for item in predictions
    ]
    motorcycles = [item for item in original_predictions if normalized_class(item) in {"motorcyclist", "motorcycle", "bike"}]
    plates = [item for item in original_predictions if normalized_class(item) in PLATE_CLASSES]
    return original_predictions, motorcycles, associate_plates(motorcycles, plates)


def create_motorcycle_crop(frame: np.ndarray, motorcycle: dict) -> MotorcycleCrop | None:
    height, width = frame.shape[:2]
    left, top, right, bottom = box(motorcycle, width, height)
    if right <= left or bottom <= top:
        return None
    padding_x = round((right - left) * 0.1)
    padding_y = round((bottom - top) * 0.1)
    crop_left, crop_top = max(0, left - padding_x), max(0, top - padding_y)
    crop_right, crop_bottom = min(width, right + padding_x), min(height, bottom + padding_y)
    crop = frame[crop_top:crop_bottom, crop_left:crop_right]
    scale = min(1.0, 1280 / max(crop.shape[:2]))
    crop_input = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop
    return MotorcycleCrop(
        crop_input,
        crop_left,
        crop_top,
        crop.shape[1] / crop_input.shape[1],
        crop.shape[0] / crop_input.shape[0],
    )


def map_crop_predictions(predictions: list[dict], crop: MotorcycleCrop) -> list[dict]:
    return [crop_prediction_to_frame(item, crop.left, crop.top, crop.scale_x, crop.scale_y) for item in predictions]


def analyze_direction_crop(crop: MotorcycleCrop, motorcycle_index: int, motorcycle_count: int,
                           processed: int, context: VideoAnalysisContext) -> tuple[str, bool, list[dict]]:
    if context.expected_direction is None:
        return "uncertain", False, []
    emit_progress(processed, context, "checking_direction", current_bike=motorcycle_index + 1,
                  total_bikes=motorcycle_count)
    predictions = filter_direction_predictions(
        context.direction_client.infer(crop.image, model_id=LANE_DIRECTION_MODEL)["predictions"]
    )
    mapped_predictions = map_crop_predictions(predictions, crop)
    direction, wrong_way = classify_direction(mapped_predictions, context.expected_direction)
    return direction, wrong_way, mapped_predictions


def analyze_rider_crop(crop: MotorcycleCrop, motorcycles: list[dict], motorcycle_index: int,
                       context: VideoAnalysisContext) -> tuple[list[dict], list[dict], list[str], int | None]:
    predictions = filter_predictions(
        context.rider_client.infer(crop.image, model_id=RIDER_HELMET_PLATE_MODEL)["predictions"]
    )
    mapped_predictions = map_crop_predictions(predictions, crop)
    owned_predictions = associate_objects(motorcycles, mapped_predictions)[motorcycle_index]
    helmet_statuses = [
        item for item in owned_predictions
        if normalized_class(item) in {"with_helmet", "without_helmet", "helmet", "withhelmet", "no_helmet", "nohelmet"}
    ]
    flags, rider_count = classify_helmet_statuses(helmet_statuses) if helmet_statuses else ([], None)
    return mapped_predictions, owned_predictions, flags, rider_count


def analyze_associated_plate(frame: np.ndarray, mapped_predictions: list[dict], motorcycles: list[dict],
                             full_plate_group: list[dict], motorcycle_index: int, motorcycle_count: int,
                             processed: int, context: VideoAnalysisContext) -> tuple[dict | None, str | None, str, str]:
    crop_plate_group = associate_plates(
        motorcycles,
        [item for item in mapped_predictions if normalized_class(item) in PLATE_CLASSES],
    )[motorcycle_index]
    plates = crop_plate_group or full_plate_group
    best_plate = max(plates, key=lambda item: item.get("confidence", 0), default=None)
    if best_plate is None:
        return None, None, "", "not_detected"

    plate_source = "bike_crop" if crop_plate_group else "full_frame"
    plate_image = plate_crop(frame, best_plate)
    plate_text = ""
    ocr_status = "unavailable"
    has_ocr_budget = context.budget.ocr_limit is None or context.budget.counts["ocr"] < context.budget.ocr_limit
    if plate_image.size and context.ocr_key and has_ocr_budget:
        emit_progress(processed, context, "reading_plate", current_bike=motorcycle_index + 1,
                      total_bikes=motorcycle_count)
        try:
            plate_text = read_plate(plate_image, context.ocr_key, context.budget)
            ocr_status = "read" if plate_text else "unreadable"
        except (requests.RequestException, ValueError, RequestLimitReached):
            ocr_status = "failed"
    return best_plate, plate_source, plate_text, ocr_status


def process_motorcycle(frame: np.ndarray, motorcycle: dict, motorcycle_index: int, motorcycles: list[dict],
                       full_plate_group: list[dict], frame_number: int, processed: int,
                       original_predictions: list[dict], context: VideoAnalysisContext):
    crop = create_motorcycle_crop(frame, motorcycle)
    if crop is None:
        return
    direction, wrong_way, direction_predictions = analyze_direction_crop(
        crop, motorcycle_index, len(motorcycles), processed, context
    )
    mapped_predictions, owned_predictions, flags, rider_count = analyze_rider_crop(
        crop, motorcycles, motorcycle_index, context
    )
    if wrong_way:
        flags.append("possible_wrong_way")
    if not flags:
        return

    plate, plate_source, plate_text, ocr_status = analyze_associated_plate(
        frame, mapped_predictions, motorcycles, full_plate_group, motorcycle_index,
        len(motorcycles), processed, context,
    )
    save_event(
        context.destination, frame, motorcycle,
        [*original_predictions, *owned_predictions, *direction_predictions], plate,
        flags, rider_count, frame_number, context.fps, plate_text, ocr_status,
        plate_source, direction, context.expected_direction,
    )


def process_sampled_frame(capture: cv2.VideoCapture, frame_number: int, processed: int,
                          context: VideoAnalysisContext):
    emit_progress(processed, context, "detecting_vehicles")
    original, inference_frame = read_sampled_frame(capture, frame_number)
    original_predictions, motorcycles, full_plate_groups = detect_frame_motorcycles(
        inference_frame, original, context.rider_client
    )
    for motorcycle_index, motorcycle in enumerate(motorcycles):
        emit_progress(processed, context, "analyzing_motorcycle", current_bike=motorcycle_index + 1,
                      total_bikes=len(motorcycles))
        process_motorcycle(
            original, motorcycle, motorcycle_index, motorcycles, full_plate_groups[motorcycle_index],
            frame_number, processed, original_predictions, context,
        )
    emit_progress(processed + 1, context, "frame_complete")


def analyze_video(video_path: str, frame_count: int, budget: RequestBudget, output_dir: str | None = None,
                  frame_interval_seconds: float = 2.0, expected_direction: str | None = None):
    if expected_direction is not None and expected_direction not in {"front", "rear"}:
        raise ValueError("Expected direction must be front or rear")
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError("Unable to open the input video")
    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_indices = sample_frame_indices(total_frames, frame_count, fps, frame_interval_seconds)
        load_dotenv()
        roboflow_key = os.environ.get("ROBOFLOW_API_KEY")
        ocr_key = os.environ.get("OCR_SPACE_API")
        if not roboflow_key:
            raise ValueError("Roboflow API configuration is missing")
        rider_client = create_client(roboflow_key, PLATE_CONFIDENCE, 0.4)
        direction_client = create_client(roboflow_key, min(LANE_DIRECTION_CONFIDENCE.values()), 0.4) if expected_direction else rider_client
        destination = Path(output_dir) if output_dir else Path("Violations") / datetime.now().strftime("%d-%m-%Y") / uuid4().hex
        destination.mkdir(parents=True, exist_ok=True)
        context = VideoAnalysisContext(
            rider_client, direction_client, expected_direction, ocr_key, budget,
            destination, fps, len(frame_indices),
        )
        processed = 0
        for processed, frame_number in enumerate(frame_indices):
            process_sampled_frame(capture, frame_number, processed, context)
            processed += 1
        return {"status": "completed", "processed": processed, "total": len(frame_indices), "requests": budget.counts}
    finally:
        capture.release()


def main(video_path: str = "input.mp4", frame_count: int = 10, roboflow_limit: int = 100,
    ocr_limit: int = 10, output_dir: str | None = None, unlimited_requests: bool = False,
    frame_interval_seconds: float = 2.0, expected_direction: str | None = None):
    budget = RequestBudget(None, None) if unlimited_requests else RequestBudget(roboflow_limit, ocr_limit)
    session = BudgetedSession(budget)
    sessions = inference_executors._REQUESTS_SESSION_LOCAL
    previous_session = getattr(sessions, "session", None)
    sessions.session = session
    try:
        result = analyze_video(video_path, frame_count, budget, output_dir, frame_interval_seconds, expected_direction)
        emit("SUMMARY", result)
        return result
    except RequestLimitReached:
        emit("SUMMARY", {"status": "partial", "reason": "Roboflow request limit reached", "requests": budget.counts})
        return {"status": "partial", "requests": budget.counts}
    finally:
        session.close()
        if previous_session is None:
            del sessions.session
        else:
            sessions.session = previous_session


def cli():
    parser = argparse.ArgumentParser(description="Analyze a recorded traffic video")
    parser.add_argument("--video", default="input.mp4")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--frame-interval", type=float, default=2.0, help="Seconds between samples when --frames is 0")
    parser.add_argument("--roboflow-limit", type=int, default=100)
    parser.add_argument("--ocr-limit", type=int, default=10)
    parser.add_argument("--unlimited-requests", action="store_true")
    parser.add_argument("--expected-direction", choices=("front", "rear"), help="Normal visible motorcycle view for a fixed single-lane camera")
    parser.add_argument("--output")
    args = parser.parse_args()
    try:
        result = main(args.video, args.frames, args.roboflow_limit, args.ocr_limit, args.output,
                  args.unlimited_requests, args.frame_interval, args.expected_direction)
        return 2 if result["status"] == "partial" else 0
    except (ValueError, OSError, requests.RequestException):
        emit("ERROR", {"message": "Analysis failed. Check the video, configuration, and network connection."})
        return 1


if __name__ == "__main__":
    sys.exit(cli())