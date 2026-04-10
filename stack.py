#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

EPSILON = 1e-9
FORWARD_BACKWARD_TRACK_THRESHOLD = 1.5
POI_TRACK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
ECC_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
TEMPORAL_SMOOTH_KERNEL = np.array([1.0, 5.0, 8.0, 5.0, 1.0], dtype=np.float32)
TEMPORAL_SMOOTH_OFFSETS = np.array([-2, -1, 0, 1, 2], dtype=np.int32)
EMPTY_POINTS = np.zeros((0, 1, 2), dtype=np.float32)

POITrack = tuple[np.ndarray, np.ndarray]


@dataclass
class FrameMetrics:
    path: Path
    sharpness: float
    dx: float = 0.0
    dy: float = 0.0
    theta_deg: float = 0.0
    ecc: float = 0.0
    align_error: float = 0.0
    weight: float = 0.0
    kept: bool = False


@dataclass(frozen=True)
class OutputPaths:
    stacked_image: Path
    debug_csv: Path
    intensity_dir: Path
    poi_tracks_dir: Path | None


@dataclass(frozen=True)
class RejectionThresholds:
    align_error: float
    ecc_floor: float
    shift: float
    rotation_deg: float


@dataclass(frozen=True)
class WeightReferences:
    sharpness: float
    align_error: float
    ecc: float
    motion: float


# Define the CLI contract for stacking, POI selection, and debug outputs.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Moon photo stacker: ranks frames by sharpness, aligns by translation, "
            "rejects outliers, and performs robust sigma-clipped weighted stacking."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=Path("frames_data"))
    parser.add_argument("--pattern", type=str, default="frame_*.png")
    parser.add_argument("--output", type=Path, default=Path("moon_stack_uv.png"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_files"))
    parser.add_argument("--max-candidates", type=int, default=120)
    parser.add_argument("--min-keep", type=int, default=16)
    parser.add_argument("--reject-mad", type=float, default=3.0)
    parser.add_argument("--max-shift", type=float, default=40.0)
    parser.add_argument("--max-rotation-deg", type=float, default=3.0)
    parser.add_argument("--clip-sigma", type=float, default=2.5)
    parser.add_argument(
        "--upscale",
        type=float,
        default=1.0,
        help="Upscale factor for final stacked image. 1.0 keeps native resolution.",
    )
    parser.add_argument("--no-crop", action="store_true")
    parser.add_argument("--debug-csv", type=Path, default=None)
    parser.add_argument(
        "--poi",
        action="append",
        default=[],
        metavar="X,Y",
        help="Point of interest on first frame (repeat flag for multiple points). Example: --poi 960,540",
    )
    parser.add_argument(
        "--select-poi",
        action="store_true",
        help="Open first frame, select POIs, print coordinates, and exit.",
    )
    parser.add_argument(
        "--poi-count",
        type=int,
        default=None,
        help="Optional target number of POIs to select in GUI mode.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def stamp_path(path: Path, stamp: str, output_dir: Path) -> Path:
    return output_dir / f"{path.stem}_{stamp}{path.suffix}"


def empty_points() -> np.ndarray:
    return EMPTY_POINTS.copy()


# Build the timestamped output paths for one stack run.
def build_output_paths(
    output_dir: Path,
    output_name: Path,
    debug_csv_name: Path | None,
    timestamp: str,
    has_poi: bool,
) -> OutputPaths:
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_name = debug_csv_name or Path("stack_debug.csv")
    intensity_dir = output_dir / f"frame_intensity_{timestamp}"
    intensity_dir.mkdir(parents=True, exist_ok=True)
    poi_tracks_dir = output_dir / f"poi_tracks_{timestamp}" if has_poi else None
    return OutputPaths(
        stacked_image=stamp_path(output_name, timestamp, output_dir),
        debug_csv=stamp_path(debug_name, timestamp, output_dir),
        intensity_dir=intensity_dir,
        poi_tracks_dir=poi_tracks_dir,
    )


# Find and validate the input frame list before any processing starts.
def collect_input_paths(input_dir: Path, pattern: str) -> list[Path]:
    if not input_dir.exists():
        raise RuntimeError(f"Input dir not found: {input_dir}")
    paths = sorted(input_dir.glob(pattern))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 images matching {pattern} in {input_dir}")
    return paths


def write_intensity_png(gray_float: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gray_u8 = np.clip(gray_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if not cv2.imwrite(str(out_path), gray_u8):
        raise RuntimeError(f"Failed to write intensity PNG: {out_path}")


def write_color_png(image_float: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image_u8 = np.clip(image_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if not cv2.imwrite(str(out_path), image_u8):
        raise RuntimeError(f"Failed to write output PNG: {out_path}")


def export_quality_score(frame: FrameMetrics | None) -> float:
    if frame is None:
        return 0.75

    keep_term = 1.0 if frame.kept else 0.20
    ecc_term = float(min(1.2, max(0.4, frame.ecc + 0.2)))
    error_term = float(1.0 / (1.0 + (28.0 * max(0.0, frame.align_error))))
    return max(0.2, min(1.5, keep_term * ecc_term * error_term))


def relative_euclidean_matrix(anchor: FrameMetrics, current: FrameMetrics) -> np.ndarray:
    current_matrix = euclidean_matrix(current.theta_deg, current.dx, current.dy)
    anchor_matrix = euclidean_matrix(anchor.theta_deg, anchor.dx, anchor.dy)

    current_h = np.eye(3, dtype=np.float32)
    anchor_h = np.eye(3, dtype=np.float32)
    current_h[:2, :] = current_matrix
    anchor_h[:2, :] = anchor_matrix
    return (np.linalg.inv(anchor_h) @ current_h)[:2, :].astype(np.float32)


def align_gray_to_anchor(gray: np.ndarray, frame: FrameMetrics | None, anchor: FrameMetrics | None) -> np.ndarray:
    if frame is None or anchor is None:
        return gray

    relative_matrix = relative_euclidean_matrix(anchor, frame)
    return cv2.warpAffine(
        gray,
        relative_matrix,
        (gray.shape[1], gray.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
        borderValue=0.0,
    )


def temporally_smooth_intensity_frames(frames: list[np.ndarray], quality_scores: list[float]) -> list[np.ndarray]:
    smoothed_frames: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        weighted_sum = np.zeros_like(frame, dtype=np.float32)
        total_weight = 0.0
        for tap, offset in zip(TEMPORAL_SMOOTH_KERNEL, TEMPORAL_SMOOTH_OFFSETS):
            neighbor_index = index + int(offset)
            if neighbor_index < 0 or neighbor_index >= len(frames):
                continue
            weight = float(tap * quality_scores[neighbor_index])
            weighted_sum += frames[neighbor_index] * weight
            total_weight += weight
        if total_weight > 1e-8:
            smoothed_frames.append(weighted_sum / total_weight)
        else:
            smoothed_frames.append(frame)
    return smoothed_frames


def stabilize_intensity_sequence(frames: list[np.ndarray], quality_scores: list[float]) -> list[np.ndarray]:
    stabilized_frames: list[np.ndarray] = []
    previous_frame: np.ndarray | None = None

    for frame, quality in zip(frames, quality_scores):
        quality_norm = min(1.0, max(0.0, quality))
        output = frame
        if previous_frame is not None:
            blend_alpha = 0.32 + (0.30 * quality_norm)
            output = (blend_alpha * output) + ((1.0 - blend_alpha) * previous_frame)
            max_step = 0.008 + (0.016 * quality_norm)
            output = previous_frame + np.clip(output - previous_frame, -max_step, max_step)
        stabilized_frames.append(output)
        previous_frame = output
    return stabilized_frames


# Export a stabilized aligned intensity sequence for inspection and scoring.
def write_aligned_intensity_frames(
    source_paths: list[Path],
    gray_cache: dict[Path, np.ndarray],
    metrics_by_path: dict[Path, FrameMetrics],
    output_dir: Path,
    kept_only: bool,
    verbose: bool,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    anchor_frame = metrics_by_path.get(source_paths[0]) if source_paths else None

    export_paths: list[Path] = []
    aligned_frames: list[np.ndarray] = []
    quality_scores: list[float] = []
    for path in source_paths:
        frame = metrics_by_path.get(path)
        if kept_only and (frame is None or not frame.kept):
            continue

        aligned = align_gray_to_anchor(gray_cache[path], frame, anchor_frame)
        aligned = cv2.GaussianBlur(aligned, (0, 0), 0.8)

        export_paths.append(path)
        aligned_frames.append(aligned)
        quality_scores.append(export_quality_score(frame))

    if not export_paths:
        return 0

    smoothed_frames = temporally_smooth_intensity_frames(aligned_frames, quality_scores)
    stabilized_frames = stabilize_intensity_sequence(smoothed_frames, quality_scores)

    for index, (path, frame) in enumerate(zip(export_paths, stabilized_frames), start=1):
        write_intensity_png(frame, output_dir / path.name)
        if verbose and index % 20 == 0:
            print(f"[intensity] wrote {index} frames")
    return len(export_paths)


def read_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image


def to_gray_float(img_bgr_u8: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0


# Parse `--poi` values and reject coordinates that are outside the first frame.
def parse_poi_list(poi_tokens: list[str], width: int, height: int) -> np.ndarray:
    points: list[list[float]] = []
    for token in poi_tokens:
        parts = token.split(",")
        if len(parts) != 2:
            raise RuntimeError(f"Invalid --poi value '{token}'. Expected X,Y.")
        try:
            x = float(parts[0].strip())
            y = float(parts[1].strip())
        except ValueError as exc:
            raise RuntimeError(f"Invalid --poi value '{token}'. X and Y must be numeric.") from exc
        if x < 0.0 or y < 0.0 or x >= float(width) or y >= float(height):
            raise RuntimeError(f"--poi value '{token}' is outside frame bounds 0..{width-1}, 0..{height-1}.")
        points.append([x, y])
    if not points:
        return empty_points()
    return np.array(points, dtype=np.float32).reshape(-1, 1, 2)


# Let the user click POIs on the first frame and return them as float coordinates.
def select_poi_interactive(first_frame: np.ndarray, target_count: int | None = None) -> np.ndarray:
    window = "Select POIs (left-click add, backspace undo, enter finish, q/esc cancel)"
    points: list[list[float]] = []
    frame_h, frame_w = first_frame.shape[:2]
    done = False
    cancelled = False

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal done
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < frame_w and 0 <= y < frame_h:
            points.append([float(x), float(y)])
            if target_count is not None and len(points) >= target_count:
                done = True

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, on_mouse)
        while not done:
            canvas = first_frame.copy()
            for index, point in enumerate(points, start=1):
                x = int(round(point[0]))
                y = int(round(point[1]))
                cv2.circle(canvas, (x, y), 4, (0, 255, 0), thickness=-1, lineType=cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    str(index),
                    (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10, 32):
                break
            if key in (8, 127) and points:
                points.pop()
            if key in (27, ord("q")):
                cancelled = True
                break
    except cv2.error as exc:
        raise RuntimeError("Unable to open GUI for POI selection. Use --poi X,Y in headless environments.") from exc
    finally:
        cv2.destroyAllWindows()

    if cancelled or not points:
        return empty_points()
    return np.array(points, dtype=np.float32).reshape(-1, 1, 2)


def format_poi_flags(points: np.ndarray) -> str:
    return " ".join(
        f"--poi {int(round(float(point[0])))},{int(round(float(point[1])))}"
        for point in points.reshape(-1, 2)
    )


# Run POI selection mode and print the chosen coordinates in CLI-ready form.
def handle_poi_selection_mode(first_frame: np.ndarray, target_count: int | None) -> None:
    gui_points = select_poi_interactive(first_frame, target_count=target_count)
    if gui_points.size == 0:
        print("No POIs selected.")
        return

    print("Selected POIs:")
    for point in gui_points.reshape(-1, 2):
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        print(f"{x},{y}")
    print("CLI form:")
    print(f"uv run stack.py {format_poi_flags(gui_points)}")


def draw_poi_circles(img_bgr: np.ndarray, points: np.ndarray, alive: np.ndarray) -> np.ndarray:
    output = img_bgr.copy()
    for index, point in enumerate(points.reshape(-1, 2)):
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        color = (0, 255, 0) if bool(alive[index]) else (0, 0, 255)
        cv2.circle(output, (x, y), 4, color, thickness=-1, lineType=cv2.LINE_AA)
    return output


def write_poi_frame(image: np.ndarray, out_path: Path) -> None:
    if not cv2.imwrite(str(out_path), image):
        raise RuntimeError(f"Failed to write POI annotated frame: {out_path}")


def track_poi_step(prev_gray: np.ndarray, cur_gray: np.ndarray, points: np.ndarray, alive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    next_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        cur_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=POI_TRACK_CRITERIA,
    )
    if next_points is None or forward_status is None:
        return points, np.zeros_like(alive)

    back_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        cur_gray,
        prev_gray,
        next_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=POI_TRACK_CRITERIA,
    )
    if back_points is None or backward_status is None:
        return points, np.zeros_like(alive)

    forward_ok = forward_status.reshape(-1).astype(bool)
    backward_ok = backward_status.reshape(-1).astype(bool)
    backward_error = np.linalg.norm(points.reshape(-1, 2) - back_points.reshape(-1, 2), axis=1)
    tracked_ok = forward_ok & backward_ok & (backward_error <= FORWARD_BACKWARD_TRACK_THRESHOLD)

    updated_points = points.copy()
    updated_points[tracked_ok] = next_points[tracked_ok]
    return updated_points, alive & tracked_ok


# Track POIs across the source sequence and write annotated preview frames.
def track_and_annotate_poi(
    paths: list[Path],
    initial_points: np.ndarray,
    output_dir: Path,
    verbose: bool,
) -> dict[Path, POITrack]:
    if not paths or initial_points.size == 0:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    previous_color = read_color(paths[0])
    previous_gray = cv2.cvtColor(previous_color, cv2.COLOR_BGR2GRAY)
    points = initial_points.copy()
    alive = np.ones((points.shape[0],), dtype=bool)

    tracked: dict[Path, POITrack] = {
        paths[0]: (points.reshape(-1, 2).copy(), alive.copy())
    }
    write_poi_frame(draw_poi_circles(previous_color, points, alive), output_dir / paths[0].name)

    for index, path in enumerate(paths[1:], start=2):
        color = read_color(path)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        points, alive = track_poi_step(previous_gray, gray, points, alive)

        out_path = output_dir / path.name
        write_poi_frame(draw_poi_circles(color, points, alive), out_path)
        tracked[path] = (points.reshape(-1, 2).copy(), alive.copy())
        previous_gray = gray

        if verbose and (index % 20 == 0 or index == len(paths)):
            print(f"[poi] annotated {index}/{len(paths)} frames")
    return tracked


def center_roi(gray: np.ndarray, frac: float = 0.82) -> np.ndarray:
    height, width = gray.shape
    roi_height = max(16, int(height * frac))
    roi_width = max(16, int(width * frac))
    y0 = (height - roi_height) // 2
    x0 = (width - roi_width) // 2
    return gray[y0 : y0 + roi_height, x0 : x0 + roi_width]


def sharpness_score(gray: np.ndarray) -> float:
    roi = center_roi(gray)
    laplacian = cv2.Laplacian(roi, cv2.CV_32F, ksize=3)
    return float(laplacian.var())


def preprocess_for_alignment(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.2)
    band_pass = blurred - cv2.GaussianBlur(blurred, (0, 0), 4.0)
    mean_value = float(np.mean(band_pass))
    std_value = float(np.std(band_pass) + 1e-6)
    return (band_pass - mean_value) / std_value


def build_hann(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    return cv2.createHanningWindow((width, height), cv2.CV_32F)


def warp_euclidean(
    img: np.ndarray,
    theta_deg: float,
    dx: float,
    dy: float,
    flags: int,
    border_mode: int,
    border_value: float = 0.0,
    out_width: int | None = None,
    out_height: int | None = None,
) -> np.ndarray:
    height, width = img.shape[:2]
    target_width = width if out_width is None else out_width
    target_height = height if out_height is None else out_height
    matrix = euclidean_matrix(theta_deg, dx, dy)
    return cv2.warpAffine(
        img,
        matrix,
        (target_width, target_height),
        flags=flags,
        borderMode=border_mode,
        borderValue=border_value,
    )


def euclidean_matrix(theta_deg: float, dx: float, dy: float) -> np.ndarray:
    radians = math.radians(theta_deg)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    return np.array([[cosine, -sine, dx], [sine, cosine, dy]], dtype=np.float32)


# Estimate translation and small rotation from the current frame into the reference frame.
def estimate_transform(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    max_shift: float,
    max_rotation_deg: float,
) -> tuple[float, float, float, float]:
    ref_preprocessed = preprocess_for_alignment(ref_gray)
    cur_preprocessed = preprocess_for_alignment(cur_gray)
    window = build_hann(ref_preprocessed.shape)
    (dx0, dy0), _ = cv2.phaseCorrelate(ref_preprocessed, cur_preprocessed, window)

    warp = np.array([[1.0, 0.0, float(dx0)], [0.0, 1.0, float(dy0)]], dtype=np.float32)
    ecc = 0.0
    try:
        ecc, warp = cv2.findTransformECC(
            ref_preprocessed,
            cur_preprocessed,
            warp,
            cv2.MOTION_EUCLIDEAN,
            ECC_CRITERIA,
            inputMask=None,
            gaussFiltSize=5,
        )
    except cv2.error:
        pass

    cosine = float(warp[0, 0])
    sine = float(warp[1, 0])
    theta_deg = math.degrees(math.atan2(sine, cosine))
    dx = float(warp[0, 2])
    dy = float(warp[1, 2])
    if math.hypot(dx, dy) > max_shift or abs(theta_deg) > max_rotation_deg:
        return dx, dy, theta_deg, ecc
    return dx, dy, theta_deg, ecc


def alignment_error(ref_gray: np.ndarray, cur_gray: np.ndarray, dx: float, dy: float, theta_deg: float) -> float:
    aligned = warp_euclidean(
        cur_gray,
        theta_deg,
        dx,
        dy,
        flags=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_REFLECT,
    ).astype(np.float32)
    ref_roi = center_roi(ref_gray, frac=0.8)
    aligned_roi = center_roi(aligned, frac=0.8)

    ref_grad_x = cv2.Sobel(ref_roi, cv2.CV_32F, 1, 0, ksize=3)
    ref_grad_y = cv2.Sobel(ref_roi, cv2.CV_32F, 0, 1, ksize=3)
    aligned_grad_x = cv2.Sobel(aligned_roi, cv2.CV_32F, 1, 0, ksize=3)
    aligned_grad_y = cv2.Sobel(aligned_roi, cv2.CV_32F, 0, 1, ksize=3)

    difference = np.abs(ref_grad_x - aligned_grad_x) + np.abs(ref_grad_y - aligned_grad_y)
    return float(np.mean(difference))


def robust_threshold(values: np.ndarray, reject_mad: float) -> float:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)) + EPSILON)
    sigma = 1.4826 * mad
    return median + reject_mad * sigma


def robust_low_threshold(values: np.ndarray, reject_mad: float) -> float:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)) + EPSILON)
    sigma = 1.4826 * mad
    return median - reject_mad * sigma


def normalize_weight(
    sharpness: float,
    align_error_value: float,
    ecc: float,
    motion_norm: float,
    refs: WeightReferences,
) -> float:
    sharpness_term = min(2.0, max(0.2, sharpness / (refs.sharpness + EPSILON)))
    align_term = math.exp(-align_error_value / (refs.align_error + EPSILON))
    ecc_term = min(1.4, max(0.35, ecc / (refs.ecc + EPSILON)))
    motion_term = math.exp(-motion_norm / (refs.motion + EPSILON))
    return float(sharpness_term * align_term * ecc_term * motion_term)


def kept_frames(items: list[FrameMetrics]) -> list[FrameMetrics]:
    return [item for item in items if item.kept]


def normalized_motion(dx: float, dy: float, theta_deg: float, max_shift: float, max_rotation_deg: float) -> float:
    shift_term = math.hypot(dx, dy) / (max_shift + EPSILON)
    rotation_term = abs(theta_deg) / (max_rotation_deg + EPSILON)
    return float(shift_term + rotation_term)


def compute_valid_mask(
    output_height: int,
    output_width: int,
    dx: float,
    dy: float,
    theta_deg: float,
) -> np.ndarray:
    ones = np.ones((output_height, output_width), dtype=np.float32)
    valid = warp_euclidean(
        ones,
        theta_deg,
        dx,
        dy,
        flags=cv2.INTER_NEAREST,
        border_mode=cv2.BORDER_CONSTANT,
        border_value=0.0,
        out_width=output_width,
        out_height=output_height,
    )
    return valid[..., None]


def phase_translation_response(ref_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float, float]:
    ref_preprocessed = preprocess_for_alignment(ref_gray)
    cur_preprocessed = preprocess_for_alignment(cur_gray)
    window = build_hann(ref_preprocessed.shape)
    (dx, dy), response = cv2.phaseCorrelate(ref_preprocessed, cur_preprocessed, window)
    return float(dx), float(dy), float(response)


# Pick a sharp frame that also looks stable relative to the rest of the candidate set.
def choose_reference_frame(
    candidates: list[FrameMetrics],
    gray_cache: dict[Path, np.ndarray],
    max_shift: float,
) -> FrameMetrics:
    if len(candidates) <= 2:
        return candidates[0]

    reference_pool = candidates[: min(10, len(candidates))]
    probe_pool = candidates[: min(36, len(candidates))]
    best_reference = reference_pool[0]
    best_score = float("inf")

    for reference in reference_pool:
        shift_values: list[float] = []
        bad_response_values: list[float] = []
        reference_gray = gray_cache[reference.path]

        for probe in probe_pool:
            if probe.path == reference.path:
                continue
            dx, dy, response = phase_translation_response(reference_gray, gray_cache[probe.path])
            shift_values.append(min(math.hypot(dx, dy), max_shift * 2.0))
            bad_response_values.append(1.0 - min(1.0, max(0.0, response)))

        if not shift_values:
            continue

        score = float(np.median(np.array(shift_values, dtype=np.float64))) + (
            0.5 * max_shift * float(np.median(np.array(bad_response_values, dtype=np.float64)))
        )
        if score < best_score or (abs(score - best_score) <= EPSILON and reference.sharpness > best_reference.sharpness):
            best_reference = reference
            best_score = score

    return best_reference


def quality_rank_key(frame: FrameMetrics) -> tuple[float, float, float]:
    return (frame.align_error, -frame.ecc, -frame.sharpness)


def quality_rank_multiplier(rank: int, total: int) -> float:
    if total <= 1:
        return 1.0
    t = rank / float(total - 1)
    return float(1.25 - 0.65 * t)


# Read one source frame, optionally upscale it, then warp it into stack space with a validity mask.
def read_warped_color_frame(
    frame: FrameMetrics,
    output_height: int,
    output_width: int,
    upscale: float,
) -> tuple[np.ndarray, np.ndarray]:
    source = read_color(frame.path).astype(np.float32) / 255.0
    if upscale > 1.0:
        source = cv2.resize(source, (output_width, output_height), interpolation=cv2.INTER_CUBIC)
    scaled_dx = frame.dx * upscale
    scaled_dy = frame.dy * upscale
    warped = warp_euclidean(
        source,
        frame.theta_deg,
        scaled_dx,
        scaled_dy,
        flags=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_CONSTANT,
        border_value=0.0,
        out_width=output_width,
        out_height=output_height,
    ).astype(np.float64)
    weighted_mask = compute_valid_mask(
        output_height,
        output_width,
        scaled_dx,
        scaled_dy,
        frame.theta_deg,
    ).astype(np.float64)
    weighted_mask *= float(frame.weight)
    return warped, weighted_mask


# First pass of weighted stacking: accumulate mean and variance estimates per pixel.
def compute_stack_statistics(
    frames: list[FrameMetrics],
    output_height: int,
    output_width: int,
    upscale: float,
    verbose: bool,
) -> tuple[np.ndarray, np.ndarray]:
    weighted_sum = np.zeros((output_height, output_width, 3), dtype=np.float64)
    weighted_square_sum = np.zeros((output_height, output_width, 3), dtype=np.float64)
    weight_sum = np.zeros((output_height, output_width, 3), dtype=np.float64)

    for index, frame in enumerate(frames, start=1):
        warped, weights = read_warped_color_frame(
            frame,
            output_height=output_height,
            output_width=output_width,
            upscale=upscale,
        )
        weighted_sum += warped * weights
        weighted_square_sum += (warped * warped) * weights
        weight_sum += weights
        if verbose and index % 20 == 0:
            print(f"[pass1] processed {index}/{len(frames)} frames")

    mean = weighted_sum / np.maximum(weight_sum, 1e-12)
    variance = np.maximum(weighted_square_sum / np.maximum(weight_sum, 1e-12) - mean * mean, 1e-12)
    return mean, np.sqrt(variance)


# Second pass of weighted stacking: reject outlier pixels and compute the final color image.
def compute_sigma_clipped_stack(
    frames: list[FrameMetrics],
    output_height: int,
    output_width: int,
    upscale: float,
    mean: np.ndarray,
    std: np.ndarray,
    clip_sigma: float,
    verbose: bool,
) -> np.ndarray:
    clipped_sum = np.zeros((output_height, output_width, 3), dtype=np.float64)
    clipped_weight_sum = np.zeros((output_height, output_width, 3), dtype=np.float64)

    for index, frame in enumerate(frames, start=1):
        warped, weights = read_warped_color_frame(
            frame,
            output_height=output_height,
            output_width=output_width,
            upscale=upscale,
        )
        keep_mask = np.abs(warped - mean) <= (clip_sigma * std)
        clipped_weights = np.where(keep_mask, weights, 0.0)
        clipped_sum += warped * clipped_weights
        clipped_weight_sum += clipped_weights
        if verbose and index % 20 == 0:
            print(f"[pass2] processed {index}/{len(frames)} frames")

    result = mean.copy()
    valid = clipped_weight_sum > 1e-12
    np.divide(clipped_sum, clipped_weight_sum, out=result, where=valid)
    return result


# Trim edge regions that are only partially covered after alignment.
def crop_stacked_image(image: np.ndarray, frames: list[FrameMetrics], upscale: float, verbose: bool) -> np.ndarray:
    height, width = image.shape[:2]
    max_dx = max(abs(frame.dx) for frame in frames) * upscale
    max_dy = max(abs(frame.dy) for frame in frames) * upscale
    margin_x = int(math.ceil(max_dx)) + 2
    margin_y = int(math.ceil(max_dy)) + 2

    if margin_x * 2 >= width - 10 or margin_y * 2 >= height - 10:
        return image

    if verbose:
        print(f"cropped margins x={margin_x}, y={margin_y}")
    return image[margin_y : height - margin_y, margin_x : width - margin_x]


# Run the full stack on the kept frames and write the final PNG.
def stack_frames(
    items: list[FrameMetrics],
    output: Path,
    clip_sigma: float,
    crop: bool,
    upscale: float,
    verbose: bool,
) -> None:
    frames = kept_frames(items)
    if len(frames) < 2:
        raise RuntimeError("Need at least 2 kept frames to stack.")
    if upscale < 1.0:
        raise RuntimeError("--upscale must be >= 1.0")

    base_image = read_color(frames[0].path)
    input_height, input_width = base_image.shape[:2]
    output_height = max(1, int(round(input_height * upscale)))
    output_width = max(1, int(round(input_width * upscale)))

    if verbose and upscale > 1.0:
        print(
            "stacking at upscale "
            f"{upscale:.3f}x: {input_width}x{input_height} -> {output_width}x{output_height}"
        )

    mean, std = compute_stack_statistics(
        frames,
        output_height=output_height,
        output_width=output_width,
        upscale=upscale,
        verbose=verbose,
    )
    stacked = compute_sigma_clipped_stack(
        frames,
        output_height=output_height,
        output_width=output_width,
        upscale=upscale,
        mean=mean,
        std=std,
        clip_sigma=clip_sigma,
        verbose=verbose,
    )
    stacked = np.clip(stacked, 0.0, 1.0)

    if crop:
        stacked = crop_stacked_image(stacked, frames, upscale=upscale, verbose=verbose)

    write_color_png(stacked, output)


# Write one CSV row per candidate frame so runs can be inspected after the fact.
def write_debug_csv(items: list[FrameMetrics], path: Path, poi_tracks: dict[Path, POITrack] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    poi_count = 0
    if poi_tracks:
        first_key = next(iter(poi_tracks))
        poi_count = int(poi_tracks[first_key][0].shape[0])

    poi_headers: list[str] = []
    for index in range(poi_count):
        poi_headers.extend([f"poi_{index+1}_x", f"poi_{index+1}_y", f"poi_{index+1}_ok"])

    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["path", "sharpness", "dx", "dy", "theta_deg", "ecc", "align_error", "weight", "kept", *poi_headers]
        )
        for item in items:
            poi_values: list[str | int] = []
            if poi_tracks and item.path in poi_tracks:
                points, alive = poi_tracks[item.path]
                for index in range(poi_count):
                    poi_values.extend(
                        [f"{float(points[index, 0]):.2f}", f"{float(points[index, 1]):.2f}", int(bool(alive[index]))]
                    )
            else:
                for _ in range(poi_count):
                    poi_values.extend(["", "", ""])

            writer.writerow(
                [
                    str(item.path),
                    f"{item.sharpness:.8f}",
                    f"{item.dx:.4f}",
                    f"{item.dy:.4f}",
                    f"{item.theta_deg:.4f}",
                    f"{item.ecc:.6f}",
                    f"{item.align_error:.8f}",
                    f"{item.weight:.8f}",
                    int(item.kept),
                    *poi_values,
                ]
            )


# Load grayscale frames once, score their sharpness, and sort them best-first.
def load_frame_cache(paths: list[Path]) -> tuple[list[FrameMetrics], dict[Path, np.ndarray]]:
    metrics: list[FrameMetrics] = []
    gray_cache: dict[Path, np.ndarray] = {}
    for path in paths:
        gray = to_gray_float(read_color(path))
        gray_cache[path] = gray
        metrics.append(FrameMetrics(path=path, sharpness=sharpness_score(gray)))

    metrics.sort(key=lambda item: item.sharpness, reverse=True)
    return metrics, gray_cache


# Keep only the sharpest N frames for the more expensive alignment pass.
def candidate_frames(all_metrics: list[FrameMetrics], max_candidates: int) -> list[FrameMetrics]:
    candidates = all_metrics[: min(max_candidates, len(all_metrics))]
    if len(candidates) < 2:
        raise RuntimeError("Not enough candidate frames after filtering.")
    return candidates


# Estimate alignment metrics for every candidate relative to the chosen reference.
def assign_alignment_metrics(
    candidates: list[FrameMetrics],
    reference: FrameMetrics,
    gray_cache: dict[Path, np.ndarray],
    max_shift: float,
    max_rotation_deg: float,
    verbose: bool,
) -> None:
    reference_gray = gray_cache[reference.path]
    for index, frame in enumerate(candidates, start=1):
        if frame.path == reference.path:
            frame.dx = 0.0
            frame.dy = 0.0
            frame.theta_deg = 0.0
            frame.ecc = 1.0
            frame.align_error = 0.0
        else:
            dx, dy, theta_deg, ecc = estimate_transform(
                reference_gray,
                gray_cache[frame.path],
                max_shift,
                max_rotation_deg,
            )
            frame.dx = dx
            frame.dy = dy
            frame.theta_deg = theta_deg
            frame.ecc = ecc
            frame.align_error = alignment_error(reference_gray, gray_cache[frame.path], dx, dy, theta_deg)

        if verbose and (index % 20 == 0 or index == len(candidates)):
            print(f"aligned {index}/{len(candidates)} frames")


# Derive robust rejection cutoffs from the candidate population.
def build_rejection_thresholds(
    candidates: list[FrameMetrics],
    reference: FrameMetrics,
    reject_mad: float,
    max_shift: float,
    max_rotation_deg: float,
) -> RejectionThresholds:
    non_reference = [frame for frame in candidates if frame.path != reference.path]
    errors = np.array([frame.align_error for frame in non_reference], dtype=np.float64)
    if errors.size == 0:
        raise RuntimeError("No non-reference frames to evaluate.")

    shifts = np.array([math.hypot(frame.dx, frame.dy) for frame in non_reference], dtype=np.float64)
    rotations = np.array([abs(frame.theta_deg) for frame in non_reference], dtype=np.float64)
    ecc_values = np.array([frame.ecc for frame in non_reference if frame.ecc > 0.0], dtype=np.float64)

    shift_threshold = min(max_shift, robust_threshold(shifts, reject_mad=reject_mad)) if shifts.size > 0 else max_shift
    rotation_threshold = (
        min(max_rotation_deg, robust_threshold(rotations, reject_mad=reject_mad))
        if rotations.size > 0
        else max_rotation_deg
    )
    ecc_floor = robust_low_threshold(ecc_values, reject_mad=reject_mad) if ecc_values.size > 0 else -1.0

    return RejectionThresholds(
        align_error=robust_threshold(errors, reject_mad=reject_mad),
        ecc_floor=ecc_floor,
        shift=shift_threshold,
        rotation_deg=rotation_threshold,
    )


def frame_passes_thresholds(frame: FrameMetrics, reference: FrameMetrics, thresholds: RejectionThresholds) -> bool:
    if frame.path == reference.path:
        return True

    shift = math.hypot(frame.dx, frame.dy)
    rotation = abs(frame.theta_deg)
    return (
        frame.align_error <= thresholds.align_error
        and frame.ecc >= thresholds.ecc_floor
        and shift <= thresholds.shift
        and rotation <= thresholds.rotation_deg
    )


# Decide which aligned frames survive rejection and must be kept for stacking.
def select_kept_frames(
    candidates: list[FrameMetrics],
    reference: FrameMetrics,
    thresholds: RejectionThresholds,
    min_keep: int,
) -> list[FrameMetrics]:
    ranked_candidates = sorted(candidates, key=quality_rank_key)
    kept = [frame for frame in candidates if frame_passes_thresholds(frame, reference, thresholds)]

    if len(kept) < min_keep:
        return ranked_candidates[: max(min_keep, 2)]

    keep_cap = max(min_keep, int(round(0.6 * len(candidates))))
    if len(kept) > keep_cap:
        return sorted(kept, key=quality_rank_key)[:keep_cap]
    return kept


# Build reference scales used to convert raw metrics into stack weights.
def build_weight_references(
    kept: list[FrameMetrics],
    reference: FrameMetrics,
    thresholds: RejectionThresholds,
    max_shift: float,
    max_rotation_deg: float,
) -> WeightReferences:
    align_errors = [frame.align_error for frame in kept if frame.path != reference.path]
    ecc_values = [frame.ecc for frame in kept if frame.path != reference.path and frame.ecc > 0.0]
    motion_values = [
        normalized_motion(frame.dx, frame.dy, frame.theta_deg, max_shift, max_rotation_deg)
        for frame in kept
        if frame.path != reference.path
    ]

    sharpness_ref = float(np.percentile([frame.sharpness for frame in kept], 75))
    align_error_ref = (
        float(np.percentile(align_errors, 60)) + 1e-6 if align_errors else thresholds.align_error + 1e-6
    )
    ecc_ref = float(np.percentile(ecc_values, 65)) + 1e-6 if ecc_values else max(0.1, thresholds.ecc_floor) + 1e-6
    motion_ref = float(np.percentile(motion_values, 60)) + 1e-6 if motion_values else 1.0

    return WeightReferences(
        sharpness=sharpness_ref,
        align_error=align_error_ref,
        ecc=ecc_ref,
        motion=motion_ref,
    )


# Mark kept frames and assign final per-frame weights for stacking.
def assign_frame_weights(
    candidates: list[FrameMetrics],
    kept: list[FrameMetrics],
    refs: WeightReferences,
    max_shift: float,
    max_rotation_deg: float,
) -> None:
    kept_paths = {frame.path for frame in kept}
    for frame in candidates:
        frame.kept = frame.path in kept_paths
        motion = normalized_motion(frame.dx, frame.dy, frame.theta_deg, max_shift, max_rotation_deg)
        frame.weight = normalize_weight(
            frame.sharpness,
            frame.align_error,
            frame.ecc,
            motion,
            refs,
        )

    ranked_kept = sorted((frame for frame in candidates if frame.kept), key=quality_rank_key)
    for rank, frame in enumerate(ranked_kept):
        frame.weight *= quality_rank_multiplier(rank, len(ranked_kept))


# Parse and track POIs only when the caller actually requested them.
def maybe_track_pois(
    paths: list[Path],
    first_frame: np.ndarray,
    poi_tokens: list[str],
    poi_tracks_dir: Path | None,
    verbose: bool,
) -> tuple[np.ndarray, Path | None, dict[Path, POITrack] | None]:
    if not poi_tokens:
        return empty_points(), None, None

    height, width = first_frame.shape[:2]
    points = parse_poi_list(poi_tokens, width=width, height=height)
    if points.size == 0 or poi_tracks_dir is None:
        return points, None, None

    tracks = track_and_annotate_poi(paths, points, poi_tracks_dir, verbose=verbose)
    return points, poi_tracks_dir, tracks


def log_run_start(verbose: bool, path_count: int, intensity_dir: Path, poi_tracks_dir: Path | None) -> None:
    if not verbose:
        return
    print(f"found {path_count} frames")
    print(f"writing per-frame intensity PNGs to: {intensity_dir}")
    if poi_tracks_dir is not None:
        print(f"writing POI-tracking frames to: {poi_tracks_dir}")


def log_reference_choice(verbose: bool, reference: FrameMetrics, candidate_count: int) -> None:
    if not verbose:
        return
    print(f"reference frame: {reference.path.name}, sharpness={reference.sharpness:.6f}")
    print(f"candidate frames: {candidate_count}")


def log_rejection_summary(
    verbose: bool,
    kept_count: int,
    candidate_count: int,
    thresholds: RejectionThresholds,
    written_intensity: int,
) -> None:
    if not verbose:
        return
    print(f"kept {kept_count}/{candidate_count} frames")
    print(f"rejection threshold (align_error): {thresholds.align_error:.8f}")
    print(f"rejection floor (ecc): {thresholds.ecc_floor:.6f}")
    print(f"rejection threshold (shift): {thresholds.shift:.4f}")
    print(f"rejection threshold (|theta|): {thresholds.rotation_deg:.4f}")
    print(f"wrote aligned intensity frames: {written_intensity}")


def log_outputs(
    verbose: bool,
    candidates: list[FrameMetrics],
    intensity_dir: Path,
    poi_tracks_dir: Path | None,
    debug_csv: Path,
) -> None:
    if not verbose:
        return

    print(f"wrote debug csv: {debug_csv}")
    weights = [frame.weight for frame in candidates if frame.kept]
    print(f"weight range among kept: min={min(weights):.4f}, max={max(weights):.4f}")
    print(f"wrote intensity frames: {intensity_dir}")
    if poi_tracks_dir is not None:
        print(f"wrote POI-tracking frames: {poi_tracks_dir}")


# Orchestrate the end-to-end stacking workflow for one invocation.
def main() -> None:
    args = parse_args()
    source_paths = collect_input_paths(args.input_dir, args.pattern)
    first_frame = read_color(source_paths[0])

    if args.select_poi:
        handle_poi_selection_mode(first_frame, target_count=args.poi_count)
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_paths = build_output_paths(
        output_dir=args.output_dir,
        output_name=args.output,
        debug_csv_name=args.debug_csv,
        timestamp=timestamp,
        has_poi=bool(args.poi),
    )

    _, poi_tracks_dir, poi_tracks = maybe_track_pois(
        source_paths,
        first_frame,
        poi_tokens=args.poi,
        poi_tracks_dir=output_paths.poi_tracks_dir,
        verbose=args.verbose,
    )
    log_run_start(args.verbose, len(source_paths), output_paths.intensity_dir, poi_tracks_dir)

    all_metrics, gray_cache = load_frame_cache(source_paths)
    candidates = candidate_frames(all_metrics, args.max_candidates)
    reference = choose_reference_frame(candidates, gray_cache=gray_cache, max_shift=args.max_shift)
    log_reference_choice(args.verbose, reference, len(candidates))

    assign_alignment_metrics(
        candidates,
        reference,
        gray_cache,
        max_shift=args.max_shift,
        max_rotation_deg=args.max_rotation_deg,
        verbose=args.verbose,
    )
    thresholds = build_rejection_thresholds(
        candidates,
        reference,
        reject_mad=args.reject_mad,
        max_shift=args.max_shift,
        max_rotation_deg=args.max_rotation_deg,
    )
    kept = select_kept_frames(candidates, reference, thresholds, min_keep=args.min_keep)
    weight_refs = build_weight_references(
        kept,
        reference,
        thresholds,
        max_shift=args.max_shift,
        max_rotation_deg=args.max_rotation_deg,
    )
    assign_frame_weights(
        candidates,
        kept,
        refs=weight_refs,
        max_shift=args.max_shift,
        max_rotation_deg=args.max_rotation_deg,
    )

    metrics_by_path = {frame.path: frame for frame in candidates}
    written_intensity = write_aligned_intensity_frames(
        source_paths=source_paths,
        gray_cache=gray_cache,
        metrics_by_path=metrics_by_path,
        output_dir=output_paths.intensity_dir,
        kept_only=False,
        verbose=args.verbose,
    )
    log_rejection_summary(args.verbose, len(kept), len(candidates), thresholds, written_intensity)

    stack_frames(
        candidates,
        output=output_paths.stacked_image,
        clip_sigma=args.clip_sigma,
        crop=not args.no_crop,
        upscale=args.upscale,
        verbose=args.verbose,
    )
    write_debug_csv(candidates, output_paths.debug_csv, poi_tracks=poi_tracks)
    log_outputs(args.verbose, candidates, output_paths.intensity_dir, poi_tracks_dir, output_paths.debug_csv)
    print(f"wrote: {output_paths.stacked_image}")


if __name__ == "__main__":
    main()
