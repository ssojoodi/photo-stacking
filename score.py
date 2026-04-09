#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
MIN_REQUIRED_POIS = 2
MAX_SCORE = 100.0


@dataclass(frozen=True)
class FramePairScore:
    mean_abs_error: float
    next_points: np.ndarray
    next_frame: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "POI-based incremental evaluator: tracks POIs frame-to-frame, warps each current intensity frame "
            "to the previous frame, computes intensity diff, and accumulates one final score."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of intensity PNG frames.")
    parser.add_argument("--pattern", type=str, default="frame_*.png", help="Frame filename glob.")
    parser.add_argument(
        "--poi",
        action="append",
        required=True,
        metavar="X,Y",
        help="POI coordinate on first frame. Repeat for multiple points.",
    )
    parser.add_argument("--fb-thresh", type=float, default=1.5, help="Forward-backward tracking error threshold.")
    parser.add_argument(
        "--poi-margin",
        type=int,
        default=24,
        help="Pixel margin around tracked POI bounding box used for diffing each frame pair.",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=6,
        help="Number of decimal places in output score.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.precision < 0:
        raise RuntimeError("--precision must be >= 0.")


def collect_frame_paths(input_dir: Path, pattern: str) -> list[Path]:
    paths = sorted(input_dir.glob(pattern))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 images matching {pattern} in {input_dir}")
    return paths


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

    poi_array = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    if poi_array.shape[0] < MIN_REQUIRED_POIS:
        raise RuntimeError(f"At least {MIN_REQUIRED_POIS} POIs are required.")
    return poi_array


def read_gray_u8(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image


def bbox_mask_from_points(shape: tuple[int, int], points: np.ndarray, margin: int) -> np.ndarray:
    height, width = shape
    xy = points.reshape(-1, 2)
    x0 = max(0, int(np.floor(np.min(xy[:, 0]))) - margin)
    y0 = max(0, int(np.floor(np.min(xy[:, 1]))) - margin)
    x1 = min(width, int(np.ceil(np.max(xy[:, 0]))) + margin + 1)
    y1 = min(height, int(np.ceil(np.max(xy[:, 1]))) + margin + 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 1
    return mask


def track_points(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    previous_points: np.ndarray,
    fb_thresh: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    next_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        previous_frame,
        current_frame,
        previous_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=LK_CRITERIA,
    )
    if next_points is None or forward_status is None:
        return None

    back_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        current_frame,
        previous_frame,
        next_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=LK_CRITERIA,
    )
    if back_points is None or backward_status is None:
        return None

    forward_ok = forward_status.reshape(-1).astype(bool)
    backward_ok = backward_status.reshape(-1).astype(bool)
    backward_error = np.linalg.norm(previous_points.reshape(-1, 2) - back_points.reshape(-1, 2), axis=1)
    good_mask = forward_ok & backward_ok & (backward_error <= fb_thresh)
    if int(np.count_nonzero(good_mask)) < MIN_REQUIRED_POIS:
        return None
    return next_points, good_mask


def estimate_alignment_matrix(
    previous_points: np.ndarray,
    next_points: np.ndarray,
    good_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    src_points = next_points.reshape(-1, 2)[good_mask]
    dst_points = previous_points.reshape(-1, 2)[good_mask]
    matrix, _ = cv2.estimateAffinePartial2D(src_points, dst_points, method=cv2.LMEDS)
    if matrix is None:
        return None
    return matrix.astype(np.float32), dst_points.reshape(-1, 1, 2)


def warp_current_frame(
    current_frame: np.ndarray,
    previous_shape: tuple[int, int],
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    warped_current = cv2.warpAffine(
        current_frame,
        matrix,
        (previous_shape[1], previous_shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_mask = cv2.warpAffine(
        np.ones_like(current_frame, dtype=np.uint8),
        matrix,
        (previous_shape[1], previous_shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped_current, valid_mask


def score_frame_pair(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    previous_points: np.ndarray,
    fb_thresh: float,
    poi_margin: int,
) -> FramePairScore | None:
    tracked = track_points(previous_frame, current_frame, previous_points, fb_thresh)
    if tracked is None:
        return None

    next_points, good_mask = tracked
    alignment = estimate_alignment_matrix(previous_points, next_points, good_mask)
    if alignment is None:
        return None

    matrix, tracked_previous_points = alignment
    warped_current, valid_mask = warp_current_frame(current_frame, previous_frame.shape, matrix)
    roi_mask = bbox_mask_from_points(previous_frame.shape, tracked_previous_points, margin=poi_margin)
    score_mask = (valid_mask > 0) & (roi_mask > 0)
    if not np.any(score_mask):
        return None

    diff = np.abs(warped_current.astype(np.float32) - previous_frame.astype(np.float32)) / 255.0
    mean_abs_error = float(np.mean(diff[score_mask]))
    return FramePairScore(mean_abs_error=mean_abs_error, next_points=next_points, next_frame=current_frame)


def accumulate_frame_pair_scores(
    paths: list[Path],
    initial_points: np.ndarray,
    fb_thresh: float,
    poi_margin: int,
) -> list[float]:
    previous_frame = read_gray_u8(paths[0])
    previous_points = initial_points
    mean_abs_errors: list[float] = []

    for path in paths[1:]:
        current_frame = read_gray_u8(path)
        pair_score = score_frame_pair(
            previous_frame,
            current_frame,
            previous_points,
            fb_thresh=fb_thresh,
            poi_margin=poi_margin,
        )
        if pair_score is None:
            continue

        mean_abs_errors.append(pair_score.mean_abs_error)
        previous_points = pair_score.next_points
        previous_frame = pair_score.next_frame

    return mean_abs_errors


def final_score(mean_abs_errors: list[float]) -> float:
    if not mean_abs_errors:
        return 0.0

    mean_mae = float(np.mean(mean_abs_errors))
    return max(0.0, min(MAX_SCORE, (1.0 - mean_mae) * MAX_SCORE))


def main() -> None:
    args = parse_args()
    validate_args(args)

    paths = collect_frame_paths(args.input_dir, args.pattern)
    first_frame = read_gray_u8(paths[0])
    initial_points = parse_poi_list(args.poi, width=first_frame.shape[1], height=first_frame.shape[0])
    mean_abs_errors = accumulate_frame_pair_scores(
        paths,
        initial_points,
        fb_thresh=float(args.fb_thresh),
        poi_margin=int(args.poi_margin),
    )
    print(f"{final_score(mean_abs_errors):.{args.precision}f}")


if __name__ == "__main__":
    main()
