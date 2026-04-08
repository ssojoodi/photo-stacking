#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "POI-based incremental evaluator: tracks POIs frame-to-frame, warps each current intensity frame "
            "to the previous frame, computes intensity diff, and accumulates one final score."
        )
    )
    p.add_argument("--input-dir", type=Path, required=True, help="Directory of intensity PNG frames.")
    p.add_argument("--pattern", type=str, default="frame_*.png", help="Frame filename glob.")
    p.add_argument(
        "--poi",
        action="append",
        required=True,
        metavar="X,Y",
        help="POI coordinate on first frame. Repeat for multiple points.",
    )
    p.add_argument("--fb-thresh", type=float, default=1.5, help="Forward-backward tracking error threshold.")
    p.add_argument(
        "--poi-margin",
        type=int,
        default=24,
        help="Pixel margin around tracked POI bounding box used for diffing each frame pair.",
    )
    p.add_argument(
        "--precision",
        type=int,
        default=6,
        help="Number of decimal places in output score.",
    )
    return p.parse_args()


def parse_poi_list(poi_tokens: list[str], width: int, height: int) -> np.ndarray:
    pts: list[list[float]] = []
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
        pts.append([x, y])
    arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
    if arr.shape[0] < 2:
        raise RuntimeError("At least 2 POIs are required.")
    return arr


def read_gray_u8(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def bbox_mask_from_points(shape: tuple[int, int], points: np.ndarray, margin: int) -> np.ndarray:
    h, w = shape
    xy = points.reshape(-1, 2)
    x0 = max(0, int(np.floor(np.min(xy[:, 0]))) - margin)
    y0 = max(0, int(np.floor(np.min(xy[:, 1]))) - margin)
    x1 = min(w, int(np.ceil(np.max(xy[:, 0]))) + margin + 1)
    y1 = min(h, int(np.ceil(np.max(xy[:, 1]))) + margin + 1)
    mask = np.zeros((h, w), dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 1
    return mask


def main() -> None:
    args = parse_args()
    if args.precision < 0:
        raise RuntimeError("--precision must be >= 0.")
    paths = sorted(args.input_dir.glob(args.pattern))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 images matching {args.pattern} in {args.input_dir}")

    first = read_gray_u8(paths[0])
    points_prev = parse_poi_list(args.poi, width=first.shape[1], height=first.shape[0])
    prev = first

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    maes: list[float] = []

    for path in paths[1:]:
        cur = read_gray_u8(path)
        next_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev,
            cur,
            points_prev,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=criteria,
        )
        if next_pts is None or st_fwd is None:
            continue

        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            cur,
            prev,
            next_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=criteria,
        )
        if back_pts is None or st_bwd is None:
            continue

        fwd_ok = st_fwd.reshape(-1).astype(bool)
        bwd_ok = st_bwd.reshape(-1).astype(bool)
        fb_err = np.linalg.norm(points_prev.reshape(-1, 2) - back_pts.reshape(-1, 2), axis=1)
        good = fwd_ok & bwd_ok & (fb_err <= float(args.fb_thresh))
        if int(np.count_nonzero(good)) < 2:
            continue

        src = next_pts.reshape(-1, 2)[good]
        dst = points_prev.reshape(-1, 2)[good]
        m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if m is None:
            continue

        warped_cur = cv2.warpAffine(
            cur,
            m.astype(np.float32),
            (prev.shape[1], prev.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid = cv2.warpAffine(
            np.ones_like(cur, dtype=np.uint8),
            m.astype(np.float32),
            (prev.shape[1], prev.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        roi_mask = bbox_mask_from_points(prev.shape, dst.reshape(-1, 1, 2), margin=int(args.poi_margin))
        score_mask = (valid > 0) & (roi_mask > 0)
        if not np.any(score_mask):
            continue

        diff = np.abs(warped_cur.astype(np.float32) - prev.astype(np.float32)) / 255.0
        mae = float(np.mean(diff[score_mask]))
        maes.append(mae)

        points_prev = next_pts
        prev = cur

    if not maes:
        print(f"{0.0:.{args.precision}f}")
        return

    mean_mae = float(np.mean(maes))
    score = max(0.0, min(100.0, (1.0 - mean_mae) * 100.0))
    print(f"{score:.{args.precision}f}")


if __name__ == "__main__":
    main()
