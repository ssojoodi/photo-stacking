#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass
class FrameMetrics:
    path: Path
    sharpness: float
    dx: float = 0.0
    dy: float = 0.0
    ecc: float = 0.0
    align_error: float = 0.0
    weight: float = 0.0
    kept: bool = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Moon photo stacker: ranks frames by sharpness, aligns by translation, "
            "rejects outliers, and performs robust sigma-clipped weighted stacking."
        )
    )
    p.add_argument("--input-dir", type=Path, default=Path("frames_data"))
    p.add_argument("--pattern", type=str, default="frame_*.png")
    p.add_argument("--output", type=Path, default=Path("moon_stack_uv.png"))
    p.add_argument("--output-dir", type=Path, default=Path("output_files"))
    p.add_argument("--max-candidates", type=int, default=120)
    p.add_argument("--min-keep", type=int, default=16)
    p.add_argument("--reject-mad", type=float, default=3.0)
    p.add_argument("--max-shift", type=float, default=40.0)
    p.add_argument("--clip-sigma", type=float, default=2.5)
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--debug-csv", type=Path, default=None)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def stamp_path(path: Path, stamp: str, output_dir: Path) -> Path:
    return output_dir / f"{path.stem}_{stamp}{path.suffix}"


def read_color(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def to_gray_float(img_bgr_u8: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0


def center_roi(gray: np.ndarray, frac: float = 0.82) -> np.ndarray:
    h, w = gray.shape
    hh = max(16, int(h * frac))
    ww = max(16, int(w * frac))
    y0 = (h - hh) // 2
    x0 = (w - ww) // 2
    return gray[y0 : y0 + hh, x0 : x0 + ww]


def sharpness_score(gray: np.ndarray) -> float:
    roi = center_roi(gray)
    lap = cv2.Laplacian(roi, cv2.CV_32F, ksize=3)
    return float(lap.var())


def preprocess_for_alignment(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    band = blur - cv2.GaussianBlur(blur, (0, 0), 4.0)
    m = float(np.mean(band))
    s = float(np.std(band) + 1e-6)
    return (band - m) / s


def build_hann(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return cv2.createHanningWindow((w, h), cv2.CV_32F)


def warp_translation(
    img: np.ndarray, dx: float, dy: float, flags: int, border_mode: int, border_value: float = 0.0
) -> np.ndarray:
    h, w = img.shape[:2]
    m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(img, m, (w, h), flags=flags, borderMode=border_mode, borderValue=border_value)


def estimate_translation(ref_gray: np.ndarray, cur_gray: np.ndarray, max_shift: float) -> tuple[float, float, float]:
    ref_p = preprocess_for_alignment(ref_gray)
    cur_p = preprocess_for_alignment(cur_gray)
    window = build_hann(ref_p.shape)
    (dx0, dy0), _ = cv2.phaseCorrelate(ref_p, cur_p, window)

    warp = np.array([[1.0, 0.0, float(dx0)], [0.0, 1.0, float(dy0)]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
    ecc = 0.0
    try:
        ecc, warp = cv2.findTransformECC(
            ref_p, cur_p, warp, cv2.MOTION_TRANSLATION, criteria, inputMask=None, gaussFiltSize=5
        )
    except cv2.error:
        pass

    dx = float(warp[0, 2])
    dy = float(warp[1, 2])
    if math.hypot(dx, dy) > max_shift:
        # Leave it as-is so this frame is likely rejected later by residual error.
        return dx, dy, ecc
    return dx, dy, ecc


def alignment_error(ref_gray: np.ndarray, cur_gray: np.ndarray, dx: float, dy: float) -> float:
    aligned = warp_translation(
        cur_gray, dx, dy, flags=cv2.INTER_LINEAR, border_mode=cv2.BORDER_REFLECT
    ).astype(np.float32)
    r_roi = center_roi(ref_gray, frac=0.8)
    a_roi = center_roi(aligned, frac=0.8)

    rgx = cv2.Sobel(r_roi, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(r_roi, cv2.CV_32F, 0, 1, ksize=3)
    agx = cv2.Sobel(a_roi, cv2.CV_32F, 1, 0, ksize=3)
    agy = cv2.Sobel(a_roi, cv2.CV_32F, 0, 1, ksize=3)

    d = np.abs(rgx - agx) + np.abs(rgy - agy)
    return float(np.mean(d))


def robust_threshold(values: np.ndarray, reject_mad: float) -> float:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)) + 1e-9)
    sigma = 1.4826 * mad
    return med + reject_mad * sigma


def normalize_weight(sharpness: float, align_error_val: float, sharp_ref: float, err_ref: float) -> float:
    sharp_term = min(2.0, max(0.2, sharpness / (sharp_ref + 1e-9)))
    align_term = math.exp(-align_error_val / (err_ref + 1e-9))
    return float(sharp_term * align_term)


def iter_keep(paths: Iterable[FrameMetrics]) -> list[FrameMetrics]:
    return [x for x in paths if x.kept]


def compute_valid_mask(h: int, w: int, dx: float, dy: float) -> np.ndarray:
    ones = np.ones((h, w), dtype=np.float32)
    valid = warp_translation(
        ones, dx, dy, flags=cv2.INTER_NEAREST, border_mode=cv2.BORDER_CONSTANT, border_value=0.0
    )
    return valid[..., None]


def stack_frames(items: list[FrameMetrics], output: Path, clip_sigma: float, crop: bool, verbose: bool) -> None:
    kept = iter_keep(items)
    if len(kept) < 2:
        raise RuntimeError("Need at least 2 kept frames to stack.")

    base = read_color(kept[0].path)
    h, w = base.shape[:2]
    sum_img = np.zeros((h, w, 3), dtype=np.float64)
    sum_sq = np.zeros((h, w, 3), dtype=np.float64)
    sum_w = np.zeros((h, w, 3), dtype=np.float64)

    for i, fm in enumerate(kept, start=1):
        src = read_color(fm.path).astype(np.float32) / 255.0
        warped = warp_translation(
            src, fm.dx, fm.dy, flags=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, border_value=0.0
        )
        valid = compute_valid_mask(h, w, fm.dx, fm.dy)
        w_img = valid * float(fm.weight)
        wf = warped.astype(np.float64)
        ww = w_img.astype(np.float64)

        sum_img += wf * ww
        sum_sq += (wf * wf) * ww
        sum_w += ww
        if verbose and i % 20 == 0:
            print(f"[pass1] processed {i}/{len(kept)} frames")

    mean = sum_img / np.maximum(sum_w, 1e-12)
    var = np.maximum(sum_sq / np.maximum(sum_w, 1e-12) - mean * mean, 1e-12)
    std = np.sqrt(var)

    clip_sum = np.zeros_like(sum_img)
    clip_w = np.zeros_like(sum_w)
    for i, fm in enumerate(kept, start=1):
        src = read_color(fm.path).astype(np.float32) / 255.0
        warped = warp_translation(
            src, fm.dx, fm.dy, flags=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, border_value=0.0
        ).astype(np.float64)
        valid = compute_valid_mask(h, w, fm.dx, fm.dy).astype(np.float64)
        ww = valid * float(fm.weight)
        z_ok = np.abs(warped - mean) <= (clip_sigma * std)
        ww_clipped = np.where(z_ok, ww, 0.0)
        clip_sum += warped * ww_clipped
        clip_w += ww_clipped
        if verbose and i % 20 == 0:
            print(f"[pass2] processed {i}/{len(kept)} frames")

    stacked = np.where(clip_w > 1e-12, clip_sum / clip_w, mean)
    stacked = np.clip(stacked, 0.0, 1.0)

    if crop:
        max_dx = max(abs(f.dx) for f in kept)
        max_dy = max(abs(f.dy) for f in kept)
        mx = int(math.ceil(max_dx)) + 2
        my = int(math.ceil(max_dy)) + 2
        if mx * 2 < w - 10 and my * 2 < h - 10:
            stacked = stacked[my : h - my, mx : w - mx]
            if verbose:
                print(f"cropped margins x={mx}, y={my}")

    out_u8 = (stacked * 255.0 + 0.5).astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output), out_u8)
    if not ok:
        raise RuntimeError(f"Failed to write output PNG: {output}")


def write_debug_csv(items: list[FrameMetrics], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "sharpness", "dx", "dy", "ecc", "align_error", "weight", "kept"])
        for it in items:
            w.writerow(
                [
                    str(it.path),
                    f"{it.sharpness:.8f}",
                    f"{it.dx:.4f}",
                    f"{it.dy:.4f}",
                    f"{it.ecc:.6f}",
                    f"{it.align_error:.8f}",
                    f"{it.weight:.8f}",
                    int(it.kept),
                ]
            )


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output = stamp_path(args.output, timestamp, args.output_dir)
    if args.debug_csv is None:
        args.debug_csv = Path("stack_debug.csv")
    args.debug_csv = stamp_path(args.debug_csv, timestamp, args.output_dir)

    if not args.input_dir.exists():
        raise RuntimeError(f"Input dir not found: {args.input_dir}")

    paths = sorted(args.input_dir.glob(args.pattern))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 images matching {args.pattern} in {args.input_dir}")

    if args.verbose:
        print(f"found {len(paths)} frames")

    all_metrics: list[FrameMetrics] = []
    for p in paths:
        gray = to_gray_float(read_color(p))
        all_metrics.append(FrameMetrics(path=p, sharpness=sharpness_score(gray)))

    all_metrics.sort(key=lambda x: x.sharpness, reverse=True)
    candidates = all_metrics[: min(args.max_candidates, len(all_metrics))]
    if len(candidates) < 2:
        raise RuntimeError("Not enough candidate frames after filtering.")

    ref = candidates[0]
    ref_gray = to_gray_float(read_color(ref.path))
    if args.verbose:
        print(f"reference frame: {ref.path.name}, sharpness={ref.sharpness:.6f}")
        print(f"candidate frames: {len(candidates)}")

    for i, fm in enumerate(candidates, start=1):
        gray = to_gray_float(read_color(fm.path))
        if fm.path == ref.path:
            fm.dx, fm.dy, fm.ecc, fm.align_error = 0.0, 0.0, 1.0, 0.0
        else:
            dx, dy, ecc = estimate_translation(ref_gray, gray, args.max_shift)
            err = alignment_error(ref_gray, gray, dx, dy)
            fm.dx, fm.dy, fm.ecc, fm.align_error = dx, dy, ecc, err
        if args.verbose and (i % 20 == 0 or i == len(candidates)):
            print(f"aligned {i}/{len(candidates)} frames")

    errs = np.array([f.align_error for f in candidates if f.path != ref.path], dtype=np.float64)
    if errs.size == 0:
        raise RuntimeError("No non-reference frames to evaluate.")
    threshold = robust_threshold(errs, reject_mad=args.reject_mad)
    sorted_by_err = sorted(candidates, key=lambda x: x.align_error)

    keep: list[FrameMetrics] = []
    for fm in candidates:
        if fm.path == ref.path or fm.align_error <= threshold:
            keep.append(fm)

    if len(keep) < args.min_keep:
        keep = sorted_by_err[: max(args.min_keep, 2)]

    sharp_ref = float(np.percentile([f.sharpness for f in keep], 75))
    err_ref = float(np.percentile([f.align_error for f in keep if f.path != ref.path], 60)) + 1e-6
    for fm in candidates:
        fm.kept = fm in keep
        fm.weight = normalize_weight(fm.sharpness, fm.align_error, sharp_ref=sharp_ref, err_ref=err_ref)

    if args.verbose:
        print(f"kept {len(keep)}/{len(candidates)} frames")
        print(f"rejection threshold (align_error): {threshold:.8f}")

    stack_frames(candidates, output=args.output, clip_sigma=args.clip_sigma, crop=not args.no_crop, verbose=args.verbose)

    if args.debug_csv:
        write_debug_csv(candidates, args.debug_csv)
        if args.verbose:
            print(f"wrote debug csv: {args.debug_csv}")

    if args.verbose:
        weights = [f.weight for f in candidates if f.kept]
        print(f"weight range among kept: min={min(weights):.4f}, max={max(weights):.4f}")
    print(f"wrote: {args.output}")


if __name__ == "__main__":
    main()
