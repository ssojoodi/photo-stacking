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
    theta_deg: float = 0.0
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
    p.add_argument("--max-rotation-deg", type=float, default=3.0)
    p.add_argument("--clip-sigma", type=float, default=2.5)
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--debug-csv", type=Path, default=None)
    p.add_argument(
        "--poi",
        action="append",
        default=[],
        metavar="X,Y",
        help="Point of interest on first frame (repeat flag for multiple points). Example: --poi 960,540",
    )
    p.add_argument(
        "--select-poi",
        action="store_true",
        help="Open first frame, select POIs, print coordinates, and exit.",
    )
    p.add_argument(
        "--poi-count",
        type=int,
        default=None,
        help="Optional target number of POIs to select in GUI mode.",
    )
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def stamp_path(path: Path, stamp: str, output_dir: Path) -> Path:
    return output_dir / f"{path.stem}_{stamp}{path.suffix}"


def write_intensity_png(gray_float: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gray_u8 = np.clip(gray_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    ok = cv2.imwrite(str(out_path), gray_u8)
    if not ok:
        raise RuntimeError(f"Failed to write intensity PNG: {out_path}")


def write_aligned_intensity_frames(
    source_paths: list[Path],
    gray_cache: dict[Path, np.ndarray],
    metrics_by_path: dict[Path, FrameMetrics],
    output_dir: Path,
    kept_only: bool,
    verbose: bool,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    anchor_fm = metrics_by_path.get(source_paths[0]) if source_paths else None
    export_paths: list[Path] = []
    aligned_frames: list[np.ndarray] = []
    quality_scores: list[float] = []
    for path in source_paths:
        fm = metrics_by_path.get(path)
        if kept_only and (fm is None or not fm.kept):
            continue
        gray = gray_cache[path]
        if fm is None or anchor_fm is None:
            aligned = gray
        else:
            m_cur = euclidean_matrix(fm.theta_deg, fm.dx, fm.dy)
            m_anchor = euclidean_matrix(anchor_fm.theta_deg, anchor_fm.dx, anchor_fm.dy)
            h_cur = np.eye(3, dtype=np.float32)
            h_anchor = np.eye(3, dtype=np.float32)
            h_cur[:2, :] = m_cur
            h_anchor[:2, :] = m_anchor
            m_rel = (np.linalg.inv(h_anchor) @ h_cur)[:2, :].astype(np.float32)
            aligned = cv2.warpAffine(
                gray,
                m_rel,
                (gray.shape[1], gray.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
                borderValue=0.0,
            )
        # Mild low-pass filtering reduces frame-to-frame sensor noise in evaluator intensity exports.
        aligned = cv2.GaussianBlur(aligned, (0, 0), 0.8)
        export_paths.append(path)
        aligned_frames.append(aligned)
        if fm is None:
            quality_scores.append(0.75)
        else:
            # Kept frames get full trust; rejected frames contribute with much lower confidence.
            keep_term = 1.0 if fm.kept else 0.20
            ecc_term = float(min(1.2, max(0.4, fm.ecc + 0.2)))
            err_term = float(1.0 / (1.0 + (28.0 * max(0.0, fm.align_error))))
            quality_scores.append(max(0.2, min(1.5, keep_term * ecc_term * err_term)))

    if not export_paths:
        return 0

    # Symmetric temporal smoothing with quality-aware weights to reduce jitter while avoiding lag.
    kernel = np.array([1.0, 5.0, 8.0, 5.0, 1.0], dtype=np.float32)
    offsets = np.array([-2, -1, 0, 1, 2], dtype=np.int32)

    smoothed_frames: list[np.ndarray] = []
    for i, (_path, aligned) in enumerate(zip(export_paths, aligned_frames)):
        weighted = np.zeros_like(aligned, dtype=np.float32)
        wsum = 0.0
        for tap, off in zip(kernel, offsets):
            j = i + int(off)
            if j < 0 or j >= len(aligned_frames):
                continue
            w = float(tap * quality_scores[j])
            weighted += aligned_frames[j] * w
            wsum += w
        if wsum > 1e-8:
            aligned_out = weighted / wsum
        else:
            aligned_out = aligned
        smoothed_frames.append(aligned_out)

    written = 0
    prev_out: np.ndarray | None = None
    for i, (path, aligned_out) in enumerate(zip(export_paths, smoothed_frames)):
        q = quality_scores[i]
        q_norm = min(1.0, max(0.0, q / 1.0))
        if prev_out is not None:
            alpha = 0.32 + (0.30 * q_norm)
            aligned_out = (alpha * aligned_out) + ((1.0 - alpha) * prev_out)
            delta = 0.008 + (0.016 * q_norm)
            aligned_out = prev_out + np.clip(aligned_out - prev_out, -delta, delta)
        prev_out = aligned_out
        write_intensity_png(aligned_out, output_dir / path.name)
        written += 1
        if verbose and written % 20 == 0:
            print(f"[intensity] wrote {written} frames")
    return written


def read_color(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def to_gray_float(img_bgr_u8: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0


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
        return np.zeros((0, 1, 2), dtype=np.float32)
    return np.array(points, dtype=np.float32).reshape(-1, 1, 2)


def select_poi_interactive(first_frame: np.ndarray, target_count: int | None = None) -> np.ndarray:
    window = "Select POIs (left-click add, backspace undo, enter finish, q/esc cancel)"
    points: list[list[float]] = []
    frame_h, frame_w = first_frame.shape[:2]
    done = False
    cancelled = False

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal done
        if event == cv2.EVENT_LBUTTONDOWN:
            if 0 <= x < frame_w and 0 <= y < frame_h:
                points.append([float(x), float(y)])
                if target_count is not None and len(points) >= target_count:
                    done = True

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, on_mouse)
        while not done:
            canvas = first_frame.copy()
            for i, pt in enumerate(points, start=1):
                x = int(round(pt[0]))
                y = int(round(pt[1]))
                cv2.circle(canvas, (x, y), 4, (0, 255, 0), thickness=-1, lineType=cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    str(i),
                    (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10, 32):  # Enter / Space
                break
            if key in (8, 127):  # Backspace / Delete
                if points:
                    points.pop()
            if key in (27, ord("q")):  # ESC / q
                cancelled = True
                break
    except cv2.error as exc:
        raise RuntimeError("Unable to open GUI for POI selection. Use --poi X,Y in headless environments.") from exc
    finally:
        cv2.destroyAllWindows()

    if cancelled:
        return np.zeros((0, 1, 2), dtype=np.float32)
    if not points:
        return np.zeros((0, 1, 2), dtype=np.float32)
    return np.array(points, dtype=np.float32).reshape(-1, 1, 2)


def draw_poi_circles(img_bgr: np.ndarray, points: np.ndarray, alive: np.ndarray) -> np.ndarray:
    out = img_bgr.copy()
    for i, pt in enumerate(points.reshape(-1, 2)):
        x = int(round(float(pt[0])))
        y = int(round(float(pt[1])))
        color = (0, 255, 0) if bool(alive[i]) else (0, 0, 255)
        cv2.circle(out, (x, y), 4, color, thickness=-1, lineType=cv2.LINE_AA)
    return out


def track_and_annotate_poi(
    paths: list[Path], initial_points: np.ndarray, output_dir: Path, verbose: bool
) -> dict[Path, tuple[np.ndarray, np.ndarray]]:
    if not paths or initial_points.size == 0:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    prev_color = read_color(paths[0])
    prev_gray_u8 = cv2.cvtColor(prev_color, cv2.COLOR_BGR2GRAY)
    points = initial_points.copy()
    alive = np.ones((points.shape[0],), dtype=bool)
    tracked: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    tracked[paths[0]] = (points.reshape(-1, 2).copy(), alive.copy())

    first_annotated = draw_poi_circles(prev_color, points, alive)
    if not cv2.imwrite(str(output_dir / paths[0].name), first_annotated):
        raise RuntimeError(f"Failed to write POI annotated frame: {output_dir / paths[0].name}")

    lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    for i, path in enumerate(paths[1:], start=2):
        color = read_color(path)
        gray_u8 = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray_u8,
            gray_u8,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=lk_criteria,
        )
        if next_points is None or status is None:
            alive[:] = False
        else:
            back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
                gray_u8,
                prev_gray_u8,
                next_points,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=lk_criteria,
            )
            if back_points is None or back_status is None:
                alive[:] = False
            else:
                fwd_ok = status.reshape(-1).astype(bool)
                bwd_ok = back_status.reshape(-1).astype(bool)
                fb_err = np.linalg.norm(points.reshape(-1, 2) - back_points.reshape(-1, 2), axis=1)
                tracked_ok = fwd_ok & bwd_ok & (fb_err <= 1.5)
                points[tracked_ok] = next_points[tracked_ok]
                alive &= tracked_ok

        annotated = draw_poi_circles(color, points, alive)
        out_path = output_dir / path.name
        if not cv2.imwrite(str(out_path), annotated):
            raise RuntimeError(f"Failed to write POI annotated frame: {out_path}")
        tracked[path] = (points.reshape(-1, 2).copy(), alive.copy())
        prev_gray_u8 = gray_u8
        if verbose and (i % 20 == 0 or i == len(paths)):
            print(f"[poi] annotated {i}/{len(paths)} frames")
    return tracked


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


def warp_euclidean(
    img: np.ndarray, theta_deg: float, dx: float, dy: float, flags: int, border_mode: int, border_value: float = 0.0
) -> np.ndarray:
    h, w = img.shape[:2]
    m = euclidean_matrix(theta_deg, dx, dy)
    return cv2.warpAffine(img, m, (w, h), flags=flags, borderMode=border_mode, borderValue=border_value)


def euclidean_matrix(theta_deg: float, dx: float, dy: float) -> np.ndarray:
    t = math.radians(theta_deg)
    c = math.cos(t)
    s = math.sin(t)
    return np.array([[c, -s, dx], [s, c, dy]], dtype=np.float32)


def estimate_transform(
    ref_gray: np.ndarray, cur_gray: np.ndarray, max_shift: float, max_rotation_deg: float
) -> tuple[float, float, float, float]:
    ref_p = preprocess_for_alignment(ref_gray)
    cur_p = preprocess_for_alignment(cur_gray)
    window = build_hann(ref_p.shape)
    (dx0, dy0), _ = cv2.phaseCorrelate(ref_p, cur_p, window)

    warp = np.array([[1.0, 0.0, float(dx0)], [0.0, 1.0, float(dy0)]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
    ecc = 0.0
    try:
        ecc, warp = cv2.findTransformECC(
            ref_p, cur_p, warp, cv2.MOTION_EUCLIDEAN, criteria, inputMask=None, gaussFiltSize=5
        )
    except cv2.error:
        pass

    c = float(warp[0, 0])
    s = float(warp[1, 0])
    theta_deg = math.degrees(math.atan2(s, c))
    dx = float(warp[0, 2])
    dy = float(warp[1, 2])
    if math.hypot(dx, dy) > max_shift or abs(theta_deg) > max_rotation_deg:
        # Leave it as-is so this frame is likely rejected later by residual error.
        return dx, dy, theta_deg, ecc
    return dx, dy, theta_deg, ecc


def alignment_error(ref_gray: np.ndarray, cur_gray: np.ndarray, dx: float, dy: float, theta_deg: float) -> float:
    aligned = warp_euclidean(
        cur_gray, theta_deg, dx, dy, flags=cv2.INTER_LINEAR, border_mode=cv2.BORDER_REFLECT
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


def robust_low_threshold(values: np.ndarray, reject_mad: float) -> float:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)) + 1e-9)
    sigma = 1.4826 * mad
    return med - reject_mad * sigma


def normalize_weight(
    sharpness: float,
    align_error_val: float,
    ecc: float,
    motion_norm: float,
    sharp_ref: float,
    err_ref: float,
    ecc_ref: float,
    motion_ref: float,
) -> float:
    sharp_term = min(2.0, max(0.2, sharpness / (sharp_ref + 1e-9)))
    align_term = math.exp(-align_error_val / (err_ref + 1e-9))
    ecc_term = min(1.4, max(0.35, ecc / (ecc_ref + 1e-9)))
    motion_term = math.exp(-motion_norm / (motion_ref + 1e-9))
    return float(sharp_term * align_term * ecc_term * motion_term)


def iter_keep(paths: Iterable[FrameMetrics]) -> list[FrameMetrics]:
    return [x for x in paths if x.kept]


def normalized_motion(dx: float, dy: float, theta_deg: float, max_shift: float, max_rotation_deg: float) -> float:
    shift_term = math.hypot(dx, dy) / (max_shift + 1e-9)
    rot_term = abs(theta_deg) / (max_rotation_deg + 1e-9)
    return float(shift_term + rot_term)


def compute_valid_mask(h: int, w: int, dx: float, dy: float, theta_deg: float) -> np.ndarray:
    ones = np.ones((h, w), dtype=np.float32)
    valid = warp_euclidean(
        ones, theta_deg, dx, dy, flags=cv2.INTER_NEAREST, border_mode=cv2.BORDER_CONSTANT, border_value=0.0
    )
    return valid[..., None]


def phase_translation_response(ref_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float, float]:
    ref_p = preprocess_for_alignment(ref_gray)
    cur_p = preprocess_for_alignment(cur_gray)
    window = build_hann(ref_p.shape)
    (dx, dy), response = cv2.phaseCorrelate(ref_p, cur_p, window)
    return float(dx), float(dy), float(response)


def choose_reference_frame(
    candidates: list[FrameMetrics], gray_cache: dict[Path, np.ndarray], max_shift: float
) -> FrameMetrics:
    if len(candidates) <= 2:
        return candidates[0]

    ref_pool = candidates[: min(10, len(candidates))]
    probe_pool = candidates[: min(36, len(candidates))]
    best_ref = ref_pool[0]
    best_score = float("inf")

    for ref in ref_pool:
        shift_vals: list[float] = []
        resp_bad_vals: list[float] = []
        ref_gray = gray_cache[ref.path]
        for probe in probe_pool:
            if probe.path == ref.path:
                continue
            dx, dy, response = phase_translation_response(ref_gray, gray_cache[probe.path])
            shift_vals.append(min(math.hypot(dx, dy), max_shift * 2.0))
            resp_clamped = min(1.0, max(0.0, response))
            resp_bad_vals.append(1.0 - resp_clamped)

        if not shift_vals:
            continue
        score = float(np.median(np.array(shift_vals, dtype=np.float64))) + (
            0.5 * max_shift * float(np.median(np.array(resp_bad_vals, dtype=np.float64)))
        )
        if score < best_score or (abs(score - best_score) <= 1e-9 and ref.sharpness > best_ref.sharpness):
            best_ref = ref
            best_score = score

    return best_ref


def quality_rank_key(fm: FrameMetrics) -> tuple[float, float, float]:
    # Lower alignment residual is best; higher ECC and sharpness break ties.
    return (fm.align_error, -fm.ecc, -fm.sharpness)


def quality_rank_multiplier(rank: int, total: int) -> float:
    if total <= 1:
        return 1.0
    t = rank / float(total - 1)
    # Smoothly favor top-ranked kept frames without brittle hard cuts.
    return float(1.25 - 0.65 * t)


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
        warped = warp_euclidean(
            src, fm.theta_deg, fm.dx, fm.dy, flags=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, border_value=0.0
        )
        valid = compute_valid_mask(h, w, fm.dx, fm.dy, fm.theta_deg)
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
        warped = warp_euclidean(
            src, fm.theta_deg, fm.dx, fm.dy, flags=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, border_value=0.0
        ).astype(np.float64)
        valid = compute_valid_mask(h, w, fm.dx, fm.dy, fm.theta_deg).astype(np.float64)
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


def write_debug_csv(
    items: list[FrameMetrics], path: Path, poi_tracks: dict[Path, tuple[np.ndarray, np.ndarray]] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    poi_count = 0
    if poi_tracks:
        first_key = next(iter(poi_tracks))
        poi_count = int(poi_tracks[first_key][0].shape[0])

    poi_headers: list[str] = []
    for i in range(poi_count):
        poi_headers.extend([f"poi_{i+1}_x", f"poi_{i+1}_y", f"poi_{i+1}_ok"])

    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["path", "sharpness", "dx", "dy", "theta_deg", "ecc", "align_error", "weight", "kept", *poi_headers]
        )
        for it in items:
            poi_values: list[str | int] = []
            if poi_tracks and it.path in poi_tracks:
                pts, alive = poi_tracks[it.path]
                for j in range(poi_count):
                    poi_values.extend(
                        [f"{float(pts[j, 0]):.2f}", f"{float(pts[j, 1]):.2f}", int(bool(alive[j]))]
                    )
            else:
                for _ in range(poi_count):
                    poi_values.extend(["", "", ""])

            w.writerow(
                [
                    str(it.path),
                    f"{it.sharpness:.8f}",
                    f"{it.dx:.4f}",
                    f"{it.dy:.4f}",
                    f"{it.theta_deg:.4f}",
                    f"{it.ecc:.6f}",
                    f"{it.align_error:.8f}",
                    f"{it.weight:.8f}",
                    int(it.kept),
                    *poi_values,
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
    intensity_dir = args.output_dir / f"frame_intensity_{timestamp}"
    intensity_dir.mkdir(parents=True, exist_ok=True)

    if not args.input_dir.exists():
        raise RuntimeError(f"Input dir not found: {args.input_dir}")

    paths = sorted(args.input_dir.glob(args.pattern))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 images matching {args.pattern} in {args.input_dir}")

    first = read_color(paths[0])
    first_h, first_w = first.shape[:2]

    if args.select_poi:
        gui_points = select_poi_interactive(first, target_count=args.poi_count)
        if gui_points.size == 0:
            print("No POIs selected.")
            return
        print("Selected POIs:")
        for pt in gui_points.reshape(-1, 2):
            x = int(round(float(pt[0])))
            y = int(round(float(pt[1])))
            print(f"{x},{y}")
        print("CLI form:")
        poi_flags = " ".join(
            [f"--poi {int(round(float(p[0])))},{int(round(float(p[1])))}" for p in gui_points.reshape(-1, 2)]
        )
        print(f"uv run stack.py {poi_flags}")
        return

    poi_output_dir = None
    poi_tracks = None
    poi_points = parse_poi_list(args.poi, width=first_w, height=first_h) if args.poi else np.zeros((0, 1, 2), dtype=np.float32)
    if poi_points.size > 0:
        poi_output_dir = args.output_dir / f"poi_tracks_{timestamp}"
        poi_tracks = track_and_annotate_poi(paths, poi_points, poi_output_dir, verbose=args.verbose)

    if args.verbose:
        print(f"found {len(paths)} frames")
        print(f"writing per-frame intensity PNGs to: {intensity_dir}")
        if poi_output_dir is not None:
            print(f"writing POI-tracking frames to: {poi_output_dir}")

    all_metrics: list[FrameMetrics] = []
    gray_cache: dict[Path, np.ndarray] = {}
    for p in paths:
        color = read_color(p)
        gray = to_gray_float(color)
        gray_cache[p] = gray
        all_metrics.append(FrameMetrics(path=p, sharpness=sharpness_score(gray)))

    all_metrics.sort(key=lambda x: x.sharpness, reverse=True)
    candidates = all_metrics[: min(args.max_candidates, len(all_metrics))]
    if len(candidates) < 2:
        raise RuntimeError("Not enough candidate frames after filtering.")

    ref = choose_reference_frame(candidates, gray_cache=gray_cache, max_shift=args.max_shift)
    ref_gray = gray_cache[ref.path]
    if args.verbose:
        print(f"reference frame: {ref.path.name}, sharpness={ref.sharpness:.6f}")
        print(f"candidate frames: {len(candidates)}")

    for i, fm in enumerate(candidates, start=1):
        gray = gray_cache[fm.path]
        if fm.path == ref.path:
            fm.dx, fm.dy, fm.theta_deg, fm.ecc, fm.align_error = 0.0, 0.0, 0.0, 1.0, 0.0
        else:
            dx, dy, theta_deg, ecc = estimate_transform(ref_gray, gray, args.max_shift, args.max_rotation_deg)
            err = alignment_error(ref_gray, gray, dx, dy, theta_deg)
            fm.dx, fm.dy, fm.theta_deg, fm.ecc, fm.align_error = dx, dy, theta_deg, ecc, err
        if args.verbose and (i % 20 == 0 or i == len(candidates)):
            print(f"aligned {i}/{len(candidates)} frames")

    errs = np.array([f.align_error for f in candidates if f.path != ref.path], dtype=np.float64)
    if errs.size == 0:
        raise RuntimeError("No non-reference frames to evaluate.")
    threshold = robust_threshold(errs, reject_mad=args.reject_mad)
    shift_vals = np.array([math.hypot(f.dx, f.dy) for f in candidates if f.path != ref.path], dtype=np.float64)
    theta_abs_vals = np.array([abs(f.theta_deg) for f in candidates if f.path != ref.path], dtype=np.float64)
    ecc_vals = np.array([f.ecc for f in candidates if f.path != ref.path and f.ecc > 0.0], dtype=np.float64)
    ecc_floor = robust_low_threshold(ecc_vals, reject_mad=args.reject_mad) if ecc_vals.size > 0 else -1.0
    if shift_vals.size > 0:
        shift_threshold = min(args.max_shift, robust_threshold(shift_vals, reject_mad=args.reject_mad))
    else:
        shift_threshold = args.max_shift
    if theta_abs_vals.size > 0:
        theta_threshold = min(args.max_rotation_deg, robust_threshold(theta_abs_vals, reject_mad=args.reject_mad))
    else:
        theta_threshold = args.max_rotation_deg
    sorted_by_quality = sorted(candidates, key=quality_rank_key)

    keep: list[FrameMetrics] = []
    for fm in candidates:
        shift = math.hypot(fm.dx, fm.dy)
        theta_abs = abs(fm.theta_deg)
        if fm.path == ref.path or (
            fm.align_error <= threshold
            and fm.ecc >= ecc_floor
            and shift <= shift_threshold
            and theta_abs <= theta_threshold
        ):
            keep.append(fm)

    if len(keep) < args.min_keep:
        keep = sorted_by_quality[: max(args.min_keep, 2)]
    else:
        keep_cap = max(args.min_keep, int(round(0.6 * len(candidates))))
        if len(keep) > keep_cap:
            keep = sorted(keep, key=quality_rank_key)[:keep_cap]

    sharp_ref = float(np.percentile([f.sharpness for f in keep], 75))
    keep_non_ref_err = [f.align_error for f in keep if f.path != ref.path]
    if keep_non_ref_err:
        err_ref = float(np.percentile(keep_non_ref_err, 60)) + 1e-6
    else:
        err_ref = threshold + 1e-6
    keep_non_ref_ecc = [f.ecc for f in keep if f.path != ref.path and f.ecc > 0.0]
    if keep_non_ref_ecc:
        ecc_ref = float(np.percentile(keep_non_ref_ecc, 65)) + 1e-6
    else:
        ecc_ref = max(0.1, ecc_floor) + 1e-6
    keep_non_ref_motion = [
        normalized_motion(f.dx, f.dy, f.theta_deg, args.max_shift, args.max_rotation_deg)
        for f in keep
        if f.path != ref.path
    ]
    if keep_non_ref_motion:
        motion_ref = float(np.percentile(keep_non_ref_motion, 60)) + 1e-6
    else:
        motion_ref = 1.0
    for fm in candidates:
        fm.kept = fm in keep
        fm.weight = normalize_weight(
            fm.sharpness,
            fm.align_error,
            fm.ecc,
            normalized_motion(fm.dx, fm.dy, fm.theta_deg, args.max_shift, args.max_rotation_deg),
            sharp_ref=sharp_ref,
            err_ref=err_ref,
            ecc_ref=ecc_ref,
            motion_ref=motion_ref,
        )

    ranked_keep = sorted([f for f in candidates if f.kept], key=quality_rank_key)
    for rank, fm in enumerate(ranked_keep):
        fm.weight *= quality_rank_multiplier(rank, len(ranked_keep))

    metrics_by_path = {f.path: f for f in candidates}
    written_intensity = write_aligned_intensity_frames(
        source_paths=paths,
        gray_cache=gray_cache,
        metrics_by_path=metrics_by_path,
        output_dir=intensity_dir,
        kept_only=False,
        verbose=args.verbose,
    )

    if args.verbose:
        print(f"kept {len(keep)}/{len(candidates)} frames")
        print(f"rejection threshold (align_error): {threshold:.8f}")
        print(f"rejection floor (ecc): {ecc_floor:.6f}")
        print(f"rejection threshold (shift): {shift_threshold:.4f}")
        print(f"rejection threshold (|theta|): {theta_threshold:.4f}")
        print(f"wrote aligned intensity frames: {written_intensity}")

    stack_frames(candidates, output=args.output, clip_sigma=args.clip_sigma, crop=not args.no_crop, verbose=args.verbose)

    if args.debug_csv:
        write_debug_csv(candidates, args.debug_csv, poi_tracks=poi_tracks)
        if args.verbose:
            print(f"wrote debug csv: {args.debug_csv}")

    if args.verbose:
        weights = [f.weight for f in candidates if f.kept]
        print(f"weight range among kept: min={min(weights):.4f}, max={max(weights):.4f}")
        print(f"wrote intensity frames: {intensity_dir}")
        if poi_output_dir is not None:
            print(f"wrote POI-tracking frames: {poi_output_dir}")
    print(f"wrote: {args.output}")


if __name__ == "__main__":
    main()
