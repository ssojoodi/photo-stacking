from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
STACK_SCRIPT = REPO_ROOT / "stack.py"
SCORE_SCRIPT = REPO_ROOT / "score.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def synthetic_poi_points(size: int) -> list[tuple[int, int]]:
    return [
        (int(round(size * 0.25)), int(round(size * 0.27))),
        (int(round(size * 0.80)), int(round(size * 0.34))),
        (int(round(size * 0.32)), int(round(size * 0.75))),
    ]


def synthetic_base_image(size: int = 220) -> np.ndarray:
    image = np.zeros((size, size), dtype=np.uint8)

    center = (size // 2, size // 2)
    cv2.circle(image, center, int(round(size * 0.24)), 220, thickness=-1)
    cv2.circle(
        image,
        (int(round(size * 0.57)), int(round(size * 0.48))),
        int(round(size * 0.20)),
        20,
        thickness=-1,
    )
    for index, (x, y) in enumerate(synthetic_poi_points(size)):
        radius = 5 if index == 0 else 4
        brightness = 245 if index == 0 else 235 + (10 * (index - 1))
        cv2.circle(image, (x, y), radius, brightness, thickness=-1)
    cv2.line(
        image,
        (int(round(size * 0.11)), int(round(size * 0.77))),
        (int(round(size * 0.41)), int(round(size * 0.86))),
        160,
        thickness=2,
    )
    return cv2.GaussianBlur(image, (0, 0), 1.0)


def transform_image(base: np.ndarray, rotation_deg: float, dx: float, dy: float, noise_seed: int) -> np.ndarray:
    center = (base.shape[1] / 2.0, base.shape[0] / 2.0)
    matrix = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
    matrix[0, 2] += dx
    matrix[1, 2] += dy
    warped = cv2.warpAffine(
        base,
        matrix,
        (base.shape[1], base.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    rng = np.random.default_rng(noise_seed)
    noise = rng.normal(loc=0.0, scale=2.5, size=warped.shape)
    noisy = np.clip(warped.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return noisy


def write_color_frames(out_dir: Path, count: int = 8) -> None:
    base = synthetic_base_image()
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        frame = transform_image(
            base,
            rotation_deg=-0.6 + (0.18 * index),
            dx=-2.0 + (0.7 * index),
            dy=1.5 - (0.3 * index),
            noise_seed=index,
        )
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(out_dir / f"frame_{index:04d}.png"), frame_bgr)


def write_intensity_frames(out_dir: Path, count: int = 6) -> None:
    base = synthetic_base_image(size=180)
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        frame = transform_image(
            base,
            rotation_deg=-0.2 + (0.08 * index),
            dx=0.4 * index,
            dy=-0.25 * index,
            noise_seed=100 + index,
        )
        cv2.imwrite(str(out_dir / f"frame_{index:04d}.png"), frame)


class CLISmokeTests(unittest.TestCase):
    def test_stack_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir = tmp_path / "input_frames"
            output_dir = tmp_path / "stack_outputs"
            write_color_frames(input_dir)

            run_cli(
                str(STACK_SCRIPT),
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--output",
                "smoke.png",
                "--debug-csv",
                "smoke.csv",
                "--max-candidates",
                "8",
                "--min-keep",
                "4",
            )

            self.assertEqual(len(list(output_dir.glob("smoke_*.png"))), 1)
            self.assertEqual(len(list(output_dir.glob("smoke_*.csv"))), 1)
            self.assertEqual(len(list(output_dir.glob("frame_intensity_*"))), 1)

    def test_score_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir = tmp_path / "intensity_frames"
            image_size = 180
            write_intensity_frames(input_dir)
            poi_points = synthetic_poi_points(image_size)

            result = run_cli(
                str(SCORE_SCRIPT),
                "--input-dir",
                str(input_dir),
                "--poi",
                f"{poi_points[0][0]},{poi_points[0][1]}",
                "--poi",
                f"{poi_points[1][0]},{poi_points[1][1]}",
                "--poi",
                f"{poi_points[2][0]},{poi_points[2][1]}",
            )

            score = float(result.stdout.strip())
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 100.0)


if __name__ == "__main__":
    unittest.main()
