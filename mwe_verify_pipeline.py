"""
Minimal Working Example (MWE) verifying the three core stages of droplet_analyzer.py
under both a GOOD scenario (passes validation) and a BAD scenario (fails validation),
plus JSON Schema validation of save_run_report() output.

Run with:
    .\\.venv\\Scripts\\python.exe mwe_verify_pipeline.py
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from droplet_analyzer import (
    analyze_equilibrium_angle,
    analyze_single_frame,
    save_run_report,
    validate_report_schema,
    validate_results,
)


def make_synthetic_droplet_roi(
    theta_deg: float = 70.0,
    radius_px: float = 120.0,
    width: int = 400,
    height: int = 300,
    y_base: int = 240,
    cx: float | None = None,
) -> np.ndarray:
    """
    Creates a bright-background grayscale ROI with a dark circular-cap droplet
    whose analytical contact angle at y_base is `theta_deg`.
    """
    img = np.full((height, width), 235, dtype=np.uint8)
    if cx is None:
        cx = width / 2.0
    theta_rad = math.radians(theta_deg)
    cy = y_base + radius_px * math.cos(theta_rad)

    yy, xx = np.ogrid[:height, :width]
    inside_circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
    above_base = yy < y_base
    img[inside_circle & above_base] = 30
    return img


def build_good_records(n_frames: int = 90, fps: float = 30.0) -> list[dict[str, Any]]:
    """Simulates a clean wetting relaxation curve that settles to an 85 deg plateau."""
    records: list[dict[str, Any]] = []
    for i in range(n_frames):
        t = i / fps
        theta = 85.0 + 30.0 * math.exp(-t / 0.25)
        records.append({
            "frame": i,
            "time_s": t,
            "left_angle_deg": theta - 0.1,
            "right_angle_deg": theta + 0.1,
            "avg_angle_deg": theta,
            "base_width_px": 140.0,
            "height_px": 65,
            "fit_rmse_l": 0.35,
            "fit_rmse_r": 0.38,
            "status": "ok",
        })
    return records


def build_bad_records(n_frames: int = 60, fps: float = 30.0) -> list[dict[str, Any]]:
    """Simulates a corrupted run with high RMSE, asymmetry, out-of-range angles, and drift."""
    records: list[dict[str, Any]] = []
    for i in range(n_frames):
        t = i / fps
        if i < 20:
            # High RMSE + severe L/R asymmetry
            left_a, right_a, rmse, width = 125.0, 75.0, 5.5, 140.0
        elif i < 35:
            # Out-of-range angle (> 175 deg) + gross area deviation
            left_a, right_a, rmse, width = 178.0, 177.0, 0.8, 320.0
        elif i < 45:
            # Large frame-to-frame jump + asymmetry
            left_a = 110.0 if i % 2 == 0 else 70.0
            right_a = 80.0
            rmse, width = 1.0, 140.0
        else:
            # Remaining frames: drifting & oscillating (never stabilizes)
            base = 95.0 - 10.0 * (t - 1.5) + 4.0 * math.sin(20.0 * t)
            left_a, right_a, rmse, width = base, base, 0.9, 140.0

        records.append({
            "frame": i,
            "time_s": t,
            "left_angle_deg": left_a,
            "right_angle_deg": right_a,
            "avg_angle_deg": 0.5 * (left_a + right_a),
            "base_width_px": width,
            "height_px": 65,
            "fit_rmse_l": rmse,
            "fit_rmse_r": rmse,
            "status": "ok",
        })
    return records


def verify_analyze_single_frame() -> None:
    print("[1/4] Verifying analyze_single_frame (Contact Angle Math)...")
    # Good case: 70-degree circular cap
    roi_good = make_synthetic_droplet_roi(theta_deg=70.0, radius_px=150.0, y_base=240)
    _, _, _, metrics_good, _, status_good = analyze_single_frame(
        roi_good,
        y_base=240,
        mode=1,
        thresh_val=128,
        close_size=3,
        fit_pct=25,
        base_skip=2,
        invert=False,
        reject_border_contours=True,
    )
    assert metrics_good is not None, f"Expected valid metrics, got None ({status_good})"
    assert abs(metrics_good["left"] - 70.0) < 2.0, f"Left angle off: {metrics_good['left']}"
    assert abs(metrics_good["right"] - 70.0) < 2.0, f"Right angle off: {metrics_good['right']}"
    assert abs(metrics_good["avg"] - 70.0) < 2.0, f"Avg angle off: {metrics_good['avg']}"
    assert max(metrics_good["rmse_l"], metrics_good["rmse_r"]) < 1.0
    print(f"  GOOD: {status_good}")

    # Bad case A: Empty ROI
    roi_empty = np.full((300, 400), 235, dtype=np.uint8)
    _, _, _, metrics_empty, _, status_empty = analyze_single_frame(roi_empty, y_base=240, mode=1, thresh_val=128)
    assert metrics_empty is None and "No contour" in status_empty
    print(f"  BAD (empty): {status_empty}")

    # Bad case B: Droplet touching left ROI border -> rejected
    roi_border = make_synthetic_droplet_roi(theta_deg=70.0, radius_px=120.0, y_base=240, cx=20.0)
    _, _, _, metrics_border, _, status_border = analyze_single_frame(
        roi_border, y_base=240, mode=1, thresh_val=128, reject_border_contours=True
    )
    assert metrics_border is None and "Border rejected" in status_border
    print(f"  BAD (border): {status_border}")


def verify_analyze_equilibrium_angle() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    print("[2/4] Verifying analyze_equilibrium_angle (Plateau Detection)...")
    good_records = build_good_records()
    eq_good = analyze_equilibrium_angle(good_records)
    assert eq_good["converged"] is True, "Expected good curve to converge"
    assert abs(eq_good["eq_angle_mean"] - 85.0) < 1.0, f"Unexpected eq mean: {eq_good['eq_angle_mean']}"
    assert eq_good["eq_angle_std"] < 0.5
    print(f"  GOOD: converged={eq_good['converged']}, t_eq={eq_good['t_eq']:.2f}s, mean={eq_good['eq_angle_mean']:.2f} deg")

    # Bad case: continuously drifting & oscillating curve
    bad_drift_records: list[dict[str, Any]] = []
    for i in range(90):
        t = i / 30.0
        theta = 120.0 - 12.0 * t + 4.0 * math.sin(15.0 * t)
        bad_drift_records.append({
            "frame": i,
            "time_s": t,
            "left_angle_deg": theta,
            "right_angle_deg": theta,
            "avg_angle_deg": theta,
            "base_width_px": 140.0,
            "height_px": 65,
            "fit_rmse_l": 0.4,
            "fit_rmse_r": 0.4,
            "status": "ok",
        })
    eq_bad = analyze_equilibrium_angle(bad_drift_records)
    assert eq_bad["converged"] is False, "Expected drifting curve NOT to converge"
    print(f"  BAD (unconverged): converged={eq_bad['converged']}, fallback t_eq={eq_bad['t_eq']:.2f}s")
    return good_records, eq_good, bad_drift_records, eq_bad


def verify_validate_results(
    good_records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("[3/4] Verifying validate_results (Failure & Warning Detection)...")
    report_good = validate_results(good_records, verbose=False)
    assert report_good["overall_status"] == "VALID", f"Expected VALID, got {report_good['overall_status']}"
    assert report_good["failures"] == []
    assert report_good["warnings"] == []
    assert report_good["stats"]["valid_ratio"] == 1.0
    print(f"  GOOD: status={report_good['overall_status']}, valid_ratio={report_good['stats']['valid_ratio']:.2f}")

    bad_records = build_bad_records()
    report_bad = validate_results(bad_records, verbose=False)
    assert report_bad["overall_status"] == "INVALID", f"Expected INVALID, got {report_bad['overall_status']}"
    assert len(report_bad["failures"]) > 0
    assert report_bad["stats"]["valid_ratio"] < 0.50
    assert sum(report_bad["stats"]["rejection_counts"].values()) > 0
    print(
        f"  BAD: status={report_bad['overall_status']}, "
        f"valid_ratio={report_bad['stats']['valid_ratio']:.2f}, "
        f"failures={len(report_bad['failures'])}, warnings={len(report_bad['warnings'])}"
    )
    return report_good, report_bad


def verify_json_schema_and_metadata(
    report_good: dict[str, Any],
    eq_good: dict[str, Any],
    report_bad: dict[str, Any],
) -> None:
    print("[4/4] Verifying save_run_report() metadata & JSON Schema validation...")
    dummy_config = {
        "video_path": "synthetic_mwe.mp4",
        "fps": 30.0,
        "total_frames": 90,
        "roi": (0, 0, 400, 300),
        "baseline_pts": [(10.0, 240.0), (390.0, 240.0)],
        "y_base": 240,
        "use_background_div": False,
        "bg_num_frames": 5,
        "bg_start_frame": 0,
        "mode": 1,
        "invert": False,
        "thresh_val": 128,
        "adapt_block": 21,
        "adapt_c": 7,
        "close_size": 3,
        "base_skip": 2,
        "fit_pct": 25,
        "reject_border_contours": True,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        good_json = save_run_report(
            Path(tmpdir) / "mwe_good_report.json",
            config=dummy_config,
            validation_report=report_good,
            eq_raw=eq_good,
            run_name="mwe_good",
            validate_schema=True,
        )
        validate_report_schema(good_json)

        bad_json = save_run_report(
            Path(tmpdir) / "mwe_bad_report.json",
            config=dummy_config,
            validation_report=report_bad,
            eq_raw=None,
            run_name="mwe_bad",
            validate_schema=True,
        )
        validate_report_schema(bad_json)

    # Confirm schema validator rejects malformed payloads
    try:
        validate_report_schema({"run_name": "broken"})
    except ValueError:
        print("  Schema validator correctly rejected malformed payload.")
    else:
        raise AssertionError("Expected validate_report_schema to reject malformed payload")


def main() -> None:
    verify_analyze_single_frame()
    good_records, eq_good, _, _ = verify_analyze_equilibrium_angle()
    report_good, report_bad = verify_validate_results(good_records)
    verify_json_schema_and_metadata(report_good, eq_good, report_bad)
    print("\nALL MWE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
