"""
Minimal Working Example (MWE) verifying the three core stages of droplet_analyzer.py
under both a GOOD scenario (passes validation) and a BAD scenario (fails validation),
plus JSON Schema validation of save_run_report() output.

  1. Image-processing steps (BGR -> B&W -> Background Division -> Rotation ->
     Gaussian Blur -> Thresholding -> Closing & Edge Detection -> Polynomial Fit & Tangents)
  2. Time-series smoothing & Equilibrium plateau detection
  3. Validation (pass/warning/failure detection) & Before-vs-After comparison
  4. JSON Schema-validated reports (mwe_good_report.json, mwe_bad_report.json)

Outputs are saved to:
  results/mwe_good/
  results/mwe_bad/

Run with:
    .\\.venv\\Scripts\\python.exe mwe_verify_pipeline.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from droplet_analyzer import (
    analyze_equilibrium_angle,
    analyze_single_frame,
    divide_background,
    get_leveling_transform,
    save_run_report,
    to_grayscale,
    validate_report_schema,
    validate_results,
)
from presentation_figure import render_presentation_panel4

ROOT_DIR = Path(__file__).resolve().parent
GOOD_DIR = ROOT_DIR / "results" / "mwe_good"
BAD_DIR = ROOT_DIR / "results" / "mwe_bad"


def make_tilted_noisy_bgr_scene(
    theta_deg: float = 72.0,
    radius_px: float = 135.0,
    tilt_deg: float = 4.5,
    width: int = 480,
    height: int = 360,
    seed: int = 42,
    corrupt_bad: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """
    Synthesizes a realistic tilted BGR frame (plus matching background frame) with:
      - Uneven left-to-right illumination gradient
      - Tilted substrate baseline (rotated by `tilt_deg`)
      - Sensor Gaussian noise & small dust specks
      - Optional severe glare/border-clipping when `corrupt_bad=True`
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width].astype(np.float64)

    # Uneven illumination gradient (brighter on left, dimmer on right)
    illum = 235.0 - 55.0 * (xx / float(width)) - 15.0 * (yy / float(height))
    bg_gray_f = illum.copy()

    # Tilted substrate line passing through (width/2, 265)
    cx0, cy0 = width / 2.0, 265.0
    if corrupt_bad:
        # Shift droplet to touch the left border and add heavy glare/shadow
        cx0 = 38.0
    slope = math.tan(math.radians(tilt_deg))
    y_sub = cy0 + slope * (xx - cx0)

    # Rotate coordinates into substrate-aligned frame to place circular cap cleanly
    ang = math.radians(tilt_deg)
    dx = xx - cx0
    dy = yy - cy0
    u = dx * math.cos(ang) + dy * math.sin(ang)
    v = -dx * math.sin(ang) + dy * math.cos(ang)

    theta_rad = math.radians(theta_deg)
    vc = radius_px * math.cos(theta_rad)
    inside_cap = (u ** 2 + (v - vc) ** 2 <= radius_px ** 2) & (v < 0.0)

    # Substrate region below baseline is dark
    below_sub = yy >= y_sub

    frame_f = bg_gray_f.copy()
    frame_f[below_sub] = 45.0
    frame_f[inside_cap] = 35.0

    # Add 2 small dust specks in background (to show closing/contour filtering)
    cv2.circle(frame_f, (90, 90), 2, 40.0, -1)
    cv2.circle(frame_f, (390, 110), 2, 40.0, -1)

    if corrupt_bad:
        # Add severe bright glare across the droplet edge to break segmentation
        glare = 180.0 * np.exp(-((xx - 90.0) ** 2 + (yy - 210.0) ** 2) / (2.0 * 45.0 ** 2))
        frame_f = frame_f + glare

    # Add sensor noise
    noise = rng.normal(0.0, 6.0 if not corrupt_bad else 16.0, size=(height, width))
    frame_gray = np.clip(frame_f + noise, 0, 255).astype(np.uint8)
    bg_gray = np.clip(bg_gray_f + rng.normal(0.0, 2.0, size=(height, width)), 1, 255).astype(np.float32)

    # Convert to BGR with slight warm tint so B&W conversion is visibly meaningful
    bgr = np.stack([
        np.clip(frame_gray.astype(np.float32) * 0.94, 0, 255),
        np.clip(frame_gray.astype(np.float32) * 0.99, 0, 255),
        np.clip(frame_gray.astype(np.float32) * 1.03, 0, 255),
    ], axis=-1).astype(np.uint8)

    # Two baseline points along the tilted substrate
    x1, x2 = 60.0, float(width - 60)
    y1 = cy0 + slope * (x1 - cx0)
    y2 = cy0 + slope * (x2 - cx0)
    baseline_pts = [(x1, y1), (x2, y2)]
    return bgr, bg_gray, baseline_pts


def save_pipeline_steps_figure(
    bgr: np.ndarray,
    bg_gray: np.ndarray,
    baseline_pts: list[tuple[float, float]],
    out_path: Path,
    title_prefix: str,
) -> dict[str, Any] | None:
    """
    Runs each image-processing step explicitly and saves an 8-panel figure
    showing B&W conversion, division, rotation, blur, thresholding, edge/contour
    detection, and polynomial fit + tangent calculation.
    """
    h, w = bgr.shape[:2]
    gray = to_grayscale(bgr)
    divided = divide_background(gray, bg_gray)

    rot_mat, y_base = get_leveling_transform(baseline_pts)
    leveled = cv2.warpAffine(divided, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    blurred = cv2.GaussianBlur(leveled, (5, 5), 0)
    raw_thresh, closed, contour, metrics, _, status = analyze_single_frame(
        leveled,
        y_base=y_base,
        mode=1,
        thresh_val=128,
        close_size=5,
        fit_pct=25,
        base_skip=2,
        invert=False,
        reject_border_contours=True,
    )

    # Edge/contour visualization on top of closed mask
    edge_vis = cv2.cvtColor(closed, cv2.COLOR_GRAY2RGB)
    if contour is not None:
        cv2.drawContours(edge_vis, [contour], -1, (0, 230, 80), 2, cv2.LINE_AA)

    fit_vis_bgr = render_presentation_panel4(
        leveled, y_base=y_base, base_skip=2, contour=contour, metrics=metrics, target_width=640
    )
    fit_vis_rgb = cv2.cvtColor(fit_vis_bgr, cv2.COLOR_BGR2RGB)

    # Draw baseline points on raw BGR for clarity
    bgr_vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    p1 = (int(round(baseline_pts[0][0])), int(round(baseline_pts[0][1])))
    p2 = (int(round(baseline_pts[1][0])), int(round(baseline_pts[1][1])))
    cv2.line(bgr_vis, p1, p2, (255, 180, 0), 2, cv2.LINE_AA)
    cv2.circle(bgr_vis, p1, 5, (255, 60, 60), -1)
    cv2.circle(bgr_vis, p2, 5, (255, 60, 60), -1)

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    panels = [
        (bgr_vis, "1. Raw BGR + Tilted Baseline", None),
        (gray, "2. Grayscale (B&W) Conversion", "gray"),
        (divided, "3. Background Division (Flat-Field)", "gray"),
        (leveled, f"4. Rotation / Leveling (y_base={y_base} px)", "gray"),
        (blurred, "5. Gaussian Blur (5x5 Smoothing)", "gray"),
        (raw_thresh, "6. Thresholding (Binary Mask)", "gray"),
        (edge_vis, "7. Closing & Contour Detection", None),
        (fit_vis_rgb, "8. Poly Fit & Tangent Calculation", None),
    ]

    for ax, (img_data, title, cmap) in zip(axes.flat, panels):
        ax.imshow(img_data, cmap=cmap)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"{title_prefix} — Step-by-Step Image Processing Pipeline", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return metrics


def build_good_records(n_frames: int = 90, fps: float = 30.0, seed: int = 7) -> list[dict[str, Any]]:
    """
    Simulates a realistic wetting relaxation curve (108 deg -> 85 deg) with
    sensor noise and 4 transient outlier frames so smoothing and validation
    effects are clearly visible.
    """
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for i in range(n_frames):
        t = i / fps
        base_theta = 85.0 + 23.0 * math.exp(-t / 0.30)
        noise_l = float(rng.normal(0.0, 0.7))
        noise_r = float(rng.normal(0.0, 0.7))
        left_a = base_theta + noise_l
        right_a = base_theta + noise_r
        rmse_l = float(0.35 + abs(rng.normal(0.0, 0.12)))
        rmse_r = float(0.38 + abs(rng.normal(0.0, 0.12)))
        width = 140.0 + float(rng.normal(0.0, 1.5))

        # Inject 4 realistic transient glitches (caught by Stage 4 validation)
        if i in (18, 42):
            rmse_l = 4.8  # high fit RMSE spike
            left_a += 14.0
        elif i in (55, 72):
            left_a += 18.0  # transient L/R asymmetry + jump spike
            right_a -= 8.0

        records.append({
            "frame": i,
            "time_s": t,
            "left_angle_deg": left_a,
            "right_angle_deg": right_a,
            "avg_angle_deg": 0.5 * (left_a + right_a),
            "base_width_px": width,
            "height_px": 65,
            "fit_rmse_l": rmse_l,
            "fit_rmse_r": rmse_r,
            "status": "ok",
        })
    return records


def build_bad_records(n_frames: int = 60, fps: float = 30.0, seed: int = 11) -> list[dict[str, Any]]:
    """Simulates a corrupted run with high RMSE, asymmetry, out-of-range angles, and drift."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for i in range(n_frames):
        t = i / fps
        if i < 20:
            left_a = 125.0 + float(rng.normal(0.0, 2.0))
            right_a = 75.0 + float(rng.normal(0.0, 2.0))
            rmse, width = 5.5, 140.0
        elif i < 35:
            osc = 6.0 * math.sin(25.0 * t)
            left_a, right_a, rmse, width = 177.5 + osc, 176.5 + osc, 0.8, 320.0
        elif i < 45:
            left_a = 112.0 if i % 2 == 0 else 68.0
            right_a = 80.0
            rmse, width = 1.0, 140.0
        else:
            base = 95.0 - 10.0 * (t - 1.5) + 5.0 * math.sin(20.0 * t)
            left_a = base + float(rng.normal(0.0, 1.5))
            right_a = base + float(rng.normal(0.0, 1.5))
            rmse, width = 0.9, 140.0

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


def save_equilibrium_plot(eq_summary: dict[str, Any], out_path: Path, title: str) -> None:
    """Saves Stage 3 angle-vs-time + smoothing + equilibrium plateau plot headlessly."""
    times = eq_summary["times"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, eq_summary["left"], alpha=0.35, linewidth=1.0, label="Left angle")
    ax.plot(times, eq_summary["right"], alpha=0.35, linewidth=1.0, label="Right angle")
    ax.plot(times, eq_summary["avg"], alpha=0.55, linewidth=1.1, color="gray", label="Avg (raw noisy)")
    ax.plot(times, eq_summary["smooth"], linewidth=2.2, color="tab:blue", label="Avg (rolling median smoothed)")

    t_eq = eq_summary["t_eq"]
    eq_mean = eq_summary["eq_angle_mean"]
    eq_std = eq_summary["eq_angle_std"]
    status_tag = "converged" if eq_summary["converged"] else "unconverged (fallback)"

    ax.axvline(t_eq, color="tab:red", linestyle="--", linewidth=1.6, label=f"t_eq = {t_eq:.2f} s")
    ax.axhspan(
        eq_mean - eq_std,
        eq_mean + eq_std,
        color="tab:green",
        alpha=0.18,
        label=f"Eq angle ({status_tag}): {eq_mean:.2f} +/- {eq_std:.2f} deg",
    )
    ax.axhline(eq_mean, color="tab:green", linestyle="-", linewidth=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Contact Angle (deg)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_validation_comparison_plot(
    raw_records: list[dict[str, Any]],
    validation_report: dict[str, Any],
    eq_raw: dict[str, Any] | None,
    out_path: Path,
    title: str,
) -> None:
    """Saves Stage 4 Before-vs-After validation comparison plot headlessly."""
    clean_records = validation_report["clean_records"]
    eq_clean = validation_report["eq_clean"]

    raw_ok = [r for r in raw_records if np.isfinite(r.get("avg_angle_deg", np.nan))]
    raw_t = np.array([r["time_s"] for r in raw_ok], dtype=np.float64)
    raw_a = np.array([r["avg_angle_deg"] for r in raw_ok], dtype=np.float64)

    clean_set = {r["frame"] for r in clean_records}
    rej_ok = [r for r in raw_ok if r["frame"] not in clean_set]
    rej_t = np.array([r["time_s"] for r in rej_ok], dtype=np.float64)
    rej_a = np.array([r["avg_angle_deg"] for r in rej_ok], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    ax1.plot(raw_t, raw_a, color="gray", alpha=0.6, linewidth=1.1, label="Raw avg")
    if len(rej_t) > 0:
        ax1.scatter(rej_t, rej_a, color="tab:red", s=34, marker="x", zorder=4, label=f"Rejected ({len(rej_t)})")
    if eq_raw is not None:
        ax1.plot(eq_raw["times"], eq_raw["smooth"], color="tab:orange", linewidth=1.8, label="Smoothed (raw)")
        ax1.axhline(eq_raw["eq_angle_mean"], color="tab:orange", linestyle="--", linewidth=1.2)
    ax1.set_title("Before Validation (Raw + Outliers)", fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Contact Angle (deg)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8.5)

    if clean_records:
        cl_t = np.array([r["time_s"] for r in clean_records], dtype=np.float64)
        cl_a = np.array([r["avg_angle_deg"] for r in clean_records], dtype=np.float64)
        ax2.plot(cl_t, cl_a, color="gray", alpha=0.45, linewidth=1.0, label="Clean avg")
    if eq_clean is not None:
        ax2.plot(eq_clean["times"], eq_clean["smooth"], color="tab:blue", linewidth=2.0, label="Smoothed (clean)")
        ax2.axvline(eq_clean["t_eq"], color="tab:red", linestyle="--", linewidth=1.3, label=f"t_eq = {eq_clean['t_eq']:.2f} s")
        ax2.axhspan(
            eq_clean["eq_angle_mean"] - eq_clean["eq_angle_std"],
            eq_clean["eq_angle_mean"] + eq_clean["eq_angle_std"],
            color="tab:green",
            alpha=0.18,
            label=f"Eq: {eq_clean['eq_angle_mean']:.2f} +/- {eq_clean['eq_angle_std']:.2f} deg",
        )
        ax2.axhline(eq_clean["eq_angle_mean"], color="tab:green", linewidth=1.2)
    ax2.set_title(f"After Validation [{validation_report['overall_status']}]", fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best", fontsize=8.5)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_records_csv(csv_path: Path, records: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame",
        "time_s",
        "left_angle_deg",
        "right_angle_deg",
        "avg_angle_deg",
        "base_width_px",
        "height_px",
        "fit_rmse_l",
        "fit_rmse_r",
        "status",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    # --- 1. Image Processing Steps (GOOD vs BAD) ---
    print("[1/4] Generating step-by-step image processing figures...")
    bgr_good, bg_good, pts_good = make_tilted_noisy_bgr_scene(theta_deg=72.0, tilt_deg=4.5, corrupt_bad=False)
    metrics_good = save_pipeline_steps_figure(
        bgr_good, bg_good, pts_good, GOOD_DIR / "01_pipeline_steps.png", "GOOD Scenario"
    )
    assert metrics_good is not None and abs(metrics_good["avg"] - 72.0) < 3.0, f"Unexpected good angle: {metrics_good}"
    print(f"  GOOD single-frame fit: L={metrics_good['left']:.1f}, R={metrics_good['right']:.1f}, Avg={metrics_good['avg']:.1f} deg")

    bgr_bad, bg_bad, pts_bad = make_tilted_noisy_bgr_scene(theta_deg=72.0, tilt_deg=4.5, corrupt_bad=True)
    metrics_bad = save_pipeline_steps_figure(
        bgr_bad, bg_bad, pts_bad, BAD_DIR / "01_pipeline_steps_bad.png", "BAD Scenario (Border-Clipped + Glare)"
    )
    assert metrics_bad is None, "Expected BAD frame to fail single-frame contour/border checks"
    print("  BAD single-frame fit: rejected as expected (Border rejected / glare).")

    # --- 2. Equilibrium Plateau Detection (GOOD vs BAD) ---
    print("[2/4] Verifying equilibrium detection & saving angle-vs-time plots...")
    good_records = build_good_records()
    eq_good_raw = analyze_equilibrium_angle(good_records)
    assert eq_good_raw["converged"] is True
    assert abs(eq_good_raw["eq_angle_mean"] - 85.0) < 1.5
    save_equilibrium_plot(
        eq_good_raw,
        GOOD_DIR / "02_angle_vs_time_equilibrium.png",
        "GOOD Scenario: Contact Angle vs. Time & Equilibrium Detection",
    )
    print(f"  GOOD equilibrium: converged={eq_good_raw['converged']}, t_eq={eq_good_raw['t_eq']:.2f}s, mean={eq_good_raw['eq_angle_mean']:.2f} deg")

    bad_records = build_bad_records()
    eq_bad_raw = analyze_equilibrium_angle(bad_records)
    assert eq_bad_raw["converged"] is False
    save_equilibrium_plot(
        eq_bad_raw,
        BAD_DIR / "02_angle_vs_time_equilibrium_bad.png",
        "BAD Scenario: Unconverged / Noisy Contact Angle vs. Time",
    )
    print(f"  BAD equilibrium: converged={eq_bad_raw['converged']}, fallback t_eq={eq_bad_raw['t_eq']:.2f}s")

    # --- 3. Validation & Before/After Comparison (GOOD vs BAD) ---
    print("[3/4] Verifying validation & saving before/after comparison plots...")
    report_good = validate_results(good_records, verbose=False)
    assert report_good["overall_status"] == "VALID", f"Expected VALID, got {report_good}"
    assert report_good["stats"]["rejected_frames"] == 4, f"Expected 4 glitch frames rejected, got {report_good['stats']}"
    save_validation_comparison_plot(
        good_records,
        report_good,
        eq_good_raw,
        GOOD_DIR / "03_validation_comparison.png",
        "GOOD Scenario: Before vs. After Validation (4 Glitch Frames Removed)",
    )
    print(f"  GOOD validation: status={report_good['overall_status']}, rejected={report_good['stats']['rejected_frames']} outliers")

    report_bad = validate_results(bad_records, verbose=False)
    assert report_bad["overall_status"] == "INVALID"
    assert report_bad["stats"]["valid_ratio"] < 0.50
    save_validation_comparison_plot(
        bad_records,
        report_bad,
        eq_bad_raw,
        BAD_DIR / "03_validation_comparison_bad.png",
        "BAD Scenario: Before vs. After Validation (INVALID Run)",
    )
    print(f"  BAD validation: status={report_bad['overall_status']}, valid_ratio={report_bad['stats']['valid_ratio']:.2f}")

    # --- 4. CSV + JSON Schema-Validated Reports ---
    print("[4/4] Saving CSVs & schema-validated JSON reports...")
    dummy_config = {
        "video_path": "synthetic_mwe.mp4",
        "fps": 30.0,
        "total_frames": len(good_records),
        "roi": (0, 0, 480, 360),
        "baseline_pts": pts_good,
        "y_base": int(round((pts_good[0][1] + pts_good[1][1]) / 2.0)),
        "use_background_div": True,
        "bg_num_frames": 5,
        "bg_start_frame": 0,
        "mode": 1,
        "invert": False,
        "thresh_val": 128,
        "adapt_block": 21,
        "adapt_c": 7,
        "close_size": 5,
        "base_skip": 2,
        "fit_pct": 25,
        "reject_border_contours": True,
    }

    _write_records_csv(GOOD_DIR / "mwe_good_angles.csv", good_records)
    good_json = save_run_report(
        GOOD_DIR / "mwe_good_report.json",
        config=dummy_config,
        validation_report=report_good,
        eq_raw=eq_good_raw,
        run_name="mwe_good",
        validate_schema=True,
    )
    validate_report_schema(good_json)

    _write_records_csv(BAD_DIR / "mwe_bad_angles.csv", bad_records)
    bad_json = save_run_report(
        BAD_DIR / "mwe_bad_report.json",
        config={**dummy_config, "total_frames": len(bad_records)},
        validation_report=report_bad,
        eq_raw=eq_bad_raw,
        run_name="mwe_bad",
        validate_schema=True,
    )
    validate_report_schema(bad_json)

    print(f"\nSaved GOOD visual & JSON outputs to: {GOOD_DIR}")
    print(f"Saved BAD  visual & JSON outputs to: {BAD_DIR}")
    print("ALL MWE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
