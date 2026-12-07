"""
Presentation Figure Generator for Droplet Contact-Angle Analysis.

Uses the same interactive tuner workflow as Stage 1, but renders crisp,
high-resolution annotations (thick fitted parabolas, tangent vectors,
contact-angle arcs, and readable labels) and saves:
  1. `presentation_steps.png`        (2x2 grid showing all 4 processing steps)
  2. `presentation_angle_detail.png` (standalone zoomed-in fit & angle panel)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from droplet_analyzer import (
    _window_closed,
    analyze_single_frame,
    divide_background,
    get_background_frame,
    get_leveling_transform,
    load_video_metadata,
    pick_initial_frame,
    select_roi_and_baseline,
    to_grayscale,
)


def _draw_label_box(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float = 0.65,
    text_color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] = (25, 25, 25),
    thickness: int = 2,
) -> None:
    """Draws crisp text with a dark background pill for presentation readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = org
    pad = 6
    x1 = max(0, x - pad)
    y1 = max(0, y - th - pad)
    x2 = min(img.shape[1] - 1, x + tw + pad)
    y2 = min(img.shape[0] - 1, y + baseline + pad)
    cv2.rectangle(img, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (90, 90, 90), 1)
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def render_presentation_panel4(
    leveled_roi: np.ndarray,
    y_base: int,
    base_skip: int,
    contour: np.ndarray | None,
    metrics: dict[str, Any] | None,
    target_width: int = 720,
) -> np.ndarray:
    """
    Upscales the leveled ROI first, then draws anti-aliased presentation-grade
    overlays: baseline, skipped zone, contour, thick fitted parabolas,
    tangent vectors, interior angle arcs, and large angle callouts.
    """
    rh, rw = leveled_roi.shape[:2]
    scale = max(1.0, float(target_width) / float(rw))
    out_w = int(round(rw * scale))
    out_h = int(round(rh * scale))

    vis = cv2.resize(
        cv2.cvtColor(leveled_roi, cv2.COLOR_GRAY2BGR),
        (out_w, out_h),
        interpolation=cv2.INTER_NEAREST,
    )

    y_base_s = int(round(y_base * scale))
    # Substrate baseline (bright blue)
    cv2.line(vis, (0, y_base_s), (out_w - 1, y_base_s), (255, 160, 30), 2, cv2.LINE_AA)

    # Optional skipped artifact band
    if base_skip > 0 and (y_base - base_skip) > 0:
        y_skip_s = int(round((y_base - base_skip) * scale))
        for x in range(0, out_w, 16):
            cv2.line(vis, (x, y_skip_s), (min(out_w - 1, x + 8), y_skip_s), (200, 140, 60), 1, cv2.LINE_AA)

    # Detected droplet contour (green)
    if contour is not None:
        scaled_cnt = np.round(contour.astype(np.float64) * scale).astype(np.int32)
        cv2.drawContours(vis, [scaled_cnt], -1, (0, 220, 80), 2, cv2.LINE_AA)

    if metrics is not None:
        # Fitted 2nd-order polynomial curves x(y) (thick bright yellow/cyan)
        ys_curve = np.linspace(metrics["y_fit_start"], y_base, 120)
        for poly_key in ("poly_l", "poly_r"):
            xs_curve = np.polyval(metrics[poly_key], ys_curve)
            pts = np.column_stack((xs_curve * scale, ys_curve * scale))
            pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts_i], isClosed=False, color=(0, 255, 255), thickness=3, lineType=cv2.LINE_AA)

        tangent_len = max(70.0, 0.22 * out_w)
        arc_radius = max(28, int(round(0.09 * out_w)))

        # Left contact point: baseline goes right (0 deg), tangent goes (-dx_l, -1)
        xl_s = int(round(metrics["x_l"] * scale))
        v_l = np.array([-metrics["dx_l"], -1.0], dtype=np.float64)
        v_l /= np.linalg.norm(v_l)
        end_l = (int(round(xl_s + v_l[0] * tangent_len)), int(round(y_base_s + v_l[1] * tangent_len)))
        cv2.line(vis, (xl_s, y_base_s), end_l, (0, 60, 255), 3, cv2.LINE_AA)
        cv2.circle(vis, (xl_s, y_base_s), 5, (0, 255, 255), -1, cv2.LINE_AA)

        # Interior angle arc for left side (from 0 deg counter-clockwise to -left_angle in image coords)
        cv2.ellipse(
            vis,
            (xl_s, y_base_s),
            (arc_radius, arc_radius),
            0,
            -metrics["left"],
            0,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
        _draw_label_box(
            vis,
            f"L: {metrics['left']:.1f} deg",
            (max(8, xl_s - 120), max(36, y_base_s - arc_radius - 12)),
            font_scale=0.62,
            text_color=(120, 230, 255),
        )

        # Right contact point: baseline goes left (180 deg), tangent goes (-dx_r, -1)
        xr_s = int(round(metrics["x_r"] * scale))
        v_r = np.array([-metrics["dx_r"], -1.0], dtype=np.float64)
        v_r /= np.linalg.norm(v_r)
        end_r = (int(round(xr_s + v_r[0] * tangent_len)), int(round(y_base_s + v_r[1] * tangent_len)))
        cv2.line(vis, (xr_s, y_base_s), end_r, (0, 60, 255), 3, cv2.LINE_AA)
        cv2.circle(vis, (xr_s, y_base_s), 5, (0, 255, 255), -1, cv2.LINE_AA)

        # Interior angle arc for right side (from -180 deg clockwise by +right_angle in image coords)
        cv2.ellipse(
            vis,
            (xr_s, y_base_s),
            (arc_radius, arc_radius),
            0,
            -180,
            -180 + metrics["right"],
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
        _draw_label_box(
            vis,
            f"R: {metrics['right']:.1f} deg",
            (min(out_w - 150, xr_s + 12), max(36, y_base_s - arc_radius - 12)),
            font_scale=0.62,
            text_color=(120, 230, 255),
        )

        _draw_label_box(
            vis,
            f"Avg Angle: {metrics['avg']:.1f} deg  |  RMSE: {max(metrics['rmse_l'], metrics['rmse_r']):.2f} px",
            (12, 34),
            font_scale=0.65,
            text_color=(255, 255, 255),
        )
    else:
        _draw_label_box(vis, "No valid droplet fit", (12, 34), font_scale=0.65, text_color=(100, 100, 255))

    return vis


def _make_hi_res_panel(img_gray: np.ndarray, title: str, target_width: int = 720) -> np.ndarray:
    rh, rw = img_gray.shape[:2]
    scale = max(1.0, float(target_width) / float(rw))
    sz = (int(round(rw * scale)), int(round(rh * scale)))
    panel = cv2.resize(cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR), sz, interpolation=cv2.INTER_NEAREST)
    _draw_label_box(panel, title, (12, 34), font_scale=0.65, text_color=(0, 255, 255))
    return panel


def run_presentation_tuner(
    video_path: str | Path,
    output_grid_path: str | Path = "presentation_steps.png",
    output_detail_path: str | Path = "presentation_angle_detail.png",
    use_background_div: bool = True,
    bg_num_frames: int = 5,
    bg_start_frame: int = 0,
    panel_width: int = 720,
) -> None:
    """
    Interactive tuner that lets you pick a frame, set ROI/baseline, tune thresholds,
    and save high-resolution presentation images on ENTER or SPACE.
    """
    cap, _, total_frames, _, _ = load_video_metadata(video_path)
    try:
        bg_full = get_background_frame(cap, bg_num_frames, bg_start_frame) if use_background_div else None
        start_idx, chosen_frame = pick_initial_frame(cap, total_frames)
        roi, baseline_pts = select_roi_and_baseline(chosen_frame)
        rx, ry, rw, rh = roi

        bg_roi = bg_full[ry : ry + rh, rx : rx + rw] if bg_full is not None else None
        rot_matrix, y_base_init = get_leveling_transform(baseline_pts)

        win = "Presentation Tuner | a/d (-1/+1) s/f (-10/+10) | ENTER/SPACE: Save Image | q/ESC: Exit"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.createTrackbar("Frame", win, start_idx, max(1, total_frames - 1), lambda _: None)
        cv2.createTrackbar("Mode (0:Otsu 1:Bin 2:Adpt)", win, 0, 2, lambda _: None)
        cv2.createTrackbar("Invert (0:Dark 1:Bright)", win, 0, 1, lambda _: None)
        cv2.createTrackbar("Bin Thresh", win, 180, 254, lambda _: None)
        cv2.createTrackbar("Adapt Block", win, 21, 99, lambda _: None)
        cv2.createTrackbar("Adapt C", win, 7, 30, lambda _: None)
        cv2.createTrackbar("Close Kernel", win, 5, 31, lambda _: None)
        cv2.createTrackbar("Base Y (-20..+20)", win, 20, 40, lambda _: None)
        cv2.createTrackbar("Base Skip (px)", win, 2, 15, lambda _: None)
        cv2.createTrackbar("Fit %", win, 25, 60, lambda _: None)
        cv2.createTrackbar("Border Rej (0/1)", win, 1, 1, lambda _: None)

        last_loaded_idx = -1
        leveled_roi: np.ndarray | None = None
        last_params: tuple[int, ...] | None = None
        latest_grid: np.ndarray | None = None
        latest_detail: np.ndarray | None = None

        while True:
            if _window_closed(win):
                break

            cur_idx = cv2.getTrackbarPos("Frame", win)
            mode = cv2.getTrackbarPos("Mode (0:Otsu 1:Bin 2:Adpt)", win)
            invert = bool(cv2.getTrackbarPos("Invert (0:Dark 1:Bright)", win))
            t_val = cv2.getTrackbarPos("Bin Thresh", win)
            a_blk = cv2.getTrackbarPos("Adapt Block", win)
            a_c = cv2.getTrackbarPos("Adapt C", win)
            c_val = cv2.getTrackbarPos("Close Kernel", win)
            y_off = cv2.getTrackbarPos("Base Y (-20..+20)", win) - 20
            base_skip = cv2.getTrackbarPos("Base Skip (px)", win)
            f_pct = max(10, cv2.getTrackbarPos("Fit %", win))
            reject_border = bool(cv2.getTrackbarPos("Border Rej (0/1)", win))

            params = (cur_idx, mode, int(invert), t_val, a_blk, a_c, c_val, y_off, base_skip, f_pct, int(reject_border))

            if cur_idx != last_loaded_idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, cur_idx)
                ret, frm = cap.read()
                if ret:
                    gray_roi = to_grayscale(frm)[ry : ry + rh, rx : rx + rw]
                    proc_roi = divide_background(gray_roi, bg_roi) if bg_roi is not None else gray_roi
                    leveled_roi = cv2.warpAffine(
                        proc_roi, rot_matrix, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=255
                    )
                    last_loaded_idx = cur_idx

            if leveled_roi is not None and params != last_params:
                last_params = params
                y_base = int(np.clip(y_base_init + y_off, 5, rh - 2))
                raw_th, filled, contour, metrics, _, _ = analyze_single_frame(
                    leveled_roi,
                    y_base,
                    mode=mode,
                    thresh_val=t_val,
                    adapt_block=a_blk,
                    adapt_c=a_c,
                    close_size=c_val,
                    fit_pct=f_pct,
                    base_skip=base_skip,
                    invert=invert,
                    reject_border_contours=reject_border,
                )

                p1 = _make_hi_res_panel(leveled_roi, f"1. Leveled ROI (Frame {cur_idx})", target_width=panel_width)
                p2 = _make_hi_res_panel(raw_th, "2. Thresholded Mask", target_width=panel_width)
                p3 = _make_hi_res_panel(filled, "3. Filled Droplet Contour", target_width=panel_width)
                p4 = render_presentation_panel4(
                    leveled_roi, y_base, base_skip, contour, metrics, target_width=panel_width
                )

                latest_detail = p4
                latest_grid = np.vstack((np.hstack((p1, p2)), np.hstack((p3, p4))))
                cv2.imshow(win, latest_grid)

            key = cv2.waitKey(30) & 0xFF
            if key in (13, 32) and latest_grid is not None and latest_detail is not None:
                cv2.imwrite(str(output_grid_path), latest_grid)
                cv2.imwrite(str(output_detail_path), latest_detail)
                print(f"Saved 4-step presentation figure -> '{output_grid_path}'")
                print(f"Saved zoomed angle calculation   -> '{output_detail_path}'")
                break
            elif key in (ord("q"), 27):
                print("Exited without saving.")
                break
            elif key == ord("d"):
                cv2.setTrackbarPos("Frame", win, min(total_frames - 1, cur_idx + 1))
            elif key == ord("a"):
                cv2.setTrackbarPos("Frame", win, max(0, cur_idx - 1))
            elif key == ord("f"):
                cv2.setTrackbarPos("Frame", win, min(total_frames - 1, cur_idx + 10))
            elif key == ord("s"):
                cv2.setTrackbarPos("Frame", win, max(0, cur_idx - 10))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    VIDEO_PATH = Path(r"Videos droplets glycerin\Video dark vision.mp4")
    run_presentation_tuner(
        VIDEO_PATH,
        output_grid_path="presentation_steps.png",
        output_detail_path="presentation_angle_detail.png",
    )
