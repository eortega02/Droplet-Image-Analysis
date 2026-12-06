"""
Droplet contact-angle analysis pipeline:
  Stage 1: Interactive tuner to define ROI, baseline, thresholding, and fit settings.
  Stage 2: Headless batch video processing to extract per-frame contact angles to CSV.
  Stage 3: Angle-vs-time analysis and equilibrium (steady-state) angle detection.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_video_metadata(video_path: str | Path) -> tuple[cv2.VideoCapture, float, int, int, int]:
    """Opens a video with cv2.VideoCapture and returns (cap, fps, frame_count, width, height)."""
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path_str}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Loaded '{path_str}' -> {width}x{height} @ {fps:.2f} FPS ({frame_count} frames)")
    return cap, fps, frame_count, width, height


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Ensures any frame (BGR, BGRA, or 2D grayscale) is 2D single-channel uint8."""
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return frame


def get_background_frame(
    cap: cv2.VideoCapture,
    num_avg_frames: int = 5,
    start_frame: int = 0,
) -> np.ndarray:
    """Computes a median background image from N frames starting at start_frame."""
    current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    for _ in range(num_avg_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(to_grayscale(frame).astype(np.float32))

    cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
    if not frames:
        raise RuntimeError("Could not read frames to build background.")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.float32)


def divide_background(frame_gray: np.ndarray, bg_gray: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """Flat-field / background division normalized to the median background brightness."""
    frame_f = frame_gray.astype(np.float32)
    bg_f = np.maximum(bg_gray.astype(np.float32), epsilon)
    bg_median = float(np.median(bg_f))
    scale = bg_median if bg_median > 0 else 255.0
    return np.clip((frame_f / bg_f) * scale, 0, 255).astype(np.uint8)


def get_leveling_transform(baseline_pts: list[tuple[float, float]]) -> tuple[np.ndarray, int]:
    """Computes a 2D rotation matrix to level the substrate baseline horizontally."""
    (x1, y1), (x2, y2) = baseline_pts
    angle_deg = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
    mid_x, mid_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rot_matrix = cv2.getRotationMatrix2D((mid_x, mid_y), angle_deg, 1.0)
    return rot_matrix, int(round(mid_y))


def _window_closed(win_name: str) -> bool:
    """Returns True if an OpenCV window has been closed by the user (e.g., via the X button)."""
    try:
        return cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def pick_initial_frame(cap: cv2.VideoCapture, total_frames: int) -> tuple[int, np.ndarray]:
    """Scrubbable window to pick a reference frame where the droplet is visible."""
    win = "Step 1: Scrub to droplet frame | a/d (-1/+1) | s/f (-10/+10) | SPACE/ENTER: Confirm"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    state: dict[str, Any] = {"idx": 0, "frame": None}

    def load_and_show(val: int) -> None:
        val = int(np.clip(val, 0, max(0, total_frames - 1)))
        state["idx"] = val
        cap.set(cv2.CAP_PROP_POS_FRAMES, val)
        ret, frm = cap.read()
        if ret:
            state["frame"] = to_grayscale(frm)
            vis = cv2.cvtColor(state["frame"], cv2.COLOR_GRAY2BGR)
            cv2.putText(
                vis,
                f"Frame: {val}/{total_frames - 1}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, vis)

    cv2.createTrackbar("Frame", win, 0, max(1, total_frames - 1), load_and_show)
    load_and_show(0)

    while True:
        key = cv2.waitKey(30) & 0xFF
        if _window_closed(win):
            raise RuntimeError("Frame selection cancelled (window closed).")
        if key in (13, 32):  # ENTER or SPACE
            break
        if key in (ord("q"), 27):
            cv2.destroyWindow(win)
            raise RuntimeError("Frame selection cancelled by user.")
        cur = state["idx"]
        if key == ord("d"):
            cv2.setTrackbarPos("Frame", win, min(total_frames - 1, cur + 1))
        elif key == ord("a"):
            cv2.setTrackbarPos("Frame", win, max(0, cur - 1))
        elif key == ord("f"):
            cv2.setTrackbarPos("Frame", win, min(total_frames - 1, cur + 10))
        elif key == ord("s"):
            cv2.setTrackbarPos("Frame", win, max(0, cur - 10))

    cv2.destroyWindow(win)
    if state["frame"] is None:
        raise RuntimeError("Failed to read selected frame.")
    return state["idx"], state["frame"]


def select_roi_and_baseline(frame_gray: np.ndarray) -> tuple[tuple[int, int, int, int], list[tuple[float, float]]]:
    """Lets the user drag an ROI box and click 2 points (left -> right) along the substrate."""
    roi_win = "Step 2: Drag ROI around droplet (leave margin), press ENTER/SPACE"
    roi = cv2.selectROI(roi_win, frame_gray, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(roi_win)
    x, y, w, h = [int(v) for v in roi]
    if w <= 0 or h <= 0:
        raise ValueError("Invalid ROI selected.")

    roi_crop = frame_gray[y : y + h, x : x + w]
    scale = max(1.0, 500.0 / max(w, h))
    disp_base = cv2.resize(
        cv2.cvtColor(roi_crop, cv2.COLOR_GRAY2BGR),
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_NEAREST,
    )
    disp = disp_base.copy()

    pts: list[tuple[float, float]] = []
    win = "Step 3: Click 2 points on substrate (Left -> Right), then press ANY key (r to reset)"

    def on_mouse(event: int, cx: int, cy: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((cx / scale, cy / scale))
            cv2.circle(disp, (cx, cy), 4, (0, 255, 0), -1)
            if len(pts) == 2:
                p1 = (int(pts[0][0] * scale), int(pts[0][1] * scale))
                p2 = (int(pts[1][0] * scale), int(pts[1][1] * scale))
                cv2.line(disp, p1, p2, (0, 255, 0), 1)
            cv2.imshow(win, disp)

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, disp)

    while True:
        key = cv2.waitKey(30) & 0xFF
        if _window_closed(win):
            raise RuntimeError("Baseline selection cancelled (window closed).")
        if key == ord("r"):
            pts.clear()
            disp[:] = disp_base
            cv2.imshow(win, disp)
        elif key != 255 and len(pts) == 2:
            break
        elif key in (ord("q"), 27):
            cv2.destroyWindow(win)
            raise RuntimeError("Baseline selection cancelled by user.")

    cv2.destroyWindow(win)
    pts.sort(key=lambda p: p[0])
    return (x, y, w, h), pts


def _fit_edge_poly(
    y_arr: np.ndarray,
    x_arr: np.ndarray,
    robust_refit: bool = True,
) -> tuple[np.ndarray, float]:
    """Fits x(y) = a*y^2 + b*y + c with optional 1-step outlier rejection; returns (poly, rmse)."""
    poly = np.polyfit(y_arr, x_arr, 2)
    residuals = np.abs(x_arr - np.polyval(poly, y_arr))

    if robust_refit and len(y_arr) >= 10:
        med_res = float(np.median(residuals))
        thresh = max(1.5, 2.5 * med_res)
        inliers = residuals <= thresh
        if int(np.sum(inliers)) >= 6 and not np.all(inliers):
            poly = np.polyfit(y_arr[inliers], x_arr[inliers], 2)
            residuals = np.abs(x_arr[inliers] - np.polyval(poly, y_arr[inliers]))

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    return poly, rmse


def analyze_single_frame(
    leveled_roi: np.ndarray,
    y_base: int,
    mode: int = 2,
    thresh_val: int = 180,
    adapt_block: int = 21,
    adapt_c: int = 7,
    close_size: int = 5,
    fit_pct: int = 25,
    base_skip: int = 2,
    invert: bool = False,
    reject_border_contours: bool = True,
    robust_refit: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any] | None, Any, str]:
    """
    Segments the droplet in a leveled ROI and fits 2nd-order polynomials x(y)
    to the left and right edges, skipping `base_skip` rows above `y_base` to avoid
    triple-line bumps/dips, then extrapolating to `y_base`.
    """
    blurred = cv2.GaussianBlur(leveled_roi, (5, 5), 0)
    thresh_type = cv2.THRESH_BINARY if invert else cv2.THRESH_BINARY_INV

    if mode == 0:
        otsu_val, raw_thresh = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)
        used_thresh: Any = int(round(otsu_val))
        thresh_label = f"Otsu({used_thresh})"
    elif mode == 1:
        _, raw_thresh = cv2.threshold(blurred, thresh_val, 255, thresh_type)
        used_thresh = int(thresh_val)
        thresh_label = f"Bin({used_thresh})"
    else:
        blk = max(3, int(adapt_block) | 1)
        raw_thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, blk, int(adapt_c)
        )
        used_thresh = f"blk={blk},C={int(adapt_c)}"
        thresh_label = f"Adpt({blk},{int(adapt_c)})"

    masked = raw_thresh.copy()
    masked[y_base:, :] = 0

    k = max(1, int(close_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(masked, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return raw_thresh, closed, None, None, used_thresh, f"No contour | {thresh_label}"

    h, w = closed.shape
    if reject_border_contours:
        valid_contours = [
            cnt
            for cnt in contours
            if (rect := cv2.boundingRect(cnt))[0] > 0
            and rect[1] > 0
            and (rect[0] + rect[2]) < w
        ]
    else:
        valid_contours = list(contours)

    if not valid_contours:
        return raw_thresh, closed, None, None, used_thresh, f"Border rejected | {thresh_label}"

    largest = max(valid_contours, key=cv2.contourArea)
    filled = np.zeros_like(closed)
    cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)

    ys = np.where(filled > 0)[0]
    if len(ys) == 0:
        return raw_thresh, filled, largest, None, used_thresh, f"Empty mask | {thresh_label}"

    y_top, y_bottom = int(ys.min()), int(ys.max())
    height_px = y_base - y_top
    if height_px < 10:
        return raw_thresh, filled, largest, None, used_thresh, f"Too short ({height_px}px) | {thresh_label}"
    if (y_base - y_bottom) > 10:
        return raw_thresh, filled, largest, None, used_thresh, f"Above base ({y_base - y_bottom}px) | {thresh_label}"

    fit_rows = max(6, int(height_px * (fit_pct / 100.0)))
    y_end = max(y_top + 6, y_base - max(0, int(base_skip)))
    y_start = max(y_top, y_end - fit_rows)

    if y_end - y_start < 5:
        return raw_thresh, filled, largest, None, used_thresh, f"Few rows | {thresh_label}"

    # Vectorized left/right edge extraction across [y_start, y_end)
    slice_mask = filled[y_start:y_end, :] > 0
    has_fg = slice_mask.any(axis=1)
    if int(np.sum(has_fg)) < 5:
        return raw_thresh, filled, largest, None, used_thresh, f"Few rows ({int(np.sum(has_fg))}) | {thresh_label}"

    fg_rows = slice_mask[has_fg]
    x_left_all = np.argmax(fg_rows, axis=1)
    x_right_all = (w - 1) - np.argmax(fg_rows[:, ::-1], axis=1)
    wide_enough = x_right_all > x_left_all

    y_arr = (np.arange(y_start, y_end)[has_fg][wide_enough]).astype(np.float64)
    xl_arr = x_left_all[wide_enough].astype(np.float64)
    xr_arr = x_right_all[wide_enough].astype(np.float64)

    if len(y_arr) < 5:
        return raw_thresh, filled, largest, None, used_thresh, f"Few rows ({len(y_arr)}) | {thresh_label}"

    poly_l, rmse_l = _fit_edge_poly(y_arr, xl_arr, robust_refit=robust_refit)
    poly_r, rmse_r = _fit_edge_poly(y_arr, xr_arr, robust_refit=robust_refit)

    x_l_base = float(np.polyval(poly_l, y_base))
    x_r_base = float(np.polyval(poly_r, y_base))
    dx_dy_l = float(2.0 * poly_l[0] * y_base + poly_l[1])
    dx_dy_r = float(2.0 * poly_r[0] * y_base + poly_r[1])

    left_angle = float(np.degrees(np.arctan2(1.0, -dx_dy_l)))
    right_angle = float(np.degrees(np.arctan2(1.0, dx_dy_r)))
    avg_angle = 0.5 * (left_angle + right_angle)

    metrics = {
        "left": left_angle,
        "right": right_angle,
        "avg": avg_angle,
        "base_width_px": x_r_base - x_l_base,
        "height_px": height_px,
        "x_l": x_l_base,
        "x_r": x_r_base,
        "dx_l": dx_dy_l,
        "dx_r": dx_dy_r,
        "poly_l": poly_l,
        "poly_r": poly_r,
        "y_fit_start": int(y_start),
        "y_fit_end": int(y_end),
        "rmse_l": rmse_l,
        "rmse_r": rmse_r,
    }
    status = f"L:{left_angle:.1f} R:{right_angle:.1f} Avg:{avg_angle:.1f} | RMSE:{max(rmse_l, rmse_r):.2f}"
    return raw_thresh, filled, largest, metrics, used_thresh, status


def _draw_overlay(
    leveled_roi: np.ndarray,
    y_base: int,
    base_skip: int,
    contour: np.ndarray | None,
    metrics: dict[str, Any] | None,
) -> np.ndarray:
    """Draws baseline, skipped base-artifact zone, contour, fitted curves, and tangent lines."""
    rw = leveled_roi.shape[1]
    overlay = cv2.cvtColor(leveled_roi, cv2.COLOR_GRAY2BGR)
    cv2.line(overlay, (0, y_base), (rw - 1, y_base), (255, 150, 0), 1)

    if base_skip > 0 and y_base - base_skip > 0:
        y_skip = y_base - base_skip
        cv2.line(overlay, (0, y_skip), (rw - 1, y_skip), (180, 120, 40), 1)

    if contour is not None:
        cv2.drawContours(overlay, [contour], -1, (0, 255, 0), 1)

    if metrics is not None:
        ys_curve = np.arange(metrics["y_fit_start"], y_base + 1, dtype=np.float64)
        for poly_key in ("poly_l", "poly_r"):
            xs_curve = np.polyval(metrics[poly_key], ys_curve)
            pts = np.column_stack((np.round(xs_curve), ys_curve)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(overlay, [pts], isClosed=False, color=(0, 255, 255), thickness=1)

        for x0, dx in [(metrics["x_l"], metrics["dx_l"]), (metrics["x_r"], metrics["dx_r"])]:
            v = np.array([-dx, -1.0])
            v = v / np.linalg.norm(v) * 35.0
            cv2.line(
                overlay,
                (int(round(x0)), y_base),
                (int(round(x0 + v[0])), int(round(y_base + v[1]))),
                (0, 0, 255),
                2,
            )

    return overlay


def _label_panel(img_bgr: np.ndarray, title: str, color: tuple[int, int, int] = (0, 255, 255)) -> np.ndarray:
    out = img_bgr.copy()
    cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)
    return out


def tune_settings(
    video_path: str | Path,
    use_background_div: bool = True,
    bg_num_frames: int = 5,
    bg_start_frame: int = 0,
    reject_border_contours: bool = True,
) -> dict[str, Any]:
    """
    Stage 1: Interactive tuner to pick ROI, baseline, and thresholding/fit settings.
    Scrub through frames to verify settings across the video, then press ENTER or SPACE
    to confirm and return a single configuration dictionary for Stage 2.
    """
    cap, fps, total_frames, _, _ = load_video_metadata(video_path)
    try:
        bg_full = get_background_frame(cap, bg_num_frames, bg_start_frame) if use_background_div else None
        start_idx, chosen_frame = pick_initial_frame(cap, total_frames)
        roi, baseline_pts = select_roi_and_baseline(chosen_frame)
        rx, ry, rw, rh = roi

        bg_roi = bg_full[ry : ry + rh, rx : rx + rw] if bg_full is not None else None
        rot_matrix, y_base_init = get_leveling_transform(baseline_pts)

        win = "Stage 1 Tuner | a/d (-1/+1) s/f (-10/+10) | ENTER/SPACE: Confirm | q/ESC: Cancel"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.createTrackbar("Frame", win, start_idx, max(1, total_frames - 1), lambda _: None)
        cv2.createTrackbar("Mode (0:Otsu 1:Bin 2:Adpt)", win, 2, 2, lambda _: None)
        cv2.createTrackbar("Invert (0:Dark 1:Bright)", win, 0, 1, lambda _: None)
        cv2.createTrackbar("Bin Thresh", win, 180, 254, lambda _: None)
        cv2.createTrackbar("Adapt Block", win, 21, 99, lambda _: None)
        cv2.createTrackbar("Adapt C", win, 7, 30, lambda _: None)
        cv2.createTrackbar("Close Kernel", win, 5, 31, lambda _: None)
        cv2.createTrackbar("Base Y (-20..+20)", win, 20, 40, lambda _: None)
        cv2.createTrackbar("Base Skip (px)", win, 2, 15, lambda _: None)
        cv2.createTrackbar("Fit %", win, 25, 60, lambda _: None)
        cv2.createTrackbar("Border Rej (0/1)", win, int(reject_border_contours), 1, lambda _: None)

        last_loaded_idx = -1
        leveled_roi: np.ndarray | None = None
        last_params: tuple[int, ...] | None = None
        confirmed_config: dict[str, Any] | None = None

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
                raw_th, filled, contour, metrics, _, status = analyze_single_frame(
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

                overlay = _draw_overlay(leveled_roi, y_base, base_skip, contour, metrics)
                scale = max(1.0, 350.0 / max(rw, rh))
                sz = (int(rw * scale), int(rh * scale))

                p1 = _label_panel(
                    cv2.resize(cv2.cvtColor(leveled_roi, cv2.COLOR_GRAY2BGR), sz, interpolation=cv2.INTER_NEAREST),
                    f"1. Frame {cur_idx}/{total_frames - 1}",
                )
                p2 = _label_panel(
                    cv2.resize(cv2.cvtColor(raw_th, cv2.COLOR_GRAY2BGR), sz, interpolation=cv2.INTER_NEAREST),
                    "2. Raw Threshold",
                )
                p3 = _label_panel(
                    cv2.resize(cv2.cvtColor(filled, cv2.COLOR_GRAY2BGR), sz, interpolation=cv2.INTER_NEAREST),
                    "3. Filled Mask",
                )
                p4 = _label_panel(cv2.resize(overlay, sz, interpolation=cv2.INTER_NEAREST), status)

                grid = np.vstack((np.hstack((p1, p2)), np.hstack((p3, p4))))
                cv2.imshow(win, grid)

            key = cv2.waitKey(30) & 0xFF
            if key in (13, 32):  # ENTER or SPACE -> confirm settings
                y_base = int(np.clip(y_base_init + y_off, 5, rh - 2))
                confirmed_config = {
                    "video_path": str(video_path),
                    "fps": fps,
                    "total_frames": total_frames,
                    "roi": (rx, ry, rw, rh),
                    "baseline_pts": baseline_pts,
                    "y_base": y_base,
                    "use_background_div": use_background_div,
                    "bg_num_frames": bg_num_frames,
                    "bg_start_frame": bg_start_frame,
                    "mode": mode,
                    "invert": invert,
                    "thresh_val": t_val,
                    "adapt_block": a_blk,
                    "adapt_c": a_c,
                    "close_size": c_val,
                    "base_skip": base_skip,
                    "fit_pct": f_pct,
                    "reject_border_contours": reject_border,
                }
                break
            elif key in (ord("q"), 27):
                break
            elif key == ord("d"):
                cv2.setTrackbarPos("Frame", win, min(total_frames - 1, cur_idx + 1))
            elif key == ord("a"):
                cv2.setTrackbarPos("Frame", win, max(0, cur_idx - 1))
            elif key == ord("f"):
                cv2.setTrackbarPos("Frame", win, min(total_frames - 1, cur_idx + 10))
            elif key == ord("s"):
                cv2.setTrackbarPos("Frame", win, max(0, cur_idx - 10))

        cv2.destroyAllWindows()
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if confirmed_config is None:
        raise RuntimeError("Tuning cancelled before confirming settings.")
    print("Confirmed Stage 1 settings:", {k: v for k, v in confirmed_config.items() if k != "baseline_pts"})
    return confirmed_config


def process_video(
    video_path: str | Path,
    config: dict[str, Any],
    output_csv: str | Path = "droplet_angles.csv",
    frame_step: int = 1,
    fps_override: float | None = None,
) -> list[dict[str, Any]]:
    """
    Stage 2: Processes the video headless using the Stage 1 `config`,
    saves per-frame contact angles and fit quality to `output_csv`, and returns the records.
    If `fps_override` is provided (e.g. 120.0 for slow-motion video tagged as 30 FPS),
    it is used instead of the container FPS to compute `time_s`.
    """
    cap, fps_meta, total_frames, _, _ = load_video_metadata(video_path)
    fps = float(fps_override) if fps_override is not None else fps_meta
    if fps_override is not None:
        config["fps_override"] = fps
        print(f"Using FPS override: {fps:.2f} FPS (metadata was {fps_meta:.2f} FPS)")
    rx, ry, rw, rh = config["roi"]
    rot_matrix, _ = get_leveling_transform(config["baseline_pts"])
    y_base = int(config["y_base"])

    bg_roi: np.ndarray | None = None
    if config.get("use_background_div", True):
        bg_full = get_background_frame(
            cap,
            num_avg_frames=int(config.get("bg_num_frames", 5)),
            start_frame=int(config.get("bg_start_frame", 0)),
        )
        bg_roi = bg_full[ry : ry + rh, rx : rx + rw]

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    records: list[dict[str, Any]] = []
    frame_idx = 0

    try:
        with open(output_csv, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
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
            ])

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_step == 0:
                    gray_roi = to_grayscale(frame)[ry : ry + rh, rx : rx + rw]
                    proc_roi = divide_background(gray_roi, bg_roi) if bg_roi is not None else gray_roi
                    leveled_roi = cv2.warpAffine(
                        proc_roi, rot_matrix, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=255
                    )

                    _, _, _, metrics, _, status = analyze_single_frame(
                        leveled_roi,
                        y_base,
                        mode=int(config["mode"]),
                        thresh_val=int(config["thresh_val"]),
                        adapt_block=int(config["adapt_block"]),
                        adapt_c=int(config["adapt_c"]),
                        close_size=int(config["close_size"]),
                        fit_pct=int(config["fit_pct"]),
                        base_skip=int(config["base_skip"]),
                        invert=bool(config.get("invert", False)),
                        reject_border_contours=bool(config.get("reject_border_contours", True)),
                    )

                    time_s = frame_idx / fps if fps > 0 else float(frame_idx)
                    if metrics is not None:
                        row = {
                            "frame": frame_idx,
                            "time_s": time_s,
                            "left_angle_deg": metrics["left"],
                            "right_angle_deg": metrics["right"],
                            "avg_angle_deg": metrics["avg"],
                            "base_width_px": metrics["base_width_px"],
                            "height_px": metrics["height_px"],
                            "fit_rmse_l": metrics["rmse_l"],
                            "fit_rmse_r": metrics["rmse_r"],
                            "status": "ok",
                        }
                        writer.writerow([
                            frame_idx,
                            f"{time_s:.4f}",
                            f"{metrics['left']:.2f}",
                            f"{metrics['right']:.2f}",
                            f"{metrics['avg']:.2f}",
                            f"{metrics['base_width_px']:.2f}",
                            metrics["height_px"],
                            f"{metrics['rmse_l']:.3f}",
                            f"{metrics['rmse_r']:.3f}",
                            "ok",
                        ])
                    else:
                        row = {
                            "frame": frame_idx,
                            "time_s": time_s,
                            "left_angle_deg": np.nan,
                            "right_angle_deg": np.nan,
                            "avg_angle_deg": np.nan,
                            "base_width_px": np.nan,
                            "height_px": np.nan,
                            "fit_rmse_l": np.nan,
                            "fit_rmse_r": np.nan,
                            "status": status,
                        }
                        writer.writerow([frame_idx, f"{time_s:.4f}", "", "", "", "", "", "", "", status])
                    records.append(row)

                frame_idx += 1
    finally:
        cap.release()

    valid_count = sum(1 for r in records if r["status"] == "ok")
    print(f"Processed {len(records)} sampled frames ({valid_count} valid) -> saved to '{output_csv}'.")
    return records


def load_angles_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Loads Stage 2 CSV back into a list of record dicts."""
    records: list[dict[str, Any]] = []
    with open(csv_path, mode="r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            def _flt(val: str) -> float:
                return float(val) if val not in ("", None) else float("nan")

            records.append({
                "frame": int(row["frame"]),
                "time_s": float(row["time_s"]),
                "left_angle_deg": _flt(row["left_angle_deg"]),
                "right_angle_deg": _flt(row["right_angle_deg"]),
                "avg_angle_deg": _flt(row["avg_angle_deg"]),
                "base_width_px": _flt(row["base_width_px"]),
                "height_px": _flt(row["height_px"]),
                "fit_rmse_l": _flt(row["fit_rmse_l"]),
                "fit_rmse_r": _flt(row["fit_rmse_r"]),
                "status": row["status"],
            })
    return records


def _rolling_median(arr: np.ndarray, window: int) -> np.ndarray:
    """Applies a centered rolling median filter to a 1D array."""
    if window <= 1 or len(arr) < 3:
        return arr.copy()
    half = window // 2
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - half)
        hi = min(len(arr), i + half + 1)
        out[i] = np.nanmedian(arr[lo:hi])
    return out


def analyze_equilibrium_angle(
    records: list[dict[str, Any]],
    max_rmse: float = 2.5,
    smooth_window: int = 7,
    eq_window_sec: float = 0.4,
    max_slope_deg_per_s: float = 0.5,
    max_std_deg: float = 1.0,
) -> dict[str, Any]:
    """
    Stage 3: Filters valid frames, smooths angle vs. time, and detects the earliest
    time t_eq where the contact angle stabilizes (low slope and low std).
    """
    valid = [
        r for r in records
        if np.isfinite(r["avg_angle_deg"])
        and max(r["fit_rmse_l"], r["fit_rmse_r"]) <= max_rmse
    ]
    if len(valid) < 5:
        raise ValueError(f"Not enough valid frames ({len(valid)}) to analyze equilibrium angle.")

    times = np.array([r["time_s"] for r in valid], dtype=np.float64)
    left = np.array([r["left_angle_deg"] for r in valid], dtype=np.float64)
    right = np.array([r["right_angle_deg"] for r in valid], dtype=np.float64)
    avg = np.array([r["avg_angle_deg"] for r in valid], dtype=np.float64)
    smooth = _rolling_median(avg, smooth_window)

    t_eq: float | None = None
    eq_idx: int | None = None
    converged = False

    for i in range(len(times)):
        t_end = times[i] + eq_window_sec
        if t_end > times[-1]:
            break
        mask = (times >= times[i]) & (times <= t_end)
        if int(np.sum(mask)) < 4:
            continue
        t_win = times[mask] - times[i]
        y_win = smooth[mask]
        slope = float(np.polyfit(t_win, y_win, 1)[0])
        std = float(np.std(y_win))
        if abs(slope) <= max_slope_deg_per_s and std <= max_std_deg:
            t_eq = float(times[i])
            eq_idx = i
            converged = True
            break

    if eq_idx is None:
        # Fall back to the final eq_window_sec window if criteria were never strictly met
        t_eq = float(max(times[0], times[-1] - eq_window_sec))
        eq_idx = int(np.searchsorted(times, t_eq))

    eq_values = smooth[eq_idx:]
    eq_mean = float(np.mean(eq_values))
    eq_std = float(np.std(eq_values))

    return {
        "times": times,
        "left": left,
        "right": right,
        "avg": avg,
        "smooth": smooth,
        "t_eq": t_eq,
        "eq_angle_mean": eq_mean,
        "eq_angle_std": eq_std,
        "converged": converged,
        "n_valid": len(valid),
    }


def plot_angle_vs_time(
    records: list[dict[str, Any]],
    eq_summary: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Plots Left, Right, and Smoothed Average contact angle vs. time with equilibrium band."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for Stage 3 plotting. Install it with: pip install matplotlib"
        ) from exc

    if eq_summary is None:
        eq_summary = analyze_equilibrium_angle(records)

    times = eq_summary["times"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, eq_summary["left"], alpha=0.35, linewidth=1.0, label="Left angle")
    ax.plot(times, eq_summary["right"], alpha=0.35, linewidth=1.0, label="Right angle")
    ax.plot(times, eq_summary["avg"], alpha=0.45, linewidth=1.0, color="gray", label="Avg (raw)")
    ax.plot(times, eq_summary["smooth"], linewidth=2.0, color="tab:blue", label="Avg (smoothed)")

    t_eq = eq_summary["t_eq"]
    eq_mean = eq_summary["eq_angle_mean"]
    eq_std = eq_summary["eq_angle_std"]
    status_tag = "equilibrium" if eq_summary["converged"] else "final window (unconverged)"

    ax.axvline(t_eq, color="tab:red", linestyle="--", linewidth=1.5, label=f"t_eq = {t_eq:.2f} s")
    ax.axhspan(
        eq_mean - eq_std,
        eq_mean + eq_std,
        color="tab:green",
        alpha=0.18,
        label=f"Eq angle ({status_tag}): {eq_mean:.2f} ± {eq_std:.2f}°",
    )
    ax.axhline(eq_mean, color="tab:green", linestyle="-", linewidth=1.2)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Contact Angle (deg)")
    ax.set_title("Droplet Contact Angle vs. Time")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        print(f"Saved plot to '{save_path}'.")
    plt.show()



def validate_results(
    records: list[dict[str, Any]],
    max_rmse: float = 2.5,
    max_lr_diff_deg: float = 15.0,
    max_frame_jump_deg: float = 15.0,
    min_angle_deg: float = 5.0,
    max_angle_deg: float = 175.0,
    max_area_dev_frac: float = 0.35,
    min_valid_ratio_warn: float = 0.80,
    min_valid_ratio_fail: float = 0.50,
    max_asym_frac_warn: float = 0.20,
    max_lr_bias_warn: float = 8.0,
    max_eq_std_warn: float = 2.0,
    eq_kwargs: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Stage 4 (Validation): Checks per-frame geometric/temporal sanity and whole-video
    stability, flags warnings or failures, and returns a cleaned `clean_records` list
    for before-vs-after comparison.
    """
    ok_indices = [
        i for i, r in enumerate(records)
        if r.get("status") == "ok" and np.isfinite(r.get("avg_angle_deg", np.nan))
    ]

    failures: list[str] = []
    warnings: list[str] = []

    if len(ok_indices) < 5:
        failures.append(f"Only {len(ok_indices)} valid frames detected (need at least 5).")
        report = {
            "overall_status": "INVALID",
            "failures": failures,
            "warnings": warnings,
            "stats": {
                "total_frames": len(records),
                "post_impact_frames": 0,
                "raw_ok_frames": len(ok_indices),
                "clean_frames": 0,
                "rejected_frames": len(ok_indices),
                "valid_ratio": 0.0,
            },
            "clean_records": [],
            "eq_clean": None,
        }
        if verbose:
            _print_validation_report(report)
        return report

    first_ok_idx = ok_indices[0]
    post_impact = records[first_ok_idx:]

    # Median area proxy (base_width_px * height_px) across ok frames for gross-artifact detection
    areas = np.array(
        [records[i]["base_width_px"] * records[i]["height_px"] for i in ok_indices],
        dtype=np.float64,
    )
    med_area = float(np.median(areas)) if len(areas) > 0 else 0.0

    clean_records: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {
        "rmse": 0,
        "range": 0,
        "asymmetry": 0,
        "jump": 0,
        "area": 0,
    }
    lr_diffs: list[float] = []
    signed_lr_diffs: list[float] = []
    prev_clean_avg: float | None = None

    for r in post_impact:
        if r.get("status") != "ok" or not np.isfinite(r.get("avg_angle_deg", np.nan)):
            continue

        left_a = float(r["left_angle_deg"])
        right_a = float(r["right_angle_deg"])
        avg_a = float(r["avg_angle_deg"])
        rmse = max(float(r["fit_rmse_l"]), float(r["fit_rmse_r"]))
        lr_diff = abs(left_a - right_a)
        lr_diffs.append(lr_diff)
        signed_lr_diffs.append(left_a - right_a)

        reasons: list[str] = []
        if rmse > max_rmse:
            reasons.append("rmse")
        if not (min_angle_deg <= left_a <= max_angle_deg and min_angle_deg <= right_a <= max_angle_deg):
            reasons.append("range")
        if lr_diff > max_lr_diff_deg:
            reasons.append("asymmetry")
        if prev_clean_avg is not None and abs(avg_a - prev_clean_avg) > max_frame_jump_deg:
            reasons.append("jump")
        if med_area > 0:
            area = float(r["base_width_px"]) * float(r["height_px"])
            if abs(area - med_area) / med_area > max_area_dev_frac:
                reasons.append("area")

        if reasons:
            for key in reasons:
                rejection_counts[key] += 1
        else:
            clean_records.append(r)
            prev_clean_avg = avg_a

    n_post = len(post_impact)
    n_raw_ok = len(ok_indices)
    n_clean = len(clean_records)
    valid_ratio = n_clean / n_post if n_post > 0 else 0.0

    # Whole-video checks
    if valid_ratio < min_valid_ratio_fail:
        failures.append(
            f"Only {valid_ratio:.0%} ({n_clean}/{n_post}) post-impact frames passed validation "
            f"(threshold < {min_valid_ratio_fail:.0%}). Threshold or ROI settings are likely inadequate."
        )
    elif valid_ratio < min_valid_ratio_warn:
        warnings.append(
            f"Moderate valid-frame ratio: {valid_ratio:.0%} ({n_clean}/{n_post}) post-impact frames passed."
        )

    asym_frac = float(np.mean(np.array(lr_diffs) > max_lr_diff_deg)) if lr_diffs else 0.0
    if asym_frac > max_asym_frac_warn:
        warnings.append(
            f"{asym_frac:.0%} of detected frames have L/R asymmetry > {max_lr_diff_deg:.1f} deg "
            "(check lighting uniformity or baseline tilt)."
        )

    mean_lr_bias = float(np.mean(signed_lr_diffs)) if signed_lr_diffs else 0.0
    if abs(mean_lr_bias) > max_lr_bias_warn:
        warnings.append(
            f"Persistent L/R bias of {mean_lr_bias:+.2f} deg across the video "
            "(substrate baseline may be tilted)."
        )

    eq_clean: dict[str, Any] | None = None
    if n_clean >= 5:
        try:
            eq_clean = analyze_equilibrium_angle(clean_records, max_rmse=max_rmse, **(eq_kwargs or {}))
            if not eq_clean["converged"]:
                warnings.append(
                    "Contact angle did not reach steady-state convergence before the end of the video."
                )
            if eq_clean["eq_angle_std"] > max_eq_std_warn:
                warnings.append(
                    f"High steady-state variance (std = {eq_clean['eq_angle_std']:.2f} deg > "
                    f"{max_eq_std_warn:.2f} deg); edge detection may be noisy."
                )
        except ValueError as exc:
            failures.append(f"Equilibrium analysis failed after filtering: {exc}")
    else:
        failures.append(f"Too few clean frames ({n_clean}) remain after validation.")

    overall_status = "INVALID" if failures else ("WARNING" if warnings else "VALID")

    report = {
        "overall_status": overall_status,
        "failures": failures,
        "warnings": warnings,
        "stats": {
            "total_frames": len(records),
            "post_impact_frames": n_post,
            "raw_ok_frames": n_raw_ok,
            "clean_frames": n_clean,
            "rejected_frames": n_raw_ok - n_clean,
            "valid_ratio": valid_ratio,
            "asym_frac": asym_frac,
            "mean_lr_bias_deg": mean_lr_bias,
            "rejection_counts": rejection_counts,
        },
        "clean_records": clean_records,
        "eq_clean": eq_clean,
    }
    if verbose:
        _print_validation_report(report)
    return report


def _print_validation_report(report: dict[str, Any]) -> None:
    st = report["stats"]
    print(f"=== Validation Status: [{report['overall_status']}] ===")
    print(
        f"Frames: {st['clean_frames']}/{st['post_impact_frames']} post-impact valid "
        f"({st['valid_ratio']:.1%}), {st['rejected_frames']} rejected from {st['raw_ok_frames']} raw detections"
    )
    if st.get("rejection_counts"):
        nonzero = {k: v for k, v in st["rejection_counts"].items() if v > 0}
        if nonzero:
            print(f"Rejection breakdown: {nonzero}")
    for msg in report["failures"]:
        print(f"  [FAIL] {msg}")
    for msg in report["warnings"]:
        print(f"  [WARN] {msg}")
    if not report["failures"] and not report["warnings"]:
        print("  [OK] All geometric, symmetry, and stability checks passed.")


def plot_validation_comparison(
    raw_records: list[dict[str, Any]],
    validation_report: dict[str, Any],
    eq_raw: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Plots Before vs. After validation side-by-side to show removed outliers and updated equilibrium angle."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting. Install it with: pip install matplotlib"
        ) from exc

    clean_records = validation_report["clean_records"]
    eq_clean = validation_report["eq_clean"]

    raw_ok = [r for r in raw_records if np.isfinite(r.get("avg_angle_deg", np.nan))]
    raw_t = np.array([r["time_s"] for r in raw_ok], dtype=np.float64)
    raw_a = np.array([r["avg_angle_deg"] for r in raw_ok], dtype=np.float64)

    clean_frames_set = {r["frame"] for r in clean_records}
    rej_ok = [r for r in raw_ok if r["frame"] not in clean_frames_set]
    rej_t = np.array([r["time_s"] for r in rej_ok], dtype=np.float64)
    rej_a = np.array([r["avg_angle_deg"] for r in rej_ok], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    # Left: Before validation
    ax1.plot(raw_t, raw_a, color="gray", alpha=0.55, linewidth=1.0, label="Raw avg")
    if len(rej_t) > 0:
        ax1.scatter(rej_t, rej_a, color="tab:red", s=22, zorder=4, label=f"Flagged ({len(rej_t)})")
    if eq_raw is not None:
        ax1.plot(eq_raw["times"], eq_raw["smooth"], color="tab:blue", linewidth=1.8, label="Smoothed")
        ax1.axhline(
            eq_raw["eq_angle_mean"],
            color="tab:green",
            linestyle="--",
            label=f"Before: {eq_raw['eq_angle_mean']:.2f} ± {eq_raw['eq_angle_std']:.2f}°",
        )
    ax1.set_title("Before Validation (Raw)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Contact Angle (deg)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    # Right: After validation
    if eq_clean is not None:
        ax2.plot(eq_clean["times"], eq_clean["avg"], color="gray", alpha=0.45, linewidth=1.0, label="Validated raw")
        ax2.plot(eq_clean["times"], eq_clean["smooth"], color="tab:blue", linewidth=2.0, label="Validated smoothed")
        ax2.axvline(eq_clean["t_eq"], color="tab:red", linestyle="--", linewidth=1.3, label=f"t_eq = {eq_clean['t_eq']:.2f} s")
        ax2.axhspan(
            eq_clean["eq_angle_mean"] - eq_clean["eq_angle_std"],
            eq_clean["eq_angle_mean"] + eq_clean["eq_angle_std"],
            color="tab:green",
            alpha=0.18,
            label=f"After: {eq_clean['eq_angle_mean']:.2f} ± {eq_clean['eq_angle_std']:.2f}°",
        )
        ax2.axhline(eq_clean["eq_angle_mean"], color="tab:green", linewidth=1.2)
    ax2.set_title(f"After Validation [{validation_report['overall_status']}]")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        print(f"Saved validation comparison plot to '{save_path}'.")
    plt.show()



def prepare_run_paths(
    run_name: str | None = None,
    base_dir: str | Path = "results",
) -> dict[str, Path]:
    """
    Creates a dedicated output folder `results/<run_name>/` for a run package
    containing the CSV, graphs, and validation+settings JSON.
    If `run_name` is None or empty, generates a timestamped name.
    """
    from datetime import datetime

    clean_name = (run_name or "").strip()
    if not clean_name:
        clean_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")

    run_dir = Path(base_dir) / clean_name
    run_dir.mkdir(parents=True, exist_ok=True)

    return {
        "run_name": Path(clean_name),  # kept as Path or str; use .name if needed
        "run_dir": run_dir,
        "csv": run_dir / f"{clean_name}_angles.csv",
        "plot": run_dir / f"{clean_name}_angle_vs_time.png",
        "comparison_plot": run_dir / f"{clean_name}_validation_comparison.png",
        "report_json": run_dir / f"{clean_name}_report.json",
    }


REPORT_SCHEMA_VERSION = "1.0.0"
DEFAULT_REPORT_SCHEMA_PATH = Path(__file__).with_name("report_schema.json")


def _build_report_metadata() -> dict[str, Any]:
    """Returns standardized units, measurement methods, and raw-frame data mapping metadata."""
    return {
        "units": {
            "angles": "degrees (deg)",
            "time": "seconds (s)",
            "spatial": "pixels (px)",
            "frame_rate": "frames per second (FPS)",
            "fit_rmse": "pixels (px)",
            "valid_ratio": "dimensionless fraction [0, 1]",
            "asym_frac": "dimensionless fraction [0, 1]",
        },
        "measurement_methods": {
            "baseline_leveling": (
                "2-point substrate baseline affine rotation aligning the substrate to horizontal y_base (px)."
            ),
            "segmentation": (
                "Optional background division, 5x5 Gaussian blur, thresholding "
                "(0=Otsu, 1=Manual Binary, 2=Adaptive Gaussian), and elliptical morphological closing."
            ),
            "contact_angle": (
                "2nd-order polynomial x(y) fit to left/right droplet edges over the bottom fit_pct% "
                "of droplet height (skipping base_skip px above y_base), evaluated at y_base via arctan2."
            ),
            "equilibrium_detection": (
                "Centered rolling median smoothing (smooth_window) followed by earliest sliding window "
                "(eq_window_sec) where |slope| <= max_slope_deg_per_s and std <= max_std_deg."
            ),
            "validation": (
                "Per-frame checks (fit RMSE, 5-175 deg range, L/R asymmetry, frame-to-frame jump, "
                "area proxy deviation) and whole-video checks (valid_ratio, L/R bias, convergence, steady-state std)."
            ),
        },
        "raw_data_mapping": {
            "csv_filename_pattern": "<run_name>_angles.csv",
            "record_fields": {
                "frame": {
                    "unit": "frame index (0-based)",
                    "type": "int",
                    "maps_to": "validation.stats.total_frames / post_impact_frames",
                },
                "time_s": {
                    "unit": "seconds (s), computed as frame / fps",
                    "type": "float",
                    "maps_to": "equilibrium_*.t_eq_s",
                },
                "left_angle_deg": {
                    "unit": "degrees (deg)",
                    "type": "float",
                    "maps_to": "validation.stats.asym_frac, mean_lr_bias_deg, rejection_counts.range/asymmetry",
                },
                "right_angle_deg": {
                    "unit": "degrees (deg)",
                    "type": "float",
                    "maps_to": "validation.stats.asym_frac, mean_lr_bias_deg, rejection_counts.range/asymmetry",
                },
                "avg_angle_deg": {
                    "unit": "degrees (deg), mean of left_angle_deg and right_angle_deg",
                    "type": "float",
                    "maps_to": "equilibrium_*.eq_angle_mean_deg, eq_angle_std_deg, rejection_counts.jump",
                },
                "base_width_px": {
                    "unit": "pixels (px), x_r_base - x_l_base at y_base",
                    "type": "float",
                    "maps_to": "validation.stats.rejection_counts.area (area proxy = base_width_px * height_px)",
                },
                "height_px": {
                    "unit": "pixels (px), y_base - y_top",
                    "type": "int",
                    "maps_to": "validation.stats.rejection_counts.area (area proxy = base_width_px * height_px)",
                },
                "fit_rmse_l": {
                    "unit": "pixels (px)",
                    "type": "float",
                    "maps_to": "validation.stats.rejection_counts.rmse (via max(fit_rmse_l, fit_rmse_r))",
                },
                "fit_rmse_r": {
                    "unit": "pixels (px)",
                    "type": "float",
                    "maps_to": "validation.stats.rejection_counts.rmse (via max(fit_rmse_l, fit_rmse_r))",
                },
                "status": {
                    "unit": "string ('ok' or failure reason)",
                    "type": "str",
                    "maps_to": "validation.stats.raw_ok_frames",
                },
            },
        },
    }


def _validate_schema_node(value: Any, node: dict[str, Any], root: dict[str, Any], path: str) -> list[str]:
    """Minimal Draft 2020-12 JSON Schema validator (fallback when jsonschema is not installed)."""
    errors: list[str] = []

    if "$ref" in node:
        ref = node["$ref"]
        if ref.startswith("#/$defs/"):
            def_name = ref.split("#/$defs/", 1)[1]
            return _validate_schema_node(value, root["$defs"][def_name], root, path)
        errors.append(f"{path}: unsupported $ref '{ref}'")
        return errors

    if "oneOf" in node:
        matches = 0
        sub_errors: list[list[str]] = []
        for branch in node["oneOf"]:
            errs = _validate_schema_node(value, branch, root, path)
            if not errs:
                matches += 1
            else:
                sub_errors.append(errs)
        if matches != 1:
            errors.append(f"{path}: expected exactly 1 oneOf branch to match, got {matches} ({sub_errors})")
        return errors

    expected_type = node.get("type")
    if expected_type is not None:
        if expected_type == "null" and value is not None:
            errors.append(f"{path}: expected null, got {type(value).__name__}")
            return errors
        if expected_type == "boolean" and not isinstance(value, bool):
            errors.append(f"{path}: expected boolean, got {type(value).__name__}")
            return errors
        if expected_type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
            errors.append(f"{path}: expected integer, got {type(value).__name__}")
            return errors
        if expected_type == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            errors.append(f"{path}: expected number, got {type(value).__name__}")
            return errors
        if expected_type == "string" and not isinstance(value, str):
            errors.append(f"{path}: expected string, got {type(value).__name__}")
            return errors
        if expected_type == "array" and not isinstance(value, list):
            errors.append(f"{path}: expected array, got {type(value).__name__}")
            return errors
        if expected_type == "object" and not isinstance(value, dict):
            errors.append(f"{path}: expected object, got {type(value).__name__}")
            return errors

    if "enum" in node and value not in node["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {node['enum']}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in node and value < node["minimum"]:
            errors.append(f"{path}: {value} < minimum {node['minimum']}")
        if "exclusiveMinimum" in node and value <= node["exclusiveMinimum"]:
            errors.append(f"{path}: {value} <= exclusiveMinimum {node['exclusiveMinimum']}")
        if "maximum" in node and value > node["maximum"]:
            errors.append(f"{path}: {value} > maximum {node['maximum']}")

    if isinstance(value, list):
        if "minItems" in node and len(value) < node["minItems"]:
            errors.append(f"{path}: length {len(value)} < minItems {node['minItems']}")
        if "maxItems" in node and len(value) > node["maxItems"]:
            errors.append(f"{path}: length {len(value)} > maxItems {node['maxItems']}")
        if "items" in node:
            for idx, item in enumerate(value):
                errors.extend(_validate_schema_node(item, node["items"], root, f"{path}[{idx}]"))

    if isinstance(value, dict):
        for req in node.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property '{req}'")
        props = node.get("properties", {})
        add_props = node.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                errors.extend(_validate_schema_node(v, props[k], root, f"{path}.{k}"))
            elif add_props is False:
                errors.append(f"{path}: unexpected additional property '{k}'")
            elif isinstance(add_props, dict):
                errors.extend(_validate_schema_node(v, add_props, root, f"{path}.{k}"))

    return errors


def validate_report_schema(
    report_or_path: dict[str, Any] | str | Path,
    schema_path: str | Path = DEFAULT_REPORT_SCHEMA_PATH,
) -> None:
    """
    Validates a run report dict or JSON file against `report_schema.json`.
    Uses `jsonschema` if installed, otherwise falls back to the built-in validator.
    Raises ValueError if validation fails.
    """
    import json

    with open(schema_path, "r", encoding="utf-8") as sf:
        schema = json.load(sf)

    if isinstance(report_or_path, (str, Path)):
        with open(report_or_path, "r", encoding="utf-8") as rf:
            data = json.load(rf)
    else:
        data = report_or_path

    try:
        import jsonschema  # type: ignore
        jsonschema.validate(instance=data, schema=schema)
    except ImportError:
        errors = _validate_schema_node(data, schema, schema, "$")
        if errors:
            raise ValueError("Report schema validation failed:\n  - " + "\n  - ".join(errors))
    except Exception as exc:
        raise ValueError(f"Report schema validation failed: {exc}") from exc


def save_run_report(
    json_path: str | Path,
    config: dict[str, Any],
    validation_report: dict[str, Any],
    eq_raw: dict[str, Any] | None = None,
    run_name: str | None = None,
    validate_schema: bool = True,
) -> Path:
    """
    Saves the Stage 1 processing settings, metadata (units, methods, raw-data mapping),
    equilibrium angle summary (before & after), and Stage 4 validation report into a single JSON file.
    """
    import json
    from datetime import datetime

    def _eq_summary_dict(eq: dict[str, Any] | None) -> dict[str, Any] | None:
        if eq is None:
            return None
        return {
            "n_valid": int(eq["n_valid"]),
            "t_eq_s": round(float(eq["t_eq"]), 4),
            "eq_angle_mean_deg": round(float(eq["eq_angle_mean"]), 3),
            "eq_angle_std_deg": round(float(eq["eq_angle_std"]), 3),
            "converged": bool(eq["converged"]),
        }

    def _to_json_value(val: Any) -> Any:
        if isinstance(val, tuple):
            return [_to_json_value(x) for x in val]
        if isinstance(val, list):
            return [_to_json_value(x) for x in val]
        if isinstance(val, dict):
            return {k: _to_json_value(v) for k, v in val.items()}
        if isinstance(val, Path):
            return str(val)
        return val

    serializable_config = {k: _to_json_value(v) for k, v in config.items()}

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "run_name": run_name or Path(json_path).stem,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "metadata": _build_report_metadata(),
        "processing_settings": serializable_config,
        "validation": {
            "overall_status": validation_report["overall_status"],
            "failures": validation_report["failures"],
            "warnings": validation_report["warnings"],
            "stats": validation_report["stats"],
        },
        "equilibrium_before_validation": _eq_summary_dict(eq_raw),
        "equilibrium_after_validation": _eq_summary_dict(validation_report.get("eq_clean")),
    }

    if validate_schema and DEFAULT_REPORT_SCHEMA_PATH.exists():
        validate_report_schema(payload, DEFAULT_REPORT_SCHEMA_PATH)

    out_path = Path(json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved run report (settings + validation) to '{out_path}'.")
    return out_path
