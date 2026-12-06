# Run Report JSON Schema & Data Mapping

`save_run_report()` in [droplet_analyzer.py](droplet_analyzer.py) exports `<RUN_NAME>_report.json`, which is validated against [report_schema.json](report_schema.json) (JSON Schema Draft 2020-12) via `validate_report_schema()`.

## Top-Level Structure

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `string` | Semantic version of the report schema (currently `"1.0.0"`). |
| `run_name` | `string` | Identifier for the analysis run. |
| `saved_at` | `string` | ISO-8601 local timestamp (`YYYY-MM-DDTHH:MM:SS`). |
| `metadata` | `object` | Standardized units, measurement methods, and raw-data mapping. |
| `processing_settings` | `object` | Stage 1 parameters (`fps`, `roi`, `baseline_pts`, `y_base`, thresholding, fitting). |
| `validation` | `object` | Stage 4 status (`VALID` / `WARNING` / `INVALID`), `failures`, `warnings`, and `stats`. |
| `equilibrium_before_validation` | `object \| null` | Stage 3 equilibrium summary on raw `fit_rmse`-filtered frames. |
| `equilibrium_after_validation` | `object \| null` | Stage 3 equilibrium summary on Stage 4 `clean_records`. |

---

## Units

| Quantity | Unit | Where Used |
| :--- | :--- | :--- |
| Contact angles & L/R bias | `degrees (deg)` | `left_angle_deg`, `right_angle_deg`, `avg_angle_deg`, `eq_angle_mean_deg`, `eq_angle_std_deg`, `mean_lr_bias_deg` |
| Time | `seconds (s)` | `time_s`, `t_eq_s` |
| Spatial coordinates, dimensions & fit RMSE | `pixels (px)` | `roi`, `baseline_pts`, `y_base`, `base_skip`, `base_width_px`, `height_px`, `fit_rmse_l`, `fit_rmse_r` |
| Frame rate | `frames per second (FPS)` | `processing_settings.fps` |
| Ratios & fractions | `dimensionless [0, 1]` | `valid_ratio`, `asym_frac` |

---

## Measurement Methods

1. **Baseline Leveling**: Two user-selected substrate points (`baseline_pts`, in `px`) define an affine rotation that levels the substrate to horizontal `y_base` (`px`).
2. **Segmentation**: Optional background division (`use_background_div`), `5x5` Gaussian blur, thresholding (`mode`: `0` = Otsu, `1` = Manual Binary, `2` = Adaptive Gaussian), and elliptical morphological closing (`close_size` in `px`).
3. **Contact Angle (`analyze_single_frame`)**: Left and right droplet edges are extracted over the bottom `fit_pct`% of droplet height, skipping `base_skip` rows above `y_base` to avoid triple-line artifacts. A 2nd-order polynomial $x(y)$ is fit to each edge (with optional MAD robust refit), and the contact angle is evaluated at `y_base` via $\theta = \operatorname{atan2}(1, \pm dx/dy)$ in degrees.
4. **Equilibrium Detection (`analyze_equilibrium_angle`)**: Raw valid angles are smoothed with a centered rolling median (`smooth_window`), then scanned with a sliding window (`eq_window_sec` in `s`). The earliest window with $|\text{slope}| \le \text{max\_slope\_deg\_per\_s}$ and $\text{std} \le \text{max\_std\_deg}$ defines `t_eq_s` (`converged = true`); otherwise it falls back to the final window (`converged = false`).
5. **Validation (`validate_results`)**: Checks per-frame fit RMSE, physical range (`5°–175°`), L/R asymmetry, frame-to-frame jump, and area proxy (`base_width_px * height_px`) deviation, plus whole-video `valid_ratio`, persistent L/R bias, convergence, and steady-state `std`.

---

## Mapping Raw Frame Data (`.csv` or `records` Arrays) to the Report

Stage 2 (`process_video`) writes `<RUN_NAME>_angles.csv` and returns an in-memory `records` list of dicts (or `load_angles_csv()` reloads the `.csv` into `records`). Each row/dict maps into the report as follows:

| Raw CSV / `records` Field | Unit | Maps Into Report (`*_report.json`) |
| :--- | :--- | :--- |
| `frame` | frame index (0-based) | `validation.stats.total_frames`, `post_impact_frames` |
| `time_s` (`frame / fps`) | `s` | `equilibrium_*.t_eq_s` |
| `left_angle_deg` | `deg` | `validation.stats.asym_frac`, `mean_lr_bias_deg`, `rejection_counts.range` / `asymmetry` |
| `right_angle_deg` | `deg` | `validation.stats.asym_frac`, `mean_lr_bias_deg`, `rejection_counts.range` / `asymmetry` |
| `avg_angle_deg` | `deg` | `equilibrium_*.eq_angle_mean_deg`, `eq_angle_std_deg`, `rejection_counts.jump` |
| `base_width_px` | `px` | `validation.stats.rejection_counts.area` (via `base_width_px * height_px`) |
| `height_px` | `px` | `validation.stats.rejection_counts.area` (via `base_width_px * height_px`) |
| `fit_rmse_l`, `fit_rmse_r` | `px` | `validation.stats.rejection_counts.rmse` (via `max(fit_rmse_l, fit_rmse_r)`) |
| `status` | string (`"ok"` or reason) | `validation.stats.raw_ok_frames` |
