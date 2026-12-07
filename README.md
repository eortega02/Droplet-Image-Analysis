# Droplet Image Analysis

Automated sessile-droplet contact-angle measurement pipeline for tracking wetting dynamics from high-speed or standard video (tested on glycerin droplets and designed to support non-wetting molten aluminum, $\theta > 90^\circ$).

---

## Repository Structure

| File / Folder | Purpose |
| :--- | :--- |
| [Codedroplet.ipynb](Codedroplet.ipynb) | Main 4-stage interactive Jupyter notebook workflow (pre-configured to run on the included example video). |
| [droplet_analyzer.py](droplet_analyzer.py) | Core library: baseline leveling, background division, thresholding, polynomial edge fitting, equilibrium detection, validation, and JSON report export. |
| [mwe_verify_pipeline.py](mwe_verify_pipeline.py) | Minimum Working Example (MWE) verification script testing GOOD and BAD synthetic runs, equilibrium detection, validation, and JSON Schema compliance. |
| [presentation_figure.py](presentation_figure.py) | Helper used by `mwe_verify_pipeline.py` to render step-by-step image-processing panels. |
| [report_schema.json](report_schema.json) | Machine-readable JSON Schema (Draft 2020-12) for `<RUN_NAME>_report.json`. |
| [REPORT_SCHEMA.md](REPORT_SCHEMA.md) | Human-readable data dictionary: units, measurement methods, and raw CSV-to-JSON field mapping. |
| `Videos droplets glycerin/Video dark vision.mp4` | Included example droplet video so collaborators can run the full pipeline immediately. |
| `results/<RUN_NAME>/` | Generated per-run output directory (ignored by git):<br>• `<RUN_NAME>_angles.csv` — Per-frame contact angles, base width, height, and fit RMSE<br>• `<RUN_NAME>_angle_vs_time.png` — Contact angle vs. time with equilibrium band<br>• `<RUN_NAME>_validation_comparison.png` — Before vs. after validation comparison<br>• `<RUN_NAME>_report.json` — Stage 1 settings, metadata, equilibrium summaries, and validation report |

---

## Setup & Installation

1. **Clone the repository** and open the folder in VS Code (or your preferred IDE).
2. **Create and activate a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install required packages**:
   ```powershell
   pip install opencv-python numpy matplotlib ipykernel
   ```
   *(Optional: `pip install jsonschema` for external Draft 2020-12 validation; `droplet_analyzer.py` also includes a built-in schema validator fallback.)*
4. Open [Codedroplet.ipynb](Codedroplet.ipynb) and select the `.venv` Python interpreter as your Jupyter kernel.

---

## Quickstart Example (`Video dark vision.mp4`)

The notebook is pre-configured to run on the included sample video:
```python
VIDEO_PATH = Path(r"Videos droplets glycerin\Video dark vision.mp4")
RUN_NAME = "dark_vision_example"
FPS_OVERRIDE = None
```

Run the cells in [Codedroplet.ipynb](Codedroplet.ipynb) in order:

1. **Cell 1 — Configuration**: Sets `VIDEO_PATH`, `RUN_NAME`, and creates `results/dark_vision_example/`.
2. **Cell 2 (Stage 1) — Interactive Tuner**:
   - **Pick a reference frame** where the droplet is clearly visible on the substrate (`Frame` slider or `a`/`d` for `-1`/`+1`, `s`/`f` for `-10`/`+10`), then press **`ENTER`** or **`SPACE`**.
   - **Draw the ROI box** around the droplet (leave a small margin) and press **`ENTER`** or **`SPACE`**.
   - **Click 2 baseline points** (left $\rightarrow$ right) along the substrate surface, then press any key (`r` to reset points).
   - **Tune parameters** while scrubbing frames (`a`/`d`/`s`/`f`):
     - `Mode`: `0 = Otsu`, `1 = Manual Binary`, `2 = Adaptive Gaussian`
     - `Invert`: `0 = Dark droplet on bright background` (backlit), `1 = Bright droplet on dark background` (front-lit/glowing)
     - `Close Kernel`: Morphological closing size (`px`) to bridge faint edge gaps
     - `Base Y (-20..+20)`: Fine-tune baseline height (`px`)
     - `Base Skip (px)`: Skips the bottom `N` rows above the baseline to avoid triple-line bumps/dips skewing the fit
     - `Fit %`: Percentage of droplet height above the base used for 2nd-order polynomial fitting $x(y)$
     - `Border Rej (0/1)`: Reject contours touching the top/left/right ROI borders
   - Press **`ENTER`** or **`SPACE`** to confirm settings and proceed.
3. **Cell 3 (Stage 2) — Batch Video Processing**: Processes all frames headless using the confirmed settings and exports `<RUN_NAME>_angles.csv`.
4. **Cell 4 (Stage 3) — Angle vs. Time & Equilibrium Detection**: Filters high-RMSE frames, applies a rolling median filter (`smooth_window=7`), detects the earliest steady-state time $t_{\text{eq}}$ (where $|\text{slope}| \le 0.5^\circ/\text{s}$ and $\text{std} \le 1.0^\circ$ over `eq_window_sec=1.5` s), and saves `<RUN_NAME>_angle_vs_time.png`.
5. **Cell 5 (Stage 4) — Validation & Before/After Comparison**: Checks per-frame geometry (fit RMSE, physical range `5°–175°`, L/R symmetry, frame-to-frame jumps, area consistency) and whole-video quality (valid-frame ratio, L/R bias, convergence, steady-state variance). Prints a `[VALID]` / `[WARNING]` / `[INVALID]` summary, saves `<RUN_NAME>_validation_comparison.png`, and exports `<RUN_NAME>_report.json`.

---

## Minimum Working Example (MWE) & Validation

To verify the pipeline functions without relying on blind faith, run [mwe_verify_pipeline.py](mwe_verify_pipeline.py):
```powershell
.\.venv\Scripts\python.exe mwe_verify_pipeline.py
```

This script tests both a **GOOD** synthetic tilted/noisy droplet scenario (expected to pass as `VALID` after rejecting injected outlier frames) and a **BAD** glare/border-clipped scenario (expected to fail as `INVALID`):
1. `analyze_single_frame()` — Verifies BGR $\rightarrow$ grayscale, background division, affine baseline leveling, thresholding, and polynomial contact-angle extraction against known synthetic geometry.
2. `analyze_equilibrium_angle()` — Verifies rolling-median smoothing and steady-state plateau detection ($t_{\text{eq}}$ and equilibrium mean/std).
3. `validate_results()` — Verifies outlier rejection, before/after comparison plots, and status classification (`VALID` vs. `INVALID`).
4. `save_run_report()` & `validate_report_schema()` — Verifies that exported JSON reports conform to [report_schema.json](report_schema.json).

Outputs are written to `results/mwe_good/` and `results/mwe_bad/`.

---

## JSON Schema, Units & Measurement Methods

All run reports (`<RUN_NAME>_report.json`) are validated against [report_schema.json](report_schema.json) (JSON Schema Draft 2020-12). For full documentation of:
- **Units** (`deg`, `s`, `px`, `FPS`, dimensionless `[0, 1]`)
- **Measurement methods** (baseline leveling, segmentation, polynomial tangent evaluation, equilibrium detection, validation rules)
- **Raw data mapping** (how `<RUN_NAME>_angles.csv` and in-memory `records` map into `<RUN_NAME>_report.json`)

see [REPORT_SCHEMA.md](REPORT_SCHEMA.md).
