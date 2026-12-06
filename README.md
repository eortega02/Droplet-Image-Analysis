# Droplet Image Analysis

Automated sessile-droplet contact-angle measurement pipeline for tracking wetting dynamics from video (tested on glycerin droplets and designed to support non-wetting molten aluminum $\theta > 90^\circ$).

## Project Structure

- `Codedroplet.ipynb` — Main 4-stage interactive Jupyter notebook workflow.
- `droplet_analyzer.py` — Core image processing, polynomial edge fitting, equilibrium detection, validation, and run-package export functions.
- `results/<RUN_NAME>/` — Output folder generated per run containing:
  - `<RUN_NAME>_angles.csv` — Per-frame contact angles, base width, droplet height, and fit RMSE.
  - `<RUN_NAME>_angle_vs_time.png` — Contact angle vs. time plot with equilibrium angle band.
  - `<RUN_NAME>_validation_comparison.png` — Before vs. after validation comparison plot.
  - `<RUN_NAME>_report.json` — Combined Stage 1 processing settings, validation report, and before/after equilibrium summaries.

---

## Setup & Installation

1. **Clone the repository** and open the folder in VS Code.
2. **Create and activate a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install required packages**:
   ```powershell
   pip install opencv-python numpy matplotlib ipykernel
   ```
4. Open `Codedroplet.ipynb` and select the `.venv` Python interpreter as your Jupyter kernel.

---

## How to Use

Run the cells in `Codedroplet.ipynb` in order:

### Cell 1: Configuration
Set your input video, run name, and optional FPS override:
```python
VIDEO_PATH = Path(r"Videos droplets glycerin\20261119_163352.mp4")
RUN_NAME = "glycerin_test_1"  # Set to None for an automatic timestamped folder
FPS_OVERRIDE = None           # e.g. 120.0 or 480.0 if slow-mo metadata says 30 FPS
```

### Cell 2 (Stage 1): Interactive Tuner
1. **Pick a reference frame** where the droplet is visible on the substrate (`Frame` slider or `a`/`d` for `-1`/`+1`, `s`/`f` for `-10`/`+10`), then press **`ENTER`** or **`SPACE`**.
2. **Draw the ROI box** around the droplet (leave a small margin around the droplet) and press **`ENTER`** or **`SPACE`**.
3. **Click 2 baseline points** (left $\rightarrow$ right) along the substrate surface, then press any key (`r` to reset points).
4. **Tune parameters** while scrubbing through frames (`a`/`d`/`s`/`f`) to verify they work across the whole video:
   - `Mode`: `0 = Otsu`, `1 = Manual Binary`, `2 = Adaptive Gaussian`
   - `Invert`: `0 = Dark droplet on bright background` (backlit), `1 = Bright droplet on dark background` (front-lit/glowing)
   - `Close Kernel`: Morphological closing size to bridge faint edge gaps
   - `Base Y (-20..+20)`: Fine-tune baseline height
   - `Base Skip (px)`: Skips the bottom `N` rows right above the baseline to avoid 2–3 px contact bumps/dips skewing the fit
   - `Fit %`: Percentage of droplet height above the base used for 2nd-order polynomial fitting $x(y)$
   - `Border Rej (0/1)`: Reject contours touching the top/left/right ROI borders
5. Press **`ENTER`** or **`SPACE`** to confirm settings and proceed.

### Cell 3 (Stage 2): Batch Video Processing
Processes every frame headless using the confirmed settings and exports `<RUN_NAME>_angles.csv`.

### Cell 4 (Stage 3): Angle vs. Time & Equilibrium Detection
Filters high-RMSE frames, applies a rolling median filter (`smooth_window=7`), detects the earliest steady-state time $t_{\text{eq}}$ (where slope $\le 0.5^\circ/\text{s}$ and std $\le 1.0^\circ$ over `eq_window_sec`), and saves `<RUN_NAME>_angle_vs_time.png`.

### Cell 5 (Stage 4): Validation & Before/After Comparison
Checks per-frame geometry (fit RMSE, physical range `5°–175°`, L/R symmetry, frame-to-frame jumps, area consistency) and whole-video quality (valid-frame ratio, L/R bias, convergence, steady-state variance). Prints a `[VALID]` / `[WARNING]` / `[INVALID]` report, plots a side-by-side comparison, and saves `<RUN_NAME>_report.json`.

---

## Verification & Report Schema

- **MWE Verification**: Run `mwe_verify_pipeline.py` to test `analyze_single_frame`, `analyze_equilibrium_angle`, `validate_results`, and JSON Schema validation on simulated good and bad runs:
  ```powershell
  .\.venv\Scripts\python.exe mwe_verify_pipeline.py
  ```
- **JSON Schema & Metadata**: See [REPORT_SCHEMA.md](REPORT_SCHEMA.md) and [report_schema.json](report_schema.json) for the full report schema, units (`deg`, `s`, `px`, `FPS`), measurement methods, and how `<RUN_NAME>_angles.csv` / `records` arrays map into `<RUN_NAME>_report.json`.
