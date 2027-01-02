# Factory Safety Monitor

A prototype that detects PPE violations and fall candidates in construction video, groups repeated detections into worker-specific incidents, and lets a human reviewer approve or reject each alert.

## Demo

![PPE detection and tracking demo](assets/demo_tracking.gif)

| True detections (`t = 3.0 s`) | Known failure case (`t = 17.1 s`) |
|---|---|
| ![PPE compliance and no_gloves tracking](assets/screenshot_ppe_compliance.png) | ![Dark helmet misclassified as no_helmet](assets/screenshot_error_analysis.png) |
| Both workers tracked with `vest` / `helmet` detections and real `no_gloves` violations (`0.69`, `0.49`). | Black hard hat from behind misclassified as `no_helmet` (`0.52`), alongside red `helmet` (`0.85`). |

## What changed in the refactored pipeline
- **Single-pass video processing (`integrated_detection.py`):** runs YOLO + ByteTrack once per frame, writes both `outputs/integration/fall_detection_log.csv` and `tracked_violation_log.csv`, and automatically converts the annotated output to browser-ready `integrated_h264.mp4`.
- **Per-worker pose fall detection (`pose_fall_detector.py`):** default `--fall-mode pose` tracks individual workers' torso angle, vertical drop, and hold duration, outputting a heuristic `fall_score` (not a calibrated probability). Bounding-box aspect ratio is used only as a fallback when torso keypoints are occluded, so wide upright boxes (e.g., crouching while holding gear) do not trigger false alerts. The legacy full-frame ResNet18 + LSTM detector remains available via `--fall-mode lstm`.
- **Improved PPE association & optional geometric check (`tracking_utils.py`):** falls back to a configurable bbox margin for edge/outstretched-hand detections (`no_gloves`) and optionally flags tracked persons missing overlapping `helmet`/`vest` boxes (`--geometric-ppe`).
- **Spatial safety rules (`safety_rules.py`, `zones.example.json`):**
  - **Unified worker IDs:** matches YOLO-Pose tracks to PPE `Person` tracks by IoU so falls and PPE violations share one `track_id`.
  - **Polygon camera zones (`--zones`):** tags violations/falls with their real `zone` name and flags `zone_intrusion` inside `restricted: true` zones.
  - **Forklift–person proximity (`--forklift-proximity`):** flags workers too close to detected forklifts (reusing the existing `forklift` class, `mAP50 = 0.841`).
- **LangGraph triage & escalation workflow (`triage_graph.py`, `app.py`):** multi-step stateful graph (`assess_risk → check_repeat_hazard → human_review interrupt → escalate / log_confirmed / log_false_alarm`) backed by persistent `SqliteSaver` checkpoints (`triage_checkpoints.sqlite`), surviving restarts with zero LLM API key required. Escalations are saved to `outputs/integration/escalations.csv`.
- **Durable review storage (`review.py`, `app.py`):** human decisions are written atomically to `outputs/integration/reviews.csv` keyed by incident signature so rebuilding incidents never wipes past reviews. Repeat-hazard warnings count **approved** incidents only (pending alerts are shown separately).
- **Shared configuration & CLI flags (`config.py`):** removed hardcoded `/content/...` and `E:\...` paths across scripts; unified the LSTM checkpoint default to `best_checkpoint.pt`; added `--group-sep` to `split.py` to prevent cross-split frame leakage.
- **Cleaner repo layout:** legacy one-off scripts live in `archive/`; duplicate root CSVs were removed.

## Setup
```bash
pip install -r requirements.txt
```

## Run

### 1. Run detection (requires model weights + input video)
```bash
python integrated_detection.py --video construction_test.mp4 --yolo-model best_new_split.pt --fall-mode pose
```
Optional flags:
- `--geometric-ppe` — also infer missing `helmet`/`vest` when no overlapping positive box is detected on a tracked person
- `--zones zones.example.json` — tag events with camera polygon zones and flag restricted-zone intrusions
- `--forklift-proximity` — flag workers close to detected forklifts (tune with `--proximity-ratio`, default `1.5`)
- `--fall-mode lstm --fall-checkpoint path/to/best_checkpoint.pt` — run the legacy full-frame LSTM fall model
- `--device cpu|cuda` — defaults to `auto`

### 2. Group detections into incidents
```bash
python tracked_incidents.py
python incidents.py
python add_ppe.py
```
Rebuilding `incidents.csv` **no longer erases earlier reviews** (decisions live in `outputs/integration/reviews.csv`).

### 3. Launch the review dashboard
```bash
python -m streamlit run app.py
```

### 4. Run unit tests
```bash
python -m pytest test_pipeline.py
```

## Recorded Results

### Fall Detection Comparison (Verified)

**Cross-dataset benchmark on unseen GMDCSA-24 (`79` Fall + `81` ADL clips)**

| Model | `construction_test.mp4` false falls | Falls caught | False alarms | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Legacy full-frame LSTM (`fall_detector.py`) | **5/5** false alarms | `48/79` | `41/81` | `0.539` | `0.608` | `0.571` | `0.550` |
| Retrained LSTM (`retrain.py`, rejected) | `0/71` windows | `5/79` | `13/81` | `0.278` | `0.063` | `0.103` | `0.456` |
| Pose — previous `angle OR aspect` rule (`pose_gmdcsa_grace3.csv`) | **0** false alarms | `53/79` | `7/81` | `0.883` | `0.671` | `0.763` | `0.794` |
| **Pose — current `main` rule (`pose_gmdcsa_results.csv`)** | **0** false alarms | **`47/79`** | **`6/81`** | **`0.887`** | **`0.595`** | **`0.712`** | **`0.762`** |

- Compared to the legacy LSTM, the current pose detector cut GMDCSA-24 false alarms by **85.4%** (`41/81 → 6/81`), raised precision by **+34.8 points** (`0.539 → 0.887`), raised F1 by **+14.1 points** (`0.571 → 0.712`), and dropped `construction_test.mp4` false fall alerts from **`5 → 0`**.
- **Rule trade-off (ablation):** trusting `torso_angle_deg` over bounding-box aspect ratio when keypoints are visible removed 1 ADL false alarm (`7/81 → 6/81`, Subject 4 `ADL/05`) and prevents wide upright bboxes from falsely firing, but dropped 6 fall clips (`53/79 → 47/79`, mostly angled/partially bent transitions where torso keypoints read `<55°`). Both rules achieved **`0/9` false alarms** on normal construction clips.
- **GMDCSA-24 per-subject breakdown — current rule** (thresholds `55°`, `1.1`, `0.25`, `0.6 s`, `2.0 s` were fixed prior to evaluation and never tuned on GMDCSA-24):
  - `Subjects 1–2`: `32/41` falls caught (`78.0%`: Subject 1 `12/16`, Subject 2 `20/25`), `4/39` false alarms
  - `Subjects 3–4`: `15/38` falls caught (`39.5%`: Subject 3 `9/21`, Subject 4 `6/17`), `2/42` false alarms
  - *(Prior `angle OR aspect` rule: Subjects 1–2 `35/41`, `4/39`; Subjects 3–4 `18/38`, `3/42`; `grace_frames=3` matched `grace_frames=0` identically.)*
- **Normal construction clips stress test (`pose_normal_results.csv`):** **`0/9` clips, `0` false fall events** across **`100.5 s` (`1.68 min`)** (8 Pexels clips + `construction_test.mp4`). *Caveat: 1.68 min is too short to treat `0.0 false alarms / hour` as a production rate.*
- **Important caveat:** real construction-site falls are **still untested** (GMDCSA-24 is indoor single-person footage).

**Manual review on `construction_test.mp4`**
- **Old LSTM run:** `0/5` `fall_candidate` approved, `3/3` `no_gloves` approved, `0/2` `no_helmet` approved.
- **New Pose run:** `0` `fall_candidate` alerts, `3/3` `no_gloves` approved, `0/2` `no_helmet` approved (dark/black hard hat misclassified as `no_helmet` from behind — peak confidences `0.664` and `0.815`).

### PPE Detection (`ppe_test_results.csv`, 150-image test set)
- Overall: precision `0.864`, recall `0.682`, mAP50 `0.732`, mAP50-95 `0.525`.
- Weak missing-PPE recall: `no_goggle` `0.273`, `no_helmet` `0.408`, `no_vest` `0.528`, `no_gloves` `0.533`.
- Speed (`speed_results.csv`, legacy baseline): `10.5` model-only FPS on a Ryzen 7 5700U CPU (`60.4 ms/frame` YOLO, `278.4 ms/window` fall model).
- *Note: `--geometric-ppe` has not yet been benchmarked on the validation split.*

### Error Analysis & Key Findings
- **Why fall recall is uneven across GMDCSA-24 subjects (current rule: `32/41` on 1–2 vs. `15/38` on 3–4; prior `OR` rule: `35/41` vs. `18/38`):** most missed falls still reached a high heuristic `fall_score` (on the prior `OR` run, **21 of 26** reached `>= 0.90`), and adding `grace_frames=3` produced identical counts. That means YOLO-Pose **saw the person horizontal** — misses come from the `drop_ratio = 0.25` / `window_seconds = 2.0` / `min_hold_seconds = 0.6` gate on slower, lower-starting, or differently angled falls (not flicker resets or pose failure).
- **Why `no_helmet` false alarms occur alongside low recall (`0.408`):** bright-helmet bias in `construction-ppe` (700 training images) causes dark/black hard hats viewed from behind to be confused with bare heads (`0.664` and `0.815` peak confidence on rejected alerts — so raising a threshold alone won't fix it). Next steps: dark-helmet hard negatives, stronger HSV/brightness augmentation, `imgsz=960`, and benchmarking `--geometric-ppe`.
- **Reproducibility & weights:** dependencies are pinned in `requirements.txt`. Large videos and datasets are excluded from Git. Download `best_new_split.pt` (`5.19 MB`) from the verified [v2.0 GitHub Release](https://github.com/prerona-sketch/factory-safety-monitor/releases/tag/v2.0) (note: `yolo11n-pose.pt` downloads automatically via Ultralytics on first run).

## Data Sources
- **PPE:** `construction-ppe` (1,000 images across 12 classes, split 700/150/150).
- **Fall training / initial eval:** URFD (understood to be non-commercial — check license before commercial use).
- **Fall cross-dataset eval:** GMDCSA-24 by Ekram Alam (CC BY 4.0).
- **Normal construction clips:** Pexels stock footage (`train_01`–`train_06`, `val_01`, `test_01`).

## Limitations & Next Steps
- Test on real or staged wide-angle construction falls (none tested yet) and longer static-camera normal construction footage.
- Fix dark/black helmet false `no_helmet` alerts by adding dark hard-hat examples from behind + stronger HSV/brightness augmentation.
- Re-check PPE splits with `split.py --group-sep` to rule out frame leakage, and evaluate `--geometric-ppe` on the validation split.
- Benchmark `--zones`, `--forklift-proximity`, and unified Pose+PPE track matching on real multi-worker/forklift footage.
- No live camera feed yet (dashboard replays a processed video).
- ByteTrack IDs are temporary and do not identify workers across long occlusions.
- Videos, datasets, and model weights are not included in this repository.
- Code is MIT-licensed (`LICENSE`).
