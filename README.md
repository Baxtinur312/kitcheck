# KitCheck

KitCheck is an experimental project that started as an idea to see how far small-parameter AI models can be pushed across different capabilities: reading partially occluded handwriting, deciding which single view to request next, checking visual continuity across frames, and tracking occluded objects with tiny networks running offline on CPU.

![Three simulated checks end with the same digits. Only the unchanged row gets a possible match.](KitCheck-Demo.png)

## Idea and capabilities tested

- **Tiny convolutional reader (`station/station.onnx`, 136,210 parameters, ~545 KB FP32 / ~149 KB INT8 QDQ):** Takes a `1x3x32x32` input (normalized ink, visibility mask, expanded stroke plane) and predicts digit logits under partial occlusion.
- **Probabilistic set-level decision and active querying (`one_look_next/rail/mix/decision.py`):** Evaluates posterior probabilities across complete sets, duplicate-item faults, and unlisted-item faults, then selects the single slot to uncover next.
- **Two-view continuity check (`station/station_core.py`, `station/app.py`):** Aligns both frames via fiducial markers and compares holder tags plus shared visible strokes so a swapped holder or replaced slip between views triggers a refusal even when the final frame looks valid.
- **Compact object tracking and association (`one_look_next/`, `vision_lab/`):** Earlier experiments with a 29,177-parameter heatmap detector (`detector.onnx`) and permutation-chain sequence models for occluded cup tracking.

## Quick start

Verify the stored benchmark records with standard-library Python:

```sh
python -B verify.py
```

Install runtime dependencies and launch the offline desktop simulation (no camera required):

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python station/app.py
```

In the app, select **Simulation**, try cases A, B, and C, and click **Read first view** followed by **Show second view**. For a headless text run, execute:

```sh
python station/station_core.py
python station/checks.py
```

## Stored simulation results

Evaluated on 200 simulated four-label kits (100 complete, 50 duplicates, 50 unlisted substitutions) across two occlusion layouts, verified by `verify.py`:

| Mode (common top cover) | Correct / 200 (0.5) | Good suggestions / 100 (0.99) | Faulty suggestions / 100 (0.99) |
|---|---:|---:|---:|
| First view only | 188 | 54 | 0 |
| One-slot active query | 200 | 89 | 0 |
| Whole row with continuity check | 200 | 98 | 0 |
| CPU INT8 QDQ (one-slot) | 200 | 89 | 0 |
| CPU INT8 QDQ (whole row) | 200 | 98 | 0 |

| Continuity check (identical final frame, 20 kits each) | Stable | Slip replaced | Holders swapped |
|---|---:|---:|---:|
| Final frame only | 20 / 20 | 20 / 20 | 20 / 20 |
| Final frame + holder tags | 20 / 20 | 20 / 20 | 0 / 20 |
| Full two-view station (tags + shared ink) | 20 / 20 | 0 / 20 | 0 / 20 |

## Repository layout

| Path | Contents |
|---|---|
| `station/` | Desktop Tk app (`app.py`), alignment/continuity engine (`station_core.py`), checks (`checks.py`), CPU/ONNX models (`station.onnx`, `cpu_qdq.onnx`), and stored benchmark records (`record/`) |
| `one_look_next/` | Active set-decision module (`rail/mix/decision.py`), earlier rail/mix models, and 29K-parameter tracking experiments |
| `vision_lab/` | Precursor optical-flow and permutation-chain association experiments |
| `vision_data/` | Clip fetcher utility (`fetch_clips.py`) |
| `verify.py`, `verify_previous.py` | Standard-library verification of stored model seals and benchmark counts |
| `KitCheck-Carrier.png` | Printable ArUco registration target |
