# Conveyor monitor: count, object speed and belt speed from one CCTV camera

![demo](assets/frame_t41_2s.png)

**Demo video:** [`assets/conveyor_monitor_demo.mp4`](assets/conveyor_monitor_demo.mp4) · raw camera feed: [`assets/raw_cctv_input.mp4`](assets/raw_cctv_input.mp4) · sample outputs: [`sample_run/`](sample_run/)

Real-time, classical computer vision (OpenCV + NumPy, no GPU, no training data).
From a single, slightly off-angle CCTV feed it outputs three live numbers:

| # | Number | How |
|---|--------|-----|
| 1 | **Objects passed** | tracked objects crossing a count line, once each |
| 2 | **Speed of each object** (mm/s, and % slip vs belt) | line fit on each object's ground-contact edge over 0.6 s |
| 3 | **Belt speed** (m/s, m/min, RUNNING / SLOWING / SPEEDING UP / STOPPED) | motion of the belt's own texture, with objects masked out |

## Plan of action (short)

1. **Rectify first.** Click 4 belt corners once (`calibrate.py`) to get a homography. Every frame is
   warped to a top-down belt image at 2 mm/pixel. After that, every distance is in millimetres and the
   camera angle no longer matters.
2. **Measure belt speed from the belt, not the objects.** The belt's seams, splices and dirt are
   band-passed and contrast-normalised, objects are masked out, and the result is collapsed to a 1-D
   profile. That profile is matched against the one from 4 frames earlier. This works with no objects
   on the belt, reads 0 when stopped, and a slipping object can't bias it.
3. **Segment objects so lighting doesn't matter.** Each column of the belt is divided by its own
   belt-brightness reference. Lamp failures, auto-exposure and a person's shadow sweeping the belt all
   cancel out. Foreground = brighter than the belt or a different colour. Shadows are darker and
   colourless, so they are ignored.
4. **Split touching objects.** A watershed is seeded only from lid-like pixels, so the seam between two
   touching boxes separates them. Then four physical rules merge or drop pieces: a label inside a lid
   belongs to the lid; a darker face of the same hue is that object's side; slivers and colour bleed
   are not objects; a single product can't be longer than the longest product.
5. **Track with belt-aware prediction.** Objects are matched across frames (Hungarian assignment), and
   each track's position is predicted at its own speed, or the belt's until it has one. Tracks survive
   merges (a blob holding two predicted objects supports both), short occlusions (coasting) and longer
   losses (re-identification from a "graveyard", expiring by belt travel, so a long stop is fine).
   Objects enter at the upstream edge, so a track that appears mid-belt is treated as a fragment. It
   only counts if it lives on its own for 1.5 s, or if it is a genuine split of a merged pair.
6. **Measure object speed without height parallax.** An off-angle camera makes a tall box's lid appear
   to move faster than the box. Speed is therefore measured on the object's edge nearest the camera
   (where it touches the belt) whenever the camera position is given.

## Results (60 s scenes, 25 fps, 640x480 H.264, ground truth from the simulator)

Each scene includes: 26 objects with uneven spacing (60 mm to 1 m gaps); end-to-end touching pairs
(same colour and different colours); touching bottles; a side-by-side pair; a small 60 mm part; a
bottle that slips at 78% of belt speed; a belt that ramps up, slows to 80 mm/s, **stops for 5 s** and
restarts faster; a person's shadow crossing the belt; one lamp bank failing (**-38% light with a colour
cast**); flicker; noise; vignetting; and compression.

| Scene | True count | Measured | Missed / extra | Belt speed MAE | Stop detected | Object speed MAE | Vision time |
|---|---|---|---|---|---|---|---|
| seed 7 (demo video) | 23 | 23 | 0 / 0 | 4.1 mm/s (3.2%) | 100% of stopped frames | 10.6 mm/s (4.6%) | 21 ms/frame |
| seed 11 | 23 | 23 | 0 / 0 | 5.0 mm/s (3.7%) | 100% | 8.8 mm/s (3.8%) | 19 ms/frame |
| seed 23 (**held out**, never tuned on) | 23 | 22 | 1 / 0 | 5.5 mm/s (4.0%) | 100% | 10.2 mm/s (4.3%) | 20 ms/frame |

* The slipping bottle reads 64.9 mm/s against a true 62.4 mm/s, and the panel flags it at
  **-19% vs belt** while the belt runs at 80 mm/s.
* Vision processing takes about 20 ms per frame on a 2-vCPU cloud VM (about 45-50 fps), roughly
  2x real time for a 25 fps camera, on CPU only.
* Most of the belt-speed error comes from deliberate ±1.5 px "clicking" error in the calibration
  corners, and from the 0.2 s measurement window during acceleration. At steady speed the mean error
  is 1.3%.

`evaluate.py` reproduces these numbers.

## Files

| File | What |
|---|---|
| `conveyor_monitor.py` | the real-time system (file, USB camera or RTSP). Writes the annotated video plus CSV logs. |
| `calibrate.py` | one-time click-4-corners set-up for a real camera |
| `simulate.py` | renders the test footage from a 3D scene (pinhole camera, real object heights, shadows), with ground truth |
| `evaluate.py` | scores a run against ground truth |
| `requirements.txt` | `opencv-python numpy scipy` (+ ffmpeg on PATH to write mp4) |

## Run it

```bash
pip install -r requirements.txt

# 1) make test footage + ground truth (or use your own camera, step 3)
python simulate.py --out sim_out --seconds 60 --seed 7

# 2) run the monitor and score it
python conveyor_monitor.py --source sim_out/conveyor_cctv.mp4 --calib sim_out/calibration.json --out run1
python evaluate.py --gt sim_out --run run1

# 3) a real camera
python calibrate.py --source 0 --out line2.json --length 1200 --width 400 --cam-x 300 --cam-y -550
python conveyor_monitor.py --source 0 --calib line2.json --display          # or rtsp://... / a recording
```

Outputs in `--out`: `monitor_output.mp4` (annotated), `count_events.csv` (time, ID, object speed and belt
speed at each count), `frames.csv` (belt speed, state, count and processing time per frame) and
`tracks.csv` (every track, every frame).

## Real-line notes and known limits

* **A featureless belt:** belt speed needs some texture (seams, splices, scuffs). A brand-new, perfectly
  uniform belt needs a few strips of tape or paint marks across it.
* **Identical boxes touching end to end, with no visible seam,** can stay merged from entry to exit and
  count as one. This is the single holdout miss. The fix is a product-length prior ("a blob 2x the
  nominal length counts as 2"), or a small detector trained on the plant's own products.
* **Objects darker than the belt with no colour** (black crates on a black belt) are not segmented by
  brightness or colour. Use edge or depth cues, or a trained detector.
* **Height parallax:** when only an object's lid is visible (the camera position isn't given, or the side
  faces are too dark), speed reads high by about h / camera_height (5-10% here). Mount the camera
  higher or more overhead, and give `camera_xy_mm`.
* **Parameters** are in the `P` dict at the top of `conveyor_monitor.py`. The two that are
  product-specific are `min_thickness_mm` (about 0.35 x the smallest product side) and
  `max_object_len_mm`.
* **Footage:** the demo footage is rendered (see `simulate.py`), so every number can be checked against
  exact ground truth. The same code runs unchanged on a real camera after `calibrate.py`.
