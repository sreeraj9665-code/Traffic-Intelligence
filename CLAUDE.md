# TrafficVision AI — working notes for Claude

Fixed-camera Indian traffic counting. Pipeline:

```
detection (YOLOv11 / RT-DETR)  ->  tracking (selectable adapters)
  ->  lane identification  ->  counting  ->  classification  ->  reports
```

PySide6 desktop app, Windows-oriented. Entry point `main.py` -> `src/app.py` ->
`SetupWizard` -> `MainWindow`. 14 vehicle classes loaded from `uvh_classes.txt`.

**Active work: the counting band.** Read `docs/counting-band-handoff.md` before
touching anything in the counting path — it carries the established facts, the
decisions already taken, what is built, and what is next. Do not re-derive them.

---

## Hard rules

1. **Do not modify detection, tracking, the tracker adapters, or lane
   identification.** Counting and classification consume their output.
2. **Existing counting behaviour is calibrated.** The benchmark suite, accuracy
   metrics and ground-truth comparisons are all measured against line-crossing
   behaviour. It must not change unless the band is explicitly switched on.
3. **Implement what is specified.** No extra algorithms, no alternative
   approaches, no unrequested validation. Disagreements go to the user as open
   questions — do not silently substitute your own judgement.
4. **Plan before implementing** for anything beyond a small fix, and stop for
   approval.

## The inertness gate

`tests/test_counting_band.py::TestBandOffIsInert` compares the live counting
engine against `tests/baseline/counting_engine_pre_band.py` — a frozen copy of
the engine as it stood before the band — and asserts the seven counting summary
keys are identical with the band off.

```
python -m unittest tests.test_counting_band -v
```

If that fails, counting has regressed. It is not a test to update; it is the
guarantee that historical benchmark numbers stay comparable. The baseline file
carries a do-not-edit header and means it.

The seven keys, assembled in `video_manager.VideoWorker.run`:
`line_summary`, `line_class_counts`, `forward_class_counts`,
`reverse_class_counts`, `total_line_crossings`, `total_forward_crossings`,
`total_reverse_crossings`.

## Counting path, by file

| File | Role |
|---|---|
| `src/core/counting_engine.py` | `CountingLine` / `CountingZone` / `CountingEngine`. Band is opt-in via `band_half_width=`; `_update_line()` is the untouched legacy crossing path |
| `src/core/counting_band.py` | band geometry, `TrackBandEvidence`, sliver samples |
| `src/core/count_decision.py` | `decide()` -> COUNT / REJECT / UNCERTAIN, score, reasons. All thresholds and weights live here |
| `src/core/duration_baseline.py` | per-`(lane, direction)` rolling duration windows, robust z |
| `src/utils/geo_utils.py` | `line_side`, `signed_perp_offset`, `line_unit_normal`, `projection_param` |

`counting_engine.update()` is driven from three places: `video_manager.py:228`,
`benchmark_manager.py:373`, `camera_manager.py:75`.

**Downstream consumers duck-type the line objects** — `accuracy_engine`
(`.name`, `.forward_class_counts`, `.reverse_class_counts`, `.total_count`) and
`ground_truth_manager` (`.name`, `.p1`, `.p2`, `.direction`). That surface must
not change shape. The band is a *member* of `CountingLine`, never a subclass,
for exactly this reason. `analytics_engine` consumes nothing from counting.

## Things that will bite you

- **Lane assignment does not exist during the per-frame loop.**
  `LaneDetector.detect_lanes` is called only from `benchmark_manager.py:486`,
  after the video loop, on the completed detections log. On the plain video and
  camera paths there is no lane at all. Rule: `lane_id is None` ->
  `duration_check_active = False`, reason `"no_lane"`. Never pool into one
  bucket — that mixes populations the design exists to separate.
- **The band detects by point-in-region; the line detects by segment-crossing.**
  A band thinner than the per-frame displacement is jumped clean over and the
  vehicle is never evidenced. At the 0.90 traversal threshold you need
  `h >= step / (2 * (1 - threshold))`, i.e. **~5x the fastest per-frame step**.
- `SimpleTracker.history` is capped at 50 points and wiped on deregistration, so
  the band keeps its own track-lifetime registry rather than asking the tracker.
- `benchmark_manager.py:307` clones counting lines positionally and drops any
  attribute not in the first four args — band config must be carried explicitly
  when that path is wired.
- `ProjectManager.data["counting_lines"]` is declared but never read or written.
  Counting-line persistence does not exist yet.

## Vehicle subclassification

`LCV` -> LCV/UCV and `Truck` -> HCV/MAV, by a length measured against the
two-wheelers passing the same patch of image. No calibration involved. Full
background in `docs/vehicle-subclassification.md`.

| File | Role |
|---|---|
| `src/core/vehicle_scale.py` | `LocalScaleReference` (probe field + query), `measure_tracks` |
| `src/core/subclassification.py` | thresholds, quality gates, `run()` over a detection log |
| `src/core/rbml_classification.py` | `aggregate(class_counts, subclasses)`, `category_for()` |

Rules that are not negotiable, because the data says so:

- **Two-wheeler is the only probe class.** Phase 0 tested three-wheelers and
  rejected them: their width leaks into the box and implies a px-per-metre
  15-25% higher, varying 0.95x to 1.45x across the frame. Do not add a second
  probe. Do not average across classes.
- **UCV < 6 m, LCV >= 6 m, HCV < 12 m, MAV >= 12 m** - the operator's physical
  definitions. UCV is the SMALLER vehicle, which is the reverse of the order
  the categories are usually listed in; it was implemented backwards once and
  `test_ucv_is_the_smaller_vehicle` now locks the direction.
- **The thresholds are physical metres; our measurement is not.** Lengths are a
  ratio to a local ruler, biased by viewing angle as
  `(cos + (W/L)*sin) / (cos + (W/L)_2W*sin)`. Wider-than-2W reads long (3W:
  3.0-3.5 vs 2.6 true), narrower reads short (MAV about -15%). So the current
  cuts under-detect MAV and over-detect UCV by a predictable amount. Left
  uncorrected deliberately - fixing it needs a per-site theta. Ordering
  survives; absolute accuracy does not.
- **Unmeasured means unmeasured.** A vehicle failing any gate goes to an
  `(unmeasured)` row, never to a side of the threshold. `aggregate()` computes
  the residue rather than accepting it, so the rows always sum back to the
  detector count. `TestRbmlAccounting` locks this.
- **It runs post-loop**, over the same completed detection log lane
  identification uses, in both `video_manager` and `benchmark_manager`. It does
  not need the counting band and works on CSVs predating the feature.

## Camera calibration

`calibration/sjcam_sj4000air_1080p.json` holds the fisheye intrinsics for the
survey rig (SJCAM SJ4000 Air, 14 ft tripod, 1080p). Read it through
`src/core/camera_calibration.py` -- never parse the JSON by hand, and never
assume the principal point is the frame centre, because on this camera it is
89 px off. Full background in `docs/camera-calibration.md`.

Nothing in the pipeline consumes it yet. Two rules if you start:

- **Undistort points, not frames.** Detection and tracking run on raw pixels;
  only the geometry layer sees corrected coordinates. This is what lets the
  calibration apply retroactively to detection CSVs already on disk.
- **The validity radius is not advisory.** The fitted polynomial is not
  invertible past r = 0.8224, and `undistortPoints` goes from exact to ~8500 px
  wrong in one step. `undistort_points` returns NaN outside r = 0.78 and
  `undistort_track` rejects the whole trajectory; both are deliberate. Loosening
  `min_fraction` roughly doubles the track count and roughly doubles the
  trajectory bend.

Intrinsics belong to a capture mode, not a camera. `load_for(w, h)` returns None
for anything that is not 1080p; 720p120 needs its own calibration run.

## Environment

Windows, Python 3.10, CUDA optional. `requirements.txt` now declares `scipy` and
`scikit-learn`, which the lane clustering pipeline has always imported.

`Results/`, `*.mp4`, model checkpoints and `*.tvproj` are gitignored — detection
CSVs are not in the repo. `tools/phase0_feasibility.py` is a read-only
diagnostic that runs over them.

Tests needing `torch` / `cv2` / `psutil` fail to import where those are absent;
that is pre-existing and unrelated to the band. `tests/test_counting_band.py`
substitutes the two `src`-level modules it needs when the heavy deps are
missing, and uses the real ones when they are present.
