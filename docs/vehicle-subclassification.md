# Vehicle subclassification: LCV/UCV and HCV/MAV

RBML needs `LCV` split into **LCV / UCV** and `Truck` split into **HCV / MAV**.
Both splits are by vehicle size, which the detector does not report. This is how
the size is recovered.

## The idea

Measure every vehicle against the **two-wheelers that passed through the same
patch of image**.

```
measured_length_m = 2.0 m  x  box_width / local_median_2W_box_width
```

No camera calibration, no homography, no vanishing points. The number is a
**ratio to a local ruler**, and the 2.0 m is only the unit it is expressed in.

This matters because the alternative — recovering a metric ground plane — needs
a horizon estimate that does not currently work (the three-wheeler box-height
fit gives R² 0.20–0.73 with 27–67 px residuals; see
[`camera-calibration.md`](camera-calibration.md)). The local-ruler approach
sidesteps the whole problem, and Phase 0 had already shown it viable: every
Truck and LCV track passes through image cells holding a median of 52–614
two-wheeler tracks, essentially never fewer than three.

## Why local, and how local

Phase 0 measured a **6.6× spread in pixels-per-metre across a single frame**,
and two-wheeler box width running 97 → 167 → 220 → 223 → 155 → 160 px along one
fixed image row. A reference pooled over a lane, a row, or a frame is
meaningless.

So the estimator:

- indexes probe observations in a k-d tree over image (x, y);
- takes the **k = 24** nearest, capped at **8% of the frame diagonal** (~176 px);
- requires them to come from at least **5 distinct probe tracks**, so one
  two-wheeler loitering cannot define a neighbourhood;
- takes a **distance-weighted median**, so nearer references count for more;
- **refuses to answer** when any of that fails, rather than returning a number.

Each observation of a target vehicle is scaled by the references nearest to
*it*, and the track's length is the median over its own observations. Measuring
per observation rather than once per track is what keeps the reference local — a
vehicle crossing the frame passes through wildly different scales, and a single
whole-track estimate would average them into something belonging to no place in
particular.

Observed median reference distance on real footage: **3–19 px**.

## Why two-wheelers only

Phase 0 evaluated three-wheelers as a second probe and rejected them: twice as
wide, and at these viewing angles that width leaks into the box, implying a
pixels-per-metre 15–25% higher than two-wheelers do and varying 0.95× to 1.45×
across the frame. **Do not add a second probe class. Do not average across
classes.**

## Why box width

Across thirteen sites, measured verticality (`|dy|/(|dx|+|dy|)` of net travel)
runs 0.02–0.47 — nine side-on, three oblique, **none head-on**. The horizontal
extent of the box is the length-bearing dimension on this footage.

The same quantity measures the probe and the target, so the systematic part of
the perspective bias divides out. What remains is the class-dependent part,
which is why results are **measured metres**, not metres.

## Validation

Six sites, existing OC-SORT detection CSVs, no GPU re-run.

| site | coverage | 2W | 3W | Hatch | Sedan | SUV | LCV | Truck | Bus |
|---|---|---|---|---|---|---|---|---|---|
| RCP | 67% | 2.00 | 3.40 | 4.47 | 4.58 | 4.92 | 6.03 | 7.93 | – |
| 5min5sec | 80% | 2.00 | 3.09 | 4.09 | 4.44 | 4.71 | 4.34 | 4.20 | 5.18 |
| 3min22sec | 74% | 2.01 | 3.01 | 4.12 | 4.13 | 4.45 | 3.72 | 6.80 | – |
| heavy | 78% | 2.00 | 3.08 | 4.13 | 4.49 | 4.53 | 5.33 | 7.65 | 10.45 |
| left+right | 82% | 2.01 | 3.26 | 4.26 | 4.41 | 4.28 | 5.10 | 5.83 | – |
| DAKC | 79% | 2.00 | 3.51 | 3.98 | 4.21 | 4.68 | 5.37 | 6.85 | 9.13 |

**Ordering is monotonic on five of six sites** — 2W < 3W < Hatchback < Sedan <
SUV < LCV < Truck < Bus. Monotonicity is the only property the thresholds
actually need, and it is the property Phase 0 predicted would survive.

**Three-wheelers are the real check.** They are not the probe, so their
measurement is independent, and their true length is known (2.6 m). They come
out at **3.0–3.5 measured metres** on every site — consistently ~20–35% long,
exactly as Phase 0 predicted for a vehicle with W/L = 0.54 at these viewing
angles. Depth drift of the three-wheeler median across near/mid/far thirds of
the frame:

| site | 3W depth drift |
|---|---|
| 3min22sec, heavy | 3% |
| RCP, 5min5sec | 4% |
| left+right | 7% |
| DAKC | 22% (only 17 tracks) |

A global or row-pooled reference could not do this. **Two-wheeler self-measure
is 2.00 with IQR ±0.05**, confirming the reference field is smooth rather than
noisy.

### Where it degrades

**5min5sec (the roundabout) breaks ordering** — LCV 4.34 and Truck 4.20 both
fall below SUV 4.71. Vehicles are turning, so viewing angle varies through the
manoeuvre and box width stops tracking length. Roundabouts are the known weak
case.

**Measured-metre scales differ between sites.** Truck medians of 7.93 and 4.20
on two videos, from viewing-angle differences alone. A single fixed threshold
across sites is a real limitation, not a rounding error.

## Thresholds

The operator defines these as hard **physical** lengths:

| category | definition |
|---|---|
| **UCV** | < 6 m |
| **LCV** | ≥ 6 m |
| **HCV** | < 12 m |
| **MAV** | ≥ 12 m |

**UCV is the smaller vehicle and LCV the larger** — the reverse of the order the
categories are usually listed in. This was implemented backwards until the
definitions were confirmed; `test_ucv_is_the_smaller_vehicle` now locks it.

### The bias, and its direction

Because the thresholds are physical and our measurement is not, the gap between
them is a quantifiable error. From `apparent = L·cosθ + W·sinθ`:

```
measured / true  =  (cosθ + (W/L)·sinθ) / (cosθ + (W/L)_probe·sinθ)
```

A vehicle wider relative to its length than a two-wheeler reads long; a narrower
one reads short. The data agrees, in the right direction:

| class | W/L | true | measured | reads |
|---|---|---|---|---|
| Three-wheeler | 0.54 | 2.6 m | 3.0–3.5 | **+15–35%** |
| Truck | 0.31 | – | – | ~neutral |
| Bus | 0.23 | 10–12 m | 9.1–10.5 | **short** |
| MAV | 0.17 | – | – | **shortest** |

At the viewing angles Phase 0 fitted (~49°), a multi-axle vehicle reads about
**−15%**. A real 12 m MAV therefore measures nearer 10.2, falls below the 12.0
cut, and is labelled HCV.

**So the current thresholds under-detect MAV and over-detect UCV, by a
predictable amount.** They are left at the physical values deliberately:
correcting the bias needs a per-site estimate of θ, which is a change to make
explicitly rather than silently. Two routes exist when it is wanted — calibrate
the correction from three-wheelers, whose 2.6 m is known, or measure true metres
from a metric depth model.

`HCV_MAV_THRESHOLD_M` also remains **unvalidated**: the available footage
contains no multi-axle vehicles at all. On RCP it labels 37 of 39 measured
trucks HCV.

## Unmeasured vehicles are not guessed

A vehicle that fails any gate — no probe nearby, references too far, local scale
unstable, too few unclipped observations — lands in a separate **`(unmeasured)`**
row. It is never pushed to whichever side of the threshold looks more likely.

The rows always sum back to the detector class count:

```
LCV   + UCV + "LCV / UCV (unmeasured)"   == detector LCV count
HCV   + MAV + "HCV / MAV (unmeasured)"   == detector Truck count
```

`rbml_classification.aggregate()` computes the residue rather than accepting it,
so it cannot drift out of step, and it clamps an over-claiming subclass count to
the detector total. `tests/test_subclassification.py::TestRbmlAccounting` locks
this.

Typical skip reasons on RCP: `all_boxes_clipped` 13, `too_few_referenced_samples`
16, out of 109 tracks considered.

## Where it runs

Post-loop, over the completed detection log, in both paths:

| path | call site |
|---|---|
| video | `video_manager.py`, beside the lane-detection block |
| benchmark | `benchmark_manager.py`, before lane identification |

It needs every two-wheeler in the video to build the reference field, so it
cannot run inside the per-frame loop — same constraint as lane identification,
and it reuses the same detection log. It does **not** need the counting band,
and works on detection CSVs produced before this feature existed.

Results land in `summary["subclassification"]` as `{by_track, counts,
unmeasured, results, stats}`, consumed by `report_generator.build_tables`.

## Reporting

- **PDF §2** RBML table now carries LCV, UCV, HCV, MAV and two `(unmeasured)`
  rows, with threshold provenance in the footnotes.
- **PDF §2a** measurement provenance: probe counts, coverage, median reference
  distance, thresholds, and the longest 25 measured vehicles.
- **Excel "Vehicle Lengths"** every measured *and* unmeasured track with its
  length, reference distance, local spread and skip reason.
- **Lane × RBML** resolves each crossing through its track's subclass.

## Open questions

1. **Is MAV defined by axle count rather than length?** "Multi-Axle Vehicle"
   suggests it is. If so, length is a proxy and visual axle counting would be
   the direct measurement. This outranks any further tuning here.
2. **Is any footage available containing multi-axle vehicles?** Without it
   `HCV_MAV_THRESHOLD_M` cannot be validated by any method.
3. **Should the threshold be per-site?** Measured-metre scale varies with
   viewing geometry; a fixed cut point across sites is currently assumed.
4. **Should roundabout footage be excluded** from subclassification, given
   ordering breaks there?
