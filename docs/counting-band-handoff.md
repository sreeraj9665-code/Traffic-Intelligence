# Counting band — session handoff

State carried over from the remote session that built the band, so local work can
resume without re-deriving anything. Everything in **Established facts** is
settled: do not re-litigate or re-measure it.

Branch: `claude/kind-allen-jwn5bm`. Commits `01d20e7`, `35fe8a6`, `cc451af`.

---

## Why the band exists

Counting was binary. A user draws a directional line A->B; a track counts when
the segment between its previous and current position intersects that line, with
`counted_ids` preventing a second count. Bounding-box jitter around the line
makes a vehicle appear to cross early, late, or several times.

Three ideas, built as one thing because they are one thing:

1. **Counting band** — the drawn line becomes the centre of a finite-width band;
   traversal is a percentage, not a yes/no intersection.
2. **Track duration validation** — how long a track existed is a second,
   independent piece of evidence about whether it is a real vehicle.
3. **Combined decision** — the verdict comes from both signals together.

The shape matters more than this phase's logic. A fourth idea is coming: a
per-track confidence score folding in detection confidence, track continuity,
direction consistency, lane consistency and ReID evidence.

```
track observed over its lifetime
        |
evidence record accumulates       <- band traversal, duration, room for more
        |
decision function reads the record
        |
COUNT | REJECT | UNCERTAIN   + score + reasons
```

Adding a signal must mean adding a field to `TrackBandEvidence` and a term to
`count_decision` — never restructuring the counting engine. The three-way verdict
and the `reasons` list exist from day one even though nothing lands in UNCERTAIN
without a lane.

---

## Established facts (Phase 0, answered on real data — do not re-run)

Audit ran on three real detection CSVs: one 7 min 42 s file and two 1-minute
files, all 1080p/30fps.

**Geometry.** The road runs across the frame. Median per-track horizontal
displacement is 1186–1497 px against 26–405 px vertical, so vehicles are seen
side-on to side-front, not head-on. **Bounding-box width is the length-bearing
dimension.**

**Width contamination is real and quantified.** Apparent box width behaves like
`L·cosθ + W·sinθ` for viewing angle θ; solving back from the data gives roughly
49° and 75° in these clips.

| class | W/L | reads | measured | true |
|---|---|---|---|---|
| Three-wheeler | 0.54 | LONG | 3.0–3.4 m | 2.6 m |
| Truck | 0.31 | slightly short | | |
| Bus | 0.23 | SHORT | 7.5–9.7 m | 10–12 m |
| MAV | 0.17 | shortest of all | | |

Two binding consequences:

- **Thresholds are in measured metres, not physical metres.** A multi-axle
  vehicle is the most elongated thing on the road and is compressed hardest, so a
  real 14 m MAV measures well under 12 m. Keep 6.0 / 12.0 as named constants,
  documented as provisional measured-metre values.
- **The bias is monotonic.** A longer vehicle always measures longer at the same
  image location, so class separation survives even though absolute accuracy
  does not.

**Distributions.** Truck lengths are a single population, no bimodality, no
shoulder, maximum 9.0 m. The footage owner confirmed these clips genuinely
contain no multi-axle vehicles — a property of the sample, not a failure of the
method. `HCV_MAV_THRESHOLD_M` cannot be calibrated from this data and must be
marked provisional in code with a comment saying why. At its current value it
labels 100% of trucks HCV, which is correct for this footage. LCV ranges
2.5–8.1 m; the 6 m threshold cuts a continuous distribution, not a gap, and the
values overlap hatchbacks and sedans.

**Probes.** Every Truck and LCV track visited image cells containing a median of
52–614 two-wheeler tracks, essentially none below three. Tier 1 near-neighbour
selection will succeed almost always; be strict about the neighbourhood rather
than generous.

**Scale is local.** Apparent size varies more than 2x at constant image row —
two-wheeler box width measured 97 -> 167 -> 220 -> 223 -> 155 -> 160 px across
the frame at a fixed row — and px-per-metre spreads 6.6x across the scale map.
**Any reference pooled over a lane's full extent is meaningless.** Scale must be
local in both x and y.

**Probe class: Two-wheeler only.** Three-wheelers were evaluated as a second
probe and rejected: twice as wide, that width leaks into the box at this viewing
angle, and they imply a px-per-metre 15–25% higher than two-wheelers do, varying
0.95x to 1.45x across the frame. Mixing them makes every estimate drift with
whichever class happened to be nearby. Do not add a second probe class. Do not
average across classes.

---

## Decisions taken

**The lane rule** (this replaced an earlier contradictory design):

```
lane_id is None  ->  duration_check_active = False, reason "no_lane"
```

Lane assignment is post-hoc and does not exist in the per-frame loop, so the
plain video and camera paths have no lane. Rather than pool into one bucket and
mix populations silently, no lane means no duration check. The band still
accumulates evidence, computes `max_progress`, counts on traversal, and records
duration as a raw number. `"no_lane"` is kept distinct from
`"window_too_small"`: "couldn't check" is not the same finding as "not enough
history yet". Three paths fall out of one rule:

- Benchmark path — lanes exist post-loop, duration check active, full verdict.
- Plain video — no lanes, check inactive, band still gives jitter-resistant
  counting, which is most of the value.
- Live camera — same. The band is **not** defaulted off here.

**Other decisions:**

| # | Decision |
|---|---|
| 1 | Duration window is **last-N traversals** (30), min 15 before arming. A time window on a quiet lane holds two traversals and disables the check permanently. Per-bucket window size goes in the run summary |
| 2 | `h` in **absolute pixels**, default 0 (= band off). A drawn line crosses several lanes and px-per-metre spans 6.6x, so a single lane-relative scalar is ill-defined. A varying-width band is a different feature |
| 3 | Provisional count on traversal, reconciled at finalisation. Log verdict changes; net reconciliation delta per line in the summary. Withdrawals that would drive a counter negative **raise**, never floor |
| 4 | Persist nothing this phase. `data["counting_lines"]` is dead, so band persistence is new scope and not on the critical path — band and line run simultaneously in one run, so A/B comparison uses the same drawn line |
| 5 | Segmented tracks: lane at the **moment of band traversal**, not modal lane (modal can name a lane the vehicle was never in while crossing) and not exclusion (discards real traversals). Traversal frame in no segment -> `lane_id = None` -> no duration check |
| 6 | `h = 0` delegates to the line path — a zero-thickness band has coincident faces, so progress is undefined rather than degenerate. Delegation reproduces current behaviour exactly *because it is* current behaviour |

---

## Built (commit `cc451af`)

```
NEW  src/core/count_decision.py      verdicts, reasons, thresholds, weights, decide()
NEW  src/core/duration_baseline.py   per-(lane,direction) windows, robust z
NEW  src/core/counting_band.py       geometry, evidence, sliver samples
NEW  tests/test_counting_band.py     27 tests including the inertness gate
NEW  tests/baseline/                 frozen pre-band engine
MOD  src/utils/geo_utils.py          line_unit_normal, signed_perp_offset, projection_param
MOD  src/core/counting_engine.py     opt-in band dispatch; legacy body untouched
```

**Band geometry.** `n` is the unit normal of A->B. For a track point P the signed
offset is `d = dot(P - A, n)`. Progress runs 0 at the entry face to 1 at the exit
face in the locked direction: `(d+h)/(2h)` travelling in `+n`, `(h-d)/(2h)` in
`-n`, clamped. `max_progress` is monotonic — jitter reducing instantaneous
progress never reduces it. `final_progress` and `exit_face` are recorded as
evidence and **deliberately not acted on**.

`line_side()` is already the signed perpendicular offset: expanding it gives
`dot(P - A, (-dy, dx))`, so dividing by the segment length yields the true
distance while inheriting the existing sign convention by construction rather
than restating it. That same normal is what `draw_detections` renders as the FWD
arrow.

**Direction is locked before entry** from net pre-entry displacement projected on
`n`, and never recomputed inside. `direction_cleanliness` = |net| / total path.
A track already inside the band on its first observed frame has no pre-entry
window: `entered_mid_band = True`, recorded, never silently normalised.

**The sliver** is a first-class field of the evidence record: every frame with
`|progress - 0.5| <= s` (default 0.05) contributes frame index and full box.
Subclassification consumes the record; it must not reach into band internals.

**Decision ladder:**

```
max_progress < TRAVERSAL_THRESHOLD    -> REJECT    "not_traversed"
duration check active and z <= -Z     -> UNCERTAIN "short_track"
otherwise                             -> COUNT
```

Constants: `TRAVERSAL_THRESHOLD = 0.90`, `DURATION_Z = 3.5`,
`SLIVER_HALF_WIDTH = 0.05`, `DURATION_WINDOW = 30`, `DURATION_MIN_WINDOW = 15`.
Score weights `traversal 0.60 / duration 0.25 / direction 0.15`, normalised by
their own sum so a new term does not rescale the existing ones.

Duration uses robust statistics: `med = median(window)`,
`mad = 1.4826 * median(|window - med|)`, `z = (duration - med) / mad`. One-sided
— an unusually long track is never evidence against a count. Nothing is flagged
merely for being below average.

Two departures from the approved plan, both made during the build:

- The traversal threshold is read as `count_decision.TRAVERSAL_THRESHOLD`, not a
  `from`-import, because a copy bound at import time lets band and decision drift.
- Finalisation walks an explicit open-set, so per-frame cost is O(live tracks),
  not O(all tracks ever seen).

---

## Findings from the build

**The band's detection model differs from the line's.** The line tests whether
the *segment* between consecutive track points crosses it, catching crossings
that happen between samples. The band tests whether a *sampled point* lies
inside it. A band thinner than the per-frame step is jumped over entirely and the
vehicle is never evidenced. At `h = 1px` against 12–14 px/frame motion, the band
counted 2 where the line counted 5 — four vehicles produced no record at all.

This was **not** fixed with interpolation; that would be an unrequested
algorithmic change. It is encoded as `test_band_thinner_than_step_is_jumped`.

**Consequence for choosing `h`:** a genuine full traversal ceilings at roughly
`1 - step/(2h)`, because the last in-band sample sits short of the exit face. At
`h = 25px` with 12–14 px/frame, five of six vehicles were REJECTed as
`not_traversed` — three of them having exited through the **exit face** with
`final_progress` 0.74–0.82, i.e. unambiguous complete traversals.

```
h >= step / (2 * (1 - TRAVERSAL_THRESHOLD))
```

At the 0.90 default that is **5x the fastest per-frame displacement**. Measured
on the synthetic scenario (line reference = 5):

| h | h/step | band count |
|---|---|---|
| 12 | 0.9 | 1 |
| 25 | 1.8 | 1 |
| 35 | 2.5 | 2 |
| 50 | 3.6 | 4 |
| 70 | 5.0 | 4 |

`exit_face == "exit"` is exactly the evidence that would resolve this, and it is
in the record. Acting on it is the user's call, not an implementation decision —
the spec says record `final_progress` and exit face and propose nothing.

---

## Next, in order

1. **Lane-aware finalisation pass.** Evidence accumulates online; verdicts
   finalise per-track on disappearance (already implemented) and, on the
   benchmark path, after `detect_lanes` has run so lanes are known. Replay
   traversals in completion order so the rolling window stays causal.
2. **Diagnostics export** — one row per `(track, band)` with the full evidence
   record; `TrackBandEvidence.to_dict()` already produces it. Plus a per-run
   summary with, as headline numbers:
   - **mid-band entry rate** — fraction of evidenced tracks with
     `entered_mid_band = True`. `get_trails` only emits once
     `hit_streak >= min_hits`, so a fast vehicle's first trail point can already
     be inside a thick band. A high fraction means `h` is too large for the
     vehicle speeds and `min_hits` at that site. This is the number that says
     whether a chosen `h` is usable.
   - **fragmentation count** — pairs of REJECT records on the same band with
     adjacent frame spans and complementary progress ranges. This is the band's
     worst regression versus the line (track lost inside the band, reacquired
     with a new id, unfixable without ReID). It must be a number per run, because
     it decides whether the band is a net gain.
   - counted / uncertain / rejected broken down by reason, lane and direction;
     per-bucket duration window sizes; ambiguous-lane track count; net
     reconciliation delta per line.
3. **Rendering** — two faces plus the drawn centre line, in
   `image_utils.draw_detections`. The interactive canvas renders the annotated
   frame, so it comes free.
4. **UI control** for `h` in `video_view._on_roi_or_line_created`, plus carrying
   band config through the `benchmark_manager.py:307` clone.

Then subclassification, which consumes the sliver samples.

## Open items for the user

- Whether `VideoWorker.run` should call `detect_lanes` post-loop so the plain
  video path gets full three-way verdicts. Raised as a scoped proposal with a
  cost; explicitly **not** to be built without a decision.
- Whether the 6.0 m and 12.0 m thresholds match the vehicle mix once footage with
  multi-axle vehicles exists.
- Whether `bicycle` should be excluded from probes explicitly.
- The `exit_face` question above, once real numbers exist.

## Do not build

ReID or identity recovery. The full multi-signal confidence score (structure
only, two signals populated). Vehicle subclassification (provide sliver samples
and stop). Automatic placement of lines or bands from lane geometry. Any rule
about genuine reversals versus jitter. Clustering to discover whether HCV and
MAV populations exist — fixed thresholds were chosen instead; if the data
suggests otherwise, raise it, do not implement it.
