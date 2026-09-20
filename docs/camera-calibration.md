# Camera calibration

Every survey uses the same rig — an **SJCAM SJ4000 Air** on a **14 ft (4.267 m)**
tripod — so lens geometry is a one-off measurement, not a per-video problem. The
result is checked into `calibration/sjcam_sj4000air_1080p.json` and read through
`src/core/camera_calibration.py`.

Nothing in the pipeline consumes it yet. It is committed as an asset so the
metric work built on top of it starts from a fixed, reviewed measurement rather
than a number in someone's scratch directory.

## The measurement

| | |
|---|---|
| Model | `cv2.fisheye` (equidistant, 4 coefficients) |
| Board | 9 × 6 inner corners, 81 mm squares |
| Boards detected | 394 (3 videos + 26 hand-picked stills) |
| Views used | 112, after sharpness filtering and per-cell capping |
| **Reprojection RMS** | **0.545 px** |
| Focal length | fx 1199.46, fy 1199.88 px (fx/fy = 0.9997) |
| Principal point | (1049.44, 538.19) — offset (+89.4, −1.8) from frame centre |
| Distortion | k1 −0.11024, k2 −0.06668, k3 +0.23470, k4 −0.23669 |

Sub-pixel RMS on 112 views spread across the frame is a sound fit. The near-unit
`fx/fy` and the small vertical offset of the principal point are independent
sanity checks — both are what a real lens should produce, and neither was
constrained to it.

The horizontal offset of +89 px is larger than it looks: it means the optical
axis is not at the image centre, so **any code that assumes the principal point
is `(W/2, H/2)` is wrong by 89 px** on this camera.

## Points, not images

The conventional use of a calibration is to remap whole frames and run
everything on rectified video. That was rejected:

- a full-frame warp on every frame, for geometry that touches a few dozen
  coordinates;
- it forces a crop-versus-black-corners decision, and on a road scene the frame
  edges are exactly where the far carriageway and the ends of a counting line
  sit;
- it invalidates every detection CSV already on disk.

Instead only the coordinates we actually reason about are corrected — track
points, counting-line endpoints. That costs microseconds, needs no crop, and
**applies retroactively** to detections produced long before the camera was
calibrated. Detection and tracking keep seeing the raw pixels they were tuned
on; only the geometry layer sees corrected coordinates.

## The validity radius, and why it is not optional

`undistortPoints` inverts the model numerically, and this model is not
invertible everywhere. The fitted polynomial

```
theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
```

peaks at `theta = 0.982 rad`, where `theta_d = 0.8224`. Past that peak two
incidence angles map to the same image radius, so **no inverse exists**. The
failure is not gradual:

| normalised radius | round-trip error |
|---|---|
| 0.10 … 0.80 | 0.000 px |
| 0.8224 | — cliff — |
| 0.85 | 8534 px |
| 1.00 | 8419 px |

Exact, then catastrophically wrong, within one sample step. A guard is therefore
mandatory, and `CameraCalibration` refuses to load a JSON whose declared
validity exceeds the computed invertibility limit.

The JSON caps validity slightly tighter at **r ≤ 0.78** — the largest radius any
checkerboard corner actually reached (0.7806). Beyond it the polynomial is
extrapolating from no data even where it remains invertible. That covers **90.2 %
of the frame**; what falls outside is the left and right edges and the corners.

## Validation on traffic footage

The board RMS says the fit is self-consistent. It does not say the model
describes *this* camera on *these* scenes. Two independent checks, on footage the
calibration never saw:

**Trajectory bend** — RMS deviation of a vehicle track from its own best-fit
straight line. Vehicles on a straight road travel straight lines; if they image
as curves, that curvature is the lens.

**Left-versus-right VP agreement** — estimate the road vanishing point from the
left half of the frame and from the right half separately, and measure the angle
between the 3D rays they imply. Fitting a straight-line model to curved lines
makes the two halves disagree.

Measured as an **angle between rays**, not a pixel distance: as undistortion
works, the VP heads toward infinity, and two VPs describing nearly the same
direction can sit tens of thousands of pixels apart. Pixel distance reported a
*regression* where the geometry had in fact improved.

On the RCP site (straight road, single direction):

| | tracks | bend | left-vs-right VP |
|---|---|---|---|
| raw | 332 | 5.22 px | 24.36° |
| **undistorted** | **146** | **1.21 px** | **0.93°** |

Trajectories are 4× straighter and the two halves of the frame agree to under a
degree. That is the calibration working.

### Whole-track rejection beats partial

`undistort_track` rejects a trajectory outright if *any* point falls outside the
validity radius. Keeping the valid portion of a partly-invalid track is
tempting, and measurably worse:

| retention policy | tracks | bend | left-vs-right VP |
|---|---|---|---|
| `min_fraction=1.00` (default) | 146 | **1.21 px** | **0.93°** |
| `min_fraction=0.75` | 376 | 2.82 px | 1.93° |
| `min_fraction=0.50` | 384 | 3.00 px | 1.71° |

Loosening the guard roughly doubles the track count and roughly doubles the
bend. The points removed from a partial track are the ones nearest the frame
edge — the most distorted, and the most informative about where the road points.
What is left is a shorter, blander arc that the line fit handles worse. For
calibration-style estimation, track quality dominates track count.

### Where a single vanishing point does not exist

| scene | raw | undistorted | |
|---|---|---|---|
| RCP (straight road) | 24.36° | **0.93°** | works |
| DAKC | 3.62° | — | only 26 of 103 tracks survive the guard |
| junction | 65.10° | 75.12° | multi-directional |
| roundabout | 46.62° | 71.95° | multi-directional |
| heavy traffic | 75.75° | 81.69° | multi-directional |

The last three are **not calibration failures**. A junction carries traffic in
several directions at once, so there is no single road axis for a whole-frame VP
to converge on; the raw numbers were meaningless too, and the undistorted ones
are meaninglessly different. Estimating a VP **per movement** — reusing the
direction clustering that lane identification already performs — is the route
for those scenes.

DAKC is a different problem: its traffic runs close to the frame edges, so most
of its tracks stray outside r = 0.78 and are rejected. Better board coverage at
high radius would help; so would per-movement estimation on shorter track
segments.

## Reproducing it

```bash
python tools/calibrate_camera.py "Camera callibration Video" --out calibration/sjcam_sj4000air_1080p.json
```

Shoot the board filling different parts of the frame, **especially the corners**
— distortion is a function of radius, so a fit fed only centre-of-frame views is
unconstrained exactly where the lens bends most. Tilt the board; a fronto-parallel
board is degenerate for the focal length.

Two traps, both of which cost real time the first time round:

- **The fisheye flags moved.** OpenCV 5.0 no longer exposes `CALIB_*` on
  `cv2.fisheye`; they are on `cv2`, and their *values changed*
  (`CALIB_RECOMPUTE_EXTRINSIC` is 8388608, not the old `1 << 1`). Hard-coding the
  old bits still converges — at **RMS 63–88 px** instead of 0.5. The tell is
  several different flag combinations returning byte-identical results, which is
  only possible if none are being honoured. The tool now resolves them by name
  and refuses to run if they are missing.

- **`findChessboardCornersSB` needs `CALIB_CB_EXHAUSTIVE`** for strongly tilted
  and edge-of-frame views — which are exactly the views that constrain the
  distortion coefficients. The fast path alone found **0 of 26** hand-picked
  stills.

## Resolution is not transferable

Intrinsics belong to a capture mode, not a camera. The SJ4000 Air also shoots
720p120, and its sensor crop in that mode is not a rescale of the 1080p one, so
these numbers must not be reused there. `load_for(width, height)` returns `None`
on a mismatch; callers are expected to skip metric work rather than guess. A
second calibration run is needed if 720p ever becomes a production mode.

## What this unlocks

With the lens removed and `f = 1199.7 px` known, the remaining calibration is
cheap:

1. VP1 (road direction) from undistorted trajectories — **done** for
   single-direction scenes, needs per-movement estimation elsewhere;
2. horizon from the existing three-wheeler box-height fit;
3. VP2 from orthogonality with VP1 — no edgelet detection needed, because `f` is
   already known;
4. road-plane homography, with absolute scale fixed by the **14 ft mount
   height** rather than by a fitted constant.

Step 4 is what turns pixel measurements into metres, and is the prerequisite for
the LCV/UCV and HCV/MAV length-based subclassification currently parked.
