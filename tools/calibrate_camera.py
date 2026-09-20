"""
Reproduce the lens calibration in `calibration/`.

This is a one-off tool, not part of the pipeline. Run it only when the camera or
the capture mode changes:

    python tools/calibrate_camera.py "Camera callibration Video" \
        --out calibration/sjcam_sj4000air_1080p.json

It expects a folder holding footage of a chessboard, optionally with a
`Calibration frames/` subfolder of hand-picked stills, and writes the JSON the
`src.core.camera_calibration` loader reads.

Two traps, both of which cost real time the first time round
------------------------------------------------------------
1. **The fisheye flags moved.** OpenCV 5.0 no longer exposes CALIB_* on
   `cv2.fisheye`; they live on `cv2` and their *values changed*
   (RECOMPUTE_EXTRINSIC is 8388608, not the old 1 << 1). Hard-coding the old
   bits silently fits a degenerate model - it still converges, it just returns
   RMS 63-88 px instead of 0.5. The tell is that several different flag
   combinations return byte-identical results, which is only possible if none of
   them are being honoured. Resolved here by reading the constants by name and
   refusing to run if they are missing.

2. **`findChessboardCornersSB` needs the exhaustive matcher** for the strongly
   tilted, edge-of-frame views - and those are exactly the views that constrain
   the distortion coefficients, since the centre of the frame is nearly
   rectilinear. The fast path found 0 of 26 hand-picked stills; with
   CALIB_CB_EXHAUSTIVE as a fallback it found most of them.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

GX, GY = 6, 4          # coverage grid used for both reporting and view selection
PER_CELL = 6           # sharpest N boards per cell, so one busy corner cannot
                       # dominate the fit


def _flags() -> int:
    """Fisheye calibration flags, by name. Refuse to guess."""
    missing = [n for n in ("CALIB_RECOMPUTE_EXTRINSIC", "CALIB_FIX_SKEW")
               if not any(hasattr(m, n) for m in (cv2.fisheye, cv2))]
    if missing:
        raise SystemExit(
            "this OpenCV (%s) exposes neither cv2.fisheye.%s nor cv2.%s - "
            "do not substitute literal bit values, they are version-specific"
            % (cv2.__version__, missing[0], missing[0]))
    def get(n):
        return getattr(cv2.fisheye, n, None) or getattr(cv2, n)
    return get("CALIB_RECOMPUTE_EXTRINSIC") | get("CALIB_FIX_SKEW")


def detect_board(gray, pattern, src, tag):
    """One board, or None. Records sharpness and centre for later selection."""
    ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, c = cv2.findChessboardCornersSB(
            gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not (ok and c is not None and c.size == pattern[0] * pattern[1] * 2):
        return None
    # cv2 5.0 returns (N, 2); older returns (N, 1, 2). Normalise.
    c = np.asarray(c, np.float64).reshape(-1, 1, 2)
    x, y, bw, bh = cv2.boundingRect(c.astype(np.float32))
    roi = gray[max(0, y):y + bh, max(0, x):x + bw]
    return dict(src=src, tag=tag, corners=c,
                cx=float(c[:, 0, 0].mean()), cy=float(c[:, 0, 1].mean()),
                sharp=float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0)


def collect(base, pattern, stride):
    """Every board found in the stills and the videos under `base`."""
    found, W, H = [], None, None

    stills = sorted(glob.glob(os.path.join(base, "Calibration frames", "*.jpg")))
    for p in stills:
        im = cv2.imread(p)
        if im is None:
            continue
        H, W = im.shape[:2]
        d = detect_board(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), pattern,
                         "still", os.path.basename(p))
        if d:
            found.append(d)
    if stills:
        print("stills: %d/%d boards" % (len(found), len(stills)), flush=True)

    for vp in sorted(glob.glob(os.path.join(base, "*.mp4"))):
        cap = cv2.VideoCapture(vp)
        n0, fi = len(found), 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fi % stride == 0:
                H, W = fr.shape[:2]
                d = detect_board(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), pattern,
                                 os.path.basename(vp), fi)
                if d:
                    found.append(d)
            fi += 1
        cap.release()
        print("%-16s %d boards" % (os.path.basename(vp), len(found) - n0), flush=True)

    if not found:
        raise SystemExit("no boards detected under %s" % base)
    return found, W, H


def coverage(views, W, H):
    g = np.zeros((GY, GX), int)
    for v in views:
        g[min(GY - 1, int(v["cy"] / H * GY)), min(GX - 1, int(v["cx"] / W * GX))] += 1
    return g


def select(found, W, H):
    """
    Drop the blurriest fifth, then spread the rest across the frame.

    Distortion is a function of radius, so a fit fed only centre-of-frame boards
    is unconstrained exactly where the lens bends most. Capping per cell buys
    coverage at the cost of raw view count, which is the right trade here.
    """
    sh = np.array([f["sharp"] for f in found])
    keep = [f for f in found if f["sharp"] >= np.percentile(sh, 20)]
    buckets = {}
    for f in keep:
        buckets.setdefault((min(GX - 1, int(f["cx"] / W * GX)),
                            min(GY - 1, int(f["cy"] / H * GY))), []).append(f)
    sel = []
    for v in buckets.values():
        v.sort(key=lambda z: -z["sharp"])
        sel += v[:PER_CELL]
    return sel, len(buckets)


def fit(views, W, H, pattern, square_mm, flags):
    n = pattern[0] * pattern[1]
    objp = np.zeros((1, n, 3), np.float64)
    objp[0, :, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)

    op = [objp.copy() for _ in views]
    ip = [v["corners"].reshape(1, -1, 2).copy() for v in views]
    K, D = np.zeros((3, 3)), np.zeros((4, 1))
    rms, K, D, rv, tv = cv2.fisheye.calibrate(op, ip, (W, H), K, D,
                                              flags=flags, criteria=crit)
    per = np.array([
        float(np.linalg.norm(
            cv2.fisheye.projectPoints(objp, rv[i], tv[i], K, D)[0].reshape(-1, 2)
            - v["corners"].reshape(-1, 2), axis=1).mean())
        for i, v in enumerate(views)])
    return rms, K, D, per, tv


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="folder of calibration footage")
    ap.add_argument("--out", default="calibration/camera_calibration.json")
    ap.add_argument("--pattern", default="9x6", help="INNER corners, e.g. 9x6")
    ap.add_argument("--square-mm", type=float, default=81.0)
    ap.add_argument("--stride", type=int, default=10, help="sample every Nth frame")
    ap.add_argument("--camera", default="SJCAM SJ4000 Air")
    ap.add_argument("--mount-height-m", type=float, default=4.2672)
    a = ap.parse_args()

    pattern = tuple(int(x) for x in a.pattern.lower().split("x"))
    flags = _flags()

    found, W, H = collect(a.base, pattern, a.stride)
    print("\nTOTAL %d boards, frame %dx%d" % (len(found), W, H))
    g0 = coverage(found, W, H)
    print("detected coverage %d/%d cells" % ((g0 > 0).sum(), GX * GY))

    sel, ncells = select(found, W, H)
    print("selected %d views across %d cells\n" % (len(sel), ncells))

    rms, K, D, per, tv = fit(sel, W, H, pattern, a.square_mm, flags)
    print("pass 1: %3d views  RMS %.4f px  median %.3f  max %.3f"
          % (len(sel), rms, np.median(per), per.max()))

    # one pruning pass: a handful of views carry most of the residual, usually
    # motion-blurred or partially occluded boards that still "detected"
    keep = [v for v, e in zip(sel, per) if e <= np.percentile(per, 88)]
    rms, K, D, per, tv = fit(keep, W, H, pattern, a.square_mm, flags)
    print("pass 2: %3d views  RMS %.4f px  median %.3f  max %.3f"
          % (len(keep), rms, np.median(per), per.max()))
    print("final coverage %d/%d cells" % ((coverage(keep, W, H) > 0).sum(), GX * GY))

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    print("\n=== INTRINSICS (%s, %dx%d) ===" % (a.camera, W, H))
    print("  fx %8.2f  fy %8.2f   (fx/fy %.4f)" % (fx, fy, fx / fy))
    print("  cx %8.2f  cy %8.2f   (offset from centre %+.1f, %+.1f)"
          % (cx, cy, cx - W / 2, cy - H / 2))
    print("  D  k1 %+.5f  k2 %+.5f  k3 %+.5f  k4 %+.5f" % tuple(D.ravel()))
    dist = [float(np.linalg.norm(t)) / 1000.0 for t in tv]
    print("  board distance %.2f-%.2f m (median %.2f) - sanity check on square size"
          % (min(dist), max(dist), float(np.median(dist))))

    # validity radius: the smaller of what the data covers and what the fitted
    # polynomial can still be inverted through
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.core.camera_calibration import invertibility_limit
    pts = np.vstack([v["corners"].reshape(-1, 2) for v in keep])
    covered = float(np.hypot((pts[:, 0] - cx) / fx, (pts[:, 1] - cy) / fy).max())
    limit = invertibility_limit(D.ravel())
    r_max = round(min(covered, limit if limit else covered) - 1e-4, 2)
    print("\n  board coverage reaches r = %.4f" % covered)
    print("  model invertible to   r = %s" % ("%.4f" % limit if limit else "everywhere"))
    print("  -> validity radius      %.2f" % r_max)

    out = dict(
        camera=a.camera, mode="%dx%d" % (W, H), model="fisheye",
        resolution=[W, H], K=K.tolist(), D=D.ravel().tolist(),
        fit=dict(pattern=list(pattern), square_mm=a.square_mm,
                 boards_detected=len(found), views_used=len(keep),
                 rms_px=float(rms), source=a.base, opencv=cv2.__version__,
                 flags=["CALIB_RECOMPUTE_EXTRINSIC", "CALIB_FIX_SKEW"]),
        rig=dict(mount_height_m=a.mount_height_m),
        validity=dict(max_normalised_radius=r_max,
                      note="min(board coverage %.4f, invertibility %s)"
                           % (covered, "%.4f" % limit if limit else "n/a")))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
