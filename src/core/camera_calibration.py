"""
Lens calibration for the survey camera, and point-wise undistortion.

Every site is shot on the same rig - an SJCAM SJ4000 Air on a 14 ft tripod - so
the lens geometry is a fixed, one-off measurement rather than something to solve
per video. It lives in `calibration/sjcam_sj4000air_1080p.json`.

Why points and not images
-------------------------
The obvious use of a calibration is to remap whole frames and run the pipeline
on rectified video. That was rejected: remapping costs a full-frame warp on
every frame, forces a crop-versus-black-corners decision, and would invalidate
every detection CSV already on disk.

Undistorting the handful of coordinates we actually reason about instead -
track points, counting-line endpoints - costs microseconds, needs no crop, and
applies retroactively to detections produced long before the camera was ever
calibrated. Detection and tracking keep running on the raw pixels they were
tuned for; only the geometry layer sees corrected coordinates.

The validity radius
-------------------
`cv2.fisheye.undistortPoints` inverts the model numerically, and this model is
not invertible everywhere. The fitted polynomial

    theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)

is monotonic only up to theta = 0.982 rad, where theta_d peaks at 0.822. Past
that peak two different incidence angles map to the same image radius, so no
inverse exists and the solver returns nonsense - it jumps from exact (0.000 px
round-trip) to ~8500 px wrong within one sample step. It is a cliff, not a
slope, which is why a guard is mandatory rather than merely prudent.

The JSON caps validity slightly tighter, at r = 0.78: the largest radius any
checkerboard corner actually reached. Beyond it the polynomial is extrapolating
from no data even where it remains invertible. That covers 90% of the frame;
what falls outside is the left and right edges and the corners.
"""
from __future__ import annotations

import json
import os
from typing import Optional, Sequence, Tuple

import numpy as np

_DEFAULT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "calibration", "sjcam_sj4000air_1080p.json")

_cache: dict = {}


class CameraCalibration:
    """Intrinsics plus the radius beyond which undistortion is meaningless."""

    def __init__(self, data: dict):
        self.data = data
        self.camera = data.get("camera", "unknown")
        self.model = data.get("model", "fisheye")
        self.K = np.asarray(data["K"], dtype=np.float64)
        self.D = np.asarray(data["D"], dtype=np.float64).reshape(-1, 1)
        self.resolution: Tuple[int, int] = tuple(data["resolution"])  # type: ignore

        rig = data.get("rig", {})
        self.mount_height_m = float(rig["mount_height_m"]) if "mount_height_m" in rig else None
        self.max_radius = float(
            data.get("validity", {}).get("max_normalised_radius", 0.78))

        self.fx, self.fy = float(self.K[0, 0]), float(self.K[1, 1])
        self.cx, self.cy = float(self.K[0, 2]), float(self.K[1, 2])
        self._Kinv = np.linalg.inv(self.K)

        limit = invertibility_limit(self.D.ravel())
        if limit is not None and self.max_radius > limit:
            raise ValueError(
                "calibration declares max_normalised_radius %.4f but the "
                "distortion polynomial stops being invertible at %.4f"
                % (self.max_radius, limit))
        self.invertibility_limit = limit

    # -- geometry -------------------------------------------------------

    def normalised_radius(self, pts) -> np.ndarray:
        """Distance from the principal point, in focal-length units."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        return np.hypot((p[:, 0] - self.cx) / self.fx,
                        (p[:, 1] - self.cy) / self.fy)

    def in_valid_region(self, pts) -> np.ndarray:
        """Boolean mask: which points the calibration can actually correct."""
        return self.normalised_radius(pts) <= self.max_radius

    def undistort_points(self, pts):
        """
        Map distorted pixel coordinates into the ideal pinhole frame.

        Returns `(out, valid)`. Points outside the validity radius come back as
        NaN with `valid` False rather than as a plausible-looking wrong number,
        because a silently wrong coordinate does far more damage downstream than
        a missing one. Any non-finite result inside the nominally valid region
        is demoted the same way.
        """
        import cv2  # local: this module must import where cv2 is absent

        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        valid = self.in_valid_region(p)
        out = np.full(p.shape, np.nan, dtype=np.float64)
        if not valid.any():
            return out, valid

        src = p[valid].reshape(-1, 1, 2)
        if self.model == "fisheye":
            u = cv2.fisheye.undistortPoints(src, self.K, self.D, P=self.K)
        else:
            u = cv2.undistortPoints(src, self.K, self.D, P=self.K)
        u = u.reshape(-1, 2)

        finite = np.isfinite(u).all(axis=1)
        idx = np.flatnonzero(valid)
        out[idx[finite]] = u[finite]
        if not finite.all():
            valid = valid.copy()
            valid[idx[~finite]] = False
        return out, valid

    def undistort_track(self, pts, min_fraction: float = 1.0) -> Optional[np.ndarray]:
        """
        Undistort a whole trajectory, or reject it entirely.

        Trajectories are all-or-nothing by default. Dropping points from the
        middle of a track leaves a gap that biases any line fitted through it,
        and a track straying outside the validity radius has spent time in the
        region the calibration never saw. Rejecting it is honest; patching it is
        not. Loosen `min_fraction` only where a partial trajectory is genuinely
        usable.
        """
        out, valid = self.undistort_points(pts)
        if valid.size == 0 or valid.mean() < min_fraction:
            return None
        return out if valid.all() else out[valid]

    def ray(self, pts) -> np.ndarray:
        """
        Unit direction in camera coordinates for undistorted image points.

        Use this to compare vanishing points. Two VPs far outside the frame can
        sit thousands of pixels apart while describing almost the same
        direction, so pixel distance is the wrong metric; the angle between
        their rays is bounded and physically meaningful.
        """
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        h = np.concatenate([p, np.ones((len(p), 1))], axis=1)
        d = h @ self._Kinv.T
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return d / np.where(n > 1e-12, n, 1.0)

    def __repr__(self) -> str:
        return ("CameraCalibration(%s, %dx%d, %s, f=%.1f px, r_max=%.2f)"
                % (self.camera, self.resolution[0], self.resolution[1],
                   self.model, 0.5 * (self.fx + self.fy), self.max_radius))


def invertibility_limit(D: Sequence[float]) -> Optional[float]:
    """
    Largest image radius at which the fisheye polynomial can still be inverted.

    theta_d(theta) must be strictly increasing for an inverse to exist. Find
    where it first stops increasing and return theta_d there; None if it is
    monotonic across the whole plausible range.
    """
    k = np.asarray(D, dtype=np.float64).ravel()
    if k.size < 4:
        return None
    th = np.linspace(1e-6, np.pi / 2, 200000)
    td = th * (1 + k[0] * th ** 2 + k[1] * th ** 4
               + k[2] * th ** 6 + k[3] * th ** 8)
    falling = np.flatnonzero(np.diff(td) <= 0)
    if falling.size == 0:
        return None
    return float(td[falling[0]])


def load(path: Optional[str] = None) -> CameraCalibration:
    """Load and cache the calibration. Raises if it is missing or malformed."""
    p = os.path.abspath(path or _DEFAULT)
    if p not in _cache:
        if not os.path.exists(p):
            raise FileNotFoundError("camera calibration not found: %s" % p)
        with open(p, "r", encoding="utf-8") as fh:
            _cache[p] = CameraCalibration(json.load(fh))
    return _cache[p]


def load_for(width: int, height: int,
             path: Optional[str] = None) -> Optional[CameraCalibration]:
    """
    Calibration for a given frame size, or None if it does not apply.

    Intrinsics are resolution-specific. The camera also shoots 720p120, and its
    sensor crop in that mode is not a simple rescale of the 1080p one, so the
    1080p numbers must not be reused there. Callers get None and are expected to
    skip metric work rather than guess.
    """
    cal = load(path)
    return cal if tuple(cal.resolution) == (int(width), int(height)) else None
