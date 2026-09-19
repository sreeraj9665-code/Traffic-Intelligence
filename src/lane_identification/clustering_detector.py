"""
Advanced Automatic Lane Identification Engine using
Movement Agglomerative Clustering and Lateral Tied-Variance Gaussian Mixture Models (GMM).

Pipeline (no per-video tuning):
 1. Tracks: Extract bottom-centre of box (ground contact), split at large frame jumps,
    smooth via Savitzky-Golay, and drop short/stationary tracks.
 2. Stage A: Movements = Agglomerative clustering with direction-aware, partial-overlap track distance;
    movements sharing a road axis are grouped into corridors.
 3. Stage B: Per corridor & direction, track lateral positions normalized by local corridor width
    (with ground depth horizon cue for horizontal roads).
    Candidate lane centres proposed by tied-variance GMM (BIC) on 4-wheelers+ (anchors),
    then validated and merged (>= 2 sigma separation, support, share).
    Pass 2 adds dense 2W/3W streams lying >= 1 lane width (7 robust sigma) away from 4W+ lanes.
 4. Assignment: Assigns every vehicle (including 2W/3W) to the nearest lane center.
 5. Geometry: Extracts smoothed centerline polylines, width boundary envelopes, and direction names.
 6. Exports: Produces ValidatedLane objects, lanes.json, track_lane_assignment.csv,
    lanes_overlay.png, and lane diagnostics.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

from src.lane_identification.lane_geometry import LaneGeometry
from src.lane_identification.lane_validator import ValidatedLane
from src.utils.logger import app_logger


# Anchor vehicle classes that define standard physical road lanes (4-wheelers and above)
ANCHOR_CLASSES = {
    'hatchback', 'sedan', 'suv', 'muv', 'van', 'lcv', 'truck', 'bus',
    'tempo-traveller', 'tempo', 'tempotraveller', 'car', 'passengercar',
    'automobile', 'minibus', 'mini-bus'
}

# Two-wheeler probe vehicle classes that honestly define lane width boundaries
PROBE_CLASSES = {'two-wheeler'}

K_EDGE_ANCHOR = 3
K_EDGE_PROBE = 4
MIN_PROBE_TRACKS = 12


# Distinct visualization palette for lanes (Hex and BGR)
LANE_PALETTE_HEX = ['#00e5ff', '#ffd400', '#ff4fd8', '#ffffff', '#b388ff', '#76ff03', '#ff9100', '#00e676', '#ff5252']
LANE_PALETTE_BGR = [
    (255, 229, 0),    # Cyan (#00e5ff)
    (0, 212, 255),    # Gold (#ffd400)
    (216, 79, 255),   # Magenta (#ff4fd8)
    (255, 255, 255),  # White (#ffffff)
    (255, 136, 179),  # Purple (#b388ff)
    (3, 255, 118),    # Neon Lime (#76ff03)
    (0, 145, 255),    # Orange (#ff9100)
    (118, 230, 0),    # Green (#00e676)
    (82, 82, 255),    # Coral (#ff5252)
]


class LaneClusteringDetector:
    """
    Advanced Lane Identification Coordinator using Movement Agglomeration & Lateral GMM Clustering.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.min_move = int(self.config.get("min_move", 5))
        self.min_lane_tracks = int(self.config.get("min_lane_tracks", 30))
        self.min_anchors_per_lane = int(self.config.get("min_anchors_per_lane", 5))
        self.min_lane_share = float(self.config.get("min_lane_share", 0.05))
        self.min_anchor_frac = float(self.config.get("min_anchor_frac", 0.05))
        self.min_lane_sep_sigma = float(self.config.get("min_lane_sep_sigma", 2.0))
        self.lane_width_sigma = float(self.config.get("lane_width_sigma", 7.0))
        self.min_stream_tracks = int(self.config.get("min_stream_tracks", 10))
        self.min_stream_share = float(self.config.get("min_stream_share", 0.10))

        self.last_validated_lanes: List[ValidatedLane] = []
        self.last_raw_lanes_dict: List[Dict[str, Any]] = []
        self.last_track_assignments: List[Dict[str, Any]] = []
        self.last_tracks_data: List[Dict[str, Any]] = []
        self.last_frame_size: Tuple[int, int] = (1920, 1080)
        self.last_diagnostics: Dict[str, Any] = {}
        self.last_video_id: str = "video"

    def detect_lanes(
        self,
        detection_data: Union[List[Dict[str, Any]], pd.DataFrame, str, Path],
        video_id: str = "video",
        frame_size: Optional[Tuple[int, int]] = None
    ) -> List[ValidatedLane]:
        """
        Executes the full GMM clustering lane discovery pipeline.

        Args:
            detection_data: List of detection log dicts, pandas DataFrame, or CSV path.
            video_id: Video identifier stem.
            frame_size: (width, height) tuple. If None, inferred from bounding boxes.

        Returns:
            List of ValidatedLane objects.
        """
        self.last_video_id = video_id
        df = self._normalize_input_dataframe(detection_data)
        if df.empty:
            app_logger.warning(f"No detections provided for lane clustering in '{video_id}'")
            self.last_validated_lanes = []
            return []

        # ---------- 1. Extract, Scale & Smooth Tracks ----------
        fw, fh, sc = self._determine_frame_scale(df, frame_size)
        self.last_frame_size = (fw, fh)

        jump_px = 40.0 * sc
        min_path_px = 250.0 * sc
        move_thresh = 150.0 * sc
        heading_pen = 300.0 * sc
        corr_dist = 150.0 * sc
        step_dist = 10.0 * sc

        # Process tracks
        S = []
        df_sorted = df.sort_values(['track_id', 'frame_index'])
        for tid, t in df_sorted.groupby('track_id'):
            x = t['x'].values
            y = t['y'].values
            f = t['frame_index'].values
            bw = t['bw'].values
            bh = t['bh'].values
            cls_name = str(t['class_name'].mode()[0]) if len(t['class_name']) > 0 else "Car"

            if len(x) < 2:
                continue

            step = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(f), 1)
            jump_threshold = np.maximum(jump_px, 0.5 * bh[1:])
            split_indices = np.where(step > jump_threshold)[0] + 1
            parts = np.split(np.arange(len(x)), split_indices)

            for part_idx, idx in enumerate(parts):
                if len(idx) < 12:
                    continue
                w_filter = min(15, len(idx) // 2 * 2 - 1)
                if w_filter < 3:
                    continue

                try:
                    px_smooth = savgol_filter(x[idx], w_filter, 2)
                    py_smooth = savgol_filter(y[idx], w_filter, 2)
                    P = np.c_[px_smooth, py_smooth]
                    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
                    k_mask = np.r_[True, np.diff(s) > 1e-6]
                    P = P[k_mask]
                    s = s[k_mask]
                    bw_part = bw[idx][k_mask]

                    if s[-1] < min_path_px:
                        continue

                    eval_pts = np.arange(0, s[-1], step_dist)
                    if len(eval_pts) < 3:
                        continue

                    dense = interp1d(s, P, axis=0)(eval_pts)
                    T = np.gradient(dense, axis=0)
                    T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
                    BW = interp1d(s, bw_part)(eval_pts)

                    S.append({
                        'W': BW,
                        'track_id': int(tid),
                        'seg': part_idx,
                        'cls': cls_name,
                        'P': dense,
                        'T': T,
                        'kd': cKDTree(dense)
                    })
                except Exception as ex:
                    continue

        n_tracks = len(S)
        self.last_tracks_data = S
        app_logger.info(f"Lane clustering: Processed {n_tracks} qualified trajectory segments for '{video_id}'")

        # One-time class summary
        class_counts = pd.Series([s['cls'] for s in S]).value_counts().to_dict() if S else {}
        n_anchor_total = sum(v for k, v in class_counts.items() if k.lower() in ANCHOR_CLASSES)
        n_probe_total = sum(v for k, v in class_counts.items() if k.lower() in PROBE_CLASSES)
        app_logger.info(f"Input trajectory classes ({len(class_counts)} distinct): {class_counts}")
        app_logger.info(f"Class match counts -> ANCHOR: {n_anchor_total} tracks, PROBE: {n_probe_total} tracks")
        if n_probe_total == 0:
            app_logger.warning("PROBE matched 0 tracks! Two-wheeler probe width measurement will not trigger.")


        if n_tracks == 0:
            self.last_validated_lanes = []
            self.last_raw_lanes_dict = []
            self.last_track_assignments = []
            return []

        # Ground-plane depth cue: for flat road, box height h ~ k*(y - y0) with y0 = horizon row.
        y0_horizon = self._estimate_horizon(df, fw, fh, sc)

        # ---------- 2. Stage A: Movements & Corridors ----------
        def directed_dist(a: Dict[str, Any], b: Dict[str, Any]) -> float:
            dist, j = b['kd'].query(a['P'])
            cos_heading = (a['T'] * b['T'][j]).sum(1)
            return float(np.mean(dist + heading_pen * (cos_heading < 0.8)))

        bb_arr = np.array([[*s['P'].min(0), *s['P'].max(0)] for s in S])
        D = np.full((n_tracks, n_tracks), 1e6, dtype=np.float32)
        np.fill_diagonal(D, 0.0)

        for i in range(n_tracks):
            for k in range(i + 1, n_tracks):
                gap = np.maximum(0, np.maximum(bb_arr[i, :2] - bb_arr[k, 2:], bb_arr[k, :2] - bb_arr[i, 2:]))
                if np.hypot(*gap) < 2 * move_thresh:
                    d_ik = directed_dist(S[i], S[k])
                    d_ki = directed_dist(S[k], S[i])
                    D[i, k] = d_ik
                    D[k, i] = d_ki

        D = np.minimum(D, D.T)

        try:
            clustering_a = AgglomerativeClustering(
                n_clusters=None,
                metric='precomputed',
                linkage='average',
                distance_threshold=move_thresh
            )
            lab_a = clustering_a.fit_predict(D)
        except Exception:
            lab_a = np.zeros(n_tracks, dtype=int)

        cnt = np.bincount(lab_a)
        moves = [m for m in np.argsort(-cnt) if cnt[m] >= self.min_move]
        if not moves and len(cnt) > 0:
            moves = [int(np.argmax(cnt))]

        # Group movements that share a road axis into corridors
        def get_move_heading(m_id: int) -> np.ndarray:
            pts_m = [s['P'][-1] - s['P'][0] for s, l in zip(S, lab_a) if l == m_id]
            if not pts_m:
                return np.array([1.0, 0.0])
            v = np.mean(pts_m, 0)
            norm = np.linalg.norm(v)
            return v / (norm if norm > 1e-9 else 1.0)

        def get_move_points(m_id: int) -> np.ndarray:
            pts_list = [s['P'] for s, l in zip(S, lab_a) if l == m_id]
            return np.vstack(pts_list) if pts_list else np.zeros((1, 2))

        # Corridor linking. Two properties this needs that a first-match pass over
        # raw pixel distance does not have:
        #
        # 1. DEPTH-INVARIANT DISTANCE. Under perspective the pixel gap between two
        #    fixed lines grows with depth. Measured on real footage, the gap between
        #    opposing carriageways ran 104px near the horizon and 415px at the bottom
        #    of frame - a 4x spread. A single pixel threshold therefore splits one
        #    carriageway in two purely by which part of the frame each half occupies.
        #    Where a horizon is available the distance is divided by depth below it,
        #    then rescaled at the median depth, so the gate is scale-free and keeps
        #    its existing calibration on footage with no strong perspective gradient.
        #
        # 2. TRANSITIVITY. Linking to the first larger movement and breaking is not
        #    transitive: two halves of one road that each match a bridging movement
        #    can still land in different corridors, and nothing reconciles them. Every
        #    compatible pair is unioned instead.
        move_pts = {m: get_move_points(m) for m in moves}
        move_head = {m: get_move_heading(m) for m in moves}

        all_y = np.concatenate([s_i['P'][:, 1] for s_i in S]) if S else np.array([0.0])
        y_ref = float(np.median(all_y))
        depth_ref = (y_ref - y0_horizon) if y0_horizon is not None else None
        use_depth_gate = depth_ref is not None and depth_ref > 1.0

        def corridor_distance(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
            """Median separation, expressed in pixels at the reference depth."""
            d = cKDTree(pts_b).query(pts_a)[0]
            if not use_depth_gate:
                return float(np.median(d))
            depth = np.maximum(1.0, pts_a[:, 1] - y0_horizon)
            return float(np.median(d / depth)) * depth_ref

        parent = {m: m for m in moves}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for i, a_move in enumerate(moves):
            for b_move in moves[:i]:
                try:
                    dot_val = abs(float(move_head[a_move] @ move_head[b_move]))
                    if dot_val <= 0.9:
                        continue
                    if corridor_distance(move_pts[a_move], move_pts[b_move]) < corr_dist:
                        union(b_move, a_move)
                except Exception:
                    continue

        corridors: Dict[int, List[int]] = {}
        for m in moves:
            corridors.setdefault(find(m), []).append(m)
        app_logger.info(
            "Lane clustering: %d movements -> %d corridors (depth-normalised gate: %s)"
            % (len(moves), len(corridors), "on" if use_depth_gate else "off (no horizon)")
        )

        # ---------- 3. Stage B: Lateral GMM Lane Discovery ----------
        lanes_out: List[Dict[str, Any]] = []
        assign_map: Dict[int, str] = {}

        for c_id, mlist in corridors.items():
            idx = [i for i in range(n_tracks) if lab_a[i] in mlist]
            if not idx:
                continue

            P0 = np.vstack([S[i]['P'] for i in idx])
            cov_mat = np.cov(P0.T) if P0.shape[0] > 1 else np.eye(2)
            v0 = np.linalg.eigh(cov_mat)[1][:, 1]

            use_depth = (y0_horizon is not None) and (abs(v0[1]) < 0.35)
            ym = np.median(P0[:, 1])
            Kd = ((ym - y0_horizon) ** 2) if use_depth and y0_horizon is not None else 1.0

            fwd = (lambda X: np.c_[X[:, 0], -Kd / np.maximum(X[:, 1] - y0_horizon, 1.0)]) if use_depth else (lambda X: X)
            inv = (lambda X: np.c_[X[:, 0], y0_horizon - Kd / np.minimum(-1e-4, X[:, 1])]) if use_depth else (lambda X: X)

            P = fwd(P0)
            mu = P.mean(0)
            cov_p = np.cov((P - mu).T) if P.shape[0] > 1 else np.eye(2)
            _, V = np.linalg.eigh(cov_p)
            a1, a2 = V[:, 1], V[:, 0]
            if a1[1] > 0:
                a1 = -a1
            if a2[0] < 0:
                a2 = -a2

            U = np.c_[(P - mu) @ a1, (P - mu) @ a2]
            e_quantiles = np.quantile(U[:, 0], np.linspace(0, 1, 21))
            uc, lo, hi = [], [], []
            for p_q, q_q in zip(e_quantiles[:-1], e_quantiles[1:]):
                mk = (U[:, 0] >= p_q) & (U[:, 0] <= q_q)
                if np.any(mk):
                    uc.append(U[mk, 0].mean())
                    lo.append(np.quantile(U[mk, 1], 0.02))
                    hi.append(np.quantile(U[mk, 1], 0.98))
                else:
                    uc.append((p_q + q_q) / 2.0)
                    lo.append(0.0)
                    hi.append(1.0)

            uc_arr, lo_arr, hi_arr = np.array(uc), np.array(lo), np.array(hi)

            def to_r(X_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                X_fwd = fwd(X_pts)
                q = np.c_[(X_fwd - mu) @ a1, (X_fwd - mu) @ a2]
                L = np.interp(q[:, 0], uc_arr, lo_arr)
                H = np.interp(q[:, 0], uc_arr, hi_arr)
                diff = np.where(abs(H - L) > 1e-4, H - L, 1.0)
                return q[:, 0], (q[:, 1] - L) / diff

            def to_xy(u_coords: np.ndarray, r_coords: np.ndarray) -> np.ndarray:
                v_coords = np.interp(u_coords, uc_arr, lo_arr) + r_coords * (
                    np.interp(u_coords, uc_arr, hi_arr) - np.interp(u_coords, uc_arr, lo_arr)
                )
                pts_transformed = mu + np.outer(u_coords, a1) + np.outer(v_coords, a2)
                return inv(pts_transformed)

            info = []
            trk_ur = {i_trk: to_r(S[i_trk]['P']) for i_trk in idx}
            trk_w = {i_trk: S[i_trk]['W'] for i_trk in idx}
            for i_trk in idx:
                u_pts, r_pts = trk_ur[i_trk]
                sign_dir = np.sign(u_pts[-1] - u_pts[0])
                info.append((i_trk, sign_dir if sign_dir != 0 else 1.0, float(np.median(r_pts))))

            is_small = len(idx) < self.min_lane_tracks

            def measure_bin_edges(track_subset: List[int], p: float, q: float, k_floor: int) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
                track_r_medians = []
                track_w_medians = []
                for i_trk in track_subset:
                    u_trk, r_trk = trk_ur[i_trk]
                    mk = (u_trk >= p) & (u_trk <= q)
                    if np.any(mk):
                        track_r_medians.append(float(np.median(r_trk[mk])))
                        track_w_medians.append(float(np.median(trk_w[i_trk][mk])))
                if len(track_r_medians) >= 2 * k_floor:
                    sorted_r = np.sort(track_r_medians)
                    edge_lo = float(sorted_r[k_floor - 1])
                    edge_hi = float(sorted_r[-k_floor])
                    med_w = float(np.median(track_w_medians)) if track_w_medians else 40.0
                    return edge_lo, edge_hi, med_w, len(track_r_medians)
                return None, None, None, len(track_r_medians)

            # Collect direction groups and lane memberships
            corridor_dir_data = []
            for dn in ((0,) if is_small else (1, -1)):
                grp = [i_trk for i_trk, s_dir, _ in info if is_small or s_dir == dn]
                if not grp:
                    continue

                rmed = {i_trk: r_val for i_trk, _, r_val in info}
                anchors = [i_trk for i_trk in grp if S[i_trk]['cls'].lower() in ANCHOR_CLASSES]
                means = np.array([np.median([rmed[i_trk] for i_trk in grp])])

                if (not is_small) and len(anchors) >= 2 * self.min_anchors_per_lane:
                    A = np.array([rmed[i_trk] for i_trk in anchors]).reshape(-1, 1)
                    kmax = min(5, len(anchors) // self.min_anchors_per_lane)

                    # Tied covariance GMM: every lane gets the same lateral wander variance
                    best_gmm = None
                    best_bic = float('inf')
                    for k_comp in range(1, kmax + 1):
                        try:
                            g_cand = GaussianMixture(k_comp, covariance_type='tied', n_init=10, random_state=0).fit(A)
                            bic_val = g_cand.bic(A)
                            if bic_val < best_bic:
                                best_bic = bic_val
                                best_gmm = g_cand
                        except Exception:
                            continue

                    if best_gmm is not None:
                        m = np.sort(best_gmm.means_.ravel())
                        sig = float(np.sqrt(np.ravel(best_gmm.covariances_)[0]))
                        minsep = self.min_lane_sep_sigma * sig
                        R_all = np.array([rmed[i_trk] for i_trk in grp])
                        A_flat = A.ravel()

                        def calc_support(m_cand: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                            ea = np.argmin(abs(A_flat[:, None] - m_cand[None]), 1)
                            ev = np.argmin(abs(R_all[:, None] - m_cand[None]), 1)
                            return np.bincount(ea, minlength=len(m_cand)), np.bincount(ev, minlength=len(m_cand))

                        # Repeatedly merge offending candidate components into nearest neighbor
                        while len(m) > 1:
                            ca, cv = calc_support(m)
                            gaps = np.diff(m)
                            bad = (ca < self.min_anchors_per_lane) | (cv < self.min_lane_share * len(grp)) | (ca < self.min_anchor_frac * cv)
                            if len(gaps) > 0 and gaps.min() < minsep:
                                j_merge = int(np.argmin(gaps))
                            elif np.any(bad):
                                w_idx = int(np.argmin(np.where(bad, ca, 1e9)))
                                j_merge = w_idx - 1 if w_idx == len(m) - 1 or (w_idx > 0 and gaps[w_idx - 1] < gaps[w_idx]) else w_idx
                            else:
                                break

                            wts = np.maximum(ca[j_merge:j_merge + 2], 1)
                            merged_center = (m[j_merge] * wts[0] + m[j_merge + 1] * wts[1]) / wts.sum()
                            m = np.r_[m[:j_merge], merged_center, m[j_merge + 2:]]

                        # Pass 2: Dense 2W/3W stream >= 1 full lane width (7 robust sigma) away from all 4W+ lanes
                        ea = np.argmin(abs(A_flat[:, None] - m[None]), 1)
                        lane_sig = 1.4826 * float(np.median(abs(A_flat - m[ea]))) + 1e-6
                        Sm = np.array([rmed[i_trk] for i_trk in grp if S[i_trk]['cls'].lower() not in ANCHOR_CLASSES]).reshape(-1, 1)

                        if len(Sm) >= 2 * self.min_stream_tracks:
                            best_gs = None
                            best_gs_bic = float('inf')
                            k_stream_max = min(6, len(Sm) // self.min_stream_tracks)
                            for k_s in range(1, k_stream_max + 1):
                                try:
                                    gs_cand = GaussianMixture(k_s, covariance_type='tied', n_init=8, random_state=0).fit(Sm)
                                    b_val = gs_cand.bic(Sm)
                                    if b_val < best_gs_bic:
                                        best_gs_bic = b_val
                                        best_gs = gs_cand
                                except Exception:
                                    continue

                            if best_gs is not None:
                                es = best_gs.predict(Sm)
                                for comp_idx in np.argsort(-np.bincount(es, minlength=best_gs.n_components)):
                                    mc = float(np.median(Sm[es == comp_idx]))
                                    cnt_comp = int((es == comp_idx).sum())
                                    if cnt_comp >= max(self.min_stream_tracks, int(self.min_stream_share * len(grp))):
                                        if float(np.min(abs(m - mc))) >= self.lane_width_sigma * lane_sig:
                                            m = np.sort(np.r_[m, mc])
                        means = m

                lab_grp = np.array([np.argmin(abs(means - rmed[i_trk])) for i_trk in grp])
                dir_lanes = []
                for comp_id in range(len(means)):
                    mem = [grp[j_m] for j_m in range(len(grp)) if lab_grp[j_m] == comp_id]
                    ref = [i_m for i_m in mem if S[i_m]['cls'].lower() in ANCHOR_CLASSES] or mem
                    dir_lanes.append(dict(comp_id=comp_id, mem=mem, ref=ref))
                corridor_dir_data.append(dict(dn=dn, grp=grp, means=means, lab_grp=lab_grp, lanes=dir_lanes))

            # Pass 1: Cache probe and anchor edges per lane, settle corridor far_side
            far_side_votes = []
            for d_info in corridor_dir_data:
                if is_small:
                    continue
                for lane_entry in d_info['lanes']:
                    mem = lane_entry['mem']
                    ref = lane_entry['ref']
                    probe_tracks = [i_m for i_m in mem if S[i_m]['cls'].lower() in PROBE_CLASSES]
                    anchor_tracks = [i_m for i_m in mem if S[i_m]['cls'].lower() in ANCHOR_CLASSES] or mem

                    pts = np.vstack([np.c_[trk_ur[i_m]] for i_m in mem])
                    ub = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 30)
                    rp = np.vstack([np.c_[trk_ur[i_m]] for i_m in ref])

                    um, rc = [], []
                    for p_u, q_u in zip(ub[:-1], ub[1:]):
                        mk_u = (rp[:, 0] >= p_u) & (rp[:, 0] <= q_u)
                        if mk_u.sum() > 3:
                            um.append((p_u + q_u) / 2.0)
                            rc.append(float(np.median(rp[mk_u, 1])))

                    if len(um) < 2:
                        um = [(ub[0] + ub[-1]) / 2.0]
                        rc = [float(np.median(pts[:, 1]))]

                    um_arr = np.array(um)
                    rc_arr = savgol_filter(rc, 7, 2) if len(rc) > 7 else np.array(rc)

                    probe_edges_list = []
                    anchor_edges_list = []
                    w_bin_list = []

                    for p_u, q_u in zip(ub[:-1], ub[1:]):
                        mk_u = (rp[:, 0] >= p_u) & (rp[:, 0] <= q_u)
                        if mk_u.sum() > 3 or len(um) == 1:
                            p_lo, p_hi, p_w, _ = measure_bin_edges(probe_tracks, p_u, q_u, K_EDGE_PROBE)
                            a_lo, a_hi, a_w, _ = measure_bin_edges(anchor_tracks, p_u, q_u, K_EDGE_ANCHOR)
                            probe_edges_list.append((p_lo, p_hi))
                            anchor_edges_list.append((a_lo, a_hi))
                            w_bin_list.append(a_w if a_w is not None else 40.0)
                            if len(um) == 1:
                                break

                    qualifies_branch_a = (len(probe_tracks) >= MIN_PROBE_TRACKS)
                    lane_entry['qualifies_branch_a'] = qualifies_branch_a
                    lane_entry['edge_cache'] = {
                        'probe_edges': probe_edges_list,
                        'anchor_edges': anchor_edges_list,
                        'w_bin': w_bin_list,
                        'um': um_arr,
                        'rc': rc_arr,
                        'ub': ub,
                        'n_probe_tracks': len(probe_tracks),
                        'n_anchor_tracks': len(anchor_tracks)
                    }

                    if qualifies_branch_a:
                        reach_lo = []
                        reach_hi = []
                        reach_lo_px = []
                        reach_hi_px = []
                        for idx_b, ((p_lo, p_hi), (a_lo, a_hi)) in enumerate(zip(probe_edges_list, anchor_edges_list)):
                            if p_lo is not None and a_lo is not None:
                                diff_lo = a_lo - p_lo
                                reach_lo.append(diff_lo)
                                u_val = um_arr[idx_b]
                                env_w = max(abs(np.interp(u_val, uc_arr, hi_arr) - np.interp(u_val, uc_arr, lo_arr)), 1e-4)
                                reach_lo_px.append(diff_lo * env_w)
                            if p_hi is not None and a_hi is not None:
                                diff_hi = p_hi - a_hi
                                reach_hi.append(diff_hi)
                                u_val = um_arr[idx_b]
                                env_w = max(abs(np.interp(u_val, uc_arr, hi_arr) - np.interp(u_val, uc_arr, lo_arr)), 1e-4)
                                reach_hi_px.append(diff_hi * env_w)

                        med_lo = float(np.median(reach_lo)) if reach_lo else 0.0
                        med_hi = float(np.median(reach_hi)) if reach_hi else 0.0
                        med_lo_px = float(np.median(reach_lo_px)) if reach_lo_px else 0.0
                        med_hi_px = float(np.median(reach_hi_px)) if reach_hi_px else 0.0

                        lane_entry['branch_a_diag'] = {
                            'med_reach_lo_r': med_lo,
                            'med_reach_hi_r': med_hi,
                            'med_reach_lo_px': med_lo_px,
                            'med_reach_hi_px': med_hi_px,
                        }
                        if med_hi > med_lo:
                            far_side_votes.append("high")
                            lane_entry['vote'] = "high"
                        elif med_lo > med_hi:
                            far_side_votes.append("low")
                            lane_entry['vote'] = "low"
                        else:
                            lane_entry['vote'] = None

            n_high = far_side_votes.count("high")
            n_low = far_side_votes.count("low")
            if n_high > n_low:
                corridor_far_side = "high"
            elif n_low > n_high:
                corridor_far_side = "low"
            else:
                corridor_far_side = None

            # Pass 2: Compute translation and geometry with corridor_far_side settled
            for d_info in corridor_dir_data:
                dn = d_info['dn']
                grp = d_info['grp']
                means = d_info['means']
                for lane_entry in d_info['lanes']:
                    comp_id = lane_entry['comp_id']
                    mem = lane_entry['mem']
                    ref = lane_entry['ref']

                    if is_small:
                        Rs = np.stack([interp1d(np.linspace(0, 1, len(S[i_m]['P'])), S[i_m]['P'], axis=0)(np.linspace(0, 1, 40)) for i_m in mem])
                        line = np.median(Rs, 0)
                        half = None
                        width_method = "uncorrected"
                        shift_applied = False
                        lane_width_px = None
                        n_edge_bins = 0
                        delta = 0.0
                        lat_shift_px = 0.0
                        n_probe_tracks = sum(S[i_m]['cls'].lower() in PROBE_CLASSES for i_m in mem)
                    else:
                        cache = lane_entry['edge_cache']
                        um_arr = cache['um']
                        rc_arr = cache['rc']
                        w_bins = cache['w_bin']
                        n_probe_tracks = cache['n_probe_tracks']
                        old_line = to_xy(um_arr, rc_arr)

                        edge_lo_list = []
                        edge_hi_list = []

                        if lane_entry['qualifies_branch_a']:
                            width_method = "probe"
                            for p_lo, p_hi in cache['probe_edges']:
                                edge_lo_list.append(p_lo)
                                edge_hi_list.append(p_hi)
                        else:
                            if corridor_far_side is not None:
                                width_method = "anchor_corrected"
                                for idx_b, (a_lo, a_hi) in enumerate(cache['anchor_edges']):
                                    if a_lo is not None and a_hi is not None:
                                        u_val = um_arr[idx_b]
                                        L_u = np.interp(u_val, uc_arr, lo_arr)
                                        H_u = np.interp(u_val, uc_arr, hi_arr)
                                        env_diff = max(abs(H_u - L_u), 1e-4)
                                        w_val = w_bins[idx_b]
                                        half_w_r = (0.5 * w_val * abs(a2[0])) / env_diff
                                        if corridor_far_side == "high":
                                            edge_lo_list.append(a_lo)
                                            edge_hi_list.append(a_hi + half_w_r)
                                        elif corridor_far_side == "low":
                                            edge_lo_list.append(a_lo - half_w_r)
                                            edge_hi_list.append(a_hi)
                                    else:
                                        edge_lo_list.append(None)
                                        edge_hi_list.append(None)
                            else:
                                width_method = "uncorrected"
                                for a_lo, a_hi in cache['anchor_edges']:
                                    edge_lo_list.append(a_lo)
                                    edge_hi_list.append(a_hi)

                        valid_indices = [i for i in range(len(um_arr)) if edge_lo_list[i] is not None and edge_hi_list[i] is not None]
                        n_edge_bins = len(valid_indices)

                        # Valid-bin guard: compares against len(um)
                        if n_edge_bins < (len(um_arr) // 2) or n_edge_bins == 0 or width_method == "uncorrected":
                            delta = 0.0
                            shift_applied = False
                        else:
                            r_mid_valid = np.array([0.5 * (edge_lo_list[i] + edge_hi_list[i]) for i in valid_indices])
                            rc_valid = rc_arr[valid_indices]
                            delta = float(np.median(r_mid_valid - rc_valid))
                            shift_applied = True

                        rc_draw = rc_arr + delta

                        # Compute rw_raw per bin
                        rw_raw = np.full(len(um_arr), np.nan)
                        for i in valid_indices:
                            rw_raw[i] = 0.5 * (edge_hi_list[i] - edge_lo_list[i])

                        # Interpolate missing bins in rw_lane BEFORE savgol_filter
                        if n_edge_bins == 0:
                            rw_interp = np.full(len(um_arr), 0.05)
                        elif n_edge_bins == len(um_arr):
                            rw_interp = rw_raw
                        else:
                            x_all = np.arange(len(um_arr))
                            rw_interp = np.interp(x_all, np.array(valid_indices), rw_raw[valid_indices])

                        rw_lane = savgol_filter(rw_interp, 7, 2) if len(rw_interp) > 7 else rw_interp

                        old_line_draw = old_line
                        if dn < 0:
                            um_arr = um_arr[::-1]
                            rc_draw = rc_draw[::-1]
                            rw_lane = rw_lane[::-1]
                            old_line_draw = old_line_draw[::-1]

                        line = to_xy(um_arr, rc_draw)
                        half = (to_xy(um_arr, rc_draw - rw_lane), to_xy(um_arr, rc_draw + rw_lane))

                        lat_shift_px = float(np.median(np.hypot(old_line_draw[:, 0] - line[:, 0], old_line_draw[:, 1] - line[:, 1])))
                        lane_width_px = float(np.median(np.hypot(half[0][:, 0] - half[1][:, 0], half[0][:, 1] - half[1][:, 1])))

                    lid_str = f"L{len(lanes_out) + 1}"
                    cls_series = pd.Series([S[i_m]['cls'] for i_m in mem])
                    classes_dict = cls_series.value_counts().to_dict()

                    mean_dir_vec = np.mean([S[i_m]['P'][-1] - S[i_m]['P'][0] for i_m in mem], 0)
                    dir_name = self._heading_name(np.array([[0.0, 0.0], mean_dir_vec])) if len(mem) > 0 else self._heading_name(line)

                    w_str = f"{lane_width_px:.1f}px" if lane_width_px is not None else "N/A"
                    s_str = f"{lat_shift_px:.1f}px" if lat_shift_px is not None else "N/A"
                    app_logger.info(
                        f"Lane {lid_str} {dir_name} corr {c_id}: n={len(mem)} r={means[comp_id]:.3f} "
                        f"method={width_method} probe_tracks={n_probe_tracks} width={w_str} "
                        f"shift={s_str} (applied={shift_applied})"
                    )

                    if lane_entry.get('qualifies_branch_a') and 'branch_a_diag' in lane_entry:
                        diag = lane_entry['branch_a_diag']
                        app_logger.info(
                            f"  [Branch A Probe Diagnostic {lid_str}] Reach Low: diff={diag['med_reach_lo_r']:+.3f} r ({diag['med_reach_lo_px']:+.1f} px) | "
                            f"Reach High: diff={diag['med_reach_hi_r']:+.3f} r ({diag['med_reach_hi_px']:+.1f} px) | Vote: {lane_entry.get('vote')}"
                        )

                    lane_record = {
                        "lane_id": lid_str,
                        "numeric_id": len(lanes_out) + 1,
                        "corridor": int(c_id),
                        "direction": dir_name,
                        "n_tracks": len(mem),
                        "n_anchor_vehicles": sum(S[i_m]['cls'].lower() in ANCHOR_CLASSES for i_m in mem),
                        "lateral_pos": round(float(means[comp_id]), 3),
                        "classes": classes_dict,
                        "polyline": line.round(1).tolist(),
                        "band": None if half is None else [half[0].round(1).tolist(), half[1].round(1).tolist()],
                        "supporting_track_ids": [S[i_m]['track_id'] for i_m in mem],
                        "lane_width_px": round(lane_width_px, 1) if lane_width_px is not None else None,
                        "width_method": width_method,
                        "n_probe_tracks": n_probe_tracks,
                        "far_side": corridor_far_side,
                        "lateral_shift_r": round(float(delta), 4),
                        "lateral_shift_px": round(float(lat_shift_px), 2),
                        "shift_applied": shift_applied,
                        "n_edge_bins": n_edge_bins
                    }
                    lanes_out.append(lane_record)

                    for i_m in mem:
                        assign_map[i_m] = lid_str

        self.last_raw_lanes_dict = lanes_out

        # Store track assignment table
        self.last_track_assignments = [
            {
                "track_id": S[i]['track_id'],
                "segment": S[i]['seg'],
                "class_name": S[i]['cls'],
                "lane_id": assign_map.get(i, "noise")
            }
            for i in range(n_tracks)
        ]

        # Convert to ValidatedLane objects for seamless UI and video rendering compatibility
        validated_lanes = self._convert_to_validated_lanes(lanes_out, (fw, fh))
        self.last_validated_lanes = validated_lanes

        self._build_diagnostics(validated_lanes, n_tracks, (fw, fh))
        app_logger.info(f"Lane clustering complete for '{video_id}': Discovered {len(validated_lanes)} official lanes.")
        return validated_lanes

    # ---------- Helpers ----------

    @staticmethod
    def _normalize_input_dataframe(data: Union[List[Dict[str, Any]], pd.DataFrame, str, Path]) -> pd.DataFrame:
        """Converts diverse detection input types into a standardized DataFrame."""
        if isinstance(data, pd.DataFrame):
            df = data.copy()
        elif isinstance(data, (str, Path)):
            p = Path(data)
            if not p.exists():
                return pd.DataFrame()
            df = pd.read_csv(str(p))
        elif isinstance(data, list):
            if not data:
                return pd.DataFrame()
            df = pd.DataFrame(data)
        else:
            return pd.DataFrame()

        # Standardize column names
        if 'frame_id' in df.columns and 'frame_index' not in df.columns:
            df['frame_index'] = df['frame_id']
        if 'frame' in df.columns and 'frame_index' not in df.columns:
            df['frame_index'] = df['frame']
        if 'class' in df.columns and 'class_name' not in df.columns:
            df['class_name'] = df['class']
        if 'label' in df.columns and 'class_name' not in df.columns:
            df['class_name'] = df['label']

        # Parse bounding boxes
        if 'box' in df.columns or 'bbox' in df.columns:
            col_box = 'box' if 'box' in df.columns else 'bbox'
            boxes_raw = df[col_box].values
            parsed_boxes = []
            for b in boxes_raw:
                if isinstance(b, str):
                    try:
                        parsed_boxes.append(json.loads(b))
                    except Exception:
                        parsed_boxes.append([0, 0, 10, 10])
                elif isinstance(b, (list, tuple, np.ndarray)):
                    parsed_boxes.append(list(b))
                else:
                    parsed_boxes.append([0, 0, 10, 10])
            b_arr = np.array(parsed_boxes, dtype=float)
            df['x'] = (b_arr[:, 0] + b_arr[:, 2]) / 2.0
            df['y'] = b_arr[:, 3]  # Ground contact = bottom center
            df['bw'] = b_arr[:, 2] - b_arr[:, 0]
            df['bh'] = b_arr[:, 3] - b_arr[:, 1]
            df['_x2'] = b_arr[:, 2]
            df['_y2'] = b_arr[:, 3]
        elif 'x' in df.columns and 'y' in df.columns:
            if 'bw' not in df.columns:
                df['bw'] = 40.0
            if 'bh' not in df.columns:
                df['bh'] = 80.0
            df['_x2'] = df['x'] + df['bw'] / 2.0
            df['_y2'] = df['y']
        else:
            return pd.DataFrame()

        return df

    @staticmethod
    def _determine_frame_scale(df: pd.DataFrame, frame_size: Optional[Tuple[int, int]]) -> Tuple[int, int, float]:
        if frame_size and frame_size[0] > 0 and frame_size[1] > 0:
            fw, fh = frame_size
        else:
            max_x = df['_x2'].max() if '_x2' in df.columns else df['x'].max()
            max_y = df['_y2'].max() if '_y2' in df.columns else df['y'].max()
            fw = min((w for w in (640, 1280, 1920, 2560, 3840, 7680) if w >= max_x - 2), default=int(max_x))
            fh = fw * 9 // 16 if max_y <= fw * 9 // 16 + 2 else int(np.ceil(max_y))
        sc = float(fw / 1920.0)
        return int(fw), int(fh), max(0.2, sc)

    @staticmethod
    def _estimate_horizon(df: pd.DataFrame, fw: int, fh: int, sc: float) -> Optional[float]:
        """Ground plane horizon fitting using three-wheeler bounding box heights."""
        try:
            if 'bh' not in df.columns or 'y' not in df.columns or 'class_name' not in df.columns:
                return None
            tw_mask = df['class_name'].astype(str).str.lower().isin({'three-wheeler', '3w', 'threewheeler', 'auto', 'autorickshaw', 'rickshaw'})
            if tw_mask.sum() > 300:
                yy = df.loc[tw_mask, 'y'].values
                hh = df.loc[tw_mask, 'bh'].values
                kk, ii = np.polyfit(yy, hh, 1)
                if kk > 0 and np.corrcoef(yy, hh)[0, 1] > 0.7:
                    y0 = -ii / kk
                    if y0 < np.percentile(df['y'], 1) - 50 * sc:
                        return float(y0)
        except Exception:
            pass
        return None

    @staticmethod
    def _heading_name(line: np.ndarray) -> str:
        """Returns 8-way cardinal direction name from polyline."""
        if len(line) < 2:
            return "straight"
        v = line[-1] - line[0]
        ang = np.degrees(np.arctan2(-v[1], v[0])) % 360  # Image: up = +y
        names = [
            'left→right', 'bottom-left→top-right', 'bottom→top', 'bottom-right→top-left',
            'right→left', 'top-right→bottom-left', 'top→bottom', 'top-left→bottom-right'
        ]
        return names[int((ang + 22.5) // 45) % 8]

    def _convert_to_validated_lanes(
        self,
        lanes_dict: List[Dict[str, Any]],
        frame_size: Tuple[int, int]
    ) -> List[ValidatedLane]:
        """Converts raw clustering lane records into standardized ValidatedLane objects."""
        fw, fh = frame_size
        validated_lanes = []

        for idx, item in enumerate(lanes_dict):
            poly = item["polyline"]
            if len(poly) < 2:
                continue

            centerline = [(float(pt[0]), float(pt[1])) for pt in poly]
            band = item.get("band")
            widths = []
            if band and len(band) == 2:
                left_boundary = [(float(pt[0]), float(pt[1])) for pt in band[0]]
                right_boundary = [(float(pt[0]), float(pt[1])) for pt in band[1]]
                widths = [np.hypot(lp[0] - rp[0], lp[1] - rp[1]) for lp, rp in zip(left_boundary, right_boundary)]
                avg_width = float(np.mean(widths)) if widths else 45.0
            else:
                left_boundary = []
                right_boundary = []
                avg_width = 45.0

            diffs = np.diff(np.array(centerline), axis=0)
            length_px = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))

            chord_vec = np.array(centerline[-1]) - np.array(centerline[0])
            chord_len = np.hypot(chord_vec[0], chord_vec[1])
            if chord_len > 1e-4:
                pts_arr = np.array(centerline)
                v_norm = np.array([-chord_vec[1], chord_vec[0]]) / chord_len
                deflections = np.abs((pts_arr - pts_arr[0]) @ v_norm)
                max_deflection = float(np.max(deflections))
                curvature_metric = float(max_deflection / chord_len)
            else:
                curvature_metric = 0.0

            is_curved = (curvature_metric > 0.12)

            p_start, p_end = centerline[0], centerline[-1]
            entry_border = self._classify_border(p_start, fw, fh)
            exit_border = self._classify_border(p_end, fw, fh)

            min_w = float(min(widths)) if widths else avg_width
            max_w = float(max(widths)) if widths else avg_width

            geom = LaneGeometry(
                lane_id=item.get("numeric_id", idx + 1),
                centerline=centerline,
                lane_boundary_left=left_boundary,
                lane_boundary_right=right_boundary,
                average_width=round(avg_width, 1),
                min_width=round(min_w, 1),
                max_width=round(max_w, 1),
                curvature_metric=round(curvature_metric, 4),
                entry_frame_position=entry_border,
                exit_frame_position=exit_border,
                length_px=round(length_px, 1),
                is_curved=is_curved
            )

            n_veh = item["n_tracks"]
            n_anc = item.get("n_anchor_vehicles", 0)
            s_support = min(1.0, np.log1p(n_veh) / np.log1p(25.0))
            s_anc = min(1.0, np.log1p(n_anc) / np.log1p(10.0))
            s_geom = min(1.0, length_px / max(100.0, np.hypot(fw, fh) * 0.3))
            conf = float(round(0.40 * s_support + 0.35 * s_anc + 0.25 * s_geom, 3))

            notes = [
                f"Discovered via Movement & Lateral GMM Clustering",
                f"Direction: {item.get('direction', 'N/A')}",
                f"Total vehicles: {n_veh} (Anchors: {n_anc})"
            ]

            lane_obj = ValidatedLane(
                lane_id=item.get("numeric_id", idx + 1),
                geometry=geom,
                confidence=conf,
                trajectory_count=n_veh,
                supporting_track_ids=item.get("supporting_track_ids", []),
                status="ACCEPTED",
                validation_notes=notes,
                mean_occupancy=float(n_veh),
                is_curved=is_curved
            )
            lane_obj.direction_name = item.get("direction", "N/A")
            lane_obj.corridor_id = item.get("corridor", 0)
            lane_obj.lateral_pos = item.get("lateral_pos", 0.0)
            lane_obj.class_counts = item.get("classes", {})
            lane_obj.n_anchor_vehicles = n_anc
            lane_obj.lane_width_px = item.get("lane_width_px")
            lane_obj.width_method = item.get("width_method", "uncorrected")
            lane_obj.n_probe_tracks = item.get("n_probe_tracks", 0)
            lane_obj.far_side = item.get("far_side")
            lane_obj.lateral_shift_r = item.get("lateral_shift_r", 0.0)
            lane_obj.lateral_shift_px = item.get("lateral_shift_px", 0.0)
            lane_obj.shift_applied = item.get("shift_applied", False)
            lane_obj.n_edge_bins = item.get("n_edge_bins", 0)

            validated_lanes.append(lane_obj)

        return validated_lanes

    @staticmethod
    def _classify_border(pt: Tuple[float, float], w: int, h: int) -> str:
        x, y = pt
        d_top = y
        d_bottom = h - y
        d_left = x
        d_right = w - x
        min_d = min(d_top, d_bottom, d_left, d_right)
        if min_d == d_top:
            return "TOP"
        elif min_d == d_bottom:
            return "BOTTOM"
        elif min_d == d_left:
            return "LEFT"
        else:
            return "RIGHT"

    def _build_diagnostics(
        self,
        lanes: List[ValidatedLane],
        n_tracks: int,
        frame_size: Tuple[int, int]
    ) -> None:
        self.last_diagnostics = {
            "method": "movement_lateral_gmm_clustering",
            "video_id": self.last_video_id,
            "frame_dimensions": f"{frame_size[0]}x{frame_size[1]}",
            "total_tracks_analyzed": n_tracks,
            "discovered_lanes_count": len(lanes),
            "lanes": [
                {
                    "lane_id": f"L{l.lane_id}",
                    "corridor": getattr(l, 'corridor_id', 0),
                    "direction": getattr(l, 'direction_name', 'N/A'),
                    "trajectory_count": l.trajectory_count,
                    "anchor_vehicles": getattr(l, 'n_anchor_vehicles', 0),
                    "confidence": l.confidence,
                    "length_px": l.geometry.length_px,
                    "average_width_px": l.geometry.average_width_px,
                    "is_curved": l.is_curved,
                    "class_distribution": getattr(l, 'class_counts', {}),
                    "lateral_pos": getattr(l, 'lateral_pos', 0.0),
                    "lane_width_px": getattr(l, 'lane_width_px', None),
                    "width_method": getattr(l, 'width_method', 'uncorrected'),
                    "n_probe_tracks": getattr(l, 'n_probe_tracks', 0),
                    "far_side": getattr(l, 'far_side', None),
                    "lateral_shift_r": getattr(l, 'lateral_shift_r', 0.0),
                    "lateral_shift_px": getattr(l, 'lateral_shift_px', 0.0),
                    "shift_applied": getattr(l, 'shift_applied', False),
                    "n_edge_bins": getattr(l, 'n_edge_bins', 0)
                }
                for l in lanes
            ]
        }

    # ---------- Export Functions ----------

    def export_lanes_json(self, output_path: str, video_id: Optional[str] = None) -> None:
        """Exports discovered lanes to a standard lanes.json file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        export_data = self.last_raw_lanes_dict or [
            {
                "lane_id": f"L{l.lane_id}",
                "corridor": getattr(l, 'corridor_id', 0),
                "direction": getattr(l, 'direction_name', 'N/A'),
                "n_tracks": l.trajectory_count,
                "n_anchor_vehicles": getattr(l, 'n_anchor_vehicles', 0),
                "lateral_pos": getattr(l, 'lateral_pos', 0.0),
                "classes": getattr(l, 'class_counts', {}),
                "polyline": l.geometry.centerline,
                "band": [l.geometry.lane_boundary_left, l.geometry.lane_boundary_right] if l.geometry.lane_boundary_left else None,
                "lane_width_px": getattr(l, 'lane_width_px', None),
                "width_method": getattr(l, 'width_method', 'uncorrected'),
                "n_probe_tracks": getattr(l, 'n_probe_tracks', 0),
                "far_side": getattr(l, 'far_side', None),
                "lateral_shift_r": getattr(l, 'lateral_shift_r', 0.0),
                "lateral_shift_px": getattr(l, 'lateral_shift_px', 0.0),
                "shift_applied": getattr(l, 'shift_applied', False),
                "n_edge_bins": getattr(l, 'n_edge_bins', 0)
            }
            for l in self.last_validated_lanes
        ]
        with open(out, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2)
        app_logger.info(f"Exported {len(export_data)} lanes to {output_path}")

    def export_track_assignments_csv(self, output_path: str) -> None:
        """Exports track-to-lane assignments to track_lane_assignment.csv."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if self.last_track_assignments:
            pd.DataFrame(self.last_track_assignments).to_csv(str(out), index=False)
        else:
            pd.DataFrame(columns=["track_id", "segment", "class_name", "lane_id"]).to_csv(str(out), index=False)
        app_logger.info(f"Exported track assignments to {output_path}")

    def export_diagnostics_json(self, output_path: str) -> None:
        """Exports full diagnostics dictionary to lane_diagnostics.json."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.last_diagnostics, f, indent=2)

    def export_overlay_image(self, output_path: str, heatmap_path: Optional[str] = None) -> None:
        """Generates and exports the high-res dual-panel lanes_overlay.png visualization."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        fw, fh = self.last_frame_size
        fig, axs = plt.subplots(1, 2, figsize=(24, 8), facecolor='k')

        if heatmap_path and os.path.exists(heatmap_path):
            try:
                img_heat = plt.imread(heatmap_path)[..., :3]
            except Exception:
                img_heat = np.zeros((fh, fw, 3), dtype=np.float32)
        else:
            # Generate synthetic detection density image
            if self.last_tracks_data:
                all_pts = np.vstack([s['P'] for s in self.last_tracks_data])
                H_, _, _ = np.histogram2d(
                    all_pts[:, 1].clip(0, fh - 1),
                    all_pts[:, 0].clip(0, fw - 1),
                    bins=(108, 192),
                    range=((0, fh), (0, fw))
                )
                from scipy.ndimage import gaussian_filter, zoom
                H_filt = gaussian_filter(np.log1p(H_), 1.5)
                max_h = H_filt.max() if H_filt.max() > 0 else 1.0
                H_norm = H_filt / max_h
                img_heat = plt.get_cmap('inferno')(zoom(H_norm, (fh / 108, fw / 192), order=1))[..., :3]
            else:
                img_heat = np.zeros((fh, fw, 3), dtype=np.float32)

        for ax in axs:
            ax.set_xlim(0, fw)
            ax.set_ylim(fh, 0)
            ax.axis('off')

        axs[0].imshow(img_heat * 0.55, extent=(0, fw, fh, 0))

        # Panel 2: All tracks in dark grey
        for s in self.last_tracks_data:
            axs[1].plot(*s['P'].T, color='#444444', lw=0.6)

        # Color assigned tracks by lane
        assign_dict = {
            (row['track_id'], row['segment']): row['lane_id']
            for row in self.last_track_assignments
        }
        for s in self.last_tracks_data:
            lid = assign_dict.get((s['track_id'], s['seg']), 'noise')
            if lid != 'noise' and lid.startswith('L'):
                try:
                    lane_idx = int(lid[1:]) - 1
                    col = LANE_PALETTE_HEX[lane_idx % len(LANE_PALETTE_HEX)]
                    axs[1].plot(*s['P'].T, color=col, lw=0.9, alpha=0.8)
                except Exception:
                    pass

        # Draw discovered lanes on both panels
        for li, L_ in enumerate(self.last_raw_lanes_dict):
            col = LANE_PALETTE_HEX[li % len(LANE_PALETTE_HEX)]
            p = np.array(L_['polyline'])
            if len(p) < 2:
                continue

            for ax in axs:
                if L_.get('band') and len(L_['band']) == 2:
                    a, b2 = np.array(L_['band'][0]), np.array(L_['band'][1])
                    if len(a) > 0 and len(b2) > 0:
                        ax.fill(np.r_[a[:, 0], b2[::-1, 0]], np.r_[a[:, 1], b2[::-1, 1]], color=col, alpha=0.18)

                ax.plot(*p.T, color='k', lw=7)
                ax.plot(*p.T, color=col, lw=4)

                # Arrow annotations along polyline
                for j in range(4, len(p) - 1, 8):
                    ax.annotate('', p[j + 1], p[j], arrowprops=dict(arrowstyle='-|>,head_width=.6,head_length=1.2', color=col, lw=0))

                # Midpoint badge
                m_pt = p[len(p) // 2]
                ax.text(
                    m_pt[0], m_pt[1], f" {L_['lane_id']} ",
                    color='k', fontsize=13, weight='bold',
                    bbox=dict(fc=col, ec='none', boxstyle='round,pad=0.3')
                )

        axs[0].set_title('Discovered Lanes over Density Heatmap', color='w', fontsize=16)
        axs[1].set_title('Track Trajectories Grouped by Discovered Lane', color='w', fontsize=16)

        plt.tight_layout()
        plt.savefig(str(out), dpi=80, bbox_inches='tight', facecolor='k')
        plt.close(fig)
        app_logger.info(f"Exported lanes overlay visualization to {output_path}")
