"""Lane identification from vehicle detection CSVs (frame_index, track_id, class_name, box=[x1,y1,x2,y2]).

Usage:  python lane_clustering.py detections.csv out_dir [--heatmap heatmap.png]

Pipeline (no per-video tuning):
 1. Tracks: bottom-centre of box, split at ID switches (jump > max(40px, half box height)/frame),
    smoothed, parked/short tracks dropped.
 2. Stage A: movements = agglomerative clustering with a direction-aware, partial-overlap track distance;
    movements sharing a road axis (either direction) are grouped into corridors.
 3. Stage B: per corridor & direction, each track's lateral position (normalised by local corridor width;
    for roads running across the frame, converted to ground depth via a horizon fitted on box heights).
    Lane centres are proposed by a tied-variance GMM (BIC) on 4-wheelers+ only, then each candidate is
    validated: enough 4W+, enough total traffic, not a pure 2W stream, and separated by >= 2 sigma.
    Pass 2 adds any dense 2W/3W stream lying >= one lane width (7 robust sigma of 4W+ wander) from every
Outputs: lanes.json, track_lane_assignment.csv, lanes_overlay.png"""
import os, sys, json, argparse, numpy as np, pandas as pd
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('csv'); ap.add_argument('out'); ap.add_argument('--debug', action='store_true'); ap.add_argument('--heatmap', default=None, help='optional heatmap image for the overlay')
args = ap.parse_args(); CSV, OUT, HEAT = args.csv, args.out, args.heatmap; os.makedirs(OUT, exist_ok=True)

# All pixel constants are defined for a 1920x1080 frame and scaled to the actual frame size (inferred from the boxes).
ANCHOR = {'Hatchback', 'Sedan', 'SUV', 'MUV', 'Van', 'LCV', 'Truck', 'Bus', 'tempo-traveller'}  # lanes are defined by 4W+
PROBE = {'Two-wheeler'}
K_EDGE_ANCHOR = 3
K_EDGE_PROBE = 4
MIN_PROBE_TRACKS = 12
MIN_MOVE = 5              # min tracks for a movement
MIN_LANE_TRACKS = 30      # movements smaller than this are reported as one path, not split into lanes
MIN_ANCHORS_PER_LANE = 5  # a lane needs at least this many 4W+ vehicles ...
MIN_LANE_SHARE = 0.05     # ... and at least 5% of that direction's total traffic
MIN_ANCHOR_FRAC = 0.05    # ... and 4W+ must be >= 5% of the vehicles in it (a pure 2W stream is not a lane)
MIN_LANE_SEP_SIGMA = 2.0  # adjacent lane centres must be >= 2 within-lane std devs apart
LANE_WIDTH_SIGMA = 7.0    # one lane width ~ 7 robust std devs of 4W+ lateral wander (3.5 m lane, ~0.5 m wander)
MIN_STREAM_TRACKS = 10    # a 2W/3W-only lane needs at least this many vehicles ...
MIN_STREAM_SHARE = 0.10   # ... and 10% of the direction's traffic

# ---------- 1. tracks ----------
d = pd.read_csv(CSV)
b = np.array([json.loads(x) for x in d['box']])
d['x'] = (b[:, 0] + b[:, 2]) / 2; d['bw'] = b[:, 2] - b[:, 0]; d['bh'] = b[:, 3] - b[:, 1]; d['y'] = b[:, 3]          # bottom-centre = ground contact
FW = min((w for w in (640, 1280, 1920, 2560, 3840, 7680) if w >= b[:, 2].max() - 2), default=int(b[:, 2].max()))
FH = FW * 9 // 16 if b[:, 3].max() <= FW * 9 // 16 + 2 else int(np.ceil(b[:, 3].max()))
SC = FW / 1920
JUMP_PX_PER_FRAME, MIN_PATH_PX, MOVE_THRESH, HEADING_PEN, CORR_DIST, STEP = 40 * SC, 250 * SC, 150 * SC, 300 * SC, 150 * SC, 10 * SC
print(f'frame {FW}x{FH}')
d = d.sort_values(['track_id', 'frame_index'])

# One-time class summary
class_counts = d.groupby('track_id').class_name.first().value_counts().to_dict()
n_anchor_total = sum(v for k, v in class_counts.items() if k in ANCHOR)
n_probe_total = sum(v for k, v in class_counts.items() if k in PROBE)
print(f"Input trajectory classes ({len(class_counts)} distinct): {class_counts}")
print(f"Class match counts -> ANCHOR: {n_anchor_total} tracks, PROBE: {n_probe_total} tracks")
if n_probe_total == 0:
    print("WARNING: PROBE matched 0 tracks! Two-wheeler probe width measurement will not trigger.")

S = []
for tid, t in d.groupby('track_id'):
    x, y, f, bw, bh = t.x.values, t.y.values, t.frame_index.values, t.bw.values, t.bh.values
    step = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(f), 1)
    for part, idx in enumerate(np.split(np.arange(len(x)), np.where(step > np.maximum(JUMP_PX_PER_FRAME, 0.5 * bh[1:]))[0] + 1)):
        if len(idx) < 12: continue
        w = min(15, len(idx) // 2 * 2 - 1)
        P = np.c_[savgol_filter(x[idx], w, 2), savgol_filter(y[idx], w, 2)]
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        k = np.r_[True, np.diff(s) > 1e-6]; P, s = P[k], s[k]; BW = bw[idx][k]
        if s[-1] < MIN_PATH_PX: continue
        dense = interp1d(s, P, axis=0)(np.arange(0, s[-1], STEP))
        T = np.gradient(dense, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        S.append(dict(W=interp1d(s, BW)(np.arange(0, s[-1], STEP)), track_id=tid, seg=part, cls=t.class_name.mode()[0], P=dense, T=T, kd=cKDTree(dense)))
n = len(S)

# ground-plane depth cue: for a flat road, box height h ~ k*(y - y0) with y0 = horizon row.
# Three-wheelers are the most uniform-sized class, so fit on them (unclipped boxes only).
ok = (b[:, 1] > 5) & (b[:, 3] < FH - 5) & (b[:, 0] > 5) & (b[:, 2] < FW - 5)
tw = (d.sort_index().class_name.values == 'Three-wheeler') & ok
Y0 = None
if tw.sum() > 500:
    hh = b[tw, 3] - b[tw, 1]; yy = b[tw, 3]; kk, ii = np.polyfit(yy, hh, 1)
    if kk > 0 and np.corrcoef(yy, hh)[0, 1] > 0.7 and -ii / kk < np.percentile(d.y, 1) - 50 * SC: Y0 = -ii / kk
print('horizon estimate y0 =', None if Y0 is None else round(Y0))

# ---------- 2. Stage A: movements ----------
def directed(a, b):           # mean distance from a's points to b, + penalty if heading disagrees
    dist, j = b['kd'].query(a['P']); cos = (a['T'] * b['T'][j]).sum(1)
    return np.mean(dist + HEADING_PEN * (cos < 0.8))
BB = np.array([[*s['P'].min(0), *s['P'].max(0)] for s in S])
D = np.full((n, n), 1e6); np.fill_diagonal(D, 0)
for i in range(n):
    for k in range(i + 1, n):   # tracks whose extents are far apart can never be in one movement
        gap = np.maximum(0, np.maximum(BB[i, :2] - BB[k, 2:], BB[k, :2] - BB[i, 2:]))
        if np.hypot(*gap) < 2 * MOVE_THRESH: D[i, k] = directed(S[i], S[k]); D[k, i] = directed(S[k], S[i])
D = np.minimum(D, D.T)        # a partial track fully contained in a longer one is "close"
labA = AgglomerativeClustering(None, metric='precomputed', linkage='average',
                               distance_threshold=MOVE_THRESH).fit_predict(D)
cnt = np.bincount(labA)
moves = [m for m in np.argsort(-cnt) if cnt[m] >= MIN_MOVE]

# group movements that share a road axis (opposite directions / partial coverage) into corridors
def heading(m):
    v = np.mean([s['P'][-1] - s['P'][0] for s, l in zip(S, labA) if l == m], 0); return v / np.linalg.norm(v)
def mpts(m): return np.vstack([s['P'] for s, l in zip(S, labA) if l == m])
corr = {m: m for m in moves}
for i, a in enumerate(moves):
    for b_ in moves[:i]:
        if abs(heading(a) @ heading(b_)) > 0.9 and np.median(cKDTree(mpts(b_)).query(mpts(a))[0]) < CORR_DIST:
            corr[a] = corr[b_]; break
corridors = {}
for m, c in corr.items(): corridors.setdefault(c, []).append(m)

# ---------- 3. Stage B: lanes ----------
def heading_name(line):
    v = line[-1] - line[0]; ang = np.degrees(np.arctan2(-v[1], v[0])) % 360   # image: up = +
    names = ['left→right', 'bottom-left→top-right', 'bottom→top', 'bottom-right→top-left', 'right→left', 'top-right→bottom-left', 'top→bottom', 'top-left→bottom-right']
    return names[int((ang + 22.5) // 45) % 8]
lanes, assign = [], {}
for c, mlist in corridors.items():
    idx = [i for i in range(n) if labA[i] in mlist]
    P0 = np.vstack([S[i]['P'] for i in idx])
    v0 = np.linalg.eigh(np.cov(P0.T))[1][:, 1]
    use_depth = Y0 is not None and abs(v0[1]) < 0.35      # road runs across the image -> lanes are depth bands
    ym = np.median(P0[:, 1]); Kd = (ym - Y0) ** 2 if use_depth else 1
    fwd = (lambda X: np.c_[X[:, 0], -Kd / (X[:, 1] - Y0)]) if use_depth else (lambda X: X)
    inv = (lambda X: np.c_[X[:, 0], Y0 - Kd / X[:, 1]]) if use_depth else (lambda X: X)
    P = fwd(P0); mu = P.mean(0)
    _, V = np.linalg.eigh(np.cov((P - mu).T)); a1, a2 = V[:, 1], V[:, 0]
    if a1[1] > 0: a1 = -a1
    if a2[0] < 0: a2 = -a2
    U = np.c_[(P - mu) @ a1, (P - mu) @ a2]
    e = np.quantile(U[:, 0], np.linspace(0, 1, 21)); uc, lo, hi = [], [], []
    for p, q in zip(e[:-1], e[1:]):
        mk = (U[:, 0] >= p) & (U[:, 0] <= q)
        uc.append(U[mk, 0].mean()); lo.append(np.quantile(U[mk, 1], .02)); hi.append(np.quantile(U[mk, 1], .98))
    uc, lo, hi = map(np.array, (uc, lo, hi))
    def to_r(X):   # lateral position normalised by local corridor width -> perspective-robust
        X = fwd(X); q = np.c_[(X - mu) @ a1, (X - mu) @ a2]; L, H = np.interp(q[:, 0], uc, lo), np.interp(q[:, 0], uc, hi)
        return q[:, 0], (q[:, 1] - L) / (H - L)
    def to_xy(u, r):
        v = np.interp(u, uc, lo) + r * (np.interp(u, uc, hi) - np.interp(u, uc, lo)); return inv(mu + np.outer(u, a1) + np.outer(v, a2))
    info = []
    trk_ur = {i: to_r(S[i]['P']) for i in idx}
    trk_w = {i: S[i]['W'] for i in idx}
    for i in idx:
        u, r = trk_ur[i]
        info.append((i, np.sign(u[-1] - u[0]), np.median(r)))
    small = len(idx) < MIN_LANE_TRACKS

    def measure_bin_edges(track_subset, p, q, k_floor):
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
    for dn in ((0,) if small else (1, -1)):
        grp = [i for i, s_, r in info if small or s_ == dn]
        if not grp: continue
        rmed = {i: r for i, _, r in info}
        anchors = [i for i in grp if S[i]['cls'] in ANCHOR]
        if args.debug and not small: np.savez(f'{OUT}/dbg_c{c}_d{int(dn)}.npz', r=np.array([rmed[i] for i in grp]), big=np.array([S[i]['cls'] in ANCHOR for i in grp]), cls=np.array([S[i]['cls'] for i in grp]))
        means = np.array([np.median([rmed[i] for i in grp])])
        if not small and len(anchors) >= 2 * MIN_ANCHORS_PER_LANE:
            A = np.array([rmed[i] for i in anchors]).reshape(-1, 1)
            kmax = min(5, len(anchors) // MIN_ANCHORS_PER_LANE)
            # tied covariance: every lane gets the same lateral wander, which is physically what lanes look like
            g = min([GaussianMixture(k, covariance_type='tied', n_init=10, random_state=0).fit(A) for k in range(1, kmax + 1)], key=lambda g: g.bic(A))
            m = np.sort(g.means_.ravel()); 
            sig = float(np.sqrt(np.ravel(g.covariances_)[0])); minsep = MIN_LANE_SEP_SIGMA * sig
            R_all = np.array([rmed[i] for i in grp]); A_ = A.ravel()
            def support(m):   # per candidate: #4W+, #all vehicles nearest to it
                ea = np.argmin(abs(A_[:, None] - m[None]), 1); ev = np.argmin(abs(R_all[:, None] - m[None]), 1)
                return np.bincount(ea, minlength=len(m)), np.bincount(ev, minlength=len(m))
            # repeatedly merge the worst offender (too close, or failing a support rule) into its nearest neighbour
            while len(m) > 1:
                ca, cv = support(m); gaps = np.diff(m)
                bad = (ca < MIN_ANCHORS_PER_LANE) | (cv < MIN_LANE_SHARE * len(grp)) | (ca < MIN_ANCHOR_FRAC * cv)
                if gaps.min() < minsep: j = int(np.argmin(gaps))
                elif bad.any():
                    w_ = int(np.argmin(np.where(bad, ca, 1e9)))
                    j = w_ - 1 if w_ == len(m) - 1 or (w_ > 0 and gaps[w_ - 1] < gaps[w_]) else w_
                else: break
                wts = np.maximum(ca[j:j + 2], 1)
                m = np.r_[m[:j], (m[j] * wts[0] + m[j + 1] * wts[1]) / wts.sum(), m[j + 2:]]
            n_big_lanes = len(m)
            # Pass 2: a dense 2W/3W stream at least one full lane-width away from every 4W+ lane is a lane too
            # (e.g. a kerb-side lane that cars rarely use). Streams hugging a car lane's edge are not.
            ea = np.argmin(abs(A_[:, None] - m[None]), 1)
            lane_sig = 1.4826 * np.median(abs(A_ - m[ea])) + 1e-6          # robust within-lane spread of 4W+
            Sm = np.array([rmed[i] for i in grp if S[i]['cls'] not in ANCHOR]).reshape(-1, 1)
            if len(Sm) >= 2 * MIN_STREAM_TRACKS:
                gs = min([GaussianMixture(k, covariance_type='tied', n_init=8, random_state=0).fit(Sm)
                          for k in range(1, min(6, len(Sm) // MIN_STREAM_TRACKS) + 1)], key=lambda g: g.bic(Sm))
                es = gs.predict(Sm)
                for comp_ in np.argsort(-np.bincount(es, minlength=gs.n_components)):
                    mc = float(np.median(Sm[es == comp_])); cnt_ = int((es == comp_).sum())
                    if cnt_ >= max(MIN_STREAM_TRACKS, MIN_STREAM_SHARE * len(grp)) and np.min(abs(m - mc)) >= LANE_WIDTH_SIGMA * lane_sig:
                        m = np.sort(np.r_[m, mc])
            means = m
            print(f'corridor {c} dir {dn}: depth={use_depth} anchors={len(anchors)} BIC k={g.n_components} sigma={sig:.3f} '
                  f'4W+ lanes={n_big_lanes} lanes after 2W/3W pass={len(m)} centres={np.round(means,3)}')
        lab = np.array([np.argmin(abs(means - rmed[i])) for i in grp])     # every vehicle -> nearest lane
        dir_lanes = []
        for comp in range(len(means)):
            mem = [grp[j] for j in range(len(grp)) if lab[j] == comp]
            ref = [i for i in mem if S[i]['cls'] in ANCHOR] or mem          # geometry from big vehicles
            dir_lanes.append(dict(comp=comp, mem=mem, ref=ref))
        corridor_dir_data.append(dict(dn=dn, grp=grp, means=means, lab=lab, lanes=dir_lanes))

    # Pass 1: Cache probe and anchor edges per lane, settle corridor far_side
    far_side_votes = []
    for d_info in corridor_dir_data:
        if small: continue
        for lane_entry in d_info['lanes']:
            mem = lane_entry['mem']
            ref = lane_entry['ref']
            probe_tracks = [i for i in mem if S[i]['cls'] in PROBE]
            anchor_tracks = [i for i in mem if S[i]['cls'] in ANCHOR] or mem

            pts = np.vstack([np.c_[trk_ur[i]] for i in mem])
            ub = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 30)
            rp = np.vstack([np.c_[trk_ur[i]] for i in ref])

            um, rc = [], []
            for p, q in zip(ub[:-1], ub[1:]):
                mk = (rp[:, 0] >= p) & (rp[:, 0] <= q)
                if mk.sum() > 3:
                    um.append((p + q) / 2.0)
                    rc.append(float(np.median(rp[mk, 1])))
            if len(um) < 2:
                um = [(ub[0] + ub[-1]) / 2.0]
                rc = [float(np.median(pts[:, 1]))]

            um_arr = np.array(um)
            rc_arr = savgol_filter(rc, 7, 2) if len(rc) > 7 else np.array(rc)

            probe_edges_list = []
            anchor_edges_list = []
            w_bin_list = []

            for p, q in zip(ub[:-1], ub[1:]):
                mk = (rp[:, 0] >= p) & (rp[:, 0] <= q)
                if mk.sum() > 3 or len(um) == 1:
                    p_lo, p_hi, p_w, _ = measure_bin_edges(probe_tracks, p, q, K_EDGE_PROBE)
                    a_lo, a_hi, a_w, _ = measure_bin_edges(anchor_tracks, p, q, K_EDGE_ANCHOR)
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
                        env_w = max(abs(np.interp(u_val, uc, hi) - np.interp(u_val, uc, lo)), 1e-4)
                        reach_lo_px.append(diff_lo * env_w)
                    if p_hi is not None and a_hi is not None:
                        diff_hi = p_hi - a_hi
                        reach_hi.append(diff_hi)
                        u_val = um_arr[idx_b]
                        env_w = max(abs(np.interp(u_val, uc, hi) - np.interp(u_val, uc, lo)), 1e-4)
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
            comp = lane_entry['comp']
            mem = lane_entry['mem']
            ref = lane_entry['ref']

            if small:
                Rs = np.stack([interp1d(np.linspace(0, 1, len(S[i]['P'])), S[i]['P'], axis=0)(np.linspace(0, 1, 40)) for i in mem])
                line = np.median(Rs, 0); half = None
                width_method = "uncorrected"
                shift_applied = False
                lane_width_px = None
                n_edge_bins = 0
                delta = 0.0
                lat_shift_px = 0.0
                n_probe_tracks = sum(S[i]['cls'] in PROBE for i in mem)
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
                                L_u = np.interp(u_val, uc, lo)
                                H_u = np.interp(u_val, uc, hi)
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

            lid = f"L{len(lanes)+1}"
            classes = pd.Series([S[i]['cls'] for i in mem]).value_counts().to_dict()
            dir_label = ('turning movement' if dn == 0 else heading_name(np.array([[0, 0], np.mean([S[i]['P'][-1] - S[i]['P'][0] for i in grp], 0)])))
            lanes.append(dict(
                lane_id=lid, corridor=int(c), direction=dir_label,
                n_tracks=len(mem), n_anchor_vehicles=sum(S[i]['cls'] in ANCHOR for i in mem),
                lateral_pos=round(float(means[comp]), 3),
                classes=classes, polyline=line.round(1).tolist(), band=None if half is None else [h.round(1).tolist() for h in half],
                lane_width_px=round(lane_width_px, 1) if lane_width_px is not None else None,
                width_method=width_method,
                n_probe_tracks=n_probe_tracks,
                far_side=corridor_far_side,
                lateral_shift_r=round(float(delta), 4),
                lateral_shift_px=round(float(lat_shift_px), 2),
                shift_applied=shift_applied,
                n_edge_bins=n_edge_bins
            ))
            for i in mem: assign[i] = lid

            # Print Branch A diagnostic if qualified
            if lane_entry.get('qualifies_branch_a') and 'branch_a_diag' in lane_entry:
                diag = lane_entry['branch_a_diag']
                print(f"  [Branch A Probe Diagnostic {lid}] Reach Low: diff={diag['med_reach_lo_r']:+.3f} r ({diag['med_reach_lo_px']:+.1f} px) | "
                      f"Reach High: diff={diag['med_reach_hi_r']:+.3f} r ({diag['med_reach_hi_px']:+.1f} px) | Vote: {lane_entry.get('vote')}")

# ---------- 4. outputs ----------
json.dump(lanes, open(f'{OUT}/lanes.json', 'w'), indent=1)
pd.DataFrame([dict(track_id=S[i]['track_id'], segment=S[i]['seg'], class_name=S[i]['cls'], lane_id=assign.get(i, 'noise'))
              for i in range(n)]).to_csv(f'{OUT}/track_lane_assignment.csv', index=False)
cols = ['#00e5ff', '#ffd400', '#ff4fd8', '#ffffff', '#b388ff', '#76ff03', '#ff9100']
fig, axs = plt.subplots(1, 2, figsize=(32, 9.5), facecolor='k')
if HEAT: img = plt.imread(HEAT)[..., :3]
else:   # no heatmap supplied: build a density map from the detections
    H_, _, _ = np.histogram2d(d.y.clip(0, FH - 1), d.x.clip(0, FW - 1), bins=(108, 192), range=((0, FH), (0, FW)))
    from scipy.ndimage import gaussian_filter, zoom
    H_ = gaussian_filter(np.log1p(H_), 1.5); H_ /= H_.max(); img = plt.get_cmap('inferno')(zoom(H_, (FH / 108, FW / 192), order=1))[..., :3]
for ax in axs: ax.set_xlim(0, FW); ax.set_ylim(FH, 0); ax.axis('off')
axs[0].imshow(img * 0.55, extent=(0, FW, FH, 0))
for s in S: axs[1].plot(*s['P'].T, color='#444', lw=.6)
for i in range(n):
    if i in assign: axs[1].plot(*S[i]['P'].T, color=cols[(int(assign[i][1:]) - 1) % len(cols)], lw=.9, alpha=.8)
for li, L_ in enumerate(lanes):
    col = cols[li % len(cols)]
    p = np.array(L_['polyline'])
    for ax in axs:
        if L_['band']:
            a, b2 = map(np.array, L_['band']); ax.fill(np.r_[a[:, 0], b2[::-1, 0]], np.r_[a[:, 1], b2[::-1, 1]], color=col, alpha=.18)
        ax.plot(*p.T, color='k', lw=7); ax.plot(*p.T, color=col, lw=4)
        for j in range(4, len(p) - 1, 8):
            ax.annotate('', p[j + 1], p[j], arrowprops=dict(arrowstyle='-|>,head_width=.6,head_length=1.2', color=col, lw=0))
        m = p[len(p) // 2]
        ax.text(*m, f" {L_['lane_id']} ", color='k', fontsize=15, weight='bold', bbox=dict(fc=col, ec='none', boxstyle='round'))
axs[0].set_title('Lanes over heatmap' if HEAT else 'Lanes over detection density', color='w', fontsize=18); axs[1].set_title('Tracks coloured by lane (grey = noise)', color='w', fontsize=18)
for L_ in lanes:
    w_str = f"{L_['lane_width_px']:.1f}px" if L_['lane_width_px'] is not None else "N/A"
    s_str = f"{L_['lateral_shift_px']:.1f}px" if L_['lateral_shift_px'] is not None else "N/A"
    print(f"{L_['lane_id']} {L_['direction']} corr {L_['corridor']} n={L_['n_tracks']} r={L_['lateral_pos']} "
          f"method={L_['width_method']} probe_tracks={L_['n_probe_tracks']} width={w_str} "
          f"shift={s_str} (applied={L_['shift_applied']}) classes={L_['classes']}")
print('tracks', n, 'assigned', len(assign))

