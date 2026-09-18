"""Phase 0 feasibility check for Truck->HCV/MAV and LCV->UCV/LCV subclassification.

Answers, from the detection CSVs already produced by the app:
  0a  which image-space box dimension carries the vehicle's longitudinal axis
  0b  whether Truck / LCV show one population or two in that dimension
  0c  how many Two-/Three-wheeler probes sit at a comparable position in the same lane

Reads the CSV written by ExportManager.export_csv:
    frame_index, timestamp, track_id, class_id, class_name, confidence, box, area
and, when present, track_lane_assignment.csv (track_id, segment, class_name, lane_id).

Usage:
    python phase0_feasibility.py Results/ out_phase0/
    python phase0_feasibility.py Results/ out_phase0/ --strip-frac 0.08 --pos-tol-frac 0.05

Writes report.md, per-view PNG plots, and the raw per-track measurements as CSV.
Nothing here is production code: it is a read-only diagnostic.
"""
import os, sys, ast, json, argparse, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ANCHOR_LONG = ["Truck", "Bus"]          # known-long classes, used as the 0a reference
ANCHOR_SHORT = ["Two-wheeler"]          # known-short class
TARGETS = ["Truck", "LCV"]              # the two classes this phase must split
PROBES = ["Two-wheeler", "Three-wheeler"]
KNOWN_LEN_M = {"Two-wheeler": 2.0, "Three-wheeler": 2.6}

# Nominal (length_m, width_m) per detector class. These are EDITABLE approximations used
# only to rank candidate box quantities in 0a -- never to classify. The ranking depends on
# the relative ordering of length vs width across classes, not on exact values.
NOMINAL_LW = {
    "bicycle": (1.7, 0.6), "Two-wheeler": (2.0, 0.8), "Three-wheeler": (2.6, 1.4),
    "Hatchback": (3.8, 1.7), "Sedan": (4.5, 1.8), "SUV": (4.6, 1.9), "MUV": (4.6, 1.8),
    "Van": (4.5, 1.8), "LCV": (5.0, 2.0), "tempo-traveller": (5.8, 2.0),
    "Mini-bus": (7.0, 2.2), "Truck": (9.0, 2.5), "Bus": (11.0, 2.6),
}
EDGE_MARGIN = 5.0                       # px; boxes touching the frame edge are clipped, not measurable


# ---------------------------------------------------------------- loading
def parse_box(v):
    if isinstance(v, (list, tuple)):
        return list(v)
    try:
        return ast.literal_eval(str(v))
    except Exception:
        try:
            return json.loads(str(v))
        except Exception:
            return None


def load_detections(path):
    d = pd.read_csv(path)
    missing = {"frame_index", "track_id", "class_name", "box"} - set(d.columns)
    if missing:
        raise SystemExit(f"{path}: missing required columns {sorted(missing)}")
    boxes = [parse_box(v) for v in d["box"]]
    bad = [i for i, b in enumerate(boxes) if not (isinstance(b, (list, tuple)) and len(b) == 4)]
    if bad:
        print(f"  ! {len(bad)} unparseable box values dropped")
        d = d.drop(d.index[bad]).reset_index(drop=True)
        boxes = [b for b in boxes if isinstance(b, (list, tuple)) and len(b) == 4]
    b = np.asarray(boxes, dtype=float)
    assert len(b) == len(d), "box array desynced from frame"
    d["x1"], d["y1"], d["x2"], d["y2"] = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    d = d[pd.notna(d["track_id"])].copy()          # untracked detections cannot be measured
    d["bw"] = d.x2 - d.x1
    d["bh"] = d.y2 - d.y1
    d["diag"] = np.hypot(d.bw, d.bh)
    d["xc"] = (d.x1 + d.x2) / 2.0
    d["yb"] = d.y2                                   # bottom-centre = ground contact
    d["aspect"] = d.bh / np.maximum(d.bw, 1e-6)
    d["track_id"] = d["track_id"].astype(int)
    return d.sort_values(["track_id", "frame_index"]).reset_index(drop=True)


def frame_size(d):
    fw = min((w for w in (640, 1280, 1920, 2560, 3840, 7680) if w >= d.x2.max() - 2),
             default=int(np.ceil(d.x2.max())))
    fh = fw * 9 // 16 if d.y2.max() <= fw * 9 // 16 + 2 else int(np.ceil(d.y2.max()))
    return int(fw), int(fh)


def load_lanes(path):
    """track_id -> lane_id (modal lane across segments). Returns (map, n_ambiguous)."""
    if path is None or not Path(path).exists():
        return None, 0
    a = pd.read_csv(path)
    if "track_id" not in a.columns or "lane_id" not in a.columns:
        return None, 0
    a = a[pd.notna(a.lane_id) & pd.notna(a.track_id)]
    if a.empty:
        return None, 0
    a["track_id"] = a["track_id"].astype(int)
    g = a.groupby("track_id")["lane_id"]
    modal = g.agg(lambda s: s.value_counts().index[0])
    ambiguous = int((g.nunique() > 1).sum())
    return modal.to_dict(), ambiguous


# ---------------------------------------------------------------- helpers
def mad(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def bimodality_coefficient(v):
    """Sarle's b. > 0.555 (uniform) hints at two populations. Descriptive only."""
    v = np.asarray(v, float)
    n = v.size
    if n < 8:
        return np.nan
    s = v.std(ddof=1)
    if s <= 0:
        return np.nan
    z = (v - v.mean()) / s
    skew = (n / ((n - 1) * (n - 2))) * np.sum(z ** 3)
    kurt = ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * np.sum(z ** 4) \
           - (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))
    return (skew ** 2 + 1) / (kurt + 3 * ((n - 1) ** 2) / ((n - 2) * (n - 3)))


def gmm_bic_1v2(v):
    """BIC of a 1- vs 2-component fit. Descriptive only: this is NOT a proposal to
    cluster in production, it is a numeric answer to 'is there a second mode'."""
    try:
        from sklearn.mixture import GaussianMixture
    except Exception:
        return None
    v = np.asarray(v, float).reshape(-1, 1)
    if v.shape[0] < 20:
        return None
    out = {}
    for k in (1, 2):
        g = GaussianMixture(k, covariance_type="full", random_state=0, n_init=5).fit(v)
        out[k] = g.bic(v)
        if k == 2:
            o = np.argsort(g.means_.ravel())
            out["means"] = g.means_.ravel()[o].tolist()
            out["sds"] = np.sqrt(g.covariances_.ravel()[o]).tolist()
            out["weights"] = g.weights_.ravel()[o].tolist()
    out["delta_bic"] = out[1] - out[2]          # positive => 2 components preferred
    return out


def horizon(d, fw, fh):
    """Flat-road depth cue: box height ~ k*(y - y0). Fit on Three-wheelers (most
    uniform class), unclipped boxes only. Same method the lane prototype uses."""
    ok = (d.y1 > EDGE_MARGIN) & (d.y2 < fh - EDGE_MARGIN) & \
         (d.x1 > EDGE_MARGIN) & (d.x2 < fw - EDGE_MARGIN)
    tw = (d.class_name == "Three-wheeler") & ok
    if tw.sum() < 200:
        return None, None, int(tw.sum())
    yy, hh = d.yb[tw].values, d.bh[tw].values
    k, i0 = np.polyfit(yy, hh, 1)
    r = np.corrcoef(yy, hh)[0, 1]
    if k <= 0:
        return None, r, int(tw.sum())
    return -i0 / k, r, int(tw.sum())


def unclipped(d, fw, fh):
    return d[(d.x1 > EDGE_MARGIN) & (d.y1 > EDGE_MARGIN) &
             (d.x2 < fw - EDGE_MARGIN) & (d.y2 < fh - EDGE_MARGIN)]


def per_track_in_strip(d, cls, y_lo, y_hi, min_samples=3):
    """Median of each candidate quantity per track, over that track's samples
    inside the horizontal strip. One row per track."""
    s = d[(d.class_name == cls) & (d.yb >= y_lo) & (d.yb < y_hi)]
    if s.empty:
        return pd.DataFrame()
    g = s.groupby("track_id")
    out = g.agg(n=("bw", "size"), bw=("bw", "median"), bh=("bh", "median"),
                diag=("diag", "median"), aspect=("aspect", "median"),
                yb=("yb", "median"), xc=("xc", "median")).reset_index()
    return out[out.n >= min_samples]


# ---------------------------------------------------------------- 0a
def analyse_0a(d, fw, fh, y0, out, view, rep):
    rep(f"\n### 0a - which dimension is the longitudinal axis ({view})\n")

    # --- travel direction of tracks in image space
    g = d.groupby("track_id")[["xc", "yb"]]
    first, last = g.first(), g.last()
    dx, dy = (last.xc - first.xc).values, (last.yb - first.yb).values
    net = np.hypot(dx, dy)
    keep = net > 30
    if keep.sum() == 0:
        rep("no tracks with meaningful displacement; cannot assess geometry\n")
        return None
    vert = np.abs(dy[keep]) / (np.abs(dx[keep]) + np.abs(dy[keep]) + 1e-9)
    rep(f"- tracks with net displacement > 30 px: **{int(keep.sum())}**")
    rep(f"- verticality |dy|/(|dx|+|dy|) of net travel: median **{np.median(vert):.2f}**, "
        f"IQR {np.percentile(vert,25):.2f}-{np.percentile(vert,75):.2f}")
    rep(f"- share of tracks with verticality > 0.8 (moving along the view axis): "
        f"**{100*np.mean(vert>0.8):.0f}%**; < 0.2 (moving across frame): "
        f"**{100*np.mean(vert<0.2):.0f}%**")
    regime = "along-axis (foreshortened)" if np.median(vert) > 0.6 else \
             ("across-frame (side-on)" if np.median(vert) < 0.4 else "oblique / mixed")
    rep(f"- **travel regime: {regime}**")
    if y0 is not None:
        rep(f"- horizon row y0 = **{y0:.0f}** px (flat-road depth cue available)")
    else:
        rep("- horizon row could not be fitted (too few clean Three-wheelers, or wrong sign)")

    # --- Which quantity responds to LENGTH rather than WIDTH?
    # Separating a known-long class from a known-short one is not the question: Trucks are
    # both longer AND wider than Two-wheelers, so box width separates them easily while
    # carrying no length information at all. HCV and MAV share a width and differ only in
    # length, so the proxy must track length with width held constant.
    # Within a horizontal strip (depth ~ constant), regress each class's median quantity on
    # its nominal (length, width), standardised. The quantity whose fit is dominated by the
    # length coefficient is the longitudinal proxy.
    du = unclipped(d, fw, fh)
    ys = du.yb.values
    edges = np.percentile(ys, [20, 40, 60, 80])
    strips = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    rows = []
    for (lo, hi) in strips:
        per_cls = {}
        for c in NOMINAL_LW:
            t = per_track_in_strip(du, c, lo, hi)
            if len(t) >= 5:
                per_cls[c] = t
        if len(per_cls) < 4:
            continue
        L = np.array([NOMINAL_LW[c][0] for c in per_cls])
        W = np.array([NOMINAL_LW[c][1] for c in per_cls])
        Ls = (L - L.mean()) / (L.std() + 1e-9)
        Ws = (W - W.mean()) / (W.std() + 1e-9)
        X = np.c_[Ls, Ws, np.ones(len(L))]
        for q in ("bw", "bh", "diag", "aspect"):
            y = np.array([np.median(per_cls[c][q].values) for c in per_cls])
            ys_ = (y - y.mean()) / (y.std() + 1e-9)
            coef, *_ = np.linalg.lstsq(X, ys_, rcond=None)
            pred = X @ coef
            ss_res = np.sum((ys_ - pred) ** 2)
            r2 = 1 - ss_res / max(np.sum((ys_ - ys_.mean()) ** 2), 1e-9)
            a, b = coef[0], coef[1]
            rows.append(dict(strip=f"{lo:.0f}-{hi:.0f}", quantity=q, n_classes=len(per_cls),
                             beta_length=a, beta_width=b, r2=r2,
                             length_share=abs(a) / (abs(a) + abs(b) + 1e-9)))
    if not rows:
        rep("\n! fewer than 4 classes have enough tracks in a common strip - 0a cannot rank "
            "the candidate quantities on this view\n")
        return None
    sep = pd.DataFrame(rows)
    sep.to_csv(out / f"0a_length_vs_width_{view}.csv", index=False)
    agg = sep.groupby("quantity").agg(beta_length=("beta_length", "median"),
                                      beta_width=("beta_width", "median"),
                                      length_share=("length_share", "median"),
                                      r2=("r2", "median"))
    agg = agg.sort_values(["length_share", "r2"], ascending=False)
    rep("\nEach class's median box quantity within a depth strip, regressed on the class's "
        "nominal length and width (both standardised), median over strips. `length_share` "
        "= |beta_length| / (|beta_length| + |beta_width|): 1.0 means the quantity responds "
        "purely to length, 0.0 purely to width.\n")
    rep("| quantity | beta_length | beta_width | length_share | R2 |")
    rep("|---|---|---|---|---|")
    for q, r in agg.iterrows():
        rep(f"| {q} | {r.beta_length:+.2f} | {r.beta_width:+.2f} | {r.length_share:.2f} | {r.r2:.2f} |")
    best = agg.index[0]
    rep(f"\n**Best longitudinal proxy on this view: `{best}`** "
        f"(length_share {agg.loc[best,'length_share']:.2f}, R2 {agg.loc[best,'r2']:.2f}).")
    if agg.loc[best, "length_share"] < 0.6 or agg.loc[best, "r2"] < 0.5:
        rep("\n> **Warning:** no candidate quantity is clearly length-driven on this view. "
            "If nothing separates length from width here, HCV/MAV (same width, different "
            "length) cannot be separated either, and the method fails at step one.")
    rep("")
    return best


# ---------------------------------------------------------------- 0b
def analyse_0b(d, fw, fh, y0, out, view, rep, quantity):
    rep(f"\n### 0b — one population or two ({view}, measuring `{quantity}`)\n")
    du = unclipped(d, fw, fh)
    results = {}
    fig, axes = plt.subplots(len(TARGETS), 2, figsize=(13, 4.2 * len(TARGETS)), squeeze=False)

    for r_i, cls in enumerate(TARGETS):
        sub = du[du.class_name == cls]
        if sub.empty:
            rep(f"- **{cls}**: no unclipped detections on this view\n")
            continue
        # primary strip = the 25% band of y containing the most tracks of this class
        ys = sub.yb.values
        lo_c, hi_c = np.percentile(ys, 37.5), np.percentile(ys, 62.5)
        t_strip = per_track_in_strip(du, cls, lo_c, hi_c)
        # depth-normalised pooled measurement, usable across the whole frame
        t_all = per_track_in_strip(du, cls, ys.min() - 1, ys.max() + 1)
        if y0 is not None and not t_all.empty:
            t_all = t_all.assign(norm=t_all[quantity] / np.maximum(t_all.yb - y0, 1e-6))
        else:
            t_all = t_all.assign(norm=np.nan)

        for label, vals, ax in (
                (f"{cls} — in strip y∈[{lo_c:.0f},{hi_c:.0f}] (raw {quantity} px)",
                 t_strip[quantity].values if not t_strip.empty else np.array([]),
                 axes[r_i][0]),
                (f"{cls} — whole frame, depth-normalised {quantity}/(y−y0)",
                 t_all["norm"].dropna().values, axes[r_i][1])):
            vals = np.asarray(vals, float)
            vals = vals[np.isfinite(vals)]
            key = label.split(" — ")[1][:40]
            if vals.size < 8:
                ax.set_title(f"{label}\n(n={vals.size}: too few)", fontsize=9)
                ax.axis("off")
                results[(cls, key)] = dict(n=int(vals.size))
                continue
            bc = bimodality_coefficient(vals)
            gm = gmm_bic_1v2(vals)
            results[(cls, key)] = dict(n=int(vals.size), median=float(np.median(vals)),
                                       mad=float(mad(vals)),
                                       iqr=float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                                       p90_p50=float(np.percentile(vals, 90) / max(np.median(vals), 1e-9)),
                                       bimodality=float(bc) if np.isfinite(bc) else None,
                                       gmm=gm)
            ax.hist(vals, bins=max(10, min(40, vals.size // 5)), color="#4C78A8",
                    edgecolor="white", linewidth=0.5)
            ax.axvline(np.median(vals), color="#E45756", lw=1.5, label="median")
            if gm and gm.get("delta_bic", 0) > 0:
                for m in gm["means"]:
                    ax.axvline(m, color="#F58518", ls="--", lw=1.2)
            ax.set_title(f"{label}\nn={vals.size}  BC={bc:.2f}" +
                         (f"  ΔBIC(1−2)={gm['delta_bic']:.0f}" if gm else ""), fontsize=9)
            ax.legend(fontsize=7)
        if not t_strip.empty:
            t_strip.assign(view=view, cls=cls).to_csv(
                out / f"0b_tracks_{view}_{cls}.csv", index=False)

    fig.suptitle(f"0b — {view}: distribution of {quantity} for Truck and LCV", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / f"0b_distributions_{view}.png", dpi=130)
    plt.close(fig)

    rep(f"![0b distributions](0b_distributions_{view}.png)\n")
    rep("| class | population | n | median | MAD | p90/p50 | bimodality coef | ΔBIC(1−2) | 2-comp means |")
    rep("|---|---|---|---|---|---|---|---|---|")
    for (cls, key), v in results.items():
        if v.get("n", 0) < 8:
            rep(f"| {cls} | {key} | {v.get('n',0)} | — | — | — | — | — | too few |")
            continue
        gm = v.get("gmm")
        bc = v.get("bimodality")
        dbic = f"{gm['delta_bic']:.0f}" if gm else "n/a"
        means = ("%.1f / %.1f" % tuple(gm["means"])) if gm else "n/a"
        rep(f"| {cls} | {key} | {v['n']} | {v['median']:.1f} | {v['mad']:.1f} | "
            f"{v['p90_p50']:.2f} | {bc:.3f} | {dbic} | {means} |")
    rep("\nReading guide: bimodality coefficient > 0.555 and ΔBIC > 0 together are a *hint* "
        "of two populations, not proof. A high p90/p50 with BC below 0.555 is a long tail, "
        "not a second mode. These are descriptive diagnostics only.\n")
    return results


# ---------------------------------------------------------------- 0c
def analyse_0c(d, fw, fh, out, view, rep, lane_map, pos_tol):
    rep(f"\n### 0c — probe availability per Truck / LCV ({view})\n")
    du = unclipped(d, fw, fh)
    if lane_map is None:
        rep("! no track_lane_assignment.csv for this view — counts below ignore lane "
            "and are therefore an **optimistic upper bound**\n")
    lm = lane_map or {}

    # probe tracks: one representative position per (track, y) sample retained
    probes = du[du.class_name.isin(PROBES)][["track_id", "class_name", "xc", "yb"]].copy()
    probes["lane"] = probes.track_id.map(lm) if lane_map else 0

    rows = []
    for cls in TARGETS:
        tgt = du[du.class_name == cls]
        for tid, g in tgt.groupby("track_id"):
            y = float(np.median(g.yb))
            lane = lm.get(tid, None) if lane_map else 0
            p = probes if not lane_map else probes[probes.lane == lane]
            near = p[np.abs(p.yb - y) <= pos_tol]
            n_2w = near[near.class_name == "Two-wheeler"].track_id.nunique()
            n_3w = near[near.class_name == "Three-wheeler"].track_id.nunique()
            rows.append(dict(view=view, cls=cls, track_id=tid, lane=lane, yb=y,
                             n_probe_tracks=n_2w + n_3w, n_2w=n_2w, n_3w=n_3w))
    if not rows:
        rep("no Truck or LCV tracks on this view\n")
        return None
    pc = pd.DataFrame(rows)
    pc.to_csv(out / f"0c_probe_counts_{view}.csv", index=False)

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 3.6), squeeze=False)
    rep("| class | n tracks | median probes | <3 probes | ≥8 probes | lanes with 0 probes anywhere |")
    rep("|---|---|---|---|---|---|")
    for i, cls in enumerate(TARGETS):
        s = pc[pc.cls == cls]
        ax = axes[0][i]
        if s.empty:
            ax.axis("off")
            rep(f"| {cls} | 0 | — | — | — | — |")
            continue
        v = s.n_probe_tracks.values
        if lane_map:
            lanes_of_cls = set(s.lane.dropna().unique())
            lanes_with_probes = set(probes.lane.dropna().unique())
            dead = len(lanes_of_cls - lanes_with_probes)
        else:
            dead = "n/a"
        ax.hist(v, bins=range(0, int(max(v.max(), 10)) + 2), color="#54A24B",
                edgecolor="white", linewidth=0.5)
        ax.axvline(3, color="#E45756", ls="--", lw=1.3, label="MIN_PROBES=3")
        ax.axvline(8, color="#F58518", ls="--", lw=1.3, label="K=8")
        ax.set_title(f"{cls}: probes at comparable position\n(n={len(v)} tracks)", fontsize=9)
        ax.set_xlabel("probe tracks")
        ax.legend(fontsize=7)
        rep(f"| {cls} | {len(v)} | {np.median(v):.0f} | {100*np.mean(v<3):.0f}% | "
            f"{100*np.mean(v>=8):.0f}% | {dead} |")
    fig.suptitle(f"0c — {view}: probe availability (±{pos_tol:.0f} px in y, same lane)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out / f"0c_probe_counts_{view}.png", dpi=130)
    plt.close(fig)
    rep(f"\n![0c probes](0c_probe_counts_{view}.png)\n")
    rep("Tier-1 (near neighbours, K=8, MIN_PROBES=3) carries the work only if the "
        "'<3 probes' column is small. Lanes with 0 probes anywhere fall to Tier 4 = UNKNOWN.\n")
    return pc


# ---------------------------------------------------------------- driver
def discover(root):
    """Find (view_name, detections_csv, lane_assignment_csv) triples under root."""
    root = Path(root)
    found = []
    for csv in sorted(root.rglob("*.csv")):
        name = csv.name.lower()
        if "detection" not in name:
            continue
        lane = csv.parent / "track_lane_assignment.csv"
        view = str(csv.parent.relative_to(root)) or csv.stem
        found.append((view.replace(os.sep, "_") or csv.stem, csv,
                      lane if lane.exists() else None))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="Results/ directory (searched recursively for *detections*.csv)")
    ap.add_argument("out", help="output directory for the report and plots")
    ap.add_argument("--view", action="append", default=[],
                    help="explicit view as NAME=path/to/detections.csv (repeatable)")
    ap.add_argument("--lanes", action="append", default=[],
                    help="explicit lane file as NAME=path/to/track_lane_assignment.csv")
    ap.add_argument("--pos-tol-frac", type=float, default=0.05,
                    help="0c: 'comparable position' tolerance in y, as a fraction of frame "
                         "height (default 0.05)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lane_override = dict(s.split("=", 1) for s in a.lanes)

    views = []
    for s in a.view:
        n, p = s.split("=", 1)
        views.append((n, Path(p), Path(lane_override[n]) if n in lane_override else None))
    if not views:
        views = discover(a.root)
    if not views:
        raise SystemExit(f"no *detections*.csv found under {a.root}")

    lines = []
    rep = lambda s="": lines.append(s)
    rep("# Phase 0 — feasibility of length-based Truck/LCV subclassification\n")
    rep(f"Source: `{a.root}`  ·  views: {', '.join(v[0] for v in views)}\n")

    verdicts = {}
    for view, det_path, lane_path in views:
        print(f"[{view}] {det_path}")
        d = load_detections(det_path)
        fw, fh = frame_size(d)
        y0, r, n_tw = horizon(d, fw, fh)
        lane_map, ambig = load_lanes(lane_path)
        rep(f"\n## {view}\n")
        rep(f"- file: `{det_path}`")
        rep(f"- frame: {fw}x{fh}  ·  detections: {len(d):,}  ·  tracks: {d.track_id.nunique():,}")
        cc = d.groupby("class_name").track_id.nunique().sort_values(ascending=False)
        rep(f"- tracks per class: " + ", ".join(f"{k} {v}" for k, v in cc.items()))
        clip = 1 - len(unclipped(d, fw, fh)) / max(len(d), 1)
        rep(f"- detections touching a frame edge (excluded from measurement): {100*clip:.1f}%")
        if lane_map:
            rep(f"- lane assignment: {len(lane_map)} tracks, "
                f"{len(set(lane_map.values()))} lanes, {ambig} tracks span >1 lane")
        else:
            rep(f"- lane assignment: **not found** — 0c degraded, see below")
        if y0 is not None:
            rep(f"- horizon fit on {n_tw} Three-wheeler boxes: y0={y0:.0f}, r={r:.2f}")

        best = analyse_0a(d, fw, fh, y0, out, view, rep)
        if best is None:
            best = "bh"
            rep("\n(0a inconclusive — 0b below falls back to `bh`; treat with suspicion)\n")
        res = analyse_0b(d, fw, fh, y0, out, view, rep, best)
        pc = analyse_0c(d, fw, fh, out, view, rep, lane_map, a.pos_tol_frac * fh)
        verdicts[view] = (best, res, pc)

    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {out/'report.md'}")


if __name__ == "__main__":
    main()
