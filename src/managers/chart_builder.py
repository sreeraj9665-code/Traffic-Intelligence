"""
Chart rendering for the unified PDF report.

Palette and mark rules follow the data-viz method: categorical hues assigned in
fixed order and never cycled, one axis, thin marks, hairline recessive grid,
selective direct labels, a legend whenever two or more series are present. The
eight-slot categorical palette below is the validated reference instance - it
clears the lightness band, chroma floor, adjacent-pair CVD separation and the
normal-vision floor on a light surface. Three slots sit under 3:1 contrast, which
obliges relief: every chart in this report is rendered beside its own data table,
and bar ends carry visible value labels.

A single-series chart uses ONE hue, not eight - colour distinguishes series, not
bars. Past eight series the surplus folds into "Other" rather than inventing a
ninth hue.
"""
import io
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical palette, light mode, in fixed order.
SERIES: List[str] = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                     "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e3e2de"
NEUTRAL = "#2a78d6"     # single-series hue
MUTED = "#b9b8b2"       # de-emphasised marks

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "text.color": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


def _finish(fig, ax, xlabel: Optional[str] = None, grid_axis: str = "x"):
    """Hairline recessive chrome. Solid, never dashed."""
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color(GRID)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=INK_2)
    fig.tight_layout(pad=0.6)


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=190, facecolor=SURFACE)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def bar_h(labels: Sequence[str], values: Sequence[float], *,
          width: float = 6.6, highlight: Optional[str] = None,
          xlabel: str = "vehicles") -> Optional[bytes]:
    """
    Single-series horizontal bars, one hue. Value labels sit outside the bar end,
    so a short bar never clips its own label.
    """
    pairs = [(l, v) for l, v in zip(labels, values)]
    if not pairs or sum(v for _, v in pairs) == 0:
        return None
    pairs.sort(key=lambda p: p[1])
    ls = [p[0] for p in pairs]
    vs = [float(p[1]) for p in pairs]

    h = max(1.5, 0.30 * len(ls) + 0.75)
    fig, ax = plt.subplots(figsize=(width, h))
    colors = [NEUTRAL if (highlight is None or l == highlight) else MUTED for l in ls]
    ax.barh(range(len(ls)), vs, height=0.62, color=colors, zorder=3)
    ax.set_yticks(range(len(ls)))
    ax.set_yticklabels(ls, fontsize=8)
    pad = max(vs) * 0.015 if max(vs) else 0.2
    for i, v in enumerate(vs):
        ax.text(v + pad, i, "%d" % round(v), va="center", ha="left",
                fontsize=7.8, color=INK)
    ax.set_xlim(0, max(vs) * 1.13)
    _finish(fig, ax, xlabel, grid_axis="x")
    return _png(fig)


def grouped_bar(labels: Sequence[str], series: Dict[str, Sequence[float]], *,
                width: float = 6.6, ylabel: str = "vehicles") -> Optional[bytes]:
    """Two or more series side by side. Legend always present; 2pt gaps."""
    names = [k for k in series if any(series[k])]
    if not names or not labels:
        return None
    n = len(names)
    x = np.arange(len(labels), dtype=float)
    bw = 0.78 / n
    fig, ax = plt.subplots(figsize=(width, 2.9))
    for i, nm in enumerate(names):
        ax.bar(x + i * bw - 0.39 + bw / 2, [float(v) for v in series[nm]],
               width=bw * 0.9, label=nm, color=SERIES[i % len(SERIES)], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8, rotation=0 if len(labels) <= 8 else 40,
                       ha="center" if len(labels) <= 8 else "right")
    ax.set_ylabel(ylabel, fontsize=8, color=INK_2)
    leg = ax.legend(frameon=False, fontsize=7.8, ncol=min(n, 4),
                    loc="upper right")
    for t in leg.get_texts():
        t.set_color(INK_2)
    _finish(fig, ax, None, grid_axis="y")
    return _png(fig)


def stacked_bar_h(row_labels: Sequence[str], series_names: Sequence[str],
                  matrix: Sequence[Sequence[float]], *,
                  width: float = 6.6, xlabel: str = "vehicles",
                  max_series: int = 8) -> Optional[bytes]:
    """
    Composition per row (lane, line). Surplus series past max_series fold into
    "Other" rather than inventing a ninth hue. A 2pt surface gap separates
    segments instead of a drawn border.
    """
    if not row_labels or not series_names:
        return None
    m = np.asarray(matrix, dtype=float)
    if m.size == 0 or m.sum() == 0:
        return None

    order = np.argsort(-m.sum(axis=0))
    keep = list(order[:max_series])
    rest = list(order[max_series:])
    names = [series_names[i] for i in keep]
    cols = [m[:, i] for i in keep]
    if rest:
        names.append("Other")
        cols.append(m[:, rest].sum(axis=1))

    h = max(1.7, 0.36 * len(row_labels) + 1.0)
    fig, ax = plt.subplots(figsize=(width, h))
    left = np.zeros(len(row_labels))
    for i, (nm, col) in enumerate(zip(names, cols)):
        ax.barh(range(len(row_labels)), col, left=left, height=0.6,
                label=nm, color=SERIES[i % len(SERIES)], zorder=3,
                edgecolor=SURFACE, linewidth=1.4)   # surface gap, not a border
        left += col
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    for i, tot in enumerate(left):
        if tot > 0:
            ax.text(tot + left.max() * 0.012, i, "%d" % round(tot),
                    va="center", ha="left", fontsize=7.8, color=INK)
    ax.set_xlim(0, left.max() * 1.1)
    leg = ax.legend(frameon=False, fontsize=7.6, ncol=min(len(names), 5),
                    loc="lower right", bbox_to_anchor=(1.0, 1.01))
    for t in leg.get_texts():
        t.set_color(INK_2)
    _finish(fig, ax, xlabel, grid_axis="x")
    return _png(fig)
