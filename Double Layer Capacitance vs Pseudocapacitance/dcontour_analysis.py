"""
D-ConToUR Analysis Module
Pure-Python backend for CV deconvolution, contour analysis, and
Randles-Ševčík fitting.  All plotting functions return matplotlib Figure
objects instead of calling plt.show(), so they work in notebooks and in
the Streamlit front-end.
"""

from __future__ import annotations

import csv
import functools
import glob
import io
import os
import threading
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scipy.special
from scipy.integrate import simpson as simps
from scipy.optimize import curve_fit, nnls
from scipy.signal import find_peaks, savgol_filter
from sklearn.metrics import r2_score


# Matplotlib (its mathtext parser and pyplot state) is not thread-safe, and
# Streamlit can briefly run an old and a new script run at the same time
# (e.g. when a checkbox is clicked while plots are still being drawn). One
# process-wide lock, stored on the matplotlib module so it survives the
# importlib.reload() done by the app, serialises all plotting.
MPL_LOCK = getattr(matplotlib, "_dcontour_lock", None)
if MPL_LOCK is None:
    MPL_LOCK = threading.RLock()
    matplotlib._dcontour_lock = MPL_LOCK

# np.trapezoid only exists in NumPy >= 2.0; older NumPy uses np.trapz.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

EPS0 = 8.854187817e-12  # vacuum permittivity, F/m

# At or below this migration length, C_pseudo = eps*A/d - b(avg) is forced to
# zero instead of blowing up numerically (d this small is effectively zero
# for this estimate).
CPSEUDO_MIN_D = 1e-15  # m


def _compute_cpseudo(d_arr: np.ndarray, eps: float, A: float,
                     b_avg: float = 0.0) -> np.ndarray:
    """
    C_pseudo = eps*A/d - b(avg) at every potential point, with C_pseudo forced
    to 0.0 wherever d <= CPSEUDO_MIN_D (1e-15 m) — this also covers d <= 0.

    b_avg is the mean double-layer capacitance (C_DL, i.e. the scan-rate-linear
    "b" fitting coefficient averaged over potential) for the corresponding
    branch, already computed elsewhere via `_branch_cdl`.

    Negative capacitance is not physically accepted: any resulting C_pseudo
    value below zero (or NaN, e.g. when b_avg is NaN) is clamped to 0.0.
    """
    d_arr = np.asarray(d_arr, dtype=float)
    if not np.isfinite(b_avg):
        b_avg = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        c_pseudo = np.where(d_arr > CPSEUDO_MIN_D, eps * A / d_arr - b_avg, 0.0)
    c_pseudo = np.nan_to_num(c_pseudo, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(c_pseudo, 0.0, None)


# Axis numbers (tick labels) are drawn this many times larger than `fontsize`
# unless the style dict carries an explicit "ticksize".
TICK_LABEL_SCALE = 1.3
# Same for the x- / y-axis titles (override with an explicit "axislabelsize").
AXIS_LABEL_SCALE = 1.2

# Default plot style parameters
PLOT_STYLE: dict[str, Any] = dict(
    plwidth=13,
    fontsize=18,
    lw=2,
    padlen=12,
    ticklen=10,
    tickdir="in",
)


def _apply_style(fontsize: int, lw: float, ticklen: float, tickdir: str,
                 padlen: float, ticksize: float | None = None,
                 axislabelsize: float | None = None) -> None:
    """Apply rcParams globally for a consistent publication look.

    *ticksize* is the font size of the x- and y-axis numbers (tick labels) and
    *axislabelsize* that of the x- / y-axis titles.  If omitted they default
    to ``TICK_LABEL_SCALE`` / ``AXIS_LABEL_SCALE`` x *fontsize*, i.e. larger
    than the legend text.
    """
    if ticksize is None:
        ticksize = fontsize * TICK_LABEL_SCALE
    if axislabelsize is None:
        axislabelsize = fontsize * AXIS_LABEL_SCALE
    font = "DejaVu Sans"
    params = {
        "legend.fontsize": fontsize,
        "font.family": "sans-serif",
        "font.sans-serif": font,
        "font.weight": "regular",
        "axes.labelsize": axislabelsize,
        "axes.titlesize": fontsize,
        "xtick.labelsize": ticksize,
        "ytick.labelsize": ticksize,
        "xtick.major.width": lw,
        "xtick.major.size": ticklen,
        "xtick.minor.visible": True,
        "xtick.minor.width": 3 / 4 * lw,
        "xtick.minor.size": ticklen / 2,
        "ytick.major.width": lw,
        "ytick.major.size": ticklen,
        "ytick.minor.visible": True,
        "ytick.minor.width": 3 / 4 * lw,
        "ytick.minor.size": ticklen / 2,
        "axes.labelweight": "regular",
        "axes.linewidth": lw,
        "axes.titlepad": 18,
        "xtick.direction": tickdir,
        "ytick.direction": tickdir,
        "xtick.major.pad": padlen,
        "ytick.major.pad": padlen,
        "xtick.minor.pad": padlen,
        "ytick.minor.pad": padlen,
        "xtick.top": True,
        "ytick.right": True,
        "axes.edgecolor": "k",
        "xtick.color": "k",
        "ytick.color": "k",
    }
    plt.rcParams.update(params)


# Legend placement
#
# LEGEND_PLACEMENT controls where every legend is drawn:
#   "auto"    (default) legend goes in the best spot inside the plot box; if it
#             still covers any plotted data (lines, filled areas, bars,
#             markers) it is moved outside, to the right of the plot box.
#   "inside"  always inside the plot box (matplotlib's loc="best").
#   "outside" always to the right of the plot box.
LEGEND_PLACEMENT = "auto"
_LEGEND_OUTSIDE = dict(loc="center left", bbox_to_anchor=(1.02, 0.5))


def _legend_overlaps_data(ax: plt.Axes, leg) -> bool:
    """True if the legend's box covers any plotted data in *ax*."""
    from matplotlib.collections import Collection, PathCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ax.figure.canvas.draw()
    bb = leg.get_window_extent()
    for art in (*ax.lines, *ax.collections, *ax.patches):
        if not art.get_visible():
            continue
        try:
            if isinstance(art, Line2D):
                if len(art.get_xydata()) == 0:      # e.g. invisible legend handle
                    continue
                path = art.get_transform().transform_path(art.get_path())
                hit = path.intersects_bbox(bb, filled=False)
            elif isinstance(art, PathCollection):   # scatter markers
                offs = np.asarray(art.get_offsets(), dtype=float)
                if offs.size == 0:
                    continue
                pts = art.get_offset_transform().transform(offs)
                pts = pts[np.all(np.isfinite(pts), axis=1)]
                hit = bool(np.any(
                    (pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1)
                    & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)))
            elif isinstance(art, Collection):       # stackplot / fill_between
                trans = art.get_transform()
                hit = any(trans.transform_path(p).intersects_bbox(bb, filled=True)
                          for p in art.get_paths() if len(p.vertices))
            elif isinstance(art, Patch):            # bars
                path = art.get_transform().transform_path(art.get_path())
                hit = path.intersects_bbox(bb, filled=True)
            else:
                continue
        except Exception:
            continue
        if hit:
            return True
    return False


def _legend_outside(ax: plt.Axes, **kwargs):
    """Legend to the right of the plot box; the figure is widened by the
    legend's width so the plot box itself keeps its size."""
    leg = ax.legend(**{**kwargs, **_LEGEND_OUTSIDE})
    if leg is not None:
        try:
            fig = ax.figure
            fig.canvas.draw()
            leg_w_in = leg.get_window_extent().width / fig.dpi
            fig.set_size_inches(fig.get_figwidth() + leg_w_in * 1.1,
                                fig.get_figheight())
        except Exception:
            pass
    return leg


def _fit_ylabel(fig: plt.Figure, ax: plt.Axes, min_fontsize: float = 8.0) -> None:
    """Make sure the y-axis label is printed fully.

    Applies tight_layout, then, if the y-label is taller than the axes (so it
    would be cut off at the figure edge), shrinks its font size step by step
    (single line, no wrapping) until the whole label fits with some margin.
    """
    label = ax.yaxis.label
    try:
        fig.tight_layout()
    except Exception:
        pass

    fit_frac = 0.98

    def _excess() -> float:
        """Factor (> 1) by which the label is too tall; <= 1 when it fits."""
        fig.canvas.draw()
        bb = label.get_window_extent()
        axes_h = ax.get_window_extent().height
        fig_h = fig.bbox.height
        ratio = bb.height / max(axes_h * fit_frac, 1.0)
        # Also keep the label inside the figure (5 % margin top and bottom).
        if bb.y1 > fig_h * 0.95 or bb.y0 < fig_h * 0.05:
            ratio = max(ratio, 1.05)
        if bb.x0 < 0:
            ratio = max(ratio, 1.05)
        return ratio

    try:
        for _ in range(80):
            ratio = _excess()
            if ratio <= 1.0 or label.get_fontsize() <= min_fontsize:
                break
            # Shrink proportionally (text height scales linearly with font
            # size, so this lands on the target in ~1-2 steps).
            factor = min(0.995, 1.0 / ratio)
            label.set_fontsize(max(label.get_fontsize() * factor, min_fontsize))
            try:
                fig.tight_layout()
            except Exception:
                pass
    except Exception:
        # Measuring failed for some reason: don't leave the label at full
        # size (it may be clipped) -- shrink it by a safe fixed amount.
        label.set_fontsize(max(label.get_fontsize() * 0.6, min_fontsize))


def _smart_legend(ax: plt.Axes, **kwargs):
    """Draw the legend of *ax* following ``LEGEND_PLACEMENT`` (see above)."""
    mode = str(LEGEND_PLACEMENT).lower()
    if mode == "outside":
        return _legend_outside(ax, **kwargs)
    leg = ax.legend(**kwargs)
    if leg is None or mode != "auto":
        return leg
    try:
        ax.figure.tight_layout()    # final axes size, so the overlap test is exact
        overlaps = _legend_overlaps_data(ax, leg)
    except Exception:
        return leg
    if overlaps:
        leg.remove()
        leg = _legend_outside(ax, **kwargs)
    return leg

_MATCHED_REF_CACHE: dict = {}
_MATCHED_REF_LEGEND_LABELS = [
    "i Faradaic (100.0%)", "i Capacitive (100.0%)",
    "i Pseudocapacitive (100.0%)", "i total @v=1000.00 mV/s",
]


def _matched_reference(style: dict) -> dict:
    """Margins (inches) and legend width (inches) shared by the CV family."""
    key = tuple(sorted((k, str(v)) for k, v in style.items()))
    if key in _MATCHED_REF_CACHE:
        return _MATCHED_REF_CACHE[key]

    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    W, H = style["plwidth"], style["plwidth"] * 0.6
    fig, ax = plt.subplots(figsize=(W, H))
    for lab in _MATCHED_REF_LEGEND_LABELS:
        ax.plot([-0.5, 0.4], [-1.5, 1.0], label=lab)
    ax.set_xlim(-0.6, 0.5)
    ax.set_ylim(-1.5, 1.0)
    ax.set_title("Charge Contributions @v=100.13 mV/s  R²=0.9976")
    ax.set_xlabel(_xlabel_potential("Ag|AgCl"))
    ax.set_ylabel("Current, $i$ / mA")
    fig.tight_layout()
    pos = ax.get_position()
    leg = ax.legend(frameon=False, **_LEGEND_OUTSIDE)
    fig.canvas.draw()
    ref = {
        "left":     pos.x0 * W,
        "right":    (1 - pos.x1) * W,
        "bottom":   pos.y0 * H,
        "top":      (1 - pos.y1) * H,
        "legend_w": leg.get_window_extent().width / fig.dpi,
    }
    plt.close(fig)
    _MATCHED_REF_CACHE[key] = ref
    return ref


def _finish_matched_cv(fig: plt.Figure, ax: plt.Axes, style: dict,
                       **legend_kwargs) -> None:
    """Final layout + legend for the CV family (see comment block above)."""
    from matplotlib.patches import Rectangle

    ref = _matched_reference(style)
    W, H = style["plwidth"], style["plwidth"] * 0.6

    # Margins: the shared reference, enlarged only if this plot really needs
    # more room (e.g. very wide y tick labels) so nothing is ever clipped.
    fig.set_size_inches(W, H)
    fig.tight_layout()
    pos = ax.get_position()
    L = max(pos.x0 * W,           ref["left"])
    R = max((1 - pos.x1) * W,     ref["right"])
    B = max(pos.y0 * H,           ref["bottom"])
    T = max((1 - pos.y1) * H,     ref["top"])
    ax_w, ax_h = W - L - R, H - B - T

    def _place(fig_w: float) -> None:
        fig.set_size_inches(fig_w, H)
        ax.set_position([L / fig_w, B / H, ax_w / fig_w, ax_h / H])

    _place(W)
    leg = ax.legend(**legend_kwargs)
    fig_w = W
    if leg is not None:
        mode = str(LEGEND_PLACEMENT).lower()
        outside = mode == "outside"
        if mode == "auto":
            try:
                outside = _legend_overlaps_data(ax, leg)
            except Exception:
                outside = False
        if outside:
            leg.remove()
            leg = ax.legend(**{**legend_kwargs, **_LEGEND_OUTSIDE})
            fig.canvas.draw()
            leg_w = leg.get_window_extent().width / fig.dpi
            fig_w = W + max(leg_w, ref["legend_w"]) * 1.1 + 0.02 * ax_w
            _place(fig_w)

    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                             fill=False, edgecolor="none", linewidth=0))


# CV model (fitted at every potential point across all scan rates)
def _cv_model(v_fit: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * np.sqrt(v_fit) + b * v_fit + c * v_fit ** 1.5


def _fit_cv_coefficients(
    design_scaled: np.ndarray, col_norm: np.ndarray, y: np.ndarray,
) -> tuple[float, float, float]:
    """
    Solve  y ≈ a·√v + b·v + c·v^1.5  with a, b, c >= 0 at one potential.

    The model is LINEAR in (a, b, c), so the exact bounded least-squares
    optimum is found with non-negative least squares (NNLS). This replaces
    ``scipy.optimize.curve_fit``, which starts from p0 = (1, 1, 1) and uses
    relative tolerances: for currents of order 1e-7 mA (e.g. data in A) it
    stops at p0 immediately, returning coefficients ~1e6x too large and an
    R² of -10^4 … -10^6. NNLS is independent of the current magnitude/units.

    *design_scaled* is the design matrix with unit-norm columns and
    *col_norm* the column norms used to scale it.
    """
    y = np.asarray(y, dtype=float)
    y_scale = float(np.max(np.abs(y)))
    if not np.isfinite(y_scale) or y_scale == 0.0:
        return 0.0, 0.0, 0.0
    coef, _ = nnls(design_scaled, y / y_scale)
    a, b, c = coef * y_scale / col_norm
    return float(a), float(b), float(c)


# Data loading
def _read_file(
    fp: str,
    col_E: int = 0,
    col_I: int = 1,
    col_t: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read a data file and return (E, I, t) arrays.

    Works with any delimiter (tab, comma, space/whitespace) and any
    file extension (.txt, .csv, .dat, …).  The first non-blank,
    non-comment row is treated as a header and skipped.

    col_E, col_I, col_t : zero-based column indices for potential,
                          current, and time respectively.
    Extra columns are silently ignored.
    """
    with open(fp, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()

    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith(("#", "%"))]

    if len(lines) < 2:
        raise ValueError("File has fewer than 2 data rows.")

    try:
        dialect = csv.Sniffer().sniff(lines[1], delimiters="\t,; ")
        detected_delimiter = dialect.delimiter
    except csv.Error:
        detected_delimiter = None

    data_text = "\n".join(lines[1:])

    delimiters_to_try: list = []
    if detected_delimiter:
        delimiters_to_try.append(detected_delimiter)
    for d in ("\t", ",", None):
        if d not in delimiters_to_try:
            delimiters_to_try.append(d)

    min_cols_needed = max(col_E, col_I, col_t) + 1

    last_exc: Exception | None = None
    for delim in delimiters_to_try:
        try:
            kwargs = {"dtype": float}
            if delim is not None:
                kwargs["delimiter"] = delim
            data = np.loadtxt(io.StringIO(data_text), **kwargs)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            if data.shape[1] < min_cols_needed:
                raise ValueError(
                    f"Only {data.shape[1]} column(s) found; "
                    f"column assignment requires at least {min_cols_needed}."
                )
            return data[:, col_E], data[:, col_I], data[:, col_t]
        except Exception as exc:
            last_exc = exc
            continue

    raise ValueError(
        f"Could not parse file with any delimiter. Last error: {last_exc}"
    ) from last_exc


def prepare_data(
    folder_path: str,
    reference: str,
    col_E: int = 0,
    col_I: int = 1,
    col_t: int = 2,
    e_scale: float = 1.0,
    t_scale: float = 1.0,
    row_start: int = 2,
    row_end: int = 51,
) -> tuple[list, list]:
    """
    Read all CV files in *folder_path* (.txt, .csv, .dat),
    compute scan rates, and return them sorted in ascending scan-rate order.

    col_E, col_I, col_t : zero-based column indices specifying which
                          column in each file contains E, I, and t.
    e_scale : factor to convert raw E values to **V**
              (e.g. 0.001 if the file stores mV, 1.0 if already V).
    t_scale : factor to convert raw t values to **s**
              (e.g. 0.001 for ms→s, 60.0 for min→s, 1.0 if already s).
    row_start, row_end : 1-based data-row numbers (row 1 = first data row
              after the header) of the two points used to estimate each
              file's scan rate:  v = |(E[row_end] - E[row_start]) /
              (t[row_end] - t[row_start])|.  Defaults (2, 51) reproduce the
              earlier hard-coded behaviour.

    Returns
    -------
    sorted_curves : list of (E_V, I, t_s) tuples  — E in V, t in s
    sorted_v      : list of scan rates in mV/s
    """
    patterns = ("*.txt", "*.csv", "*.dat")
    file_paths: list[str] = []
    for pat in patterns:
        file_paths.extend(glob.glob(os.path.join(folder_path, pat)))
    file_paths = sorted(set(file_paths))

    if not file_paths:
        raise FileNotFoundError(
            f"No .txt, .csv, or .dat files found in: {folder_path}"
        )

    if row_start < 1 or row_end < 1 or row_end == row_start:
        raise ValueError(
            "Scan-rate rows must be >= 1 and the initial and final rows must differ."
        )
    i0, i1 = row_start - 1, row_end - 1   # 0-based indices

    curves, v_list = [], []
    for fp in file_paths:
        try:
            E, I, t = _read_file(fp, col_E=col_E, col_I=col_I, col_t=col_t)
        except Exception as exc:
            raise ValueError(
                f"Could not read '{os.path.basename(fp)}': {exc}"
            ) from exc

        # Convert to SI base units expected by the rest of the analysis.
        E = E * e_scale   # → V
        t = t * t_scale   # → s

        if len(E) <= max(i0, i1):
            raise ValueError(
                f"'{os.path.basename(fp)}' has only {len(E)} data rows, but the "
                f"scan-rate row selection needs row {max(row_start, row_end)}."
            )
        dt = t[i1] - t[i0]
        if dt == 0:
            raise ValueError(
                f"'{os.path.basename(fp)}': time values at rows {row_start} and "
                f"{row_end} are identical; choose different rows for the scan rate."
            )
        v = np.abs((E[i1] - E[i0]) / dt * 1000.0)        # mV/s
        curves.append((E, I, t))
        v_list.append(v)

    # Truncate all curves to the shortest file so every array has equal length.
    min_len = min(len(E) for E, _I, _t in curves)
    curves = [(E[:min_len], I[:min_len], t[:min_len]) for E, I, t in curves]

    order = np.argsort(v_list)
    return [curves[i] for i in order], [v_list[i] for i in order]


# Peak position correction (IR-drop / ohmic calibration — oxidation AND
# reduction branches)
#
# Adapted from the reference deConV MATLAB App ("Peak position correction"
# button, function `PeakpositioncorrectionButtonPushed2` in
# deConV_MATLAB_GUI.mlapp).  When uncompensated (ohmic) resistance is
# present, the measured peak potential drifts away from the true peak
# potential in proportion to the peak current:
#
#       E_peak,measured = E_peak,true + i_peak * R
#
# The correction is applied to each branch independently:
#
#   * oxidation branch  (I >= 0): anodic peaks (local maxima of I)
#   * reduction branch  (I <  0): cathodic peaks (local minima of I)
#
# For each branch the routine
# 1) detects that branch's current peak(s) at every scan rate,
# 2) fits a line of peak current vs. peak potential across scan rates to
#    estimate the branch's dI/dE slope (~ 1/R),
# 3) shifts every data point of that branch by i / (dI/dE), i.e.
#
#       E_corrected = E - i / (dI/dE)
#
# The same formula works for both branches: on the oxidation branch i > 0 so
# the points move to lower potential; on the reduction branch i < 0 so the
# points move to higher potential -- in both cases *back toward* the true
# (ohmic-drop-free) peak potential.  Because the shift is proportional to i,
# it is exactly zero where i = 0, so the two branches join continuously at
# the zero-current crossings.
_BRANCH_NAMES = {"ox": "oxidation", "red": "reduction"}


def _smooth_current(I: np.ndarray, window: int) -> np.ndarray:
    """
    Savitzky-Golay smoothing (cubic) used only for locating peaks, so a
    noisy or flat/shouldered peak top gives a stable peak position. *window*
    is a number of data points; values < 5 disable smoothing. Even windows
    are bumped to the next odd number and clamped to the data length.
    """
    I = np.asarray(I, dtype=float)
    window = int(window or 0)
    if window < 5 or I.size < 5:
        return I
    window += (window % 2 == 0)
    if window > I.size:
        window = I.size if I.size % 2 == 1 else I.size - 1
    if window < 5:
        return I
    return savgol_filter(I, window, 3)


def _detect_branch_peaks(
    I: np.ndarray, prominence_frac: float, branch: str = "ox",
    smooth_window: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect the current peaks of one branch.

    branch = "ox"  : oxidation (anodic) peaks  — local maxima of I with I > 0
    branch = "red" : reduction (cathodic) peaks — local minima of I with I < 0

    Peaks are returned in the order they occur along the curve (matching
    the behaviour of MATLAB's ``findpeaks``), not sorted by prominence.
    The prominence threshold is *prominence_frac* times the largest
    current magnitude of that branch.

    Returns (indices, values) where *values* are the corresponding I values
    (negative for the reduction branch).
    """
    if branch not in _BRANCH_NAMES:
        raise ValueError(f"branch must be 'ox' or 'red', got {branch!r}")
    I = _smooth_current(I, smooth_window)
    if I.size < 3:
        return np.array([], dtype=int), np.array([])
    # Work on the branch's "positive-going" signal so the same logic serves
    # both branches (a cathodic peak is an anodic peak of -I).
    s = I if branch == "ox" else -I
    peak_ref = float(np.nanmax(s))
    if not np.isfinite(peak_ref) or peak_ref <= 0:
        return np.array([], dtype=int), np.array([])
    prom = max(peak_ref * prominence_frac, 1e-12)
    try:
        idx, _ = find_peaks(s, prominence=prom)
    except Exception:
        return np.array([], dtype=int), np.array([])
    idx = idx[s[idx] > 0]     # keep only peaks that sit on this branch
    return idx, I[idx]


def _detect_oxidation_peaks(
    I: np.ndarray, prominence_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible alias for ``_detect_branch_peaks(..., "ox")``."""
    return _detect_branch_peaks(I, prominence_frac, "ox")


def _fit_branch_slope(
    curves: list,
    scan_rates: list,
    branch: str,
    prominence_frac: float,
    min_r2: float,
    min_e_spread: float,
    smooth_window: int = 0,
) -> dict:
    """
    Estimate dI/dE for one branch from its peaks across scan rates.

    Returns a dict with keys: slope, r2, n_peaks, applied, skip_reason,
    v_mVs, E_peak, I_peak  (E_peak / I_peak have shape (n_peaks, n_scans)).
    """
    n_scans = len(curves)
    out: dict = {
        "slope": np.nan,
        "r2": np.nan,
        "n_peaks": 0,
        "applied": False,
        "skip_reason": None,
        "v_mVs": np.asarray(scan_rates, dtype=float),
        "E_peak": np.empty((0, n_scans)),
        "I_peak": np.empty((0, n_scans)),
    }

    # Reference peak count, from this branch of the first (lowest-rate)
    # scan — mirrors the MATLAB heuristic.
    _E0, I0, _t0 = curves[0]
    idx0, _ = _detect_branch_peaks(np.asarray(I0, dtype=float),
                                   prominence_frac, branch, smooth_window)
    num_peaks = len(idx0)
    out["n_peaks"] = num_peaks
    if num_peaks == 0:
        out["skip_reason"] = "no_peaks"
        return out

    E_peak = np.full((num_peaks, n_scans), np.nan)
    I_peak = np.full((num_peaks, n_scans), np.nan)
    peak_idx: list = []     # per scan rate: indices of the tracked peaks
    for k, (E, I, _t) in enumerate(curves):
        E = np.asarray(E, dtype=float)
        I = np.asarray(I, dtype=float)
        idx, val = _detect_branch_peaks(I, prominence_frac, branch, smooth_window)
        n = min(num_peaks, len(idx))
        if n:
            E_peak[:n, k] = E[idx[:n]]
            I_peak[:n, k] = val[:n]
        peak_idx.append(np.asarray(idx[:n], dtype=int))
    out["E_peak"], out["I_peak"] = E_peak, I_peak
    out["peak_idx"] = peak_idx
    out["min_r2"] = min_r2
    out["min_e_spread"] = min_e_spread

    # Average dI/dE slope (and mean R²) across all tracked peak indices —
    # but only over peaks whose fit is actually trustworthy. For every
    # tracked peak we also keep the raw numbers and the reason it was
    # accepted/rejected, so the UI can explain *why* nothing was applied.
    slopes, r2s = [], []
    diag: list = []
    for p in range(num_peaks):
        d = {"peak": p + 1, "n_points": 0, "spread": np.nan,
             "spread_after": np.nan,
             "slope": np.nan, "r2": np.nan, "status": "ok"}
        ok = np.isfinite(E_peak[p]) & np.isfinite(I_peak[p])
        d["n_points"] = int(ok.sum())
        if ok.sum() < 2:
            d["status"] = "too_few_points"
            diag.append(d)
            continue
        d["spread"] = float(np.ptp(E_peak[p, ok]))
        if d["spread"] > 0:
            try:
                coeffs = np.polyfit(E_peak[p, ok], I_peak[p, ok], 1)
                pred = np.polyval(coeffs, E_peak[p, ok])
                d["slope"] = float(coeffs[0])
                d["r2"] = float(r2_score(I_peak[p, ok], pred))
            except Exception:
                pass
            if np.isfinite(d["slope"]) and d["slope"] > 0:
                # How far apart would this peak's positions still be after
                # shifting by i/slope? (Smaller = better aligned; shown even
                # if the fit is rejected, as a "what if" for tuning.)
                e_after = E_peak[p, ok] - I_peak[p, ok] / d["slope"]
                d["spread_after"] = float(np.ptp(e_after))
        if d["spread"] < min_e_spread:
            # This peak's potential barely moves across scan rates — it's
            # already aligned. Don't fit a slope to noise.
            d["status"] = "spread_too_small"
        elif not np.isfinite(d["r2"]) or d["r2"] < min_r2:
            d["status"] = "poor_fit"
        elif d["slope"] <= 0:
            # Physical model requires dI/dE > 0 for BOTH branches: a larger
            # |i_peak| comes with a peak displaced further from the true
            # potential in the direction of the sweep.
            d["status"] = "negative_slope"
        else:
            slopes.append(d["slope"])
            r2s.append(d["r2"])
        diag.append(d)
    out["peak_diag"] = diag

    slope = float(np.nanmean(slopes)) if slopes else np.nan
    out["slope"] = slope
    out["r2"] = float(np.nanmean(r2s)) if r2s else np.nan
    out["applied"] = bool(np.isfinite(slope) and slope != 0)
    if not out["applied"]:
        # Report the most informative reason (first rejected peak's status,
        # preferring a "real" failure over "too few points").
        statuses = [d["status"] for d in diag]
        for s in ("poor_fit", "negative_slope", "spread_too_small",
                  "too_few_points"):
            if s in statuses:
                out["skip_reason"] = s
                break
        else:
            out["skip_reason"] = "poor_fit"
    return out


def apply_peak_position_correction(
    curves: list,
    scan_rates: list,
    prominence_frac: float = 0.1,
    min_r2: float = 0.6,
    min_e_spread_frac: float = 0.01,
    branches: tuple = ("ox", "red"),
    smooth_window: int = 0,
) -> tuple[list, dict]:
    """
    IR-drop / peak-position correction, applied independently to the
    **oxidation** branch (I >= 0) and the **reduction** branch (I < 0).

    Because this correction shifts every point of a branch by its own
    ``i / (dI/dE)``, a poorly-determined slope doesn't just mis-place the
    peak — it warps the whole branch. The peak-current-vs-peak-potential
    fit used to estimate that slope is only trustworthy when the peak
    potential actually *moves* by a resolvable amount across scan rates. If
    the peaks are already well aligned (little/no real IR drop present),
    that fit is being asked to find a slope across a near-zero potential
    range, which is numerically ill-conditioned. To guard against the
    destructive behaviour this would cause, the fit of a branch is only
    trusted — and that branch is only corrected — when *all* of the
    following hold; otherwise that branch is returned unchanged:

    1) the tracked peak potential spreads by at least ``min_e_spread_frac``
       of the full potential window across scan rates (i.e. there is a
       real, resolvable drift to correct for);
    2) the peak-current-vs-peak-potential linear fit has R² >= ``min_r2``
       (the "drift" is a clean trend, not noise);
    3) the fitted slope dI/dE is positive, as required by the underlying
       physical model E_peak,measured = E_peak,true + i_peak * R (R > 0).

    Parameters
    ----------
    curves            : list of (E, I, t) tuples, one per scan rate (as
                         returned by ``prepare_data``).
    scan_rates        : list of scan rates (mV/s), same order as *curves*.
    prominence_frac   : minimum peak prominence, expressed as a fraction of
                         the branch's maximum |I| (default 0.1, matching
                         the reference MATLAB app).
    min_r2            : minimum R² required of the peak-current-vs-peak-
                         potential fit before it is trusted (default 0.6).
    min_e_spread_frac : minimum spread of the tracked peak potential across
                         scan rates, as a fraction of the full potential
                         window, required before a correction is attempted
                         (default 0.01, i.e. 1%).
    branches          : which branches to correct — any subset of
                         ``("ox", "red")`` (default: both).
    smooth_window     : Savitzky-Golay window (in data points) applied to
                         the current *only for locating peaks*, so noisy or
                         flat/shouldered peak tops give stable positions
                         and a cleaner fit. 0 (default) = no smoothing.

    Returns
    -------
    corrected_curves : list of (E_corrected, I, t) tuples, same order/
                        length as *curves*. I and t are unchanged. Only the
                        potentials of corrected branches are shifted; a
                        branch that was not requested, or for which no
                        reliable correction could be estimated, is left
                        untouched. If neither branch is corrected this is
                        just a copy of *curves*.
    calib            : dict of diagnostic information::

                         {"applied":     True if any branch was corrected,
                          "skip_reason": None, "no_peaks" or
                                         "no_reliable_fit" (only
                                         meaningful if "applied" is False;
                                         the per-branch "skip_reason" is
                                         one of "no_peaks",
                                         "spread_too_small", "poor_fit",
                                         "negative_slope" or
                                         "too_few_points"),
                          "branches":    the requested branches,
                          "ox":  {...}, "red": {...}}

                        where each per-branch dict (present for requested
                        branches) holds "slope" (dI/dE ~ 1/R), "r2" (fit
                        quality), "n_peaks", "applied", "skip_reason",
                        "v_mVs", "E_peak", "I_peak", "peak_idx" and
                        "peak_diag" (per tracked peak: spread, raw slope,
                        raw R² and accept/reject status).
    """
    branches = tuple(b for b in ("ox", "red") if b in tuple(branches))
    n_scans = len(curves)
    calib: dict = {
        "applied": False,
        "skip_reason": None,
        "branches": branches,
    }
    if n_scans == 0:
        return [], calib

    # Full potential window spanned by the data, used as the yardstick for
    # deciding whether a peak's potential spread across scan rates is a
    # real, resolvable drift or just noise-level jitter.
    E_all = np.concatenate([np.asarray(E, dtype=float) for E, _I, _t in curves])
    e_window = float(np.nanmax(E_all) - np.nanmin(E_all))
    min_e_spread = max(min_e_spread_frac * e_window, 1e-12)

    for br in branches:
        calib[br] = _fit_branch_slope(
            curves, scan_rates, br, prominence_frac, min_r2, min_e_spread,
            smooth_window,
        )

    calib["applied"] = any(calib[br]["applied"] for br in branches)
    if not calib["applied"]:
        reasons = [calib[br]["skip_reason"] for br in branches]
        if branches and all(r == "no_peaks" for r in reasons):
            calib["skip_reason"] = "no_peaks"
        else:
            # Peaks were found, but no branch passed the reliability checks;
            # the per-branch "skip_reason" / "peak_diag" say exactly why.
            calib["skip_reason"] = "no_reliable_fit"
    calib["e_window"] = e_window

    slope_ox = calib["ox"]["slope"] if ("ox" in branches and calib["ox"]["applied"]) else None
    slope_red = calib["red"]["slope"] if ("red" in branches and calib["red"]["applied"]) else None

    corrected_curves = []
    for E, I, t in curves:
        E = np.asarray(E, dtype=float)
        I = np.asarray(I, dtype=float)
        E_new = E.copy()
        if slope_ox is not None:
            m_ox = I >= 0
            E_new[m_ox] = E[m_ox] - I[m_ox] / slope_ox
        if slope_red is not None:
            m_red = I < 0
            E_new[m_red] = E[m_red] - I[m_red] / slope_red
        corrected_curves.append((E_new, I.copy(), np.asarray(t).copy()))

    return corrected_curves, calib


def figure_cv_curves(
    curves: list,
    scan_rates: list,
    reference: str,
    style: dict,
) -> plt.Figure:
    """
    Plot a plain list of (E, I, t) curves the same way as ``figure_cvs``
    (one line per scan rate, default colour cycle, no special styling).
    Used for the "before / after" peak-position-correction preview.
    """
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for (E, I, _t), v in zip(curves, scan_rates):
        ax.plot(E, I, label=f"{v:.2f} mV/s")
    ax.set_ylabel("Current, $i$ / mA")
    ax.set_xlabel(_xlabel_potential(reference))
    _finish_matched_cv(fig, ax, style, frameon=False)
    return fig


_BRANCH_MARKERS = {"ox": "^", "red": "v"}


def figure_cv_peaks(
    curves: list,
    scan_rates: list,
    calib: dict,
    reference: str,
    style: dict,
) -> plt.Figure:
    """
    Plot the (original) CVs with the peaks the correction routine actually
    detected and tracked marked on every curve (triangle up = oxidation,
    triangle down = reduction), in the same colour as their CV. Use this to
    check that the detector is landing on the real peak maxima — if it is
    jumping between shoulders / noise bumps, the slope fit will be unreliable.
    """
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for k, ((E, I, _t), v) in enumerate(zip(curves, scan_rates)):
        (line,) = ax.plot(E, I, label=f"{v:.2f} mV/s")
        for br, mk in _BRANCH_MARKERS.items():
            info = calib.get(br)
            if not info or "peak_idx" not in info or k >= len(info["peak_idx"]):
                continue
            idx = info["peak_idx"][k]
            if len(idx):
                ax.scatter(np.asarray(E)[idx], np.asarray(I)[idx], marker=mk,
                           s=260, color=line.get_color(), edgecolor="k",
                           linewidths=1.5, zorder=5)
    ax.set_ylabel("Current, $i$ / mA")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    fig.tight_layout()
    return fig


def figure_peak_fit(calib: dict, branch: str, reference: str,
                    style: dict) -> plt.Figure | None:
    """
    Peak current vs. peak potential across scan rates for one branch, with
    the linear fit the correction uses (dI/dE = 1/R). Points are labelled
    with their scan rate. A clean, positively-sloped line means a
    trustworthy IR-drop estimate; scatter or a negative slope means the
    peak potential isn't following the ohmic-drop model.
    """
    info = calib.get(branch)
    if not info or info.get("E_peak") is None or info["E_peak"].size == 0:
        return None
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"] * 0.8, style["plwidth"] * 0.5))
    v = np.asarray(info["v_mVs"], dtype=float)
    diag = info.get("peak_diag", [])
    for p in range(info["E_peak"].shape[0]):
        Ep, Ip = info["E_peak"][p], info["I_peak"][p]
        ok = np.isfinite(Ep) & np.isfinite(Ip)
        if not ok.any():
            continue
        sc = ax.scatter(Ep[ok], Ip[ok], s=160, zorder=4,
                        label=f"Peak {p + 1}")
        for e_, i_, v_ in zip(Ep[ok], Ip[ok], v[ok]):
            ax.annotate(f"{v_:.2f}", (e_, i_), textcoords="offset points",
                        xytext=(10, 6), fontsize=max(style["fontsize"] * 0.45, 10))
        d = diag[p] if p < len(diag) else None
        if d and np.isfinite(d["slope"]) and ok.sum() >= 2 and d["spread"] > 0:
            coeffs = np.polyfit(Ep[ok], Ip[ok], 1)
            xs = np.linspace(Ep[ok].min(), Ep[ok].max(), 50)
            ax.plot(xs, np.polyval(coeffs, xs), "--", color=sc.get_facecolor()[0],
                    lw=style["lw"],
                    label=f"fit: dI/dE={d['slope']:.3g}, R²={d['r2']:.3f}")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.set_ylabel("Peak current, $i_p$ / mA")
    ax.set_title(f"Peak current vs. peak potential — "
                 f"{_BRANCH_NAMES[branch]} (labels: mV/s)")
    _smart_legend(ax, frameon=False, fontsize=max(style["fontsize"] * 0.6, 12))
    fig.tight_layout()
    return fig


# Core analysis
def analyze_all_rates(
    curves: list,
    scan_rates: list,
    config: dict,
) -> list[dict]:
    """
    Fit the three-component model (Faradaic / Capacitive / Pseudocapacitive)
    at every potential point for every scan rate.

    config keys
    -----------
    ref            : reference electrode label (str)
    z              : number of electrons transferred (int)
    A              : electrode geometric area in m² (float)
    c0             : bulk concentration in mol/m³ (float)
    x_max          : maximum distance for contour plot in m (float)
    x_points       : number of x-grid points for contour plot (int)
    scan_rate_number : 1-based index of the scan rate to highlight (int)
    """
    all_results: list[dict] = []
    x_rates = np.array(scan_rates, dtype=float)
    F       = 96485.33212                         # C/mol
    min_v   = float(np.min(x_rates))

    I_matrix    = np.column_stack([c[1] for c in curves])  # (n_pts, n_rates)
    zFA_c0      = config["z"] * F * config["A"] * config["c0"]
    dlng_dlnc   = config.get("dlng_dlnc", 0.0)
    thermo_corr = 1.0 + dlng_dlnc                         # denominator: (1 + ∂ln(γ)/∂ln(c))

    # Design matrix of the (linear-in-coefficients) model, built once and
    # column-normalised so the non-negative least-squares solve is
    # well-conditioned for any scan-rate range.
    design = np.column_stack([np.sqrt(x_rates), x_rates, x_rates ** 1.5])
    col_norm = np.linalg.norm(design, axis=0)
    design_scaled = design / col_norm

    for k, (curve, v) in enumerate(zip(curves, scan_rates)):
        E, I, t_arr = curve
        dt = np.abs(t_arr[2] - t_arr[1])
        res: dict = {
            "E": E, "I": I, "t": t_arr, "v": v,
            "i_far": [], "i_cap": [], "i_psd": [],
            "red": {"E": [], "D": [], "D_eff": [], "U": [], "K": [], "d": [], "delta": [], "t": [], "C_total": []},
            "ox":  {"E": [], "D": [], "D_eff": [], "U": [], "K": [], "d": [], "delta": [], "t": [], "C_total": []},
        }

        sqrt_v = np.sqrt(v)
        cs     = 1e-3 * config["c0"] * np.sqrt(v / min_v)

        for i in range(len(E)):
            is_red = I[i] < 0
            y = I_matrix[i].copy()
            if is_red:
                y = -y

            try:
                a, b, c_coef = _fit_cv_coefficients(design_scaled, col_norm, y)
                sign = -1 if is_red else 1

                res["i_far"].append(sign * a * sqrt_v)
                res["i_cap"].append(sign * b * v)
                res["i_psd"].append(sign * c_coef * v ** 1.5)

                reg = "red" if is_red else "ox"
                D_i     = max((a ** 2 * v * np.pi * dt / zFA_c0 ** 2)*1e-6, 1e-25)  # m²/s (no thermo corr)
                D_eff_i = D_i * thermo_corr                                            # D' = D·(1 + ∂lnγ/∂lnc)
                U_i     = (2 * b * v)*1e-3/zFA_c0  # m/s  (×1e-3 converts mA·mV/s → A·V/s)
                ti      = t_arr[i]
                K_i     = ((config["c0"] / cs) - 1) * np.sqrt(D_i / (np.pi * ti)) if ti > 0 else 0.0
                d_i     = U_i * dt
                delta_i = np.sqrt(2 * D_i * dt)

                res[reg]["E"].append(E[i])
                res[reg]["D"].append(D_i)
                res[reg]["D_eff"].append(D_eff_i)
                res[reg]["U"].append(U_i)
                res[reg]["K"].append(K_i)
                res[reg]["t"].append(t_arr[i])
                res[reg]["d"].append(d_i)
                res[reg]["delta"].append(delta_i)
                res[reg]["C_total"].append(b)   # b (F) — scan-rate-linear coefficient

            except Exception:
                res["i_far"].append(0)
                res["i_cap"].append(0)
                res["i_psd"].append(0)

        for key in ("i_far", "i_cap", "i_psd"):
            res[key] = np.array(res[key])
        for reg in ("red", "ox"):
            for key in res[reg]:
                res[reg][key] = np.array(res[reg][key])

        all_results.append(res)

    return all_results


def _branch_cdl(all_results: list[dict], region: str) -> float:
    """C_DL: mean of C_total (b) over potential, pooled across scan rates, for one branch."""
    vals = [
        np.asarray(res[region]["C_total"], dtype=float)
        for res in all_results
        if len(np.asarray(res[region]["C_total"]))
    ]
    if not vals:
        return float("nan")
    return float(np.nanmean(np.concatenate(vals)))


# Vectorised rho helper
def _compute_rho_vectorized(
    D_vals: np.ndarray,
    U_vals: np.ndarray,
    x: np.ndarray,
    dt: float,
) -> np.ndarray:
    D  = D_vals[:, None]
    U  = U_vals[:, None]
    xv = x[None, :]
    denom = 2.0 * np.sqrt(D * dt)
    arg1  = (xv + U * dt) / denom
    arg2  = (xv - U * dt) / denom
    t1 = 1.0 - 0.5 * scipy.special.erfc(arg1)
    t2 = 0.5 * np.exp(-(U * xv) / D) * scipy.special.erfc(arg2)
    return t1 - t2


# Plotting helpers-all return Figure objects
def _xlabel_potential(reference: str) -> str:
    return fr"Electrode Potential, $\mathit{{E}}$ $\mathit{{vs.}}$ $\mathrm{{{reference}}}$ / V"


def _region_title(region: str) -> str:
    return "Reduction" if region == "red" else "Oxidation"


def figure_cvs(all_results: list[dict], reference: str, style: dict) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res["E"], res["I"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel("Current, $i$ / mA")
    ax.set_xlabel(_xlabel_potential(reference))
    _finish_matched_cv(fig, ax, style, frameon=False)
    return fig


def figure_diffusion(all_results: list[dict], reference: str, style: dict,
                     region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["D"], label=f'{res["v"]:.2f} mV/s')
    ax.set_title(_region_title(region))
    ax.set_ylabel(r"Diffusion Coefficient, $D$ / $m^2\,s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def figure_diffusion_effective(all_results: list[dict], reference: str, style: dict,
                               region: str = "red") -> plt.Figure:
    """Plot the effective diffusion coefficient D' = D·(1 + ∂lnγ/∂lnc) vs potential."""
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["D_eff"], label=f'{res["v"]:.2f} mV/s')
    ax.set_title(_region_title(region))
    ax.set_ylabel(r"Effective Diffusion Coefficient, $D'$ / $m^2\,s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def figure_migration(all_results: list[dict], reference: str, style: dict,
                     region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["U"], label=f'{res["v"]:.2f} mV/s')
    ax.set_title(_region_title(region))
    ax.set_ylabel(r"Migration Velocity, $U$ / $m\,s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def figure_migration_length(all_results: list[dict], reference: str, style: dict,
                            region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["d"], label=f'{res["v"]:.2f} mV/s')
    ax.set_title(_region_title(region))
    ax.set_ylabel(r"Migration Length, $d$ / $m$")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def figure_diffusion_length(all_results: list[dict], reference: str, style: dict,
                            region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["delta"], label=f'{res["v"]:.2f} mV/s')
    ax.set_title(_region_title(region))
    ax.set_ylabel(r"Diffusion Length, $\delta$ / $m$")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def figure_kfactor(all_results: list[dict], reference: str, style: dict,
                   region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["K"], label=f'{res["v"]:.2f} mV/s')
    ax.set_title(_region_title(region))
    ax.set_ylabel(r"Charge Transfer Constant, $K$ / m $s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def figure_ctotal(all_results: list[dict], reference: str, style: dict,
                  region: str = "red") -> plt.Figure:
    """Plot total capacitance (b coefficient) vs potential for one CV branch.

    b is the scan-rate-linear fitting coefficient in i = a·v^0.5 + b·v + c·v^1.5.
    With i in mA and v in mV/s, b has units of mA/(mV/s) = F (Farads).
    A horizontal line marks C_DL, the mean of b over the plotted potential range.
    region : "red" for the reductive branch, "ox" for the oxidative branch.
    """
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    lw = style.get("lw", 2)
    fontsize = style.get("fontsize", 18)

    for res in all_results:
        ctot = np.asarray(res[region]["C_total"], dtype=float)
        ax.plot(res[region]["E"], ctot, label=f'{res["v"]:.2f} mV/s')

    cdl = _branch_cdl(all_results, region)
    if np.isfinite(cdl):
        ax.axhline(
            cdl,
            color="k",
            linestyle="--",
            linewidth=lw * 1.3,
            zorder=5,
            label=fr"$C_\mathrm{{DL}}$ = {cdl:.4g} F",
        )
        ax.text(
            0.02, cdl,
            fr"  $C_\mathrm{{DL}}$ = {cdl:.4g} F",
            transform=ax.get_yaxis_transform(),
            va="bottom",
            ha="left",
            color="k",
            fontsize=max(fontsize * 0.65, 12),
            fontweight="bold",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="none", alpha=0.8),
        )

    ax.set_title(_region_title(region))
    ax.set_ylabel(r"$C_\mathrm{total}$ / F")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def figure_cpseudo(all_results: list[dict], reference: str, style: dict,
                   config: dict, region: str = "red") -> plt.Figure:
    """Plot the geometric pseudocapacitance C_pseudo = eps_r*eps0*A/d - C_DL
    vs potential.

    Uses the migration length d (already computed per potential point) together
    with the user-supplied relative permittivity eps_r ("Epsilon", from the
    Electrochemical Parameters section) and the electrode area A to estimate a
    local capacitance at each potential, then subtracts C_DL — the mean
    double-layer capacitance for this branch, b(avg) — to remove the
    double-layer contribution.
    Points where d <= CPSEUDO_MIN_D (1e-15 m, which also covers d <= 0) are
    forced to C_pseudo = 0 instead of blowing up numerically. Any resulting
    negative C_pseudo (e.g. where C_DL exceeds eps_r*eps0*A/d) is clamped
    to 0, since negative capacitance is not physically accepted.
    region : "red" for the reductive branch, "ox" for the oxidative branch.
    """
    eps_r = config.get("eps_r", 80.0)
    A     = config["A"]          # m²
    eps   = eps_r * EPS0         # F/m
    b_avg = _branch_cdl(all_results, region)  # C_DL, mean of b over potential

    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))

    for res in all_results:
        d_arr = np.asarray(res[region]["d"], dtype=float)
        E_arr = np.asarray(res[region]["E"], dtype=float)
        c_pseudo = _compute_cpseudo(d_arr, eps, A, b_avg)
        ax.plot(E_arr, c_pseudo, label=f'{res["v"]:.2f} mV/s')

    ax.set_title(_region_title(region))
    ax.set_ylabel(r"Pseudocapacitance, $C_\mathrm{pseudo}$ / F")
    ax.set_xlabel(_xlabel_potential(reference))
    _smart_legend(ax, frameon=False)
    _fit_ylabel(fig, ax)
    return fig


def _total_contribution_pcts(res: dict) -> tuple[float, float, float]:
    """
    Percentage of the total charge (reduction + oxidation combined) carried by
    the Faradaic, Capacitive and Pseudocapacitive mechanisms.  Uses exactly the
    same integration as the "Total" group of the Contribution Bar, so the
    numbers shown in the deconvolution legends match that chart.
    """
    E, I = res["E"], res["I"]
    arrays = (res["i_far"], res["i_cap"], res["i_psd"])
    # |integral| on each sign-branch separately (no cancellation), then summed
    m_p, m_n = I >= 0, I < 0

    def _integrate(arr, mask):
        return np.abs(_trapezoid(arr[mask], x=E[mask])) if mask.any() else 0.0

    q = [_integrate(a, m_n) + _integrate(a, m_p) for a in arrays]
    tot = sum(q)
    if tot <= 0:
        return 0.0, 0.0, 0.0
    return tuple(v / tot * 100.0 for v in q)


def _deconv_legend_labels(res: dict) -> list[str]:
    """Legend labels for the three mechanisms, including their % of total."""
    pf, pc, pp = _total_contribution_pcts(res)
    return [f"i Faradaic ({pf:.1f}%)",
            f"i Capacitive ({pc:.1f}%)",
            f"i Pseudocapacitive ({pp:.1f}%)"]


def figure_deconvolution_stack(res: dict, reference: str, style: dict) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    r2 = r2_score(res["I"], res["i_far"] + res["i_cap"] + res["i_psd"])
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    ax.stackplot(
        res["E"], res["i_far"], res["i_cap"], res["i_psd"],
        labels=_deconv_legend_labels(res),
        colors=colors,
    )
    ax.plot(res["E"], res["I"], color="black", label=f'i total @v={res["v"]:.2f} mV/s')
    ax.set_title(f'Charge Contributions @v={res["v"]:.2f} mV/s  R²={r2:.4f}')
    ax.set_xlabel(_xlabel_potential(reference))
    ax.set_ylabel("Current, $i$ / mA")
    _finish_matched_cv(fig, ax, style, frameon=False)
    return fig


def figure_deconvolution_lines(res: dict, reference: str, style: dict) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    r2 = r2_score(res["I"], res["i_far"] + res["i_cap"] + res["i_psd"])
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    labels = _deconv_legend_labels(res)
    for arr, color, label in zip(
        [res["i_far"], res["i_cap"], res["i_psd"]], colors, labels
    ):
        ax.fill_between(res["E"], arr, 0, color=color)
        ax.plot(res["E"], arr, color=color, label=label)
    ax.plot(res["E"], res["I"], color="black", label=f'i total @v={res["v"]:.2f} mV/s')
    ax.set_title(f'Charge Contributions @v={res["v"]:.2f} mV/s  R²={r2:.4f}')
    ax.set_xlabel(_xlabel_potential(reference))
    ax.set_ylabel("Current, $i$ / mA")
    _finish_matched_cv(fig, ax, style, frameon=False)
    return fig


def figure_contribution_bar(res: dict, style: dict) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    lw       = style["lw"]
    ticklen  = style["ticklen"]
    padlen   = style["padlen"]
    fontsize = style["fontsize"]
    colors   = ["#d95f02", "#7570b3", "#1b9e77"]

    E, I = res["E"], res["I"]
    ifara, icapa, ipseudo = res["i_far"], res["i_cap"], res["i_psd"]

    m_p, m_n = I >= 0, I < 0

    def _integrate(arr, mask):
        return np.abs(_trapezoid(arr[mask], x=E[mask])) if mask.any() else 0.0

    Qf_n, Qc_n, Qp_n = (_integrate(ifara,   m_n),
                          _integrate(icapa,   m_n),
                          _integrate(ipseudo, m_n))
    Qf_p, Qc_p, Qp_p = (_integrate(ifara,   m_p),
                          _integrate(icapa,   m_p),
                          _integrate(ipseudo, m_p))
    Qtot_red = Qf_n + Qc_n + Qp_n
    Qtot_ox  = Qf_p + Qc_p + Qp_p
    Qtot     = Qtot_red + Qtot_ox

    def _pct(num, den):
        return num / den * 100 if den > 0 else 0.0

    data = np.array([
        [_pct(Qf_n, Qtot_red), _pct(Qc_n, Qtot_red), _pct(Qp_n, Qtot_red)],
        [_pct(Qf_p, Qtot_ox),  _pct(Qc_p, Qtot_ox),  _pct(Qp_p, Qtot_ox)],
        [_pct(Qf_n + Qf_p, Qtot),
         _pct(Qc_n + Qc_p, Qtot),
         _pct(Qp_n + Qp_p, Qtot)],
    ])

    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.7))
    x_pos, width = np.arange(3), 0.25
    b1 = ax.bar(x_pos - width, data[:, 0], width, label="Faradaic",        color=colors[0])
    b2 = ax.bar(x_pos,         data[:, 1], width, label="Capacitive",       color=colors[1])
    b3 = ax.bar(x_pos + width, data[:, 2], width, label="Pseudocapacitive", color=colors[2])

    # y-limit: provisional value; refined below once the rotated value
    # labels can be measured, so the tallest label always clears the top.
    ax.set_ylim(0, 150)
    ax.set_yticks(np.arange(0, 101, 20))   # a percentage never exceeds 100
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(axis="both", which="major", direction="in",
                   length=ticklen, width=lw, pad=padlen, top=True, right=True)
    ax.tick_params(axis="y", which="minor", direction="in",
                   length=ticklen / 2, width=3 / 4 * lw)
    for spine in ax.spines.values():
        spine.set_linewidth(1.3)

    ax.set_ylabel("Contribution to total current / %")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Reduction", "Oxidation", "Total"])
    r2 = r2_score(I, ifara + icapa + ipseudo)
    ax.set_title(f'Contribution Summary @v={res["v"]:.2f} mV/s  R²={r2:.4f}')

    value_labels = []
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            value_labels.append(ax.text(
                b.get_x() + b.get_width() / 2, h + 3.5,
                f"{h:.2f}%", ha="center", va="bottom",
                rotation=90, fontsize=max(fontsize - 4, 10), fontweight="bold"))

    # Legend to the right of the plot; the figure is widened by the legend's
    # width so the plot box (and the "Reduction" / "Oxidation" / "Total" tick
    # labels) keep their full width instead of being squeezed together.
    _legend_outside(ax, frameon=False)
    fig.tight_layout()

    # Extra head-room above the tallest bar: measure the rotated value
    # labels and choose the top limit so the tallest one ends ~8 % of its
    # own height below the top of the plot box.
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_h = max(t.get_window_extent(renderer).height for t in value_labels)
        axes_h = ax.get_window_extent(renderer).height
        frac = min(label_h * 1.08 / axes_h, 0.6)
        y_top = (float(np.max(data)) + 3.5) / (1.0 - frac)
        ax.set_ylim(0, max(y_top, 100.0))
    except Exception:
        pass
    return fig


def figure_contours(res: dict, config: dict, style: dict,
                    show_delta_line: bool = False,
                    region: str = "red") -> list[plt.Figure]:
    """
    Returns a list of Figure objects:
      [0] : rho colour map (always)
      [1] : diffusion-length vs potential (only if show_delta_line is True and crossings exist)
    region : "red" for reductive branch, "ox" for oxidative branch.
    """
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    reg = region
    if len(res[reg]["E"]) < 2:
        return []

    E_vals   = res[reg]["E"]
    D_vals   = res[reg]["D"]
    U_vals   = res[reg]["U"]

    x  = np.linspace(0, config["x_max"], config["x_points"])
    dt = np.abs(res[reg]["t"][1] - res[reg]["t"][0])
    rho = _compute_rho_vectorized(D_vals, U_vals, x, dt)

    # ---- colour map ----
    fig1, ax1 = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.7))
    mesh = ax1.pcolormesh(x * 1e9, E_vals, rho, cmap="plasma",
                          shading="auto", vmin=0, vmax=1)
    fig1.colorbar(mesh, ax=ax1).set_label(
        r"Relative charge density, $\bar{\rho}$ $(E,x)$"
    )
    ax1.set_xlabel("Distance from electrode surface, $x$ / nm")
    ax1.set_ylabel(_xlabel_potential(config["ref"]))

    figs = [fig1]

    if show_delta_line:
        above     = rho >= 0.99
        first_idx = np.argmax(above, axis=1)
        has_cross = above.any(axis=1)

        delta_099, potentials_with_delta = [], []
        for i in np.where(has_cross)[0]:
            idx = first_idx[i]
            if idx > 0:
                x1, x2     = x[idx - 1], x[idx]
                rho1, rho2 = rho[i, idx - 1], rho[i, idx]
                dv = x1 + (0.99 - rho1) * (x2 - x1) / (rho2 - rho1)
            else:
                dv = x[idx]
            delta_099.append(dv * 1e9)
            potentials_with_delta.append(E_vals[i])

        if delta_099:
            ax1.plot(delta_099, potentials_with_delta, "r-", linewidth=3,
                     label=r"$\bar{\rho}$ = 0.99")
            _smart_legend(ax1, frameon=False)
            ax1.set_title(f"{_region_title(reg)}\n"
                          fr"Charge density profile @v={res['v']:.2f} mV/s")
            fig1.tight_layout()

            fig2, ax2 = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.7))
            ax2.plot(potentials_with_delta, delta_099, "o-",
                     color="red", markersize=6, linewidth=style["lw"])
            ax2.set_xlabel(_xlabel_potential(config["ref"]))
            ax2.set_ylabel(r"Diffusion length ($\delta$ at $\bar{\rho}=0.99$) / nm")
            ax2.set_title(
                f"{_region_title(reg)}\n"
                fr"Diffusion length vs. Potential @v={res['v']:.2f} mV/s"
            )
            ax2.grid(True, alpha=0.3, linestyle="--")
            fig2.tight_layout()
            figs.append(fig2)
        else:
            ax1.set_title(f"{_region_title(reg)}\n"
                          fr"Charge density profile @v={res['v']:.2f} mV/s")
            fig1.tight_layout()
    else:
        ax1.set_title(f"{_region_title(reg)}\n"
                          fr"Charge density profile @v={res['v']:.2f} mV/s")
        fig1.tight_layout()

    return figs


# Excel export — returns bytes so the caller can offer a download
def export_to_excel_bytes(
    chosen_res: dict,
    all_results: list[dict],
    config: dict,
    reference: str,
    style: dict | None = None,
    rs: dict | None = None,
    rs_ox: dict | None = None,
) -> bytes:
    """
    Pack all result tables and embedded plot images into a single Excel workbook.
    Returns raw bytes; no file is written to disk.

    Sheets produced
    ---------------
    Data:  CV Data · Deconvolution
           Faradaic · Capacitive · Pseudocapacitive
           D (Red) · U (Red) · d (Red) · delta (Red) · K (Red)
           D (Ox)  · U (Ox)  · d (Ox)  · delta (Ox)  · K (Ox)
           C_total (Red) · C_total (Ox) · C_DL
           C_pseudo (Red) · C_pseudo (Ox)
           Contribution (%)
           RS Summary (Red) · RS Peak Data (Red)  (if rs is provided)
           RS Summary (Ox)  · RS Peak Data (Ox)   (if rs_ox is provided)
    """
    # helpers
    def _pad(cols: dict) -> dict:
        """Pad all arrays in the dict to equal length with NaN."""
        if not cols:
            return cols
        ml = max(len(v) for v in cols.values())
        out = {}
        for k, v in cols.items():
            arr = np.asarray(v, dtype=float)
            if len(arr) < ml:
                arr = np.concatenate([arr, np.full(ml - len(arr), np.nan)])
            out[k] = arr
        return out

    def _region_sheet(writer, sheet_name: str, key: str, col_label: str,
                      region: str = "red") -> None:
        cols: dict = {}
        for res in all_results:
            if len(res[region]["t"]) == 0:
                continue
            lbl = f"{res['v']:.4f} mV/s"
            cols[f"E (V) @{lbl}"]       = res[region]["E"]
            cols[f"{col_label} @{lbl}"] = res[region][key]
        pd.DataFrame(_pad(cols)).to_excel(writer, sheet_name=sheet_name, index=False)

    #build workbook
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        wb = writer.book

        # 1. CV Data (all scan rates)
        cv_cols: dict = {}
        for res in all_results:
            lbl = f"{res['v']:.4f} mV/s"
            cv_cols[f"E (V) @{lbl}"] = res["E"]
            cv_cols[f"I (mA) @{lbl}"] = res["I"]
        pd.DataFrame(_pad(cv_cols)).to_excel(writer, sheet_name="CV Data", index=False)

        # 2. Deconvolution (chosen rate — all components)
        pd.DataFrame({
            "E (V)":                   chosen_res["E"],
            "I total (mA)":            chosen_res["I"],
            "i Faradaic (mA)":         chosen_res["i_far"],
            "i Capacitive (mA)":       chosen_res["i_cap"],
            "i Pseudocapacitive (mA)": chosen_res["i_psd"],
        }).to_excel(writer, sheet_name="Deconvolution", index=False)

        # 3–5. Individual current components (chosen rate)
        pd.DataFrame({
            "E (V)": chosen_res["E"],
            "i Faradaic (mA)": chosen_res["i_far"],
        }).to_excel(writer, sheet_name="Faradaic", index=False)

        pd.DataFrame({
            "E (V)": chosen_res["E"],
            "i Capacitive (mA)": chosen_res["i_cap"],
        }).to_excel(writer, sheet_name="Capacitive", index=False)

        pd.DataFrame({
            "E (V)": chosen_res["E"],
            "i Pseudocapacitive (mA)": chosen_res["i_psd"],
        }).to_excel(writer, sheet_name="Pseudocapacitive", index=False)

        # 6–11. Reduction-branch electrokinetic data (all rates)
        _region_sheet(writer, "D (Red)",     "D",     "D (m²/s)",   region="red")
        _region_sheet(writer, "D' (Red)",    "D_eff", "D' (m²/s)",  region="red")
        _region_sheet(writer, "U (Red)",     "U",     "U (m/s)",    region="red")
        _region_sheet(writer, "d (Red)",     "d",     "d (m)",      region="red")
        _region_sheet(writer, "delta (Red)", "delta", "delta (m)",  region="red")
        _region_sheet(writer, "K (Red)",     "K",     "K (m/s)",    region="red")

        # 12–17. Oxidation-branch electrokinetic data (all rates)
        _region_sheet(writer, "D (Ox)",     "D",     "D (m²/s)",   region="ox")
        _region_sheet(writer, "D' (Ox)",    "D_eff", "D' (m²/s)",  region="ox")
        _region_sheet(writer, "U (Ox)",     "U",     "U (m/s)",    region="ox")
        _region_sheet(writer, "d (Ox)",     "d",     "d (m)",      region="ox")
        _region_sheet(writer, "delta (Ox)", "delta", "delta (m)",  region="ox")
        _region_sheet(writer, "K (Ox)",     "K",     "K (m/s)",    region="ox")

        # C_total — total capacitance (b coefficient) vs potential (all rates)
        _region_sheet(writer, "C_total (Red)", "C_total", "C_total (F)", region="red")
        _region_sheet(writer, "C_total (Ox)",  "C_total", "C_total (F)", region="ox")

        # C_DL — mean of b over potential, per branch
        pd.DataFrame({
            "Branch": ["Reduction", "Oxidation"],
            "C_DL (F)": [
                _branch_cdl(all_results, "red"),
                _branch_cdl(all_results, "ox"),
            ],
        }).to_excel(writer, sheet_name="C_DL", index=False)

        # C_pseudo = eps_r*eps0*A/d - C_DL vs potential (all rates), per branch
        _eps = config.get("eps_r", 80.0) * EPS0
        _A   = config["A"]

        def _region_sheet_cpseudo(sheet_name: str, region: str) -> None:
            cols: dict = {}
            _b_avg = _branch_cdl(all_results, region)
            for res in all_results:
                if len(res[region]["t"]) == 0:
                    continue
                lbl = f"{res['v']:.4f} mV/s"
                cols[f"E (V) @{lbl}"]        = res[region]["E"]
                cols[f"C_pseudo (F) @{lbl}"] = _compute_cpseudo(
                    np.asarray(res[region]["d"], dtype=float), _eps, _A, _b_avg)
            pd.DataFrame(_pad(cols)).to_excel(writer, sheet_name=sheet_name, index=False)

        _region_sheet_cpseudo("C_pseudo (Red)", "red")
        _region_sheet_cpseudo("C_pseudo (Ox)",  "ox")

        # 11. Charge Contribution (%) ──────────────────────────────────────
        E_c  = chosen_res["E"]
        I_c  = chosen_res["I"]
        ifar = chosen_res["i_far"]
        icap = chosen_res["i_cap"]
        ipsd = chosen_res["i_psd"]
        m_p, m_n = I_c >= 0, I_c < 0
        v_chosen = chosen_res["v"]   # mV/s (used for charge conversion)

        def _intg(arr, mask):
            return float(np.abs(_trapezoid(arr[mask], x=E_c[mask]))) if mask.any() else 0.0

        def _pct(num, den):
            return round(num / den * 100, 4) if den > 0 else 0.0

        def _charge(intg_mAV: float) -> float:
            # (mA·V) / (mV/s) = A·s  — mA and mV cancel, leaving A·s
            return round(intg_mAV / v_chosen, 10) if v_chosen > 0 else 0.0

        Qf_n, Qc_n, Qp_n = _intg(ifar, m_n), _intg(icap, m_n), _intg(ipsd, m_n)
        Qf_p, Qc_p, Qp_p = _intg(ifar, m_p), _intg(icap, m_p), _intg(ipsd, m_p)
        Qtot_red = Qf_n + Qc_n + Qp_n
        Qtot_ox  = Qf_p + Qc_p + Qp_p
        Qtot     = Qtot_red + Qtot_ox

        pd.DataFrame({
            "Region":            ["Reduction", "Oxidation", "Total"],
            "Faradaic (%)":      [_pct(Qf_n, Qtot_red), _pct(Qf_p, Qtot_ox),  _pct(Qf_n + Qf_p, Qtot)],
            "Capacitive (%)":    [_pct(Qc_n, Qtot_red), _pct(Qc_p, Qtot_ox),  _pct(Qc_n + Qc_p, Qtot)],
            "Pseudocap. (%)":    [_pct(Qp_n, Qtot_red), _pct(Qp_p, Qtot_ox),  _pct(Qp_n + Qp_p, Qtot)],
            "Faradaic (A.s)":    [_charge(Qf_n),         _charge(Qf_p),         _charge(Qf_n + Qf_p)],
            "Capacitive (A.s)":  [_charge(Qc_n),         _charge(Qc_p),         _charge(Qc_n + Qc_p)],
            "Pseudocap. (A.s)":  [_charge(Qp_n),         _charge(Qp_p),         _charge(Qp_n + Qp_p)],
            "Total (A.s)":       [_charge(Qtot_red),      _charge(Qtot_ox),      _charge(Qtot)],
        }).to_excel(writer, sheet_name="Contribution (%)", index=False)

        # RS tables helper
        def _rs_tables(rs_dict: dict, suffix: str) -> None:
            pd.DataFrame([
                {"Parameter": "D_RS (m²/s)",                    "Value": rs_dict["D_RS"]},
                {"Parameter": "D_max deconv. (m²/s)",            "Value": rs_dict["D_deconv_max"]},
                {"Parameter": "D_RS / D_max",                    "Value": rs_dict["D_ratio"]},
                {"Parameter": "R² (R-S fit)",                    "Value": rs_dict["r2_rs"]},
                {"Parameter": "Temperature (K)",                  "Value": rs_dict["temperature"]},
                {"Parameter": "R-S slope (A·(V/s)^-0.5)",        "Value": rs_dict["slope_rs"]},
                {"Parameter": "Bulk concentration c0 (mol/m³)",  "Value": rs_dict["c0"]},
            ]).to_excel(writer, sheet_name=f"RS Summary {suffix}", index=False)

            pd.DataFrame({
                "Scan Rate (mV/s)": rs_dict["v_mVs"],
                "ip_far (mA)":      rs_dict["ip_mA"],
                "E_peak (V)":       rs_dict["E_peak"],
            }).to_excel(writer, sheet_name=f"RS Peak Data {suffix}", index=False)

        if rs is not None:
            _rs_tables(rs, "(Red)")
        if rs_ox is not None:
            _rs_tables(rs_ox, "(Ox)")

    buf.seek(0)
    return buf.read()


# Word report export — returns bytes so the caller can offer a download
WORD_DEFAULT_OPTIONS: dict[str, Any] = {
    "cv":             True,   # cyclic voltammograms
    "deconv_stack":   True,   # deconvolution stack
    "contrib_bar":    True,   # contribution bar
    "D":              True,   # diffusion coefficient
    "D_eff":          False,  # effective diffusion coefficient D'
    "U":              True,   # migration velocity
    "d":              False,  # migration length
    "delta":          False,  # diffusion length
    "K":              True,   # charge transfer constant
    "C_DL":           False,  # total capacitance C_total with C_DL line
    "C_pseudo":       False,  # geometric pseudocapacitance C_pseudo
    "charge_density": True,   # charge density profile
    "rs_comparison":  True,   # D_RS vs D_max
    "branches":       ("red", "ox"),  # which branches to show
    "scan_rates":     None,   # None = all; else list of scan rates (mV/s)
}


def export_to_word_bytes(
    all_results: list[dict],
    config: dict,
    reference: str,
    style: dict,
    rs: dict | None = None,
    rs_ox: dict | None = None,
    options: dict | None = None,
    peak_info: dict | None = None,
    dpi: int = 200,
) -> bytes:
    """
    Build a Word (.docx) report. Sections appear in this fixed order, and
    each one is included only if switched on in *options* (see
    ``WORD_DEFAULT_OPTIONS``):

      1. Cyclic voltammograms (4.5" wide, centred)
      2. Deconvolution stack + contribution bar (3" each, side by side),
         one row per scan rate, highest to lowest
      3. D, D', U, d, delta, K — reduction + oxidation (3" each)
      4. C_total (with C_DL) and C_pseudo — reduction + oxidation (3" each)
      5. Charge-density profile — reduction + oxidation (3" each),
         one row per scan rate, highest to lowest
      6. D_RS vs D_max — reduction + oxidation (3" each)

    If only one plot of a pair is selected (or only one branch), it is shown
    alone, centred, at 3". Everything uses Word's "Normal" style, Arial 12.
    peak_info (optional) describes the peak-position-correction choice so a
    note can be printed under the title: {"requested": bool, "active": bool,
    "calib": peak_calib dict}.
    Returns raw bytes; no file is written to disk.
    """
    from docx import Document
    from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    opt = {**WORD_DEFAULT_OPTIONS, **(options or {})}
    branches = [b for b in ("red", "ox") if b in opt["branches"]]

    SMALL_W, CV_W = 3.0, 4.5     # inches
    CELL_W = 3.25                # two cells = 6.5" = page width between 1" margins

    # helpers
    def _png(fig: plt.Figure) -> io.BytesIO:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf

    def _heading(text: str, level: int) -> None:
        # Plain "Normal" style (no Heading styles); bold/italic is direct formatting.
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(12 if level == 1 else 6)
        run = p.add_run(text)
        if level == 1:
            run.bold = True
        else:
            run.italic = True

    def _centered_picture(paragraph, fig, width_in: float) -> None:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if fig is None:
            run = paragraph.add_run("(not available)")
            run.italic = True
        else:
            paragraph.add_run().add_picture(_png(fig), width=Inches(width_in))

    def _single(fig: plt.Figure, width_in: float = CV_W) -> None:
        _centered_picture(doc.add_paragraph(), fig, width_in)

    def _row(makers: list) -> None:
        """
        Plots side by side (3" each). *makers* are zero-argument callables
        returning a Figure (or None); a lone plot is centred instead.
        """
        if not makers:
            return
        if len(makers) == 1:
            _single(makers[0](), SMALL_W)
            return
        table = doc.add_table(rows=1, cols=2)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        for c, make in enumerate(makers[:2]):
            cell = table.cell(0, c)
            cell.width = Inches(CELL_W)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _centered_picture(cell.paragraphs[0], make(), SMALL_W)
        doc.add_paragraph()   # spacing after the row

    # document setup
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(12)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), "Arial")
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Inches(1.0)
        sec.top_margin = sec.bottom_margin = Inches(1.0)

    ordered = sorted(all_results, key=lambda r: r["v"], reverse=True)  # high → low
    rates_txt = ", ".join(f'{r["v"]:.2f}' for r in ordered)
    if opt["scan_rates"] is None:
        picked = ordered
    else:
        wanted = [float(v) for v in opt["scan_rates"]]
        picked = [r for r in ordered
                  if any(abs(r["v"] - w) < 1e-9 for w in wanted)]

    _title = doc.add_paragraph()
    _title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _title.add_run("D-ConToUR Report").bold = True
    doc.add_paragraph(f"Scan rates analysed (mV/s): {rates_txt}")
    doc.add_paragraph(
        f"Reference electrode: {reference}   |   "
        f"Area: {config['A'] * 1e4:g} cm²   |   "
        f"Concentration: {config['c0']:g} mM   |   z = {config['z']}"
    )

    if peak_info is not None:
        calib = peak_info.get("calib") or {}
        if peak_info.get("active"):
            parts = []
            for b, name in (("ox", "oxidation"), ("red", "reduction")):
                info = calib.get(b)
                if isinstance(info, dict) and info.get("applied"):
                    r2 = info.get("r2", np.nan)
                    parts.append(
                        f"{name} branch, peak-fit R\u00b2 = {r2:.4f}"
                        if np.isfinite(r2) else f"{name} branch"
                    )
            note = (
                "Note: you chose the peak-shifted CVs (peak-position shift), so all "
                "results in this report were produced from the shifted data"
                + (f" (shifted: {'; '.join(parts)})." if parts else ".")
            )
        elif peak_info.get("requested"):
            note = (
                "Note: you chose the peak-shifted CVs, but the peak shift could "
                "not be applied (peaks or reliability checks failed), so all "
                "results in this report were produced from the original "
                "(unshifted) CVs."
            )
        else:
            note = (
                "Note: you chose the original (unshifted) CVs, so all results "
                "in this report were produced from the original (unshifted) data."
            )
        doc.add_paragraph().add_run(note).italic = True

    n_sec = 0

    def _section(title: str) -> None:
        nonlocal n_sec
        n_sec += 1
        _heading(f"{n_sec}. {title}", 1)

    # Cyclic voltammograms
    if opt["cv"]:
        _section("Cyclic Voltammograms")
        _single(figure_cvs(all_results, reference, style))

    # Deconvolution stack + contribution bar, every selected scan rate
    if (opt["deconv_stack"] or opt["contrib_bar"]) and picked:
        if opt["deconv_stack"] and opt["contrib_bar"]:
            _section("Deconvolution Stack and Contribution Bar")
        elif opt["deconv_stack"]:
            _section("Deconvolution Stack")
        else:
            _section("Contribution Bar")
        for res in picked:
            _heading(f'Scan rate: {res["v"]:.2f} mV/s', 2)
            makers = []
            if opt["deconv_stack"]:
                makers.append(lambda r=res: figure_deconvolution_stack(r, reference, style))
            if opt["contrib_bar"]:
                makers.append(lambda r=res: figure_contribution_bar(r, style))
            _row(makers)

    # D, D', U, d, delta, K — selected branches
    param_plots = [
        ("D",     "Diffusion Coefficient, D",                   figure_diffusion),
        ("D_eff", "Effective Diffusion Coefficient, D'",        figure_diffusion_effective),
        ("U",     "Migration Velocity, U",                      figure_migration),
        ("d",     "Migration Length, d",                        figure_migration_length),
        ("delta", "Diffusion Length, δ",                        figure_diffusion_length),
        ("K",     "Charge Transfer Constant, K",                figure_kfactor),
    ]
    chosen_params = [p for p in param_plots if opt[p[0]]]
    if chosen_params and branches:
        _section("Ion Transport Parameters vs Potential")
        for _key, title, fn in chosen_params:
            _heading(title, 2)
            _row([lambda b=b, fn=fn: fn(all_results, reference, style, region=b)
                  for b in branches])

    # Capacitance: C_total / C_DL and C_pseudo — selected branches
    cap_plots = [
        ("C_DL",     "Total Capacitance, C_total (with C_DL line)",
         lambda b: figure_ctotal(all_results, reference, style, region=b)),
        ("C_pseudo", "Pseudocapacitance, C_pseudo",
         lambda b: figure_cpseudo(all_results, reference, style, config, region=b)),
    ]
    chosen_caps = [p for p in cap_plots if opt.get(p[0])]
    if chosen_caps and branches:
        _section("Double-Layer Capacitance and Pseudocapacitance vs Potential")
        for _key, title, fn in chosen_caps:
            _heading(title, 2)
            _row([lambda b=b, fn=fn: fn(b) for b in branches])

    # Charge density profiles, every selected scan rate
    if opt["charge_density"] and branches and picked:
        _section("Charge Density Profiles")
        for res in picked:
            _heading(f'Scan rate: {res["v"]:.2f} mV/s', 2)

            def _cd(r=res, b=None):
                out = figure_contours(r, config, style,
                                      show_delta_line=False, region=b)
                return out[0] if out else None

            _row([lambda r=res, b=b: _cd(r, b) for b in branches])

    # D_RS vs D_max
    if opt["rs_comparison"] and branches:
        _section("Diffusion Coefficient Comparison: D_RS vs D_max")
        rs_by_branch = {"red": rs, "ox": rs_ox}
        avail = [b for b in branches if rs_by_branch[b] is not None]
        if not avail:
            doc.add_paragraph(
                "Randles–Ševčík analysis requires at least 2 scan rates "
                "and was not available."
            )
        else:
            doc.add_paragraph(
                f"Randles–Ševčík fit across all scan rates ({rates_txt} mV/s)."
            )
            _row([lambda b=b: figure_randles_d_comparison(
                      rs_by_branch[b], style, region=b)
                  for b in avail])

    if n_sec == 0:
        doc.add_paragraph("No report sections were selected.")

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()


# Randles–Ševčík analysis
F_RS = 96485.33212   # C/mol
R_GAS = 8.314        # J/(mol·K)
RS_PREFACTOR_COEF = 0.4463


def _rs_model(sqrtv: np.ndarray, slope: float) -> np.ndarray:
    return slope * sqrtv


def run_randles_sevcik(
    all_results: list[dict],
    config: dict,
    temperature: float = 298.15,
    region: str = "red",
) -> dict[str, Any]:
    """
    Extract D_RS from the scan-rate dependence of peak i_far
    using the Randles-Ševčík equation.

    region : "red" → cathodic (reductive) peak; "ox" → anodic (oxidative) peak.

    Returns a result dict with fitted parameters, D values, and peak data.
    Raises ValueError if fewer than two scan rates are available.
    """
    if len(all_results) < 2:
        raise ValueError(
            "Randles-Ševčík analysis requires at least 2 scan rates."
        )

    n_rs  = config["z"]
    a_rs  = config["A"]
    c0_rs = config["c0"]
    t_k   = float(temperature)

    v_mvs = np.array([res["v"] for res in all_results], dtype=float)
    v_vs = v_mvs * 1e-3

    ip_a: list[float] = []
    e_peak_pts: list[float] = []
    i_peak_pts: list[float] = []

    for res in all_results:
        i_far_all = res["i_far"]
        if region == "red":
            idx_peak = int(np.argmin(i_far_all))   # cathodic (most negative)
        else:
            idx_peak = int(np.argmax(i_far_all))   # anodic (most positive)
        ip_a.append(float(np.abs(i_far_all[idx_peak])))
        e_peak_pts.append(float(res["E"][idx_peak]))
        i_peak_pts.append(float(res["I"][idx_peak]))

    ip_ma = np.array(ip_a)                # peak |i_far| in mA-for display/export
    ip_a_A = ip_ma * 1e-3                 # convert mA → A for the R–S formula

    e_peak_pts = np.array(e_peak_pts)
    i_peak_pts = np.array(i_peak_pts)

    sqrtv_vs = np.sqrt(v_vs)
    popt_rs, _ = curve_fit(
        _rs_model,
        sqrtv_vs,
        ip_a_A,                           # fit in A vs (V/s)^0.5 → slope in A·(V/s)^-0.5
        p0=[ip_a_A.max() / sqrtv_vs.max()],
    )
    slope_rs = float(popt_rs[0])
    r2_rs = float(r2_score(ip_a_A, _rs_model(sqrtv_vs, slope_rs)))

    rs_prefactor = (
        RS_PREFACTOR_COEF
        * n_rs
        * F_RS
        * a_rs
        * c0_rs
        * np.sqrt(n_rs * F_RS / (R_GAS * t_k))
    )
    d_rs = float((slope_rs / rs_prefactor) ** 2)

    d_deconv_max = float(
        max(
            max(res[region]["D"])
            for res in all_results
            if len(res[region]["D"]) > 0
        )
    )

    return {
        "region": region,
        "temperature": t_k,
        "n": n_rs,
        "A": a_rs,
        "c0": c0_rs,
        "v_mVs": v_mvs,
        "ip_A": ip_a_A,   # peak |i_far| in A, used for the R–S fit
        "ip_mA": ip_ma,   # same peaks in mA, used for display / export
        "E_peak": e_peak_pts,
        "I_peak": i_peak_pts,
        "slope_rs": slope_rs,
        "r2_rs": r2_rs,
        "D_RS": d_rs,
        "D_deconv_max": d_deconv_max,
        "D_ratio": d_rs / d_deconv_max if d_deconv_max > 0 else np.nan,
    }


def figure_randles_cv_peaks(
    all_results: list[dict],
    rs: dict[str, Any],
    reference: str,
    style: dict,
    region: str = "red",
) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    lw = style["lw"]
    fontsize = style["fontsize"]

    fig, ax = plt.subplots(figsize=(style["plwidth"] * 0.8, style["plwidth"] * 0.65))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(all_results)))

    for i, res in enumerate(all_results):
        ax.plot(
            res["E"],
            res["I"],
            color=colors[i],
            lw=lw,
            label=f'{res["v"]:.2f} mV/s',
        )

    peak_label = "cathodic" if region == "red" else "anodic"
    ax.scatter(
        rs["E_peak"],
        rs["I_peak"],
        color="red",
        s=120,
        zorder=6,
        marker="o",
        label=fr"$i_{{p,\mathrm{{far}}}}$ (R–S {peak_label} peak)",
    )
    ax.axvline(
        float(np.mean(rs["E_peak"])),
        color="red",
        lw=lw * 0.8,
        ls="--",
        alpha=0.55,
    )

    ax.set_xlabel(_xlabel_potential(reference))
    ax.set_ylabel(r"Current, $i$ / mA")
    region_label = "Reduction" if region == "red" else "Oxidation"
    ax.set_title(f"CV – chosen peak locations ({region_label})")
    _smart_legend(ax, frameon=False, fontsize=max(fontsize * 0.72, 12))
    fig.tight_layout()
    return fig


def figure_randles_ip_vs_sqrtv(rs: dict[str, Any], style: dict, region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    lw = style["lw"]
    fontsize = style["fontsize"]

    # slope_rs is in A·(V/s)^-0.5; convert to mA·(mV/s)^-0.5 for the plot
    # (×1000 mA/A, then ÷√1000 because √(V/s) = √1000·√(mV/s))  → net ×√1000
    slope_display = rs["slope_rs"] * np.sqrt(1000)
    sqrtv_disp = np.sqrt(rs["v_mVs"])
    sqrtv_fit_disp = np.linspace(0, sqrtv_disp.max() * 1.1, 300)

    fig, ax = plt.subplots(figsize=(style["plwidth"] * 0.8, style["plwidth"] * 0.65))
    ax.scatter(
        sqrtv_disp,
        rs["ip_mA"],
        color="#1b9e77",
        s=100,
        zorder=5,
        label=r"Peak $i_{p,\mathrm{far}}$",
    )
    ax.plot(
        sqrtv_fit_disp,
        slope_display * sqrtv_fit_disp,
        "--",
        color="#d95f02",
        lw=lw,
        label=f'R–S fit  ($R^2$ = {rs["r2_rs"]:.4f})',
    )
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    direction = "cathodic" if region == "red" else "anodic"
    ax.set_xlabel(r"$\sqrt{\nu}$ / (mV s$^{-1}$)$^{1/2}$")
    ax.set_ylabel(fr"Peak {direction} $i_{{p,\mathrm{{far}}}}$ / mA")
    ax.set_title(fr"Randles–Ševčík: $i_{{p}}$ vs $\sqrt{{\nu}}$ ({direction})")
    _smart_legend(ax, frameon=False, fontsize=max(fontsize * 0.72, 12))
    fig.tight_layout()
    return fig


def figure_randles_d_comparison(rs: dict[str, Any], style: dict, region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fontsize = style["fontsize"]

    bar_labels = ["$D_{RS}$\n(Randles–Ševčík)", "$D_{max}$\n(D-ConToUR)"]
    bar_values = [rs["D_RS"], rs["D_deconv_max"]]
    bar_colors = ["#d95f02", "#1b9e77"]

    fig, ax = plt.subplots(figsize=(style["plwidth"] * 0.8, style["plwidth"] * 0.65))
    bars = ax.bar(bar_labels, bar_values, color=bar_colors, width=0.4, zorder=3)
    direction = "Reduction" if region == "red" else "Oxidation"
    ax.set_ylabel(r"Diffusion coefficient, $D$ / m$^2$ s$^{-1}$")
    ax.set_title(fr"$D_{{RS}}$ vs $D_{{\max,\mathrm{{D-ConToUR}}}}$ — {direction}")
    ax.set_ylim(0, max(bar_values) * 1.35)

    for bar, val in zip(bars, bar_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.04,
            f"{val:.2e}",
            ha="center",
            va="bottom",
            fontsize=max(fontsize * 0.72, 12),
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with MPL_LOCK:
            return fn(*args, **kwargs)
    return wrapper


# Serialise every plotting / export entry point (must stay at end of module).
for _name, _obj in list(globals().items()):
    if callable(_obj) and (_name.startswith("figure_") or _name.startswith("export_to_")):
        globals()[_name] = _locked(_obj)
