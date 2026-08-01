"""
D-ConToUR Analysis Module
Pure-Python backend for CV deconvolution, contour analysis, and
Randles-Ševčík fitting.  All plotting functions return matplotlib Figure
objects instead of calling plt.show(), so they work in notebooks and in
the Streamlit front-end.
"""

from __future__ import annotations

import csv
import glob
import io
import os
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scipy.special
from scipy.integrate import simpson as simps
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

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
                 padlen: float) -> None:
    """Apply rcParams globally for a consistent publication look."""
    font = "DejaVu Sans"
    params = {
        "legend.fontsize": fontsize,
        "font.family": "sans-serif",
        "font.sans-serif": font,
        "font.weight": "regular",
        "axes.labelsize": fontsize,
        "axes.titlesize": fontsize,
        "xtick.labelsize": fontsize,
        "ytick.labelsize": fontsize,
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


# CV model (fitted at every potential point across all scan rates)
def _cv_model(v_fit: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * np.sqrt(v_fit) + b * v_fit + c * v_fit ** 1.5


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

        v = np.abs((E[50] - E[1]) / (t[50] - t[1]) * 1000.0)        # mV/s
        curves.append((E, I, t))
        v_list.append(v)

    # Truncate all curves to the shortest file so every array has equal length.
    min_len = min(len(E) for E, _I, _t in curves)
    curves = [(E[:min_len], I[:min_len], t[:min_len]) for E, I, t in curves]

    order = np.argsort(v_list)
    return [curves[i] for i in order], [v_list[i] for i in order]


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

    for k, (curve, v) in enumerate(zip(curves, scan_rates)):
        E, I, t_arr = curve
        dt = np.abs(t_arr[2] - t_arr[1])
        res: dict = {
            "E": E, "I": I, "t": t_arr, "v": v,
            "i_far": [], "i_cap": [], "i_psd": [],
            "red": {"E": [], "D": [], "D_eff": [], "U": [], "K": [], "d": [], "delta": [], "t": []},
            "ox":  {"E": [], "D": [], "D_eff": [], "U": [], "K": [], "d": [], "delta": [], "t": []},
        }

        sqrt_v = np.sqrt(v)
        cs     = 1e-3 * config["c0"] * np.sqrt(v / min_v)

        for i in range(len(E)):
            is_red = I[i] < 0
            y = I_matrix[i].copy()
            if is_red:
                y = -y

            try:
                popt, _ = curve_fit(_cv_model, x_rates, y, bounds=(0, np.inf))
                a, b, c_coef = popt
                sign = -1 if is_red else 1

                res["i_far"].append(sign * a * sqrt_v)
                res["i_cap"].append(sign * b * v)
                res["i_psd"].append(sign * c_coef * v ** 1.5)

                reg = "red" if is_red else "ox"
                D_i     = max((a ** 2 * v * np.pi * dt / zFA_c0 ** 2)*1e-6, 1e-25)  # m²/s (no thermo corr)
                D_eff_i = D_i * thermo_corr     # D' = D·(1 + ∂lnγ/∂lnc)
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


def figure_cvs(all_results: list[dict], reference: str, style: dict) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res["E"], res["I"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel("Current, $i$ / mA")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_diffusion(all_results: list[dict], reference: str, style: dict,
                     region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["D"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel(r"Diffusion Coefficient, $D$ / $m^2\,s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_diffusion_effective(all_results: list[dict], reference: str, style: dict,
                               region: str = "red") -> plt.Figure:
    """Plot the effective diffusion coefficient D' = D·(1 + ∂lnγ/∂lnc) vs potential."""
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["D_eff"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel(r"Effective Diffusion Coefficient, $D'$ / $m^2\,s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_migration(all_results: list[dict], reference: str, style: dict,
                     region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["U"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel(r"Migration Velocity, $U$ / $m\,s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_migration_length(all_results: list[dict], reference: str, style: dict,
                            region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["d"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel(r"Migration Length, $d$ / $m$")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_diffusion_length(all_results: list[dict], reference: str, style: dict,
                            region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["delta"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel(r"Diffusion Length, $\delta$ / $m$")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_kfactor(all_results: list[dict], reference: str, style: dict,
                   region: str = "red") -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    for res in all_results:
        ax.plot(res[region]["E"], res[region]["K"], label=f'{res["v"]:.2f} mV/s')
    ax.set_ylabel(r"Charge Transfer Constant, $K$ / m $s^{-1}$")
    ax.set_xlabel(_xlabel_potential(reference))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_deconvolution_stack(res: dict, reference: str, style: dict) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    r2 = r2_score(res["I"], res["i_far"] + res["i_cap"] + res["i_psd"])
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    ax.stackplot(
        res["E"], res["i_far"], res["i_cap"], res["i_psd"],
        labels=["i Faradaic", "i Capacitive", "i Pseudocapacitive"],
        colors=colors,
    )
    ax.plot(res["E"], res["I"], color="black", label=f'i total @v={res["v"]:.2f} mV/s')
    ax.set_title(f'Charge Contributions @v={res["v"]:.2f} mV/s  R²={r2:.4f}')
    ax.set_xlabel(_xlabel_potential(reference))
    ax.set_ylabel("Current, $i$ / mA")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_deconvolution_lines(res: dict, reference: str, style: dict) -> plt.Figure:
    _apply_style(**{k: v for k, v in style.items() if k != "plwidth"})
    r2 = r2_score(res["I"], res["i_far"] + res["i_cap"] + res["i_psd"])
    fig, ax = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.6))
    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    labels = ["i Faradaic", "i Capacitive", "i Pseudocapacitive"]
    for arr, color, label in zip(
        [res["i_far"], res["i_cap"], res["i_psd"]], colors, labels
    ):
        ax.fill_between(res["E"], arr, 0, color=color)
        ax.plot(res["E"], arr, color=color, label=label)
    ax.plot(res["E"], res["I"], color="black", label=f'i total @v={res["v"]:.2f} mV/s')
    ax.set_title(f'Charge Contributions @v={res["v"]:.2f} mV/s  R²={r2:.4f}')
    ax.set_xlabel(_xlabel_potential(reference))
    ax.set_ylabel("Current, $i$ / mA")
    ax.legend(frameon=False)
    fig.tight_layout()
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
        return np.abs(np.trapezoid(arr[mask], x=E[mask])) if mask.any() else 0.0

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

    ax.set_ylim(0, 119.9)
    ax.set_yticks(np.arange(0, 120, 20))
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

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 3.5,
                    f"{h:.2f}%", ha="center", va="bottom",
                    rotation=90, fontsize=max(fontsize - 4, 10), fontweight="bold")

    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
    )
    fig.tight_layout()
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
            ax1.legend(frameon=False)
            ax1.set_title(fr"Charge density profile @v={res['v']:.2f} mV/s")
            fig1.tight_layout()

            fig2, ax2 = plt.subplots(figsize=(style["plwidth"], style["plwidth"] * 0.7))
            ax2.plot(potentials_with_delta, delta_099, "o-",
                     color="red", markersize=6, linewidth=style["lw"])
            ax2.set_xlabel(_xlabel_potential(config["ref"]))
            ax2.set_ylabel(r"Diffusion length ($\delta$ at $\bar{\rho}=0.99$) / nm")
            ax2.set_title(
                fr"Diffusion length vs. Potential @v={res['v']:.2f} mV/s"
            )
            ax2.grid(True, alpha=0.3, linestyle="--")
            fig2.tight_layout()
            figs.append(fig2)
        else:
            ax1.set_title(fr"Charge density profile @v={res['v']:.2f} mV/s")
            fig1.tight_layout()
    else:
        ax1.set_title(fr"Charge density profile @v={res['v']:.2f} mV/s")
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
    Data:  CV Data · Deconvolution · Faradaic · Capacitive · Pseudocapacitive
           D (Red) · U (Red) · d (Red) · delta (Red) · K (Red)
           D (Ox)  · U (Ox)  · d (Ox)  · delta (Ox)  · K (Ox)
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

        # 11. Charge Contribution (%) ──────────────────────────────────────
        E_c  = chosen_res["E"]
        I_c  = chosen_res["I"]
        ifar = chosen_res["i_far"]
        icap = chosen_res["i_cap"]
        ipsd = chosen_res["i_psd"]
        m_p, m_n = I_c >= 0, I_c < 0
        v_chosen = chosen_res["v"]   # mV/s (used for charge conversion)

        def _intg(arr, mask):
            return float(np.abs(np.trapezoid(arr[mask], x=E_c[mask]))) if mask.any() else 0.0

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
    ax.legend(frameon=False, fontsize=max(fontsize * 0.72, 12))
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
    ax.legend(frameon=False, fontsize=max(fontsize * 0.72, 12))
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
