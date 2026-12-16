"""
D-ConToUR-Deconvolution of CV Contributions

Run with:

    streamlit run app.py
"""

from __future__ import annotations

import importlib
import io
import os
import re
import sys
import tempfile

import numpy as np
import streamlit as st
from sklearn.metrics import r2_score


def _quick_scan_rate(
    uf,
    col_E: int,
    col_t: int,
    e_scale: float = 1.0,
    t_scale: float = 1.0,
    row_start: int = 2,
    row_end: int = 51,
) -> float:
    """Estimate scan rate (mV/s) from a Streamlit UploadedFile object.

    e_scale   : multiply raw E values to convert them to V  (e.g. 0.001 for mV→V)
    t_scale   : multiply raw t values to convert them to s  (e.g. 0.001 for ms→s, 60 for min→s)
    row_start : 1-based index of the first data row used for the scan-rate estimate
    row_end   : 1-based index of the last  data row used for the scan-rate estimate
    """
    try:
        raw = uf.read().decode("utf-8", errors="replace")
        uf.seek(0)
        lines = [ln for ln in raw.splitlines()
                 if ln.strip() and not ln.strip().startswith(("#", "%"))]
        # Need at least row_end data rows (plus 1 header line)
        if len(lines) < row_end + 1:
            return 0.0
        idx_start = row_start - 1   # 0-based
        idx_end   = row_end   - 1
        data_text = "\n".join(lines[1:])
        min_cols = max(col_E, col_t) + 1
        for delim in ("\t", ",", None):
            try:
                kwargs: dict = {"dtype": float}
                if delim is not None:
                    kwargs["delimiter"] = delim
                data = np.loadtxt(io.StringIO(data_text), **kwargs)
                if data.ndim == 1:
                    data = data.reshape(1, -1)
                if data.shape[1] < min_cols:
                    continue
                if data.shape[0] <= idx_end:
                    continue
                E = data[:, col_E] * e_scale   # → V
                t = data[:, col_t] * t_scale   # → s
                dt = t[idx_end] - t[idx_start]
                if dt == 0:
                    continue
                return float(np.abs((E[idx_end] - E[idx_start]) / dt * 1000.0))
            except Exception:
                continue
        return 0.0
    except Exception:
        return 0.0

sys.path.insert(0, os.path.dirname(__file__))
import dcontour_analysis as dc
importlib.reload(dc)


def _pyplot(fig, **kwargs):
    """st.pyplot, serialised with figure creation (matplotlib isn't thread-safe)."""
    with dc.MPL_LOCK:
        return st.pyplot(fig, **kwargs)


@st.fragment
def _word_report_tab(all_results, config, reference, style, rs_result, rs_result_ox,
                     peak_info):
    """
    The Word-report options live in a fragment: ticking a box only re-runs
    this function, not the whole page (all tabs / plots), so clicks are instant.
    The report itself is only built when 'Generate Word report' is pressed.
    """
    st.subheader("Word Report")
    st.markdown(
        "Tick what you want in the report, then press **Generate**. "
        "Plots are placed in a fixed order: CV → deconvolution → "
        "D / U / K … → C_DL / C_pseudo → "
        "charge density → D_RS vs D_max."
    )

    _WORD_ITEMS = {
        "cv":             "Cyclic voltammograms",
        "deconv_stack":   "Deconvolution stack",
        "contrib_bar":    "Contribution bar",
        "D":              "Diffusion coefficient, D",
        "D_eff":          "Effective diffusion coefficient, D′",
        "U":              "Migration velocity, U",
        "d":              "Migration length, d",
        "delta":          "Diffusion length, δ",
        "K":              "Charge transfer constant, K",
        "C_DL":           "Total capacitance, C_total (C_DL)",
        "C_pseudo":       "Pseudocapacitance, C_pseudo",
        "charge_density": "Charge density profiles",
        "rs_comparison":  "D_RS vs D_max (Randles–Ševčík)",
    }

    def _set_all_word(value: bool) -> None:
        for _k in _WORD_ITEMS:
            st.session_state[f"word_opt_{_k}"] = value

    _b1, _b2, _ = st.columns([1, 1, 4])
    _b1.button("Select all", on_click=_set_all_word, args=(True,),
               use_container_width=True)
    _b2.button("Clear all", on_click=_set_all_word, args=(False,),
               use_container_width=True)

    def _box(key: str) -> bool:
        return st.checkbox(_WORD_ITEMS[key],
                           value=dc.WORD_DEFAULT_OPTIONS[key],
                           key=f"word_opt_{key}")

    _c1, _c2, _c3 = st.columns(3)
    with _c1:
        st.markdown("**CV & deconvolution**")
        _w_cv      = _box("cv")
        _w_stack   = _box("deconv_stack")
        _w_bar     = _box("contrib_bar")
    with _c2:
        st.markdown("**Parameters vs potential**")
        _w_D       = _box("D")
        _w_Deff    = _box("D_eff")
        _w_U       = _box("U")
        _w_d       = _box("d")
        _w_delta   = _box("delta")
        _w_K       = _box("K")
        _w_cdl     = _box("C_DL")
        _w_cps     = _box("C_pseudo")
    with _c3:
        st.markdown("**Other**")
        _w_cd      = _box("charge_density")
        _w_rs      = _box("rs_comparison")

    _w_name_raw = st.text_input(
        "Report name",
        value="DConToUR_report",
        key="word_report_name",
        help="File name of the downloaded report. The .docx extension is added for you.",
    )
    _w_name = re.sub(r'[\\/:*?"<>|]+', "_", _w_name_raw).strip().strip(".")
    if _w_name.lower().endswith(".docx"):
        _w_name = _w_name[:-5].strip().strip(".")
    _word_file_name = (_w_name or "DConToUR_report") + ".docx"

    st.markdown("**Branches** (for D, U, K …, charge density and D_RS vs D_max)")
    _bc1, _bc2, _ = st.columns([1, 1, 4])
    _w_red = _bc1.checkbox("Reduction", value=True, key="word_branch_red")
    _w_ox  = _bc2.checkbox("Oxidation", value=True, key="word_branch_ox")

    _rate_opts = sorted((r["v"] for r in all_results), reverse=True)
    _w_rates = st.multiselect(
        "Scan rates (for deconvolution / contribution bar / charge density)",
        options=_rate_opts,
        default=_rate_opts,
        format_func=lambda v: f"{v:.2f} mV/s",
        key="word_rates",
    )

    _word_options = {
        "cv": _w_cv, "deconv_stack": _w_stack, "contrib_bar": _w_bar,
        "D": _w_D, "D_eff": _w_Deff, "U": _w_U, "d": _w_d,
        "delta": _w_delta, "K": _w_K,
        "C_DL": _w_cdl, "C_pseudo": _w_cps,
        "charge_density": _w_cd, "rs_comparison": _w_rs,
        "branches": tuple(b for b, on in (("red", _w_red), ("ox", _w_ox)) if on),
        "scan_rates": list(_w_rates),
    }
    _word_sig = repr(sorted(_word_options.items()))
    _any_plot = any(_word_options[k] for k in _WORD_ITEMS)

    if not _any_plot:
        st.warning("Select at least one item to include.")

    if st.button("Generate Word report", type="primary",
                 disabled=not _any_plot, use_container_width=True):
        try:
            with st.spinner("Building Word report … this can take a little while."):
                st.session_state["word_report"] = {
                    "sig": _word_sig,
                    "bytes": dc.export_to_word_bytes(
                        all_results, config, reference, style,
                        rs=rs_result, rs_ox=rs_result_ox,
                        options=_word_options,
                        peak_info=peak_info,
                    ),
                }
        except ImportError:
            st.info("Word export needs the `python-docx` package: "
                    "`pip install python-docx`.")

    _rep = st.session_state.get("word_report")
    if _rep is not None:
        if _rep["sig"] == _word_sig:
            st.success("Report is ready.")
            st.download_button(
                label=f"Download report as Word  ({_word_file_name})",
                data=_rep["bytes"],
                file_name=_word_file_name,
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
        else:
            st.info("Selections changed since the last report — "
                    "press **Generate Word report** again.")


# Page config
st.set_page_config(
    page_title="D-ConToUR",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    section[data-testid="stSidebar"] { background-color: #eef1f7; }
    h1 { color: #1a3a5c; font-family: 'Segoe UI', sans-serif; }
    h2, h3 { color: #1a3a5c; }
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #ccd7e6;
        border-radius: 8px;
        padding: 10px 16px;
    }
    div.stButton > button {
        background-color: #1a3a5c;
        color: white;
        font-weight: bold;
        border-radius: 6px;
        border: none;
        padding: 0.5em 1.8em;
    }
    div.stButton > button:hover { background-color: #26527d; }
    div.stDownloadButton > button {
        background-color: #1b7a3e;
        color: white;
        font-weight: bold;
        border-radius: 6px;
        border: none;
    }
    div.stDownloadButton > button:hover { background-color: #24a352; }
    section[data-testid="stFileUploaderDropzone"] {
        border: 2px dashed #1a3a5c !important;
        border-radius: 8px !important;
        background-color: #f0f4fa !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.title("D-ConToUR")
    st.caption("Deconvolution of Cyclic-Voltammetry Contributions")
    st.divider()

    st.subheader("Data Files")
    uploaded_files = st.file_uploader(
        "Select .txt or .csv CV files",
        type=["txt", "csv", "dat"],
        accept_multiple_files=True,
        help=(
            "Click Browse or drag-and-drop your data files here.\n"
            "Accepted formats: .txt (whitespace-separated) and .csv (comma-separated).\n"
            "Hold Cmd (Mac) or Ctrl (Windows) to select multiple files at once."
        ),
    )
    st.divider()

    st.subheader("Column Assignment")
    st.caption(
        "Specify which column in your data files contains each quantity. "
        "Use **Column 1** for the first column, **Column 2** for the second, etc."
    )
    _col_opts = [1, 2, 3, 4, 5]
    col_E_1idx = st.selectbox(
        "E — Potential column",
        options=_col_opts,
        format_func=lambda x: f"Column {x}",
        index=0,
        help="Which column contains the electrode potential E?",
    )
    col_I_1idx = st.selectbox(
        "I — Current column",
        options=_col_opts,
        format_func=lambda x: f"Column {x}",
        index=1,
        help="Which column contains the current I?",
    )
    col_t_1idx = st.selectbox(
        "t — Time column",
        options=_col_opts,
        format_func=lambda x: f"Column {x}",
        index=2,
        help="Which column contains the time t?",
    )
    current_unit = st.selectbox(
        "Current unit in file",
        options=["µA", "mA", "A"],
        index=1,
        help="Unit of the current values stored in your data files. "
             "Values are converted to mA internally.",
    )
    potential_unit = st.selectbox(
        "Potential unit in file",
        options=["mV", "V"],
        index=1,
        help="Unit of the potential values stored in your data files. "
             "Values are converted to V internally.",
    )
    time_unit = st.selectbox(
        "Time unit in file",
        options=["ms", "s", "min"],
        index=1,
        help="Unit of the time values stored in your data files. "
             "Values are converted to s internally. "
             "This directly affects the computed scan rate.",
    )
    if len({col_E_1idx, col_I_1idx, col_t_1idx}) < 3:
        st.warning("E, I, and t must be assigned to **different** columns.")

# Unit scale factors 
_e_scale = {"mV": 0.001, "V": 1.0}[potential_unit]
_t_scale = {"ms": 0.001, "s": 1.0, "min": 60.0}[time_unit]
_i_scale = {"µA": 0.001, "mA": 1.0, "A": 1000.0}[current_unit]

with st.sidebar:
    st.divider()

    st.subheader("Scan Rate Row Selection")
    st.caption(
        "Choose which two data rows (1-based) are used to estimate the scan rate "
        "from E and t:  v = |ΔE / Δt|.  Row 1 is the first data row after the "
        "header.  The defaults (2 and 51) match the previous fixed behaviour."
    )
    sr_row_start = st.number_input(
        "Initial row number",
        min_value=1, value=2, step=1,
        help="First data row (1-based) used for the scan-rate calculation.",
    )
    sr_row_end = st.number_input(
        "Final row number",
        min_value=2, value=51, step=1,
        help="Last data row (1-based) used for the scan-rate calculation. "
             "Must be greater than the initial row.",
    )
    _sr_rows_valid = sr_row_end > sr_row_start
    if not _sr_rows_valid:
        st.warning("Final row must be **greater** than the initial row.")
    st.divider()

    st.subheader("Electrochemical Parameters")
    reference = st.text_input(
        "Reference electrode",
        value="Ag|AgCl",
        help="Type any reference electrode label, e.g. Ag|AgCl, RHE, NHE, SCE, Li/Li+",
    )
    z = st.number_input(
        "Number of electrons transferred (z)",
        min_value=1, max_value=10, value=1, step=1,
    )
    A_cm2 = st.number_input(
        "Electrode area (cm²)",
        min_value=1e-12, value=1.0, step=0.1, format="%g",
        help="Geometric area — converted to m² internally.",
    )
    eps_r = st.number_input(
        "Relative permittivity, εᵣ (Epsilon)",
        min_value=0.1, value=80.0, step=1.0, format="%.2f",
        help="Relative permittivity of the electrolyte / double-layer medium. "
             "Used together with the electrode area and migration length to "
             "estimate the geometric pseudocapacitance "
             "C_pseudo = εᵣ·ε₀·A / d − C_DL at each potential (default 80, "
             "~water), where C_DL is the mean double-layer capacitance of "
             "the branch.",
    )
    c0_mM = st.number_input(
        "Bulk concentration (mM)",
        min_value=0.001, value=16.0, step=1.0, format="%.3f",
        help="Converted to mol/m³ internally (×1000).",
    )
    dlng_dlnc = st.number_input(
        "∂ln(γ) / ∂ln(c)",
        value=0.0, step=0.01, format="%.4f",
        help=(
            "Thermodynamic correction factor for the diffusion coefficient. "
            "Defined as the logarithmic derivative of the activity coefficient γ "
            "with respect to concentration c. "
            "Set to 0 for ideal (dilute) solutions (no correction)."
        ),
    )
    temperature_k = st.number_input(
        "Temperature (K)",
        min_value=0.01, value=298.15, step=0.1, format="%.2f",
        help="Used for the Randles–Ševčík analysis.",
    )
    st.divider()

    st.subheader("Peak Position Correction")
    st.caption(
        "Optional IR-drop / ohmic calibration, adapted from the reference "
        "deConV MATLAB app's *Peak position correction* routine. Fits how "
        "much the **oxidation** and **reduction** peak potentials drift "
        "with peak current across scan rates, then shifts each branch's "
        "points to remove that drift. Both versions are always computed — "
        "pick which one the rest of the app should use below (preview both "
        "in the **Peak Position Correction** tab after running)."
    )
    peak_correction_choice = st.radio(
        "Use for analysis",
        options=[
            "Original CVs (no correction)",
            "Peak-position corrected CVs",
        ],
        index=0,
        help="Decides which potentials feed every other tab (deconvolution, "
             "contours, Randles–Ševčík, export). This choice does not affect "
             "the before/after preview itself — you can always inspect both "
             "in the 'Peak Position Correction' tab.",
    )
    use_corrected_cvs = peak_correction_choice.startswith("Peak-position corrected")
    correct_ox = st.checkbox(
        "Correct oxidation branch", value=True,
        help="Shift the oxidation branch (i ≥ 0) using its anodic peaks.",
    )
    correct_red = st.checkbox(
        "Correct reduction branch", value=True,
        help="Shift the reduction branch (i < 0) using its cathodic peaks.",
    )
    peak_branches = tuple(
        b for b, on in (("ox", correct_ox), ("red", correct_red)) if on
    )
    peak_prominence_frac = st.slider(
        "Peak detection prominence (fraction of max |i|)",
        min_value=0.01, max_value=0.5, value=0.10, step=0.01,
        help="Minimum peak prominence used to detect oxidation and "
             "reduction peaks, as a fraction of each branch's maximum "
             "current magnitude. Lower it if peaks aren't being detected; "
             "raise it if spurious noise peaks are being picked up.",
    )
    with st.expander("Advanced: reliability checks"):
        st.caption(
            "A branch is only corrected if its peak-current-vs-peak-potential "
            "fit passes **both** checks below (and has a positive slope). "
            "Loosen them if you can see a real peak drift that the app "
            "refuses to correct — the **Peak Position Correction** tab shows "
            "which check failed and the actual numbers."
        )
        peak_min_r2 = st.number_input(
            "Minimum R² of the peak-position fit (peak i vs. peak E)",
            min_value=0.0, max_value=1.0, value=0.60, step=0.05,
            format="%.3f",
            help="How clean the linear trend of peak current vs. peak "
                 "potential must be (0 to 1). This is NOT the "
                 "'R² (deconvolution fit)' shown in the Summary, which "
                 "measures how well the Faradaic + capacitive + "
                 "pseudocapacitive model reproduces the CV. Type a value "
                 "or use the +/- buttons. Lower = more permissive.",
        )
        peak_smooth_window = st.number_input(
            "Peak-finding smoothing window (data points, 0 = off)",
            min_value=0, max_value=501, value=0, step=2,
            help="Smooths the current (Savitzky–Golay) ONLY to locate the "
                 "peaks, so noisy or flat/shouldered peak tops give stable "
                 "peak positions and a cleaner fit. The CV data itself is "
                 "not smoothed. Try e.g. 11–31 for noisy peaks.",
        )
        peak_min_spread_pct = st.number_input(
            "Minimum peak-potential drift (% of potential window)",
            min_value=0.0, max_value=100.0, value=1.0, step=0.1,
            format="%.2f",
            help="Smallest spread of the peak potential across scan rates "
                 "that counts as a real drift. Type a value or use the +/- "
                 "buttons. Lower = more permissive.",
        )
    st.divider()

    st.subheader("Legend Placement")
    _LEGEND_MODES = {
        "Auto (move outside if it covers data)": "auto",
        "Always inside the plot": "inside",
        "Always outside (right of the plot)": "outside",
    }
    _legend_choice = st.radio(
        "Legend position",
        options=list(_LEGEND_MODES),
        index=0,
        help="Auto keeps the legend inside the plot box, but moves it to the "
             "right-hand side, outside the box, whenever it would cover "
             "plotted data (lines, filled areas, bars or markers).",
    )
    dc.LEGEND_PLACEMENT = _LEGEND_MODES[_legend_choice]
    st.divider()

    st.subheader("Contour Plot Options")
    x_max_nm = st.number_input(
        "Max distance from electrode (nm)",
        min_value=1.0, value=20.0, step=1.0,
    )
    x_points = st.slider("Spatial grid points", 50, 500, 200, step=10)
    show_delta_line = st.checkbox("Show ρ̄ = 0.99 diffusion-length line", value=True)
    st.divider()

    st.subheader("Scan Rate for Single-Rate Plots")
    scan_rate_placeholder = st.empty()
    st.divider()
    run_btn = st.button("▶  Run Analysis", use_container_width=True)

# Main panel
st.title("D-ConToUR")
st.markdown(
    "**Deconvolution of Cyclic-Voltammetry Contributions**  \n"
    "Faradaic · Capacitive · Pseudocapacitive · Randles-Ševčík"
)
st.divider()

if not uploaded_files:
    st.info(
        "**Upload your CV files** using the panel on the left to get started.  \n"
        "Both `.txt` and `.csv` formats are accepted.  \n"
        "Hold **Cmd** (Mac) or **Ctrl** (Windows) to select multiple files at once."
    )
    st.markdown(
        """
        ### How to use
        1. Click **Browse files** in the sidebar and select all your CV data files
           (one file per scan rate). Mix of `.txt` and `.csv` is fine.
        2. Adjust electrochemical parameters (area, concentration, reference, temperature).
        3. Use **Column Assignment** in the sidebar to tell the app which column holds
           **E**, **I**, and **t** — defaults are Column 1 / 2 / 3.
        4. Set the scan-rate index for single-rate plots.
        5. Click **▶ Run Analysis**.

        ---
        **Accepted file formats**

        | Format | Separator | Header row |
        |--------|-----------|-----------|
        | `.txt` | space or tab | 1 row (skipped) |
        | `.csv` | comma | 1 row (skipped) |
        | `.dat` | space or tab | 1 row (skipped) |

        Column order is **configurable** — use the **Column Assignment** section in the
        sidebar to map any column to E, I, or t.  Extra columns are ignored.

        **Randles-Ševčík** requires at least **2 scan rates**.
        """
    )
    st.stop()

n_files = len(uploaded_files)

txt_count = sum(
    1 for f in uploaded_files
    if f.name.lower().endswith(".txt") or f.name.lower().endswith(".dat")
)
csv_count = sum(1 for f in uploaded_files if f.name.lower().endswith(".csv"))
type_summary = []
if txt_count:
    type_summary.append(f"{txt_count} .txt")
if csv_count:
    type_summary.append(f"{csv_count} .csv")

st.success(
    f"**{n_files}** file(s) loaded ({' + '.join(type_summary)}) — "
    + ", ".join(f.name for f in uploaded_files[:5])
    + ("…" if n_files > 5 else "")
)

with scan_rate_placeholder:
    if n_files == 1:
        scan_rate_number = 1
        st.caption("Only 1 file loaded — scan-rate index fixed at 1.")
    else:
        _rates_raw = [
            _quick_scan_rate(
                uf,
                col_E_1idx - 1,
                col_t_1idx - 1,
                e_scale=_e_scale,
                t_scale=_t_scale,
                row_start=int(sr_row_start),
                row_end=int(sr_row_end),
            )
            for uf in uploaded_files
        ]
        _order = sorted(range(n_files), key=lambda i: _rates_raw[i])
        _sorted_rates = [_rates_raw[_order[k]] for k in range(n_files)]
        _options = [f"#{k+1}: {v:.2f} mV/s" for k, v in enumerate(_sorted_rates)]
        _selected = st.selectbox(
            "Select scan rate",
            options=_options,
            help="Selects which scan rate is used for the deconvolution stack, bar chart, and contour.",
        )
        scan_rate_number = _options.index(_selected) + 1

config = {
    "ref":              reference,
    "z":                int(z),
    "A":                float(A_cm2) * 1e-4,
    "eps_r":            float(eps_r),
    "c0":               float(c0_mM),
    "dlng_dlnc":        float(dlng_dlnc),
    "x_max":            float(x_max_nm) * 1e-9,
    "x_points":         int(x_points),
    "scan_rate_number": int(scan_rate_number),
}
style = dc.PLOT_STYLE.copy()
style["fontsize"] = 34
style["ticklen"] = 18
style["padlen"] = 20
style["plwidth"] = 15

if run_btn and not _sr_rows_valid:
    st.error("Scan-rate row selection is invalid: the final row must be greater than the initial row.")
    st.stop()

if run_btn:
    with tempfile.TemporaryDirectory() as tmpdir:
        for uf in uploaded_files:
            dest = os.path.join(tmpdir, uf.name)
            with open(dest, "wb") as fh:
                fh.write(uf.read())

        with st.spinner("Running deconvolution … this may take a moment."):
            try:
                curves, scan_rates = dc.prepare_data(
                    tmpdir, reference,
                    col_E=col_E_1idx - 1,
                    col_I=col_I_1idx - 1,
                    col_t=col_t_1idx - 1,
                    e_scale=_e_scale,
                    t_scale=_t_scale,
                    row_start=int(sr_row_start),
                    row_end=int(sr_row_end),
                )
                if _i_scale != 1.0:
                    curves = [(E, I * _i_scale, t) for E, I, t in curves]

                # Always compute both versions so the "Peak Position
                # Correction" tab can preview them regardless of which one
                # the sidebar decision selects for downstream analysis.
                curves_original = curves
                curves_corrected, peak_calib = dc.apply_peak_position_correction(
                    curves, scan_rates,
                    prominence_frac=peak_prominence_frac,
                    min_r2=peak_min_r2,
                    min_e_spread_frac=peak_min_spread_pct / 100.0,
                    branches=peak_branches,
                    smooth_window=int(peak_smooth_window),
                )

                if use_corrected_cvs and peak_calib.get("applied", False):
                    curves = curves_corrected
                    peak_correction_active = True
                else:
                    curves = curves_original
                    peak_correction_active = False

                all_results = dc.analyze_all_rates(curves, scan_rates, config)
                chosen_res = all_results[scan_rate_number - 1]
            except (FileNotFoundError, ValueError) as exc:
                st.error(str(exc))
                st.stop()
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.stop()


    st.session_state["dc_state"] = {
        "all_results": all_results,
        "scan_rates": scan_rates,
        "peak_calib": peak_calib,
        "peak_correction_active": peak_correction_active,
        "curves_original": curves_original,
        "curves_corrected": curves_corrected,
        "peak_requested": bool(use_corrected_cvs),
        "config": config,
        "reference": reference,
        "n_files": n_files,
        "file_names": tuple(f.name for f in uploaded_files),
    }
    st.session_state.pop("word_report", None)   # old report is now stale
    st.success("Analysis complete!")

_dc_state = st.session_state.get("dc_state")
if _dc_state is not None:
    all_results            = _dc_state["all_results"]
    scan_rates             = _dc_state["scan_rates"]
    peak_calib             = _dc_state["peak_calib"]
    peak_correction_active = _dc_state["peak_correction_active"]
    curves_original        = _dc_state["curves_original"]
    curves_corrected       = _dc_state["curves_corrected"]
    config                 = _dc_state["config"]
    reference              = _dc_state["reference"]
    n_files                = _dc_state["n_files"]
    peak_requested         = _dc_state["peak_requested"]
    chosen_res = all_results[min(int(scan_rate_number), len(all_results)) - 1]

    if _dc_state["file_names"] != tuple(f.name for f in uploaded_files):
        st.warning("The uploaded files changed since the last run — "
                   "press **▶ Run Analysis** to refresh the results.")

    st.subheader("Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Files loaded", n_files)
    with col2:
        all_rates_str = ", ".join(f"{v:.2f}" for v in scan_rates)
        st.markdown(
            f"""<div style="font-size:0.78rem;color:#6b778c;margin-bottom:4px">Scan rates (mV/s)</div>"""
            f"""<div style="font-size:0.9rem;font-weight:600;word-break:break-word;line-height:1.4">{all_rates_str}</div>""",
            unsafe_allow_html=True,
        )
    col3.metric("Highlighted rate (mV/s)", f"{chosen_res['v']:.2f}")
    r2_val = r2_score(
        chosen_res["I"],
        chosen_res["i_far"] + chosen_res["i_cap"] + chosen_res["i_psd"],
    )
    col4.metric("R² (deconvolution fit)", f"{r2_val:.4f}")
    if peak_correction_active:
        _done = [
            _lbl for _b, _lbl in (("ox", "oxidation"), ("red", "reduction"))
            if _b in peak_calib and peak_calib[_b]["applied"]
        ]
        st.caption(
            f"🔵 Using **peak-position corrected** CVs ({' + '.join(_done)} "
            "branch) — see the **Peak Position Correction** tab to preview/switch."
        )
    else:
        st.caption(
            "⚪ Using **original (uncorrected)** CVs — see the **Peak Position "
            "Correction** tab to preview/switch."
        )
    st.divider()


    rs_result:    dict | None = None
    rs_result_ox: dict | None = None
    if n_files >= 2:
        try:
            rs_result = dc.run_randles_sevcik(
                all_results, config, temperature=temperature_k, region="red")
        except Exception:
            rs_result = None
        try:
            rs_result_ox = dc.run_randles_sevcik(
                all_results, config, temperature=temperature_k, region="ox")
        except Exception:
            rs_result_ox = None

    (
        tab_cv, tab_peakcorr, tab_diff,
        tab_migv, tab_migl, tab_diffl, tab_ktrans, tab_ctotal, tab_cpseudo,
        tab_deconv, tab_contrib, tab_contour, tab_rs, tab_word,
    ) = st.tabs([
        "Cyclic Voltammograms",
        "Peak Position Correction",
        "Diffusion Coefficient",
        "Migration Velocity",
        "Migration Length",
        "Diffusion Length",
        "Charge Transfer Constant",
        "Double-Layer Capacitance (C_DL)",
        "Cpseudo",
        "Deconvolution Stack",
        "Contribution Bar",
        "Charge Density Contour",
        "Randles–Ševčík",
        "Word Report",
    ])

    with tab_cv:
        st.subheader("Cyclic Voltammograms — all scan rates")
        _pyplot(dc.figure_cvs(all_results, reference, style), use_container_width=True)

    with tab_peakcorr:
        st.subheader("Peak Position Correction (IR-drop calibration — oxidation & reduction)")
        st.markdown(
            "Adapted from the reference deConV MATLAB app's **Peak position "
            "correction** routine. When uncompensated (ohmic) resistance is "
            "present, the measured peak potential drifts with the peak "
            r"current: $E_{peak}=E_{true}+i_{peak}\,R$. For each branch, a "
            "slope $dI/dE$ is fit from the detected peaks across all scan "
            "rates — anodic peaks for the **oxidation** branch, cathodic "
            "peaks for the **reduction** branch — and every point of that "
            "branch is shifted: $E_{corrected}=E-i\\,/\\,(dI/dE)$. Oxidation "
            "points ($i \\geq 0$) move to lower potential and reduction "
            "points ($i < 0$) move to higher potential, i.e. both back "
            "toward the true peak position."
        )

        _calibrated = [
            lbl for b, lbl in (("ox", "oxidation"), ("red", "reduction"))
            if b in peak_calib and peak_calib[b]["applied"]
        ]
        if not peak_branches:
            st.info(
                "ℹ️ Both **Correct oxidation branch** and **Correct reduction "
                "branch** are unchecked in the sidebar, so nothing is corrected."
            )
        elif peak_correction_active:
            st.success(
                f"✅ **Peak-position corrected CVs are active** "
                f"({' + '.join(_calibrated)} branch) — Deconvolution, "
                "Contours, Randles–Ševčík, and Export all use the corrected "
                "potentials. Switch **Use for analysis** in the sidebar to "
                "*Original CVs* to revert."
            )
        elif use_corrected_cvs:
            if peak_calib.get("skip_reason") == "no_reliable_fit":
                st.warning(
                    "You selected *Peak-position corrected CVs*, but no "
                    "branch passed the reliability checks, so **no "
                    "correction was applied** (to avoid distorting the "
                    "data). **Every other tab is using the original "
                    "(uncorrected) CVs.** See *Why wasn't it corrected?* "
                    "below for the exact check that failed — you can "
                    "loosen the checks under **Advanced: reliability "
                    "checks** in the sidebar."
                )
            else:
                st.warning(
                    "You selected *Peak-position corrected CVs*, but "
                    "correction could not be estimated — no well-defined "
                    "peaks were detected at the current prominence "
                    "threshold. **Every other tab is using the original "
                    "(uncorrected) CVs.** Try lowering **Peak detection "
                    "prominence** in the sidebar."
                )
        else:
            st.info(
                "ℹ️ **Original (uncorrected) CVs are active** — Deconvolution, "
                "Contours, Randles–Ševčík, and Export all use the as-loaded "
                "potentials. Switch **Use for analysis** in the sidebar to "
                "*Peak-position corrected CVs* to use the calibrated ones instead."
            )

        if peak_branches:
            if peak_calib.get("applied", False):
                st.markdown("**Before Correction (Original CVs)**")
                _pyplot(
                    dc.figure_cv_curves(curves_original, scan_rates, reference, style),
                    use_container_width=True,
                )
                st.markdown("**After Correction (Peak-Position Corrected CVs)**")
                _pyplot(
                    dc.figure_cv_curves(curves_corrected, scan_rates, reference, style),
                    use_container_width=True,
                )
            elif peak_calib.get("skip_reason") == "no_peaks":
                st.warning(
                    "No well-defined peaks were detected at the current "
                    "prominence threshold, so no correction preview is "
                    "available. Try lowering **Peak detection "
                    "prominence** in the sidebar, or this may be "
                    "non-faradaic data with no distinct peaks."
                )
            else:
                st.markdown("**Original CVs (no branch could be reliably corrected)**")

            # ---- Diagnostics: always shown, so a refusal is never opaque ----
            _REASON = {
                "spread_too_small": (
                    "the peak potential moves by less than the minimum drift "
                    "across scan rates (treated as already aligned)"
                ),
                "poor_fit": (
                    "peak current vs. peak potential is not a clean straight "
                    "line (R² below the minimum)"
                ),
                "negative_slope": (
                    "peak current *decreases* as the peak moves to higher "
                    "potential — the opposite of what ohmic drop predicts"
                ),
                "too_few_points": "fewer than 2 scan rates have this peak",
                "no_peaks": "no peaks detected on this branch",
            }

            st.markdown("**Detected peaks on the original CVs**")
            st.caption(
                "Triangles mark the peak the routine tracked on each scan "
                "rate (▲ oxidation, ▼ reduction). If they sit on shoulders, "
                "noise bumps, or hop between two humps from one scan rate "
                "to the next, the slope fit can't be trusted — adjust "
                "**Peak detection prominence**."
            )
            _pyplot(
                dc.figure_cv_peaks(curves_original, scan_rates, peak_calib,
                                   reference, style),
                use_container_width=True,
            )

            st.markdown("**Calibration details**")
            _e_win = peak_calib.get("e_window", float("nan"))
            for _b in peak_branches:
                _lbl = {"ox": "Oxidation", "red": "Reduction"}[_b]
                _info = peak_calib[_b]
                st.markdown(f"---\n##### {_lbl} branch")

                if _info["applied"]:
                    _slope, _r2 = _info["slope"], _info["r2"]
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Slope, dI/dE", f"{_slope:.4e}")
                    m2.metric("R² (peak fit)",
                              f"{_r2:.4f}" if np.isfinite(_r2) else "—")
                    m3.metric("R ≈ 1/(dI/dE)", f"{1/_slope:.4g}")
                    st.caption(
                        f"Peaks tracked per scan rate: {_info['n_peaks']} · "
                        "R is in the app's internal units (V per mA)."
                    )
                else:
                    st.warning(
                        f"**{_lbl} branch was not corrected** — "
                        + (_REASON.get(_info["skip_reason"], "unknown reason") + ".")
                    )

                if _info["n_peaks"] > 0:
                    st.markdown("*Why wasn't it corrected?*" if not _info["applied"]
                                else "*Per-peak fit details*")
                    _rows = []
                    for _d in _info["peak_diag"]:
                        _sp = _d["spread"]
                        _rows.append({
                            "Peak #": _d["peak"],
                            "Scan rates with peak": _d["n_points"],
                            "E_peak drift (mV)":
                                f"{_sp * 1e3:.1f}" if np.isfinite(_sp) else "—",
                            "Drift needed (mV)": f"{_info['min_e_spread'] * 1e3:.1f}",
                            "Drift after shift (mV)":
                                f"{_d['spread_after'] * 1e3:.1f}"
                                if np.isfinite(_d["spread_after"]) else "—",
                            "Raw slope dI/dE":
                                f"{_d['slope']:.3e}" if np.isfinite(_d["slope"]) else "—",
                            "Raw R²":
                                f"{_d['r2']:.3f}" if np.isfinite(_d["r2"]) else "—",
                            "R² needed": f"{_info['min_r2']:.2f}",
                            "Result": "✅ used" if _d["status"] == "ok"
                                      else f"❌ {_d['status'].replace('_', ' ')}",
                        })
                    st.table(_rows)

                    _tracked = [
                        {
                            "Scan rate (mV/s)": f"{v:.2f}",
                            **{
                                f"E_peak {p + 1} (V)": (
                                    f"{_info['E_peak'][p, k]:.4f}"
                                    if np.isfinite(_info["E_peak"][p, k]) else "—")
                                for p in range(_info["E_peak"].shape[0])
                            },
                            **{
                                f"i_peak {p + 1} (mA)": (
                                    f"{_info['I_peak'][p, k]:.4g}"
                                    if np.isfinite(_info["I_peak"][p, k]) else "—")
                                for p in range(_info["I_peak"].shape[0])
                            },
                        }
                        for k, v in enumerate(_info["v_mVs"])
                    ]
                    with st.expander(f"Tracked {_lbl.lower()} peaks per scan rate"):
                        st.table(_tracked)

                    _fig_fit = dc.figure_peak_fit(peak_calib, _b, reference, style)
                    if _fig_fit is not None:
                        _pyplot(_fig_fit, use_container_width=True)

    with tab_diff:
        st.subheader(f"Diffusion Coefficient vs Potential  —  all scan rates")
        st.markdown("**Reduction — D**")
        _pyplot(dc.figure_diffusion(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown(r"**Reduction — D' (effective, D·(1 + ∂lnγ/∂lnc))**")
        _pyplot(dc.figure_diffusion_effective(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation — D**")
        _pyplot(dc.figure_diffusion(all_results, reference, style, region="ox"),
                  use_container_width=True)
        st.markdown(r"**Oxidation — D' (effective, D·(1 + ∂lnγ/∂lnc))**")
        _pyplot(dc.figure_diffusion_effective(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tab_migv:
        st.subheader(f"Migration Velocity vs Potential  —  all scan rates")
        st.markdown("**Reduction**")
        _pyplot(dc.figure_migration(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        _pyplot(dc.figure_migration(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tab_migl:
        st.subheader(f"Migration Length vs Potential  —  all scan rates")
        st.markdown("**Reduction**")
        _pyplot(dc.figure_migration_length(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        _pyplot(dc.figure_migration_length(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tab_diffl:
        st.subheader(f"Diffusion Length vs Potential  —  all scan rates")
        st.markdown("**Reduction**")
        _pyplot(dc.figure_diffusion_length(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        _pyplot(dc.figure_diffusion_length(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tab_ktrans:
        st.subheader(f"Charge Transfer Constant (K) vs Potential  —  all scan rates")
        st.markdown("**Reduction**")
        _pyplot(dc.figure_kfactor(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        _pyplot(dc.figure_kfactor(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tab_ctotal:
        st.subheader("Double-Layer Capacitance (C_DL) vs Potential  —  all scan rates")
        st.markdown(
            r"The scan-rate-linear coefficient $b$ of the fit "
            r"$i = a\,v^{0.5} + b\,v + c\,v^{1.5}$ is the total capacitance "
            r"$C_\mathrm{total}(E)$ in farads (mA / (mV/s)). Its mean over "
            r"potential and scan rates, per branch, is the double-layer "
            r"capacitance $C_\mathrm{DL}$ (dashed line)."
        )
        st.markdown("**Reduction**")
        _pyplot(dc.figure_ctotal(all_results, reference, style, region="red"),
                use_container_width=True)
        st.markdown("**Oxidation**")
        _pyplot(dc.figure_ctotal(all_results, reference, style, region="ox"),
                use_container_width=True)

        cdl_red = dc._branch_cdl(all_results, "red")
        cdl_ox = dc._branch_cdl(all_results, "ox")
        cc1, cc2 = st.columns(2)
        cc1.metric("C_DL — Reduction (F)",
                   f"{cdl_red:.4g}" if np.isfinite(cdl_red) else "—")
        cc2.metric("C_DL — Oxidation (F)",
                   f"{cdl_ox:.4g}" if np.isfinite(cdl_ox) else "—")

    with tab_cpseudo:
        st.subheader("Pseudocapacitance (C_pseudo) vs Potential  —  all scan rates")
        st.markdown(
            r"$C_\mathrm{pseudo}(E)=\dfrac{\varepsilon_r\,\varepsilon_0\,A}{d(E)}"
            r"-C_\mathrm{DL}$, using the migration length $d$ at each potential, "
            r"the relative permittivity $\varepsilon_r$ and electrode area $A$ "
            r"from the sidebar, and the branch's mean double-layer capacitance "
            r"$C_\mathrm{DL}$. Where $d \leq 10^{-15}$ m, or the result would be "
            r"negative, $C_\mathrm{pseudo}$ is set to 0."
        )
        st.markdown("**Reduction**")
        _pyplot(dc.figure_cpseudo(all_results, reference, style, config, region="red"),
                use_container_width=True)
        st.markdown("**Oxidation**")
        _pyplot(dc.figure_cpseudo(all_results, reference, style, config, region="ox"),
                use_container_width=True)

    with tab_deconv:
        st.subheader(f"Deconvolution Stack  —  {chosen_res['v']:.2f} mV/s")
        st.markdown("**Stacked**")
        _pyplot(dc.figure_deconvolution_stack(chosen_res, reference, style), use_container_width=True)
        st.markdown("**Unstacked**")
        _pyplot(dc.figure_deconvolution_lines(chosen_res, reference, style), use_container_width=True)

    with tab_contrib:
        st.subheader(f"Charge Contribution Bar  —  {chosen_res['v']:.2f} mV/s")
        _pyplot(dc.figure_contribution_bar(chosen_res, style), use_container_width=True)

    with tab_contour:
        st.subheader(f"Charge Density Contour  —  {chosen_res['v']:.2f} mV/s")

        for reg, reg_label in (("red", "Reduction"), ("ox", "Oxidation")):
            st.markdown(f"---\n### {reg_label}")
            figs_plain = dc.figure_contours(
                chosen_res, config, style, show_delta_line=False, region=reg)
            if not figs_plain:
                st.warning(f"Not enough {reg_label.lower()}-branch data to draw contours.")
            else:
                st.markdown("**Charge density map**")
                _pyplot(figs_plain[0], use_container_width=True)
                if show_delta_line:
                    figs_delta = dc.figure_contours(
                        chosen_res, config, style, show_delta_line=True, region=reg)
                    if len(figs_delta) > 1:
                        st.markdown("**Charge density map with ρ̄ = 0.99 diffusion-length line**")
                        _pyplot(figs_delta[0], use_container_width=True)
                        st.markdown("**Diffusion length vs Potential**")
                        _pyplot(figs_delta[1], use_container_width=True)
                    else:
                        st.info(f"No ρ̄ = 0.99 crossings found for the {reg_label.lower()} branch.")

    with tab_rs:
        st.subheader("Randles–Ševčík Analysis")
        st.markdown(
            "Extracts a global diffusion coefficient **D_RS** from the scan-rate "
            "dependence of the peak faradaic current (`i_far`) and compares "
            "it with the maximum **D** from deconvolution — for both reduction and oxidation."
        )

        if n_files < 2:
            st.warning(
                "Randles–Ševčík analysis requires at least **2 scan rates**. "
                "Upload multiple CV files at different scan rates."
            )
        else:
            for rs_data, region_label, region_key in (
                (rs_result,    "Reduction", "red"),
                (rs_result_ox, "Oxidation", "ox"),
            ):
                st.markdown(f"---\n### {region_label}")
                if rs_data is None:
                    st.error(
                        f"Randles–Ševčík analysis failed for the {region_label.lower()} branch."
                    )
                    continue

                rs_col1, rs_col2, rs_col3, rs_col4 = st.columns(4)
                rs_col1.metric("D_RS (m²/s)",          f"{rs_data['D_RS']:.4e}")
                rs_col2.metric("D_max deconv. (m²/s)", f"{rs_data['D_deconv_max']:.4e}")
                rs_col3.metric("D_RS / D_max",         f"{rs_data['D_ratio']:.3f}")
                rs_col4.metric("R² (R–S fit)",         f"{rs_data['r2_rs']:.4f}")

                with st.expander(f"Detailed R–S summary — {region_label}"):
                    st.write(f"Temperature: **{rs_data['temperature']:.2f} K**")
                    st.write(f"R–S slope: **{rs_data['slope_rs']:.4e}** A·(V/s)⁻⁰·⁵")
                    st.markdown("**Peak i_far per scan rate:**")
                    peak_rows = [
                        {
                            "Scan rate (mV/s)": f"{v:.2f}",
                            "i_p (mA)": f"{ip:.4e}",
                            "E_peak (V)": f"{e:.4f}",
                        }
                        for v, ip, e in zip(rs_data["v_mVs"], rs_data["ip_mA"], rs_data["E_peak"])
                    ]
                    st.table(peak_rows)

                _pyplot(
                    dc.figure_randles_cv_peaks(
                        all_results, rs_data, reference, style, region=region_key),
                    use_container_width=True,
                )
                _pyplot(
                    dc.figure_randles_ip_vs_sqrtv(rs_data, style, region=region_key),
                    use_container_width=True,
                )
                _pyplot(
                    dc.figure_randles_d_comparison(rs_data, style, region=region_key),
                    use_container_width=True,
                )

    with tab_word:
        _word_report_tab(
            all_results, config, reference, style, rs_result, rs_result_ox,
            {"requested": peak_requested, "active": peak_correction_active,
             "calib": peak_calib},
        )

    st.divider()
    st.subheader("Export Results")
    excel_bytes = dc.export_to_excel_bytes(
        chosen_res, all_results, config, reference, style,
        rs=rs_result, rs_ox=rs_result_ox,
    )
    st.download_button(
        label="Download results as Excel",
        data=excel_bytes,
        file_name=f"DConToUR_results_{chosen_res['v']:.2f}mVs.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
