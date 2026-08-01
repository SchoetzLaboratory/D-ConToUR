"""
D-ConToUR-Deconvolution of CV Contributions

Run with:

    streamlit run app.py
"""

from __future__ import annotations

import importlib
import io
import os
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
) -> float:
    """Estimate scan rate (mV/s) from a Streamlit UploadedFile object.

    e_scale : multiply raw E values to convert them to V  (e.g. 0.001 for mV→V)
    t_scale : multiply raw t values to convert them to s  (e.g. 0.001 for ms→s, 60 for min→s)
    """
    try:
        raw = uf.read().decode("utf-8", errors="replace")
        uf.seek(0)
        lines = [ln for ln in raw.splitlines()
                 if ln.strip() and not ln.strip().startswith(("#", "%"))]
        if len(lines) < 52:
            return 0.0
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
                E = data[:, col_E] * e_scale   # → V
                t = data[:, col_t] * t_scale   # → s
                return float(np.abs((E[50] - E[1]) / (t[50] - t[1]) * 1000.0))
            except Exception:
                continue
        return 0.0
    except Exception:
        return 0.0

sys.path.insert(0, os.path.dirname(__file__))
import dcontour_analysis as dc
importlib.reload(dc)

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
        min_value=1e-4, value=1.0, step=0.1, format="%.4f",
        help="Geometric area — converted to m² internally.",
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
                )
                if _i_scale != 1.0:
                    curves = [(E, I * _i_scale, t) for E, I, t in curves]
                all_results = dc.analyze_all_rates(curves, scan_rates, config)
                chosen_res = all_results[scan_rate_number - 1]
            except (FileNotFoundError, ValueError) as exc:
                st.error(str(exc))
                st.stop()
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.stop()

    st.success("Analysis complete!")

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
    st.divider()

    # Pre-compute Randles–Ševčík (both branches) so results are available
    # in the tabs and the export without running the analysis twice.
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

    tabs = st.tabs([
        "Cyclic Voltammograms",
        "Diffusion Coefficient",
        "Migration Velocity",
        "Migration Length",
        "Diffusion Length",
        "Charge Transfer Constant",
        "Deconvolution Stack",
        "Contribution Bar",
        "Charge Density Contour",
        "Randles–Ševčík",
    ])

    with tabs[0]:
        st.subheader("Cyclic Voltammograms — all scan rates")
        st.pyplot(dc.figure_cvs(all_results, reference, style), use_container_width=True)

    with tabs[1]:
        st.subheader("Diffusion Coefficient vs Potential")
        st.markdown("**Reduction — D**")
        st.pyplot(dc.figure_diffusion(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown(r"**Reduction — D' (effective, D·(1 + ∂lnγ/∂lnc))**")
        st.pyplot(dc.figure_diffusion_effective(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation — D**")
        st.pyplot(dc.figure_diffusion(all_results, reference, style, region="ox"),
                  use_container_width=True)
        st.markdown(r"**Oxidation — D' (effective, D·(1 + ∂lnγ/∂lnc))**")
        st.pyplot(dc.figure_diffusion_effective(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tabs[2]:
        st.subheader("Migration Velocity vs Potential")
        st.markdown("**Reduction**")
        st.pyplot(dc.figure_migration(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        st.pyplot(dc.figure_migration(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tabs[3]:
        st.subheader("Migration Length vs Potential")
        st.markdown("**Reduction**")
        st.pyplot(dc.figure_migration_length(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        st.pyplot(dc.figure_migration_length(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tabs[4]:
        st.subheader("Diffusion Length vs Potential")
        st.markdown("**Reduction**")
        st.pyplot(dc.figure_diffusion_length(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        st.pyplot(dc.figure_diffusion_length(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tabs[5]:
        st.subheader("Charge Transfer Constant (K) vs Potential")
        st.markdown("**Reduction**")
        st.pyplot(dc.figure_kfactor(all_results, reference, style, region="red"),
                  use_container_width=True)
        st.markdown("**Oxidation**")
        st.pyplot(dc.figure_kfactor(all_results, reference, style, region="ox"),
                  use_container_width=True)

    with tabs[6]:
        st.subheader(f"Deconvolution Stack  —  {chosen_res['v']:.2f} mV/s")
        st.markdown("**Stacked**")
        st.pyplot(dc.figure_deconvolution_stack(chosen_res, reference, style), use_container_width=True)
        st.markdown("**Unstacked**")
        st.pyplot(dc.figure_deconvolution_lines(chosen_res, reference, style), use_container_width=True)

    with tabs[7]:
        st.subheader(f"Charge Contribution Bar  —  {chosen_res['v']:.2f} mV/s")
        st.pyplot(dc.figure_contribution_bar(chosen_res, style), use_container_width=True)

    with tabs[8]:
        st.subheader(f"Charge Density Contour  —  {chosen_res['v']:.2f} mV/s")

        for reg, reg_label in (("red", "Reduction"), ("ox", "Oxidation")):
            st.markdown(f"---\n### {reg_label}")
            figs_plain = dc.figure_contours(
                chosen_res, config, style, show_delta_line=False, region=reg)
            if not figs_plain:
                st.warning(f"Not enough {reg_label.lower()}-branch data to draw contours.")
            else:
                st.markdown("**Charge density map**")
                st.pyplot(figs_plain[0], use_container_width=True)
                if show_delta_line:
                    figs_delta = dc.figure_contours(
                        chosen_res, config, style, show_delta_line=True, region=reg)
                    if len(figs_delta) > 1:
                        st.markdown("**Charge density map with ρ̄ = 0.99 diffusion-length line**")
                        st.pyplot(figs_delta[0], use_container_width=True)
                        st.markdown("**Diffusion length vs Potential**")
                        st.pyplot(figs_delta[1], use_container_width=True)
                    else:
                        st.info(f"No ρ̄ = 0.99 crossings found for the {reg_label.lower()} branch.")

    with tabs[9]:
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

                st.pyplot(
                    dc.figure_randles_cv_peaks(
                        all_results, rs_data, reference, style, region=region_key),
                    use_container_width=True,
                )
                st.pyplot(
                    dc.figure_randles_ip_vs_sqrtv(rs_data, style, region=region_key),
                    use_container_width=True,
                )
                st.pyplot(
                    dc.figure_randles_d_comparison(rs_data, style, region=region_key),
                    use_container_width=True,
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