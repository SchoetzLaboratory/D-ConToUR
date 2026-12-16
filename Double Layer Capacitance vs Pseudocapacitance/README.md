# D-ConToUR

**Deconvolution of Cyclic-Voltammetry Contributions**

Desktop/web application for analysing cyclic voltammetry (CV) data.  
Separates faradaic, capacitive, and pseudocapacitive contributions, plots diffusion/migration parameters, and performs Randles-Ševčík analysis.

---

## Requirements

- **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/))
- Internet connection on first launch (to install Python packages)

---

## Quick start

### macOS / Linux

1. Open Terminal in this folder.
2. Run:
   ```bash
   bash launch_app.sh
   ```
   Or, if the script is executable:
   ```bash
   ./launch_app.sh
   ```
3. Your browser opens automatically at `http://localhost:8501`.

### Windows

1. Double-click **`launch_app.bat`**.
2. Your browser opens automatically at `http://localhost:8501`.

### Manual start (all platforms)

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## How to use

1. **Upload data** — In the sidebar, click **Browse files** and select your CV files (one file per scan rate).  
   Hold **Cmd** (Mac) or **Ctrl** (Windows) to select multiple files.

2. **Set parameters** — Reference electrode, electrode area, concentration, temperature, etc.

3. **Run** — Click **▶ Run Analysis**.

4. **View results** — Browse the tabs for plots and metrics.

5. **Export** — Download results as Excel from the bottom of the page.

---

## Accepted data formats

| Format | Separator        | Header |
|--------|------------------|--------|
| `.txt` | space or tab     | 1 row (skipped) |
| `.csv` | comma or tab     | 1 row (skipped) |
| `.dat` | space or tab     | 1 row (skipped) |

**Columns (in order):** E (V), I (A), t (s). Extra columns are ignored.

Example:
```
E(V)          I(A)           t(s)
-0.342        -1.23e-04      0.000
...
```

---

## Features

- Cyclic voltammogram overlay (all scan rates)
- Diffusion coefficient, migration velocity/length, diffusion length
- Charge transfer constant (K)
- Deconvolution stack (faradaic / capacitive / pseudocapacitive)
- Contribution bar chart
- Charge density contour maps (with optional ρ̄ = 0.99 line)
- **Randles-Ševčík analysis** (requires ≥ 2 scan rates)
- Double-layer capacitance: C_total(E) = b (from i = a*v^0.5 + b*v + c*v^1.5) and its branch mean C_DL
- Geometric pseudocapacitance: C_pseudo = eps_r*eps0*A/d - C_DL (eps_r set in the sidebar)
- Excel export (includes all of the above) and Word report

---

## Folder contents

| File | Purpose |
|------|---------|
| `app.py` | Main application (Streamlit UI) |
| `dcontour_analysis.py` | Analysis engine (deconvolution, contours, Randles–Ševčík) |
| `requirements.txt` | Python dependencies |
| `launch_app.sh` | macOS / Linux launcher |
| `launch_app.bat` | Windows launcher |

---

## Troubleshooting

**"python not found"** — Install Python 3.10+ and ensure it is on your PATH. On Windows, check "Add Python to PATH" during installation.

**Browser does not open** — Go manually to [http://localhost:8501](http://localhost:8501).

**Randles–Ševčík tab is empty** — Upload at least **two** CV files at different scan rates.

**Port already in use** — Close any other Streamlit session or run:
```bash
streamlit run app.py --server.port 8502
```

---

## Contact

Developed for electrochemical CV deconvolution research.  
For questions about parameters or data format, contact parhamg2@illinois.edu.
