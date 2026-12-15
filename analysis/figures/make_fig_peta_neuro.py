#!/usr/bin/env python3
"""Figure 2 of the Neuroscience Informatics version (2026-12-13, start-to-end check, item 5: printed text below 7 pt).

Same data, cells, palette, and cell labels as ijmi-eeg/figures_en/make_fig_peta_jbi.py (= repo
analysis/figures/make_fig_peta_jbi.py, SHA-256 prefix eec15e977b9a); only the presentation changes:
  - the figure is drawn at the printed width (\\textwidth = 384 pt, elsarticle 1p), so every text element keeps
    at least 7 pt after LaTeX places it (the old figure was 519 pt wide and was shrunk to 74%, cell labels about 5.6 pt);
  - the long x-axis legend is wrapped onto two lines; fonts are embedded as TrueType (pdf.fonttype 42).
Input data are read only (never written) from ijmi-eeg/analisis_tambahan/hasil39/peta_sel.csv (identical to repo
analysis/hasil39/peta_sel.csv). Checks: 110 cells; the cell labels equal those of the published figure
(sumber/figures_en/hasil_peta_kebocoran_jbi.pdf before this change, read with pdftotext); the only logistic-regression
cell above 3 pp is the contamination cell 1% x1000 at +3.4 (main text, Section 4.2).
Usage: <python with matplotlib 3.11 + pandas> alat/buat_gambar2_neuro.py [output.pdf] [old_figure.pdf]
"""
import os, re, sys, subprocess
from collections import Counter
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

IJ = "/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg"          # read only
N = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(N, "sumber", "figures_en", "hasil_peta_kebocoran_jbi.pdf")
OLD = sys.argv[2] if len(sys.argv) > 2 else os.path.join(IJ, "figures_en", "hasil_peta_kebocoran_jbi.pdf")   # published JBI figure, same cells
TEXTWIDTH_PT = 384.0; MIN_PT = 7.0

G = pd.read_csv(os.path.join(IJ, "analisis_tambahan", "hasil39", "peta_sel.csv")); G["imb"] = G["imb"].astype(str).str.lower().eq("true")
LN = [("lognormal", sg, 0.01, 100.0, f"LN σ={sg}") for sg in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)]
CT = [("contam", 1.0, f_, c_, f"CT {f_ * 100:g}% ×{c_:g}") for f_, c_ in ((0.01, 10.0), (0.003, 100.0), (0.01, 100.0), (0.03, 100.0), (0.01, 1000.0))]
COLS = LN + CT; CL = ["LRpat", "RF", "XGB", "MLP", "LSTM"]; NAMA = ["LR", "RF", "XGB", "MLP", "Bi-LSTM"]


def matriks(transform):   # exact copy of make_fig_peta_jbi.py (itself a copy of make_fig_peta_pp.py)
    Q = G[(G.scen == "H1") & (G.adjust == "pat") & (G["transform"] == transform) & (G.n == 200) & (G.m == 50) & (G.p == 50) & (G.s == 1.0) & (~G.imb)]
    M = np.full((len(CL), len(COLS)), np.nan); labs = []
    for j, (d_, sg, f_, c_, lab) in enumerate(COLS):
        q = Q[(Q.dist == d_) & (np.isclose(Q.sig, sg)) & (np.isclose(Q.cfrac, f_)) & (np.isclose(Q.cscale, c_))]; labs.append(f"{lab} (k={q['kurtosis'].mean():.0f})" if len(q) else lab)
        for i, c in enumerate(CL):
            v = q[q.clf == c].delta
            if len(v): M[i, j] = v.iloc[0]
    return M, labs


def lab(v):               # same label rule as make_fig_peta_jbi.py
    return "0.0" if abs(v) < 0.05 else (f"+{v:.1f}" if v > 0 else f"−{abs(v):.1f}")


CMAP = LinearSegmentedColormap.from_list("tegas", ["#4f8584", "#9fc3c2", "#f7f7f7", "#e3c17f", "#b5892f"])   # palette of the JBI figure
FS = dict(cell=7.2, cellb=7.2, ytick=7.6, title=7.8, xtick=7.2, xlab=7.2, cbl=7.4, cbt=7.2)   # sizes in the saved PDF
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axs = plt.subplots(2, 1, figsize=(6.0, 3.6), sharex=True, gridspec_kw=dict(hspace=0.24)); cell = {}; printed = []
for ax, (tr, title) in zip(axs, (("raw", "(a) Raw features"), ("rank", "(b) Rank-normal transformation fitted on the training data"))):
    M, labs = matriks(tr); M = 100 * M; cell[tr] = M
    im = ax.imshow(M, cmap=CMAP, vmin=-15, vmax=15, aspect="auto")
    ax.set_yticks(range(len(CL))); ax.set_yticklabels(NAMA, fontsize=FS["ytick"]); ax.set_title(title, fontsize=FS["title"], loc="left", pad=3)
    ax.set_xticks(np.arange(-0.5, len(COLS), 1), minor=True); ax.set_yticks(np.arange(-0.5, len(CL), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2); ax.tick_params(which="minor", length=0); ax.tick_params(axis="y", length=2)
    for i in range(len(CL)):
        for j in range(len(COLS)):
            if np.isnan(M[i, j]): continue
            v = M[i, j]; s = lab(v); printed.append(s)
            ax.text(j, i, s, ha="center", va="center", fontsize=FS["cellb"] if v > 3 else FS["cell"], fontweight="bold" if v > 3 else "normal",
                    color="black" if v > 3 else "#333333")
axs[1].set_xticks(range(len(COLS))); axs[1].set_xticklabels(labs, rotation=40, ha="right", rotation_mode="anchor", fontsize=FS["xtick"])
axs[1].set_xlabel("Feature distribution (LN: lognormal, parameter σ; CT: contamination, f% of samples, scale ×c;\nk: mean kurtosis)",
                  fontsize=FS["xlab"])
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02, aspect=30); cb.set_label("AUC with − without adjustment (pp)", fontsize=FS["cbl"])
cb.ax.tick_params(labelsize=FS["cbt"])
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None}); plt.close(fig)

# ---- checks
assert sum(int(np.isfinite(M).sum()) for M in cell.values()) == 110 and len(printed) == 110, len(printed)
old = subprocess.run(["pdftotext", "-raw", OLD, "-"], capture_output=True, text=True).stdout
old_cells = Counter(re.findall(r"(?<![\w.=×])([+−]\d+\.\d|0\.0)(?![\d%])", old))
assert Counter(printed) == old_cells, (Counter(printed) - old_cells, old_cells - Counter(printed))
lr = cell["raw"][0]; j1000 = [k for k, c in enumerate(COLS) if c[2] == 0.01 and c[3] == 1000.0][0]
assert [j for j in range(len(COLS)) if lr[j] > 3] == [j1000] and lab(lr[j1000]) == "+3.4", lr
assert np.nanmax(np.abs(cell["rank"])) <= 1.8 + 1e-9                       # caption: rank-normal near zero
w = float(re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", OUT], capture_output=True, text=True).stdout).group(1))
scale = TEXTWIDTH_PT / w; smallest = min(FS.values()) * scale
print(f"ok: 110 cells equal the published figure; width {w:.1f} pt, scale {scale:.3f}, smallest printed font {smallest:.2f} pt")
assert smallest >= MIN_PT, f"smallest printed font {smallest:.2f} pt < {MIN_PT}"
