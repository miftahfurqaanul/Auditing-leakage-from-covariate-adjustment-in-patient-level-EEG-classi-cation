#!/usr/bin/env python3
"""Figure 2 of the Neuroscience Informatics version (redrawn 2026-12-15; previous version 2026-12-13).

Same data, cells, and cell labels as ijmi-eeg/figures_en/make_fig_peta_jbi.py (= repo analysis/figures/make_fig_peta_jbi.py,
SHA-256 prefix eec15e977b9a); only the presentation changes:
  - sequential blue-white palette (ColorBrewer Blues), 0 pp = white; negative cells (lowest -1.3 pp) stay white and keep their
    printed value; the colour bar marks the 3-pp threshold of the paired rule with a vermilion line (Okabe-Ito #D55E00);
  - two-level x axis: groups "Lognormal, sigma" and "Contamination, fraction x scale" with horizontal labels, mean kurtosis
    on the top axis of panel (a);
  - thin grey cell borders, a darker divider between the two distribution families; Liberation Sans (Arial/Helvetica
    metrics), embedded as TrueType (pdf.fonttype 42); drawn at the printed width (\\textwidth = 384 pt), so sizes here are
    printed sizes (smallest 7 pt);
  - the printed height equals that of the 2026-12-13 figure (316.5 pt), so the page flow of the manuscript is unchanged.
Two language versions: English (main text) and Indonesian (translation in naskah_id), same cells.
Input data are read only from ijmi-eeg/analisis_tambahan/hasil39/peta_sel.csv (identical to repo analysis/hasil39/peta_sel.csv).
Checks: 110 cells; cell labels, kurtosis labels, and column order equal those of the published JBI figure (read with pdftotext);
the only logistic-regression cell above 3 pp is the contamination cell 1% x1000 at +3.4 (main text, Section 4.2); rank-normal
cells stay within 1.8 pp (caption).
Usage: <python with matplotlib 3.11 + pandas> alat/buat_gambar2_neuro.py [output_en.pdf] [output_id.pdf] [published_figure.pdf]
"""
import os, re, sys, subprocess
from collections import Counter
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.transforms as mtrans

IJ = "/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg"          # read only
N = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = {"en": sys.argv[1] if len(sys.argv) > 1 else os.path.join(N, "sumber", "figures_en", "hasil_peta_kebocoran_jbi.pdf"),
       "id": sys.argv[2] if len(sys.argv) > 2 else os.path.join(N, "naskah_id", "figures_id", "hasil_peta_kebocoran_jbi.pdf")}
OLD = sys.argv[3] if len(sys.argv) > 3 else os.path.join(IJ, "figures_en", "hasil_peta_kebocoran_jbi.pdf")   # published JBI figure, same cells
TEXTWIDTH_PT = 384.0; MIN_PT = 7.0; TARGET = 316.5                    # printed height (pt) of the 2026-12-13 figure

G = pd.read_csv(os.path.join(IJ, "analisis_tambahan", "hasil39", "peta_sel.csv")); G["imb"] = G["imb"].astype(str).str.lower().eq("true")
LN = [("lognormal", sg, 0.01, 100.0) for sg in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)]
CT = [("contam", 1.0, f_, c_) for f_, c_ in ((0.01, 10.0), (0.003, 100.0), (0.01, 100.0), (0.03, 100.0), (0.01, 1000.0))]
COLS = LN + CT; CL = ["LRpat", "RF", "XGB", "MLP", "LSTM"]; NAMA = ["LR", "RF", "XGB", "MLP", "Bi-LSTM"]


def matriks(transform):
    Q = G[(G.scen == "H1") & (G.adjust == "pat") & (G["transform"] == transform) & (G.n == 200) & (G.m == 50) & (G.p == 50) & (G.s == 1.0) & (~G.imb)]
    M = np.full((len(CL), len(COLS)), np.nan); ks = []
    for j, (d_, sg, f_, c_) in enumerate(COLS):
        q = Q[(Q.dist == d_) & (np.isclose(Q.sig, sg)) & (np.isclose(Q.cfrac, f_)) & (np.isclose(Q.cscale, c_))]; ks.append(f"{q['kurtosis'].mean():.0f}")
        for i, c in enumerate(CL):
            v = q[q.clf == c].delta
            if len(v): M[i, j] = v.iloc[0]
    return M, ks


def lab(v):
    return "0.0" if abs(v) < 0.05 else (f"+{v:.1f}" if v > 0 else f"−{abs(v):.1f}")


T = {
    "en": dict(a="(a) Raw features", b="(b) Rank-normal features (transformation fitted on the training data)",
               ln="Lognormal, σ", ct="Contamination, fraction × scale", k="Mean\nkurtosis", cb="AUC with − without adjustment (pp)"),
    "id": dict(a="(a) Fitur mentah", b="(b) Fitur peringkat-normal (transformasi dipasang pada data latih)",
               ln="Lognormal, σ", ct="Kontaminasi, fraksi × skala", k="Kurtosis\nrata-rata", cb="AUC dengan − tanpa penyesuaian (pp)"),
}
XT = [f"{sg:g}" if sg != 1.0 and sg != 2.0 else f"{sg:.1f}" for (_, sg, _, _) in LN] + [f"{f_ * 100:g}%\n×{c_:g}" for (_, _, f_, c_) in CT]
CMAP = LinearSegmentedColormap.from_list("biru", ["#ffffff", "#deebf7", "#9ecae1", "#4292c6", "#08519c", "#08306b"])   # ColorBrewer Blues
VMAX = 18.0
FS = dict(cell=7.0, ytick=7.5, title=7.8, xtick=7.0, grp=7.3, cb=7.3)
plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def ukuran(pdf):
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout)
    return float(m.group(1)), float(m.group(2))


def gambar(bhs, tinggi, out):
    t = T[bhs]
    fig = plt.figure(figsize=(TEXTWIDTH_PT / 72, tinggi))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.028], hspace=0.30, wspace=0.03, left=0.085, right=0.885, top=0.86, bottom=0.25)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]; cax = fig.add_subplot(gs[:, 1])
    cell = {}; printed = []
    for ax, tr, title in zip(axs, ("raw", "rank"), (t["a"], t["b"])):
        M, ks = matriks(tr); M = 100 * M; cell[tr] = M
        im = ax.imshow(np.clip(M, 0, None), cmap=CMAP, vmin=0, vmax=VMAX, aspect="auto")
        ax.set_yticks(range(len(CL))); ax.set_yticklabels(NAMA, fontsize=FS["ytick"])
        ax.set_title(title, fontsize=FS["title"], loc="left", pad=22 if tr == "raw" else 3, fontweight="bold")
        ax.set_xticks(np.arange(-0.5, len(COLS), 1), minor=True); ax.set_yticks(np.arange(-0.5, len(CL), 1), minor=True)
        ax.grid(which="minor", color="#c8c8c8", linewidth=0.5); ax.tick_params(which="minor", length=0); ax.tick_params(axis="y", length=2)
        ax.axvline(len(LN) - 0.5, color="#404040", linewidth=1.1)               # lognormal | contamination
        for s in ax.spines.values(): s.set_color("#404040")
        for i in range(len(CL)):
            for j in range(len(COLS)):
                v = M[i, j]; s = lab(v); printed.append(s)
                ax.text(j, i, s, ha="center", va="center", fontsize=FS["cell"], fontweight="bold" if v > 3 else "normal",
                        color="white" if v > 9 else ("black" if v > 3 else "#3a3a3a"))
        if tr == "raw":
            ax.set_xticks(range(len(COLS))); ax.set_xticklabels([]); ax.tick_params(axis="x", length=0)
            top = ax.secondary_xaxis("top"); top.set_xticks(range(len(COLS))); top.set_xticklabels(ks, fontsize=FS["xtick"], color="#3a3a3a")
            top.tick_params(length=2, width=0.6, pad=1.5); top.spines["top"].set_visible(False)
            ax.text(-0.62, -0.5 - 0.62, t["k"], ha="right", va="bottom", fontsize=FS["xtick"], color="#3a3a3a", linespacing=1.0,
                    transform=ax.transData, clip_on=False)
            kraw = ks
        else:
            ax.set_xticks(range(len(COLS))); ax.set_xticklabels(XT, fontsize=FS["xtick"]); ax.tick_params(axis="x", length=2, pad=2)
            assert ks == kraw                                                    # kurtosis is a property of the generating distribution
    ax = axs[1]                                                                 # group brackets a fixed distance (pt) below the tick labels
    tb = mtrans.offset_copy(ax.get_xaxis_transform(), fig=fig, y=-25, units="points")
    tk = mtrans.offset_copy(ax.get_xaxis_transform(), fig=fig, y=-22, units="points")
    tt = mtrans.offset_copy(ax.get_xaxis_transform(), fig=fig, y=-27.5, units="points")
    for j0, j1, txt in ((0, len(LN) - 1, t["ln"]), (len(LN), len(COLS) - 1, t["ct"])):
        ax.plot([j0 - 0.42, j1 + 0.42], [0, 0], color="#404040", linewidth=0.7, clip_on=False, transform=tb)
        for jj in (j0 - 0.42, j1 + 0.42): ax.annotate("", xy=(jj, 0), xycoords=tb, xytext=(jj, 0), textcoords=tk,
                                                      arrowprops=dict(arrowstyle="-", color="#404040", linewidth=0.7, shrinkA=0, shrinkB=0))
        ax.text((j0 + j1) / 2, 0, txt, ha="center", va="top", fontsize=FS["grp"], clip_on=False, transform=tt)
    for a_ in axs: a_.set_ylim(len(CL) - 0.5, -0.5); a_.set_xlim(-0.5, len(COLS) - 0.5)
    cb = fig.colorbar(im, cax=cax, extend="min"); cb.set_label(t["cb"], fontsize=FS["cb"])
    cb.set_ticks([0, 3, 6, 9, 12, 15, 18]); cb.ax.tick_params(labelsize=FS["cb"], width=0.6, length=2); cb.outline.set_linewidth(0.6)
    cb.ax.axhline(3, color="#d55e00", linewidth=1.4)                            # paired-rule threshold (vermilion, as the leakage zone of Fig. 1)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None}); plt.close(fig)
    return cell, printed, kraw


old = " ".join(subprocess.run(["pdftotext", "-raw", OLD, "-"], capture_output=True, text=True).stdout.split())
old_cells = Counter(re.findall(r"(?<![\w.=×])([+−]\d+\.\d|0\.0)(?![\d%])", old))
for bhs in ("en", "id"):
    out = OUT[bhs]; os.makedirs(os.path.dirname(out), exist_ok=True); h = 3.55
    for _ in range(6):                                                          # match the printed height
        cell, printed, kraw = gambar(bhs, h, out); w_, h_ = ukuran(out); cetak = h_ * TEXTWIDTH_PT / w_
        if abs(cetak - TARGET) <= 1.0: break
        h *= TARGET / cetak
    assert abs(cetak - TARGET) <= 1.0, (cetak, TARGET)
    # ---- checks
    assert sum(int(np.isfinite(M).sum()) for M in cell.values()) == 110 and len(printed) == 110, len(printed)
    assert Counter(printed) == old_cells, (Counter(printed) - old_cells, old_cells - Counter(printed))
    assert kraw == re.findall(r"k=\s*(\d+)", old), (kraw, re.findall(r"k=\s*(\d+)", old))
    kol = re.findall(r"LN σ=\s*([\d.]+)", old) + [f"{a}%\n×{b}" for a, b in re.findall(r"CT ([\d.]+)% ×\s*(\d+)", old)]
    assert kol == XT, (kol, XT)                                                 # same columns, same order
    lr = cell["raw"][0]; j1000 = [k for k, c in enumerate(COLS) if c[2] == 0.01 and c[3] == 1000.0][0]
    assert [j for j in range(len(COLS)) if lr[j] > 3] == [j1000] and lab(lr[j1000]) == "+3.4", lr
    assert np.nanmax(np.abs(cell["rank"])) <= 1.8 + 1e-9 and np.nanmax(cell["raw"]) < VMAX
    w, _ = ukuran(out); scale = TEXTWIDTH_PT / w; smallest = min(FS.values()) * scale
    print(f"{bhs}: 110 cells, kurtosis labels, and column order equal the published figure; printed height {cetak:.1f} pt "
          f"(target {TARGET}); width {w:.1f} pt, scale {scale:.3f}, smallest printed font {smallest:.2f} pt")
    assert smallest >= MIN_PT - 1e-9, f"smallest printed font {smallest:.2f} pt < {MIN_PT}"
