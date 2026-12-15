#!/usr/bin/env python3
"""Figure 4 of the Neuroscience Informatics version (2026-12-13, start-to-end check, item 5: printed text below 7 pt).

Same data, series, colours, horizontal offsets, and value labels as ijmi-eeg/figures_en/make_fig_referensi_jbi.py
(= repo analysis/figures/make_fig_referensi_jbi.py, SHA-256 prefix 07833434079a); only the presentation changes:
  - the figure is drawn at the printed width (\\textwidth = 384 pt, elsarticle 1p), so every text element keeps
    at least 7 pt after LaTeX places it (the old figure was 474 pt wide and was shrunk to 81%, legend about 6.0 pt);
  - one shared x-axis label; the legend has two columns; fonts are embedded as TrueType (pdf.fonttype 42).
Offsets (unchanged): the s = 0 series is drawn at 0.93 x and the all-patient series at 1.08 x the reference size on
the log axis, so that error bars do not overlap; the caption states this.
Input data are read only (never written) from ijmi-eeg/analisis_tambahan/hasil55/ringkas_sel.csv (identical to repo
analysis/hasil55/ringkas_sel.csv). Checks: 30 control-referenced points and 10 all-patient points; every
control-referenced mean equals its cell in Table S2.13 (sumber/bagian/S2_putaran55.tex) and every all-patient mean its
entry in the last column; the value labels equal those of the published figure (read with pdftotext).
Usage: <python with matplotlib 3.11 + pandas> alat/buat_gambar4_neuro.py [output.pdf] [old_figure.pdf]
"""
import os, re, sys, subprocess
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

IJ = "/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg"          # read only
N = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(N, "sumber", "figures_en", "hasil_referensi_kontrol_jbi.pdf")
OLD = sys.argv[2] if len(sys.argv) > 2 else os.path.join(IJ, "figures_en", "hasil_referensi_kontrol_jbi.pdf")   # published JBI figure
TEXTWIDTH_PT = 384.0; MIN_PT = 7.0

S = pd.read_csv(os.path.join(IJ, "analisis_tambahan", "hasil55", "ringkas_sel.csv"))
WARNA = {0.0: "#4f8584", 0.5: "#b5892f", 1.0: "#7f5f8c"}; NR = sorted(S.nref.unique())
GESER = {0.0: 0.93, 0.5: 1.0, 1.0: 1.0}                                 # as in the JBI figure; x values stay the reference sizes
FS = dict(tick=7.4, xlab=7.4, ylab=7.4, title=7.4, val=7.2, leg=7.2)  # sizes in the saved PDF
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(5.5, 3.15), sharey=True, gridspec_kw=dict(wspace=0.07)); drawn, ap, labels = [], [], []
for ax, (d, judul) in zip(axs, (("jarang", "(a) Sparse design: about 6% of controls\nin the earliest era (as in TUEP)"),
                                ("cermin", "(b) Mirror design: same association,\nsparse era cell among the cases"))):
    ax.axhspan(-1, 1, color="#d3e5d9", zorder=0); ax.axhline(3, color="#555555", lw=1.0, ls=":", zorder=1); ax.axhline(0, color="#999999", lw=0.6, zorder=1)
    for s in (0.0, 0.5, 1.0):
        g = S[(S.design == d) & (S.s == s)].sort_values("nref")
        ax.errorbar(g.nref * GESER[s], g.leak_CR, yerr=g.leak_CR_ci, color=WARNA[s], mec="#1a1a1a", mew=0.5, marker="o", ms=4.6, lw=1.5, capsize=2.0,
                    label=f"control-referenced, s = {s:g}", zorder=3)
        drawn += [(d, s, n, v) for n, v in zip(g.nref, g.leak_CR)]
        if s == 1.0:
            for xx, yy, ci in zip(g.nref, g.leak_CR, g.leak_CR_ci):
                ax.text(xx, yy + ci + 0.25, f"+{yy:.1f}", ha="center", va="bottom", fontsize=FS["val"], fontweight="bold", color=WARNA[s]); labels.append(f"+{yy:.1f}")
    g = S[(S.design == d) & (S.s == 1.0)].sort_values("nref")
    ax.errorbar(g.nref * 1.08, g.leak_AP, yerr=g.leak_AP_ci, color="#1a1a1a", marker="s", ms=3.6, lw=1.0, ls="--", capsize=1.8, label="all-patient, s = 1", zorder=4)
    ap += [(d, n, v) for n, v in zip(g.nref, g.leak_AP)]
    ax.set_xscale("log"); ax.set_xticks(NR); ax.set_xticklabels([str(n) for n in NR], fontsize=FS["tick"]); ax.minorticks_off()
    ax.set_title(judul, fontsize=FS["title"], loc="left")
    ax.tick_params(labelsize=FS["tick"], length=2.5)
axs[0].set_ylabel("Leak: AUC with − without adjustment (pp)", fontsize=FS["ylab"])
fig.supxlabel("Training controls in the reference (per fold)", fontsize=FS["xlab"], y=-0.01)   # one shared label: the two panel labels collided
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.035), ncol=2, fontsize=FS["leg"], frameon=False, handlelength=2.2, columnspacing=1.6)
for ax in axs: ax.set_ylim(-2.9, 10.4); ax.set_xlim(14, 1500)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None}); plt.close(fig)


# ---- checks
def r1(x):
    v = f"{Decimal(repr(round(abs(float(x)), 10))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):.1f}"
    return "0.0" if v == "0.0" else (("−" if x < 0 else "+") + v)


assert len(drawn) == 30 and len(ap) == 10, (len(drawn), len(ap))
tex = open(os.path.join(N, "sumber", "bagian", "S2_putaran55.tex"), encoding="utf8").read().replace("$-$", "−")
rows = {}
for ln in tex.split("\n"):
    m = re.match(r"(Sparse|Mirror) & ([\d.]+) & (.+?) \\\\", ln)
    if m:
        c = [x.strip() for x in m.group(3).split("&")]
        rows[(m.group(1), float(m.group(2)))] = ([re.match(r"([+−]?\d+\.\d)", x).group(1) for x in c[:5]], [x.strip() for x in c[5].split("/")])
assert len(rows) == 6, rows
nm = {"jarang": "Sparse", "cermin": "Mirror"}
norm = lambda t: "0.0" if t.lstrip("+−") == "0.0" else (t if t[0] in "+−" else "+" + t)
for d, s, n, v in drawn:
    assert norm(r1(v)) == norm(rows[(nm[d], s)][0][NR.index(n)]), (d, s, n, r1(v), rows[(nm[d], s)][0])
for d, n, v in ap:
    assert norm(r1(v)) == norm(rows[(nm[d], 1.0)][1][NR.index(n)]), (d, n, r1(v), rows[(nm[d], 1.0)][1])
old = subprocess.run(["pdftotext", "-raw", OLD, "-"], capture_output=True, text=True).stdout
assert Counter(labels) == Counter(re.findall(r"\+\d+\.\d", old)), (labels, re.findall(r"\+\d+\.\d", old))
w = float(re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", OUT], capture_output=True, text=True).stdout).group(1))
scale = TEXTWIDTH_PT / w; smallest = min(FS.values()) * scale
print(f"ok: 30 + 10 points equal Table S2.13, 10 value labels equal the published figure; width {w:.1f} pt, scale {scale:.3f}, "
      f"smallest printed font {smallest:.2f} pt")
assert smallest >= MIN_PT, f"smallest printed font {smallest:.2f} pt < {MIN_PT}"
