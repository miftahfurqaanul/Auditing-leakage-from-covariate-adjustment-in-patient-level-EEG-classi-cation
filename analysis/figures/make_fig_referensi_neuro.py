#!/usr/bin/env python3
"""Figure 4 of the Neuroscience Informatics version (redrawn 2026-12-15; previous version 2026-12-13).

Same data, series, and horizontal offsets as ijmi-eeg/figures_en/make_fig_referensi_jbi.py (= repo
analysis/figures/make_fig_referensi_jbi.py, SHA-256 prefix 07833434079a); only the presentation changes, in line with Figs. 1-3:
  - white background without grid lines; the paired-rule zones on the y axis are lightly tinted as in Fig. 3 (<= 1 pp white,
    1-3 pp light grey, > 3 pp pale vermilion), with dotted lines at 1 and 3 pp and a thin line at 0;
  - the label-covariate association s is ordered, so its series use an ordered blue ramp and distinct markers
    (s = 0 open circle, s = 0.5 sky-blue diamond, s = 1 filled blue circle #0072B2 with the heaviest line), readable without colour;
  - the all-patient series is a grey square with a dashed line, so it stands apart from the blue series of s;
  - values at s = 1 in bold black (no coloured text); bold panel titles with the design described below them;
  - top and right spines removed; Liberation Sans embedded as TrueType; drawn at the printed width (384 pt), smallest text 7 pt;
  - the printed height equals that of the 2026-12-13 figure (294.2 pt), so the page flow is unchanged.
Offsets (unchanged): the s = 0 series is drawn at 0.93 x and the all-patient series at 1.08 x the reference size on the log
axis, so that error bars do not overlap.
Two language versions: English (main text) and Indonesian (translation in naskah_id), same points.
Input data are read only from ijmi-eeg/analisis_tambahan/hasil55/ringkas_sel.csv (identical to repo analysis/hasil55/ringkas_sel.csv).
Checks: 30 control-referenced points and 10 all-patient points; every control-referenced mean equals its cell in Table S2.13
(sumber/bagian/S2_putaran55.tex) and every all-patient mean its entry in the last column; the value labels equal those of the
published JBI figure (read with pdftotext).
Usage: <python with matplotlib 3.11 + pandas> alat/buat_gambar4_neuro.py [output_en.pdf] [output_id.pdf] [published_figure.pdf]
"""
import os, re, sys, subprocess
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.transforms as mtrans

IJ = "/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg"          # read only
N = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = {"en": sys.argv[1] if len(sys.argv) > 1 else os.path.join(N, "sumber", "figures_en", "hasil_referensi_kontrol_jbi.pdf"),
       "id": sys.argv[2] if len(sys.argv) > 2 else os.path.join(N, "naskah_id", "figures_id", "hasil_referensi_kontrol_jbi.pdf")}
OLD = sys.argv[3] if len(sys.argv) > 3 else os.path.join(IJ, "figures_en", "hasil_referensi_kontrol_jbi.pdf")   # published JBI figure
TEXTWIDTH_PT = 384.0; MIN_PT = 7.0; TARGET = 294.2                    # printed height (pt) of the 2026-12-13 figure

S = pd.read_csv(os.path.join(IJ, "analisis_tambahan", "hasil55", "ringkas_sel.csv")); NR = sorted(S.nref.unique())
GESER = {0.0: 0.93, 0.5: 1.0, 1.0: 1.0}; GESER_AP = 1.08            # as in the JBI figure; x values stay the reference sizes

T = {
    "en": dict(a=("(a) Sparse design", "about 6% of controls in the\nearliest era (as in TUEP)"),
               b=("(b) Mirror design", "same association, sparse era\ncell among the cases"),
               y="Leak: AUC with − without adjustment (pp)", x="Training controls in the reference (per fold)",
               cr="control-referenced, s = {}", ap="all-patient, s = 1",
               z=("no evidence (≤ 1 pp)", "uncertain (1–3 pp)", "leakage (> 3 pp)")),
    "id": dict(a=("(a) Desain jarang", "sekitar 6% kontrol pada era\npaling awal (seperti TUEP)"),
               b=("(b) Desain cermin", "asosiasi sama, sel era yang\njarang pada kelompok kasus"),
               y="Kebocoran: AUC dengan − tanpa penyesuaian (pp)", x="Kontrol latih dalam acuan (per lipatan)",
               cr="berbasis kontrol, s = {}", ap="semua pasien, s = 1",
               z=("tidak ada bukti (≤ 1 pp)", "tidak pasti (1–3 pp)", "kebocoran (> 3 pp)")),
}
GAYA = {0.0: dict(marker="o", mfc="white", mec="#5b9bd0", c="#8fbde3", ms=4.0, lw=1.1),
        0.5: dict(marker="D", mfc="#56B4E9", mec="#2b7fae", c="#56B4E9", ms=3.6, lw=1.3),
        1.0: dict(marker="o", mfc="#0072B2", mec="#0072B2", c="#0072B2", ms=4.6, lw=1.6)}
GAYA_AP = dict(marker="s", mfc="#8c8c8c", mec="#4d4d4d", c="#6e6e6e", ms=3.6, lw=1.0)
ZONA = ("white", "#f3f3f3", "#f9dfcd")                                  # grey levels 255 / 243 / 229
FS = dict(tick=7.2, xlab=7.2, ylab=7.2, title=7.6, sub=7.2, val=7.2, leg=7.0)
plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def ukuran(pdf):
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout)
    return float(m.group(1)), float(m.group(2))


def gambar(bhs, tinggi, out):
    t = T[bhs]; drawn, ap, labels = [], [], []
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH_PT / 72, tinggi), sharey=True,
                            gridspec_kw=dict(wspace=0.10, left=0.11, right=0.985, top=0.86, bottom=0.30))
    for ax, d, (judul, ket) in zip(axs, ("jarang", "cermin"), (t["a"], t["b"])):
        ax.axhspan(-5, 1, color=ZONA[0], zorder=0, lw=0); ax.axhspan(1, 3, color=ZONA[1], zorder=0, lw=0); ax.axhspan(3, 12, color=ZONA[2], zorder=0, lw=0)
        for yb in (1, 3): ax.axhline(yb, color="#9a9a9a", lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
        ax.axhline(0, color="#1a1a1a", lw=0.5, zorder=1)
        for s in (0.0, 0.5, 1.0):
            g = S[(S.design == d) & (S.s == s)].sort_values("nref"); m = GAYA[s]
            ax.errorbar(g.nref * GESER[s], g.leak_CR, yerr=g.leak_CR_ci, color=m["c"], lw=m["lw"], marker=m["marker"], ms=m["ms"],
                        mfc=m["mfc"], mec=m["mec"], mew=0.8, elinewidth=1.0, capsize=0, label=t["cr"].format(f"{s:g}"), zorder=3 + s)
            drawn += [(d, s, n, v) for n, v in zip(g.nref, g.leak_CR)]
            if s == 1.0:
                for xx, yy, ci in zip(g.nref, g.leak_CR, g.leak_CR_ci):
                    ax.text(xx, yy + ci + 0.3, f"+{yy:.1f}", ha="center", va="bottom", fontsize=FS["val"], fontweight="bold", color="black")
                    labels.append(f"+{yy:.1f}")
        g = S[(S.design == d) & (S.s == 1.0)].sort_values("nref"); m = GAYA_AP
        ax.errorbar(g.nref * GESER_AP, g.leak_AP, yerr=g.leak_AP_ci, color=m["c"], lw=m["lw"], ls=(0, (3, 1.6)), marker=m["marker"], ms=m["ms"],
                    mfc=m["mfc"], mec=m["mec"], mew=0.8, elinewidth=0.9, capsize=0, label=t["ap"], zorder=3.2)
        ap += [(d, n, v) for n, v in zip(g.nref, g.leak_AP)]
        ax.set_xscale("log"); ax.set_xticks(NR); ax.set_xticklabels([str(n) for n in NR]); ax.minorticks_off()
        ax.tick_params(labelsize=FS["tick"], pad=2)
        ax.text(0, 1, ket, transform=mtrans.offset_copy(ax.transAxes, fig=fig, y=4, units="points"), fontsize=FS["sub"], ha="left", va="bottom", linespacing=1.15)
        ax.text(0, 1, judul, transform=mtrans.offset_copy(ax.transAxes, fig=fig, y=25, units="points"), fontsize=FS["title"], fontweight="bold", ha="left", va="bottom")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_ylim(-2.9, 10.4); ax.set_xlim(14, 1500)
    axs[1].tick_params(axis="y", left=False); axs[1].spines["left"].set_visible(False)
    axs[0].set_yticks([-2, 0, 2, 4, 6, 8, 10]); axs[0].set_ylabel(t["y"], fontsize=FS["ylab"], labelpad=3)
    bawah = lambda dy: mtrans.offset_copy(mtrans.blended_transform_factory(fig.transFigure, axs[0].transAxes), fig=fig, y=-dy, units="points")
    fig.text((axs[0].get_position().x0 + axs[1].get_position().x1) / 2, 0, t["x"], transform=bawah(14), ha="center", va="top", fontsize=FS["xlab"])
    h, l = axs[0].get_legend_handles_labels()
    h = [x[0] if hasattr(x, "__getitem__") else x for x in h]          # marker + line only, no error-bar glyph
    l1 = fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.54, 0), bbox_transform=bawah(28), ncol=4, fontsize=FS["leg"], frameon=False,
                    handlelength=2.0, handletextpad=0.4, columnspacing=0.9, borderaxespad=0)
    hz = [Patch(facecolor=c, edgecolor="#9a9a9a", lw=0.5, label=z) for c, z in zip(ZONA, t["z"])]
    fig.legend(handles=hz, loc="upper center", bbox_to_anchor=(0.54, 0), bbox_transform=bawah(43), ncol=3, fontsize=FS["leg"], frameon=False,
               handlelength=1.2, handleheight=0.8, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
    fig.add_artist(l1)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None}); plt.close(fig)
    return drawn, ap, labels


def r1(x):
    v = f"{Decimal(repr(round(abs(float(x)), 10))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):.1f}"
    return "0.0" if v == "0.0" else (("−" if x < 0 else "+") + v)


tex = open(os.path.join(N, "sumber", "bagian", "S2_putaran55.tex"), encoding="utf8").read().replace("$-$", "−")
rows = {}
for ln in tex.split("\n"):
    m = re.match(r"(Sparse|Mirror) & ([\d.]+) & (.+?) \\\\", ln)
    if m:
        c = [x.strip() for x in m.group(3).split("&")]
        rows[(m.group(1), float(m.group(2)))] = ([re.match(r"([+−]?\d+\.\d)", x).group(1) for x in c[:5]], [x.strip() for x in c[5].split("/")])
assert len(rows) == 6, rows
nm = {"jarang": "Sparse", "cermin": "Mirror"}
norm = lambda s_: "0.0" if s_.lstrip("+−") == "0.0" else (s_ if s_[0] in "+−" else "+" + s_)
oldlab = Counter(re.findall(r"\+\d+\.\d", subprocess.run(["pdftotext", "-raw", OLD, "-"], capture_output=True, text=True).stdout))
for bhs in ("en", "id"):
    out = OUT[bhs]; os.makedirs(os.path.dirname(out), exist_ok=True); h = 4.0
    for _ in range(8):                                                          # match the printed height
        drawn, ap, labels = gambar(bhs, h, out); w_, h_ = ukuran(out); cetak = h_ * TEXTWIDTH_PT / w_
        if abs(cetak - TARGET) <= 1.0: break
        h *= TARGET / cetak
    assert abs(cetak - TARGET) <= 1.0, (cetak, TARGET)
    # ---- checks
    assert len(drawn) == 30 and len(ap) == 10, (len(drawn), len(ap))
    for d, s, n, v in drawn:
        assert norm(r1(v)) == norm(rows[(nm[d], s)][0][NR.index(n)]), (d, s, n, r1(v))
    for d, n, v in ap:
        assert norm(r1(v)) == norm(rows[(nm[d], 1.0)][1][NR.index(n)]), (d, n, r1(v))
    assert Counter(labels) == oldlab, (labels, oldlab)
    w, _ = ukuran(out); scale = TEXTWIDTH_PT / w; smallest = min(FS.values()) * scale
    print(f"{bhs}: 30 + 10 points equal Table S2.13, 10 value labels equal the published figure; printed height {cetak:.1f} pt "
          f"(target {TARGET}); width {w:.1f} pt, scale {scale:.3f}, smallest printed font {smallest:.2f} pt")
    assert smallest >= MIN_PT - 1e-9, f"smallest printed font {smallest:.2f} pt < {MIN_PT}"
