#!/usr/bin/env python3
"""Figure 3 of the Neuroscience Informatics version (redrawn 2026-12-15, labels revised the same day; previous version 2026-12-13).

Same 33 points (replicate means with Monte Carlo 95% CIs) as the 2026-12-13 figure: raw-feature points from
revisi_pakdwi/reviewer_20261106/plasmode_dispersi.json and analisis_tambahan/hasil53/bahan_naskah.json (Table S2.12), and
symlog, log, and rank-normal points of the random forest, XGBoost, and window-level LR from analisis_tambahan/hasil57/empat_sel.csv
(Table S2.15). Only the presentation changes:
  - white background without grid lines; the paired-rule zones are lightly tinted (<= 1 pp white, 1-3 pp light grey, > 3 pp
    pale vermilion; grey levels 255 / 243 / 229, so they stay distinct in greyscale), dotted lines at 1 and 3 pp, dashed line at 0;
  - feature transformations are coded by marker shape and Okabe-Ito colour (raw, that is, no transformation: blue circle,
    symlog: sky-blue diamond, log: bluish-green triangle, rank-normal: open circle) with one key below the panels, so the per-row
    transformation labels are no longer repeated; the temporal-view point (raw features with all-patient adjustment, V4) uses
    the raw marker, because every point of the figure is an adjustment fitted on all training patients;
  - row labels name the fitting level and the feature set (log power = spectral view or Emotiv subject-level log band power;
    band power = raw window band power), so "log" and "raw" are used only for transformations; Emotiv rows say "subjects";
  - the TUEP XGBoost label carries a dagger: its gamma = 0 check failed (7 of 10 cells, Supplement S2.3), see the caption;
  - classifier names centred on their row groups, groups separated by thin grey rules; values in a right-hand column, bold > 3 pp;
  - Liberation Sans (Arial/Helvetica metrics), embedded as TrueType; drawn at the printed width (384 pt), smallest text 7 pt;
  - the printed height equals that of the 2026-12-13 figure (293.0 pt), so the page flow is unchanged.
Two language versions: English (main text) and Indonesian (translation in naskah_id), same points.
Inputs are read only from ijmi-eeg. Checks: raw points are cells of Table S2.12 (sumber/bagian/supl/tabel_plasmode.tex), transformed
points equal Table S2.15 (sumber/bagian/S2_putaran57_60.tex), 33 points of which 18 from S2.15.
Usage: <python with matplotlib 3.11 + pandas> alat/buat_gambar3_neuro.py [output_en.pdf] [output_id.pdf]
"""
import os, json, re, sys, subprocess
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

IJ = "/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg"          # read only
N = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = {"en": sys.argv[1] if len(sys.argv) > 1 else os.path.join(N, "sumber", "figures_en", "hasil_plasmode_seragam.pdf"),
       "id": sys.argv[2] if len(sys.argv) > 2 else os.path.join(N, "naskah_id", "figures_id", "hasil_plasmode_seragam.pdf")}
TEXTWIDTH_PT = 384.0; MIN_PT = 7.0; TARGET = 293.0                    # printed height (pt) of the 2026-12-13 figure

R = json.load(open(os.path.join(IJ, "revisi_pakdwi/reviewer_20261106/plasmode_dispersi.json")))["rows"]
D = {(r["blok"], r["baris"]): r for r in R if "delta" in r}
for k, v in json.load(open(os.path.join(IJ, "analisis_tambahan/hasil53/bahan_naskah.json"), encoding="utf8"))["fig"].items():
    c, f, pipe = k.split("|"); D[({"tuep": "TUEP", "emotiv": "Emotiv"}[c] + " " + f, pipe)] = v
E = pd.read_csv(os.path.join(IJ, "analisis_tambahan/hasil57/empat_sel.csv")); E = E[E.gamma == 1.0].set_index(["fam", "cohort", "T"])


def r1(x):
    v = f"{Decimal(repr(round(abs(float(x)), 10))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):.1f}"
    return "0.0" if v == "0.0" else (("−" if x < 0 else "+") + v)


def murni(fam, cohort, t):
    r = E.loc[(fam, cohort, t)]; return dict(delta=float(r.adj_in_T), lo=float(r.adj_lo), hi=float(r.adj_hi), src="S2.15")


KEY = {"raw": "raw-pat", "symlog": "symlog-pat", "log": "log-pat", "rank": "rank-pat", "V4": "raw-V4"}
FAM57 = {"RF": "RF", "XGB": "XGB", "LRw": "LRw"}
PAN = [("tuep", [("TUEP RF", "RF", ["raw", "symlog", "log", "rank"]), ("TUEP XGB", "XGB", ["raw", "symlog", "log", "rank"]), ("TUEP Tang", "Tang", ["raw", "rank"]),
                 ("TUEP LR (I2)", "LR", ["raw", "rank"]), ("TUEP LRw", "LRw", ["raw", "symlog", "log", "rank"]), ("TUEP LRp", "LRp", ["raw"]), ("TUEP NM", "NM", ["V4"])]),
       ("emotiv", [("Emotiv RF", "RF", ["raw", "symlog", "log", "rank"]), ("Emotiv XGB", "XGB", ["raw", "symlog", "log", "rank"]), ("Emotiv LR", "LR", ["raw", "rank"]),
                   ("Emotiv LRw", "LRw", ["raw", "symlog", "log", "rank"]), ("Emotiv LRp", "LRp", ["raw"])])]

T = {
    "en": dict(raw="raw", symlog="symlog", log="log", rank="rank-normal",
               RF="Random forest", XGB="XGBoost", Tang="Bi-LSTM (Tang)", LR="LR (patients,\nlog power)", LRw="LR (windows,\nband power)",
               LRp="LR (patients,\nband power)", LR_e="LR (subjects,\nlog power)", LRp_e="LR (subjects,\nband power)", XGB_t="XGBoost†", NM="Temporal view", a="(a) TUEP", b="(b) Emotiv (independent cohort)",
               x="AUC with − without\nadjustment (pp)", z=("no evidence (≤ 1 pp)", "uncertain (1–3 pp)", "leakage (> 3 pp)")),
    "id": dict(raw="mentah", symlog="symlog", log="log", rank="peringkat-normal",
               RF="Random forest", XGB="XGBoost", Tang="Bi-LSTM (Tang)", LR="LR (pasien,\nlog daya)", LRw="LR (jendela,\ndaya pita)",
               LRp="LR (pasien,\ndaya pita)", LR_e="LR (subjek,\nlog daya)", LRp_e="LR (subjek,\ndaya pita)", XGB_t="XGBoost†", NM="Pandangan temporal", a="(a) TUEP", b="(b) Emotiv (kohort independen)",
               x="AUC dengan − tanpa\npenyesuaian (pp)", z=("tidak ada bukti (≤ 1 pp)", "tidak pasti (1–3 pp)", "kebocoran (> 3 pp)")),
}
MK = {"raw": dict(marker="o", mfc="#0072B2", mec="#0072B2", c="#0072B2", ms=4.4),
      "symlog": dict(marker="D", mfc="#56B4E9", mec="#2b7fae", c="#56B4E9", ms=3.6),
      "log": dict(marker="^", mfc="#009E73", mec="#006b4e", c="#009E73", ms=4.2),
      "rank": dict(marker="o", mfc="white", mec="#1a1a1a", c="#1a1a1a", ms=4.2)}
MK["V4"] = MK["raw"]                                                    # temporal view: raw features, all-patient adjustment
ZONA = ("white", "#f3f3f3", "#f9dfcd")                                  # <= 1 pp, 1-3 pp, > 3 pp (vermilion #D55E00 tint)
FS = dict(grp=7.2, val=7.0, xlab=7.2, title=7.8, xt=7.0, leg=7.0)
plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5})


def ukuran(pdf):
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout)
    return float(m.group(1)), float(m.group(2))


def gambar(bhs, tinggi, out):
    t = T[bhs]; plotted = []
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH_PT / 72, tinggi), gridspec_kw=dict(wspace=1.02, left=0.215, right=0.935, top=0.95, bottom=0.205))
    ymin = 0
    for ax, (cohort, groups), title in zip(axs, PAN, (t["a"], t["b"])):
        y = 0; first = True
        for blk, fam, trs in groups:
            if not first: ax.axhline(y + 0.55, color="#c8c8c8", lw=0.5, zorder=1)
            first = False; ys = []
            for tr in trs:
                r = murni(FAM57[fam], cohort, tr) if (fam in FAM57 and tr in ("symlog", "log", "rank")) else dict(D[(blk, KEY[tr])], src="S2.12")
                plotted.append((blk, tr, r["src"], r1(r["delta"])))
                m = MK[tr]
                ax.errorbar(r["delta"], y, xerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]], fmt=m["marker"], ms=m["ms"], mfc=m["mfc"],
                            mec=m["mec"], mew=0.7, color=m["c"], elinewidth=1.0, capsize=0, zorder=3)
                ax.text(1.04, y, r1(r["delta"]), transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=FS["val"],
                        fontweight="bold" if r["delta"] > 3 else "normal", color="black")
                ys.append(y); y -= 0.62
            lab = {("tuep", "XGB"): "XGB_t", ("emotiv", "LR"): "LR_e", ("emotiv", "LRp"): "LRp_e"}.get((cohort, fam), fam)
            ax.text(-0.05, (ys[0] + ys[-1]) / 2, t[lab], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FS["grp"], multialignment="right", linespacing=1.0,
                    fontstyle="italic" if (bhs == "id" and fam == "RF") else "normal")   # foreign term in italics, as in the Indonesian text
            y -= 0.48
        ymin = min(ymin, y + 0.62)
        ax.axvspan(-4, 1, color=ZONA[0], zorder=0); ax.axvspan(1, 3, color=ZONA[1], zorder=0, lw=0); ax.axvspan(3, 17, color=ZONA[2], zorder=0, lw=0)
        for xb in (1, 3): ax.axvline(xb, color="#9a9a9a", lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
        ax.axvline(0, color="#1a1a1a", lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax.set_yticks([]); ax.set_xlim(-4, 17); ax.set_xticks([0, 5, 10, 15]); ax.tick_params(axis="x", labelsize=FS["xt"], pad=2)
        ax.set_xlabel(t["x"], fontsize=FS["xlab"], labelpad=3)
        ax.set_title(title, fontsize=FS["title"], fontweight="bold", loc="left", x=-0.86, pad=6)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    for ax in axs: ax.set_ylim(ymin - 0.2, 0.55)
    h1 = [Line2D([], [], ls="none", marker=MK[k]["marker"], ms=MK[k]["ms"] + 0.4, mfc=MK[k]["mfc"], mec=MK[k]["mec"], mew=0.7, label=t[k])
          for k in ("raw", "symlog", "log", "rank")]
    h2 = [Patch(facecolor=c, edgecolor="#9a9a9a", lw=0.5, label=l) for c, l in zip(ZONA, t["z"])]
    l1 = fig.legend(handles=h1, loc="lower center", bbox_to_anchor=(0.5, 0.038), ncol=4, fontsize=FS["leg"], frameon=False,
                    handlelength=1.0, handletextpad=0.35, columnspacing=0.9, borderaxespad=0)
    fig.legend(handles=h2, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3, fontsize=FS["leg"], frameon=False,
               handlelength=1.2, handleheight=0.8, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
    fig.add_artist(l1)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None}); plt.close(fig)
    return plotted


S = os.path.join(N, "sumber", "bagian")
tab12 = open(os.path.join(S, "supl", "tabel_plasmode.tex"), encoding="utf8").read().replace("$-$", "−").replace("$+$", "+")
cells12 = re.findall(r"([+−]\d+\.\d); (?:leakage|uncertain|no evidence)", tab12)
s15 = open(os.path.join(S, "S2_putaran57_60.tex"), encoding="utf8").read().replace("$-$", "−")
rows15 = {}
for ln in s15.split("\n"):
    m = re.match(r"(Random forest|XGBoost|Window-level LR) & (TUEP|Emotiv) & (symlog|log|rank-normal) & [^&]+& [^&]+& [^&]+& [^&]+& ([+−]?\d+\.\d) \[", ln)
    if m: rows15[(m.group(1), m.group(2), m.group(3))] = m.group(4) if m.group(4)[0] in "+−" else "+" + m.group(4)
nm = {"RF": "Random forest", "XGB": "XGBoost", "LRw": "Window-level LR"}; tn = {"symlog": "symlog", "log": "log", "rank": "rank-normal"}
for bhs in ("en", "id"):
    out = OUT[bhs]; os.makedirs(os.path.dirname(out), exist_ok=True); h = 4.1
    for _ in range(8):                                                          # match the printed height
        plotted = gambar(bhs, h, out); w_, h_ = ukuran(out); cetak = h_ * TEXTWIDTH_PT / w_
        if abs(cetak - TARGET) <= 1.0: break
        h *= TARGET / cetak
    assert abs(cetak - TARGET) <= 1.0, (cetak, TARGET)
    # ---- checks
    raw_vals = [v for blk, tr, src, v in plotted if src == "S2.12"]
    assert not (Counter(raw_vals) - Counter(cells12)), Counter(raw_vals) - Counter(cells12)
    n15 = 0
    for blk, tr, src, v in plotted:
        if src != "S2.15": continue
        coh, fam = blk.split(" "); want = rows15[(nm[fam], coh, tn[tr])]; want = "+0.0" if want in ("0.0", "+0.0") else want
        got = "+0.0" if v in ("0.0", "+0.0", "−0.0") else v
        assert got == want, (blk, tr, got, want); n15 += 1
    assert len(plotted) == 33 and n15 == 18, (len(plotted), n15)
    w, _ = ukuran(out); scale = TEXTWIDTH_PT / w; smallest = min(FS.values()) * scale
    print(f"{bhs}: 33 points (15 = Table S2.12, 18 = Table S2.15); printed height {cetak:.1f} pt (target {TARGET}); "
          f"width {w:.1f} pt, scale {scale:.3f}, smallest printed font {smallest:.2f} pt")
    assert smallest >= MIN_PT - 1e-9, f"smallest printed font {smallest:.2f} pt < {MIN_PT}"
