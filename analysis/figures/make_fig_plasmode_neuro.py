#!/usr/bin/env python3
"""Figure 3 of the Neuroscience Informatics version (2026-12-13, minor items 1 and 3 of the chief-editor review).

Same data, points, colours, and checks as ijmi-eeg/figures_en/make_fig_plasmode_seragam.py (= repo
analysis/figures/make_fig_plasmode_seragam.py); only the presentation changes:
  - the group label "NormMamba (NM)" (an internal code never defined in the main text) becomes "Temporal view",
    the name the main text uses for this view (Methods 3.2);
  - the figure is drawn at the printed width (\\textwidth = 384 pt, elsarticle 1p), so every text element keeps
    at least 7 pt after LaTeX places it (the old figure was 529 pt wide and was shrunk to 73%, about 5 pt text);
  - fonts are embedded as TrueType (pdf.fonttype 42) instead of Type 3.
Input data are read only (never written) from the ijmi-eeg analysis folders; the point values are checked against
the tables of the NI supplement (Table S2.12 = sumber/bagian/supl/tabel_plasmode.tex, Table S2.15 =
sumber/bagian/S2_putaran57_60.tex), rounded half up, 33 points in total.
Usage: <python with matplotlib 3.11 + pandas> alat/buat_gambar3_neuro.py   -> sumber/figures_en/hasil_plasmode_seragam.pdf
"""
import os, json, re, sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

IJ = "/home/miftah_f/RTX-5090/ijmi-eeg-antigravity/ijmi-eeg"          # read only
N = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(N, "sumber", "figures_en", "hasil_plasmode_seragam.pdf")
TEXTWIDTH_PT = 384.0; MIN_PT = 7.0

R = json.load(open(os.path.join(IJ, "revisi_pakdwi/reviewer_20261106/plasmode_dispersi.json")))["rows"]
D = {(r["blok"], r["baris"]): r for r in R if "delta" in r}
for k, v in json.load(open(os.path.join(IJ, "analisis_tambahan/hasil53/bahan_naskah.json"), encoding="utf8"))["fig"].items():
    c, f, pipe = k.split("|"); D[({"tuep": "TUEP", "emotiv": "Emotiv"}[c] + " " + f, pipe)] = v
E = pd.read_csv(os.path.join(IJ, "analisis_tambahan/hasil57/empat_sel.csv")); E = E[E.gamma == 1.0].set_index(["fam", "cohort", "T"])


def r1(x):
    v = f"{Decimal(repr(round(abs(float(x)), 10))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):.1f}"
    return "0.0" if v == "0.0" else (("−" if x < 0 else "+") + v)


def murni(fam, cohort, t):          # uniform estimand of round 57 (Table S2.15)
    r = E.loc[(fam, cohort, t)]; return dict(delta=float(r.adj_in_T), lo=float(r.adj_lo), hi=float(r.adj_hi), src="S2.15")


T = dict(raw="raw", symlog="symlog", log="log", rank="rank-normal", V4="all-patient adj.", RF="Random forest", XGB="XGBoost", Tang="Bi-LSTM (Tang)",
         LR="LR (patients, log)", LRw="LR (windows, raw)", LRp="LR (patients, raw)", NM="Temporal view", a="(a) TUEP", b="(b) Emotiv (independent cohort)",
         x="AUC with − without\nadjustment (pp), γ = 1", z=("≤ 1 pp: “no evidence” zone", "1–3 pp: “uncertain”", "> 3 pp: “leakage”"))
COL = {"raw": "#7f5f8c", "symlog": "#b5892f", "log": "#3f6e4f", "rank": "#4f8584", "V4": "#6e695e"}
KEY = {"raw": "raw-pat", "symlog": "symlog-pat", "log": "log-pat", "rank": "rank-pat", "V4": "raw-V4"}
FAM57 = {"RF": "RF", "XGB": "XGB", "LRw": "LRw"}
PAN = [(T["a"], "tuep", [("TUEP RF", "RF", ["raw", "symlog", "log", "rank"]), ("TUEP XGB", "XGB", ["raw", "symlog", "log", "rank"]), ("TUEP Tang", "Tang", ["raw", "rank"]),
                         ("TUEP LR (I2)", "LR", ["raw", "rank"]), ("TUEP LRw", "LRw", ["raw", "symlog", "log", "rank"]), ("TUEP LRp", "LRp", ["raw"]), ("TUEP NM", "NM", ["V4"])]),
       (T["b"], "emotiv", [("Emotiv RF", "RF", ["raw", "symlog", "log", "rank"]), ("Emotiv XGB", "XGB", ["raw", "symlog", "log", "rank"]), ("Emotiv LR", "LR", ["raw", "rank"]),
                           ("Emotiv LRw", "LRw", ["raw", "symlog", "log", "rank"]), ("Emotiv LRp", "LRp", ["raw"])])]

FS = dict(head=7.6, tick=7.4, val=7.4, xlab=7.6, title=8.2, xt=7.4, leg=7.6)   # sizes in the saved PDF; checked against the printed width below
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
plotted = []; ymins = []
fig, axs = plt.subplots(1, 2, figsize=(4.5, 4.25), gridspec_kw=dict(wspace=1.5))
for ax, (title, cohort, groups) in zip(axs, PAN):
    y = 0; ticks, labs, heads = [], [], []
    for blk, fam, trs in groups:
        heads.append((y - 0.15, T[fam])); y -= 0.85
        for tr in trs:
            r = murni(FAM57[fam], cohort, tr) if (fam in FAM57 and tr in ("symlog", "log", "rank")) else dict(D[(blk, KEY[tr])], src="S2.12")
            plotted.append((blk, tr, r["src"], r1(r["delta"])))
            ax.errorbar(r["delta"], y, xerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]], fmt="o", ms=4.6, color=COL[tr], alpha=1.0, mec="#1a1a1a", mew=0.5, elinewidth=1.4, capsize=1.8, zorder=3)
            ax.text(1.03, y, r1(r["delta"]), transform=ax.get_yaxis_transform(), va="center", fontsize=FS["val"], fontweight="bold" if r["delta"] > 3 else "normal", color="#111111")
            ticks.append(y); labs.append(T[tr]); y -= 0.75
        y -= 0.25
    ax.axvspan(-4, 1, color="#d3e5d9", zorder=0); ax.axvspan(1, 3, color="#f0dcb4", zorder=0); ax.axvspan(3, 17, color="#e2cfe8", zorder=0)
    for xb in (1, 3): ax.axvline(xb, color="#777777", lw=0.6, ls=":", zorder=1)
    ax.axvline(0, color="k", lw=0.6, ls="--")
    for yy, h in heads: ax.text(-0.03, yy, h, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FS["head"], fontweight="bold")
    ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=FS["tick"]); ymins.append(y + 0.3); ax.set_xlim(-4, 17); ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel(T["x"], fontsize=FS["xlab"]); ax.set_title(title, fontsize=FS["title"], loc="left"); ax.tick_params(axis="x", labelsize=FS["xt"])
    ax.tick_params(axis="y", length=2)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
for ax in axs: ax.set_ylim(min(ymins), 0.35)
fig.legend(handles=[Patch(facecolor=c, edgecolor="#777777", label=l) for c, l in zip(("#d3e5d9", "#f0dcb4", "#e2cfe8"), T["z"])],
           loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=FS["leg"], frameon=False, handlelength=1.4, columnspacing=1.0)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None}); plt.close(fig)

# ---- checks: raw points = cells of Table S2.12; transformed points = cells of Table S2.15; 33 points
S = os.path.join(N, "sumber", "bagian")
tab12 = open(os.path.join(S, "supl", "tabel_plasmode.tex"), encoding="utf8").read().replace("$-$", "−").replace("$+$", "+")
cells12 = re.findall(r"([+−]\d+\.\d); (?:leakage|uncertain|no evidence)", tab12)
s15 = open(os.path.join(S, "S2_putaran57_60.tex"), encoding="utf8").read().replace("$-$", "−")
rows15 = {}
for ln in s15.split("\n"):
    m = re.match(r"(Random forest|XGBoost|Window-level LR) & (TUEP|Emotiv) & (symlog|log|rank-normal) & [^&]+& [^&]+& [^&]+& [^&]+& ([+−]?\d+\.\d) \[", ln)
    if m: rows15[(m.group(1), m.group(2), m.group(3))] = m.group(4) if m.group(4)[0] in "+−" else "+" + m.group(4)
nm = {"RF": "Random forest", "XGB": "XGBoost", "LRw": "Window-level LR"}; tn = {"symlog": "symlog", "log": "log", "rank": "rank-normal"}
raw_vals = [v for blk, tr, src, v in plotted if src == "S2.12"]
assert not (Counter(raw_vals) - Counter(cells12)), Counter(raw_vals) - Counter(cells12)
n15 = 0
for blk, tr, src, v in plotted:
    if src != "S2.15": continue
    coh, fam = blk.split(" "); want = rows15[(nm[fam], coh, tn[tr])]; want = "+0.0" if want in ("0.0", "+0.0") else want
    got = "+0.0" if v in ("0.0", "+0.0", "−0.0") else v
    assert got == want, (blk, tr, got, want); n15 += 1
assert len(plotted) == 33 and n15 == 18, (len(plotted), n15)
# ---- printed size: LaTeX scales the PDF to \textwidth; the smallest font must stay >= 7 pt
import subprocess
w = float(re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", OUT], capture_output=True, text=True).stdout).group(1))
scale = TEXTWIDTH_PT / w; smallest = min(FS.values()) * scale
print(f"ok: {len(plotted)} points ({len(raw_vals)} from S2.12, {n15} from S2.15) match the tables; width {w:.1f} pt, "
      f"scale {scale:.3f}, smallest printed font {smallest:.2f} pt")
assert smallest >= MIN_PT, f"smallest printed font {smallest:.2f} pt < {MIN_PT}"
for blk, tr, src, v in plotted: print("  ", blk, tr, src, v)
