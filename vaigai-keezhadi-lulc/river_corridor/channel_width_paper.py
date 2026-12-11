"""Paper version of the channel-width analysis: every trend comes from ONE sensor at a time, so no cross-sensor stitching is needed.
  python channel_width_paper.py --csv channel_width_grid.csv --out_dir outputs\\paper_figs
Series: Landsat 7 2000-2023, Landsat 8/9 2014-2025, Sentinel-2 2019-2025 (composites with < --min_scenes scenes dropped).
Width = bare active channel (sand + open water) in a 400 m corridor per ~5 km reach, valid_frac >= 0.8, sandy reaches only (Sentinel-2 mean width > --sandy_min m; --exclude lists reaches left out).
Robustness: Theil-Sen slope of the median series for every one of the 24 thresholds; share of reaches narrowing; Landsat vs Sentinel-2 rank correlation and width ratio.
"""
import argparse, os, re, io
import numpy as np, pandas as pd
from scipy.stats import theilslopes, kendalltau, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--out_dir", default=os.path.join("outputs", "paper_figs"))
ap.add_argument("--min_valid", type=float, default=0.8); ap.add_argument("--sandy_min", type=float, default=30); ap.add_argument("--exclude", type=int, nargs="*", default=[18])
ap.add_argument("--min_scenes", type=int, default=20); ap.add_argument("--main", default="c_r12_n24"); ap.add_argument("--dpi", type=int, default=600)
A = ap.parse_args(); os.makedirs(A.out_dir, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42})
d = pd.read_csv(A.csv); d = d[d.valid_frac >= A.min_valid]
combos = [c for c in d.columns if re.fullmatch(r"c_r\d+_n\d+", c)]
d = d[~((d.sensor == "S2") & (d.n_scenes < A.min_scenes))]
ref = d[d.sensor == "S2"].groupby("reach")["c_r14_n18"].mean()
sandy = [r for r in ref.index[ref > A.sandy_min] if r not in A.exclude]
out = io.StringIO()
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")
say(f"{len(sandy)} sandy reaches; excluded {A.exclude}; main threshold {A.main}")
SEN = {"L7": ("Landsat 7", 2000, 2023, "#238b45"), "OLI": ("Landsat 8/9", 2014, 2025, "#08519c"), "S2": ("Sentinel-2", 2019, 2025, "#d95f0e")}
def tr(s):
    return theilslopes(s.values, s.index.values.astype(float))[0], *kendalltau(s.index, s.values)
med, sens, rows = {}, {}, []
for k, (nm, y0, y1, col) in SEN.items():
    g = d[(d.sensor == k) & d.reach.isin(sandy) & d.year.between(y0, y1)]
    med[k] = g.groupby("year")[A.main].agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75)]); med[k].columns = ["med", "q1", "q3"]
    sl = []
    for c in combos:
        m = g.groupby("year")[c].median()
        if len(m) >= 6: sl.append((c, *tr(m)))
    sens[k] = pd.DataFrame(sl, columns=["combo", "slope", "tau", "p"])
    s, t, p = tr(med[k].med); neg = sig = n = 0
    for r, gg in g.groupby("reach"):
        x = gg.set_index("year")[A.main]
        if len(x) >= 6:
            n += 1; a, b, c_ = tr(x); neg += a < 0; sig += (a < 0) and (c_ < .05); rows.append(dict(sensor=k, reach=int(r), slope_m_per_yr=a, tau=b, p=c_, mean_width_m=x.mean()))
    f3, l3 = med[k].med.iloc[:3].mean(), med[k].med.iloc[-3:].mean(); S_ = sens[k]
    say(f"{nm} {med[k].index.min()}-{med[k].index.max()}: median-width slope {s:+.1f} m/yr (tau {t:+.2f}, p {p:.4f}); first 3 yr {f3:.0f} m -> last 3 yr {l3:.0f} m; reaches narrowing {neg}/{n} (p<0.05: {sig}); "
        f"over all {len(S_)} thresholds slope {S_.slope.min():+.1f}..{S_.slope.max():+.1f}, negative in {(S_.slope<0).sum()}, p<0.05 in {(S_.p<.05).sum()}")
pd.DataFrame(rows).to_csv(os.path.join(A.out_dir, "channel_width_reach_trends.csv"), index=False)
# Landsat vs Sentinel-2 agreement on the same reach-years
S2 = d[(d.sensor == "S2") & d.reach.isin(sandy)].set_index(["reach", "year"])["c_r14_n18"]
for k in ("OLI", "L7"):
    L = d[(d.sensor == k) & d.reach.isin(sandy)].set_index(["reach", "year"])[A.main]
    j = pd.concat([L.rename("l"), S2.rename("s")], axis=1).dropna(); j = j[j.s > 20]
    if len(j) > 8: say(f"{SEN[k][0]} vs Sentinel-2: {len(j)} reach-years, Spearman rho {spearmanr(j.l, j.s)[0]:.2f}, width ratio {j.l.sum() / j.s.sum():.2f} (absolute widths depend on the threshold; only the trend is used)")
open(os.path.join(A.out_dir, "channel_width_paper_numbers.txt"), "w").write(out.getvalue())
fig = plt.figure(figsize=(7.2, 5.6))
a = fig.add_axes([0.08, 0.57, 0.42, 0.34])
for k, (nm, y0, y1, col) in SEN.items():
    m = med[k]; a.fill_between(m.index, m.q1, m.q3, color=col, alpha=.14, lw=0); a.plot(m.index, m.med, "-o" if k != "S2" else "--s", color=col, ms=2.5, lw=1.2, label=nm)
a.set_ylim(bottom=0); a.set_xlabel("year", fontsize=7); a.set_ylabel("bare active channel width (m)", fontsize=7); a.tick_params(labelsize=6.5); a.legend(fontsize=5.8, frameon=False)
a.set_title("(a) Sandy reaches: median and 25–75 %, one sensor each", fontsize=7.2, fontweight="bold")
for sp in ("top", "right"): a.spines[sp].set_visible(False)
b = fig.add_axes([0.60, 0.57, 0.37, 0.34])
for i, (k, (nm, y0, y1, col)) in enumerate(SEN.items()):
    s = sens[k]; b.scatter(np.full(len(s), i) + np.random.default_rng(0).uniform(-.18, .18, len(s)), s.slope, s=9, color=col, alpha=.7, lw=0); b.hlines(s.slope.median(), i - .3, i + .3, color="k", lw=1)
b.axhline(0, color="k", lw=.6, ls=":"); b.set_xticks(range(3)); b.set_xticklabels([SEN[k][0] for k in SEN], fontsize=6.3); b.set_ylabel("Theil–Sen slope (m/yr)", fontsize=7); b.tick_params(axis="y", labelsize=6.5)
b.set_title("(b) Slope for each of 24 thresholds", fontsize=7.2, fontweight="bold")
for sp in ("top", "right"): b.spines[sp].set_visible(False)
g7 = d[(d.sensor == "L7") & d.reach.isin(sandy) & d.year.between(2000, 2023)]
piv = g7.pivot_table(index="reach", columns="year", values=A.main)
c = fig.add_axes([0.08, 0.09, 0.50, 0.34]); im = c.imshow(piv.values, aspect="auto", cmap="YlGnBu", origin="upper", extent=(piv.columns.min() - .5, piv.columns.max() + .5, len(piv) - .5, -.5), vmax=np.nanpercentile(piv.values, 97))
c.set_yticks(range(len(piv))); c.set_yticklabels(piv.index.astype(int), fontsize=4.6); c.set_xlabel("year", fontsize=7); c.tick_params(axis="x", labelsize=6.5); c.set_title("(c) Landsat 7 width by sandy reach", fontsize=7.2, fontweight="bold")
cb = fig.colorbar(im, ax=c, fraction=.04, pad=.02); cb.ax.tick_params(labelsize=6); cb.set_label("m", fontsize=6.5)
e = fig.add_axes([0.80, 0.09, 0.17, 0.34]); t2 = pd.DataFrame(rows); t2 = t2[t2.sensor == "L7"].set_index("reach").reindex(piv.index)
colr = ["#b2182b" if (s < 0 and p < .05) else ("#2166ac" if (s > 0 and p < .05) else "#bbbbbb") for s, p in zip(t2.slope_m_per_yr, t2.p)]
e.barh(range(len(t2)), t2.slope_m_per_yr, color=colr); e.axvline(0, color="k", lw=.6); e.invert_yaxis(); e.set_yticks(range(len(t2))); e.set_yticklabels(t2.index.astype(int), fontsize=4.6); e.tick_params(axis="x", labelsize=6)
e.set_title("(d) L7 slope (m/yr)", fontsize=7.2, fontweight="bold")
fig.text(0.60, 0.01, "red: narrowing p<0.05, blue: widening p<0.05, grey: n.s.", fontsize=5.2, va="bottom")
fig.savefig(os.path.join(A.out_dir, "fig_channel_width_paper.png"), dpi=A.dpi, facecolor="white"); fig.savefig(os.path.join(A.out_dir, "fig_channel_width_paper.pdf"), facecolor="white")
print("saved fig_channel_width_paper.png/.pdf, channel_width_reach_trends.csv, channel_width_paper_numbers.txt")
