"""Channel-width time series from the Earth Engine CSV.
  python plot_channel_width.py --csv channel_width.csv --out_dir outputs\\paper_figs
Keeps reach-years with valid_frac >= --min_valid.  For every reach and for the median over reaches: Theil-Sen slope (m per year), Kendall tau and p-value.
Figure: (a) median width with the 25-75 % range over reaches (Landsat) and the Sentinel-2 check, (b) reach x year map of the width, (c) slope per reach.
Reading it: width = active channel (sand + water), so it changes with flow, bed vegetation and the sensor.  Only a trend that is significant, consistent between
reaches and visible in both sensors where they overlap should be called a change of the river.
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import theilslopes, kendalltau
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--out_dir", default=os.path.join("outputs", "paper_figs")); ap.add_argument("--min_valid", type=float, default=0.8)
ap.add_argument("--dpi", type=int, default=600)
A = ap.parse_args(); os.makedirs(A.out_dir, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42})
d = pd.read_csv(A.csv); d = d[(d.valid_frac >= A.min_valid) & d.width_m.notna()]
L = d[d.sensor == "Landsat"]; S = d[d.sensor == "Sentinel-2"]
med = L.groupby("year").width_m.agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75), "count"]); med.columns = ["med", "q1", "q3", "n"]
meds = S.groupby("year").width_m.median()
def trend(y, v):
    y, v = np.asarray(y, float), np.asarray(v, float)
    if len(y) < 6: return np.nan, np.nan, np.nan
    sl = theilslopes(v, y)[0]; tau, p = kendalltau(y, v); return sl, tau, p
rows = []
sl, tau, p = trend(med.index, med.med); rows.append(dict(reach="median of reaches", n_years=len(med), slope_m_per_yr=sl, tau=tau, p=p))
for r, g in L.groupby("reach"):
    g = g.sort_values("year"); sl, tau, p = trend(g.year, g.width_m); rows.append(dict(reach=int(r), n_years=len(g), slope_m_per_yr=sl, tau=tau, p=p, mean_width_m=g.width_m.mean()))
tr = pd.DataFrame(rows); tr.to_csv(os.path.join(A.out_dir, "channel_width_trends.csv"), index=False)
print(tr.round(3).to_string(index=False))
ov = med.join(meds.rename("s2"), how="inner")
if len(ov) >= 3: print(f"Landsat vs Sentinel-2 median width, {len(ov)} common years: r = {np.corrcoef(ov.med, ov.s2)[0, 1]:.2f}, mean difference {np.mean(ov.s2 - ov.med):+.0f} m")
fig = plt.figure(figsize=(7.2, 3.2))
a = fig.add_axes([0.07, 0.16, 0.33, 0.72]); a.fill_between(med.index, med.q1, med.q3, color="#9ecae1", alpha=0.6, lw=0, label="Landsat, 25–75 % of reaches")
a.plot(med.index, med.med, "-o", color="#08519c", ms=3, lw=1.3, label="Landsat, median")
if len(meds): a.plot(meds.index, meds.values, "s--", color="#d95f0e", ms=3, lw=1.1, label="Sentinel-2, median")
yy = np.linspace(med.index.min(), med.index.max(), 10); sl0 = tr.slope_m_per_yr.iloc[0]
if np.isfinite(sl0): a.plot(yy, np.median(med.med - sl0 * med.index) + sl0 * yy, color="k", lw=0.8, ls=":", label=f"Theil–Sen {sl0:+.1f} m/yr (p={tr.p.iloc[0]:.2f})")
a.set_xlabel("year", fontsize=7); a.set_ylabel("active channel width (m)", fontsize=7); a.tick_params(labelsize=6.5); a.legend(fontsize=5.5, frameon=False); a.set_title("(a) Median channel width", fontsize=7.5, fontweight="bold")
for sp in ("top", "right"): a.spines[sp].set_visible(False)
piv = L.pivot_table(index="reach", columns="year", values="width_m")
b = fig.add_axes([0.47, 0.16, 0.30, 0.72]); im = b.imshow(piv.values, aspect="auto", cmap="YlGnBu", origin="upper", extent=(piv.columns.min() - .5, piv.columns.max() + .5, piv.index.max() + .5, piv.index.min() - .5))
b.set_title("(b) Width by reach and year", fontsize=7.5, fontweight="bold"); b.set_xlabel("year", fontsize=7); b.set_ylabel("reach (upstream to downstream)", fontsize=7); b.tick_params(labelsize=6.5)
cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=6); cb.set_label("m", fontsize=6.5)
c = fig.add_axes([0.86, 0.16, 0.12, 0.72]); t2 = tr.iloc[1:].reset_index(drop=True)
col = ["#b2182b" if (np.isfinite(s) and s < 0 and pv < 0.05) else ("#2166ac" if (np.isfinite(s) and s > 0 and pv < 0.05) else "#bbbbbb") for s, pv in zip(t2.slope_m_per_yr, t2.p)]
c.barh(range(len(t2)), t2.slope_m_per_yr.fillna(0), color=col); c.axvline(0, color="k", lw=0.6); c.invert_yaxis(); c.set_title("(c) Slope (m/yr)", fontsize=7.5, fontweight="bold"); c.tick_params(labelsize=6)
c.set_yticks(range(len(t2))); c.set_yticklabels(t2.reach, fontsize=5)
fig.text(0.86, 0.02, "red: narrowing, p<0.05\nblue: widening, p<0.05\ngrey: not significant", fontsize=5.3, va="bottom")
fig.savefig(os.path.join(A.out_dir, "fig_channel_width.png"), dpi=A.dpi, facecolor="white"); fig.savefig(os.path.join(A.out_dir, "fig_channel_width.pdf"), facecolor="white")
print("saved fig_channel_width.png/.pdf and channel_width_trends.csv")
