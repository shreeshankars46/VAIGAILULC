"""Calibrated channel-width time series of the Vaigai (input: channel_width_grid.csv from channel_width_grid.js).
  python calibrate_channel_width.py --csv channel_width_grid.csv --out_dir outputs\\paper_figs --calib_to 2021

Why: a fixed brightness/NDVI threshold behaves differently in Landsat 5/7/8-9 and Sentinel-2, so a width series made with one threshold can show a
"trend" that is only a sensor effect.  Here every sensor gets its own threshold, chosen on the years it shares with a reference, and is then checked on
YEARS THAT WERE NOT USED for the choice.
  OLI (Landsat 8/9) and L7 -> Sentinel-2 (10 m, sharp, 2017+) on the sandy reaches, calibrated on years <= --calib_to, validated on later years.
  L5 -> calibrated L7 on the years both fly (calibrated on years <= --l5_calib_to, validated on later).
Series: 'Landsat-calibrated' (1999-2025, L7/L5 before 2013, OLI after) and Sentinel-2 (2017-2025).  Sandy reaches = reaches whose Sentinel-2 mean width > --sandy_min m.
Outputs: fig_channel_width_calibrated.png/.pdf, channel_width_harmonised.csv, channel_width_calibration.csv, channel_width_trends.csv, channel_width_numbers.txt
"""
import argparse, os, re, io
import numpy as np, pandas as pd
from scipy.stats import theilslopes, kendalltau
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--out_dir", default=os.path.join("outputs", "paper_figs"))
ap.add_argument("--min_valid", type=float, default=0.8); ap.add_argument("--sandy_min", type=float, default=30)
ap.add_argument("--calib_to", type=int, default=2021); ap.add_argument("--l5_calib_to", type=int, default=2005)
ap.add_argument("--dpi", type=int, default=600)
A = ap.parse_args(); os.makedirs(A.out_dir, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42})
d = pd.read_csv(A.csv)
combos = [c for c in d.columns if re.fullmatch(r"c_r\d+_n\d+", c)]
if not combos: raise SystemExit("no c_rXX_nYY columns: run the v3 template (channel_width_template.js) first")
d = d[d.valid_frac >= A.min_valid].copy()
out = io.StringIO()
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")
# sensor reflectance check
if "m_red" in d.columns:
    say("Mean corridor red reflectance by sensor (a sensor offset here is what a fixed threshold cannot absorb):")
    say(d[d.m_red >= 0].groupby("sensor").m_red.agg(["mean", "std"]).round(3).to_string())
S2 = d[d.sensor == "S2"]
ref_mean = S2.groupby("reach")[[c for c in combos]].mean()
# sandy reaches from the reference: width at the middle threshold
mid = "c_r14_n18" if "c_r14_n18" in combos else combos[len(combos) // 2]
sandy = sorted(ref_mean.index[ref_mean[mid] > A.sandy_min]); say(f"Sandy reaches (Sentinel-2 mean width > {A.sandy_min:.0f} m at {mid}): {len(sandy)} of {len(ref_mean)}")
# reference width for S2 itself: the S2 threshold is fixed by physics of the 10 m red band; use the same mid threshold and show sensitivity below
S2_COMBO = mid
def series(sensor, combo):
    g = d[(d.sensor == sensor) & d.reach.isin(sandy)]
    return g.set_index(["reach", "year"])[combo]
def score(a, b, years):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna(); j = j[j.index.get_level_values("year").isin(years)]
    if len(j) < 8: return None
    e = j.a - j.b; return dict(n=len(j), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()), r=float(np.corrcoef(j.a, j.b)[0, 1]))
rows = []; chosen = {}
ref_s2 = series("S2", S2_COMBO)
def calibrate(sensor, ref, years_cal, years_val, label):
    res = []
    for c in combos:
        s = score(series(sensor, c), ref, years_cal)
        if s: res.append(dict(sensor=sensor, ref=label, combo=c, **s))
    if not res: say(f"{sensor}: no overlap with {label}"); return None
    R = pd.DataFrame(res).sort_values("rmse"); best = R.iloc[0].combo; chosen[sensor] = best
    sv = score(series(sensor, best), ref, years_val)
    old = "c_r16_n18"; so = score(series(sensor, old), ref, years_val) if old in combos else None
    say(f"{sensor} vs {label}: best threshold {best} (calibration years RMSE {R.iloc[0].rmse:.0f} m, bias {R.iloc[0].bias:+.0f} m)")
    if sv: say(f"   held-out years {years_val[0]}-{years_val[-1]}: n={sv['n']}, RMSE {sv['rmse']:.0f} m, bias {sv['bias']:+.0f} m, r={sv['r']:.2f}")
    else: say("   no held-out years with enough data")
    if so: say(f"   (old fixed threshold {old} on the same years: RMSE {so['rmse']:.0f} m, bias {so['bias']:+.0f} m, r={so['r']:.2f})")
    R["heldout_rmse"] = np.nan; rows.append(R)
    return sv
yrs = sorted(d.year.unique())
sv_oli = calibrate("OLI", ref_s2, [y for y in range(2017, A.calib_to + 1)], [y for y in range(A.calib_to + 1, 2026)], "Sentinel-2")
sv_l7 = calibrate("L7", ref_s2, [y for y in range(2017, A.calib_to + 1)], [y for y in range(A.calib_to + 1, 2023)], "Sentinel-2")
l7c = chosen.get("L7")
if l7c is not None:
    ref_l7 = series("L7", l7c); calibrate("L5", ref_l7, list(range(1999, A.l5_calib_to + 1)), list(range(A.l5_calib_to + 1, 2012)), "calibrated L7")
if rows: pd.concat(rows).to_csv(os.path.join(A.out_dir, "channel_width_calibration.csv"), index=False)
# does the choice matter for the OLI trend?  slopes over 2013-2025 for the whole grid
if "OLI" in chosen:
    sl = []
    for c in combos:
        m = series("OLI", c).groupby("year").median()
        if len(m) >= 8: sl.append(theilslopes(m.values, m.index.values.astype(float))[0])
    say(f"OLI median-width slope across all {len(sl)} thresholds: {np.min(sl):+.1f} to {np.max(sl):+.1f} m/yr (spread = threshold sensitivity)")
# harmonised table
def wide(sensor):
    c = chosen.get(sensor) if sensor != "S2" else S2_COMBO
    if c is None: return None
    g = d[(d.sensor == sensor) & d.reach.isin(sandy)]; return g.set_index(["reach", "year"])[c].rename(sensor)
parts = [wide(s) for s in ("L5", "L7", "OLI", "S2")]
H = pd.concat([p for p in parts if p is not None], axis=1)
H["landsat_cal"] = H[[c for c in ("L5", "L7", "OLI") if c in H.columns]].mean(axis=1, skipna=True)
H = H.reset_index(); H.to_csv(os.path.join(A.out_dir, "channel_width_harmonised.csv"), index=False)
Lc = H.dropna(subset=["landsat_cal"]).groupby("year").landsat_cal.agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75)]); Lc.columns = ["med", "q1", "q3"]
Sx = H.dropna(subset=["S2"]).groupby("year").S2.agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75)]); Sx.columns = ["med", "q1", "q3"]
def trend(y, v):
    y, v = np.asarray(y, float), np.asarray(v, float)
    if len(y) < 6: return (np.nan,) * 3
    sl = theilslopes(v, y)[0]; tau, p = kendalltau(y, v); return sl, tau, p
tr = []
for nm, s in (("Landsat-calibrated 1999-2025", Lc.med), ("Landsat-calibrated 1999-2012", Lc.med.loc[:2012]), ("Landsat-calibrated 2013-2025", Lc.med.loc[2013:]), ("Sentinel-2 2017-2025", Sx.med)):
    sl, tau, p = trend(s.index, s.values); tr.append(dict(series=nm, n_years=len(s), slope_m_per_yr=sl, tau=tau, p=p)); say(f"{nm}: slope {sl:+.1f} m/yr, tau {tau:+.2f}, p {p:.3f}")
ovl = Lc.join(Sx, lsuffix="_L", rsuffix="_S", how="inner")
if len(ovl) >= 3: say(f"Median series, {len(ovl)} common years: r = {np.corrcoef(ovl.med_L, ovl.med_S)[0, 1]:.2f}, mean difference (Landsat - S2) {np.mean(ovl.med_L - ovl.med_S):+.0f} m")
rt = []
for r, g in H.groupby("reach"):
    g = g.dropna(subset=["landsat_cal"]).sort_values("year"); sl, tau, p = trend(g.year, g.landsat_cal); rt.append(dict(series=f"reach {int(r)}", n_years=len(g), slope_m_per_yr=sl, tau=tau, p=p, mean_width_m=g.landsat_cal.mean()))
pd.DataFrame(tr + rt).to_csv(os.path.join(A.out_dir, "channel_width_trends.csv"), index=False)
open(os.path.join(A.out_dir, "channel_width_numbers.txt"), "w").write(out.getvalue())
# figure
fig = plt.figure(figsize=(7.2, 5.6))
a = fig.add_axes([0.08, 0.57, 0.40, 0.34])
a.axvspan(2017, A.calib_to + .5, color="#eeeeee", lw=0); 
a.fill_between(Lc.index, Lc.q1, Lc.q3, color="#9ecae1", alpha=.55, lw=0); a.plot(Lc.index, Lc.med, "-o", color="#08519c", ms=2.6, lw=1.2, label="Landsat (calibrated), median")
a.fill_between(Sx.index, Sx.q1, Sx.q3, color="#fdd0a2", alpha=.55, lw=0); a.plot(Sx.index, Sx.med, "s--", color="#d95f0e", ms=2.6, lw=1.1, label="Sentinel-2, median")
a.set_ylim(bottom=0); a.text(2017.2, a.get_ylim()[1] * 0.02, "calibration years", fontsize=5.2, va="bottom", color="#666")
a.set_xlabel("year", fontsize=7); a.set_ylabel("active channel width (m)", fontsize=7); a.tick_params(labelsize=6.5); a.legend(fontsize=5.5, frameon=False, loc="upper right")
a.set_title("(a) Sandy reaches: median and 25–75 %", fontsize=7.5, fontweight="bold")
for sp in ("top", "right"): a.spines[sp].set_visible(False)
b = fig.add_axes([0.58, 0.57, 0.38, 0.34])
for sensor, colr, mk in (("OLI", "#08519c", "o"), ("L7", "#238b45", "^")):
    if sensor in chosen:
        j = pd.concat([series(sensor, chosen[sensor]).rename("x"), ref_s2.rename("y")], axis=1).dropna(); late = j.index.get_level_values("year") > A.calib_to
        b.scatter(j.y[~late], j.x[~late], s=5, color=colr, alpha=.35, marker=mk, lw=0, label=f"{sensor} (calibration)")
        b.scatter(j.y[late], j.x[late], s=9, color=colr, marker=mk, facecolors="none", lw=.6, label=f"{sensor} (held out)")
mx = max(b.get_xlim()[1], b.get_ylim()[1]); b.plot([0, mx], [0, mx], "k:", lw=.7); b.set_xlabel("Sentinel-2 width (m)", fontsize=7); b.set_ylabel("Landsat width (m)", fontsize=7); b.tick_params(labelsize=6.5)
txt = []
if sv_oli: txt.append(f"OLI held out: r={sv_oli['r']:.2f}, RMSE {sv_oli['rmse']:.0f} m, bias {sv_oli['bias']:+.0f} m")
if sv_l7: txt.append(f"L7 held out: r={sv_l7['r']:.2f}, RMSE {sv_l7['rmse']:.0f} m, bias {sv_l7['bias']:+.0f} m")
b.text(0.03, 0.97, "\n".join(txt), transform=b.transAxes, fontsize=5.3, va="top"); b.legend(fontsize=5, frameon=False, loc="lower right")
b.set_title("(b) Landsat vs Sentinel-2, reach-years", fontsize=7.5, fontweight="bold")
for sp in ("top", "right"): b.spines[sp].set_visible(False)
piv = H.pivot_table(index="reach", columns="year", values="landsat_cal")
c = fig.add_axes([0.08, 0.09, 0.50, 0.34]); im = c.imshow(piv.values, aspect="auto", cmap="YlGnBu", origin="upper", extent=(piv.columns.min() - .5, piv.columns.max() + .5, len(piv) - .5, -.5))
c.set_yticks(range(len(piv))); c.set_yticklabels(piv.index.astype(int), fontsize=5); c.set_title("(c) Calibrated width by sandy reach and year", fontsize=7.5, fontweight="bold"); c.set_xlabel("year", fontsize=7); c.tick_params(axis="x", labelsize=6.5)
cb = fig.colorbar(im, ax=c, fraction=.04, pad=.02); cb.ax.tick_params(labelsize=6); cb.set_label("m", fontsize=6.5)
e = fig.add_axes([0.80, 0.09, 0.17, 0.34]); t2 = pd.DataFrame(rt)
col = ["#b2182b" if (np.isfinite(s) and s < 0 and p < .05) else ("#2166ac" if (np.isfinite(s) and s > 0 and p < .05) else "#bbbbbb") for s, p in zip(t2.slope_m_per_yr, t2.p)]
e.barh(range(len(t2)), t2.slope_m_per_yr.fillna(0), color=col); e.axvline(0, color="k", lw=.6); e.invert_yaxis(); e.set_yticks(range(len(t2))); e.set_yticklabels([s.split()[1] for s in t2.series], fontsize=5)
e.set_title("(d) Slope (m/yr)", fontsize=7.5, fontweight="bold"); e.tick_params(axis="x", labelsize=6)
fig.text(0.80, 0.01, "red: narrowing, p<0.05   blue: widening, p<0.05   grey: n.s.", fontsize=5.2, va="bottom")
fig.savefig(os.path.join(A.out_dir, "fig_channel_width_calibrated.png"), dpi=A.dpi, facecolor="white"); fig.savefig(os.path.join(A.out_dir, "fig_channel_width_calibrated.pdf"), facecolor="white")
print("saved fig_channel_width_calibrated.png/.pdf, channel_width_harmonised.csv, channel_width_calibration.csv, channel_width_trends.csv, channel_width_numbers.txt")
