from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from scripts.figures import style
from src import data, config
from scripts.figures.plot_helpers import panel_letter, woy_axis

CLIM = {"temp_mean": "#D55E00", "rh_mean": "#009E73", "total_precip_mm": "#0072B2"}
CLIM_LABEL = {"temp_mean": "Mean temperature (°C)", "rh_mean": "Mean relative humidity (%)",
               "total_precip_mm": "Total precipitation (mm)"}
CLIM_SHORT = {"temp_mean": "temp", "rh_mean": "humidity", "total_precip_mm": "precip"}


def paint_climatology(axes, panel: pd.DataFrame, letters: str = "ABC", xlabels: bool = True,
                       colour: str | None = None):
    drivers = data.CLIMATE_DRIVERS
    panel = panel[panel["week"] <= 52]
    for ax, drv, letter in zip(axes, drivers, letters):
        g = panel.groupby("week")[drv]
        med, lo, hi = g.median(), g.quantile(0.25), g.quantile(0.75)
        c = colour or CLIM[drv]
        ax.fill_between(med.index, lo, hi, color=c, alpha=0.16, lw=0, zorder=1)
        ax.plot(med.index, med.values, color=c, lw=2.0, zorder=3,
                solid_capstyle="round", solid_joinstyle="round")
        style.tidy(ax)
        woy_axis(ax)
        if not xlabels:
            ax.set_xlabel("")
        ax.set_ylabel(CLIM_LABEL[drv], fontsize=9)
        panel_letter(ax, letter)


def bartlett_band(df, ycol: str, dcol: str, n: int) -> float:
    def ac1(col):
        a = df.groupby("province")[col].apply(
            lambda t: t.autocorr(1) if t.notna().sum() > 3 else np.nan)
        return float(np.nanmedian(a))
    phi = ac1(ycol) * ac1(dcol)
    neff = n * (1.0 - phi) / (1.0 + phi)
    return float(1.96 / np.sqrt(max(neff, 5.0)))


def paint_ccf(axes, panel: pd.DataFrame, max_lag: int = 16, letters: str = "ABC",
               ylabel: str | None = None) -> dict:
    drivers = data.CLIMATE_DRIVERS
    lags = np.arange(0, max_lag + 1)
    provinces = panel["province"].unique()

    per_prov_r = {drv: np.full((len(provinces), len(lags)), np.nan) for drv in drivers}
    for pi, prov in enumerate(provinces):
        s = panel[panel["province"] == prov].sort_values("week_start")
        y = s["y"].to_numpy(float)
        for drv in drivers:
            x = s[drv].to_numpy(float)
            for li, lag in enumerate(lags):
                a, b = (x, y) if lag == 0 else (x[:-lag], y[lag:])
                if len(a) > 10 and np.std(a) > 0 and np.std(b) > 0:
                    per_prov_r[drv][pi, li] = np.corrcoef(a, b)[0, 1]

    n = int(np.median(panel.groupby("province").size()))
    null_by_drv = {drv: bartlett_band(panel, "y", drv, n) for drv in drivers}
    peak_summary = {}

    for ax, drv, letter in zip(axes, drivers, letters):
        mean_r = np.nanmean(per_prov_r[drv], axis=0)
        null = null_by_drv[drv]
        ax.axhspan(-null, null, color=style.INK["band"], lw=0, zorder=0)
        for edge in (-null, null):
            ax.axhline(edge, color=style.INK["hair"], lw=0.6, zorder=1)
        ax.axhline(0, color=style.INK["spine"], lw=0.6, zorder=2)
        for lag, v in zip(lags, mean_r):
            ax.bar(lag, v, width=0.86, color=CLIM[drv], alpha=0.9 if abs(v) > null else 0.32,
                   edgecolor="none", zorder=3)
        pk = int(lags[np.nanargmax(mean_r)])
        style.peak_ring(ax, pk, mean_r[pk], style.INK["text"], s=52, marker="v")
        prov_peak = np.nanargmax(per_prov_r[drv], axis=1)
        peak_summary[drv] = {"mean_peak_lag": pk,
                             "median_province_peak_lag": float(np.median(prov_peak))}
        style.tidy(ax)
        ax.set_xlim(-0.8, max_lag + 0.8)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_xlabel("Lag (weeks)")
        ax.set_ylabel(ylabel or f"Corr({CLIM_SHORT[drv]}, dengue)", fontsize=9)
        panel_letter(ax, letter)
    return peak_summary


def fig02_climate_and_dengue(panel: pd.DataFrame, max_lag: int = 16,
                             shape_lag: int = 4, training_only: bool = True):

    style.apply()
    if training_only:
        panel = panel[data.temporal_train_mask(
            panel, frac=1.0 - config.HOLDOUT_FRAC).to_numpy()].copy()

    drivers = data.CLIMATE_DRIVERS
    fig = plt.figure(figsize=(9.8, 11.4))
    outer = fig.add_gridspec(3, 1, left=0.085, right=0.985, top=0.915, bottom=0.050,
                             hspace=0.40, height_ratios=[1, 2.05, 1])
    g_top = outer[0].subgridspec(1, 3, wspace=0.34)
    g_mid = outer[1].subgridspec(2, 3, wspace=0.34, hspace=0.50)
    g_bot = outer[2].subgridspec(1, 3, wspace=0.34)
    rows = [[fig.add_subplot(g_top[0, c]) for c in range(3)],
            [fig.add_subplot(g_mid[0, c]) for c in range(3)],
            [fig.add_subplot(g_mid[1, c]) for c in range(3)],
            [fig.add_subplot(g_bot[0, c]) for c in range(3)]]
    for c in range(3):
        rows[1][c].sharex(rows[2][c])

    paint_climatology(rows[0], panel, letters="ABC")
    peak_summary = paint_ccf(rows[1], panel, max_lag, letters="DEF", ylabel="__RAW__")
    for ax, drv in zip(rows[1], drivers):
        ax.set_ylabel(f"Raw corr\n({CLIM_SHORT[drv]}, dengue)", fontsize=8.6)
        ax.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
        ax.set_xlabel("")

    from src import lag_diagnostics as LD
    anom = LD.anomaly_panel(panel, training_only=False)

    n_wk = int(np.median(anom.groupby("province").size()))
    for ax, drv, letter in zip(rows[2], drivers, "GHI"):
        prof = LD.linear_profile(anom, drv, max_lag=max_lag)
        null = bartlett_band(anom, "z_y", f"z_{drv}", n_wk)
        ax.axhspan(-null, null, color=style.INK["band"], lw=0, zorder=0)
        for edge in (-null, null):
            ax.axhline(edge, color=style.INK["hair"], lw=0.6, zorder=1)
        ax.axhline(0, color=style.INK["spine"], lw=0.6, zorder=2)
        for lag_v, r_v in zip(prof.lag, prof.r):
            ax.bar(lag_v, r_v, width=0.86, edgecolor="none", zorder=3, color=CLIM[drv],
                   alpha=0.9 if abs(r_v) > null else 0.32)
        for k in config.CLIMATE_LAGS.get(drv, []):
            if k <= max_lag:
                ax.plot(k, float(prof.loc[prof.lag == k, "r"].iloc[0]), "o", ms=5,
                        mfc="white", mec=style.INK["text"], mew=1.3, zorder=6)
        style.tidy(ax)
        ax.set_xlim(-0.8, max_lag + 0.8); ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_xlabel("Lag (weeks)")
        ax.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
        ax.set_ylabel(f"Deseasonalised corr\n({CLIM_SHORT[drv]}, dengue)", fontsize=8.6)
        panel_letter(ax, letter)

    for ax, drv, letter in zip(rows[3], drivers, "JKL"):
        shp = LD.decile_shape(anom, drv, lag=shape_lag)
        x = shp["decile"].to_numpy() + 1
        m, se = shp["mean_dengue_anom"].to_numpy(), shp["se"].to_numpy()
        ax.axhline(0, color=style.INK["spine"], lw=0.6)
        ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=CLIM[drv], alpha=0.16, lw=0)
        ax.plot(x, m, "-o", color=CLIM[drv], lw=2.0, ms=6, mfc="white",
                mec=CLIM[drv], mew=1.6)
        style.tidy(ax)
        ax.set_xticks([1, 5, 10]); ax.set_xticklabels(["low", "mid", "high"])
        ax.set_xlabel(f"{CLIM_SHORT[drv].capitalize()} anomaly decile (lag {shape_lag})")
        ax.set_ylabel("Mean dengue anomaly", fontsize=8.6)
        panel_letter(ax, letter)

    for a in rows[0]:
        ymin = min((c.get_ydata().min() for c in a.get_lines() if len(c.get_ydata())), default=0.0)
        bmin = min((p.get_paths()[0].vertices[:, 1].min() for p in a.collections
                     if p.get_paths()), default=ymin)
        if min(ymin, bmin) >= 0 and a.get_ylim()[0] < 0:
            a.set_ylim(bottom=0)

    corr_axes = rows[1] + rows[2]
    lo = min(a.get_ylim()[0] for a in corr_axes); hi = max(a.get_ylim()[1] for a in corr_axes)
    for a in corr_axes:
        a.set_ylim(lo, hi)
    lo = min(a.get_ylim()[0] for a in rows[3]); hi = max(a.get_ylim()[1] for a in rows[3])
    for a in rows[3]:
        a.set_ylim(lo, hi)

    tint = lambda hexc, a: tuple((255 * (1 - a) + int(hexc[i:i + 2], 16) * a) / 255
                                  for i in (1, 3, 5))
    HUES = [CLIM[d] for d in drivers]

    tb0, tb2 = rows[0][0].get_position(), rows[0][2].get_position()
    style.legend_bar(fig, [
        {"kind": "lines", "colors": HUES, "label": "Median across province-years"},
        {"kind": "patches", "colors": [tint(h, 0.16) for h in HUES],
         "label": "Interquartile range"},
    ], y=style.strip_y(fig, tb0), x0=tb0.x0, x1=tb2.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)

    mb0, mb2 = rows[1][0].get_position(), rows[1][2].get_position()
    style.legend_bar(fig, [
        {"kind": "patch", "color": style.INK["band"],
         "label": "95% reference band (autocorrelation-adjusted)"},
        {"kind": "ring", "color": style.INK["text"], "marker": "v", "label": "Raw peak"},
    ], y=style.strip_y(fig, mb0), x0=mb0.x0, x1=mb2.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)

    gb0, gb2 = rows[2][0].get_position(), rows[2][2].get_position()
    style.legend_bar(fig, [
        {"kind": "patch", "color": style.INK["band"],
         "label": "95% reference band (autocorrelation-adjusted)"},
        {"kind": "ring", "color": style.INK["text"], "label": "Lag used by the model"},
    ], y=style.strip_y(fig, gb0), x0=gb0.x0, x1=gb2.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)

    bb0, bb2 = rows[3][0].get_position(), rows[3][2].get_position()
    style.legend_bar(fig, [
        {"kind": "lines", "colors": HUES, "label": "Mean across province-weeks"},
        {"kind": "patches", "colors": [tint(h, 0.16) for h in HUES],
         "label": "95% confidence band"},
    ], y=style.strip_y(fig, bb0), x0=bb0.x0, x1=bb2.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)

    return fig, peak_summary


def control_falsification(summary: pd.DataFrame, profile: pd.DataFrame,
                          comovement: pd.DataFrame):
    style.apply()
    order = ["Dengue", "Chikungunya", "HFMD"]
    col = {"Dengue": style.DISEASE["dengue"], "Chikungunya": style.DISEASE["chikungunya"],
           "HFMD": style.DISEASE["hfmd"]}
    LS = {"Dengue": "-", "Chikungunya": (0, (4, 2)), "HFMD": (0, (5, 1, 1, 1))}
    NULL = 0.10
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.6), width_ratios=[0.80, 1.20, 1.00])
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.065, right=0.985, wspace=0.32)

    tt = summary[(summary["period"] == "train_2016_2023") & (summary["climate"] == "Temperature")]
    raw = tt[~tt["deseason"]].set_index("disease")["r"]
    des = tt[tt["deseason"]].set_index("disease")["r"]
    ax[0].axhspan(-NULL, NULL, color=style.INK["band"], zorder=0)
    ax[0].axhline(0, color=style.INK["spine"], lw=1.0, zorder=1)
    for dis in order:
        ax[0].plot([0, 1], [raw[dis], des[dis]], ls=LS[dis], color=col[dis], lw=2.0, marker="o",
                   ms=6, mfc=col[dis], mec="white", mew=1.0, zorder=3)
        ax[0].text(1.08, des[dis], f"{des[dis]:+.2f}", ha="left", va="center", fontsize=7.6, color=col[dis])
    ax[0].set_xlim(-0.3, 1.7); ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels(["Raw", "Deseasonalised"], fontsize=8.6)
    ax[0].set_ylabel("Temperature correlation (at peak lag)", fontsize=8.6)
    style.tidy(ax[0]); panel_letter(ax[0], "A")

    ax[1].axhspan(-NULL, NULL, color=style.INK["band"], zorder=0)
    ax[1].axhline(0, color=style.INK["spine"], lw=1.0, zorder=1)
    for dis in order:
        g = profile[profile["disease"] == dis].sort_values("lag")
        ax[1].fill_between(g["lag"], g["lo"], g["hi"], color=col[dis], alpha=0.15, lw=0, zorder=2)
        ax[1].plot(g["lag"], g["r"], ls=LS[dis], color=col[dis], lw=2.2, zorder=3)
    ax[1].set_xlim(0, 17); ax[1].set_xticks(range(0, 17, 4))
    ax[1].set_xlabel("Temperature lag (weeks)")
    ax[1].set_ylabel("Deseasonalised anomaly correlation", fontsize=8.6)
    ax[1].text(0.035, 0.955, "shaded band = |r| < 0.10 (negligible)", transform=ax[1].transAxes,
               fontsize=6.6, style="italic", color=style.INK["text2"], va="top")
    style.tidy(ax[1]); panel_letter(ax[1], "B")

    z = comovement[comovement.lag == 0].set_index(["control", "period"])
    xs = np.arange(2); w = 0.3
    for i, (ctl, cc) in enumerate([("HFMD", col["HFMD"]), ("Chikungunya", col["Chikungunya"])]):
        for j, per in enumerate(["train_2016_2023", "train_excl_covid"]):
            r = z.loc[(ctl, per)]
            ax[2].bar(xs[j] + (i - .5) * w, r.r, width=w, color=cc, edgecolor="white", lw=.8, zorder=3)
            ax[2].errorbar(xs[j] + (i - .5) * w, r.r, yerr=[[r.r - r.ci_lo], [r.ci_hi - r.r]],
                           fmt="none", ecolor=style.INK["text"], elinewidth=1.0, capsize=2.5, zorder=4)
    ax[2].axhline(0, color=style.INK["spine"], lw=1.0)
    ax[2].set_xticks(xs); ax[2].set_xticklabels(["Training", "Excl. COVID"], fontsize=8.6)
    ax[2].set_ylabel("Co-movement with dengue", fontsize=8.6)
    style.tidy(ax[2]); panel_letter(ax[2], "C")

    ab, bb, cb = ax[0].get_position(), ax[1].get_position(), ax[2].get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": col["Dengue"], "ls": LS["Dengue"], "lw": 2.2, "label": "Dengue"},
        {"kind": "line", "color": col["Chikungunya"], "ls": LS["Chikungunya"], "lw": 2.2, "label": "Chikungunya"},
        {"kind": "line", "color": col["HFMD"], "ls": LS["HFMD"], "lw": 2.2, "label": "HFMD"},
        {"kind": "patch", "color": style.INK["band"], "label": "Negligible |r| < 0.10"},
    ], y=style.strip_y(fig, ab), x0=ab.x0, x1=bb.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    style.legend_bar(fig, [
        {"kind": "patch", "color": col["HFMD"], "label": "HFMD"},
        {"kind": "patch", "color": col["Chikungunya"], "label": "Chikungunya"},
    ], y=style.strip_y(fig, cb), x0=cb.x0, x1=cb.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig

def circular_peak_week(g):
    ang = 2 * np.pi * g["week"].to_numpy() / 52.0
    w = g["y"].to_numpy(float)
    C = np.average(np.cos(ang), weights=w); S = np.average(np.sin(ang), weights=w)
    return (np.arctan2(S, C) % (2 * np.pi)) / (2 * np.pi) * 52


def fig01_dengue_in_thailand(panel: pd.DataFrame, training_only: bool = True):
    from matplotlib.colors import LinearSegmentedColormap
    from scripts.figures import geo
    style.apply()
    if training_only:
        panel = panel[data.temporal_train_mask(panel).to_numpy()].copy()
    provs = sorted(panel["province"].unique())
    gdf = geo.load_boundaries(provs).to_crs("EPSG:32647")
    outline = gdf.dissolve().explode(index_parts=False)
    outline = outline[outline.geometry.area > 1e8]

    fig = plt.figure(figsize=(9.6, 8.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.75, .82], hspace=.50,
                             left=.055, right=.975, top=.975, bottom=.085)
    gmap = outer[0].subgridspec(1, 3, wspace=.02)
    axm = [fig.add_subplot(gmap[0, j]) for j in range(3)]
    a4 = fig.add_subplot(outer[1])

    inc = data.province_meta(panel).set_index("province")["mean_annual_incidence"]
    peak = panel.groupby("province")[["week", "y"]].apply(circular_peak_week)
    vmr = panel.groupby("province")["y"].agg(lambda s: s.var() / s.mean())

    SEQ_PURPLE = LinearSegmentedColormap.from_list(
        "phase", ["#F7F4FA", "#CBC0DD", "#9E9AC8", "#6A51A3", "#3F007D"])
    maps = [("A", inc, style.SEQ_BLUEGREEN, "Mean annual dengue per 100,000"),
            ("B", peak, SEQ_PURPLE, "Seasonal peak, week of year"),
            ("C", vmr, style.WARM, "Variance-to-mean ratio")]
    scales = []
    for ax, anc, (letter, vser, cmap, label) in zip(axm, ("W", "C", "E"), maps):
        v = pd.Series(vser).reindex(provs)
        g = geo.attach(gdf.copy(), v, "v")
        norm = Normalize(float(v.min()), float(v.max()))
        g.plot(column="v", cmap=cmap, norm=norm, ax=ax, edgecolor="white", linewidth=.25)
        outline.geometry.exterior.plot(ax=ax, color=style.INK["spine"], linewidth=.5)
        ax.set_axis_off(); panel_letter(ax, letter); ax.set_anchor(anc)
        scales.append((cmap, norm, label))
    fig.canvas.draw()
    for ax, (cmap, norm, label) in zip(axm, scales):
        box = ax.get_position()
        cax = fig.add_axes([box.x0 + box.width * .10, box.y0 - .040, box.width * .80, .011])
        cb = fig.colorbar(ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=8.5, color=style.INK["text2"], labelpad=4)
        cb.outline.set_linewidth(.5); cb.ax.tick_params(labelsize=7.5, length=2)

    nat = data.national(panel)
    ws = pd.to_datetime(nat["week_start"])
    nat = nat.assign(phase=np.select(
        [ws < pd.Timestamp(config.PANDEMIC_START), ws <= pd.Timestamp(config.PANDEMIC_END)],
        config.PANDEMIC_LEVELS[:2], default=config.PANDEMIC_LEVELS[2]))
    nat = nat[nat["week"] <= 52]
    peaks, ymax = {}, 0.0
    for name in config.PANDEMIC_LEVELS:
        prof = nat[nat["phase"] == name].groupby("week")["y"].median().reindex(range(1, 53))
        c = style.PHASE[name]
        a4.plot(prof.index, prof.to_numpy(), color=c, lw=2.0, ls=PHASE_LS[name],
                solid_capstyle="round", dash_capstyle="round", zorder=3)
        pk = int(prof.idxmax()); peaks[name] = pk
        a4.plot(pk, prof.loc[pk], marker="v", ms=8, color=c, mec="white", mew=1.0, zorder=5)
        ymax = max(ymax, float(prof.max()))
    lo, hi = min(peaks.values()), max(peaks.values())
    a4.axvspan(lo, hi, color=style.INK["band"], lw=0, zorder=0)
    a4.annotate("Jul–Aug", xy=((lo + hi) / 2, ymax * 1.12), ha="center", va="top",
                fontsize=9.0, color=style.INK["text2"])
    MSTART = [("Jan", 1), ("Feb", 6), ("Mar", 10), ("Apr", 14), ("May", 18), ("Jun", 23),
              ("Jul", 27), ("Aug", 31), ("Sep", 36), ("Oct", 40), ("Nov", 45), ("Dec", 49)]
    a4.set_xticks([w for _, w in MSTART]); a4.set_xticklabels([m for m, _ in MSTART])
    a4.set_xlabel("Month"); a4.set_ylabel("Median national dengue\ncases per week")
    a4.set_xlim(1, 52); a4.set_ylim(0, ymax * 1.18)
    style.tidy(a4); panel_letter(a4, "D")
    dbox = a4.get_position()
    style.legend_bar(fig, [{"kind": "line", "color": style.PHASE[n], "ls": PHASE_LS[n], "label": n}
                           for n in config.PANDEMIC_LEVELS],
                     y=style.strip_y(fig, dbox), x0=dbox.x0, x1=dbox.x1,
                     fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    provdf = pd.DataFrame({"province": list(inc.index),
                           "mean_annual_incidence": inc.to_numpy(),
                           "circular_peak_week": peak.reindex(inc.index).to_numpy(),
                           "vmr": vmr.reindex(inc.index).to_numpy()})
    return fig, provdf


PHASE_LS = {config.PANDEMIC_LEVELS[0]: "-",
             config.PANDEMIC_LEVELS[1]: (0, (4, 2)),
             config.PANDEMIC_LEVELS[2]: (0, (1, 1.6))}

F7_AR = {"y_lag_1": "Dengue, 1 wk earlier", "y_lag_2": "Dengue, 2 wk earlier",
          "y_lag_3": "Dengue, 3 wk earlier", "y_lag_4": "Dengue, 4 wk earlier",
          "y_prioryear": "Dengue, same wk last year"}
F7_DRV = {"temp_mean": "Temperature", "rh_mean": "Humidity", "total_precip_mm": "Rainfall"}
F7_SEAS = {"sin1": "Annual cycle (sine)", "cos1": "Annual cycle (cosine)",
            "sin2": "Semi-annual (sine)", "cos2": "Semi-annual (cosine)"}
F7_CTX = {"province_code": "Province", "pandemic_phase": "Pandemic phase", "pop_density": "Population density"}


def f7_label(f):
    if f in F7_AR:
        return F7_AR[f], "Autoregressive"
    if f in F7_SEAS:
        return F7_SEAS[f], "Seasonality"
    if f in F7_CTX:
        return F7_CTX[f], "Province context"
    for d, name in F7_DRV.items():
        if f.startswith(d):
            return f"{name}, {f.split('_lag_')[1]} wk lag", "Climate"
    return f, "Province context"


def fig07_feature_attribution(imp: pd.DataFrame, shares: pd.DataFrame):
    style.apply()
    from scripts.figures import geo
    VERM, BLUE, PURP, GREY = "#D55E00", "#0072B2", "#762A83", "#8C8C8C"
    FAMCOL = {"Autoregressive": VERM, "Climate": BLUE, "Seasonality": PURP, "Province context": GREY}
    ORDER = ["Autoregressive", "Climate", "Seasonality", "Province context"]

    nat = imp.groupby("feature")["mean_abs_shap"].mean()
    rows = []
    for f, v in nat.items():
        lab, fam = f7_label(f)
        rows.append({"label": lab, "family": fam, "val": float(v)})
    df = pd.DataFrame(rows)
    df["fo"] = df.family.map({fam: i for i, fam in enumerate(ORDER)})
    df = df.sort_values(["fo", "val"], ascending=[True, False]).reset_index(drop=True)

    fig = plt.figure(figsize=(9.8, 11.0))
    gs_a = fig.add_gridspec(1, 1, left=.205, right=.86, top=.945, bottom=.520)
    a0 = fig.add_subplot(gs_a[0])

    yy = np.arange(len(df))[::-1]
    a0.barh(yy, df.val.to_numpy(), color=df.family.map(FAMCOL).to_numpy(), height=.74)
    a0.set_yticks(yy)
    a0.set_yticklabels(df.label, fontsize=8.2)
    style.tidy(a0)
    panel_letter(a0, "A")
    a0.set_xlabel("Mean |SHAP| (log1p count scale)")
    a0.set_xlim(0, df.val.max() * 1.04)

    provs = sorted(shares["province"].unique())
    gdf = geo.load_boundaries(provs).to_crs("EPSG:32647")
    outline = gdf.dissolve().explode(index_parts=False)
    outline = outline[outline.geometry.area > 1e8]
    lags = [int(x) for x in config.CLIMATE_LAGS["total_precip_mm"]]
    top_lag = lags[-1]
    wide = shares.pivot(index="province", columns="lag", values="share").reindex(provs)
    groups = [(lags[:-2], f"{lags[0]}- and {lags[1]}-week lags"),
              ([lags[-2]], f"{lags[-2]}-week lag"),
              ([top_lag], f"{top_lag}-week lag")]
    vals = [wide[g].sum(axis=1) for g, _ in groups]
    vmax = float(np.ceil(max(float(v.max()) for v in vals) * 10) / 10)
    norm = Normalize(vmin=0.0, vmax=vmax)
    gs_m = fig.add_gridspec(1, 3, left=.035, right=.965, top=.425, bottom=.115, wspace=.02)
    axes_m = [fig.add_subplot(gs_m[0, i]) for i in range(3)]
    for ax, v, (_, name), letter in zip(axes_m, vals, groups, "BCD"):
        g = geo.attach(gdf.copy(), v, "share")
        g.plot(column="share", cmap=style.SEQ_YELLOWGREEN, norm=norm, ax=ax,
               edgecolor="white", linewidth=.2)
        outline.geometry.exterior.plot(ax=ax, color=style.INK["spine"], linewidth=.5)
        ax.set_axis_off()
        panel_letter(ax, letter)
        ax.text(.5, -.015, name, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.2, color=style.INK["text2"])

    x0, x1 = axes_m[0].get_position().x0, axes_m[-1].get_position().x1
    cax = fig.add_axes([x0 + (x1 - x0) * .25, .062, (x1 - x0) * .5, 0.011])
    cb = fig.colorbar(ScalarMappable(cmap=style.SEQ_YELLOWGREEN, norm=norm), cax=cax,
                      orientation="horizontal")
    cb.set_label("Share of the model's rainfall attribution held by the lags in each map",
                 fontsize=8, color=style.INK["text2"])
    cb.ax.tick_params(labelsize=7.5, length=2, color=style.INK["spine"])
    cb.outline.set_visible(False)

    abox = a0.get_position()
    style.legend_bar(fig, [{"kind": "patch", "color": FAMCOL[fam], "label": f"{fam} ({(df.family == fam).sum()})"}
                           for fam in ORDER],
                     y=style.strip_y(fig, abox), x0=abox.x0, x1=abox.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


F4_NAME = {"seasonal_median": "Seasonal median", "random_walk": "Random walk",
            "seasonal_naive": "Seasonal naive", "nb_glm": "NB-GLM", "bayes": "Bayesian hierarchical",
            "random_forest": "Random forest", "lightgbm": "LightGBM", "xgboost": "XGBoost",
            "quantile_lgbm": "Quantile LightGBM", "lstm": "LSTM", "ann": "ANN",
            "ens_mldl": "4-model combined forecast", "ens_all": "6-model combined forecast"}


def two_lines(label):
    if len(label) <= 14 or " " not in label:
        return label
    cut = min((i for i, ch in enumerate(label) if ch == " "), key=lambda i: abs(i - len(label) // 2))
    return label[:cut] + "\n" + label[cut + 1:]

F4_FAM = {"seasonal_median": ("#8C8C8C", "Baselines"), "random_walk": ("#8C8C8C", "Baselines"),
           "seasonal_naive": ("#8C8C8C", "Baselines"), "nb_glm": ("#762A83", "Statistical / Bayesian"),
           "bayes": ("#762A83", "Statistical / Bayesian"), "random_forest": ("#0072B2", "Tree ensembles"),
           "lightgbm": ("#0072B2", "Tree ensembles"), "xgboost": ("#0072B2", "Tree ensembles"),
           "quantile_lgbm": ("#0072B2", "Tree ensembles"), "lstm": ("#D55E00", "Neural"),
           "ann": ("#D55E00", "Neural"), "ens_mldl": ("#111111", "Ensemble"), "ens_all": ("#111111", "Ensemble")}
F4_LS = {"seasonal_median": "-", "random_walk": "--", "seasonal_naive": "-.", "nb_glm": "-", "bayes": "--",
          "random_forest": "-", "lightgbm": "--", "xgboost": "-.", "quantile_lgbm": ":",
          "lstm": "-", "ann": "--", "ens_mldl": "-", "ens_all": "--"}


def fig04_model_comparison(wis: pd.DataFrame, dm: pd.DataFrame, padj: pd.DataFrame,
                           deployed: str = "random_forest"):
    from matplotlib.patheffects import withStroke
    style.apply()
    models = list(wis.index)
    H = np.arange(1, wis.shape[1] + 1)
    W = wis.to_numpy(float)
    skill = 1 - W / W[models.index("seasonal_median")]

    fig = plt.figure(figsize=(8.2, 9.2))
    gsA = fig.add_gridspec(1, 1, left=.095, right=.97, top=.89, bottom=.675)
    gsB = fig.add_gridspec(1, 1, left=.115, right=.965, top=.49, bottom=.068)
    a0, axC = fig.add_subplot(gsA[0, 0]), fig.add_subplot(gsB[0, 0])

    for i, m in enumerate(models):
        col = F4_FAM[m][0]
        lw = 2.6 if m == deployed else (1.9 if col == "#111111" else 1.4)
        a0.plot(H, skill[i], color=col, ls=F4_LS[m], lw=lw, solid_capstyle="round",
                zorder=6 if m == deployed else 2)
    a0.axhline(0, color=style.INK["spine"], lw=1.0, zorder=3)
    style.tidy(a0); panel_letter(a0, "A")
    a0.set_xlabel("Forecast horizon (weeks)"); a0.set_ylabel("Relative predictive performance vs seasonal reference")
    a0.set_xticks([1, 4, 8, 13]); a0.set_xlim(.5, 13.5)

    sub = list(dm.index); D = dm.to_numpy(float)
    Q = padj.reindex(index=sub, columns=sub).to_numpy(float)
    NA = "#C7CBD1"
    imc = axC.imshow(D, cmap=style.DIVERGING, vmin=-4, vmax=4, aspect="auto")
    for i in range(len(sub)):
        axC.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, facecolor=NA,
                                    edgecolor="white", hatch="////", lw=0))
    for i in range(len(sub)):
        for j in range(len(sub)):
            if i != j and np.isfinite(Q[i, j]) and Q[i, j] < 0.05:
                axC.plot(j, i, marker="x", ms=4.4, color="white", mew=1.2,
                         path_effects=[withStroke(linewidth=2.2, foreground=style.INK["text"])])
    axC.set_xticks(range(len(sub))); axC.set_xticklabels([two_lines(F4_NAME[m]) for m in sub], fontsize=6.8)
    axC.set_yticks(range(len(sub))); axC.set_yticklabels([two_lines(F4_NAME[m]) for m in sub], fontsize=6.8)
    for sp in axC.spines.values():
        sp.set_visible(False)
    axC.grid(False); axC.tick_params(length=0)
    cb2 = fig.colorbar(imc, ax=axC, fraction=.045, pad=.03)
    cb2.set_ticks([-4, -3, -2, -1, 0, 1, 2, 3, 4])
    cb2.set_ticklabels(["\u2264 \u22124", "\u22123", "\u22122", "\u22121", "0", "1", "2", "3",
                        "\u2265 4"])
    cb2.set_label("DM statistic (h=4)", fontsize=8, color=style.INK["text2"]); cb2.outline.set_visible(False)
    cb2.ax.tick_params(labelsize=7, length=2); panel_letter(axC, "B")

    entries = [{"kind": "line", "color": style.INK["spine"], "lw": 1.0, "label": "Seasonal median"}]
    for m in models:
        if m == "seasonal_median":
            continue
        col = F4_FAM[m][0]
        lw = 2.6 if m == deployed else (1.9 if col == "#111111" else 1.4)
        entries.append({"kind": "line", "color": col, "ls": F4_LS[m], "lw": lw,
                        "label": F4_NAME[m] + (" (deployed)" if m == deployed else "")})
    abox = a0.get_position()
    fig_w, fig_h = fig.get_size_inches()
    try:
        rend = fig.canvas.get_renderer()
    except Exception:
        fig.canvas.draw(); rend = fig.canvas.get_renderer()

    def entry_in(e):
        t = fig.text(0, 0, e["label"], fontsize=style.FS_LEGEND)
        w = t.get_window_extent(renderer=rend).width / fig.dpi
        t.remove()
        return 0.23 + 0.088 + w + 0.03 * 8.82
    cap = (abox.x1 - abox.x0) * fig_w * 0.97
    legend_rows = [[]]
    for entry in entries:
        if legend_rows[-1] and sum(map(entry_in, legend_rows[-1])) + entry_in(entry) > cap:
            legend_rows.append([])
        legend_rows[-1].append(entry)
    for row_index, row_entries in enumerate(legend_rows):
        style.legend_bar(fig, row_entries,
                         y=style.strip_y(fig, abox) + (len(legend_rows) - 1 - row_index) * style.STRIP_IN / fig_h,
                         x0=abox.x0, x1=abox.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    cbox = axC.get_position()
    style.legend_bar(fig, [
        {"kind": "ring", "color": style.INK["text"], "marker": "x", "label": "Significant (q < 0.05)"},
        {"kind": "patch", "color": NA, "hatch": "////", "label": "Self-comparison"},
    ], y=style.strip_y(fig, cbox), x0=cbox.x0, x1=cbox.x1,
       fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


def ow(hexc, a):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hexc)
    return (a * r + (1 - a), a * g + (1 - a), a * b + (1 - a))


def over(hexc, a, base=(1.0, 1.0, 1.0)):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hexc)
    return (a * r + (1 - a) * base[0], a * g + (1 - a) * base[1], a * b + (1 - a) * base[2])


def fig03_validation_depth(panel: pd.DataFrame, depth: pd.DataFrame):
    from matplotlib.colors import LinearSegmentedColormap
    style.apply()
    from src import data
    TRAIN, HOLD = "#0072B2", "#E69F00"
    A_TR, A_HO = 0.10, 0.13

    fig = plt.figure(figsize=(9.8, 6.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=.66, wspace=.30,
                          left=.085, right=.965, top=.895, bottom=.100)
    a0 = fig.add_subplot(gs[0, :]); a1 = fig.add_subplot(gs[1, 0]); a2 = fig.add_subplot(gs[1, 1])

    nat = data.national(panel)
    ws = pd.to_datetime(nat["week_start"])
    split = pd.Timestamp("2024-01-01")
    a0.axvspan(ws.min(), split, color=TRAIN, alpha=A_TR, lw=0)
    a0.axvspan(split, ws.max(), color=HOLD, alpha=A_HO, lw=0)
    a0.axvline(split, color=style.INK["spine"], lw=1.0, ls=(0, (3, 2)))
    a0.plot(ws, nat["y"].to_numpy(float), color=style.DISEASE["dengue"], lw=1.0)
    PAD = pd.Timedelta(days=32)
    a0.set_xlim(ws.min() - PAD, ws.max() + PAD)
    YRS = list(range(2016, 2026))
    a0.set_xticks([pd.Timestamp(f"{y}-01-01") for y in YRS])
    a0.set_xticklabels([str(y) for y in YRS])
    style.tidy(a0); panel_letter(a0, "A")
    a0.set_xlabel("Year"); a0.set_ylabel("National dengue cases")

    ramp = LinearSegmentedColormap.from_list("depth", ["#D9E7F2", TRAIN])
    depths = list(depth["depth_years"])
    origin = 2024
    for i, d in enumerate(depths):
        a1.barh(d, d, left=origin - d, height=.66, color=ramp(i / max(len(depths) - 1, 1)), lw=0)
    a1.axvline(origin, color=style.INK["spine"], lw=1.0, ls=(0, (3, 2)), zorder=4)
    a1.annotate("Forecast start", xy=(origin, depths[-1]), xytext=(7, 9), textcoords="offset points",
                va="bottom", ha="left", fontsize=8, color=style.INK["text"])
    a1.set_yticks(depths); a1.set_yticklabels([str(d) for d in depths])
    yr = lambda ts: ts.year + (ts.dayofyear - 1) / (366.0 if ts.is_leap_year else 365.0)
    a1.set_xticks(YRS)
    a1.set_xlim(yr(ws.min() - PAD), yr(ws.max() + PAD))
    style.tidy(a1); panel_letter(a1, "B")
    a1.set_xlabel("Year"); a1.set_ylabel("Data depth (years)")

    HZ = list(config.HORIZONS)
    DEP_D, DEP_H = max(depths), list(config.DEPLOYED_HORIZONS)
    for d in depths:
        for h in HZ:
            live = (d == DEP_D and h in DEP_H)
            a2.add_patch(plt.Rectangle((h - .34, d - .34), .68, .68, lw=0, zorder=3,
                                       facecolor=TRAIN if live else ow(TRAIN, 0.28)))
    a2.set_xticks(HZ); a2.set_yticks(depths)
    a2.set_xlim(0.2, 13.8); a2.set_ylim(0.3, max(depths) + 0.7)
    a2.annotate(f"{len(depths)} data depths \u00d7 {len(HZ)} horizons = "
                f"{len(depths) * len(HZ)} fits per model",
                xy=(0.5, 1.02), xycoords="axes fraction", ha="center", va="bottom",
                fontsize=8, color=style.INK["text"])
    style.tidy(a2); panel_letter(a2, "C")
    a2.set_xlabel("Forecast horizon (weeks)"); a2.set_ylabel("Data depth (years)")

    abox = a0.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": style.DISEASE["dengue"], "label": "National dengue"},
        {"kind": "patch", "color": ow(TRAIN, A_TR), "label": "Training period (2016–2023)"},
        {"kind": "patch", "color": ow(HOLD, A_HO), "label": "Test period (2024–2025)"},
    ], y=style.strip_y(fig, abox), x0=abox.x0, x1=abox.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    cbox = a2.get_position()
    style.legend_bar(fig, [
        {"kind": "patch", "color": ow(TRAIN, 0.28), "label": "Fitted and scored"},
        {"kind": "patch", "color": TRAIN, "label": "Deployed"},
    ], y=style.strip_y(fig, cbox), x0=cbox.x0, x1=cbox.x1,
       fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    align_depth_gaps(fig)
    return fig


def fig05_calibration(pit_h1, cov, width):
    from matplotlib.patheffects import withStroke
    from src import metrics
    style.apply()
    BLUE, VERM, PURP = "#0072B2", "#D55E00", "#762A83"
    IDEAL = style.DISEASE["dengue"]
    lv = np.asarray(metrics.QUANTILE_LEVELS, float)

    fig = plt.figure(figsize=(9.8, 6.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.80], hspace=.42, wspace=.30,
                          left=.085, right=.955, top=.885, bottom=.085)
    a0, a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    pit_h1 = np.asarray(pit_h1, float)
    n = pit_h1.size
    a0.hist(pit_h1, bins=10, range=(0, 1), color=BLUE, alpha=.55, edgecolor="white", lw=.8)
    rng = np.random.default_rng(config.SEED)
    def perfect_pit(k):
        mu = rng.uniform(20, 300, k)
        yy = rng.normal(mu, 40.0)
        Q = mu[:, None] + 40.0 * np.array([-1.645, -0.674, 0.0, 0.674, 1.645])[None, :]
        return metrics.pit_values(yy, Q)
    sim = np.array([np.histogram(perfect_pit(n), bins=10, range=(0, 1))[0] for _ in range(400)])
    lo, hi = np.percentile(sim, [2.5, 97.5], axis=0)
    e = np.linspace(0, 1, 11)
    for b in (lo, hi):
        a0.step(e, np.r_[b, b[-1]], where="post", color=style.INK["text2"], lw=.9,
                ls=(0, (3, 2)), alpha=.85, zorder=5)
    a0.axhline(n / 10, color=IDEAL, lw=1.5, zorder=6,
               path_effects=[withStroke(linewidth=3.4, foreground="white")])
    style.tidy(a0); panel_letter(a0, "A")
    a0.set_xlabel("Probability integral transform (1-week test forecast)"); a0.set_ylabel("Count")

    for hh, mk, cc in [(1, "o", BLUE), (4, "s", VERM), (13, "^", PURP)]:
        a1.plot(lv, np.asarray(cov[hh], float), marker=mk, color=cc, lw=1.8, ms=5.5,
                mfc="white", mew=1.4, solid_capstyle="round", zorder=3)
    a1.plot([0, 1], [0, 1], color=style.REF, lw=1.4, ls=(0, (5, 3)), zorder=2)
    a1.annotate("Perfect calibration", xy=(.46, .46), xytext=(.58, .22), ha="left", va="center",
                fontsize=9.0, color=style.INK["text2"],
                arrowprops=dict(arrowstyle="-", color=style.REF, lw=.6, ls=(0, (1, 2)), shrinkA=3, shrinkB=3))
    style.tidy(a1); panel_letter(a1, "B")
    a1.set_xlabel("Nominal quantile level"); a1.set_ylabel("Empirical coverage (test period)")
    a1.set_xlim(0, 1); a1.set_ylim(0, 1)

    H = np.asarray(config.HORIZONS, float)
    width = np.asarray(width, float)
    a2.plot(H, width, "-", color=style.INK["text"], lw=1.9, solid_capstyle="round", zorder=3)
    a2.plot(H, width, "o", color=style.INK["text"], ms=5.0, mfc="white", mew=1.4, zorder=4)
    style.tidy(a2); panel_letter(a2, "C")
    a2.set_xlabel("Forecast horizon (weeks)"); a2.set_ylabel("90% interval width (test period, cases)")
    a2.set_xticks([1, 4, 8, 13]); a2.set_xlim(.5, 13.5)

    abox = a0.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": IDEAL, "label": "Uniform reference"},
        {"kind": "dashband", "color": style.INK["text2"], "label": "Perfect forecaster's spread"},
    ], y=style.strip_y(fig, abox), x0=abox.x0, x1=abox.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    bbox = a1.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": BLUE, "marker": "o", "label": "1 week"},
        {"kind": "line", "color": VERM, "marker": "s", "label": "4 weeks"},
        {"kind": "line", "color": PURP, "marker": "^", "label": "13 weeks"},
    ], y=style.strip_y(fig, bbox), x0=bbox.x0, x1=bbox.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


def rel_lum(rgb):
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return .2126 * f(rgb[0]) + .7152 * f(rgb[1]) + .0722 * f(rgb[2])


def fig09_outbreak_discrimination(disc, roc, pr, cm, base_rate):
    style.apply()
    HS = [1, 4, 13]
    styles = ["-", (0, (4, 2)), (0, (5, 1, 1, 1))]
    shade = ["#0072B2", "#D55E00", "#762A83"]
    MET = "#009E73"

    fig = plt.figure(figsize=(9.7, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.12], hspace=.60, wspace=.38,
                          left=.075, right=.965, top=.885, bottom=.085)
    a_s = fig.add_subplot(gs[0, :])
    ax = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]

    h = np.asarray(disc["h"], float)
    a_s.plot(h, np.asarray(disc["auroc"], float), color=MET, lw=2.0, solid_capstyle="round", zorder=3)
    a_s.plot(h, np.asarray(disc["auprc"], float), color=MET, lw=2.0, ls=(0, (4, 2)), zorder=3)
    for yv in (0.5, base_rate):
        a_s.axhline(yv, color=style.REF, lw=1.4, ls=(0, (5, 3)), zorder=1)
    style.tidy(a_s); panel_letter(a_s, "A")
    a_s.set_xlabel("Forecast horizon (weeks)"); a_s.set_ylabel("Discrimination")
    a_s.set_xticks([1, 4, 8, 13]); a_s.set_xlim(.5, 13.5); a_s.set_ylim(0, 1.0)
    ab = a_s.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": MET, "lw": 2.0, "label": "AUC"},
        {"kind": "line", "color": MET, "ls": (0, (4, 2)), "lw": 2.0, "label": "AUPRC"},
        {"kind": "line", "color": style.REF, "ls": (0, (5, 3)), "lw": 1.4,
         "label": "Chance benchmark (AUC 0.5; AUPRC = base rate)"},
    ], y=style.strip_y(fig, ab), x0=ab.x0, x1=ab.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)

    for horizon, ls, cc in zip(HS, styles, shade):
        fpr, tpr = roc[horizon]
        ax[0].plot(fpr, tpr, ls=ls, color=cc, lw=1.7)
    ax[0].plot([0, 1], [0, 1], color=style.REF, lw=1.4, ls=(0, (5, 3)))
    style.tidy(ax[0]); panel_letter(ax[0], "B")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1.02)

    for horizon, ls, cc in zip(HS, styles, shade):
        rec, prec = pr[horizon]
        ax[1].plot(rec, prec, ls=ls, color=cc, lw=1.7)
    ax[1].axhline(base_rate, color=style.REF, lw=1.4, ls=(0, (5, 3)))
    style.tidy(ax[1]); panel_letter(ax[1], "C")
    ax[1].set_xlabel("Recall (sensitivity)"); ax[1].set_ylabel("Precision")
    ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1.02)

    cm = np.asarray(cm, float)
    ax[2].imshow(cm, cmap=style.SEQ_BLUEGREEN, vmin=0, vmax=1, aspect="auto")
    for i in range(2):
        for j in range(2):
            L = rel_lum(style.SEQ_BLUEGREEN(cm[i, j])[:3])
            on_white, on_ink = 1.05 / (L + .05), (L + .05) / (rel_lum((.102,) * 3) + .05)
            ax[2].text(j, i, f"{cm[i, j]*100:.0f}%", ha="center", va="center", fontsize=11,
                       color="white" if on_white > on_ink else style.INK["text"])
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["No alert", "Alert"])
    ax[2].set_yticks([0, 1]); ax[2].set_yticklabels(["Below threshold", "Above threshold"])
    ax[2].set_xlabel("Forecast, 1 week ahead")
    for spine in ax[2].spines.values():
        spine.set_visible(False)
    ax[2].grid(False); ax[2].tick_params(length=0); panel_letter(ax[2], "D")

    bb, cb = ax[0].get_position(), ax[1].get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": shade[i], "ls": styles[i], "lw": 1.7,
         "label": f"{horizon} week" + ("s" if horizon > 1 else "")}
        for i, horizon in enumerate(HS)
    ] + [
        {"kind": "line", "color": style.REF, "ls": (0, (5, 3)), "lw": 1.4, "label": "Chance benchmark"},
    ], y=style.strip_y(fig, bb), x0=bb.x0, x1=cb.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


def fig10_operational(a, thr, warn, terc):
    style.apply()
    H1, H4, H13 = "#0072B2", "#D55E00", "#762A83"
    SENS = "#009E73"
    A_OUT, A_IN = .14, .26
    REF_LS, REF_LW = (0, (5, 3)), 1.4

    fig = plt.figure(figsize=(9.7, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12], hspace=.60, wspace=.38,
                          left=.075, right=.965, top=.885, bottom=.085)
    a0 = fig.add_subplot(gs[0, :]); a1 = fig.add_subplot(gs[1, 0]); a2 = fig.add_subplot(gs[1, 1])

    x = pd.to_datetime(a["week_start"])
    a0.fill_between(x, a["q05"], a["q95"], color=H1, alpha=A_OUT, lw=0)
    a0.fill_between(x, a["q25"], a["q75"], color=H1, alpha=A_IN, lw=0)
    a0.plot(x, a["q50"], color=H1, lw=1.6, ls=(0, (4, 2)))
    a0.plot(x, a["y_true"], color=style.INK["text"], lw=1.1)
    a0.axhline(thr, color=style.REF, lw=REF_LW, ls=REF_LS)
    a0.set_xlim(x.min(), x.max())
    style.tidy(a0); panel_letter(a0, "A")
    a0.set_xlabel("Week"); a0.set_ylabel("Dengue cases")
    ticks = [pd.Timestamp(t) for t in ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01")]
    a0.set_xticks(ticks); a0.set_xticklabels(["Jan\n2024", "Jul", "Jan\n2025", "Jul"])

    HUE = {1: H1, 4: H4, 13: H13}
    DASH = {1: "solid", 4: (0, (4, 2)), 13: (0, (5, 1, 1, 1))}
    a1.axhline(1.0, color=style.REF, lw=REF_LW, ls=REF_LS, zorder=1)
    for hh in (13, 4, 1):
        k, S = warn[hh]
        k = np.asarray(k, float); S = np.asarray(S, float)
        a1.step(np.r_[k, k[-1] + 1], np.r_[S, 0.0], where="pre", color=HUE[hh], lw=1.7,
                ls=DASH[hh], solid_capstyle="round", zorder=3)
        a1.plot(k, S, "o", ms=3.2, color=HUE[hh], mec="white", mew=.5, zorder=4)
    a1.annotate("All exceedances", xy=(14.0, 1.005), ha="right", va="bottom",
                fontsize=9.0, color=style.INK["text2"], annotation_clip=False)
    a1.set_xlim(-.4, 14.3); a1.set_ylim(0, 1.13)
    a1.set_xticks([0, 4, 8, 12]); a1.set_yticks([0, .25, .5, .75, 1.0])
    style.tidy(a1); panel_letter(a1, "B")
    a1.set_xlabel("Required warning (weeks)"); a1.set_ylabel("Exceedances warned this early")

    xs = np.arange(3); w = .34
    a2.bar(xs - w / 2, terc["sens"], width=w, color=SENS, edgecolor="white", lw=.8)
    a2.bar(xs + w / 2, terc["spec"], width=w, color=SENS, hatch="///", edgecolor="white", lw=.8)
    a2.set_xticks(xs); a2.set_xticklabels(["Low", "Medium", "High"]); a2.set_ylim(0, 1)
    style.tidy(a2); panel_letter(a2, "C")
    a2.set_xlabel("Provincial incidence tercile"); a2.set_ylabel("Proportion (1 week ahead)")

    ab = a0.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": style.INK["text"], "lw": 1.1, "label": "Observed"},
        {"kind": "line", "color": H1, "ls": (0, (4, 2)), "lw": 1.6, "label": "Median forecast, 1 week ahead"},
        {"kind": "patches", "colors": [over(H1, A_IN, ow(H1, A_OUT)), ow(H1, A_OUT)],
         "label": "50% / 90% interval"},
        {"kind": "line", "color": style.REF, "ls": REF_LS, "lw": REF_LW, "label": "Weekly threshold (90th pct)"},
    ], y=style.strip_y(fig, ab), x0=ab.x0, x1=ab.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    bb = a1.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": H1, "lw": 1.7, "label": "1 week"},
        {"kind": "line", "color": H4, "ls": (0, (4, 2)), "lw": 1.7, "label": "4 weeks"},
        {"kind": "line", "color": H13, "ls": (0, (5, 1, 1, 1)), "lw": 1.7, "label": "13 weeks"},
    ], y=style.strip_y(fig, bb), x0=bb.x0, x1=bb.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    cb = a2.get_position()
    style.legend_bar(fig, [
        {"kind": "patch", "color": SENS, "label": "Sensitivity"},
        {"kind": "patch", "color": SENS, "hatch": "///", "label": "Specificity"},
    ], y=style.strip_y(fig, cb), x0=cb.x0, x1=cb.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


def fig08_exposure_response(pdp, rug):
    style.apply()
    TEMP, HUMID, RAIN = "#D55E00", "#009E73", "#0072B2"
    SPEC = [("temp_mean", TEMP, "Mean temperature (°C)", "A"),
            ("rh_mean", HUMID, "Mean relative humidity (%)", "B"),
            ("total_precip_mm", RAIN, "Total weekly rainfall (mm)", "C")]

    fig = plt.figure(figsize=(9.8, 7.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.06], hspace=.62, wspace=.10,
                          left=.085, right=.965, top=.870, bottom=.080)
    a_t = fig.add_subplot(gs[0, 0]); a_h = fig.add_subplot(gs[0, 1], sharey=a_t)
    a_r = fig.add_subplot(gs[1, :], sharey=a_t)
    axes = {"temp_mean": a_t, "rh_mean": a_h, "total_precip_mm": a_r}

    lo_all = float(pdp["lo"].min()); hi_all = float(pdp["hi"].max())
    pad = 0.06 * (hi_all - lo_all)
    ylo, yhi = lo_all - pad, hi_all + pad
    rug_y = ylo + 0.03 * (yhi - ylo)

    for drv, c, xl, L in SPEC:
        ax = axes[drv]
        g = pdp[pdp["driver"] == drv].sort_values("x_physical")
        x = g["x_physical"].to_numpy(); y = g["effect"].to_numpy()
        ax.fill_between(x, g["lo"].to_numpy(), g["hi"].to_numpy(), color=c, alpha=.16, lw=0)
        ax.plot(x, y, color=c, lw=2.2, solid_capstyle="round", zorder=3)
        ax.axhline(0, color=style.INK["spine"], lw=.7, zorder=1)
        rv = rug[rug["driver"] == drv]["value"].to_numpy()
        ax.plot(rv, np.full(len(rv), rug_y), "|", color=style.INK["text2"], ms=5, alpha=.55, clip_on=False)
        style.tidy(ax); panel_letter(ax, L); ax.set_xlabel(xl)
        if drv == "total_precip_mm":
            pk = int(np.argmax(y))
            style.peak_ring(ax, x[pk], y[pk], style.INK["text"], s=70)
    a_t.set_ylabel("Partial effect on dengue (log scale)")
    a_r.set_ylabel("Partial effect on dengue (log scale)")
    a_t.set_ylim(ylo, yhi)
    plt.setp(a_h.get_yticklabels(), visible=False)

    tb, hb = a_t.get_position(), a_h.get_position()
    style.legend_bar(fig, [
        {"kind": "lines", "colors": [TEMP, HUMID], "label": "Mean across province-weeks"},
        {"kind": "patches", "colors": [ow(TEMP, .16), ow(HUMID, .16)], "label": "95% bootstrap band"},
        {"kind": "rug", "color": style.INK["text2"], "label": "Observed distribution"},
        {"kind": "line", "color": style.INK["spine"], "lw": .7, "label": "No effect"},
    ], y=style.strip_y(fig, tb), x0=tb.x0, x1=hb.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    rb = a_r.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": RAIN, "label": "Mean across province-weeks"},
        {"kind": "patch", "color": ow(RAIN, .16), "label": "95% bootstrap band"},
        {"kind": "rug", "color": style.INK["text2"], "label": "Observed distribution"},
        {"kind": "line", "color": style.INK["spine"], "lw": .7, "label": "No effect"},
        {"kind": "ring", "color": style.INK["text"], "label": "Turning point"},
    ], y=style.strip_y(fig, rb), x0=rb.x0, x1=rb.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


def figS6_data_requirements(depth_h, depth_wis, depth_mae, dm_scope, region, perprov, cv_arms, logo):
    style.apply()
    INK = style.INK["text"]
    POOL, PER, REG = "#0072B2", "#D55E00", "#009E73"
    ACC = "#762A83"
    fig, axes = plt.subplots(4, 2, figsize=(9.6, 11.0))
    fig.subplots_adjust(top=0.930, bottom=0.052, left=0.078, right=0.985, hspace=0.52, wspace=0.26)
    (axA, axB), (axC, axD), (axE, axF), (axG, axH) = axes

    dm = depth_mae.sort_values("depth_years"); dw = depth_wis.sort_values("depth_years")
    best_mae = float(dm.mae.min())
    lower = (dm["diff_lo"].to_numpy(float) / best_mae) * 100
    upper = (dm["diff_hi"].to_numpy(float) / best_mae) * 100
    excess = (dm.mae / best_mae - 1) * 100
    axA.errorbar(dm.depth_years, excess, yerr=[excess - lower, upper - excess], fmt="none", ecolor=INK,
                 elinewidth=1.2, capsize=3.0, capthick=1.2, zorder=2)
    axA.plot(dm.depth_years, (dm.mae / dm.mae.min() - 1) * 100, color=INK, lw=2.0,
             marker="o", ms=5, mfc="white", mew=1.5, zorder=3)
    axA.plot(dw.depth_years, (dw.wis / dw.wis.min() - 1) * 100, color=ACC, lw=2.0, ls=(0, (4, 2)),
             marker="s", ms=4.5, mfc="white", mew=1.5)
    def elbow(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        xn = (x - x.min()) / np.ptp(x); yn = (y - y.min()) / np.ptp(y)
        num = np.abs((yn[-1] - yn[0]) * xn - (xn[-1] - xn[0]) * yn + xn[-1] * yn[0] - yn[-1] * xn[0])
        return float(x[np.argmax(num / np.hypot(yn[-1] - yn[0], xn[-1] - xn[0]))])
    e_mae = elbow(dm.depth_years, dm.mae)
    e_wis = elbow(dw.depth_years, dw.wis)
    if e_mae == e_wis:
        axA.axvline(e_mae, color=style.INK["text2"], lw=1.2, ls=(0, (1, 2)), zorder=1)
        axA.annotate(f"returns flatten, {e_mae:.0f} yr", xy=(e_mae, axA.get_ylim()[1]), xytext=(4, -2),
                     textcoords="offset points", ha="left", va="top", fontsize=7,
                     color=style.INK["text2"])
    axA.set_xlabel("Data depth (years)"); axA.set_ylabel("% above best")
    axA.set_xticks(list(config.DEPTHS_YEARS)); style.tidy(axA); panel_letter(axA, "A")

    axB.axhline(90, color=style.INK["text2"], lw=1.0, ls=(0, (3, 2)), zorder=2)
    axB.plot(dw.depth_years, dw.cov90, color=ACC, lw=2.0, marker="s", ms=4.5, mfc="white", mew=1.5, zorder=3)
    axB.set_xlabel("Data depth (years)"); axB.set_ylabel("90% interval coverage (%)")
    axB.set_xticks(list(config.DEPTHS_YEARS)); style.tidy(axB); panel_letter(axB, "B")

    pv = depth_h.pivot_table(index="horizon", columns="depth_years", values="mae")
    axC.plot(pv.index, (pv[4] / pv[8] - 1) * 100, color=INK, lw=2.0, marker="o", ms=5, mfc="white", mew=1.5)
    axC.set_xlabel("Forecast horizon (weeks)"); axC.set_ylabel("MAE penalty, 4 yr vs 8 yr (%)")
    axC.set_xticks([1, 4, 7, 10, 13]); style.tidy(axC); panel_letter(axC, "C")

    for tol, mk, ls in [(0.02, "s", (0, (4, 2))), (0.05, "o", "-")]:
        need = [int(pv.loc[h][pv.loc[h] <= pv.loc[h].min() * (1 + tol)].index.min())
                for h in sorted(pv.index)]
        axH.plot(sorted(pv.index), need, color=INK, lw=2.0, marker=mk, ms=5, mfc="white",
                 mew=1.5, ls=ls, zorder=3)
        if tol == 0.05:
            dep = [(h, n) for h, n in zip(sorted(pv.index), need)
                   if h in config.DEPLOYED_HORIZONS]
            axH.plot([h for h, _ in dep], [n for _, n in dep], "o", color=INK, ms=8, mew=0, zorder=4)
    axH.set_xlabel("Forecast horizon (weeks)"); axH.set_ylabel("Optimal data depth (years)")
    axH.set_xticks([1, 4, 7, 10, 13]); axH.set_yticks(list(config.DEPTHS_YEARS))
    axH.set_ylim(min(config.DEPTHS_YEARS) - 0.4, max(config.DEPTHS_YEARS) + 0.4)
    style.tidy(axH); panel_letter(axH, "H")

    wg = perprov.assign(s=perprov.mae * perprov.n).groupby(["province", "depth_years"]).agg(
        num=("s", "sum"), den=("n", "sum")).reset_index()
    wg["m"] = wg.num / wg.den
    cnt = wg.loc[wg.groupby("province").m.idxmin()].depth_years.value_counts().reindex(
        config.DEPTHS_YEARS, fill_value=0)
    axE.bar(cnt.index, cnt.to_numpy(), color=PER, width=0.68, zorder=2)
    axE.set_xlabel("Province's own best depth (years)"); axE.set_ylabel("Provinces")
    axE.set_xticks(list(config.DEPTHS_YEARS)); style.tidy(axE); panel_letter(axE, "E")

    def arm_label(a):
        tail = a.split(": ", 1)[1]
        if tail.startswith("per-province CV-selected"):
            return "Per-province\n(depth chosen by CV)"
        if tail.startswith("global "):
            return "Per-province\n(one " + tail[len("global "):] + " depth)"
        return tail

    lab = [arm_label(a) for a in cv_arms.arm]
    n_arms = len(cv_arms)
    col = [PER] * n_arms
    edge = ["none", INK, INK][:n_arms]
    axF.bar(range(n_arms), cv_arms.macro_mae, yerr=cv_arms.se, color=col, width=0.62,
            edgecolor=edge, linewidth=1.6, error_kw=dict(lw=1.2, capsize=3, ecolor=INK), zorder=2)
    axF.set_xticks(range(n_arms)); axF.set_xticklabels(lab, fontsize=7.5)
    axF.set_ylabel("Test-period macro MAE"); axF.set_ylim(0, float(cv_arms.macro_mae.max()) * 1.35)
    style.tidy(axF); panel_letter(axF, "F")

    w = dm_scope[dm_scope.loss == "wis"].sort_values("horizon")
    r = region.sort_values("horizon")
    axG.plot(w.horizon, w.mean_loss_all, color=POOL, lw=2.0, marker="o", ms=4.5, mfc="white", mew=1.4)
    axG.plot(r.horizon, r.region_wis, color=REG, lw=2.0, ls=(0, (1, 1.6)), marker="^", ms=4.5,
             mfc="white", mew=1.4)
    axG.plot(w.horizon, w.mean_loss_per, color=PER, lw=2.0, ls=(0, (4, 2)), marker="s", ms=4,
             mfc="white", mew=1.4)
    sig = w[w.allprov_sig_better]
    yl = axG.get_ylim()
    axG.plot(sig.horizon, np.full(len(sig), yl[0]), "v", color=POOL, ms=4, mew=0, clip_on=False)
    axG.set_ylim(yl)
    axG.set_xlabel("Forecast horizon (weeks)"); axG.set_ylabel("WIS")
    axG.set_xticks([1, 4, 7, 10, 13]); style.tidy(axG); panel_letter(axG, "G")

    lg = logo[logo.horizon == 1].set_index("group_dropped").pct_of_full
    order = lg.sort_values(ascending=True)
    import matplotlib.colors as mcolors
    ramp_map = mcolors.LinearSegmentedColormap.from_list("dengue", ["#F0C9C3", style.DISEASE["dengue"]])
    increase = order.to_numpy()
    shade_position = (np.log10(np.clip(increase, 0.05, None)) - np.log10(0.05)) / (np.log10(max(increase)) - np.log10(0.05))
    axD.barh(range(len(order)), increase, color=[ramp_map(x) for x in shade_position], height=0.66, zorder=2)
    axD.set_yticks(range(len(order))); axD.set_yticklabels(order.index, fontsize=7.5)
    axD.set_xscale("symlog", linthresh=1)
    axD.set_xlabel("OOF WIS increase when removed (%)")
    style.tidy(axD); panel_letter(axD, "D")

    bA = axA.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": INK, "marker": "o", "label": "MAE"},
        {"kind": "dashline", "color": ACC, "marker": "s", "label": "WIS"},
        {"kind": "errorbar", "color": INK, "label": "95% CI"},
    ], y=style.strip_y(fig, bA), x0=bA.x0, x1=bA.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    bF = axG.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": POOL, "marker": "o", "label": "All-province"},
        {"kind": "dashline", "color": REG, "marker": "^", "label": "Region"},
        {"kind": "dashline", "color": PER, "marker": "s", "label": "Per-province"},
    ], y=style.strip_y(fig, bF), x0=bF.x0, x1=bF.x1,
       fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    bH = axH.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": INK, "marker": "o", "label": "Within 5% of best"},
        {"kind": "dashline", "color": INK, "marker": "s", "label": "Within 2%"},
    ], y=style.strip_y(fig, bH), x0=bH.x0, x1=bH.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


def figS7_horizon_choice(hz):
    style.apply()
    INK = style.INK["text"]
    PREC, SENS = "#0072B2", "#D55E00"
    dep = hz[hz.horizon.isin(config.DEPLOYED_HORIZONS)]
    fig, (axA, axC) = plt.subplots(1, 2, figsize=(7.5, 3.5))
    fig.subplots_adjust(top=0.78, bottom=0.155, left=0.0943, right=0.9772, wspace=0.30)

    axA.axhspan(0, 0.5, color=style.INK["grid"], zorder=0)
    axA.axhline(0.5, color=style.INK["text2"], lw=1.0, ls=(0, (3, 2)), zorder=2)
    axA.plot(hz.horizon, hz.precision, color=PREC, lw=2.0, marker="o", ms=5, mfc="white", mew=1.5, zorder=3)
    axA.plot(hz.horizon, hz.sensitivity, color=SENS, lw=2.0, ls=(0, (4, 2)), marker="s", ms=4.5,
             mfc="white", mew=1.5, zorder=3)
    axA.plot(dep.horizon, dep.precision, "o", color=PREC, ms=8, mew=0, zorder=4)
    axA.set_xlabel("Forecast horizon (weeks)"); axA.set_ylabel("Alert precision / sensitivity")
    axA.set_ylim(0, 0.8); axA.set_xticks([1, 4, 7, 10, 13]); style.tidy(axA); panel_letter(axA, "A")

    c = hz.dropna(subset=["corr_with_prev_horizon"])
    axC.plot(c.horizon, c.corr_with_prev_horizon, color=INK, lw=2.0, marker="o", ms=5,
             mfc="white", mew=1.5, zorder=3)
    axC.set_xlabel("Forecast horizon (weeks)"); axC.set_ylabel("Correlation with previous horizon")
    axC.set_ylim(0.90, 1.0); axC.set_xticks([1, 4, 7, 10, 13]); style.tidy(axC); panel_letter(axC, "B")

    axA.annotate("majority false alarm", xy=(13, 0.25), ha="right", va="center",
                 fontsize=7, color=style.INK["text2"])
    axA.annotate("deployed", xy=(1, float(dep.precision.max())), xytext=(6, 6),
                 textcoords="offset points", fontsize=7.5, color=PREC, va="bottom")
    bA = axA.get_position()
    style.legend_bar(fig, [
        {"kind": "line", "color": PREC, "marker": "o", "label": "Precision"},
        {"kind": "dashline", "color": SENS, "marker": "s", "label": "Sensitivity"},
    ], y=style.strip_y(fig, bA), x0=bA.x0, x1=bA.x1, fontsize=style.FS_LEGEND, h_in=style.STRIP_IN)
    return fig


F11_COL = {"random_forest": "#0072B2", "ens_mldl": "#111111", "ens_all": "#111111",
            "quantile_lgbm": "#56B4E9", "lightgbm": "#009E73", "xgboost": "#E69F00",
            "lstm": "#D55E00", "ann": "#CC79A7", "bayes": "#762A83", "nb_glm": "#8C510A",
            "seasonal_median": "#555555", "random_walk": "#8C8C8C", "seasonal_naive": "#C0392B"}
F11_LS = {"random_forest": "-", "ens_mldl": "-", "ens_all": "--", "quantile_lgbm": ":",
           "lightgbm": "--", "xgboost": "-.", "lstm": "-", "ann": "--", "bayes": "--",
           "nb_glm": "-.", "seasonal_median": "-",
           "random_walk": (0, (1, 1.4)), "seasonal_naive": (0, (6, 1.4, 1, 1.4, 1, 1.4))}
F11_MK = {"random_forest": "o", "ens_mldl": "D", "ens_all": "s", "quantile_lgbm": "^",
           "lightgbm": "v", "xgboost": "P", "lstm": "o", "ann": "s", "bayes": "d",
           "nb_glm": "v", "seasonal_median": "o", "random_walk": "x", "seasonal_naive": "+"}
F11_BOLD = ("random_forest", "ens_mldl")
F11_PROB = ("nb_glm", "bayes", "ann", "lstm", "quantile_lgbm", "ens_all", "ens_mldl",
             "random_forest")
def f11_check_range(piv, models, D, lo, hi, panel):
    v = piv.loc[models, D].stack()
    bad = v[(v < lo) | (v > hi)]
    if len(bad):
        raise ValueError(f"fig11 panel {panel}: {len(bad)} cell(s) outside the axis [{lo}, {hi}] "
                         f"{bad.to_dict()}; widen the axis")


DEPTH_GAP = 0.224


def align_depth_gaps(fig, strip=None, gap=DEPTH_GAP, tol=0.01):
    def measure():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        inv = fig.dpi_scale_trans.inverted()
        return r, inv, (lambda o: o.get_window_extent(r).transformed(inv))

    W, H = fig.get_size_inches()
    r, inv, ext = measure()
    panels = [a for a in fig.axes if any(t.get_text() for t in a.get_xticklabels())
              and any(t.get_text() for t in a.get_yticklabels())]

    def tick_edges(a):
        return (min(ext(t).y0 for t in a.get_xticklabels() if t.get_text()),
                min(ext(t).x0 for t in a.get_yticklabels() if t.get_text()))

    for a in panels:
        xt, yt = tick_edges(a)
        if a.xaxis.get_label().get_text():
            a.xaxis.labelpad += (gap - (xt - ext(a.xaxis.get_label()).y1)) * 72.0
        if a.yaxis.get_label().get_text():
            a.yaxis.labelpad += (gap - (yt - ext(a.yaxis.get_label()).x1)) * 72.0

    r, inv, ext = measure()
    if fig.texts:
        bot = min(panels, key=lambda a: a.get_position().y0)
        left = min(panels, key=lambda a: a.get_position().x0)
        xt, _ = tick_edges(bot)
        _, yt = tick_edges(left)
        untagged = [x.get_text() for x in fig.texts if getattr(x, "shared_axis", None) not in ("x", "y")]
        if untagged:
            raise ValueError(f"figure-level text with no shared_axis role; "
                             f"{untagged}. Tag it 'x' or 'y' or this helper will not place it.")
        for t in fig.texts:
            if t.shared_axis == "x":
                t.set_y(t.get_position()[1] + ((xt - gap) - ext(t).y1) / H)
            else:
                t.set_x(t.get_position()[0] + ((yt - gap) - ext(t).x1) / W)

    def header_top(a):
        heads = [ext(t).y1 for t in a.texts if t.get_text()]
        return max(heads + [a.get_position().y1 * H])

    r, inv, ext = measure()
    for a in fig.axes:
        leg = a.get_legend()
        anchor = getattr(leg, "panel_anchor", None) if leg is not None else None
        if anchor is None:
            continue
        xc, yb = anchor
        yb += (gap - (ext(leg).y0 - header_top(a))) / H
        leg.set_bbox_to_anchor((xc, yb), transform=fig.transFigure)
        leg.panel_anchor = (xc, yb)
    strip_gap = None
    if strip is not None:
        r, inv, ext = measure()
        ink = list(strip.texts) + list(strip.lines) + list(strip.patches)
        if ink:
            below = max(header_top(a) for a in panels
                        if a.get_position().y1 < strip.get_position().y0)
            strip_gap = min(ext(c).y0 for c in ink) - below

    r, inv, ext = measure()
    bad = []
    for a in panels:
        xt, yt = tick_edges(a)
        if a.xaxis.get_label().get_text():
            bad.append(("x-label", xt - ext(a.xaxis.get_label()).y1))
        if a.yaxis.get_label().get_text():
            bad.append(("y-label", yt - ext(a.yaxis.get_label()).x1))
        if a.get_legend() is not None and getattr(a.get_legend(), "panel_anchor", None):
            bad.append(("key", ext(a.get_legend()).y0 - header_top(a)))
    for t in fig.texts:
        if t.shared_axis == "x":
            bad.append(("shared x-label",
                        tick_edges(min(panels, key=lambda a: a.get_position().y0))[0] - ext(t).y1))
        else:
            bad.append(("shared y-label",
                        tick_edges(min(panels, key=lambda a: a.get_position().x0))[1] - ext(t).x1))
    if strip_gap is not None:
        bad.append(("legend_bar strip", strip_gap))
    off = [(w, g) for w, g in bad if abs(g - gap) > tol]
    if off:
        raise ValueError(f"{len(off)} separation(s) missed {gap}in by more than "
                         f"{tol}in: {[(w, round(g, 4)) for w, g in off]}")


def depth_band(first, deployed):
    return (int(first["mae_knee5"].value_counts().idxmax()),
            int(first.loc[deployed, "mae_knee5"]))


F11_KEY_FS = 7.2


def f11_key(fig, ax, models, extra=None, ncol=2, fs=F11_KEY_FS, span=None):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=F11_COL[m], ls=F11_LS[m], marker=F11_MK[m],
                      lw=2.2 if m in F11_BOLD else 1.4, ms=4.6, mfc="white",
                      mec=F11_COL[m], mew=1.1, label=F4_NAME[m])
               for m in models]
    if extra:
        handles += extra
    boxes = [a.get_position() for a in (span or (ax,))]
    bbox = ax.get_position()
    xc = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
    yb = style.strip_y(fig, bbox)
    leg = ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(xc, yb),
                    bbox_transform=fig.transFigure, ncol=ncol, frameon=False, fontsize=fs,
                    handlelength=2.2, handletextpad=0.5, columnspacing=1.0, labelspacing=0.42,
                    borderpad=0.0)
    leg.panel_anchor = (xc, yb)
    return leg


def f11_draw(ax, piv, models, D, value="mae"):
    for m in models:
        y = piv.loc[m, D].to_numpy(float)
        ax.plot(D, y, color=F11_COL[m], ls=F11_LS[m], lw=2.2 if m in F11_BOLD else 1.4,
                marker=F11_MK[m], ms=4.6 if m in F11_BOLD else 3.6, mfc="white",
                mec=F11_COL[m], mew=1.1, solid_capstyle="round",
                zorder=6 if m in F11_BOLD else 3)


def fig11_depth_by_model(tie: pd.DataFrame, byh: pd.DataFrame = None, lit: pd.DataFrame = None,
                         deployed: str = "random_forest"):
    from matplotlib.patches import Patch
    style.apply()
    D = sorted(tie["depth_years"].unique())
    first = tie.groupby("model").first()
    order = tie[tie.depth_years == max(D)].sort_values("mae")["model"].tolist()

    mae = tie.pivot(index="model", columns="depth_years", values="mae")
    wis = tie.pivot(index="model", columns="depth_years", values="wis")

    band_lo, band_hi = depth_band(first, deployed)
    BAND = "#EBF3F9"

    from matplotlib.ticker import NullFormatter, ScalarFormatter
    FIG_W = 9.5
    TOP_PAD, BOT_PAD = 0.08, 0.10
    AXIS_H, XLABEL_H = 2.35, 0.40
    LEFT_MARGIN, MID_MARGIN, RIGHT_PAD = 0.78, 0.86, 0.16
    PANEL_W = (FIG_W - LEFT_MARGIN - MID_MARGIN - RIGHT_PAD) / 2
    KEY_H = 0.24

    ax_top = TOP_PAD + KEY_H + DEPTH_GAP + 0.13
    ax_bot = ax_top + AXIS_H
    FIG_H = ax_bot + XLABEL_H + BOT_PAD

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    gsA = fig.add_gridspec(1, 1, left=LEFT_MARGIN / FIG_W,
                           right=(LEFT_MARGIN + PANEL_W) / FIG_W,
                           top=1 - ax_top / FIG_H, bottom=1 - ax_bot / FIG_H)
    axA = fig.add_subplot(gsA[0, 0])
    gsB = fig.add_gridspec(1, 1, left=(LEFT_MARGIN + PANEL_W + MID_MARGIN) / FIG_W,
                           right=1 - RIGHT_PAD / FIG_W,
                           top=1 - ax_top / FIG_H, bottom=1 - ax_bot / FIG_H)
    axB = fig.add_subplot(gsB[0, 0])
    def band_swatch():
        return Patch(facecolor=BAND, edgecolor="none",
                         label="Optimum across models")

    axA.axvspan(band_lo, band_hi, color=BAND, zorder=0)
    plot_mae = mae
    f11_draw(axA, plot_mae, order, D)
    axA.set_yscale("log")
    A_LO, A_HI = 8.2, 34.0
    axA.set_xlim(.6, 8.4); axA.set_ylim(A_LO, A_HI); axA.set_xticks(D)
    f11_check_range(plot_mae, order, D, A_LO, A_HI, "A")
    axA.set_yticks([9, 12, 16, 22, 30])
    axA.get_yaxis().set_major_formatter(ScalarFormatter())
    axA.get_yaxis().set_minor_formatter(NullFormatter())
    style.tidy(axA); panel_letter(axA, "A")
    axA.set_xlabel("Data depth (years)")
    axA.set_ylabel("Test MAE (cases/week), log")

    axB.axvspan(band_lo, band_hi, color=BAND, zorder=0)
    pmods = [m for m in order if m in F11_PROB]
    plot_wis = wis
    f11_draw(axB, plot_wis, pmods, D)
    B_LO, B_HI = 5.8, 27.0
    axB.set_xlim(.6, 8.4); axB.set_xticks(D); axB.set_ylim(B_LO, B_HI)
    f11_check_range(plot_wis, pmods, D, B_LO, B_HI, "B")
    axB.set_yticks([8, 14, 20, 26])
    style.tidy(axB); panel_letter(axB, "B")
    axB.set_xlabel("Data depth (years)")
    axB.set_ylabel("Test WIS (cases/week)")
    shared = pmods + [m for m in order if m not in pmods]
    f11_key(fig, axA, shared, extra=[band_swatch()], ncol=7, span=(axA, axB))
    align_depth_gaps(fig)
    return fig


F12_MASK_ABOVE = 100.0
F12_NCOL = 3
ROSTER = ("seasonal_median", "seasonal_naive", "random_walk", "nb_glm", "bayes", "random_forest",
           "lightgbm", "xgboost", "quantile_lgbm", "lstm", "ann", "ens_mldl", "ens_all")

F12_REF = "seasonal_median"
F12_H = (
    (1,  "#0072B2", "-",               "o"),
    (2,  "#C58300", (0, (5, 1.6)),     "s"),
    (4,  "#8C4D77", (0, (1, 1.4)),     "^"),
    (8,  "#009E73", (0, (5, 1, 1, 1)), "D"),
    (13, "#C0392B", (0, (3, 1.4)),     "v"),
)

def fig12_depth_grid(tie: pd.DataFrame, byh: pd.DataFrame, deployed: str = "random_forest",
                     value: str = "mae"):
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    style.apply()
    D = sorted(tie["depth_years"].unique())
    first = tie.groupby("model").first()
    order = [m for m in ROSTER if m != F12_REF]
    if value == "wis":
        order = [m for m in order if byh.loc[byh.model == m, "wis"].notna().any()]

    band_lo, band_hi = depth_band(first, deployed)
    BAND = "#EBF3F9"

    raw = byh.pivot_table(index=["model", "horizon"], columns="depth_years", values=value)
    grid = raw.mask(raw > F12_MASK_ABOVE)
    R = grid.loc[[(F12_REF, h) for h, _, _, _ in F12_H]]
    drawn = grid.loc[[(m, h) for m in order for h, _, _, _ in F12_H]].to_numpy(dtype=float)
    drawn = drawn[~pd.isna(drawn)]
    lo = float(min(drawn.min(), R.to_numpy(float).min()))
    hi = float(max(drawn.max(), R.to_numpy(float).max()))

    n = len(order)
    nrow = -(-n // F12_NCOL)

    PW, PH = 2.30, 1.56
    LEFT, RIGHT, BOT = 0.62, 0.16, 0.76
    WS, HS = 0.50, 0.56
    KEY_H = 0.21
    KEY_ROWS = 2
    TOP_PAD = 0.09
    FIG_W = LEFT + F12_NCOL * PW + (F12_NCOL - 1) * WS + RIGHT
    HEADER_RISE, KEY_INK_INSET = 0.205, 0.055
    grid_top = TOP_PAD + KEY_ROWS * KEY_H + DEPTH_GAP + HEADER_RISE - KEY_INK_INSET
    FIG_H = grid_top + nrow * PH + (nrow - 1) * HS + BOT
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    for i, m in enumerate(order):
        r, c = divmod(i, F12_NCOL)
        x0 = (LEFT + c * (PW + WS)) / FIG_W
        y1 = 1 - (grid_top + r * (PH + HS)) / FIG_H
        ax = fig.add_axes([x0, y1 - PH / FIG_H, PW / FIG_W, PH / FIG_H])
        ax.axvspan(band_lo, band_hi, color=BAND, zorder=0)
        for h, col, _, _ in F12_H:
            ax.plot(D, grid.loc[(F12_REF, h), D].to_numpy(float), color=ow(col, 0.22), lw=2.0,
                    zorder=0.5, solid_capstyle="round")
        for h, col, ls, mk in F12_H:
            ax.plot(D, grid.loc[(m, h), D].to_numpy(float), color=col, ls=ls, lw=1.35,
                    marker=mk, ms=3.6, mfc="white", mec=col, mew=1.0,
                    solid_capstyle="round", zorder=3)
            for d in D:
                if pd.isna(grid.loc[(m, h), d]) and pd.notna(raw.loc[(m, h), d]):
                    ax.plot([d], [1.0], marker="^", ms=4.4, color=col, mfc=col, mec="white",
                            mew=0.6, transform=ax.get_xaxis_transform(), clip_on=False, zorder=6)
                    ax.annotate("off scale", xy=(d, 1.0), xycoords=ax.get_xaxis_transform(),
                                xytext=(4, -0.5), textcoords="offset points", ha="left", va="top",
                                fontsize=6.0, color=style.INK["text2"], zorder=6)
        knee = int(first.loc[m, "mae_knee5"])
        ax.axvline(knee, color=style.INK["text2"], lw=0.9, ls=(0, (3, 2)), zorder=1.5)
        ax.set_yscale("log")
        ax.set_xlim(0.6, 8.4); ax.set_ylim(lo * 0.90, hi * 1.12)
        ax.set_xticks(D)
        ax.set_yticks([5, 10, 20, 40])
        ax.get_yaxis().set_major_formatter(ScalarFormatter())
        ax.get_yaxis().set_minor_formatter(NullFormatter())
        style.tidy(ax)
        panel_letter(ax, chr(ord("A") + i))
        ax.text(0.5, 1.05, F4_NAME[m], transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.0, color=style.INK["text"])
        ax.tick_params(labelsize=7.4)

    grid_w = F12_NCOL * PW + (F12_NCOL - 1) * WS
    grid_h = nrow * PH + (nrow - 1) * HS
    fig.text((LEFT + grid_w / 2) / FIG_W, (BOT - 0.40) / FIG_H, "Data depth (years)",
             ha="center", va="top", fontsize=9.0, color=style.INK["text"]).shared_axis = "x"
    fig.text(0.12 / FIG_W, 1 - (grid_top + grid_h / 2) / FIG_H,
             f"Test {'WIS' if value == 'wis' else 'MAE (cases/week)'}, log",
             ha="center", va="center", rotation=90, fontsize=9.0,
             color=style.INK["text"]).shared_axis = "y"

    x0, x1 = LEFT / FIG_W, 1 - RIGHT / FIG_W
    series = [{"kind": "line", "color": col, "ls": ls, "marker": mk, "lw": 1.35,
               "label": f"{h} wk horizon"} for h, col, ls, mk in F12_H]
    marks = [{"kind": "patch", "color": BAND,
               "label": "Optimum across models"},
             {"kind": "dashline", "color": style.INK["text2"], "ls": (0, (3, 2)), "lw": 0.9,
              "label": "Optimum for this model"},
             {"kind": "lines", "colors": [ow(c, 0.22) for _, c, _, _ in F12_H],
              "label": "Seasonal median at each horizon"}]
    for k, part in enumerate((series, marks)):
        strip = style.legend_bar(fig, part, y=1 - (TOP_PAD + (k + 1) * KEY_H) / FIG_H,
                                 x0=x0, x1=x1, h_in=KEY_H, fontsize=7.6, gap=0.026)
    align_depth_gaps(fig, strip=strip)
    return fig


F13_NCOL = 3
F13_REF = "seasonal_median"
F13_BAND = "#EBF3F9"


def f13_doubling(H, y):
    tgt = 2 * y[0]
    k = next((j for j in range(1, len(y)) if y[j - 1] < tgt <= y[j]), None)
    if k is None:
        return None
    return float(H[k - 1] + (tgt - y[k - 1]) / (y[k] - y[k - 1]) * (H[k] - H[k - 1]))


def fig13_horizon_by_model(wis: pd.DataFrame):
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    style.apply()
    H = np.arange(1, wis.shape[1] + 1, dtype=float)
    ref = wis.loc[F13_REF].to_numpy(float)
    if set(ROSTER) != set(wis.index):
        raise ValueError(f"ROSTER and the score matrix disagree; only in roster: "
                         f"{sorted(set(ROSTER) - set(wis.index))}; only in matrix: "
                         f"{sorted(set(wis.index) - set(ROSTER))}")
    models = [m for m in ROSTER if m != F13_REF]
    W = wis.loc[models].to_numpy(float)

    lo = float(min(np.nanmin(W), np.nanmin(ref)))
    hi = float(max(np.nanmax(W), np.nanmax(ref)))

    n = len(models)
    nrow = -(-n // F13_NCOL)
    PW, PH = 2.30, 1.56
    LEFT, RIGHT, BOT = 0.62, 0.16, 0.76
    WS, HS = 0.50, 0.56
    KEY_H = 0.21
    TOP_PAD = 0.09
    HEADER_RISE, KEY_INK_INSET = 0.205, 0.055
    FIG_W = LEFT + F13_NCOL * PW + (F13_NCOL - 1) * WS + RIGHT
    grid_top = TOP_PAD + KEY_H + DEPTH_GAP + HEADER_RISE - KEY_INK_INSET
    FIG_H = grid_top + nrow * PH + (nrow - 1) * HS + BOT
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    dbl = {m: f13_doubling(H, W[i]) for i, m in enumerate(models)}
    dbl = {m: x for m, x in dbl.items() if x is not None}
    b_lo, b_hi = min(dbl.values()), max(dbl.values())
    crossings = {}
    for i, m in enumerate(models):
        r, c = divmod(i, F13_NCOL)
        x0 = (LEFT + c * (PW + WS)) / FIG_W
        y1 = 1 - (grid_top + r * (PH + HS)) / FIG_H
        ax = fig.add_axes([x0, y1 - PH / FIG_H, PW / FIG_W, PH / FIG_H])
        ax.axvspan(b_lo, b_hi, color=F13_BAND, zorder=0)
        ax.plot(H, ref, color=style.INK["hair"], lw=1.6, ls=(0, (5, 2.2)), zorder=1,
                dash_capstyle="round")
        ax.plot(H, W[i], color=F11_COL[m], lw=1.9, zorder=3, solid_capstyle="round")

        d = W[i] - ref
        k = next((j for j in range(1, len(d)) if d[j - 1] < 0 <= d[j]), None)
        if k is not None:
            f = -d[k - 1] / (d[k] - d[k - 1])
            xc = H[k - 1] + f * (H[k] - H[k - 1])
            crossings[m] = xc
            ax.plot([xc], [ref[k - 1] + f * (ref[k] - ref[k - 1])], marker="o", ms=5.2,
                    mfc="white", mec=style.INK["text2"], mew=1.4, zorder=5)

        if m in dbl:
            ax.axvline(dbl[m], color=style.INK["text2"], lw=0.9, ls=(0, (3, 2)), zorder=1.5)

        ax.set_yscale("log")
        ax.set_xlim(0.4, 13.6); ax.set_ylim(lo * 0.90, hi * 1.12)
        ax.set_xticks(H)
        ax.set_yticks([4, 8, 16])
        ax.get_yaxis().set_major_formatter(ScalarFormatter())
        ax.get_yaxis().set_minor_formatter(NullFormatter())
        style.tidy(ax)
        panel_letter(ax, chr(ord("A") + i))
        ax.text(0.5, 1.05, F4_NAME[m], transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.0, color=style.INK["text"])
        ax.tick_params(labelsize=7.4)

    grid_w = F13_NCOL * PW + (F13_NCOL - 1) * WS
    grid_h = nrow * PH + (nrow - 1) * HS
    fig.text((LEFT + grid_w / 2) / FIG_W, (BOT - 0.40) / FIG_H, "Forecast horizon (weeks)",
             ha="center", va="top", fontsize=9.0, color=style.INK["text"]).shared_axis = "x"
    fig.text(0.12 / FIG_W, 1 - (grid_top + grid_h / 2) / FIG_H, "Test WIS (cases/week), log",
             ha="center", va="center", rotation=90, fontsize=9.0,
             color=style.INK["text"]).shared_axis = "y"

    strip = style.legend_bar(
        fig,
        [{"kind": "patch", "color": F13_BAND,
          "label": "Error doubles across models"},
         {"kind": "dashline", "color": style.INK["text2"], "ls": (0, (3, 2)), "lw": 0.9,
          "label": "Error doubles for this model"},
         {"kind": "dashline", "color": style.INK["hair"], "ls": (0, (5, 2.2)), "lw": 1.6,
          "label": "Seasonal median reference"},
         {"kind": "ring", "color": style.INK["text2"], "marker": "o",
          "label": "Falls behind the reference"}],
        y=1 - (TOP_PAD + KEY_H) / FIG_H, x0=LEFT / FIG_W, x1=1 - RIGHT / FIG_W,
        h_in=KEY_H, fontsize=7.6, gap=0.026,
    )
    align_depth_gaps(fig, strip=strip)
    fig.crossings, fig.doubling, fig.models_drawn = crossings, dbl, models
    return fig
