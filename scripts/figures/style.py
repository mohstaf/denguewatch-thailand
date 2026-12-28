from __future__ import annotations

import os
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

from src import config

STRIP_IN = 0.17
FS_LEGEND = 9.5

GAP_IN = 0.32


def strip_y(fig, bbox):
    return bbox.y1 + GAP_IN / fig.get_size_inches()[1]

DISEASE = {"dengue": "#C0392B", "chikungunya": "#C58300", "hfmd": "#2980B9"}


PHASE = {"Pre-pandemic": "#009E73", "Pandemic": "#6A51A3", "Rebound": "#C0392B"}


INK = {"text": "#1A1A1A", "text2": "#555555", "grid": "#EAECEF",
       "shade": "#ECEEF1", "hair": "#B5B8BD", "hair2": "#C8CBD0",
       "band": "#F1F2F4", "spine": "#4D4D4D", "edge": "#FFFFFF"}

REF = "#555555"


WARM = LinearSegmentedColormap.from_list(
    "ews_warm", ["#FFF5EB", "#FED9A6", "#FDAE6B", "#F16913", "#B22222", "#400000"])
SEQ_BLUEGREEN = LinearSegmentedColormap.from_list(
    "ews_bluegreen", ["#F5FBF9", "#D6EFE8", "#A9DDD2", "#75C6B8", "#45A99B",
                      "#238B7E", "#0E6960", "#063F3B"])
SEQ_YELLOWGREEN = LinearSegmentedColormap.from_list(
    "ews_yellowgreen", ["#FFFFE5", "#F7FCB9", "#D9F0A3", "#ADDD8E", "#78C679", "#41AB5D",
                        "#238443", "#005A32"])
DIVERGING = LinearSegmentedColormap.from_list(
    "ews_diverging", ["#006E71", INK["band"], "#924300"])


def font_family():
    try:
        from matplotlib import font_manager as fm
        installed = {f.name for f in fm.fontManager.ttflist}
        for name in ("Inter", "Inter Tight"):
            if name in installed:
                return name
    except Exception:
        pass
    return "Arial"


def apply():
    mpl.rcParams.update({
        "font.family": font_family(), "font.weight": "normal",
        "axes.titleweight": "normal", "axes.labelweight": "normal",
        "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
        "legend.fontsize": 9, "legend.frameon": False,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#4D4D4D", "axes.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": "#4D4D4D", "ytick.color": "#4D4D4D", "text.color": INK["text"],
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": INK["grid"], "grid.linewidth": 0.5,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK["spine"])
        ax.spines[s].set_linewidth(0.8)
    if ax.images or any(type(c).__name__ == "QuadMesh" for c in ax.collections):
        ax.grid(visible=False)
    else:
        ax.grid(axis="y", color=INK["grid"], lw=0.5, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3, width=0.6, colors=INK["spine"], pad=4)


def peak_ring(ax, x, y, color, leader_to=None, s=80, marker="o"):
    if leader_to is not None:
        ax.annotate("", xy=(x, y), xytext=leader_to, xycoords="data",
                    textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=INK["hair"], lw=0.7,
                                    ls=(0, (1, 2))), zorder=4)
    ax.scatter([x], [y], s=s, marker=marker, facecolors="white", edgecolors=color,
               linewidths=1.6, zorder=6)


RING_MS, RING_MEW = 8.0, 1.5
RING_IN = (RING_MS + RING_MEW) / 72

BAND_ALPHA, LINE_LW = 0.18, 2.4


def over_white(color, alpha):
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(color)
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b)


def swatch(strip, x, kind, color=None, colors=None, w=0.026, marker=None, bh=0.44, ls=None,
            hatch=None, lw=None, sample=None, weight=None):
    import matplotlib.patches as mpatches
    yc = 0.5
    hh = bh / 2
    if kind == "line":
        with mpl.rc_context({"lines.scale_dashes": False}):
            strip.plot([x, x + w], [yc, yc], color=color, lw=lw or 2.4, ls=ls or "-",
                       solid_capstyle="butt" if ls else "round",
                       transform=strip.transAxes, clip_on=False)
    elif kind == "dashline":
        with mpl.rc_context({"lines.scale_dashes": False}):
            strip.plot([x, x + w], [yc, yc], color=color, lw=lw or 1.8, ls=ls or (0, (5, 3)),
                       transform=strip.transAxes, clip_on=False)
    elif kind == "text":
        strip.text(x + w / 2, yc, sample or "8.5", ha="center", va="center", fontsize=6.8,
                   fontweight=weight or "bold", color=color, transform=strip.transAxes,
                   clip_on=False)
    elif kind == "patch":
        strip.add_patch(mpatches.Rectangle((x, yc - hh), w, bh, facecolor=color,
                        edgecolor="none", transform=strip.transAxes, clip_on=False))
        if hatch:
            strip.add_patch(mpatches.Rectangle((x, yc - hh), w, bh, facecolor="none",
                            edgecolor="white", lw=0.0, hatch=hatch,
                            transform=strip.transAxes, clip_on=False))
        strip.add_patch(mpatches.Rectangle((x, yc - hh), w, bh, facecolor="none",
                        edgecolor=INK["hair"], lw=0.6, transform=strip.transAxes,
                        clip_on=False))
    elif kind == "linehatch":
        strip.add_patch(mpatches.Rectangle((x, yc - hh), w, bh, facecolor=color,
                        edgecolor="none", transform=strip.transAxes, clip_on=False))
        if hatch:
            strip.add_patch(mpatches.Rectangle((x, yc - hh), w, bh, facecolor="none",
                            edgecolor="white", lw=0.0, hatch=hatch,
                            transform=strip.transAxes, clip_on=False))
        with mpl.rc_context({"lines.scale_dashes": False}):
            strip.plot([x, x + w], [yc, yc], color=INK["text"], lw=lw or 1.6, ls=ls or "-",
                       solid_capstyle="butt" if ls else "round",
                       transform=strip.transAxes, clip_on=False)
        strip.add_patch(mpatches.Rectangle((x, yc - hh), w, bh, facecolor="none",
                        edgecolor=INK["hair"], lw=0.6, transform=strip.transAxes,
                        clip_on=False))
    elif kind == "dualpatch":
        c = colors[0]
        strip.add_patch(mpatches.Rectangle((x, yc - hh), w * 0.5, bh, facecolor=c,
                        alpha=0.9, edgecolor="none", transform=strip.transAxes, clip_on=False))
        strip.add_patch(mpatches.Rectangle((x + w * 0.5, yc - hh), w * 0.5, bh, facecolor=c,
                        alpha=0.32, edgecolor="none", transform=strip.transAxes, clip_on=False))
    elif kind == "dashband":
        for yy in (yc - hh, yc + hh):
            strip.plot([x, x + w], [yy, yy], color=color, lw=0.9, ls=(0, (3, 2)),
                       transform=strip.transAxes, clip_on=False)
    elif kind == "bandline":
        strip.add_patch(mpatches.Rectangle((x, yc - hh), w, bh, transform=strip.transAxes,
                                           facecolor=over_white(color, BAND_ALPHA),
                                           edgecolor="none", clip_on=False))
        with mpl.rc_context({"lines.scale_dashes": False}):
            strip.plot([x, x + w], [yc, yc], color=color, lw=lw or LINE_LW, ls=ls or "-",
                       solid_capstyle="butt" if ls else "round",
                       transform=strip.transAxes, clip_on=False)
        if marker:
            strip.plot([x + w / 2], [yc], marker=marker, ms=4.5, mfc="white", mec=color,
                       mew=1.3, transform=strip.transAxes, clip_on=False)
    elif kind == "ring":
        strip.plot([x + w / 2], [yc], marker=marker or "o", mfc="white", mec=color,
                   mew=RING_MEW, ms=RING_MS, transform=strip.transAxes, clip_on=False)
    elif kind == "rug":
        for j in range(5):
            strip.plot([x + (j + 0.5) * w / 5] * 2, [yc - hh * 0.75, yc + hh * 0.75],
                       color=color, lw=1.0, transform=strip.transAxes, clip_on=False)
    elif kind == "errorbar":
        xm = x + w / 2
        top, bot = yc + hh * 1.3, yc - hh * 1.3
        strip.plot([xm, xm], [bot, top], color=color, lw=1.3,
                   transform=strip.transAxes, clip_on=False)
        for yy in (bot, top):
            strip.plot([xm - w * .12, xm + w * .12], [yy, yy], color=color, lw=1.3,
                       transform=strip.transAxes, clip_on=False)
    elif kind == "dots":
        n = len(colors)
        for j, c in enumerate(colors):
            strip.plot([x + (j + 0.5) * w / n], [yc], marker=marker or "o", ms=5, mfc=c, mec=c,
                       transform=strip.transAxes, clip_on=False)
    elif kind == "lines":
        n = len(colors)
        cell = w / n
        for j, c in enumerate(colors):
            strip.plot([x + j * cell, x + j * cell + cell * 0.74], [yc, yc], color=c, lw=2.4,
                       solid_capstyle="butt", transform=strip.transAxes, clip_on=False)
    elif kind == "patches":
        n = len(colors)
        cell = w / n
        for j, c in enumerate(colors):
            strip.add_patch(mpatches.Rectangle((x + j * cell, yc - hh), cell * 0.74, bh,
                            facecolor=c, edgecolor=INK["hair"], lw=0.6,
                            transform=strip.transAxes, clip_on=False))
    if marker and kind in ("line", "dashline"):
        strip.plot([x + w / 2], [yc], marker=marker, ms=6, mfc="white", mec=color,
                   mew=1.4, transform=strip.transAxes, clip_on=False)
    return w


def legend_bar(fig, entries, y=0.94, x0=0.06, x1=0.96, h=0.03, fontsize=9,
               gap=0.03, divider=True, h_in=None):
    if h_in is not None:
        h = h_in / fig.get_size_inches()[1]
    strip = fig.add_axes([x0, y, x1 - x0, h])
    strip.set_axis_off(); strip.set_xlim(0, 1); strip.set_ylim(0, 1)
    try:
        r = fig.canvas.get_renderer()
    except Exception:
        fig.canvas.draw(); r = fig.canvas.get_renderer()
    strip_w = (x1 - x0) * fig.get_size_inches()[0] * fig.dpi

    def tw(s):
        t = strip.text(0, 0, s, fontsize=fontsize, transform=strip.transAxes)
        w = t.get_window_extent(renderer=r).width / strip_w
        t.remove(); return w

    strip_in = (x1 - x0) * fig.get_size_inches()[0]
    sw, sgap = 0.23 / strip_in, 0.088 / strip_in
    gap = gap * 8.82 / strip_in

    strip_h_in = h * fig.get_size_inches()[1]
    bh = min(0.050 / strip_h_in, 0.92)
    dvh = min(0.070 / strip_h_in, 0.96)

    def swatch_width(kind):
        if kind in ("patches", "lines"):
            return sw * 1.5
        if kind == "ring":
            return RING_IN / strip_in
        return sw

    widths = [swatch_width(e["kind"]) + sgap + tw(e["label"]) for e in entries]
    n = len(entries)
    total = sum(widths) + gap * (n - 1)
    x = max(0.0, (1 - total) / 2)
    for i, e in enumerate(entries):
        ew = swatch_width(e["kind"])
        swatch(strip, x, e["kind"], e.get("color"), e.get("colors"), w=ew,
                marker=e.get("marker"), bh=bh, ls=e.get("ls"), hatch=e.get("hatch"),
                lw=e.get("lw"), sample=e.get("sample"), weight=e.get("weight"))
        strip.text(x + ew + sgap, 0.5, e["label"], ha="left", va="center",
                   fontsize=fontsize, color=INK["text2"], transform=strip.transAxes)
        x += widths[i]
        if divider and i < n - 1:
            strip.plot([x + gap / 2, x + gap / 2], [0.5 - dvh / 2, 0.5 + dvh / 2],
                       color=INK["hair2"], lw=0.8, transform=strip.transAxes, clip_on=False)
        x += gap
    return strip

FIGURE_ROOT = str(config.ROOT)


MAIN_FIG_PREFIXES = tuple(f"f{i:02d}_" for i in range(1, 14))

FIGURE_TITLES = {
    "f01_dengue_in_thailand":     "Figure 1. Dengue in Thailand",
    "f02_climate_and_dengue":     "Figure 2. Climate and dengue",
    "f03_validation_depth":       "Figure 3. Validation design",
    "f04_model_comparison":       "Figure 4. Forecast accuracy across models and horizons",
    "f05_calibration":            "Figure 5. Calibration of the forecast intervals",
    "f07_feature_attribution":    "Figure 7. Feature attribution",
    "f08_exposure_response":      "Figure 8. Exposure-response relationships",
    "f09_outbreak_discrimination": "Figure 9. Detecting weeks above threshold",
    "f10_operational":            "Figure 10. The system in operation",
    "f11_depth_by_model":         "Figure 11. How much history each model needs",
    "f12_depth_grid":             "Figure 12. Depth against lead time, model by model",
    "f13_horizon_by_model":       "Figure 13. Score against lead time, model by model",
    "f22_control_falsification":  "Figure S4. Negative controls",
    "fS6_data_requirements":      "Figure S6. What data the forecast needs",
    "fS7_horizon_choice":         "Figure S7. Choosing the deployed forecast horizons",
}


def figure_category(fid):
    return "main" if fid.startswith(MAIN_FIG_PREFIXES) else "supplementary"


def save(fig, fid, outdir=None):
    base = outdir or os.path.join(FIGURE_ROOT, "figures", figure_category(fid))
    if fid not in FIGURE_TITLES:
        raise KeyError(
            f"{fid!r} is not in FIGURE_TITLES; register it (and extend MAIN_FIG_PREFIXES "
            f"if it is a main figure) before saving"
        )
    name = FIGURE_TITLES[fid]
    paths = []
    for sub, ext in (("pdf", "pdf"), ("png", "png")):
        d = os.path.join(base, sub)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{name}.{ext}")
        fig.savefig(p)
        paths.append(p)
    return tuple(paths)
