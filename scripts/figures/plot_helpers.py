from __future__ import annotations

from scripts.figures import style

WOY_TICKS = [1, 14, 27, 40, 52]
WOY_LABELS = ["Jan", "Apr", "Jul", "Oct", "Dec"]


def panel_letter(ax, letter: str):
    ax.text(-0.02, 1.05, letter, transform=ax.transAxes, fontsize=10,
            va="bottom", ha="left", color=style.INK["text"])


def woy_axis(ax):
    ax.set_xlim(1, 53)
    ax.set_xticks(WOY_TICKS)
    ax.set_xticklabels(WOY_LABELS)
    ax.set_xlabel("Week of year")
