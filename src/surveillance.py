from __future__ import annotations

import pandas as pd

from src import config, data

HIGH_SEASON = (20, 40)
HFMD_DECILE = 0.10
SHIFT_SIGMA = 4.0


def surveillance_flags(panel: pd.DataFrame | None = None,
                       training_only: bool = True) -> pd.DataFrame:
    p = data.load_panel() if panel is None else panel.copy()
    p = p.sort_values(["province", "week_start"]).reset_index(drop=True)
    if "y" not in p.columns:
        p["y"] = p[config.TARGET_COMPONENTS].sum(axis=1)

    tr = data.temporal_train_mask(p).to_numpy()
    train = p[tr]

    dy = p.groupby("province")["y"].diff().abs()
    dy_sd = train.assign(abs_change=train.groupby("province")["y"].diff().abs()) \
                 .groupby("province")["abs_change"].std()
    hfmd_p10 = train.groupby("province")["hfmd"].quantile(HFMD_DECILE)

    p["structural_zero"] = p["y"].eq(0)
    p["high_season_zero"] = p["structural_zero"] & p["week"].between(*HIGH_SEASON)
    p["shift_gt_4sigma"] = dy > SHIFT_SIGMA * p["province"].map(dy_sd)
    p["bottom_decile_hfmd"] = p["hfmd"] <= p["province"].map(hfmd_p10)
    p["any_flag"] = p[["structural_zero", "shift_gt_4sigma", "bottom_decile_hfmd"]].any(axis=1)

    cols = ["province", "p_code", "year", "week", "y", "hfmd",
            "structural_zero", "high_season_zero", "shift_gt_4sigma",
            "bottom_decile_hfmd", "any_flag"]
    out = p[cols].copy()
    return out[tr].reset_index(drop=True) if training_only else out.reset_index(drop=True)


def summary(flags: pd.DataFrame) -> pd.DataFrame:
    n = len(flags)
    rows = [{"flag": f, "weeks_flagged": int(flags[f].sum()),
             "pct_of_weeks": round(100 * flags[f].mean(), 2)}
            for f in ("structural_zero", "high_season_zero", "shift_gt_4sigma",
                      "bottom_decile_hfmd", "any_flag")]
    rows.append({"flag": "TOTAL weeks", "weeks_flagged": n, "pct_of_weeks": 100.0})
    return pd.DataFrame(rows)
