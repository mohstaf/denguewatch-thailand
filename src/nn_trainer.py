from __future__ import annotations

import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU",
               "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)

import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

QUANTS = [0.05, 0.25, 0.50, 0.75, 0.95]
SEQ_CHANNELS = ["y", "temp_mean", "rh_mean", "total_precip_mm"]
DEVICE = "cpu"
PRED_CAP = 50000.0


def standardise(a, m, s):
    return (a - m) / np.where(s > 0, s, 1.0)


def build_windows(panel, target_ws, h, L, stats, feat_cols, static_cols):
    tset = set(pd.to_datetime(pd.Series(target_ws)).to_numpy())
    seqs, feats, stat, pcode, ys, pops, provs, wks = [], [], [], [], [], [], [], []
    epiyr, epiwk = [], []
    ch = SEQ_CHANNELS
    for prov, g in panel.groupby("province", sort=False):
        g = g.sort_values("week_start").reset_index(drop=True)
        C = g[ch].to_numpy(np.float32)
        C[:, 0] = np.log1p(np.clip(C[:, 0], 0, None))
        C = np.nan_to_num(standardise(C, stats["chan_m"], stats["chan_s"]), nan=0.0)
        F = np.nan_to_num(standardise(g[feat_cols].to_numpy(np.float32), stats["feat_m"], stats["feat_s"]), nan=0.0)
        S = np.nan_to_num(standardise(g[static_cols].to_numpy(np.float32), stats["stat_m"], stats["stat_s"]), nan=0.0)
        wsi = g["week_start"].to_numpy()
        for i in range(len(g)):
            if wsi[i] not in tset:
                continue
            end = i - h
            if end < 0:
                continue
            lo = max(0, end - L + 1)
            win = C[lo:end + 1]
            if len(win) < L:
                win = np.vstack([np.zeros((L - len(win), C.shape[1]), np.float32), win])
            seqs.append(win); feats.append(F[i]); stat.append(S[i])
            pcode.append(int(g["province_code_idx"].iloc[i]))
            ys.append(float(g["y"].iloc[i])); pops.append(float(g["population"].iloc[i]))
            provs.append(prov); wks.append(wsi[i])
            epiyr.append(int(g["year"].iloc[i])); epiwk.append(int(g["week"].iloc[i]))
    if not ys:
        return None
    return dict(seq=np.stack(seqs), feat=np.stack(feats), static=np.stack(stat),
                pcode=np.array(pcode), y=np.array(ys, np.float32), pop=np.array(pops, np.float32),
                province=np.array(provs), week_start=np.array(wks),
                year=np.array(epiyr), week=np.array(epiwk))


def fold_stats(panel, train_ws, feat_cols, static_cols):
    tr = panel[panel["week_start"].isin(pd.to_datetime(pd.Series(train_ws)))]
    C = tr[SEQ_CHANNELS].to_numpy(np.float32).copy()
    C[:, 0] = np.log1p(np.clip(C[:, 0], 0, None))
    Ff = tr[feat_cols].to_numpy(np.float32); Ss = tr[static_cols].to_numpy(np.float32)
    return dict(chan_m=np.nanmean(C, 0), chan_s=np.nanstd(C, 0),
                feat_m=np.nanmean(Ff, 0), feat_s=np.nanstd(Ff, 0),
                stat_m=np.nanmean(Ss, 0), stat_s=np.nanstd(Ss, 0))


class ANN(nn.Module):
    def __init__(self, n_feat, n_prov, hidden, dropout, nq):
        super().__init__()
        self.emb = nn.Embedding(n_prov, 8)
        self.net = nn.Sequential(
            nn.Linear(n_feat + 8, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, nq))

    def forward(self, feat, seq, static, pc):
        return self.net(torch.cat([feat, self.emb(pc)], dim=1))


class LSTMNet(nn.Module):
    def __init__(self, cin, n_static, n_prov, hidden, layers, dropout, nq):
        super().__init__()
        self.rnn = nn.LSTM(cin, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.emb = nn.Embedding(n_prov, 8)
        self.head = nn.Sequential(nn.Linear(hidden + n_static + 8, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, nq))

    def forward(self, feat, seq, static, pc):
        o, _ = self.rnn(seq)
        return self.head(torch.cat([o[:, -1], static, self.emb(pc)], dim=1))


def pinball(pred, target, quants):
    d = target.unsqueeze(1) - pred
    q = torch.tensor(quants, dtype=pred.dtype)
    return torch.mean(torch.maximum(q * d, (q - 1.0) * d))


def to_tensors(d, keys):
    return {k: torch.tensor(d[k]) for k in keys}


def build_network(job, n_prov):
    nq = len(QUANTS)
    if job["arch"] == "ann":
        return ANN(len(job["feature_cols"]), n_prov, job["hidden"], job["dropout"], nq)
    return LSTMNet(len(SEQ_CHANNELS), len(job["static_cols"]), n_prov, job["hidden"],
                   job["layers"], job["dropout"], nq)


def train_predict(train_d, eval_d, pred_d, job, n_prov, fixed_epochs=None):
    torch.manual_seed(job["seed"]); np.random.seed(job["seed"])
    net = build_network(job, n_prov).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=job["lr"], weight_decay=job["weight_decay"])

    def tensors(d):
        return (torch.tensor(d["feat"]), torch.tensor(d["seq"]), torch.tensor(d["static"]),
                torch.tensor(d["pcode"]).long(),
                torch.tensor(np.log1p(d["y"] / d["pop"] * 1e5)), torch.tensor(d["pop"]))

    Xf, Xs, Xt, Pc, ytr, _ = tensors(train_d)
    n, bs = len(ytr), job["batch_size"]

    def q_pred(d):
        net.eval()
        with torch.no_grad():
            out = net(torch.tensor(d["feat"]), torch.tensor(d["seq"]), torch.tensor(d["static"]),
                      torch.tensor(d["pcode"]).long()).numpy()
        out = np.sort(out, axis=1)
        rate = np.expm1(out)
        return np.clip(rate / 1e5 * d["pop"][:, None], 0, PRED_CAP)

    def one_epoch():
        net.train(); perm = torch.randperm(n)
        for j in range(0, n, bs):
            idx = perm[j:j + bs]; opt.zero_grad()
            out = net(Xf[idx], Xs[idx], Xt[idx], Pc[idx])
            pinball(out, ytr[idx], QUANTS).backward(); opt.step()

    if fixed_epochs is not None:
        for _ in range(max(int(fixed_epochs), 1)):
            one_epoch()
        used = int(fixed_epochs)
    else:
        best, best_state, bad, used = np.inf, None, 0, 0
        yev = eval_d["y"]
        for ep in range(job["max_epochs"]):
            one_epoch()
            q = q_pred(eval_d)
            v = float(np.mean([np.mean(np.maximum(a * (yev - q[:, i]), (a - 1) * (yev - q[:, i])))
                               for i, a in enumerate(QUANTS)]))
            if v < best - 1e-4:
                best, best_state, bad, used = v, {k: t.clone() for k, t in net.state_dict().items()}, 0, ep + 1
            else:
                bad += 1
                if bad >= job["patience"]:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
    return q_pred(pred_d), used


def rows_from(pred_d, q, job, split, fold):
    ws = pd.to_datetime(pd.Series(pred_d["week_start"]))
    return pd.DataFrame({
        "province": pred_d["province"], "province_code": pred_d["pcode"],
        "week_start": ws.to_numpy(), "year": pred_d["year"], "week": pred_d["week"],
        "horizon": job["horizon"], "model": job["arch"], "family": "Neural net",
        "scope": "all_province", "split": split, "fold": fold, "seed": -1,
        "target_transform": "raw_offset", "y_true": pred_d["y"],
        "y_pred": q[:, 2], "q05": q[:, 0], "q25": q[:, 1], "q50": q[:, 2], "q75": q[:, 3], "q95": q[:, 4]})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    with open(ap.parse_args().config) as config_file:
        job = json.load(config_file)
    global PRED_CAP
    PRED_CAP = float(job.get("pred_cap", PRED_CAP))
    torch.set_num_threads(max(os.cpu_count() - 2, 1))
    panel = pd.read_parquet(job["panel_parquet"])
    folds = job["folds"]
    feat_cols = job["feature_cols"]
    static_cols = job["static_cols"]
    n_prov = int(panel["province_code_idx"].max()) + 1
    h, L = job["horizon"], job["seq_len"]
    all_rows, oof_epochs = [], []

    Lval = int(job.get("val_weeks", 26))
    emb = int(job.get("embargo", 1))
    for fi, fold in enumerate(folds):
        tw = fold["train_ws"]
        inner_va_ws = tw[-Lval:]
        inner_tr_ws = tw[:-(Lval + emb)] if len(tw) > Lval + emb else tw[:-Lval]
        st = fold_stats(panel, inner_tr_ws, feat_cols, static_cols)
        tr = build_windows(panel, inner_tr_ws, h, L, st, feat_cols, static_cols)
        iva = build_windows(panel, inner_va_ws, h, L, st, feat_cols, static_cols)
        va = build_windows(panel, fold["val_ws"], h, L, st, feat_cols, static_cols)
        if tr is None or iva is None or va is None:
            raise RuntimeError(f"[nn {job['arch']} h{h}] fold {fi} built no windows "
                               f"(train {tr is not None}, inner-val {iva is not None}, val {va is not None})")
        q, ep = train_predict(tr, iva, va, job, n_prov)
        oof_epochs.append(ep)
        all_rows.append(rows_from(va, q, job, "oof", fi))
        print(f"[nn {job['arch']} h{h}] fold {fi} done (val {len(va['y'])}, {ep} ep)", flush=True)

    fixed = int(np.median(oof_epochs)) if oof_epochs else job["max_epochs"]
    st = fold_stats(panel, job["train_ws_all"], feat_cols, static_cols)
    tr = build_windows(panel, job["train_ws_all"], h, L, st, feat_cols, static_cols)
    ho = build_windows(panel, job["holdout_ws"], h, L, st, feat_cols, static_cols)
    q, _ = train_predict(tr, None, ho, job, n_prov, fixed_epochs=fixed)
    all_rows.append(rows_from(ho, q, job, "holdout", -1))
    print(f"[nn {job['arch']} h{h}] holdout done (fixed {fixed} ep, {len(ho['y'])})", flush=True)

    out = pd.concat(all_rows, ignore_index=True)
    tmp = job["out_parquet"] + ".tmp"
    out.to_parquet(tmp, index=False); os.replace(tmp, job["out_parquet"])
    print(f"[nn {job['arch']} h{h}] wrote {job['out_parquet']} ({len(out)} rows)", flush=True)


if __name__ == "__main__":
    main()
