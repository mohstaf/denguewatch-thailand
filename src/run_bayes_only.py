from __future__ import annotations
import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)

import time
import datetime as dt
import traceback
from src import config, models
from src import run_phase3 as R


def main():
    R.log("Bayesian model started")
    t0 = time.time()
    for h in config.HORIZONS:
        done = R.WORK / f"arm_bayes_h{h}.done"
        if done.exists():
            R.log(f"[h{h}] bayes: already done, skipping (resume)")
            continue
        th = time.time()
        R.log(f"[h{h}] bayes: running ...")
        try:
            train, holdout, feats = R.prepare(h)
            pred = R.run_bayes_arm(h, train, holdout, feats)
            models.write_predictions(pred, R.WORK / f"arm_bayes_h{h}.parquet")
            done.write_text(dt.datetime.now().isoformat(timespec="seconds"))
            R.log(f"[h{h}] bayes: done ({time.time()-th:.0f}s, {len(pred)} rows)")
        except Exception as e:
            R.log(f"[h{h}] bayes: failed, will run again on resume: {e}")
            (R.WORK / f"arm_bayes_h{h}.error.log").write_text(traceback.format_exc())
    R.log(f"Bayesian model finished in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
