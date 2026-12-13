"""Объединение завершённых журналов без гонок между процессами."""

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def merge():
    files = [
        "experiments_long.csv",
        "experiments_extra_long.csv",
        "experiments_log_long.csv",
        "experiments_history_recheck.csv",
        "experiments_holdout_long.csv",
        "experiments_stress_long.csv",
    ]
    frames = [pd.read_csv(R / f) for f in files if (R / f).exists()]
    d = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["model", "fold"], keep="last"
    )
    if (R / "optuna_trials.csv").exists():
        trials = pd.read_csv(R / "optuna_trials.csv")
        best = trials.sort_values("mean_ndcg10", ascending=False).iloc[0]
        for i, f in enumerate(["day2", "day3"]):
            d = d[~((d.model == "lgb_tuned") & (d.fold == f))]
            d = pd.concat(
                [
                    d,
                    pd.DataFrame(
                        [
                            dict(
                                model="lgb_tuned",
                                fold=f,
                                features="enhanced",
                                ndcg10=json.loads(best.scores)[i],
                                seconds=json.loads(best.seconds)[i],
                                iterations=json.loads(best.iterations)[i],
                            )
                        ]
                    ),
                ],
                ignore_index=True,
            )
    d.to_csv(R / "experiments_long.csv", index=False)
    wide = d.pivot(
        index=["model", "features"], columns="fold", values="ndcg10"
    ).reset_index()
    cols = [f for f in ["day2", "day3", "day4"] if f in wide]
    dev = [f for f in ["day2", "day3"] if f in wide]
    wide["mean_ndcg10"] = wide[dev].mean(axis=1, skipna=False)
    wide["std_ndcg10"] = wide[dev].std(axis=1, ddof=0, skipna=False)
    wide["development_mean"] = wide["mean_ndcg10"]
    if "day4" in wide:
        wide["mean_3fold_ndcg10"] = wide[["day2", "day3", "day4"]].mean(
            axis=1, skipna=False
        )
    baseline = wide[wide.model == "pctr"].iloc[0]
    wide["gain_vs_pctr"] = wide.mean_ndcg10 - baseline.mean_ndcg10
    wide["relative_gain_percent"] = 100 * wide.gain_vs_pctr / baseline.mean_ndcg10
    times = d[d.fold.isin(dev)].groupby("model").seconds.sum()
    wide["training_seconds"] = wide.model.map(times)
    wide["holdout_training_seconds"] = wide.model.map(
        d[d.fold == "day4"].groupby("model").seconds.sum()
    )
    wide["total_training_seconds"] = wide.model.map(d.groupby("model").seconds.sum())
    wide.sort_values("development_mean", ascending=False).to_csv(
        R / "experiments.csv", index=False
    )
    return d, wide


if __name__ == "__main__":
    d, w = merge()
    print(w.to_string(index=False))
