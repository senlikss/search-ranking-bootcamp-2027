"""Ограниченный Optuna search только по дням 2 и 3; день 4 не читается."""

import argparse, json, sys, time, gc, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import (
    load_data,
    fold_features,
    train_one,
    feature_selection,
    RESULTS,
    MODELS,
    log,
)
from src.validation import temporal_folds, SEED
from src.metrics import NDCG10


def run(a):
    tr, base, enh, n = load_data(a.data_dir, Path(a.cache))
    folds = []
    for fold, ti, vi in temporal_folds(tr):
        if fold == "day4":
            continue
        aa, bb, stat = fold_features(tr, base, enh, ti, vi)
        aa, bb = feature_selection({"features": "enhanced"}, aa, bb, base, ti, vi)
        folds.append(
            (fold, ti, vi, aa, bb, stat, NDCG10(tr.iloc[vi], tr.target.iloc[vi]))
        )
    study = optuna.create_study(
        study_name="ranking_seed627",
        storage="sqlite:///" + str(RESULTS / "optuna.sqlite"),
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        load_if_exists=True,
    )

    def objective(trial):
        params = dict(
            num_leaves=trial.suggest_categorical("num_leaves", [15, 31, 63]),
            learning_rate=trial.suggest_float("learning_rate", 0.025, 0.09, log=True),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 60, 300, log=True),
            lambda_l2=trial.suggest_float("lambda_l2", 1, 60, log=True),
            lambda_l1=trial.suggest_float("lambda_l1", 0.001, 3, log=True),
            feature_fraction=trial.suggest_float("feature_fraction", 0.7, 1.0),
        )
        config = dict(
            name=f"optuna_{trial.number}",
            kind="lgb_rank",
            features="enhanced",
            rounds=650,
            params=params,
        )
        scores = []
        bests = []
        seconds = []
        for step, (fold, ti, vi, aa, bb, stat, metric) in enumerate(folds):
            m, pred, best, elapsed = train_one(
                config, aa, bb, tr.iloc[ti], tr.iloc[vi], metric
            )
            score = metric(pred)
            scores.append(score)
            bests.append(best)
            seconds.append(elapsed)
            np.save(RESULTS / f'{config["name"]}_{fold}.npy', pred.astype("float32"))
            with (MODELS / f'{config["name"]}_{fold}.pkl').open("wb") as f:
                pickle.dump(
                    dict(
                        model=m,
                        columns=list(aa),
                        config=config,
                        best=best,
                        statistics=stat,
                    ),
                    f,
                )
            log("TRIAL", trial.number, fold, score, best)
            trial.report(float(np.mean(scores)), step)
            # Two folds are both evaluated; no unreliable one-fold pruning.
            del m
            gc.collect()
        trial.set_user_attr("scores", scores)
        trial.set_user_attr("iterations", bests)
        trial.set_user_attr("seconds", seconds)
        return float(np.mean(scores))

    completed = len(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    if completed < a.trials:
        study.optimize(objective, n_trials=a.trials - completed)
    rows = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        rows.append(
            dict(
                trial=t.number,
                mean_ndcg10=t.value,
                params=json.dumps(t.params),
                scores=json.dumps(t.user_attrs["scores"]),
                iterations=json.dumps(t.user_attrs["iterations"]),
                seconds=json.dumps(t.user_attrs["seconds"]),
            )
        )
    pd.DataFrame(rows).to_csv(RESULTS / "optuna_trials.csv", index=False)
    best = study.best_trial
    config = dict(
        name="lgb_tuned",
        kind="lgb_rank",
        features="enhanced",
        rounds=800,
        params=best.params,
    )
    (RESULTS / "tuned_configuration.json").write_text(json.dumps([config], indent=2))
    # Promote exact saved models/predictions; no repeated fitting.
    import shutil

    records = pd.read_csv(RESULTS / "experiments_long.csv")
    for i, (fold, *_) in enumerate(folds):
        shutil.copy2(
            RESULTS / f"optuna_{best.number}_{fold}.npy",
            RESULTS / f"lgb_tuned_{fold}.npy",
        )
        model_source = MODELS / f"optuna_{best.number}_{fold}.pkl"
        if model_source.exists():
            shutil.copy2(model_source, MODELS / f"lgb_tuned_{fold}.pkl")
        records = records[~((records.model == "lgb_tuned") & (records.fold == fold))]
        records = pd.concat(
            [
                records,
                pd.DataFrame(
                    [
                        dict(
                            model="lgb_tuned",
                            fold=fold,
                            features="enhanced",
                            ndcg10=best.user_attrs["scores"][i],
                            seconds=best.user_attrs["seconds"][i],
                            iterations=best.user_attrs["iterations"][i],
                        )
                    ]
                ),
            ],
            ignore_index=True,
        )
    records.to_csv(RESULTS / "experiments_long.csv", index=False)
    log("BEST OPTUNA", best.number, best.value, best.params)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--trials", type=int, default=6)
    run(p.parse_args())
