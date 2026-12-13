"""Выбор ансамбля только по двум development-фолдам, до просмотра дня 4."""

import argparse, json, sys, gc, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import NDCG10
from src.train import RESULTS, MODELS, configurations


def normalize(scores, groups, method):
    scores = np.asarray(scores, dtype=float)
    if method == "rank":
        return (
            pd.Series(scores)
            .groupby(np.asarray(groups), sort=False)
            .rank(pct=True)
            .to_numpy()
        )
    _, g = np.unique(groups, return_inverse=True)
    n = np.bincount(g)
    mean = np.bincount(g, weights=scores) / n
    var = np.maximum(0, np.bincount(g, weights=scores * scores) / n - mean * mean)
    return (scores - mean[g]) / np.maximum(np.sqrt(var[g]), 1e-9)


def choose(args):
    tr = pd.read_csv(
        Path(args.data_dir) / "train.csv.gz",
        usecols=["search_id", "item_id", "day", "target"],
    )
    dev = ["day2", "day3"]
    metrics = {}
    keys = {}
    for fold in dev:
        ids = np.load(RESULTS / f"{fold}_indices.npy")
        d = tr.iloc[ids]
        active = d.groupby("search_id").target.transform("max") > 0
        keys[fold] = (d, active.to_numpy())
        metrics[fold] = NDCG10(d[active], d.target[active])
    table = pd.read_csv(RESULTS / "experiments_long.csv")
    table = table[table.model != "ensemble"]
    means = (
        table[table.fold.isin(dev)]
        .groupby("model")
        .ndcg10.agg(["mean", "count"])
        .query("count==2")
        .sort_values("mean", ascending=False)
    )
    names = means.head(8).index.tolist()
    if "pctr" not in names:
        names.append("pctr")
    preds = {}
    for name in names:
        for method in ["zscore", "rank"]:
            preds[(name, method)] = {}
            for fold in dev:
                d, active = keys[fold]
                p = np.load(RESULTS / f"{name}_{fold}.npy")
                preds[(name, method)][fold] = normalize(
                    p, d.search_id.to_numpy(), method
                )[active]

    def evaluate(p):
        return [metrics[f](p[f]) for f in dev]

    best_name = means.index[0]
    current = preds[(best_name, "zscore")]
    current_scores = evaluate(current)
    components = [{"model": best_name, "normalization": "zscore", "weight": 1.0}]
    rows = []
    # Two additions at most, explicit coarse weights limit overfitting.
    for step in range(2):
        candidate = None
        for (name, method), p in preds.items():
            if name in [c["model"] for c in components]:
                continue
            for weight in [0.1, 0.2, 0.3, 0.4, 0.5]:
                blend = {f: (1 - weight) * current[f] + weight * p[f] for f in dev}
                scores = evaluate(blend)
                rows.append(
                    dict(
                        step=step,
                        model=name,
                        method=method,
                        weight=weight,
                        day2=scores[0],
                        day3=scores[1],
                        mean=np.mean(scores),
                    )
                )
                if (
                    np.mean(scores) > np.mean(current_scores) + 0.0002
                    and min(np.asarray(scores) - np.asarray(current_scores)) > -0.0005
                ):
                    if candidate is None or np.mean(scores) > np.mean(candidate[0]):
                        candidate = (scores, name, method, weight, blend)
        if candidate is None:
            break
        current_scores, name, method, weight, current = candidate
        for c in components:
            c["weight"] *= 1 - weight
        components.append({"model": name, "normalization": method, "weight": weight})
    configmap = {c["name"]: c for c in configurations()}
    for path in [
        "tuned_configuration.json",
        "additional_configurations.json",
        "additional_log_configurations.json",
    ]:
        if (RESULTS / path).exists():
            configmap.update({c["name"]: c for c in json.load(open(RESULTS / path))})

    def fixed_config(name):
        import pickle

        cc = configmap[name].copy()
        rr = table[(table.model == name) & table.fold.isin(dev)]
        iterations = [json.loads(str(x)) for x in rr.iterations]
        # The later development fold uses more training data and is closer to final fitting.
        later = rr[rr.fold == "day3"].iloc[0]
        best = json.loads(str(later.iterations))
        cc["fixed_iterations"] = (
            [max(1, int(x)) for x in best]
            if isinstance(best, list)
            else max(1, int(float(best)))
        )
        return cc

    chosen_names = list(dict.fromkeys([c["model"] for c in components] + [best_name]))
    selection = {
        "development_folds": dev,
        "holdout_fold": "day4",
        "components": components,
        "development_ndcg10": current_scores,
        "single_best": best_name,
        "single_best_scores": means.loc[best_name, "mean"],
        "fixed_configurations": [fixed_config(n) for n in chosen_names if n != "pctr"],
        "selection_rule": "Weights and parameters fixed using only days 2 and 3. Day 4 is evaluated once without early stopping.",
    }
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2))
    (RESULTS / "holdout_configurations.json").write_text(
        json.dumps(selection["fixed_configurations"], indent=2)
    )
    pd.DataFrame(rows).to_csv(RESULTS / "blend_search.csv", index=False)
    for fold in dev:
        d, _ = keys[fold]
        p = np.zeros(len(d))
        for c in components:
            p += c["weight"] * normalize(
                np.load(RESULTS / f'{c["model"]}_{fold}.npy'),
                d.search_id.to_numpy(),
                c["normalization"],
            )
        np.save(RESULTS / f"ensemble_{fold}.npy", p.astype("float32"))
    print(json.dumps(selection, indent=2), flush=True)


def holdout_result(data_dir):
    selection = json.load(open(RESULTS / "selection.json"))
    d = pd.read_csv(
        Path(data_dir) / "train.csv.gz",
        usecols=["search_id", "item_id", "day", "target"],
    )
    ids = np.load(RESULTS / "day4_indices.npy")
    d = d.iloc[ids]
    p = np.zeros(len(d))
    for c in selection["components"]:
        p += c["weight"] * normalize(
            np.load(RESULTS / f'{c["model"]}_day4.npy'),
            d.search_id.to_numpy(),
            c["normalization"],
        )
    metric = NDCG10(d, d.target)
    selection["holdout_ndcg10"] = metric(p)
    selection["holdout_pctr_ndcg10"] = metric(np.load(RESULTS / "pctr_day4.npy"))
    selection["holdout_single_ndcg10"] = metric(
        np.load(RESULTS / f'{selection["single_best"]}_day4.npy')
    )
    np.save(RESULTS / "ensemble_day4.npy", p.astype("float32"))
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2))
    print(json.dumps(selection, indent=2), flush=True)


def stress_result(data_dir):
    selection = json.load(open(RESULTS / "selection.json"))
    d = pd.read_csv(
        Path(data_dir) / "train.csv.gz",
        usecols=["search_id", "item_id", "day", "target", "pctr"],
    )
    ids = np.load(RESULTS / "day4_gap3_indices.npy")
    d = d.iloc[ids]
    p = np.zeros(len(d))
    for c in selection["components"]:
        p += c["weight"] * normalize(
            np.load(RESULTS / f'{c["model"]}_day4_gap3.npy'),
            d.search_id.to_numpy(),
            c["normalization"],
        )
    metric = NDCG10(d, d.target)
    r = {
        "fold": "day4_gap3",
        "ndcg10": metric(p),
        "pctr_ndcg10": metric(d.pctr),
        "train_days": [0],
        "embargo_days": [1, 2, 3],
        "validation_day": 4,
        "selection_changed": False,
    }
    np.save(RESULTS / "ensemble_day4_gap3.npy", p.astype("float32"))
    (RESULTS / "stress_summary.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--holdout-result", action="store_true")
    p.add_argument("--stress-result", action="store_true")
    a = p.parse_args()
    if a.stress_result:
        stress_result(a.data_dir)
    elif a.holdout_result:
        holdout_result(a.data_dir)
    else:
        choose(a)
