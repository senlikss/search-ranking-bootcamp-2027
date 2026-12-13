"""Оценка по срезам, доверительные интервалы и интерпретация финальной модели."""

import argparse, json, pickle, sys, gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import NDCG10
from src.train import ROOT, RESULTS, MODELS
from src.merge_results import merge


def rank_positions(data, scores):
    z = data[["search_id", "item_id"]].copy()
    z["score"] = scores
    z["row"] = np.arange(len(z))
    z = z.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    z["position"] = z.groupby("search_id").cumcount() + 1
    return z.sort_values("row").position.to_numpy()


def main(args):
    tr = pd.read_csv(
        Path(args.data_dir) / "train.csv.gz",
        usecols=lambda c: c not in ["query", "title"],
        dtype={"search_id": str, "item_id": str},
    )
    selection = json.load(open(RESULTS / "selection.json"))
    records = pd.read_csv(RESULTS / "experiments_long.csv")
    for f in ["day2", "day3", "day4"] + (
        ["day4_gap3"] if (RESULTS / "ensemble_day4_gap3.npy").exists() else []
    ):
        idx = np.load(RESULTS / f"{f}_indices.npy")
        d = tr.iloc[idx]
        score = np.load(RESULTS / f"ensemble_{f}.npy")
        metric = NDCG10(d, d.target)
        records = records[~((records.model == "ensemble") & (records.fold == f))]
        times = records[
            (records.fold == f)
            & records.model.isin([c["model"] for c in selection["components"]])
        ].seconds.sum()
        records = pd.concat(
            [
                records,
                pd.DataFrame(
                    [
                        dict(
                            model="ensemble",
                            fold=f,
                            features="within-query blend",
                            ndcg10=metric(score),
                            seconds=times,
                            iterations="blend",
                        )
                    ]
                ),
            ],
            ignore_index=True,
        )
    records.to_csv(RESULTS / "experiments_long.csv", index=False)
    _, table = merge()
    idx = np.load(RESULTS / "day4_indices.npy")
    d = tr.iloc[idx].copy()
    scores = np.load(RESULTS / "ensemble_day4.npy")
    baseline = d.pctr.to_numpy()
    metric = NDCG10(d, d.target)
    q = metric.per_query(scores).to_frame()
    q["pctr"] = metric.per_query(baseline)
    q["delta"] = q.ndcg10 - q.pctr
    meta = d.groupby("search_id").agg(
        category=("category", "first"),
        size=("item_id", "size"),
        user_known=("user_known", "first"),
        history=("user_history_present", "first"),
    )
    q = q.join(meta)
    q["size_bin"] = pd.cut(
        q["size"], [0, 30, 35, 50, np.inf], labels=["1–30", "31–35", "36–50", "51+"]
    )
    q.to_csv(RESULTS / "holdout_query_scores.csv", index_label="search_id")
    for key in ["category", "size_bin", "history"]:
        q.dropna(subset=["ndcg10"]).groupby(key, observed=True).agg(
            queries=("ndcg10", "size"),
            ndcg10=("ndcg10", "mean"),
            pctr=("pctr", "mean"),
            delta=("delta", "mean"),
        ).to_csv(RESULTS / f"quality_by_{key}.csv")
    past = set(tr.loc[tr.day <= 2, "item_id"])
    seen = d.item_id.isin(past).to_numpy()
    rows = []
    for label, mask in [
        ("seen_item", seen),
        ("new_item", ~seen),
        ("contacts", d.target.eq(3).to_numpy()),
        ("opens_without_contact", d.target.eq(1).to_numpy()),
    ]:
        labels = d.target.to_numpy() * mask
        m = NDCG10(d, labels)
        rows.append(
            dict(
                slice=label,
                queries=int(m.active.sum()),
                ndcg10=m(scores),
                pctr_ndcg10=m(baseline),
            )
        )
    pd.DataFrame(rows).to_csv(RESULTS / "quality_by_action_and_item.csv", index=False)
    positions = rank_positions(d, scores)
    bp = rank_positions(d, baseline)
    contact = d.target.eq(3).to_numpy()
    rng = np.random.default_rng(627)
    delta = q.delta.dropna().to_numpy()
    boot = []
    for _ in range(2000):
        boot.append(float(delta[rng.integers(0, len(delta), len(delta))].mean()))
    comparison = {
        "holdout_ndcg10": metric(scores),
        "pctr_ndcg10": metric(baseline),
        "relative_improvement_percent": 100 * (metric(scores) / metric(baseline) - 1),
        "paired_delta_95ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "contact_recall10": float(
            ((positions <= 10) & contact).sum() / max(1, contact.sum())
        ),
        "pctr_contact_recall10": float(
            ((bp <= 10) & contact).sum() / max(1, contact.sum())
        ),
    }
    best = np.load(RESULTS / f'{selection["single_best"]}_day4.npy')
    diff = (metric.per_query(scores) - metric.per_query(best)).dropna().to_numpy()
    boot = []
    for _ in range(2000):
        boot.append(float(diff[rng.integers(0, len(diff), len(diff))].mean()))
    comparison["ensemble_vs_single_delta"] = float(diff.mean())
    comparison["ensemble_vs_single_delta_95ci"] = np.quantile(
        boot, [0.025, 0.975]
    ).tolist()
    (RESULTS / "quality_summary.json").write_text(json.dumps(comparison, indent=2))
    worst = q.dropna(subset=["ndcg10"]).sort_values("delta").head(20).index
    bad = d[d.search_id.isin(worst)].copy()
    bad["score"] = scores[d.search_id.isin(worst)]
    bad["rank"] = positions[d.search_id.isin(worst)]
    bad[
        [
            "search_id",
            "item_id",
            "category",
            "target",
            "pctr",
            "score",
            "rank",
            "price",
            "item_age_days",
        ]
    ].sort_values(["search_id", "rank"]).to_csv(
        RESULTS / "ranking_errors.csv", index=False
    )
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 130})
    top = table.sort_values("development_mean", ascending=False).head(12).iloc[::-1]
    f, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(top))
    ax.scatter(top.development_mean, y - 0.12, label="Дни 2 и 3, подбор")
    ax.scatter(top.day4, y + 0.12, marker="s", label="День 4, параметры фиксированы")
    ax.set_yticks(y, top.model)
    ax.set_xlabel("NDCG@10")
    ax.set_xlim(
        max(0, top[["development_mean", "day4"]].min().min() - 0.015),
        top[["development_mean", "day4"]].max().max() + 0.01,
    )
    ax.legend()
    f.tight_layout()
    f.savefig(RESULTS / "figures" / "model_comparison.png")
    plt.close(f)
    z = pd.read_csv(RESULTS / "quality_by_category.csv")
    z = z[z.queries >= 50].sort_values("queries", ascending=False).head(20)
    f, ax = plt.subplots(figsize=(11, 4))
    ax.bar(z.category.astype(str), z.delta)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Категория, не менее 50 активных выдач")
    ax.set_ylabel("Δ NDCG@10 к pctr")
    f.tight_layout()
    f.savefig(RESULTS / "figures" / "quality_categories.png")
    plt.close(f)
    counts = tr.target.value_counts().sort_index()
    f, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index.astype(str), counts)
    ax.set_yscale("log")
    ax.set_xlabel("target")
    ax.set_ylabel("Показы, логарифмическая шкала")
    f.tight_layout()
    f.savefig(RESULTS / "figures" / "target_balance.png")
    plt.close(f)
    rec = []
    for name in ["train", "test"]:
        z = pd.read_csv(
            Path(args.data_dir) / f"{name}.csv.gz",
            usecols=[
                "day",
                "user_logcat_hours_since_view",
                "user_item_hours_since_view",
            ],
        )
        for day, b in z.groupby("day"):
            rec.append(
                dict(
                    dataset=name,
                    day=int(day),
                    median_hours=b.user_logcat_hours_since_view.median(),
                    p90_hours=b.user_logcat_hours_since_view.quantile(0.9),
                )
            )
    rr = pd.DataFrame(rec)
    rr.to_csv(RESULTS / "recency_by_day.csv", index=False)
    f, ax = plt.subplots(figsize=(8, 4))
    for name, z in rr.groupby("dataset"):
        ax.plot(z.day, z.median_hours, marker="o", label=name)
    ax.set_xlabel("День показа")
    ax.set_ylabel("Медиана часов с просмотра категории")
    ax.legend()
    f.tight_layout()
    f.savefig(RESULTS / "figures" / "recency_drift.png")
    plt.close(f)
    print(json.dumps(comparison, indent=2), flush=True)
    if not args.skip_shap:
        explain(args, selection)


def explain(args, selection):
    from catboost import Pool

    name = selection["single_best"]
    path = MODELS / f"{name}_final.pkl"
    with path.open("rb") as f:
        bundle = pickle.load(f)
    if not bundle["config"]["kind"].startswith("cat_"):
        imp = bundle["model"].feature_importance(importance_type="gain")
        pd.DataFrame({"feature": bundle["columns"], "importance": imp}).sort_values(
            "importance", ascending=False
        ).to_csv(RESULTS / "feature_importance.csv", index=False)
        return
    test = pd.read_csv(
        Path(args.data_dir) / "test.csv.gz", usecols=lambda c: c != "title"
    )
    train_rows = json.load(open(RESULTS / "eda_summary.json"))["train"]["rows"]
    chosen = np.random.default_rng(627).choice(
        test.search_id.unique(), 30, replace=False
    )
    ids = np.flatnonzero(test.search_id.isin(chosen).to_numpy())
    subset = test.iloc[ids].copy()
    subset.index = train_rows + ids
    x = pd.read_pickle(Path(args.cache) / "enhanced.pkl").iloc[train_rows + ids].copy()
    if (Path(args.cache) / "text_extra.pkl").exists():
        x = pd.concat(
            [
                x,
                pd.read_pickle(Path(args.cache) / "text_extra.pkl").iloc[
                    train_rows + ids
                ],
            ],
            axis=1,
        )
    x = pd.concat([x, bundle["statistics"].transform(subset)], axis=1)[
        bundle["columns"]
    ]
    for c in ["category", "location_id"]:
        x[c] = x[c].fillna(-1).astype(int).astype(str)
    x["query"] = subset["query"].fillna("")
    x = x.fillna(-999)
    model = bundle["model"]
    importance = model.get_feature_importance(type="PredictionValuesChange")
    pd.DataFrame({"feature": x.columns, "importance": importance}).sort_values(
        "importance", ascending=False
    ).to_csv(RESULTS / "feature_importance.csv", index=False)
    shap = model.get_feature_importance(
        Pool(x, cat_features=["category", "location_id", "query"]), type="ShapValues"
    )
    contributions = pd.DataFrame(shap[:, :-1], columns=x.columns, index=x.index)
    centered = contributions - contributions.groupby(
        subset.search_id.to_numpy()
    ).transform("mean")
    sh = pd.DataFrame(
        {
            "feature": x.columns,
            "mean_abs_shap": np.abs(shap[:, :-1]).mean(axis=0),
            "mean_abs_centered_shap": centered.abs().mean().to_numpy(),
        }
    ).sort_values("mean_abs_centered_shap", ascending=False)
    sh.to_csv(RESULTS / "shap_importance.csv", index=False)
    (RESULTS / "shap_metadata.json").write_text(
        json.dumps(
            {
                "queries": len(chosen),
                "rows": len(ids),
                "seed": 627,
                "sample": "full test candidate lists, uniform random queries",
                "centered_within_query": True,
            },
            indent=2,
        )
    )
    z = sh.head(18).iloc[::-1]
    f, ax = plt.subplots(figsize=(10, 6))
    ax.barh(z.feature, z.mean_abs_centered_shap)
    ax.set_xlabel("Среднее |SHAP − среднее SHAP по выдаче|")
    ax.set_title(f"{name}: {len(ids)} объявлений из 30 полных выдач")
    f.tight_layout()
    f.savefig(RESULTS / "figures" / "shap.png")
    plt.close(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--skip-shap", action="store_true")
    p.add_argument("--explain-only", action="store_true")
    a = p.parse_args()
    if a.explain_only:
        explain(a, json.load(open(RESULTS / "selection.json")))
    else:
        main(a)
