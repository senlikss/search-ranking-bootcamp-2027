import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run(data_dir, out):
    out = Path(out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    frames = {
        name: pd.read_csv(Path(data_dir) / f"{name}.csv.gz")
        for name in ["train", "test"]
    }
    tr, te = frames["train"], frames["test"]
    summary = {}
    for name, d in frames.items():
        sizes = d.groupby("search_id").size()
        summary[name] = {
            "rows": len(d),
            "columns": len(d.columns),
            "searches": d.search_id.nunique(),
            "items": d.item_id.nunique(),
            "duplicate_pairs": int(d.duplicated(["search_id", "item_id"]).sum()),
            "duplicate_rows": int(d.duplicated().sum()),
            "days": d.day.value_counts().sort_index().to_dict(),
            "query_size": sizes.describe(percentiles=[0.1, 0.5, 0.9, 0.99]).to_dict(),
        }
        pd.DataFrame(
            {
                "dtype": d.dtypes.astype(str),
                "missing_fraction": d.isna().mean(),
                "unique": d.nunique(),
            }
        ).to_csv(out / f"{name}_schema.csv")
        d.select_dtypes("number").describe(
            percentiles=[0.01, 0.1, 0.5, 0.9, 0.99]
        ).to_csv(out / f"{name}_numeric.csv")
        sizes.rename("size").to_csv(out / f"{name}_group_sizes.csv")
        assert d.groupby("search_id").day.nunique().max() == 1
    summary["train"]["targets"] = tr.target.value_counts().sort_index().to_dict()
    summary["train"]["target_fraction"] = (
        tr.target.value_counts(normalize=True).sort_index().to_dict()
    )
    summary["train"]["zero_action_query_fraction"] = float(
        tr.groupby("search_id").target.max().eq(0).mean()
    )
    summary["test"]["seen_item_row_fraction"] = float(
        te.item_id.isin(set(tr.item_id)).mean()
    )
    summary["test"]["seen_item_unique_fraction"] = float(
        te[["item_id"]].drop_duplicates().item_id.isin(set(tr.item_id)).mean()
    )
    summary["test"]["search_overlap"] = int(len(set(tr.search_id) & set(te.search_id)))
    summary["train"]["inconsistent_category_groups"] = int(
        tr.groupby("search_id").category.nunique().gt(1).sum()
    )
    stats = tr.assign(click=tr.target.gt(0), contact=tr.target.eq(3))
    for col in ["category", "location_id", "day"]:
        stats.groupby(col).agg(
            shows=("target", "size"),
            click_rate=("click", "mean"),
            contact_rate=("contact", "mean"),
            mean_target=("target", "mean"),
            mean_pctr=("pctr", "mean"),
        ).to_csv(out / f"actions_by_{col}.csv")
    for col in ["price", "item_age_days", "pctr"]:
        binned = stats.assign(bin=pd.qcut(stats[col], 10, duplicates="drop"))
        binned.groupby("bin", observed=True).agg(
            shows=("target", "size"),
            click_rate=("click", "mean"),
            contact_rate=("contact", "mean"),
            mean_target=("target", "mean"),
            mean_pctr=("pctr", "mean"),
        ).to_csv(out / f"actions_by_{col}_decile.csv")
    # PSI uses only feature distributions, not test labels.
    drift = []
    for col in tr.select_dtypes("number").columns:
        if col in ["target", "day"] or col not in te:
            continue
        a = tr[col].to_numpy()
        b = te[col].to_numpy()
        edges = np.unique(np.nanquantile(a, np.linspace(0, 1, 11)))
        if len(edges) < 2:
            continue
        edges[0] = -np.inf
        edges[-1] = np.inf
        pa = np.r_[np.histogram(a[np.isfinite(a)], edges)[0], np.isnan(a).sum()].astype(
            float
        )
        pb = np.r_[np.histogram(b[np.isfinite(b)], edges)[0], np.isnan(b).sum()].astype(
            float
        )
        pa = np.maximum(pa / len(a), 1e-6)
        pb = np.maximum(pb / len(b), 1e-6)
        drift.append(
            {
                "feature": col,
                "psi": float(np.sum((pb - pa) * np.log(pb / pa))),
                "train_missing": float(np.isnan(a).mean()),
                "test_missing": float(np.isnan(b).mean()),
            }
        )
    pd.DataFrame(drift).sort_values("psi", ascending=False).to_csv(
        out / "drift.csv", index=False
    )
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 130})
    f, axs = plt.subplots(2, 2, figsize=(12, 8))
    for name, d in frames.items():
        for ax, col, logged in [
            (axs[0, 0], "price", True),
            (axs[0, 1], "item_age_days", True),
            (axs[1, 0], "pctr", False),
        ]:
            v = d[col].to_numpy()
            v = np.log1p(v.clip(0)) if logged else v
            ax.hist(
                v, bins=70, density=True, histtype="step", label=name, linewidth=1.5
            )
            ax.set_xlabel(("log1p " if logged else "") + col)
            ax.legend()
        axs[1, 1].hist(
            d.groupby("search_id").size(),
            bins=np.arange(0, 151, 5),
            histtype="step",
            density=True,
            label=name,
        )
        axs[1, 1].set_xlabel("Объявлений в выдаче")
        axs[1, 1].legend()
    f.suptitle("Распределения признаков train и test")
    f.tight_layout()
    f.savefig(fig / "distributions.png")
    plt.close(f)
    f, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axs, ["pctr", "price", "item_age_days"]):
        z = pd.read_csv(out / f"actions_by_{col}_decile.csv")
        ax.plot(np.arange(1, len(z) + 1), z.click_rate, label="Открытие или контакт")
        ax.plot(np.arange(1, len(z) + 1), z.contact_rate * 10, label="Контакт × 10")
        ax.set_xlabel("Дециль " + col)
        ax.set_ylabel("Частота действия")
        ax.legend(fontsize=8)
    f.suptitle("Связь признаков с действиями (описательная, не причинная)")
    f.tight_layout()
    f.savefig(fig / "action_rates.png")
    plt.close(f)
    z = (
        pd.read_csv(out / "actions_by_category.csv")
        .sort_values("shows", ascending=False)
        .head(20)
    )
    f, ax = plt.subplots(figsize=(11, 4))
    ax.bar(z.category.astype(str), z.click_rate, label="Открытие или контакт")
    ax.plot(
        z.category.astype(str),
        z.contact_rate * 10,
        color="orange",
        label="Контакт × 10",
    )
    ax.set_xlabel("Категория, 20 крупнейших")
    ax.set_ylabel("Частота")
    ax.legend()
    f.tight_layout()
    f.savefig(fig / "categories.png")
    plt.close(f)
    (out / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    run(a.data_dir, a.out)
