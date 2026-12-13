"""Проверяет совпадение прогнозов после повторной загрузки моделей."""

import argparse, json, pickle, sys, gc
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import ROOT, RESULTS, MODELS
from src.predict import predict_bundle


def run(args):
    n = json.load(open(RESULTS / "eda_summary.json"))["train"]["rows"]
    test = pd.read_csv(
        Path(args.data_dir) / "test.csv.gz",
        usecols=lambda c: c != "title",
        dtype={"search_id": str, "item_id": str},
    )
    ids = np.sort(np.random.default_rng(627).choice(len(test), 512, replace=False))
    d = test.iloc[ids].copy()
    d.index = n + ids
    x = pd.read_pickle(Path(args.cache) / "enhanced.pkl").iloc[n + ids].copy()
    if (Path(args.cache) / "text_extra.pkl").exists():
        x = pd.concat(
            [x, pd.read_pickle(Path(args.cache) / "text_extra.pkl").iloc[n + ids]],
            axis=1,
        )
    results = []
    for config in json.load(open(RESULTS / "selection.json"))["fixed_configurations"]:
        name = config["name"]
        with (MODELS / f"{name}_final.pkl").open("rb") as f:
            bundle = pickle.load(f)
        features = pd.concat([x, bundle["statistics"].transform(d)], axis=1)
        actual = predict_bundle(bundle, features, d["query"])
        expected = np.load(RESULTS / f"{name}_test.npy")[ids]
        delta = float(np.max(np.abs(actual - expected)))
        assert np.allclose(actual, expected, rtol=1e-12, atol=1e-12), (name, delta)
        results.append(
            dict(
                model=name,
                rows=len(ids),
                max_abs_error=delta,
                reloaded_predictions_match=True,
            )
        )
        del bundle, features
        gc.collect()
    (RESULTS / "saved_models_check.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--cache", required=True)
    run(p.parse_args())
