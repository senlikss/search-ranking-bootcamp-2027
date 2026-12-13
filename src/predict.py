"""Финальный fit выбранных моделей, полный CSV и официальная упаковка."""

import argparse, gc, json, pickle, sys, time, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import (
    load_data,
    train_one,
    feature_selection,
    ROOT,
    RESULTS,
    MODELS,
    log,
)
from src.features import FoldStatistics, PastTargetStatistics
from src.blend import normalize


def predict_bundle(bundle, x, query):
    m = bundle["model"]
    kind = bundle["config"]["kind"]
    x = x[bundle["columns"]].copy()
    if kind.startswith("cat_"):
        for c in ["category", "location_id"]:
            x[c] = x[c].fillna(-1).astype(int).astype(str)
        x["query"] = query.fillna("")
        return m.predict(x.fillna(-999))
    if kind == "lgb_multi":
        p = m.predict(x)
        return p[:, 1] + 3 * p[:, 2]
    if kind == "lgb_two_binary":
        return m[0].predict(x) + 2 * m[1].predict(x)
    if kind == "lgb_conditional":
        return m[0].predict(x) * (1 + 2 * m[1].predict(x))
    if kind == "logistic":
        return m.predict_proba(x.replace(-999, np.nan))[
            :, list(m[-1].classes_).index(True)
        ]
    return m.predict(x)


def save_submission(test, scores, data_dir, path):
    keys = ["search_id", "item_id"]
    sample = pd.read_csv(
        Path(data_dir) / "sample_submission.csv", usecols=keys, dtype=str
    )
    pred = test[keys].copy()
    pred["score"] = scores
    out = sample.merge(pred, on=keys, how="left", sort=False, validate="one_to_one")
    assert (
        len(out) == len(sample) == len(test)
        and not out.duplicated(keys).any()
        and np.isfinite(out.score).all()
    )
    out.to_csv(path, index=False, float_format="%.15g")
    saved = pd.read_csv(
        path, dtype={k: str for k in keys}, float_precision="round_trip"
    )
    assert (
        list(saved) == keys + ["score"]
        and saved[keys].equals(sample)
        and np.isfinite(saved.score).all()
    )
    packed = path.with_name(path.stem + "-top10.txt")
    if packed.exists():
        packed.unlink()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "pack_submission.py"),
            str(path),
            "--candidates",
            str(Path(data_dir) / "test.csv.gz"),
            "--output",
            str(packed),
        ],
        check=True,
    )
    return {
        "csv": str(path.relative_to(ROOT)),
        "packed": str(packed.relative_to(ROOT)),
        "rows": len(saved),
        "searches": test.search_id.nunique(),
        "csv_bytes": path.stat().st_size,
        "packed_bytes": packed.stat().st_size,
    }


def run(args):
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    selection = json.load(open(RESULTS / "selection.json"))
    if (
        any(c["features"] == "text_extended" for c in selection["fixed_configurations"])
        and not (cache / "text_extra.pkl").exists()
    ):
        from src.text_features import build

        build(args.data_dir, cache / "text_extra.pkl")
    train, base, enh, n = load_data(args.data_dir, cache)
    test = pd.read_csv(
        Path(args.data_dir) / "test.csv.gz",
        usecols=lambda c: c != "title",
        dtype={"search_id": str, "item_id": str},
    )
    test.index = np.arange(n, n + len(test))
    preds = {}
    timings = {}
    manifest = []
    parameters = {}
    for config in selection["fixed_configurations"]:
        name = config["name"]
        path = MODELS / f"{name}_final.pkl"
        start = time.perf_counter()
        if path.exists() and not args.refit:
            with path.open("rb") as f:
                bundle = pickle.load(f)
            stat = bundle["statistics"]
        else:
            stat = FoldStatistics().fit(train)
        a = pd.concat([enh.iloc[:n], stat.transform(train)], axis=1)
        b = pd.concat([enh.iloc[n:], stat.transform(test)], axis=1)
        if config["features"] == "past":
            hs = PastTargetStatistics().fit(train)
            a = pd.concat([a, hs.transform(train)], axis=1)
            b = pd.concat([b, hs.transform(test)], axis=1)
        a, b = feature_selection(config, a, b, base, None, None)
        if not path.exists() or args.refit:
            log("FINAL FIT", name, config["fixed_iterations"])
            m, p, best, elapsed = train_one(
                config,
                a,
                b,
                train,
                test,
                None,
                cat_queries=(
                    (train["query"], test["query"])
                    if config["kind"].startswith("cat_")
                    else None
                ),
            )
            bundle = dict(
                model=m, columns=list(a), config=config, best=best, statistics=stat
            )
            with path.open("wb") as f:
                pickle.dump(bundle, f)
            preds[name] = p
        else:
            preds[name] = predict_bundle(bundle, b, test["query"])
        fitted = bundle["model"]

        def describe(m):
            if hasattr(m, "get_all_params"):
                return m.get_all_params()
            if hasattr(m, "params"):
                return m.params
            return m.get_params()

        parameters[name] = {
            "configuration": config,
            "fitted_parameters": (
                [describe(m) for m in fitted]
                if isinstance(fitted, list)
                else describe(fitted)
            ),
            "features": bundle["columns"],
        }
        np.save(RESULTS / f"{name}_test.npy", preds[name].astype("float64"))
        timings[name] = time.perf_counter() - start
        del a, b, bundle
        gc.collect()
    preds["pctr"] = test.pctr.to_numpy()
    scores = np.zeros(len(test))
    for c in selection["components"]:
        scores += c["weight"] * normalize(
            preds[c["model"]], test.search_id, c["normalization"]
        )
    manifest.append(
        save_submission(test, scores, args.data_dir, ROOT / "submission.csv")
    )
    if len(selection["components"]) > 1:
        manifest.append(
            save_submission(
                test,
                preds[selection["single_best"]],
                args.data_dir,
                ROOT / "submission-single.csv",
            )
        )
    latest_selection = json.load(open(RESULTS / "selection.json"))
    (RESULTS / "final_manifest.json").write_text(
        json.dumps(
            {"files": manifest, "fit_seconds": timings, "selection": latest_selection},
            indent=2,
        )
    )
    (RESULTS / "best_parameters.json").write_text(
        json.dumps(
            {"models": parameters, "ensemble": selection["components"]},
            indent=2,
            default=str,
        )
    )
    log("FINAL FILES", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--cache", default=str(ROOT / "cache"))
    p.add_argument("--refit", action="store_true")
    run(p.parse_args())
