"""Реальные эксперименты, запись метрик/OOF/моделей, без доступа к target test."""

import argparse, gc, json, os, pickle, time, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import (
    RAW,
    TEXT,
    base_features,
    enhance,
    FoldStatistics,
    PastTargetStatistics,
)
from src.metrics import NDCG10
from src.validation import temporal_folds, SEED

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
THREADS = 6


def log(*v):
    print(*v, flush=True)


def json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    return str(x)


def load_data(data_dir, cache):
    signature = {
        name: {
            "bytes": (Path(data_dir) / name).stat().st_size,
            "mtime_ns": (Path(data_dir) / name).stat().st_mtime_ns,
        }
        for name in ["train.csv.gz", "test.csv.gz"]
    }
    signature_path = cache / "input_signature.json"
    if signature_path.exists() and json.load(open(signature_path)) != signature:
        raise ValueError("Входные файлы изменились: используйте новый каталог --cache")
    signature_path.write_text(json.dumps(signature, indent=2))
    cols = lambda c: c != "title"
    tr = pd.read_csv(
        Path(data_dir) / "train.csv.gz",
        usecols=cols,
        dtype={"search_id": str, "item_id": str},
    )
    te = pd.read_csv(
        Path(data_dir) / "test.csv.gz",
        usecols=cols,
        dtype={"search_id": str, "item_id": str},
    )
    d = pd.concat([tr, te], ignore_index=True)
    n = len(tr)
    assert set(tr.search_id).isdisjoint(
        set(te.search_id)
    ), "search_id пересекаются между train и test"
    basepath = cache / "base.pkl"
    enhancedpath = cache / "enhanced.pkl"
    if basepath.exists():
        base = pd.read_pickle(basepath)
    else:
        full = pd.concat(
            [
                pd.read_csv(Path(data_dir) / "train.csv.gz"),
                pd.read_csv(Path(data_dir) / "test.csv.gz"),
            ],
            ignore_index=True,
        )
        base = base_features(full)
        base.to_pickle(basepath)
        del full
        gc.collect()
    assert len(base) == len(d), "Кэш признаков не соответствует входным данным"
    if enhancedpath.exists():
        x = pd.read_pickle(enhancedpath)
    else:
        x = enhance(base, d)
        x.to_pickle(enhancedpath)
    textpath = cache / "text_extra.pkl"
    if textpath.exists():
        extra = pd.read_pickle(textpath)
        assert len(extra) == len(x)
        x = pd.concat([x, extra], axis=1)
    # Дальше от базового набора нужны только имена колонок; сами числа уже в x.
    base_columns = pd.DataFrame(columns=base.columns)
    del te, d, base
    gc.collect()
    return tr, base_columns, x, n


def fold_features(tr, base, enh, ti, vi, history=False):
    stat = FoldStatistics().fit(tr.iloc[ti])
    a = pd.concat([enh.iloc[ti], stat.transform(tr.iloc[ti])], axis=1)
    b = pd.concat([enh.iloc[vi], stat.transform(tr.iloc[vi])], axis=1)
    if history:
        hs = PastTargetStatistics().fit(tr.iloc[ti])
        a = pd.concat([a, hs.transform(tr.iloc[ti])], axis=1)
        b = pd.concat([b, hs.transform(tr.iloc[vi])], axis=1)
    return a, b, stat


def train_one(config, a, b, train, valid, metric, cat_queries=None, rounds=None):
    import lightgbm as lgb
    from catboost import CatBoostRanker, Pool

    kind = config["kind"]
    params = config.get("params", {})
    fixed = config.get("fixed_iterations")
    fixed_list = fixed if isinstance(fixed, list) else None
    iterations = (
        (max(fixed_list) if fixed_list else fixed)
        or rounds
        or config.get("rounds", 600)
    )
    active_t = (
        train.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
    )
    active_v = (
        valid.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
        if "target" in valid
        else np.zeros(len(valid), dtype=bool)
    )
    ya = train.target.to_numpy()
    yb = valid.target.to_numpy() if "target" in valid else None

    def group(df):
        return df.groupby("search_id", sort=False).size().to_numpy()

    def pointscore(pred, objective):
        if objective == "multiclass":
            return pred[:, 1] + 3 * pred[:, 2]
        return pred

    start = time.perf_counter()
    common = dict(
        num_threads=THREADS,
        verbosity=-1,
        seed=SEED,
        feature_fraction_seed=SEED,
        bagging_seed=SEED,
        deterministic=True,
        force_col_wise=True,
    )
    cats = [c for c in ["category", "location_id"] if c in a]
    if kind == "logistic":
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.linear_model import LogisticRegression

        nums = [c for c in a if c not in cats]
        trans = ColumnTransformer(
            [
                (
                    "numeric",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    nums,
                ),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), cats),
            ]
        )
        m = make_pipeline(
            trans, LogisticRegression(C=0.1, max_iter=200, random_state=SEED)
        )
        # Fixed uniform sample for this baseline only. No target-dependent subsampling.
        ids = np.random.default_rng(SEED).choice(
            len(a), min(400000, len(a)), replace=False
        )
        m.fit(a.iloc[ids].replace(-999, np.nan), ya[ids] > 0)
        pred = m.predict_proba(b.replace(-999, np.nan))[
            :, list(m[-1].classes_).index(True)
        ]
        best = 200
    elif kind.startswith("cat_"):
        # Нулевые группы не дают ranking-пар; не копируем их многократно в Pool.
        ac = a.iloc[np.flatnonzero(active_t)].copy()
        bc = b.copy()
        for c in cats:
            ac[c] = ac[c].fillna(-1).astype(int).astype(str)
            bc[c] = bc[c].fillna(-1).astype(int).astype(str)
        if cat_queries is not None:
            ac["query"] = cat_queries[0].fillna("")
            bc["query"] = cat_queries[1].fillna("")
            cats = cats + ["query"]
        ac = ac.fillna(-999)
        bc = bc.fillna(-999)
        loss = {
            "cat_ndcg": "YetiRank:mode=NDCG;top=10;dcg_type=Base",
            "cat_position": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=Position",
            "cat_logndcg": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
            "cat_softmax": "QuerySoftMax",
            "cat_pairwise": "YetiRankPairwise:mode=NDCG;top=10;dcg_type=Base",
            "cat_logpairwise": "YetiRankPairwise:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
        }[kind]
        catparams = dict(depth=6, learning_rate=0.06, l2_leaf_reg=5)
        catparams.update(params)
        m = CatBoostRanker(
            iterations=iterations,
            loss_function=loss,
            eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
            random_seed=SEED,
            thread_count=THREADS,
            allow_writing_files=False,
            verbose=100,
            **catparams,
        )
        pa = Pool(
            ac, ya[active_t], group_id=train.search_id[active_t], cat_features=cats
        )
        pb = (
            None
            if fixed
            else Pool(
                bc.iloc[np.flatnonzero(active_v)],
                yb[active_v],
                group_id=valid.search_id[active_v],
                cat_features=cats,
            )
        )
        if fixed:
            m.fit(pa)
        else:
            m.fit(pa, eval_set=pb, early_stopping_rounds=70)
        pred = m.predict(bc)
        best = m.tree_count_
        del pa, pb, ac, bc
    elif kind == "xgb_rank":
        from xgboost import XGBRanker

        # Integer category codes stay explicit ordinal features; high cardinality query is omitted.
        m = XGBRanker(
            objective="rank:ndcg",
            ndcg_exp_gain=False,
            eval_metric="ndcg@10",
            tree_method="hist",
            max_depth=6,
            learning_rate=0.06,
            n_estimators=iterations,
            subsample=0.85,
            colsample_bytree=0.9,
            reg_lambda=10,
            n_jobs=THREADS,
            random_state=SEED,
            lambdarank_pair_method="topk",
            lambdarank_num_pair_per_sample=10,
            early_stopping_rounds=None if fixed else 70,
            **params,
        )
        fitargs = (
            {}
            if fixed
            else dict(
                eval_set=[(b.iloc[np.flatnonzero(active_v)], yb[active_v])],
                eval_group=[group(valid.loc[active_v])],
                verbose=100,
            )
        )
        m.fit(
            a.iloc[np.flatnonzero(active_t)],
            ya[active_t],
            group=group(train.loc[active_t]),
            **fitargs,
        )
        pred = m.predict(b)
        best = iterations if fixed else m.best_iteration + 1
    else:
        pp = dict(
            learning_rate=0.05,
            num_leaves=31,
            min_data_in_leaf=100,
            lambda_l2=10,
            feature_fraction=0.9,
            **common,
        )
        pp.update(params)
        callbacks = [lgb.log_evaluation(100)]
        if not fixed:
            callbacks.insert(0, lgb.early_stopping(60, verbose=False))
        if kind == "lgb_rank":
            pp.update(
                objective="lambdarank",
                label_gain=[0, 1, 2, 3],
                metric="ndcg",
                ndcg_eval_at=[10],
                lambdarank_truncation_level=13,
            )
            da = lgb.Dataset(
                a.iloc[np.flatnonzero(active_t)],
                label=ya[active_t],
                group=group(train.loc[active_t]),
                categorical_feature=cats,
                free_raw_data=True,
            )
            db = (
                None
                if fixed
                else lgb.Dataset(
                    b.iloc[np.flatnonzero(active_v)],
                    label=yb[active_v],
                    group=group(valid.loc[active_v]),
                    categorical_feature=cats,
                    reference=da,
                )
            )
            m = lgb.train(
                pp,
                da,
                num_boost_round=iterations,
                valid_sets=[] if fixed else [db],
                callbacks=callbacks,
            )
            pred = m.predict(b)
            best = iterations if fixed else m.best_iteration
        elif kind == "lgb_two_binary":
            models = []
            pred = np.zeros(len(b))
            bests = []
            for model_no, (what, weight) in enumerate([("click", 1), ("contact", 2)]):
                pp.update(objective="binary", metric="None")
                yy = (ya > 0).astype(int) if what == "click" else (ya == 3).astype(int)
                vv = (
                    None
                    if fixed
                    else (
                        (yb > 0).astype(int)
                        if what == "click"
                        else (yb == 3).astype(int)
                    )
                )
                da = lgb.Dataset(a, label=yy, categorical_feature=cats)
                db = (
                    None
                    if fixed
                    else lgb.Dataset(
                        b, label=vv, categorical_feature=cats, reference=da
                    )
                )
                # Select contact model by its contribution to actual value ranking.
                prior = pred.copy()

                def ev(p, d):
                    return "ndcg10", metric(prior + weight * p), True

                count = fixed_list[model_no] if fixed_list else min(iterations, 500)
                model = lgb.train(
                    pp,
                    da,
                    num_boost_round=count,
                    valid_sets=[] if fixed else [db],
                    feval=ev,
                    callbacks=callbacks,
                )
                pred += weight * model.predict(b)
                models.append(model)
                bests.append(count if fixed else model.best_iteration)
            m = models
            best = bests
        elif kind == "lgb_conditional":
            # Click model on all shows, contact model on clicked/contacted shows only.
            pp.update(objective="binary", metric="None")
            positive = ya > 0
            da = lgb.Dataset(a, label=positive.astype(int), categorical_feature=cats)
            db = (
                None
                if fixed
                else lgb.Dataset(
                    b,
                    label=(yb > 0).astype(int),
                    categorical_feature=cats,
                    reference=da,
                )
            )
            count1 = fixed_list[0] if fixed_list else min(iterations, 500)
            first = lgb.train(
                pp,
                da,
                num_boost_round=count1,
                valid_sets=[] if fixed else [db],
                feval=lambda p, d: ("ndcg10", metric(p), True),
                callbacks=callbacks,
            )
            pc = first.predict(b)
            da = lgb.Dataset(
                a.loc[positive],
                label=(ya[positive] == 3).astype(int),
                categorical_feature=cats,
            )
            db = (
                None
                if fixed
                else lgb.Dataset(
                    b,
                    label=(yb == 3).astype(int),
                    categorical_feature=cats,
                    reference=da,
                )
            )
            count2 = fixed_list[1] if fixed_list else min(iterations, 400)
            second = lgb.train(
                pp,
                da,
                num_boost_round=count2,
                valid_sets=[] if fixed else [db],
                feval=lambda p, d: ("ndcg10", metric(pc * (1 + 2 * p)), True),
                callbacks=callbacks,
            )
            pred = pc * (1 + 2 * second.predict(b))
            m = [first, second]
            best = (
                [count1, count2]
                if fixed
                else [first.best_iteration, second.best_iteration]
            )
        else:
            objective = "multiclass" if kind == "lgb_multi" else "regression"
            pp.update(objective=objective, metric="None")
            labels = ya if objective == "regression" else np.searchsorted([0, 1, 3], ya)
            vl = (
                None
                if fixed
                else (
                    yb if objective == "regression" else np.searchsorted([0, 1, 3], yb)
                )
            )
            if objective == "multiclass":
                pp["num_class"] = 3
            da = lgb.Dataset(a, label=labels, categorical_feature=cats)
            db = (
                None
                if fixed
                else lgb.Dataset(b, label=vl, categorical_feature=cats, reference=da)
            )
            m = lgb.train(
                pp,
                da,
                num_boost_round=iterations,
                valid_sets=[] if fixed else [db],
                feval=lambda p, d: ("ndcg10", metric(pointscore(p, objective)), True),
                callbacks=callbacks,
            )
            pred = pointscore(m.predict(b), objective)
            best = iterations if fixed else m.best_iteration
    elapsed = time.perf_counter() - start
    return m, pred, best, elapsed


def configurations():
    return [
        dict(name="logistic_raw", kind="logistic", features="raw"),
        dict(
            name="lgb_raw",
            kind="lgb_rank",
            features="raw",
            rounds=450,
            params={"num_leaves": 15},
        ),
        dict(name="lgb_core", kind="lgb_rank", features="core", rounds=650),
        dict(name="lgb_enhanced", kind="lgb_rank", features="enhanced", rounds=800),
        dict(name="lgb_no_text", kind="lgb_rank", features="no_text", rounds=650),
        dict(
            name="lgb_no_history_user", kind="lgb_rank", features="no_user", rounds=650
        ),
        dict(name="lgb_past", kind="lgb_rank", features="past", rounds=750),
        dict(name="cat_ndcg", kind="cat_ndcg", features="enhanced", rounds=750),
        dict(name="cat_softmax", kind="cat_softmax", features="enhanced", rounds=550),
        dict(name="cat_pairwise", kind="cat_pairwise", features="core", rounds=300),
        dict(name="xgb_rank", kind="xgb_rank", features="enhanced", rounds=650),
        dict(name="lgb_multiclass", kind="lgb_multi", features="enhanced", rounds=550),
        dict(
            name="lgb_two_binary",
            kind="lgb_two_binary",
            features="enhanced",
            rounds=500,
        ),
        dict(
            name="lgb_conditional",
            kind="lgb_conditional",
            features="enhanced",
            rounds=450,
        ),
        dict(name="lgb_regression", kind="lgb_reg", features="enhanced", rounds=550),
    ]


def feature_selection(config, a, b, base, ti, vi):
    feat = config["features"]
    if feat != "text_extended":
        ordinary = [
            c
            for c in a
            if not c.startswith(("stem_", "char3_", "query_prefix_", "latin_"))
        ]
        a = a[ordinary]
        b = b[ordinary]
    if feat == "raw":
        cols = [c for c in RAW if c in a]
    elif feat == "core":
        cols = [c for c in base if c != "query"]
    elif feat == "no_text":
        cols = [
            c
            for c in a
            if c not in TEXT
            and not c.startswith(("stem_", "char3_", "query_prefix_", "latin_"))
        ]
    elif feat == "no_user":
        cols = [c for c in a if not ("user_" in c or "vs_user" in c)]
    elif feat == "no_recency":
        cols = [c for c in a if "hours_since_view" not in c]
    elif feat == "no_extra_text":
        cols = [
            c
            for c in a
            if not c.startswith(("stem_", "char3_", "query_prefix_", "latin_"))
        ]
    else:
        cols = list(a)
    return a[cols].copy(), b[cols].copy()


def run(args):
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    tr, base, enh, n = load_data(args.data_dir, cache)
    log("LOADED", len(tr), "features", len(enh.columns))
    configs = configurations()
    if args.only:
        configs = [c for c in configs if c["name"] in args.only.split(",")]
    if args.config:
        configs += json.load(open(args.config))
    if (
        any(c["features"] == "text_extended" for c in configs)
        and not (cache / "text_extra.pkl").exists()
    ):
        raise FileNotFoundError(
            "Сначала запустите src/text_features.py для text_extra.pkl"
        )
    recordpath = RESULTS / args.record_name
    records = pd.read_csv(recordpath).to_dict("records") if recordpath.exists() else []
    (RESULTS / "configurations.json").write_text(json.dumps(configurations(), indent=2))
    for fold, ti, vi in temporal_folds(
        tr, stress=bool(args.folds and "day4_gap3" in args.folds)
    ):
        if args.folds and fold not in args.folds.split(","):
            continue
        log("FOLD", fold, len(ti), len(vi))
        np.save(RESULTS / f"{fold}_indices.npy", vi)
        vt = tr.iloc[vi]
        metric = NDCG10(vt, vt.target)
        for name, pred in [
            ("constant", np.zeros(len(vi))),
            ("pctr", vt.pctr.to_numpy()),
        ]:
            if (
                not any(r["model"] == name and r["fold"] == fold for r in records)
                or not (RESULTS / f"{name}_{fold}.npy").exists()
            ):
                records = [
                    r for r in records if not (r["model"] == name and r["fold"] == fold)
                ]
                records.append(
                    dict(
                        model=name,
                        fold=fold,
                        features="none",
                        ndcg10=metric(pred),
                        seconds=0,
                        iterations=0,
                    )
                )
                np.save(RESULTS / f"{name}_{fold}.npy", pred.astype("float32"))
        a, b, stat = fold_features(tr, base, enh, ti, vi)
        for config in configs:
            name = config["name"]
            path = MODELS / f"{name}_{fold}.pkl"
            if (
                any(r["model"] == name and r["fold"] == fold for r in records)
                and (RESULTS / f"{name}_{fold}.npy").exists()
                and not args.force
            ):
                continue
            records = [
                r for r in records if not (r["model"] == name and r["fold"] == fold)
            ]
            log("START", name, fold)
            aa, bb = a, b
            if config["features"] == "past":
                aa, bb, _ = fold_features(tr, base, enh, ti, vi, history=True)
            aa, bb = feature_selection(config, aa, bb, base, ti, vi)
            model, pred, best, seconds = train_one(
                config,
                aa,
                bb,
                tr.iloc[ti],
                vt,
                metric,
                cat_queries=(
                    (tr["query"].iloc[ti], tr["query"].iloc[vi])
                    if config["kind"].startswith("cat_")
                    else None
                ),
            )
            score = metric(pred)
            log("RESULT", name, fold, score, "seconds", round(seconds, 1), "best", best)
            np.save(RESULTS / f"{name}_{fold}.npy", pred.astype("float32"))
            if config["kind"] == "lgb_multi":
                np.save(
                    RESULTS / f"{name}_{fold}_probabilities.npy",
                    model.predict(bb).astype("float32"),
                )
            if config["kind"] in ["lgb_two_binary", "lgb_conditional"]:
                np.save(
                    RESULTS / f"{name}_{fold}_probabilities.npy",
                    np.column_stack([mm.predict(bb) for mm in model]).astype("float32"),
                )
            with path.open("wb") as f:
                pickle.dump(
                    {
                        "model": model,
                        "columns": list(aa),
                        "config": config,
                        "best": best,
                        "statistics": stat,
                    },
                    f,
                )
            records.append(
                dict(
                    model=name,
                    fold=fold,
                    features=config["features"],
                    ndcg10=score,
                    seconds=seconds,
                    iterations=json.dumps(best, default=json_default),
                )
            )
            pd.DataFrame(records).to_csv(recordpath, index=False)
            del model, aa, bb
            gc.collect()
        pd.DataFrame(records).to_csv(recordpath, index=False)
        del a, b
        gc.collect()
    log("DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--cache", default=str(ROOT / "cache"))
    p.add_argument("--only")
    p.add_argument("--folds")
    p.add_argument("--config")
    p.add_argument("--record-name", default="experiments_long.csv")
    p.add_argument("--force", action="store_true")
    run(p.parse_args())
