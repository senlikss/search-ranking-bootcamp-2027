"""Детерминированные признаки и преобразования, обучаемые только на train."""

import re
import numpy as np
import pandas as pd


def base_features(d):
    f = d.drop(
        columns=["search_id", "item_id", "target", "title", "query"], errors="ignore"
    ).copy()
    for c in ["category", "location_id"]:
        f[c] = f[c].fillna(-1).astype(int).astype(str)
    f["query"] = d["query"].fillna("").str.lower()
    for c in [
        "price",
        "item_age_days",
        "pctr",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_item_hours_since_view",
        "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d",
    ]:
        f["log_" + c] = np.log1p(d[c].clip(lower=0))
    g = d.groupby("search_id", sort=False)
    f["group_size"] = g.item_id.transform("size")
    for c in [
        "pctr",
        "price",
        "item_age_days",
        "price_vs_user_logcat_median_7d",
        "user_item_views_7d",
    ]:
        f[c + "_rank"] = g[c].rank(pct=True)
        f[c + "_delta"] = d[c] - g[c].transform("mean")
        if c in ["price", "pctr", "item_age_days"]:
            f[c + "_relative"] = d[c] / g[c].transform("median").replace(0, np.nan)
    log("text matching", len(d))
    cache = {}

    def tokens(x):
        if x not in cache:
            cache[x] = set(re.findall(r"[\w]+", x.lower().replace("ё", "е")))
        return cache[x]

    vals = np.empty((len(d), 9), dtype="float32")
    for row, (q, t) in enumerate(zip(d["query"].fillna(""), d["title"].fillna(""))):
        qs = tokens(q)
        ts = set(re.findall(r"[\w]+", t.lower().replace("ё", "е")))
        inter = qs & ts
        qn = {x for x in qs if any(c.isdigit() for c in x)}
        tn = {x for x in ts if any(c.isdigit() for c in x)}
        vals[row] = (
            len(t),
            len(ts),
            len(qs),
            len(inter) / max(1, len(qs)),
            len(inter) / max(1, len(qs | ts)),
            len(qn & tn) / max(1, len(qn)),
            len(qn - tn),
            int(q.lower() in t.lower()) if q else 0,
            int("[скрыто]" in t.lower()),
        )
    for i, c in enumerate(
        [
            "title_length",
            "title_words",
            "query_words",
            "query_coverage",
            "jaccard",
            "number_coverage",
            "missing_numbers",
            "exact_query",
            "hidden",
        ]
    ):
        f[c] = vals[:, i]
    for c in f:
        if c not in ["query", "category", "location_id"]:
            f[c] = (
                pd.to_numeric(f[c], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(-999)
                .astype("float32")
            )
    return f


RAW = [
    "day",
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
TEXT = [
    "title_length",
    "title_words",
    "query_words",
    "query_coverage",
    "jaccard",
    "number_coverage",
    "missing_numbers",
    "exact_query",
    "hidden",
]


def enhance(base, data):
    """Только доступные кандидаты текущей выдачи: без target и межгруппового fit."""
    x = base.drop(columns="query").copy()
    x["category"] = pd.to_numeric(x.category).astype("int32")
    x["location_id"] = pd.to_numeric(x.location_id).astype("int32")
    g = data.groupby("search_id", sort=False)
    for col in ["price", "pctr", "item_age_days"]:
        for stat in ["mean", "median", "min", "max", "std"]:
            x[f"group_{col}_{stat}"] = (
                g[col].transform(stat).fillna(0).astype("float32")
            )
        denom = g[col].transform("mean").replace(0, np.nan)
        x[f"{col}_vs_mean"] = (data[col] / denom).astype("float32")
        x[f"{col}_vs_max"] = (
            data[col] / g[col].transform("max").replace(0, np.nan)
        ).astype("float32")
        x[f"{col}_zscore"] = (
            (data[col] - g[col].transform("mean"))
            / g[col].transform("std").replace(0, np.nan)
        ).astype("float32")
    p = data.pctr.clip(1e-6, 1 - 1e-6)
    x["pctr_logit"] = np.log(p / (1 - p)).astype("float32")
    x["pctr_sq"] = (p * p).astype("float32")
    x["pctr_logprice"] = (p * np.log1p(data.price.clip(lower=0))).astype("float32")
    x["pctr_logage"] = (p * np.log1p(data.item_age_days.clip(lower=0))).astype(
        "float32"
    )
    x["age_sqrt"] = np.sqrt(data.item_age_days.clip(lower=0)).astype("float32")
    return x.replace([np.inf, -np.inf], np.nan).astype("float32")


class FoldStatistics:
    """Частоты/медианы только по обучающей части; unknown получают prior."""

    def fit(self, data):
        self.maps = {}
        self.medians = {}
        for key in ["item_id", "category", "location_id", "query"]:
            self.maps[key] = data[key].value_counts(dropna=False)
        for key in ["category", "location_id"]:
            self.medians[key] = data.groupby(key).price.median()
        self.price_median = float(data.price.median())
        return self

    def transform(self, data):
        out = pd.DataFrame(index=data.index)
        for key, counts in self.maps.items():
            out[key + "_logfreq"] = np.log1p(data[key].map(counts).fillna(0)).astype(
                "float32"
            )
        for key, medians in self.medians.items():
            med = data[key].map(medians).fillna(self.price_median).clip(lower=1)
            out["price_vs_" + key + "_median"] = np.log(
                (data.price.clip(lower=0) + 1) / (med + 1)
            ).astype("float32")
        return out


class PastTargetStatistics:
    """Статистика с embargo: для дня d используются события не позднее d-2.

    Все ключи/target берутся из переданного train. Validation никогда не обновляет
    состояние. Сглаживание уменьшает дисперсию на редких объявлениях.
    """

    keys = ["item_id", "category", "location_id", "query"]

    def fit(self, train):
        self.train = train[["day", "target"] + self.keys].copy()
        return self

    def _transform_day(self, data, past):
        out = pd.DataFrame(index=data.index)
        # При полном отсутствии прошлого нет оценённого по будущим дням prior.
        prior = 0.0
        contact_prior = 0.0
        if len(past):
            prior = float(past.target.mean())
            contact_prior = float((past.target == 3).mean())
        for key in self.keys:
            if len(past):
                z = (
                    past.assign(contact=(past.target == 3).astype(int))
                    .groupby(key)
                    .agg(
                        n=("target", "size"), s=("target", "sum"), c=("contact", "sum")
                    )
                )
                n = data[key].map(z.n).fillna(0)
                s = data[key].map(z.s).fillna(0)
                c = data[key].map(z.c).fillna(0)
            else:
                n = pd.Series(0, index=data.index)
                s = n
                c = n
            alpha = 30 if key == "item_id" else 200
            out[key + "_past_logcount"] = np.log1p(n).astype("float32")
            out[key + "_past_value"] = ((s + alpha * prior) / (n + alpha)).astype(
                "float32"
            )
            out[key + "_past_contact"] = (
                (c + alpha * contact_prior) / (n + alpha)
            ).astype("float32")
        return out

    def transform(self, data):
        parts = []
        for day, block in data.groupby("day", sort=False):
            past = self.train[self.train.day <= day - 2]
            parts.append(self._transform_day(block, past))
        return pd.concat(parts).reindex(data.index)
