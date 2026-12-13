"""Точная метрика задания: линейный gain, лексикографическое разрешение ties."""

import numpy as np
import pandas as pd


class NDCG10:
    def __init__(self, keys, target, k=10):
        self.k = k
        self.y = np.asarray(target, dtype=np.float64)
        self.names, self.group = np.unique(
            keys["search_id"].astype(str), return_inverse=True
        )
        _, self.item = np.unique(keys["item_id"].astype(str), return_inverse=True)
        self.n_groups = len(self.names)
        self.ideal = self._dcg(self.y)
        self.active = self.ideal > 0
        self.used = self.active[self.group]

    def _dcg(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if len(scores) != len(self.y) or not np.isfinite(scores).all():
            raise ValueError("Ожидается один конечный score на строку")
        use = getattr(self, "used", np.ones(len(self.y), dtype=bool))
        y = self.y[use]
        group = self.group[use]
        item = self.item[use]
        scores = scores[use]
        if not len(y):
            return np.zeros(self.n_groups)
        order = np.lexsort((item, -scores, group))
        g = group[order]
        starts = np.maximum.accumulate(
            np.where(np.r_[True, g[1:] != g[:-1]], np.arange(len(g)), 0)
        )
        rank = np.arange(len(g)) - starts + 1
        use = rank <= self.k
        return np.bincount(
            g[use],
            weights=y[order[use]] / np.log2(rank[use] + 1),
            minlength=self.n_groups,
        )

    def per_query(self, scores):
        result = np.full(self.n_groups, np.nan)
        dcg = self._dcg(scores)
        result[self.active] = dcg[self.active] / self.ideal[self.active]
        return pd.Series(result, index=self.names, name="ndcg10")

    def __call__(self, scores):
        values = self.per_query(scores).to_numpy()
        return float(np.nanmean(values)) if self.active.any() else float("nan")


def ndcg10(keys, target, scores):
    return NDCG10(keys, target)(scores)
