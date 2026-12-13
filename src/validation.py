"""Expanding-window: 3 фолда с целым днём embargo перед валидацией."""

import numpy as np

SEED = 627
FOLDS = [(0, 2), (1, 3), (2, 4)]


def temporal_folds(data, stress=False):
    for train_last, valid_day in FOLDS:
        train = np.flatnonzero(data.day.to_numpy() <= train_last)
        valid = np.flatnonzero(data.day.to_numpy() == valid_day)
        assert set(data.search_id.iloc[train]).isdisjoint(data.search_id.iloc[valid])
        yield f"day{valid_day}", train, valid
    if stress:
        yield "day4_gap3", np.flatnonzero(data.day.to_numpy() == 0), np.flatnonzero(
            data.day.to_numpy() == 4
        )
