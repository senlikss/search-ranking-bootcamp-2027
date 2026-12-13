"""Дополнительное сопоставление текста без обучения на validation/test."""

import argparse, re
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import snowballstemmer

COLS = [
    "stem_coverage",
    "stem_jaccard",
    "stem_precision",
    "stem_missing",
    "char3_dice",
    "query_prefix_in_title",
    "latin_coverage",
]


def build(data_dir, output):
    stemmer = snowballstemmer.stemmer("russian")
    stop = {"в", "на", "для", "с", "и", "из", "по", "за", "от", "к", "у", "а", "не"}

    @lru_cache(maxsize=400000)
    def stem(w):
        return stemmer.stemWord(w)

    @lru_cache(maxsize=100000)
    def query(q):
        words = set(re.findall(r"\w+", q))
        return (
            {stem(w) for w in words if w not in stop},
            set(re.findall(r"[a-z]+", q)),
            {q[i : i + 3] for i in range(max(0, len(q) - 2))},
        )

    parts = []
    total = 0
    for name in ["train", "test"]:
        for block in pd.read_csv(
            Path(data_dir) / f"{name}.csv.gz",
            usecols=["query", "title"],
            chunksize=100000,
        ):
            vals = np.empty((len(block), len(COLS)), dtype="float32")
            for row, (q, t) in enumerate(
                zip(block["query"].fillna(""), block.title.fillna(""))
            ):
                q = q.lower().replace("ё", "е")
                t = t.lower().replace("ё", "е")
                qs, ql, qg = query(q)
                ts = {stem(w) for w in set(re.findall(r"\w+", t)) if w not in stop}
                tg = {t[i : i + 3] for i in range(max(0, len(t) - 2))}
                tl = set(re.findall(r"[a-z]+", t))
                inter = qs & ts
                vals[row] = (
                    len(inter) / max(1, len(qs)),
                    len(inter) / max(1, len(qs | ts)),
                    len(inter) / max(1, len(ts)),
                    len(qs - ts),
                    2 * len(qg & tg) / max(1, len(qg) + len(tg)),
                    int(t.startswith(q)) if q else 0,
                    len(ql & tl) / max(1, len(ql)),
                )
            parts.append(vals)
            total += len(block)
            print("text rows", total, flush=True)
    x = pd.DataFrame(np.concatenate(parts), columns=COLS)
    x.to_pickle(output)
    print("SAVED", x.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    build(a.data_dir, a.output)
