"""Полная сверка CSV с шаблоном и независимое декодирование топ-10."""

import argparse, base64, hashlib, json, zlib
from pathlib import Path
import numpy as np
import pandas as pd


def verify(csv, data_dir):
    csv = Path(csv)
    keys = ["search_id", "item_id"]
    s = pd.read_csv(csv, dtype={c: str for c in keys}, float_precision="round_trip")
    t = pd.read_csv(Path(data_dir) / "sample_submission.csv", usecols=keys, dtype=str)
    assert list(s) == keys + ["score"] and len(s) == len(t)
    assert (
        s[keys].equals(t) and not s.duplicated(keys).any() and not s.isna().any().any()
    )
    assert np.isfinite(s.score).all() and pd.api.types.is_numeric_dtype(s.score)
    txt = csv.with_name(csv.stem + "-top10.txt")
    header, fingerprint, encoded = txt.read_text().splitlines()
    assert header == "BOOTCAMP-TOP10-1"
    ordered = s.sort_values(keys).copy()
    h = hashlib.sha256()
    for a, b in ordered[keys].itertuples(index=False, name=None):
        h.update(f"{len(a)}:{a}{len(b)}:{b}".encode())
    assert fingerprint == h.hexdigest()
    ordered["pos"] = ordered.groupby("search_id", sort=False).cumcount()
    sizes = ordered.groupby("search_id", sort=False).size()
    dtype = "u1" if sizes.max() <= 256 else "<u2" if sizes.max() <= 65536 else "<u4"
    decoded = np.frombuffer(
        zlib.decompress(base64.b64decode(encoded, validate=True)), dtype=dtype
    )
    ranked = ordered.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    mask = ranked.groupby("search_id", sort=False).cumcount() < 10
    assert np.array_equal(decoded, ranked.loc[mask, "pos"].to_numpy())
    return dict(
        file=csv.name,
        rows=len(s),
        searches=len(sizes),
        top10_positions=len(decoded),
        finite_scores=True,
        exact_keys_and_order=True,
        roundtrip=True,
        sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
        packed_sha256=hashlib.sha256(txt.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--data-dir", required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.csv, a.data_dir), indent=2))
