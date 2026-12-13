import json
import numpy as np
from catboost import CatBoostRanker, Pool

rng = np.random.default_rng(627)
x = rng.normal(size=(400, 6))
y = rng.choice([0, 1, 3], 400, p=[0.7, 0.25, 0.05])
g = np.repeat(np.arange(20), 20)
p = Pool(x, y, group_id=g)
pred = {}
params = {}
for label, suffix in [
    ("default", ""),
    ("position", ";dcg_denominator=Position"),
    ("log", ";dcg_denominator=LogPosition"),
]:
    m = CatBoostRanker(
        iterations=60,
        depth=4,
        learning_rate=0.1,
        thread_count=2,
        random_seed=627,
        allow_writing_files=False,
        verbose=False,
        loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base" + suffix,
    )
    m.fit(p)
    pred[label] = m.predict(p)
    params[label] = m.get_all_params()["loss_function"]
result = {
    "parameters": params,
    "max_abs_default_vs_position": float(
        np.max(np.abs(pred["default"] - pred["position"]))
    ),
    "max_abs_default_vs_log": float(np.max(np.abs(pred["default"] - pred["log"]))),
}
print(json.dumps(result, indent=2))
open(
    __import__("pathlib").Path(__file__).resolve().parents[1]
    / "results/catboost_discount_check.json",
    "w",
).write(json.dumps(result, indent=2))
