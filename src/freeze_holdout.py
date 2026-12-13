"""Фиксация количества деревьев до оценки дня 4: оптимум позднего dev-фолда."""

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def main():
    configurations = {}
    for name in [
        "configurations.json",
        "additional_configurations.json",
        "additional_log_configurations.json",
        "tuned_configuration.json",
    ]:
        if (R / name).exists():
            configurations.update({c["name"]: c for c in json.load(open(R / name))})
    records = pd.read_csv(R / "experiments_long.csv")
    rows = []
    for name, c in configurations.items():
        r = records[(records.model == name) & (records.fold == "day3")]
        if r.empty:
            continue
        value = json.loads(str(r.iloc[0].iterations))
        c = c.copy()
        c["fixed_iterations"] = (
            [max(1, int(v)) for v in value]
            if isinstance(value, list)
            else max(1, int(float(value)))
        )
        rows.append(c)
    selected = json.load(open(R / "selection.json"))["fixed_configurations"]
    priority = {c["name"]: i for i, c in enumerate(selected)}
    # Общий подбор завершён на двух dev-фолдах. На независимом holdout
    # проверяются выбранная система и простые обучаемые baseline.
    keep = set(priority) | {"logistic_raw", "lgb_raw"}
    rows = [c for c in rows if c["name"] in keep]
    rows.sort(key=lambda c: priority.get(c["name"], len(priority)))
    (R / "all_holdout_configurations.json").write_text(json.dumps(rows, indent=2))
    print("Frozen configurations", len(rows))


if __name__ == "__main__":
    main()
