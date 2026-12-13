"""Запуск готовых моделей или полного локального исследования."""

import argparse, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    env = os.environ.copy()
    if sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = str(ROOT / "vendor") + (
            ":" + env["DYLD_LIBRARY_PATH"] if env.get("DYLD_LIBRARY_PATH") else ""
        )
    env["MPLCONFIGDIR"] = str(Path(args.cache) / "matplotlib")
    Path(args.cache).mkdir(parents=True, exist_ok=True)

    def call(script, *other):
        cmd = [sys.executable, str(ROOT / "src" / script), *map(str, other)]
        print("RUN", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)

    common = ["--data-dir", args.data_dir, "--cache", args.cache]
    if args.full:
        call("eda.py", "--data-dir", args.data_dir, "--out", ROOT / "results")
        call(
            "text_features.py",
            "--data-dir",
            args.data_dir,
            "--output",
            Path(args.cache) / "text_extra.pkl",
        )
        force = ["--force"] if args.force else []
        call("train.py", *common, "--folds", "day2,day3", *force)
        call("tune.py", *common, "--trials", "8")
        call(
            "train.py",
            *common,
            "--only",
            "extra",
            "--config",
            ROOT / "configs/additional_configurations.json",
            "--folds",
            "day2,day3",
            "--record-name",
            "experiments_extra_long.csv",
            *force
        )
        call(
            "train.py",
            *common,
            "--only",
            "extra",
            "--config",
            ROOT / "configs/additional_log_configurations.json",
            "--folds",
            "day2,day3",
            "--record-name",
            "experiments_log_long.csv",
            *force
        )
        call("merge_results.py")
        call("blend.py", "--data-dir", args.data_dir)
        call("freeze_holdout.py")
        call(
            "train.py",
            *common,
            "--only",
            "extra",
            "--config",
            ROOT / "results/all_holdout_configurations.json",
            "--folds",
            "day4",
            "--record-name",
            "experiments_holdout_long.csv",
            *force
        )
        call("blend.py", "--data-dir", args.data_dir, "--holdout-result")
        call(
            "train.py",
            *common,
            "--only",
            "extra",
            "--config",
            ROOT / "results/holdout_configurations.json",
            "--folds",
            "day4_gap3",
            "--record-name",
            "experiments_stress_long.csv",
            *force
        )
        call("blend.py", "--data-dir", args.data_dir, "--stress-result")
    call("predict.py", *common, *(["--refit"] if args.force else []))
    call("verify.py", ROOT / "submission.csv", "--data-dir", args.data_dir)
    if args.full:
        call("analysis.py", *common)
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
        cwd=ROOT,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--cache", default=str(ROOT / "cache"))
    p.add_argument("--full", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    a.data_dir = str(Path(a.data_dir).resolve())
    a.cache = str(Path(a.cache).resolve())
    run(a)
