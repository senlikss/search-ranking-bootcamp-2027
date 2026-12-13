"""Выполнение всех ячеек отчётного ноутбука в установленном Jupyter-ядре."""

import argparse, os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", default="python3")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    a = p.parse_args()
    os.environ["RANKING_DATA_DIR"] = str(Path(a.data_dir).resolve())
    path = ROOT / "notebooks/ranking_solution.ipynb"
    nb = nbformat.read(path, as_version=4)
    NotebookClient(
        nb,
        timeout=240,
        kernel_name=a.kernel,
        resources={"metadata": {"path": str(path.parent)}},
    ).execute()
    nbformat.write(nb, path)
    assert all(c.execution_count is not None for c in nb.cells if c.cell_type == "code")
    assert not any(
        o.output_type == "error"
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.outputs
    )
    print("Все ячейки выполнены, ошибок нет.")
