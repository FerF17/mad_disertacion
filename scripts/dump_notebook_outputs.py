"""Vuelca a un solo .txt el final de cada log y lo que imprimieron los notebooks.

Uso (desde la raíz del repo):
    python scripts/dump_notebook_outputs.py 04 04b 05 06 > results/prompt_bundle.txt
"""
import json
import sys
from pathlib import Path

NOTEBOOKS = {
    "04": "04_baseline_experiments",
    "04b": "04b_baseline_full_results",
    "05": "05_dl_experiments",
    "06": "06_macro_shift_diagnostic",
}
TAIL = 15


def log_tail(path: Path) -> str:
    if not path.exists():
        return f"(no existe {path})"
    lines = [l for l in path.read_text(errors="replace").splitlines()
             if "[LightGBM]" not in l and "[IPKernelApp]" not in l]
    return "\n".join(lines[-TAIL:])


def notebook_outputs(path: Path) -> str:
    out = []
    for i, cell in enumerate(json.loads(path.read_text())["cells"]):
        if cell["cell_type"] != "code":
            continue
        for o in cell.get("outputs", []):
            data = o.get("data", {})
            if o["output_type"] == "stream" and o.get("name") == "stdout":
                text = "".join(o["text"])
            elif o["output_type"] in ("execute_result", "display_data") and "text/plain" in data:
                text = "".join(data["text/plain"])
            elif o["output_type"] == "error":
                text = f"ERROR {o['ename']}: {o['evalue']}"
            else:
                continue
            if "[LightGBM]" not in text[:12]:
                out.append(f"--- celda {i}\n{text}")
    return "\n".join(out)


for key in sys.argv[1:] or NOTEBOOKS:
    print(f"\n{'#' * 78}\n# nb{key}: final del log\n{'#' * 78}")
    print(log_tail(Path(f"logs/nb{key}.log")))
    print(f"\n{'#' * 78}\n# nb{key}: salidas impresas del notebook\n{'#' * 78}")
    print(notebook_outputs(Path(f"notebooks/{NOTEBOOKS[key]}.ipynb")))
