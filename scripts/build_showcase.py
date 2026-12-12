"""Prepare an offline evidence bundle; no model training or scores are changed."""

from pathlib import Path
import base64
import html
import json
import math
import re
import shutil
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from creditlab.data import ROOT, load_data, split_data

out = ROOT / "showcase"
for folder in ("materials", "figures", "sources"):
    (out / folder).mkdir(parents=True, exist_ok=True)
r = ROOT / "results"


def read(name):
    return pd.read_csv(r / (name + ".csv"))


def js(name):
    return json.loads((r / (name + ".json")).read_text(encoding="utf-8"))


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


performance = []
for method, group in read("performance").groupby("method", sort=False):
    row = {"method": method}
    for metric in ("auc", "accuracy", "balanced_accuracy", "cost"):
        row[metric] = {"mean": float(group[metric].mean()), "sd": float(group[metric].std(ddof=1))}
    performance.append(row)
proxy = []
for feature, group in read("proxy").groupby("feature"):
    proxy.append({"feature": feature, "mean": float(group.sex_auc.mean()), "sd": float(group.sex_auc.std(ddof=1))})
payload = {
    "data": js("data_summary"),
    "performance": performance,
    "proxy": proxy,
    "profiles": read("cluster_profiles").to_dict("records"),
    "fairness": js("fairness_ci"),
    "deltas": js("auc_deltas"),
    "intersections": read("intersectional").query('model == "baseline"').to_dict("records"),
    "manifest": js("run_manifest"),
    "baseline_ci": js("baseline_test_ci"),
    "validation": json.loads((ROOT / "VALIDATION.json").read_text(encoding="utf-8")),
}
(out / "data.json").write_text(
    json.dumps(clean(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
)
df = load_data()
tr, _, te = split_data(df)
reference = {f: {"train": df.iloc[tr][f].tolist(), "test": df.iloc[te][f].tolist()} for f in ("amount", "duration")}
(out / "drift_reference.json").write_text(json.dumps(reference), encoding="utf-8")
for file in (ROOT / "reports").iterdir():
    if file.is_file():
        shutil.copy2(file, out / "materials" / file.name)
for file in (r / "figures").glob("*.png"):
    shutil.copy2(file, out / "figures" / file.name)
for filename in (
    "performance.csv",
    "fairness_ci.json",
    "generator_quality.csv",
    "beta_sweep.csv",
    "cluster_bootstrap.csv",
    "proxy.csv",
    "drift.csv",
):
    shutil.copy2(r / filename, out / "materials" / filename)
for relative in (
    "creditlab/api.py",
    "creditlab/experiment.py",
    "creditlab/generative.py",
    "creditlab/metrics.py",
    "creditlab/showcase.py",
    "tests/test_project.py",
    "tests/test_showcase.py",
    "Dockerfile",
    ".github/workflows/ci.yml",
    "AI_USE.md",
    "README.md",
    "data/raw/german.doc",
):
    target = relative.replace("/", "_").lstrip(".") + ".txt"
    shutil.copy2(ROOT / relative, out / "sources" / target)

# The already executed notebook can be shown without Jupyter or an internet connection.
nb = json.loads((ROOT / "notebooks/RK2_Research.ipynb").read_text(encoding="utf-8"))
pieces = [
    """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RK2 — выполненный notebook</title><style>body{font:16px/1.6 system-ui;max-width:1120px;padding:24px;margin:auto;color:#1c3348;background:#f3f6f8}section{background:white;border:1px solid #dce5ec;border-radius:12px;padding:24px;margin:20px 0}h1,h2,h3{line-height:1.25}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff3f6;padding:15px;font:13px/1.55 Consolas,monospace}table{border-collapse:collapse;font-size:13px;display:block;overflow:auto;max-width:100%}td,th{padding:7px;border:1px solid #dce5ec}a{color:#116d7b}summary{cursor:pointer;color:#116d7b;font-weight:600}.cellout{overflow:auto;margin-top:16px}</style>
<p><a href="/defense/#files">← К порядку защиты</a></p><h1>Выполненный исследовательский notebook</h1>
<p>Это сохранённые результаты выполненных ячеек. Чтение этой страницы не запускает обучение заново. Исходный .ipynb можно скачать ниже; команды повторения есть в README.</p><p><a href="materials/RK2_Research.ipynb" download>Скачать исходный notebook</a></p>"""
]
for i, cell in enumerate(nb["cells"], 1):
    source = "".join(cell.get("source", []))
    if cell["cell_type"] == "markdown":
        lines = []
        for line in source.splitlines():
            m = re.match(r"^(#{1,3}) (.*)", line)
            if m:
                n = len(m[1])
                lines.append(f"<h{n}>{html.escape(m[2])}</h{n}>")
            else:
                lines.append(html.escape(line) + "<br>")
        pieces.append("<section>" + "".join(lines) + "</section>")
    else:
        pieces.append(
            f"<section><details><summary>Ячейка {i}: показать код (execution {cell.get('execution_count')})</summary><pre>{html.escape(source)}</pre></details>"
        )
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                image = "".join(data["image/png"])
                base64.b64decode(image, validate=False)
                pieces.append(
                    f'<div class="cellout"><img alt="Результат ячейки {i}" src="data:image/png;base64,{image}"></div>'
                )
            elif "text/html" in data:
                pieces.append('<div class="cellout">' + "".join(data["text/html"]) + "</div>")
            elif "text/plain" in data:
                pieces.append("<pre>" + html.escape("".join(data["text/plain"])) + "</pre>")
            elif output.get("output_type") == "stream":
                pieces.append("<pre>" + html.escape("".join(output.get("text", []))) + "</pre>")
            elif output.get("output_type") == "error":
                raise RuntimeError("Notebook contains an error; do not publish the showcase")
        pieces.append("</section>")
pieces.append("</html>")
(out / "notebook.html").write_text("".join(pieces), encoding="utf-8")
shutil.copy2(ROOT / "notebooks/RK2_Research.ipynb", out / "materials/RK2_Research.ipynb")
print("Built offline defense evidence and notebook viewer.")
