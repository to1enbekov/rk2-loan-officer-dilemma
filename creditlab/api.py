"""Local educational scoring API; recorded sex is never an input."""

from functools import lru_cache
import html
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from creditlab.data import ROOT, FEATURES, NUM, sha256
from creditlab.showcase import router as showcase_router

app = FastAPI(
    title="The Loan Officer's Dilemma",
    version="1.0.0",
    description="Historical benchmark demo. Human review required; no lending use.",
)
app.include_router(showcase_router)
app.mount("/defense", StaticFiles(directory=ROOT / "showcase", html=True), name="defense")


class Applicant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    checking: Literal["A11", "A12", "A13", "A14"]
    duration: int = Field(ge=1, le=120)
    history: Literal["A30", "A31", "A32", "A33", "A34"]
    purpose: Literal["A40", "A41", "A42", "A43", "A44", "A45", "A46", "A48", "A49", "A410"]
    amount: int = Field(ge=1, le=100000)
    savings: Literal["A61", "A62", "A63", "A64", "A65"]
    employment: Literal["A71", "A72", "A73", "A74", "A75"]
    installment: int = Field(ge=1, le=4)
    debtors: Literal["A101", "A102", "A103"]
    residence: int = Field(ge=1, le=4)
    property: Literal["A121", "A122", "A123", "A124"]
    age: int = Field(ge=18, le=100)
    other_plans: Literal["A141", "A142", "A143"]
    housing: Literal["A151", "A152", "A153"]
    existing_credits: int = Field(ge=1, le=4)
    job: Literal["A171", "A172", "A173", "A174"]
    dependents: int = Field(ge=1, le=2)
    telephone: Literal["A191", "A192"]
    foreign_worker: Literal["A201", "A202"]


@lru_cache(maxsize=1)
def load_bundle():
    path = Path(os.environ.get("CREDIT_MODEL_PATH", ROOT / "models/credit_model.joblib"))
    if not path.is_file():
        raise HTTPException(status_code=503, detail="Model artifact is unavailable")
    return joblib.load(path), sha256(path)


@app.get("/health")
def health():
    bundle, digest = load_bundle()
    return {
        "status": "ok",
        "model_version": bundle["model_version"],
        "model_sha256": digest,
        "purpose": "educational_demo",
    }


@app.post("/predict")
def predict(applicant: Applicant):
    bundle, _ = load_bundle()
    frame = pd.DataFrame([applicant.model_dump()])[FEATURES]
    try:
        x = bundle["preprocessor"].transform(frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Category absent from training vocabulary") from exc
    probability = float(bundle["classifier"].predict_proba(x)[0, 1])
    contributions = x[0] * bundle["classifier"].coef_[0]
    names = bundle["preprocessor"].get_feature_names_out()
    selected = np.argsort(abs(contributions))[-3:][::-1]
    return {
        "probability_good_credit_label": probability,
        "predicted_good_label": probability >= bundle["threshold"],
        "threshold": bundle["threshold"],
        "model_version": bundle["model_version"],
        "review_required": True,
        "explanation": [{"feature": str(names[i]), "log_odds_contribution": float(contributions[i])} for i in selected],
        "notice": "Historical German Credit label, not a calibrated default probability or a lending decision.",
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo():
    example = {
        "checking": "A12",
        "duration": 24,
        "history": "A32",
        "purpose": "A43",
        "amount": 3500,
        "savings": "A61",
        "employment": "A73",
        "installment": 2,
        "debtors": "A101",
        "residence": 2,
        "property": "A121",
        "age": 35,
        "other_plans": "A143",
        "housing": "A152",
        "existing_credits": 1,
        "job": "A173",
        "dependents": 1,
        "telephone": "A192",
        "foreign_worker": "A201",
    }
    controls = []
    schema = Applicant.model_json_schema()["properties"]
    for name in FEATURES:
        prop = schema[name]
        if "enum" in prop:
            options = "".join(
                f"<option {'selected' if value == example[name] else ''}>{value}</option>" for value in prop["enum"]
            )
            control = f'<select name="{name}">{options}</select>'
        else:
            control = f'<input required type="number" name="{name}" value="{example[name]}" min="{prop["minimum"]}" max="{prop["maximum"]}">'
        controls.append(f"<label>{html.escape(name.replace('_', ' '))}{control}</label>")
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Loan Officer Lab</title><style>body{font:16px system-ui;background:#f4f6f8;color:#163047;max-width:1000px;margin:40px auto;padding:0 24px}h1{font-size:34px}form{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}label{display:flex;flex-direction:column;gap:6px}input,select,button{font:inherit;padding:10px;border:1px solid #a9bac8;border-radius:6px}button{background:#176977;color:white;cursor:pointer}pre{white-space:pre-wrap;background:white;padding:20px;border-radius:8px}.note{border-left:4px solid #b36b2c;padding:14px;background:#fff5e8}a{color:#176977}</style>
<h1>The Loan Officer's Dilemma</h1><p>Variant 5, Қанатбек Нұрдос Сатжанұлы</p>
<p class="note">Educational demo using historical German Credit codes. Every result requires human review. This score must not be used to decide real loans. Amounts are historical DM. Category meanings are in data/raw/german.doc.</p>
<p><a href="/defense/">Защита: объяснение, результаты и готовый показ</a></p>
<p><a href="/docs">API documentation</a> &nbsp; <a href="/health">Model health</a></p><form id="f">"""
        + "".join(controls)
        + """<button type="submit">Score example</button></form><h2>Result</h2><pre id="result" aria-live="polite">Submit an example to inspect the model output.</pre>
<script>document.querySelector('#f').onsubmit=async e=>{e.preventDefault();let d=Object.fromEntries(new FormData(e.target));for(const k of """
        + str(NUM).replace("'", '"')
        + """)d[k]=Number(d[k]);try{let r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});document.querySelector('#result').textContent=JSON.stringify(await r.json(),null,2)}catch(e){document.querySelector('#result').textContent=String(e)}};</script></html>"""
    )
