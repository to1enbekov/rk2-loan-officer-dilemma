"""Public data, a locked split, and train-only transformations."""

from pathlib import Path
import hashlib
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
COLS = [
    "checking",
    "duration",
    "history",
    "purpose",
    "amount",
    "savings",
    "employment",
    "installment",
    "personal_status_sex",
    "debtors",
    "residence",
    "property",
    "age",
    "other_plans",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "risk",
]
NUM = ["duration", "amount", "installment", "residence", "age", "existing_credits", "dependents"]
FEATURES = [c for c in COLS if c not in ("risk", "personal_status_sex")]
CAT = [c for c in FEATURES if c not in NUM]
URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"


def load_data():
    path = ROOT / "data/raw/german.data"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for name in ("german.data", "german.doc"):
            (path.parent / name).write_bytes(archive.read(name))
    df = pd.read_csv(path, sep=r"\s+", names=COLS)
    df["good"] = (df.risk == 1).astype(int)
    df["sex"] = np.where(df.personal_status_sex.isin(["A92", "A95"]), "female", "male")
    df["age_band"] = np.where(df.age < 35, "under35", "35plus")
    return df


def split_data(df):
    """Split once, before transformations; stratify by outcome and recorded sex."""
    strat = df.sex + df.good.astype(str)
    train, hold = train_test_split(np.arange(len(df)), test_size=0.4, random_state=2026, stratify=strat)
    val, test = train_test_split(hold, test_size=0.5, random_state=2026, stratify=strat.iloc[hold])
    return train, val, test


def preprocessor():
    return ColumnTransformer(
        [("num", MinMaxScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="error", sparse_output=False), CAT)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def blocks(pre):
    start = len(NUM)
    result = []
    for categories in pre.named_transformers_["cat"].categories_:
        result.append((start, start + len(categories)))
        start += len(categories)
    return result


def project(x, pre):
    """Project generated vectors to valid one-hot and integer-valued training ranges."""
    x = np.asarray(x).copy()
    scaler = pre.named_transformers_["num"]
    numeric = scaler.inverse_transform(np.clip(x[:, : len(NUM)], 0, 1))
    numeric = np.rint(numeric)
    x[:, : len(NUM)] = scaler.transform(pd.DataFrame(numeric, columns=NUM))
    for a, b in blocks(pre):
        choice = x[:, a:b].argmax(axis=1)
        x[:, a:b] = 0
        x[np.arange(len(x)), a + choice] = 1
    return x.astype(np.float32)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
