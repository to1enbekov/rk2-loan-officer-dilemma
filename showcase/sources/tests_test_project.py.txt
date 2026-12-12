import numpy as np
from fastapi.testclient import TestClient
import pytest

from creditlab.api import app, load_bundle
from creditlab.data import FEATURES, load_data, split_data
from creditlab.metrics import drift, fairness, psi

client = TestClient(app)


@pytest.fixture
def applicant():
    df = load_data()
    return {
        k: int(df.iloc[0][k]) if isinstance(df.iloc[0][k], (int, np.integer)) else str(df.iloc[0][k]) for k in FEATURES
    }


def test_health_reports_artifact():
    r = client.get("/health")
    assert r.status_code == 200
    assert len(r.json()["model_sha256"]) == 64


def test_predict_valid_and_deterministic(applicant):
    a = client.post("/predict", json=applicant)
    b = client.post("/predict", json=applicant)
    assert a.status_code == 200
    assert a.json() == b.json()
    assert 0 <= a.json()["probability_good_credit_label"] <= 1
    assert a.json()["review_required"] is True
    assert len(a.json()["explanation"]) == 3


@pytest.mark.parametrize("field,value", [("amount", -1), ("age", 5), ("checking", "unknown"), ("duration", "24")])
def test_invalid_input_is_rejected(applicant, field, value):
    applicant[field] = value
    assert client.post("/predict", json=applicant).status_code == 422


def test_sensitive_input_is_forbidden(applicant):
    applicant["sex"] = "male"
    assert client.post("/predict", json=applicant).status_code == 422


def test_missing_required_field(applicant):
    del applicant["amount"]
    assert client.post("/predict", json=applicant).status_code == 422


def test_missing_artifact_returns_unavailable(monkeypatch, tmp_path):
    load_bundle.cache_clear()
    monkeypatch.setenv("CREDIT_MODEL_PATH", str(tmp_path / "absent.joblib"))
    assert client.get("/health").status_code == 503
    load_bundle.cache_clear()


def test_disjoint_split_and_exclusion():
    df = load_data()
    tr, va, te = split_data(df)
    assert [len(tr), len(va), len(te)] == [600, 200, 200]
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    assert len(set(tr) | set(va) | set(te)) == len(df)
    assert "personal_status_sex" not in FEATURES and "sex" not in FEATURES


def test_identical_distributions_have_zero_psi():
    x = np.arange(100)
    assert psi(x, x) == pytest.approx(0.0)


def test_drift_detects_large_shift():
    x = np.random.default_rng(4).normal(size=500)
    result = drift(x, x + 3)
    assert result["psi"] > 0.2 and result["ks_p"] < 0.025


def test_fairness_known_result():
    y = np.array([0, 1, 0, 1])
    g = np.array(["female", "female", "male", "male"])
    m = fairness(y, np.array([0, 1, 0, 1]), g)
    assert m["dp_gap"] == 0 and m["eo_gap"] == 0


def test_demo_page_has_form():
    r = client.get("/")
    assert r.status_code == 200 and "Score example" in r.text
