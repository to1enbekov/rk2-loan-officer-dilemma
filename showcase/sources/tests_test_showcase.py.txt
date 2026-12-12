import json

import pytest
from fastapi.testclient import TestClient

from creditlab.api import app
from creditlab.data import ROOT

client = TestClient(app)


def test_defense_hub_and_materials_are_available():
    assert client.get("/defense/").status_code == 200
    data = client.get("/defense/data.json").json()
    assert data["data"]["n"] == 1000
    assert len(data["performance"]) == 6
    assert client.get("/defense/notebook.html").status_code == 200
    assert client.get("/defense/materials/RK2_Report.pdf").headers["content-type"] == "application/pdf"


def test_drift_demo_reproduces_seed_11():
    import pandas as pd

    expected = pd.read_csv(ROOT / "results/drift.csv").query('seed == 11 and scenario == "economic_shock"')
    response = client.get("/demo/drift")
    assert response.status_code == 200
    result = response.json()
    for feature in result["features"]:
        row = expected[expected.feature == feature["feature"]].iloc[0]
        assert feature["after"]["psi"] == pytest.approx(row.psi)
        assert feature["after"]["ks_p"] == pytest.approx(row.ks_p)
        assert feature["after"]["alert"] is True


def test_drift_demo_does_not_mutate_evidence():
    path = ROOT / "showcase/drift_reference.json"
    before = path.read_bytes()
    a = client.get("/demo/drift").json()
    b = client.get("/demo/drift").json()
    assert a == b and path.read_bytes() == before
    assert json.loads(before)["amount"]["test"]
