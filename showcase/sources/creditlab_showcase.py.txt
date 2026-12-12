"""Read-only demonstration of the same recorded drift experiment."""

import json

from fastapi import APIRouter
import numpy as np

from creditlab.data import ROOT
from creditlab.metrics import drift

router = APIRouter()


@router.get("/demo/drift")
def demonstrate_drift():
    reference = json.loads((ROOT / "showcase/drift_reference.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(11)
    output = []
    for feature, factor in [("amount", 1.6), ("duration", 1.25)]:
        train = np.asarray(reference[feature]["train"], dtype=float)
        current = np.asarray(reference[feature]["test"], dtype=float)
        shocked = current * factor * rng.lognormal(0, 0.1, len(current))
        before, after = drift(train, current), drift(train, shocked)
        after["alert"] = after["psi"] > 0.2 or after["ks_p"] < 0.025
        output.append(
            {
                "feature": feature,
                "factor": factor,
                "reference_n": len(train),
                "batch_n": len(current),
                "before": before,
                "after": after,
            }
        )
    return {
        "seed": 11,
        "scenario": "economic_shock",
        "features": output,
        "interpretation": "Change in P(X); concept drift needs delayed outcomes. Investigate before retraining.",
    }
