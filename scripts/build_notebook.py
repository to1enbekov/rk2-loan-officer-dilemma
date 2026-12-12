"""Create and execute a compact, data-driven research walkthrough."""

from pathlib import Path
import sys

import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import KernelManager

root = Path(__file__).resolve().parents[1]
out = root / "notebooks"
out.mkdir(exist_ok=True)
nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# The Loan Officer's Dilemma — RK2, variant 5
**Қанатбек Нұрдос Сатжанұлы**  
Thesis: Removing the gender column does not remove gender.

This executed notebook reads the measured evidence produced by the reusable
training pipeline. **It does not retrain neural models by default.** To repeat
all experiments, run `python -m creditlab.experiment` from the repository root,
or set environment variable `RK2_RETRAIN=1` before executing this notebook.
All training code is in `creditlab/`; the PDF report is in `reports/`.
AI assistance and the student handover are disclosed in `AI_USE.md`.
""")
code("""from pathlib import Path
import os, sys, json
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
if not (ROOT/'creditlab').exists():
    ROOT = ROOT.parent
assert (ROOT/'creditlab').exists(), 'Run from the repository or notebooks folder'
sys.path.insert(0, str(ROOT))
from creditlab.data import load_data, split_data, FEATURES, sha256
if os.getenv('RK2_RETRAIN') == '1':
    from creditlab.experiment import run
    run()
R = ROOT/'results'
def table(name): return pd.read_csv(R/(name+'.csv'))
def j(name): return json.loads((R/(name+'.json')).read_text(encoding='utf-8'))
assert sha256(ROOT/'data/raw/german.data') == j('data_summary')['sha256']
assert sha256(ROOT/'models/credit_model.joblib') == j('run_manifest')['model_sha256']
display(j('run_manifest'))
""")
md("""## Data and locked experimental design
The whole combined personal-status/sex column is excluded from scoring,
segmentation and generation. Recorded sex is used only for audits and split
stratification. The target is a historical good/bad risk label, not a calibrated
modern probability of default. One split isolates training-seed variability;
there is no external or temporal validation.
""")
code("""df = load_data()
tr, va, te = split_data(df)
assert len(set(tr)&set(va)) == len(set(tr)&set(te)) == len(set(va)&set(te)) == 0
assert 'personal_status_sex' not in FEATURES and 'sex' not in FEATURES
display(j('data_summary'))
display(df.groupby(['sex','good']).size().unstack())
display(Image(filename=str(R/'figures/eda.png')))
""")
md("""## Stage 1: clusters, reductions and the null trap
KMeans and diagonal GMM are evaluated for k=2...6 with silhouette, CH and DB.
Each method has 20 bootstrap fits per seed, predicting the same original rows
before ARI comparison. Nonconvergence is retained as evidence rather than hidden.
Profiles are descriptive, not causal borrower identities. A single elongated
Gaussian has no planted classes, yet its silhouette is substantially higher.
""")
code("""grid = table('cluster_grid')
display(grid.groupby(['method','k'])[['silhouette','ch','db','converged']].agg(['mean','std']))
display(j('selected_clusters'))
stability = table('cluster_bootstrap')
assert (stability.groupby(['seed','method']).size() == 20).all()
display(stability.groupby('method')[['ari','converged']].agg(['mean','std']))
display(table('cluster_profiles'))
display(table('null_model').agg(['mean','std']))
display(table('embeddings'))
display(Image(filename=str(R/'figures/segments.png')))
""")
md("""## Stage 2: conditional VAE and GAN
VAE reconstruction loss combines numeric squared error and categorical cross
entropy, plus beta times KL. Validation W1+TV selects beta. The GAN uses
adversarial BCE, conditioned on good/bad label, with discrete Gumbel samples.
Both generate valid category blocks, which is weaker than realistic records.
The interpolation contains stochastic category choices along a smooth latent path.
""")
code("""display(table('beta_sweep').groupby('beta').agg(['mean','std']))
display(Image(filename=str(R/'figures/beta.png')))
display(Image(filename=str(R/'figures/latent.png')))
display(table('borrower_interpolation').iloc[:,:7])
""")
md("""## Utility, collapse and privacy
TSTR trains a logistic classifier on 600 generated rows only, then evaluates it
on the real held-out test set. Augmentation adds 240 bad-label rows to real train.
The mixed-data SMOTENC comparator preserves categories. The mean VAE AUC gain is
small and its conditional training-seed interval crosses zero.
Collapse is checked by five-mode occupancy, entropy and feature diversity, with
a deliberately collapsed control. Nearest-neighbour distance is a weak privacy
diagnostic; no differential privacy guarantee is provided.
""")
code("""perf = table('performance')
assert (perf.groupby('method').seed.nunique() == 5).all()
display(perf.groupby('method')[['auc','accuracy','balanced_accuracy','cost']].agg(['mean','std']))
display(j('auc_deltas'))
display(j('baseline_test_ci'))
display(table('generator_quality').groupby('model').agg(['mean','std']))
display(table('collapse').groupby('model').agg(['mean','std']))
assert table('collapse').query("model == 'collapsed_control'").collapse_flag.all()
""")
md("""## Stage 3: fairness, proxies and mitigation
Positive means the favourable good-credit label. DP compares favourable rates;
EO is the maximum TPR/FPR difference. Bootstrap resamples within recorded-sex
groups. Small absolute-gap intervals must not be interpreted as proof of no bias.
The signed DP interval is also reported. Reweighing is fitted on training only;
the validation objective selects lambda=0. Full lambda=1 is a diagnostic,
not a post-test-selected deployment. Proxy association is not causal proof.
""")
code("""display(table('proxy').groupby('feature').sex_auc.agg(['mean','std']))
display(j('fairness_ci'))
display(table('fairness_runs').groupby('model').mean(numeric_only=True))
display(table('intersectional').query("model == 'baseline'"))
display(table('tradeoff_validation').query('seed == 11'))
display(Image(filename=str(R/'figures/utility_fairness.png')))
""")
md("""## Stage 4: API, deployment and drift
The live form is at `/`, schema at `/docs`, version/hash at `/health`.
Pydantic forbids a sex input. A score is not a loan decision. The tests cover
validation, errors, deterministic predictions and selected mathematical cases.
CI configuration is separate from evidence of an actual remote run.
PSI/KS assess P(X); delayed labels are needed to investigate P(Y|X).
""")
code("""from fastapi.testclient import TestClient
from creditlab.api import app
client = TestClient(app)
example = {k: int(df.iloc[0][k]) if k in ['duration','amount','installment','residence','age','existing_credits','dependents'] else str(df.iloc[0][k]) for k in FEATURES}
display(client.get('/health').json())
response = client.post('/predict', json=example)
assert response.status_code == 200
display(response.json())
assert client.post('/predict', json={**example,'amount':-1}).status_code == 422
display(table('drift').groupby(['feature','scenario'])[['psi','ks_stat','ks_p']].agg(['mean','std']))
validation = ROOT/'VALIDATION.json'
if validation.exists(): display(json.loads(validation.read_text()))
""")
md("""## Stage 5 and release judgement
The report's pages 7 and 8 contain the Apple Card case study and the 2030 essay.
The regulator's 2021 investigation did not establish the alleged fair-lending
violations; the case is used to distinguish allegations from evidence.

**Release decision:** educational demo only. Current representative data,
prospective validation, stronger privacy evaluation, larger subgroup samples,
and responsible institutional review would be required for real use.

Primary sources: [UCI](https://doi.org/10.24432/C5NC77),
[VAE](https://arxiv.org/abs/1312.6114),
[GAN](https://arxiv.org/abs/1406.2661),
[SMOTE](https://doi.org/10.1613/jair.953),
[NYDFS case report](https://www.dfs.ny.gov/system/files/documents/2021/03/rpt_202103_apple_card_investigation.pdf).
""")
nb.cells = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3.12 (project environment)",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
km = KernelManager(kernel_name="python3")
km.kernel_spec.argv[0] = sys.executable
NotebookClient(nb, km=km, timeout=600, resources={"metadata": {"path": str(root)}}).execute()
nbf.write(nb, out / "RK2_Research.ipynb")
errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
assert not errors
print(f"Executed notebook: {len(cells)} cells; {sum(c.cell_type == 'code' for c in cells)} code cells; no errors")
