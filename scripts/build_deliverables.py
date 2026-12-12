"""Build the report, Model Card and bilingual viva guide from executed results."""

from pathlib import Path
import json
import shutil
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)
FONT_PAIRS = [
    (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
    (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ),
]
normal, bold = next((a, b) for a, b in FONT_PAIRS if a.exists() and b.exists())
pdfmetrics.registerFont(TTFont("Body", str(normal)))
pdfmetrics.registerFont(TTFont("BodyBold", str(bold)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="Body", boldItalic="BodyBold")
NAVY, TEAL, GRAY = colors.HexColor("#183247"), colors.HexColor("#147887"), colors.HexColor("#526475")
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="B", fontName="Body", fontSize=10.2, leading=14, spaceAfter=7, textColor=NAVY))
styles.add(ParagraphStyle(name="S", fontName="Body", fontSize=8.2, leading=11, spaceAfter=5, textColor=GRAY))
styles.add(
    ParagraphStyle(
        name="H", fontName="BodyBold", fontSize=18, leading=23, spaceAfter=12, textColor=NAVY, keepWithNext=True
    )
)
styles.add(
    ParagraphStyle(
        name="H2x",
        fontName="BodyBold",
        fontSize=11.5,
        leading=15,
        spaceBefore=7,
        spaceAfter=6,
        textColor=TEAL,
        keepWithNext=True,
    )
)
styles.add(ParagraphStyle(name="Tag", fontName="BodyBold", fontSize=8.4, leading=12, spaceAfter=6, textColor=TEAL))
styles.add(ParagraphStyle(name="Cell", fontName="Body", fontSize=8.2, leading=11, alignment=TA_LEFT))
styles.add(ParagraphStyle(name="CellHead", fontName="BodyBold", fontSize=8.2, leading=11, textColor=colors.white))
WIDTH = A4[0] - 88


def P(text, style="B"):
    return Paragraph(text, styles[style])


def T(rows, widths=None):
    data = [[P(escape(str(cell)), "CellHead" if i == 0 else "Cell") for cell in row] for i, row in enumerate(rows)]
    table = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eff5f7")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, NAVY),
                ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#d9e3e8")),
            ]
        )
    )
    return table


def fig(name, height=150):
    image = Image(str(RES / "figures" / name))
    scale = min(WIDTH / image.imageWidth, height / image.imageHeight)
    image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
    image.hAlign = "CENTER"
    return image


def section(tag, title):
    return [P(tag.upper(), "Tag"), P(title, "H")]


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#d9e3e8"))
    canvas.line(44, 34, A4[0] - 44, 34)
    canvas.setFont("Body", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(44, 22, "RK2 / Variant 5 / Kanatbek Nurdos / AI assistance disclosed")
    canvas.drawRightString(A4[0] - 44, 22, str(doc.page))


def build(path, flow):
    SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=44,
        leftMargin=44,
        topMargin=36,
        bottomMargin=47,
        title=path.stem.replace("_", " "),
        author="Қанатбек Нұрдос Сатжанұлы; AI assistance disclosed",
    ).build(flow, onFirstPage=footer, onLaterPages=footer)


def read(name):
    return pd.read_csv(RES / (name + ".csv"))


def js(name):
    return json.loads((RES / (name + ".json")).read_text(encoding="utf-8"))


def ms(series, d=3):
    return f"{series.mean():.{d}f} +/- {series.std(ddof=1):.{d}f}"


def interval(values, d=3):
    return f"[{values[0]:.{d}f}, {values[1]:.{d}f}]"


def report():
    perf, qual, beta, stab, grid, proxy = [
        read(n)
        for n in ("performance", "generator_quality", "beta_sweep", "cluster_bootstrap", "cluster_grid", "proxy")
    ]
    manifest, ds, fc, auc_delta, base_ci = [
        js(n) for n in ("run_manifest", "data_summary", "fairness_ci", "auc_deltas", "baseline_test_ci")
    ]
    flow = section("Research report / Machine Learning II / SFT6540-12-Lab", "The Loan Officer's Dilemma")
    flow += [
        P("Қанатбек Нұрдос Сатжанұлы / Variant 5<br/>Instructor: Kaussylkhanova A.T. / 12 December 2026", "S"),
        P(
            'GitHub profile: <link href="https://github.com/to1enbekov" color="#147887">github.com/to1enbekov</link><br/>'
            'Project repository: <link href="https://github.com/to1enbekov/rk2-loan-officer-dilemma" color="#147887">github.com/to1enbekov/rk2-loan-officer-dilemma</link>',
            "S",
        ),
        P("<b>Thesis:</b> Removing the gender column does not remove gender."),
        P(
            "This experiment asks whether synthetic minority records improve credit-label prediction and whether excluding an explicit sensitive field is enough to prevent group disparities. The strongest supporting evidence is that recorded sex remains predictable from the remaining features. The strongest counterpoint is that the observed baseline group gaps are small and imprecise: proxy information does not itself prove discriminatory decisions."
        ),
        P("Data and experimental boundary", "H2x"),
        P(
            "The public UCI German Credit dataset contains historical credit-risk labels [1]. Its combined personal-status/sex code is used to derive the recorded binary audit group, then the entire source field is removed from model inputs. The label is mapped to 1 = good, 0 = bad. These codes do not capture all gender identities or establish an unbiased outcome."
        ),
        T(
            [
                ["Records / label balance", "Locked split", "Model input"],
                [
                    f"{ds['n']}; {ds['good']} good / {ds['bad']} bad",
                    f"{ds['train']} train / {ds['validation']} validation / {ds['test']} test",
                    f"{ds['features_raw_model']} raw features; {ds['encoded_dim']} encoded",
                ],
            ],
            [WIDTH * 0.35, WIDTH * 0.33, WIDTH * 0.32],
        ),
        Spacer(1, 8),
        fig("eda.png", 145),
        P("Integrity and uncertainty", "H2x"),
        P(
            f"The supplied data has {ds['missing']} missing values and {ds['duplicates']} duplicate feature-label rows after sensitive-field removal. Min-max scaling and one-hot encoding are fitted on training only. Labels and recorded sex stratify the fixed split (seed {manifest['split_seed']}). Validation selects beta and reweighing strength; test data is used for final evaluation and diagnostics."
        ),
        P(
            "Five seeds (11, 22, 33, 44, 55) measure training/generation variability on one split. Tables report mean +/- sample SD. These are not five independently sampled populations. A deterministic logistic baseline has zero seed SD. Row bootstrap intervals describe test-sample uncertainty conditional on the fitted model; all claims remain limited to this benchmark."
        ),
        P(
            '[1] Hofmann (1994), Statlog (German Credit Data), UCI, CC BY 4.0. DOI: <link href="https://doi.org/10.24432/C5NC77" color="#147887">10.24432/C5NC77</link>. Data hash, split indices and software versions: results/*_summary.json, split_indices.json, run_manifest.json.',
            "S",
        ),
        PageBreak(),
    ]

    flow += section("Stage 1 / Unsupervised learning", "Stable segmentation is not natural structure")
    flow += [
        P(
            "KMeans and diagonal-covariance Gaussian mixtures (GMM) use the same training representation. For each method, k = 2...6 is evaluated over five seeds. The chosen k minimizes the sum of ranks for maximum silhouette, maximum Calinski-Harabasz (CH), and minimum Davies-Bouldin (DB), breaking ties toward smaller k. Both select k = 2; these criteria are related geometric summaries, not independent proofs of meaningful classes."
        )
    ]
    rows = [["Method; chosen k", "Silhouette", "CH", "DB", "Bootstrap ARI"]]
    for method in ("kmeans", "gmm"):
        s = grid[(grid.method == method) & (grid.k == 2)]
        ari_seed = stab[stab.method == method].groupby("seed").ari.mean()
        rows.append([method + "; 2", ms(s.silhouette), ms(s.ch, 1), ms(s.db), ms(ari_seed)])
    flow += [
        T(rows, [100, 95, 85, 95, WIDTH - 375]),
        P(
            "Each seed has 20 bootstrap resamples per method; a bootstrap-trained model predicts the same original training rows before ARI is computed. ARI is invariant to cluster-label permutation. The displayed ARI SD is across the five per-seed bootstrap means; the full 100-bootstrap distribution per method is retained.",
            "S",
        ),
    ]
    profiles = read("cluster_profiles")
    rows = [["Representative KMeans profile", "n", "Median amount, DM", "Duration / age", "Historical good rate"]]
    for _, row in profiles.iterrows():
        name = (
            "Shorter, smaller loans"
            if row.duration_median < profiles.duration_median.mean()
            else "Longer, larger loans"
        )
        rows.append(
            [
                name,
                int(row.n),
                f"{row.amount_median:.0f}",
                f"{row.duration_median:.0f} months / {row.age_median:.0f} years",
                f"{row.good_rate:.3f}",
            ]
        )
    flow += [
        T(rows, [145, 35, 100, 112, WIDTH - 392]),
        P(
            "Profiles describe the seed-11 fit, not inherent borrower identities or causal risk groups. Outcome rates are post-hoc descriptions and were not used to fit the clusters.",
            "S",
        ),
        fig("segments.png", 155),
    ]
    emb = read("embeddings")
    null = read("null_model")
    failed_grid = int((~grid.converged).sum())
    failed_boot = int((~stab.converged).sum())
    flow += [
        P(
            f"PCA retains {emb.pca_variance.mean():.1%} of variance in two dimensions. Local trustworthiness is {ms(emb.pca_trustworthiness)} for PCA and {ms(emb.tsne_trustworthiness)} for t-SNE (perplexity 30, PCA initialization). The identical t-SNE scores across seeds reflect deterministic initialization in this configuration; they do not prove global geometric fidelity."
        ),
        P(
            f"<b>Null trap:</b> an elongated, single Gaussian with no planted classes gives silhouette {ms(null.silhouette)}, well above the credit segmentation. A clustering algorithm can partition a continuous cloud convincingly. GMM also has {failed_grid} nonconverged grid fits and {failed_boot} nonconverged bootstrap fits despite 500 iterations; selected grid fits converge, but its bootstrap instability makes it a weak segmentation choice."
        ),
        PageBreak(),
    ]

    flow += section("Stage 2 / Generative models", "Conditional generation and the beta trade-off")
    flow += [
        P(
            "A conditional VAE [2] has a 2D Gaussian latent space, a 64-32-unit encoder and 32-64-unit decoder, trained for 160 epochs with Adam, learning rate 0.002 and batch size 128. The loss sums numeric squared reconstruction error and categorical cross-entropies plus beta times KL(q(z|x,y)||N(0,I)). Reparameterization permits gradient-based learning through the latent sample."
        ),
        P(
            "The conditional GAN [3] uses 8D noise, a 64-128-unit generator and a 64-32-unit discriminator, binary adversarial loss, real-label smoothing (0.9), straight-through Gumbel categorical samples (temperature 0.7), Adam at 0.0005 and 240 epochs. Both models condition on credit label, never recorded sex. Numeric values are range-clipped and rounded to integer source units; categorical blocks are sampled and projected to valid one-hot codes. This enforces schema validity, not joint plausibility."
        ),
        T(
            [["Beta", "Train reconstruction", "Validation KL", "Validation W1", "Validation cat. TV"]]
            + [
                [str(b), ms(s.train_rec, 2), ms(s.validation_kl, 2), ms(s.validation_w1), ms(s.validation_tv)]
                for b, s in beta.groupby("beta")
            ],
            [45, 120, 105, 110, WIDTH - 380],
        ),
        P(
            "Beta is selected separately per seed by minimum validation numerical W1 + categorical TV; beta = 1 is selected in all five runs. Larger beta reduces information carried in z and worsens reconstruction. It improves categorical marginals here while increasing numerical smoothing; no claim of universally better generation follows."
        ),
        fig("latent.png", 168),
        P(
            "The plot shows encoded training means and a linear path between two bad-label borrowers. Nine decoded steps are stored in borrower_interpolation.csv. Categorical sampling can jump along a smooth latent path, and interpolated records need not represent feasible real clients. The numerical decoder returns conditional means rather than calibrated uncertainty."
        ),
        P(
            '[2] Kingma &amp; Welling, <link href="https://arxiv.org/abs/1312.6114" color="#147887">Auto-Encoding Variational Bayes</link>. [3] Goodfellow et al., <link href="https://arxiv.org/abs/1406.2661" color="#147887">Generative Adversarial Nets</link>. Full implementation and epoch traces: creditlab/generative.py, results/training_trace.csv.',
            "S",
        ),
        PageBreak(),
    ]

    flow += section("Stage 2 / Utility, collapse and privacy", "Synthetic data is an experiment, not a guarantee")
    labels = {
        "real_only": "Real only",
        "smotenc": "SMOTENC",
        "vae_augment": "Real + VAE bad",
        "gan_augment": "Real + GAN bad",
        "vae_tstr": "VAE TSTR",
        "gan_tstr": "GAN TSTR",
    }
    rows = [["Training condition", "ROC-AUC", "Accuracy", "Balanced acc.", "UCI cost"]]
    for name in labels:
        s = perf[perf.method == name]
        rows.append([labels[name], ms(s.auc), ms(s.accuracy), ms(s.balanced_accuracy), ms(s.cost)])
    flow += [
        T(rows, [120, 100, 100, 105, WIDTH - 425]),
        P(
            "TSTR = train only on 600 generated rows with the training label balance, test on 200 real held-out rows. Augmentation adds 240 synthetic bad-label rows to balance the 420 good / 180 bad training examples. SMOTENC (five neighbours) is the mixed categorical/numeric SMOTE comparator [4]. All downstream classifiers use the same logistic specification and fixed 0.5 threshold. UCI cost = 5 x P(approve bad) + P(reject good).",
            "S",
        ),
        P(
            f"VAE augmentation changes AUC by {auc_delta['vae_augment']['auc_delta_mean']:+.4f}; its paired training-seed t interval is {interval(auc_delta['vae_augment']['training_seed_ci95'], 4)}. It includes zero and is conditional on this split. Baseline test row-bootstrap AUC interval is {interval(base_ci['auc'])}. The five-seed evidence does not establish a reliable population-level AUC improvement. Lower observed UCI cost can also result from changed class balance and decision threshold; there is no calibrated economic benefit claim."
        ),
        P("Generator checks on held-out real data", "H2x"),
    ]
    rows = [["Generator", "Numeric W1", "Category TV", "C2ST AUC", "Near-training fraction"]]
    for name, s in qual.groupby("model"):
        rows.append([name.upper(), ms(s.numeric_w1), ms(s.categorical_tv), ms(s.c2st_auc), ms(s.near_train_fraction)])
    flow += [
        T(rows, [65, 100, 105, 100, WIDTH - 370]),
        P(
            "W1 uses training-scaled numeric columns; TV compares categorical marginal frequencies. C2ST is a cross-validated logistic real-versus-synthetic discriminator; 0.5 is indistinguishability for that test only. A low marginal error does not certify realistic dependencies.",
            "S",
        ),
    ]
    flow += [
        P(
            "A concrete mode-collapse test fits five KMeans modes on real bad-label records, then measures generated occupancy (at least 1% per mode), normalized entropy and mean-feature diversity. Flag coverage &lt; 0.8, entropy &lt; 0.5 or diversity ratio &lt; 0.3. Both trained generators pass all five runs. A repeated-single-row negative control fails all five. This detects gross collapse, not every missing subpopulation."
        ),
        P(
            f"Nearest-neighbour checks use synthetic-to-train and synthetic-to-test Euclidean distances plus a real-test-to-train 5th-percentile proximity cutoff. Exact training-copy fraction is zero for both generators in all runs. Median distances (mean +/- SD): VAE train {ms(qual[qual.model == 'vae'].nn_train_median)}, test {ms(qual[qual.model == 'vae'].nn_test_median)}; GAN train {ms(qual[qual.model == 'gan'].nn_train_median)}, test {ms(qual[qual.model == 'gan'].nn_test_median)}. Reference sets differ in size (600 vs 200). These results neither prove anonymity nor rule out membership inference; no differential privacy was used."
        ),
        P(
            '[4] Chawla et al. (2002), <link href="https://doi.org/10.1613/jair.953" color="#147887">SMOTE</link>. Raw results: performance.csv, auc_deltas.json, generator_quality.csv, collapse.csv.',
            "S",
        ),
        PageBreak(),
    ]

    flow += section("Stage 3 / Ethics and bias", "Proxies remain; fairness metrics can disagree")
    pa = proxy[proxy.feature == "all_remaining_features"]
    ph = proxy[proxy.feature == "housing"]
    flow += [
        P(
            f"After removing the joint sex/status field, training-only five-fold sex prediction has AUC {ms(pa.sex_auc)} from all remaining features, and {ms(ph.sex_auc)} from housing alone. Housing is a measurable proxy candidate in this dataset. Association is not a causal path, proof of unlawful treatment, or permission to use sex inference in decisions."
        ),
        P(
            "For a favourable predicted good label, demographic parity (DP) gap is |P(h=1|female)-P(h=1|male)|. Equalized odds (EO) gap is max of the absolute female-male TPR and FPR gaps, conditioned on the historical label. Its FPR is accepting bad-label borrowers, not rejecting good borrowers. Lower is closer to parity; neither metric establishes overall justice."
        ),
        T(
            [["Fixed-fit test estimate", "DP gap [95% interval]", "EO gap [95% interval]"]]
            + [
                [
                    name,
                    f"{fc[key]['point']['dp_gap']:.3f} {interval(fc[key]['ci95']['dp_gap'])}",
                    f"{fc[key]['point']['eo_gap']:.3f} {interval(fc[key]['ci95']['eo_gap'])}",
                ]
                for name, key in [("Baseline", "baseline"), ("Full reweighing (lambda=1)", "full_reweighting")]
            ],
            [145, 181, WIDTH - 326],
        ),
        P(
            f"Intervals use 1,000 bootstrap resamples within recorded-sex groups, preserving group size while allowing label proportions to change. Absolute-gap percentile intervals are biased away from zero. The signed baseline DP interval is {interval(fc['baseline']['ci95']['dp_gap_signed'])}, crossing zero. These wide intervals do not establish equivalence or the absence of harm.",
            "S",
        ),
        fig("utility_fairness.png", 158),
        P(
            "Reweighing uses w(g,y)=P(g)P(y)/P(g,y); lambda interpolates from uniform weights to full correction. The validation objective is balanced accuracy - 0.25 DP gap - 0.25 EO gap. It selects lambda=0, so the deployed demo retains the baseline. Full reweighing is reported as a pre-specified diagnostic: test DP improves, while EO and the reported UCI cost worsen. One favourable metric is insufficient for release."
        ),
        P("Intersectional audit: recorded sex x age", "H2x"),
    ]
    inter = read("intersectional").query('model == "baseline"')
    rows = [["Group", "n / good / bad", "Approval", "TPR", "FPR"]]
    for _, r in inter.iterrows():
        rows.append(
            [
                f"{r.sex}, {r.age}",
                f"{r.n} / {r.good_n} / {r.bad_n}",
                f"{r.approval_rate:.3f}",
                f"{r.tpr:.3f}",
                f"{r.fpr:.3f}",
            ]
        )
    flow += [
        T(rows, [150, 110, 80, 80, WIDTH - 420]),
        P(
            "The female 35+ cell has only 14 records, including five bad labels. Extreme rates in such cells are unstable. A one-page Model Card accompanies this report; only an educational use is supportable.",
            "S",
        ),
        PageBreak(),
    ]

    flow += section("Stage 4 / MLOps", "A testable demo with an explicit stop policy")
    flow += [
        P(
            "The FastAPI service exposes POST /predict and GET /health. Pydantic validates numeric ranges, exact category codes, strict types and required fields, rejecting extra fields including sex. A web form at / provides the live demo; /docs exposes the request schema. The response includes the model version, threshold, historical-label score, linear log-odds contributions and an unconditional human-review flag. It stores no submitted records."
        ),
        P(
            "The model and fitted transformations are packaged together. Health checks disclose the artifact SHA256; an absent artifact returns 503. The non-root Docker container has an HTTP health check. Fourteen local pytest cases cover valid scoring and determinism, forbidden sensitive inputs, missing fields and artifacts, invalid data, split separation, known fairness values and drift detection. A passing container build and API smoke test are recorded in VALIDATION.json when verified."
        ),
        P(
            "GitHub Actions is configured for lint, pytest, Docker build and container health. This pipeline does not rerun all neural experiments or certify fairness, privacy or suitability for actual lending. MLflow tracks seed, model choices and metrics; CSV tables and a replay script preserve portable evidence. Initial development reruns may also remain in the tracking store."
        ),
        P("Economic-shock simulation", "H2x"),
    ]
    dd = read("drift")
    rows = [["Feature / scenario", "PSI", "KS statistic", "KS p-value"]]
    for (feature, scenario), s in dd.groupby(["feature", "scenario"]):
        p_text = f"{s.ks_p.mean():.1e} +/- {s.ks_p.std(ddof=1):.1e}"
        rows.append([feature + " / " + scenario.replace("_", " "), ms(s.psi), ms(s.ks_stat), p_text])
    flow += [
        T(rows, [205, 100, 100, WIDTH - 405]),
        P(
            "The shock multiplies amount by 1.6 and duration by 1.25, adding lognormal noise with log-SD 0.1 over five seeds. PSI uses training decile edges and 0.5-count smoothing. The demo alerts at PSI &gt; 0.20 or KS p &lt; 0.025 for two monitored features. These thresholds are illustrative and must be calibrated to batch size and business costs. Baseline differences are also reported to show sampling noise."
        ),
        P("Response and rollback", "H2x"),
        P(
            "A drift alert first triggers checks of units, schema, ingestion and sampling. PSI/KS identify P(X) changes, not P(Y|X) changes. Delayed outcomes, calibration, cost and subgroup errors are needed to assess concept drift. Automatic retraining is not justified. Any real decision path must be paused or routed to a human while evidence is reviewed."
        ),
        P(
            "Before release, retain the last approved image digest with its model, schema, dependency environment and manifest. On a failed release, restore that immutable image, restart the process, verify the health hash and saved valid/invalid requests, and compare monitored distributions. This initial academic package has no prior production release; if no validated version exists, disable scoring. README contains concrete commands and the full rollback sequence."
        ),
        P(
            "Reproduction: python -m creditlab.experiment; python scripts/build_deliverables.py; python scripts/build_notebook.py. Manifest records the data/model hashes, versions and seeds. Deployment and full training are separate verification boundaries.",
            "S",
        ),
        PageBreak(),
    ]

    flow += section("Stage 5 / One-page case study", "Apple Card: separate an allegation from evidence")
    flow += [
        P(
            "The Apple Card controversy is a useful test of the reasoning used in this project. In 2019, consumers alleged that women received worse credit terms, including lower limits than their spouses. The New York State Department of Financial Services investigated. Its March 2021 report did not find evidence of unlawful intentional discrimination or disparate-impact fair-lending violations; it did identify deficiencies in transparency and customer service. The regulator also found relevant differences in some spouses’ credit histories [5]. The controversy therefore cannot honestly be described as a proven case of a sexist algorithm."
        ),
        P(
            "The connection to this project is epistemic: a statistical claim needs a clearly defined outcome, comparison and uncertainty. A raw approval-rate gap, an individual anecdote and a causal finding answer different questions. The German Credit experiment estimates favourable-label rates and label-conditioned error rates for historical recorded-sex groups. It does not observe an Apple Card underwriting rule, credit limit, applicant population or appeal process. Transferring a conclusion between those settings would be unjustified."
        ),
        P(
            "The strongest result supporting the project thesis is residual proxy information. Excluding the explicit joint sex/status field leaves above-chance sex predictability. That means a model can retain group-related information without an input literally named gender. However, this does not establish that the scoring model uses that information in a harmful or unlawful way. The group audit is necessary precisely because a proxy-prediction result alone is incomplete."
        ),
        P(
            "The experiment also provides evidence against an overconfident accusation. Baseline signed demographic-parity uncertainty spans both directions, and the small intersectional cells cannot sustain precise rate comparisons. Full reweighing improves one observed gap while worsening another. These findings require restrained conclusions and demonstrate why optimizing a single fairness number is an inadequate approval process."
        ),
        P(
            "For a bank-like deployment, the practical response would begin with documented features, data provenance and the legitimate purpose of each decision input. A human reviewer would need understandable reasons, a route to correction and a prompt appeal procedure. A versioned model, traceable data and reproducible audit would allow an institution to investigate complaints; they would not substitute for accountability. Any proposed adjustment should be evaluated against several error, cost and fairness measures on representative prospective data."
        ),
        P(
            "The case changes the release decision in this project. The demonstration remains educational because its public benchmark is small, historical and tied to labels that may reflect past decisions. The Model Card must disclose these boundaries. The thesis is defended as a warning about information and measurement: deleting a column is insufficient to establish fairness. It is not defended as a finding that every model without an explicit gender field is discriminatory."
        ),
        P(
            '[5] NYSDFS, <link href="https://www.dfs.ny.gov/system/files/documents/2021/03/rpt_202103_apple_card_investigation.pdf" color="#147887">Report on Apple Card Investigation</link>, March 2021, Summary and investigation sections. The factual case summary is distinguished above from this project’s interpretation.',
            "S",
        ),
        PageBreak(),
    ]

    flow += section("Stage 5 / One-page essay", "My project in 2030")
    flow += [
        P(
            "By 2030, I would judge this project by whether its evidence and decision policy remain understandable after the models change. Better generators and foundation models may improve tabular representation learning, but they will not make a historical label representative of a new population. The present fixed-split experiment would become a small methodological baseline. A credible successor would require current, institution-specific, appropriately governed data and prospective evaluation before any operational claim."
        ),
        P(
            "<b>Foundation models.</b> I would compare a pretrained tabular model with the current logistic classifier and conditional generators under the same locked evaluation protocol. Pretraining provenance, training-set overlap and changes in subgroup performance would be evaluated explicitly. A more accurate average score could conceal a worse result for a small group. A large model should be accepted only when its incremental value survives those checks and its resource cost is justified. Synthetic training records would remain a testable intervention, not a default solution to limited minority data."
        ),
        P(
            "<b>Regulation and governance.</b> I would build for traceable decisions: versioned data, documented purposes, reproducible evaluation, controlled updates, an appeal mechanism and assigned human responsibility. Exact legal duties depend on the jurisdiction, use case and rules in force at deployment; this essay does not assert a future compliance result. The governance question would be whether the institution can explain and correct a harmful outcome. A passing CI run and an attractive fairness dashboard would be evidence inputs, not authorization to deny credit."
        ),
        P(
            "<b>Edge AI.</b> The current logistic model is small enough for local inference. Local execution could reduce network exposure and latency, provided device security, version checks and update controls are strong. It would not make collected financial attributes harmless or eliminate bias. I would minimize retained inputs, separate audit data from scoring, verify updates and provide a safe human-review path when a device is stale or offline. A cloud foundation model would need a concrete benefit to justify sending sensitive operational data away from the institution."
        ),
        P(
            "<b>Explainability.</b> Linear log-odds contributions are a useful starting point, but they are relative to an encoding baseline and are not causal reasons. By 2030, the user-facing explanation should connect a decision to verifiable, correctable facts and describe the review process. Counterfactual examples would need feasibility constraints and careful handling of protected attributes. Explanations must not suggest that changing a correlated feature guarantees a better outcome or that demographic differences reveal personal responsibility."
        ),
        P(
            "The next research steps would be repeated population splits, temporal or external validation, calibrated probabilities, larger intersectional samples and privacy attacks beyond nearest-neighbour distance. A formal privacy mechanism would be evaluated for its utility cost if synthetic data were to be shared. The central thesis would remain a deployment question: what group-related information remains, what harms can the decision rule produce, and what evidence would justify using it? The defensible contribution is a reproducible process for asking those questions, with a clear willingness to stop."
        ),
        P(
            "AI-use disclosure: Codex assisted with implementation, experiment execution, figures and text. This package does not attest that the student has independently authored or reviewed every component. AI_USE.md documents the handover and the requirement for honest review and explanation before submission.",
            "S",
        ),
    ]
    build(OUT / "RK2_Report.pdf", flow)


def model_card():
    p = read("performance")
    b = p[p.method == "real_only"]
    f = js("fairness_ci")["baseline"]
    flow = section("Model Card / Version rk2-v1 / 12 December 2026", "Historical credit-label demo")
    flow += [
        P(
            "Student: Қанатбек Нұрдос Сатжанұлы. Model: logistic regression with min-max numeric scaling and one-hot categories, C=1, threshold 0.5. Frozen artifact: models/credit_model.joblib. Data and artifact hashes are in results/data_summary.json and run_manifest.json. AI assistance is disclosed in AI_USE.md."
        ),
        P("Intended use and exclusions", "H2x"),
        P(
            "Education: demonstrate segmentation, synthetic-data evaluation, fairness auditing and API operations. Intended users are the student and examiner. Not intended for real credit approval, credit limits, pricing, individual profiling or protected-attribute inference. Every API response requires human review; no operational lending validation has been performed."
        ),
        P("Data, target and groups", "H2x"),
        P(
            "UCI German Credit [1]; fixed 600/200/200 train/validation/test split. Good historical credit label = 1, bad = 0. The combined personal-status/sex field is removed. Nineteen raw inputs remain, including age and potential proxies. Recorded binary sex is audit-only, reconstructed from the source code; these codes are incomplete measures of gender. Labels may contain historical bias."
        ),
        T(
            [
                ["Test evidence", "Observed value / uncertainty"],
                ["ROC-AUC", f"{b.auc.mean():.3f}; row-bootstrap 95% {interval(js('baseline_test_ci')['auc'])}"],
                [
                    "Accuracy / balanced accuracy",
                    f"{b.accuracy.mean():.3f} / {b.balanced_accuracy.mean():.3f}; deterministic baseline",
                ],
                ["DP gap", f"{f['point']['dp_gap']:.3f}; 95% {interval(f['ci95']['dp_gap'])}"],
                ["EO gap", f"{f['point']['eo_gap']:.3f}; 95% {interval(f['ci95']['eo_gap'])}"],
            ],
            [160, WIDTH - 160],
        ),
        P("Fairness, privacy and harms", "H2x"),
        P(
            "Wrong rejections can exclude good-label borrowers; wrong approvals can expose borrowers and lenders to loss. The favourable score is not a calibrated default probability. Full reweighing improves DP but worsens EO; validation selects no correction. Sex x age cells are small. No synthetic exact training copies were observed in the diagnostic; no differential privacy or anonymity guarantee is provided. Proxy information remains."
        ),
        P("Monitoring, release and accountability", "H2x"),
        P(
            "Track schema errors, score distributions, delayed label errors and subgroup outcomes. PSI > 0.20 or two-feature KS p < 0.025 triggers investigation, not automatic retraining. Verify units and data pipelines before inferring drift. Keep model, schema and dependency image together; roll back to the last validated immutable image or disable scoring if none exists. This initial demo has no previous production release. Real use requires modern representative data, prospective validation and responsible institutional review."
        ),
        P(
            '[1] Hofmann (1994), <link href="https://doi.org/10.24432/C5NC77" color="#147887">UCI German Credit</link>, CC BY 4.0. This card documents an academic prototype; it is not an operational approval or signature.',
            "S",
        ),
    ]
    build(OUT / "Model_Card.pdf", flow)


def defense():
    perf = read("performance")
    proxy = read("proxy")
    base = perf[perf.method == "real_only"].auc.mean()
    va = perf[perf.method == "vae_augment"].auc.mean()
    ga = perf[perf.method == "gan_augment"].auc.mean()
    pa = proxy[proxy.feature == "all_remaining_features"].sex_auc.mean()
    speech = [
        "My project is The Loan Officer's Dilemma. My thesis is: removing the gender column does not remove gender. I tested this thesis on the public German Credit benchmark, while treating its historical labels as imperfect evidence rather than objective truth.",
        f"I removed the entire combined personal-status and sex field. However, recorded sex could still be predicted from the remaining features with cross-validated AUC of about {pa:.2f}. Housing alone also carried some group information. This supports the thesis that removing an explicit column does not remove all correlated information. It does not, by itself, prove discrimination.",
        "For unsupervised learning, I compared KMeans and Gaussian mixtures, using three cluster-selection criteria, and examined PCA and t-SNE. KMeans was stable, but its silhouette was low. A single Gaussian null model produced a much higher silhouette without any true classes. That is why I describe the clusters as exploratory segments, not natural types of people.",
        f"I then trained a conditional VAE and a conditional GAN over five seeds, and compared minority augmentation with SMOTENC. The real-only AUC was {base:.3f}. VAE augmentation reached {va:.3f}, while GAN augmentation reached {ga:.3f}. The VAE improvement was small and its training-seed interval included zero. I therefore cannot claim a reliable improvement beyond this fixed split. Increasing beta reduced latent information and worsened reconstruction. Both generators passed a gross mode-collapse check, but this does not prove complete coverage or privacy.",
        "For fairness, I measured demographic parity and equalized odds with bootstrap intervals and examined sex-by-age intersections. Full reweighing improved demographic parity but worsened equalized odds on the test set. My validation rule selected no correction, so I retained the baseline in the demo. The small group samples prevent strong fairness conclusions.",
        "Finally, I packaged a validated FastAPI service in Docker, added tests, CI configuration, MLflow tracking and drift monitoring. A PSI or KS alert triggers investigation, not automatic retraining. My strongest conclusion is that fairness requires evidence about information, errors and uncertainty. This is an educational prototype, not a system I would approve for real lending. AI assistance in the implementation and writing is disclosed in the repository.",
    ]
    ru = [
        "Мой проект называется «Дилемма кредитного инспектора». Главный тезис: удаление колонки с полом не удаляет всю информацию о поле. Я проверяю его на открытом German Credit и учитываю, что исторические метки не являются объективной истиной о человеке.",
        f"Я исключил всё объединённое поле «семейное положение и пол». При этом остальные признаки позволяют предсказывать записанный пол с AUC около {pa:.2f}. Даже жилищный статус содержит некоторую групповую информацию. Это поддерживает тезис о сохранении прокси-признаков, но само по себе не доказывает дискриминацию скоринга.",
        "В первой части я сравнил KMeans и Gaussian Mixture, выбрал число кластеров по трём критериям и использовал PCA и t-SNE. KMeans оказался устойчивым, но silhouette был низким. Контрольная выборка из одного вытянутого нормального распределения дала гораздо более высокий silhouette, хотя настоящих классов в ней нет. Поэтому я интерпретирую кластеры как исследовательские сегменты, а не как естественные типы заёмщиков.",
        f"Далее я обучил условные VAE и GAN на пяти seeds и сравнил добавление синтетических примеров плохого кредитного класса со SMOTENC. Базовый AUC составил {base:.3f}, с VAE — {va:.3f}, с GAN — {ga:.3f}. Улучшение VAE небольшое: интервал по случайным инициализациям включает ноль. Поэтому доказанного общего преимущества я не заявляю. Увеличение beta уменьшило информацию в латентном коде и ухудшило реконструкцию. Генераторы прошли проверку грубого mode collapse, но это не гарантирует приватность или полноту распределения.",
        "Для справедливости я оценил demographic parity и equalized odds с bootstrap-интервалами, а также пересечения пола и возраста. Полное перевзвешивание улучшило demographic parity, но ухудшило equalized odds на тесте. Критерий на validation выбрал нулевую коррекцию, поэтому в демо оставлена базовая модель. Маленькие подгруппы не позволяют делать сильные выводы о справедливости.",
        "В завершение я упаковал FastAPI в Docker, добавил тесты, конфигурацию CI, MLflow и контроль дрейфа. Сигнал PSI или KS означает необходимость расследования, а не автоматического переобучения. Главный вывод: справедливость требует проверки информации, ошибок и неопределённости. Это учебный прототип, который я не считаю готовым для реального кредитования. Использование ИИ при подготовке кода и текста раскрыто в репозитории.",
    ]
    flow = section("Защита / Вариант 5 / Қанатбек Нұрдос", "Opening statement in English")
    flow += [
        P(
            "Около 3 минут при спокойном темпе. Это начало Oxford-style viva, без слайдов. Перед защитой прочитайте код, повторите расчёты и замените формулировки на свои; не заявляйте действия, которые лично не проверяли.",
            "S",
        )
    ]
    flow += [P(escape(s)) for s in speech]
    flow += [
        P(
            "Опорная последовательность: thesis → proxy evidence → clustering trap → VAE/GAN → fairness trade-off → deployment and limits.",
            "S",
        ),
        PageBreak(),
    ]
    flow += section("Русская версия / Для понимания логики", "Тот же спич по-русски")
    flow += [P(escape(s)) for s in ru]
    flow += [
        P(
            "Числа округлены из results/*.csv. Не называйте пять seeds пятью независимыми выборками и не говорите «модель справедлива» только из-за маленького измеренного разрыва.",
            "S",
        ),
        PageBreak(),
    ]

    flow += section("Вопросы о методах / Минуты 3-9", "Короткие ответы для viva")
    qa = [
        (
            "Почему высокий silhouette не доказывает реальные кластеры?",
            "Он оценивает расстояния внутри выбранного представления. KMeans способен разделить непрерывное облако без естественных классов. В моём null-эксперименте одна вытянутая Gaussian дала высокий silhouette. Дополнительно нужны устойчивость, смысл профилей и проверка представления.",
        ),
        (
            "Почему KMeans и GMM, а не DBSCAN?",
            "KMeans даёт понятную центроидную базу; GMM проверяет мягкую вероятностную сегментацию. Для смеси числовых и one-hot признаков обе геометрии несовершенны. DBSCAN чувствителен к eps и плотности в многомерном пространстве; много точек могут стать шумом. Я бы сравнил Gower-distance или mixed-data методы на следующем этапе.",
        ),
        (
            "Как выбиралось k и что означает bootstrap ARI?",
            "Для k от 2 до 6 я ранжировал silhouette, CH и DB по средним пяти seeds. Выбрано k=2. В каждом из 20 bootstrap повторов заново обучается кластеризатор и размечаются исходные train-строки. ARI сравнивает разбиения с учётом случайного совпадения и не зависит от номеров кластеров.",
        ),
        (
            "Можно ли верить расстояниям на t-SNE?",
            "Локальные соседства полезны, но расстояния между островами, их площадь и глобальная форма могут искажаться. Кластеры я обучал в исходном обработанном пространстве. PCA дополнительно показывает, сколько дисперсии сохраняют две линейные оси.",
        ),
        (
            "Что поменялось при росте beta?",
            "В VAE loss = reconstruction + beta × KL. Сильнее притягивая q(z|x,y) к N(0,I), я уменьшил KL и информацию в коде, но ухудшил реконструкцию. В этой работе beta=1 лучше по выбранной validation-сумме W1 и TV, а не по test-AUC.",
        ),
        (
            "Чем GAN отличается от VAE?",
            "VAE оптимизирует реконструкцию и регуляризацию распределения кода. GAN обучает генератор против дискриминатора, без требования восстановить конкретную строку. GAN может терять моды или быть нестабильным; у меня он хуже по среднему AUC при добавлении синтетики.",
        ),
        (
            "Как проверен mode collapse?",
            "Пять мод на реальных bad-строках, доли попаданий синтетики в них, энтропия и отношение разнообразия. Есть заранее заданные пороги и отрицательный контроль из повторов одной строки. Контроль срабатывает, генераторы проходят. Это проверка грубого схлопывания, не доказательство полного качества.",
        ),
        (
            "Помогли ли синтетические данные и что такое TSTR?",
            "TSTR: классификатор обучается только на синтетике и тестируется на реальном holdout. Отдельно я добавляю только bad-примеры к реальному train и сравниваю со SMOTENC. VAE даёт небольшое среднее улучшение AUC, но интервал по пяти seeds включает ноль. Общее преимущество не доказано.",
        ),
    ]
    for q, a in qa:
        flow += [P(escape(q), "H2x"), P(escape(a))]
    flow += [PageBreak()]

    flow += section("Вопросы о суждении / Минуты 9-13", "Справедливость, приватность и эксплуатация")
    qa = [
        (
            "Как именно определены fairness-метрики?",
            "Положительный прогноз — good credit label. DP сравнивает доли положительных прогнозов. EO берёт максимум разницы TPR и FPR между группами. Здесь FPR означает принятие клиента с bad-меткой. TPR/FPR зависят от исторических меток, которые тоже могут быть смещены.",
        ),
        (
            "Как построены 95% интервалы и чего они не доказывают?",
            "Тысяча bootstrap-перевыборок test внутри групп пола при фиксированной модели. Меняется состав меток, сохраняется размер группы. Интервалы не включают всю неопределённость новой страны, времени или переобучения. Интервал абсолютного разрыва смещён от нуля; поэтому я также показываю signed DP interval.",
        ),
        (
            "Какой прокси найден и почему удалено целое поле?",
            "Пол кодировался в объединённом personal status/sex. Удалить только отдельно созданный sex и оставить исходный код было бы прямой утечкой. Я удалил всё поле. Жилищный статус связан с полом, а совместные оставшиеся признаки дают AUC выше случайного; это ассоциация, а не доказательство причинной дискриминации.",
        ),
        (
            "Почему не внедрено перевзвешивание?",
            "Я действительно обучил и оценил веса P(g)P(y)/P(g,y) и кривую lambda. Validation-цель выбрала lambda=0. Полный вариант на тесте улучшает DP, но ухудшает EO и UCI cost. Нельзя выбирать вариант после просмотра теста или обещать улучшение всех критериев сразу.",
        ),
        (
            "Безопасно ли делиться синтетикой?",
            "Нулевое число точных копий и nearest-neighbour расстояния не дают гарантии приватности. Train и test имеют разные размеры; расстояния от этого меняются. Нужны более сильные атаки и, если требуется формальная гарантия, отдельно спроектированная differential privacy с оценкой потери качества.",
        ),
        (
            "PSI сработал: это data drift или concept drift?",
            "PSI и KS показывают изменение P(X). Сначала проверяю единицы, схему и сбор данных, затем с отложенными метками проверяю P(Y|X), калибровку и ошибки групп. Автопереобучение может закрепить ошибку. При серьёзном риске — human review или остановка.",
        ),
        (
            "Что проверяет CI и чего не проверяет?",
            "Lint, pytest, Docker build и health smoke test. Оно не повторяет всё обучение нейросетей, не доказывает качество на реальных заявителях, приватность или законность решений. Локально выполненные проверки и удалённый CI нужно различать.",
        ),
        (
            "Подписали бы вы Model Card?",
            "Как описание учебного прототипа — после личной проверки его утверждений. Разрешение на реальные кредитные решения я бы не подписал: исторические данные, маленький holdout, слабая приватность и нет внешней или временной валидации. Помощь ИИ раскрыта, а личное понимание нужно подтвердить самому.",
        ),
    ]
    for q, a in qa:
        flow += [P(escape(q), "H2x"), P(escape(a))]
    flow += [PageBreak()]

    flow += section("Unseen scenario / Минуты 13-15", "Как отвечать на новую ситуацию")
    for q, a in [
        (
            "Появилась новая категория или валюта",
            "Проверить схему и единицы до скоринга. Не переводить неизвестный код в «похожий» автоматически. Строгая API-валидация должна отклонить запрос; согласованное расширение требует новых train-данных, тестов и версии.",
        ),
        (
            "Число клиентов удвоилось",
            "Проверить задержку, память и лимиты сервиса; для маленькой logistic модели обучение генераторов не находится в запросе. Но большая выборка может поменять состав групп и сделать KS значимым при малом эффекте. Проверяю размер эффекта, стоимость и реальные ошибки.",
        ),
        (
            "Общий AUC вырос, а у малой группы ошибки ухудшились",
            "Среднее улучшение не даёт автоматического допуска. Проверяю размер группы и интервалы, анализирую ошибки и цену вреда, сохраняю старую валидированную версию или human review до решения.",
        ),
        (
            "Экзаменатор говорит, что Apple Card доказанно дискриминировал женщин",
            "Вежливо разделяю жалобы 2019 года и вывод отчёта NYDFS 2021 года: он не установил названных нарушений, но указал проблемы прозрачности и обслуживания. Мой проект не исследует модель Apple; кейс учит не подменять проверку громким тезисом.",
        ),
    ]:
        flow += [P(q, "H2x"), P(a)]
    flow += [
        P("Сценарий живого демо: до 2 минут", "H2x"),
        P(
            "<b>0:00-0:20.</b> Откройте http://127.0.0.1:8000. Назовите датасет и ограничения: исторические категории и DM, учебный прогноз, human review."
        ),
        P(
            "<b>0:20-0:45.</b> Нажмите Score example. Покажите probability_good_credit_label, model_version и три вклада. Объясните, что это не калиброванная вероятность дефолта и не причинное объяснение."
        ),
        P(
            "<b>0:45-1:10.</b> Откройте /docs, выполните корректный POST /predict. Измените amount на -1: ожидается 422. Дополнительный sex тоже запрещён."
        ),
        P(
            "<b>1:10-1:30.</b> Покажите /health: версия и SHA256. Откройте results/performance.csv и fairness_ci.json как источники чисел."
        ),
        P(
            "<b>1:30-2:00.</b> Запустите python -m creditlab.monitor --simulate. Покажите PSI/KS и поясните: проверка данных, отложенные метки, затем решение; не автоматическое переобучение."
        ),
        P(
            "Перед защитой: запустите start_demo.ps1 или Docker по README; откройте notebook и отчёт; проверьте интернет-независимый доступ к локальным файлам. Не тратьте время защиты на установку пакетов. При отсутствии демо покажите сохранённый ответ в results/demo_response.json, честно назвав его сохранённым результатом.",
            "S",
        ),
    ]
    build(OUT / "Defense_Guide_RU_EN.pdf", flow)
    # Plain text is easy to rehearse on a phone and edit into the student's own words.
    (OUT / "Speech_EN_RU.txt").write_text(
        "ENGLISH OPENING STATEMENT\n\n" + "\n\n".join(speech) + "\n\nРУССКАЯ ВЕРСИЯ\n\n" + "\n\n".join(ru),
        encoding="utf-8",
    )


if __name__ == "__main__":
    report()
    model_card()
    defense()
    # The task's outputs folder receives the user-facing copies.
    if ROOT.parent.name == "outputs":
        for name in ("RK2_Report.pdf", "Model_Card.pdf", "Defense_Guide_RU_EN.pdf", "Speech_EN_RU.txt"):
            shutil.copy2(OUT / name, ROOT.parent / name)
    print("Built report, Model Card and defense guide from results.")
