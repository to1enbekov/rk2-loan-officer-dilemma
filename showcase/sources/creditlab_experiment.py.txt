"""Run every empirical result. No test-set model selection."""

import json
import os
import platform
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTENC
from scipy.stats import t, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from creditlab.data import ROOT, CAT, FEATURES, NUM, blocks, load_data, preprocessor, sha256, split_data
from creditlab.generative import sample, seed_all, train_gan, train_vae
from creditlab.metrics import bootstrap_fairness, collapse_check, diagnostics, drift, fairness, scores

SEEDS = [11, 22, 33, 44, 55]
BETAS = [0.01, 0.1, 1.0]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def classifier(seed=11):
    return LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed)


def smotenc_vectors(frame, y, pre, seed):
    enc = OrdinalEncoder()
    matrix = np.c_[frame[NUM].to_numpy(), enc.fit_transform(frame[CAT])]
    over, labels = SMOTENC(
        categorical_features=list(range(len(NUM), matrix.shape[1])), random_state=seed, k_neighbors=5
    ).fit_resample(matrix, y)
    out = pd.DataFrame(over[:, : len(NUM)], columns=NUM)
    out[CAT] = enc.inverse_transform(over[:, len(NUM) :])
    return pre.transform(out).astype(np.float32), labels


def run():
    threadpool_limits(limits=2)
    started = time.time()
    results = ROOT / "results"
    figures = results / "figures"
    models = ROOT / "models"
    for path in (results, figures, models):
        path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    df = load_data()
    tr, va, te = split_data(df)
    save_json(results / "split_indices.json", {"train": tr.tolist(), "validation": va.tolist(), "test": te.tolist()})
    pre = preprocessor().fit(df.iloc[tr][FEATURES])
    xtr, xv, xt = [pre.transform(df.iloc[idx][FEATURES]).astype(np.float32) for idx in (tr, va, te)]
    ytr, yv, yt = [df.good.to_numpy()[idx] for idx in (tr, va, te)]
    gtr, gv, gt = [df.sex.to_numpy()[idx] for idx in (tr, va, te)]
    save_json(
        results / "data_summary.json",
        {
            "n": len(df),
            "features_raw_model": len(FEATURES),
            "encoded_dim": xtr.shape[1],
            "train": len(tr),
            "validation": len(va),
            "test": len(te),
            "good": int(df.good.sum()),
            "bad": int((1 - df.good).sum()),
            "sex_counts": df.sex.value_counts().to_dict(),
            "missing": int(df.isna().sum().sum()),
            "duplicates": int(df[FEATURES + ["good"]].duplicated().sum()),
            "sha256": sha256(ROOT / "data/raw/german.data"),
        },
    )
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    df.groupby(["sex", "good"]).size().unstack().rename(columns={0: "bad", 1: "good"}).plot.bar(ax=ax[0], rot=0)
    ax[0].set_title("Recorded sex and credit label")
    ax[0].set_ylabel("Records")
    ax[1].hist(df.amount, bins=25, color="#167d8d")
    ax[1].set_title("Historical credit amount (DM)")
    ax[2].hist(df.age, bins=20, color="#c17d45")
    ax[2].set_title("Age (years)")
    fig.tight_layout()
    fig.savefig(figures / "eda.png")
    plt.close(fig)

    # Stage 1: five initialization seeds, three criteria, two algorithms.
    grid = []
    for seed in SEEDS:
        for method in ("kmeans", "gmm"):
            for k in range(2, 7):
                model = (
                    KMeans(k, n_init=10, random_state=seed)
                    if method == "kmeans"
                    else GaussianMixture(k, covariance_type="diag", n_init=3, max_iter=500, random_state=seed)
                )
                labels = model.fit_predict(xtr)
                grid.append(
                    {
                        "seed": seed,
                        "method": method,
                        "k": k,
                        "silhouette": silhouette_score(xtr, labels),
                        "ch": calinski_harabasz_score(xtr, labels),
                        "db": davies_bouldin_score(xtr, labels),
                        "converged": bool(getattr(model, "converged_", True)),
                    }
                )
    grid = pd.DataFrame(grid)
    grid.to_csv(results / "cluster_grid.csv", index=False)
    summary = grid.groupby(["method", "k"])[["silhouette", "ch", "db"]].mean().reset_index()
    selected = {}
    for method in ("kmeans", "gmm"):
        sub = summary[summary.method == method].copy()
        sub["rank_sum"] = sub.silhouette.rank(ascending=False) + sub.ch.rank(ascending=False) + sub.db.rank()
        selected[method] = int(sub.sort_values(["rank_sum", "k"]).iloc[0].k)
    save_json(results / "selected_clusters.json", selected)
    stability, null_rows, embedding_rows = [], [], []
    primary = None
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for method in ("kmeans", "gmm"):
            k = selected[method]

            def make_model(random_seed):
                if method == "kmeans":
                    return KMeans(k, n_init=10, random_state=random_seed)
                return GaussianMixture(k, covariance_type="diag", n_init=3, max_iter=500, random_state=random_seed)

            base = make_model(seed).fit(xtr)
            label = base.predict(xtr)
            if seed == SEEDS[0] and method == "kmeans":
                primary = label
                joblib.dump(base, models / "clusters.joblib")
            for b in range(20):
                idx = rng.choice(len(xtr), len(xtr), replace=True)
                boot = make_model(seed + b + 1000).fit(xtr[idx])
                stability.append(
                    {
                        "seed": seed,
                        "method": method,
                        "bootstrap": b,
                        "ari": adjusted_rand_score(label, boot.predict(xtr)),
                        "converged": bool(getattr(boot, "converged_", True)),
                    }
                )
        # A single elongated Gaussian has no planted discrete classes.
        null = rng.normal(size=(600, 8)) * np.array([12, 1, 1, 1, 1, 1, 1, 1])
        lab = KMeans(2, n_init=10, random_state=seed).fit_predict(null)
        null_rows.append({"seed": seed, "silhouette": silhouette_score(null, lab)})
        pca = PCA(2).fit(xtr)
        z = pca.transform(xtr)
        zts = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(
            xtr
        )
        embedding_rows.append(
            {
                "seed": seed,
                "pca_trustworthiness": trustworthiness(xtr, z),
                "tsne_trustworthiness": trustworthiness(xtr, zts),
                "pca_variance": float(pca.explained_variance_ratio_.sum()),
            }
        )
        if seed == SEEDS[0]:
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
            for ax, emb, title in zip(axes, (z, zts), ("PCA", "t-SNE; local layout only")):
                ax.scatter(emb[:, 0], emb[:, 1], c=primary, s=12, cmap="viridis", alpha=0.7)
                ax.set_title(title)
            fig.tight_layout()
            fig.savefig(figures / "segments.png")
            plt.close(fig)
    pd.DataFrame(stability).to_csv(results / "cluster_bootstrap.csv", index=False)
    pd.DataFrame(null_rows).to_csv(results / "null_model.csv", index=False)
    pd.DataFrame(embedding_rows).to_csv(results / "embeddings.csv", index=False)
    profiles = df.iloc[tr].copy()
    profiles["cluster"] = primary
    profile = profiles.groupby("cluster").agg(
        n=("good", "size"),
        good_rate=("good", "mean"),
        amount_median=("amount", "median"),
        duration_median=("duration", "median"),
        age_median=("age", "median"),
        checking_mode=("checking", lambda s: s.mode().iloc[0]),
        housing_mode=("housing", lambda s: s.mode().iloc[0]),
    )
    profile.to_csv(results / "cluster_profiles.csv")
    print("Stage 1 complete", selected, flush=True)

    performance, quality, beta_rows, collapsed, training, fairness_runs, tradeoff, drift_rows, proxy_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("loan-officer-rk2")
    for seed in SEEDS:
        seed_all(seed)
        baseline = classifier(seed).fit(xtr, ytr)
        baseline_scores = scores(yt, baseline.predict_proba(xt)[:, 1])
        performance.append({"seed": seed, "method": "real_only", **baseline_scores})
        vae_models, vae_objectives = {}, {}
        for beta in BETAS:
            vae, trace = train_vae(xtr, ytr, pre, seed, beta)
            synth_val = sample(vae, yv, pre, seed + 100)
            w1 = np.mean([wasserstein_distance(xv[:, j], synth_val[:, j]) for j in range(len(NUM))])
            tv = np.mean([0.5 * np.abs(xv[:, a:b].mean(0) - synth_val[:, a:b].mean(0)).sum() for a, b in blocks(pre)])
            with torch.no_grad():
                mu, lv = vae.encode(torch.tensor(xv), torch.tensor(yv[:, None], dtype=torch.float32))
                kl = float((-0.5 * (1 + lv - mu.square() - lv.exp()).sum(1)).mean())
            beta_rows.append(
                {
                    "seed": seed,
                    "beta": beta,
                    "validation_w1": w1,
                    "validation_tv": tv,
                    "validation_kl": kl,
                    "train_rec": trace[-1]["reconstruction"],
                    "train_kl": trace[-1]["kl"],
                }
            )
            vae_models[beta], vae_objectives[beta] = vae, float(w1 + tv)
            training.extend([{"seed": seed, "model": "vae", "beta": beta, **r} for r in trace])
        best_beta = min(vae_objectives, key=vae_objectives.get)
        vae = vae_models[best_beta]
        gan, trace = train_gan(xtr, ytr, pre, seed)
        training.extend([{"seed": seed, "model": "gan", **r} for r in trace])
        for name, generator in (("vae", vae), ("gan", gan)):
            # Same label distribution and sample count as the real training set.
            synth = sample(generator, ytr, pre, seed + 200)
            syn_bad = sample(generator, np.zeros(int((ytr == 1).sum() - (ytr == 0).sum()), dtype=int), pre, seed + 300)
            quality.append(
                {
                    "seed": seed,
                    "model": name,
                    "selected_beta": best_beta if name == "vae" else None,
                    **diagnostics(xtr, xt, synth, pre, seed),
                }
            )
            collapsed.append({"seed": seed, "model": name, **collapse_check(xtr[ytr == 0], syn_bad, seed)})
            train_synthetic = classifier(seed).fit(synth, ytr)
            performance.append(
                {"seed": seed, "method": name + "_tstr", **scores(yt, train_synthetic.predict_proba(xt)[:, 1])}
            )
            aug = classifier(seed).fit(np.r_[xtr, syn_bad], np.r_[ytr, np.zeros(len(syn_bad), dtype=int)])
            performance.append({"seed": seed, "method": name + "_augment", **scores(yt, aug.predict_proba(xt)[:, 1])})
            if seed == SEEDS[0]:
                torch.save(generator.state_dict(), models / (name + ".pt"))
        collapsed.append(
            {
                "seed": seed,
                "model": "collapsed_control",
                **collapse_check(xtr[ytr == 0], np.repeat(xtr[ytr == 0][:1], 240, axis=0), seed),
            }
        )
        smx, smy = smotenc_vectors(df.iloc[tr], ytr, pre, seed)
        sm = classifier(seed).fit(smx, smy)
        performance.append({"seed": seed, "method": "smotenc", **scores(yt, sm.predict_proba(xt)[:, 1])})

        # Kamiran-style reweighing: P(G)P(Y)/P(G,Y), interpolated with uniform weights.
        weights = np.ones(len(ytr))
        for group in ("female", "male"):
            for label in (0, 1):
                mask = (gtr == group) & (ytr == label)
                weights[mask] = np.mean(gtr == group) * np.mean(ytr == label) / np.mean(mask)
        candidates = []
        for lam in np.linspace(0, 1, 11):
            model = classifier(seed).fit(xtr, ytr, sample_weight=(1 - lam) + lam * weights)
            pv = model.predict_proba(xv)[:, 1]
            fm = fairness(yv, pv >= 0.5, gv)
            sc = scores(yv, pv)
            objective = sc["balanced_accuracy"] - 0.25 * fm["dp_gap"] - 0.25 * fm["eo_gap"]
            candidates.append((objective, -lam, model, lam))
            tradeoff.append({"seed": seed, "lambda": lam, **sc, **fm, "objective": objective})
        _, _, mitigated, selected_lambda = max(candidates, key=lambda r: (r[0], r[1]))
        full_reweighted = candidates[-1][2]
        for name, model in (
            ("baseline", baseline),
            ("selected_reweighting", mitigated),
            ("full_reweighting", full_reweighted),
        ):
            p = model.predict_proba(xt)[:, 1]
            fairness_runs.append(
                {
                    "seed": seed,
                    "model": name,
                    "selected_lambda": selected_lambda,
                    **scores(yt, p),
                    **fairness(yt, p >= 0.5, gt),
                }
            )
        # Cross-validation estimates how much recorded sex remains inferable, using training only.
        sex_y = (gtr == "female").astype(int)
        for name, xp in (
            (
                "housing",
                pre.named_transformers_["cat"].transform(df.iloc[tr][CAT])[
                    :,
                    sum(len(c) for c in pre.named_transformers_["cat"].categories_[: CAT.index("housing")]) : sum(
                        len(c) for c in pre.named_transformers_["cat"].categories_[: CAT.index("housing") + 1]
                    ),
                ],
            ),
            ("all_remaining_features", xtr),
        ):
            pp = cross_val_predict(
                classifier(seed),
                xp,
                sex_y,
                cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                method="predict_proba",
            )[:, 1]
            proxy_rows.append({"seed": seed, "feature": name, "sex_auc": roc_auc_score(sex_y, pp)})
        rng = np.random.default_rng(seed)
        for feature in ("amount", "duration"):
            ref = df.iloc[tr][feature].to_numpy()
            cur = df.iloc[te][feature].to_numpy()
            shocked = cur * (1.6 if feature == "amount" else 1.25) * rng.lognormal(0, 0.1, len(cur))
            drift_rows.append({"seed": seed, "feature": feature, "scenario": "unshifted", **drift(ref, cur)})
            drift_rows.append({"seed": seed, "feature": feature, "scenario": "economic_shock", **drift(ref, shocked)})
        with mlflow.start_run(run_name=f"seed-{seed}"):
            mlflow.log_params(
                {
                    "seed": seed,
                    "split_seed": 2026,
                    "vae_epochs": 160,
                    "gan_epochs": 240,
                    "selected_beta": best_beta,
                    "selected_lambda": selected_lambda,
                }
            )
            mlflow.log_metrics({"real_" + k: v for k, v in baseline_scores.items()})
            for r in performance:
                if r["seed"] == seed:
                    mlflow.log_metrics(
                        {r["method"] + "_" + k: float(r[k]) for k in ("auc", "accuracy", "balanced_accuracy", "cost")}
                    )
        if seed == SEEDS[0]:
            bundle = {
                "preprocessor": pre,
                "classifier": baseline,
                "features": FEATURES,
                "model_version": "rk2-v1",
                "threshold": 0.5,
                "training_sha256": sha256(ROOT / "data/raw/german.data"),
            }
            joblib.dump(bundle, models / "credit_model.joblib")
            ci = {}
            intersection = []
            for name, model in (
                ("baseline", baseline),
                ("selected_reweighting", mitigated),
                ("full_reweighting", full_reweighted),
            ):
                h = model.predict_proba(xt)[:, 1] >= 0.5
                ci[name] = {"point": fairness(yt, h, gt), "ci95": bootstrap_fairness(yt, h, gt)}
                for sex in ("female", "male"):
                    for age in ("under35", "35plus"):
                        mask = (gt == sex) & (df.age_band.to_numpy()[te] == age)
                        intersection.append(
                            {
                                "model": name,
                                "sex": sex,
                                "age": age,
                                "n": int(mask.sum()),
                                "good_n": int((mask & (yt == 1)).sum()),
                                "bad_n": int((mask & (yt == 0)).sum()),
                                "approval_rate": float(h[mask].mean()),
                                "tpr": float(h[mask & (yt == 1)].mean()),
                                "fpr": float(h[mask & (yt == 0)].mean()),
                            }
                        )
            save_json(results / "fairness_ci.json", ci)
            rng_ci = np.random.default_rng(191)
            base_p = baseline.predict_proba(xt)[:, 1]
            boot_scores = []
            for _ in range(1000):
                idx = rng_ci.choice(len(yt), len(yt), replace=True)
                boot_scores.append(scores(yt[idx], base_p[idx]))
            save_json(
                results / "baseline_test_ci.json",
                {
                    key: [float(v) for v in np.quantile([row[key] for row in boot_scores], [0.025, 0.975])]
                    for key in boot_scores[0]
                },
            )
            pd.DataFrame(intersection).to_csv(results / "intersectional.csv", index=False)
            with torch.no_grad():
                mu, _ = vae.encode(torch.tensor(xtr), torch.tensor(ytr[:, None], dtype=torch.float32))
                latent = mu.numpy()
                z = torch.linspace(-2, 2, 9)[:, None] * torch.tensor([[1.0, -0.5]])
                from creditlab.generative import materialize

                interpolation = materialize(vae.decode(z, torch.zeros(9, 1)), pre).numpy()
                from creditlab.data import project

                interpolation = project(interpolation, pre)
            pd.DataFrame(interpolation, columns=pre.get_feature_names_out()).to_csv(
                results / "vae_interpolation.csv", index=False
            )
            # Interpolate between two encoded training borrowers, retaining y=bad throughout.
            end = latent[np.where(ytr == 0)[0][[0, 1]]]
            zs = np.array([(1 - a) * end[0] + a * end[1] for a in np.linspace(0, 1, 9)])
            with torch.no_grad():
                inter = project(
                    materialize(vae.decode(torch.tensor(zs, dtype=torch.float32), torch.zeros(9, 1)), pre).numpy(), pre
                )
            pd.DataFrame(inter, columns=pre.get_feature_names_out()).to_csv(
                results / "borrower_interpolation.csv", index=False
            )
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
            ax[0].scatter(latent[:, 0], latent[:, 1], c=ytr, s=12, cmap="coolwarm", alpha=0.6)
            ax[0].plot(zs[:, 0], zs[:, 1], "k.-")
            ax[0].set_title("VAE mean latent space; class + path")
            ax[1].plot(np.linspace(0, 1, 9), inter[:, : len(NUM)][:, [0, 1, 4]], marker="o")
            ax[1].legend(["duration", "amount", "age"])
            ax[1].set_title("Decoded interpolation; normalized values")
            ax[1].set_xlabel("Interpolation fraction")
            fig.tight_layout()
            fig.savefig(figures / "latent.png")
            plt.close(fig)
        print(f"Seed {seed} complete; beta={best_beta}; lambda={selected_lambda}", flush=True)
    tables = {
        "performance": performance,
        "generator_quality": quality,
        "beta_sweep": beta_rows,
        "collapse": collapsed,
        "training_trace": training,
        "fairness_runs": fairness_runs,
        "tradeoff_validation": tradeoff,
        "drift": drift_rows,
        "proxy": proxy_rows,
    }
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(results / (name + ".csv"), index=False)
    perf = pd.DataFrame(performance)
    perf.groupby("method")[["auc", "accuracy", "balanced_accuracy", "cost"]].agg(["mean", "std"]).to_csv(
        results / "performance_summary.csv"
    )
    deltas = {}
    base_auc = perf[perf.method == "real_only"].sort_values("seed").auc.to_numpy()
    for name in perf.method.unique():
        d = perf[perf.method == name].sort_values("seed").auc.to_numpy() - base_auc
        half = t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        deltas[name] = {
            "auc_delta_mean": float(d.mean()),
            "auc_delta_sd": float(d.std(ddof=1)),
            "training_seed_ci95": [float(d.mean() - half), float(d.mean() + half)],
        }
    save_json(results / "auc_deltas.json", deltas)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    means = perf.groupby("method").auc.agg(["mean", "std"])
    ax[0].barh(means.index, means["mean"], xerr=means["std"], color="#167d8d")
    ax[0].set_xlim(0.4, 1)
    ax[0].set_title("Real test AUC; mean +/- seed SD")
    curve = pd.DataFrame(tradeoff).query("seed == 11")
    ax[1].plot(curve.dp_gap, curve.accuracy, "o-", label="demographic parity")
    ax[1].plot(curve.eo_gap, curve.accuracy, "s-", label="equalized odds")
    ax[1].set_xlabel("Validation fairness gap (lower is better)")
    ax[1].set_ylabel("Accuracy")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "utility_fairness.png")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
    bd = pd.DataFrame(beta_rows)
    for a, column in zip(ax, ("validation_kl", "validation_w1")):
        s = bd.groupby("beta")[column].agg(["mean", "std"])
        a.errorbar(s.index, s["mean"], yerr=s["std"], marker="o")
        a.set_xscale("log")
        a.set_xlabel("VAE beta")
        a.set_title(column.replace("_", " "))
    fig.tight_layout()
    fig.savefig(figures / "beta.png")
    plt.close(fig)
    save_json(
        results / "run_manifest.json",
        {
            "seeds": SEEDS,
            "betas": BETAS,
            "split_seed": 2026,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "duration_seconds": round(time.time() - started, 1),
            "model_sha256": sha256(models / "credit_model.joblib"),
            "scope": "fixed split; seed SD measures training randomness, not population generalization",
        },
    )
    print("All experiments finished", time.time() - started, flush=True)


if __name__ == "__main__":
    run()
