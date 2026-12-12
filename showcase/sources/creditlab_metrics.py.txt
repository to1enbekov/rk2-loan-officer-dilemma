"""Fairness, uncertainty, drift, and generator diagnostics."""

import numpy as np
from scipy.stats import entropy, ks_2samp, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

from creditlab.data import NUM, blocks


def scores(y, p):
    h = np.asarray(p) >= 0.5
    # UCI cost: accepting bad = 5; rejecting good = 1. y=1 is good.
    return {
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, h),
        "balanced_accuracy": balanced_accuracy_score(y, h),
        "cost": float(np.mean(5 * ((y == 0) & h) + ((y == 1) & ~h))),
    }


def fairness(y, h, group):
    rates = []
    for g in ("female", "male"):
        mask = group == g
        rates.append([h[mask].mean(), h[mask & (y == 1)].mean(), h[mask & (y == 0)].mean()])
    delta = np.asarray(rates[0]) - np.asarray(rates[1])
    return {
        "dp_gap": float(abs(delta[0])),
        "dp_gap_signed": float(delta[0]),
        "eo_gap": float(max(abs(delta[1:]))),
        "tpr_gap_signed": float(delta[1]),
        "fpr_gap_signed": float(delta[2]),
    }


def bootstrap_fairness(y, h, group, seed=901, n=1000):
    rng = np.random.default_rng(seed)
    # Preserve group size, while allowing its label prevalence to vary.
    strata = [np.where(group == g)[0] for g in ("female", "male")]
    values = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        values.append(fairness(y[idx], h[idx], group[idx]))
    return {key: [float(v) for v in np.quantile([r[key] for r in values], [0.025, 0.975])] for key in values[0]}


def psi(reference, current, bins=10):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(reference, edges)[0] + 0.5
    b = np.histogram(current, edges)[0] + 0.5
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def drift(reference, current):
    ks = ks_2samp(reference, current)
    return {"psi": psi(reference, current), "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)}


def diagnostics(real_train, real_test, synthetic, pre, seed):
    num_w1 = np.mean([wasserstein_distance(real_test[:, j], synthetic[:, j]) for j in range(len(NUM))])
    cat_tv = np.mean(
        [0.5 * np.abs(real_test[:, a:b].mean(0) - synthetic[:, a:b].mean(0)).sum() for a, b in blocks(pre)]
    )
    n = min(len(real_test), len(synthetic))
    xx = np.r_[real_test[:n], synthetic[:n]]
    yy = np.r_[np.zeros(n), np.ones(n)]
    pred = cross_val_predict(
        LogisticRegression(max_iter=1500),
        xx,
        yy,
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        method="predict_proba",
    )[:, 1]
    nn_train = NearestNeighbors().fit(real_train)
    dtr = nn_train.kneighbors(synthetic, 1)[0][:, 0]
    dte = NearestNeighbors().fit(real_test).kneighbors(synthetic, 1)[0][:, 0]
    reference_dist = nn_train.kneighbors(real_test, 1)[0][:, 0]
    cutoff = float(np.quantile(reference_dist, 0.05))
    return {
        "numeric_w1": float(num_w1),
        "categorical_tv": float(cat_tv),
        "c2st_auc": float(roc_auc_score(yy, pred)),
        "nn_train_median": float(np.median(dtr)),
        "nn_test_median": float(np.median(dte)),
        "near_train_fraction": float(np.mean(dtr < cutoff)),
        "near_cutoff": cutoff,
        "exact_train_fraction": float(np.mean(dtr < 1e-7)),
    }


def collapse_check(real_bad, synth_bad, seed):
    km = KMeans(5, n_init=10, random_state=seed).fit(real_bad)
    ref = np.bincount(km.labels_, minlength=5) / len(real_bad)
    p = np.bincount(km.predict(synth_bad), minlength=5) / len(synth_bad)
    normalized_entropy = float(entropy(p) / np.log(5))
    diversity_ratio = float(np.mean(np.std(synth_bad, axis=0)) / np.mean(np.std(real_bad, axis=0)))
    coverage = float(np.mean(p >= 0.01))
    return {
        "mode_coverage": coverage,
        "mode_entropy": normalized_entropy,
        "diversity_ratio": diversity_ratio,
        "mode_tv": float(0.5 * abs(ref - p).sum()),
        "collapse_flag": bool(coverage < 0.8 or normalized_entropy < 0.5 or diversity_ratio < 0.3),
    }
